//! On Windows, one order for the process over the driver calls that make and end what a GPU's
//! video driver codes with, and over the trials of a driver run as a device opens.
//!
//! Direct3D 12 makes one device a process and adapter, so everything of the process that decodes
//! on an adapter shares one instance of its video driver: two VA displays, which know nothing of
//! each other, and whatever a trial makes. Mesa's VA driver takes one lock a display, not one a
//! device. **Measured** on a UHD Graphics 630 (`igd12dxva64.dll` 31.0.101.2145, Mesa 26.3.2,
//! 2026-12-25): a process that opened one device after another ended in an access violation inside
//! that driver as a later device's open made the context it asks the driver's filters through.
//!
//! So each of these takes the process's turn ([`Order::turn`]) and gives it back once done:
//! - a VA display's open and its `vaTerminate`;
//! - the making and the ending of a VA context, with its config and its surfaces, and a decoder's
//!   first picture, at which the driver makes the decoder;
//! - the check of HEVC Main 10, whole;
//! - the making and the ending of an H.264 encoder through Media Foundation, those of the trial of
//!   the driver's encoder among them;
//! - the release of the Direct3D 11 devices a video's pictures were drawn with.
//!
//! A picture of a stream takes none, a trial's neither, so sessions code beside each other. What a teardown waits for
//! beyond its turn, that no context lives, is `vaapi::va::lifecycle`'s. The HEVC encoder's trial
//! runs in a process of its own, with a device of its own.
//!
//! **Who holds a turn** ([`Owner`]) is a VA display, whose calls are made on several threads and
//! which its driver's own lock orders, or a thread. Whoever holds it may take it again.
//!
//! **Nobody waits for good.** A trial may hang in the driver, so a wait ends after [`WAIT_MOST`]:
//! the log says who held the turn, and the caller goes on without it, or leaves out its check.

use std::sync::atomic::{AtomicU64, Ordering};
use std::thread::ThreadId;
use std::time::Duration;

use crate::core::runtime::{Bell, Runtime};
use crate::core::sync::Mutex;

/// The longest a turn is waited for: past what a call or a check that ends takes on a loaded host.
pub(crate) const WAIT_MOST: Duration = Duration::from_secs(10);

/// The process's order.
#[cfg(windows)]
pub(crate) static PROCESS: Order = Order::new();

/// Who holds a turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Owner {
    /// A VA display, by its number in the process ([`Owner::display`]).
    Display(u64),
    /// A thread's own calls, on no display.
    Thread(ThreadId),
}

impl Owner {
    /// A new display's.
    pub(crate) fn display() -> Self {
        static DISPLAYS: AtomicU64 = AtomicU64::new(0);
        Self::Display(DISPLAYS.fetch_add(1, Ordering::Relaxed))
    }

    /// This thread's.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn thread() -> Self {
        Self::Thread(std::thread::current().id())
    }
}

/// The turns of one process (module doc).
pub(crate) struct Order {
    state: Mutex<State>,
    /// Rung as a turn or an ending ends.
    bell: Bell,
}

struct State {
    /// Who holds the turn, for what, and the thread of each time it was taken.
    held: Option<(Owner, &'static str, Vec<ThreadId>)>,
    /// The teardowns asked for and not yet made, each by its display ([`Order::ending`]).
    endings: Vec<Owner>,
}

/// What a wait for a turn is for, which says when it may be had.
#[derive(Clone, Copy, PartialEq, Eq)]
enum For {
    /// A call or a trial: once no other holds it.
    Any,
    /// A context's making: once no teardown of another display is still to be made either.
    Making,
}

impl State {
    /// The turn, taken for `owner` on `thread` where it may be had now. Who holds it takes it
    /// again. A context's making waits for other displays' teardowns even so, but on a thread
    /// that has the turn already: the teardowns wait for that one to be given back. A turn that
    /// the display's call thread has, for a teardown of its own, ends by itself, and a context
    /// made beside it would live as the other displays' are made.
    fn take(&mut self, owner: Owner, thread: ThreadId, what: &'static str, wanted: For) -> bool {
        let others = wanted == For::Making && self.endings.iter().any(|by| *by != owner);
        match &mut self.held {
            Some((holder, _, takers)) if *holder == owner => {
                if others && !takers.contains(&thread) {
                    return false;
                }
                takers.push(thread);
            }
            Some(_) => return false,
            None if others => return false,
            None => self.held = Some((owner, what, vec![thread])),
        }
        true
    }

    /// What keeps `owner` from its turn, in words.
    fn busy(&self, owner: Owner) -> &'static str {
        match &self.held {
            Some((holder, what, _)) if *holder != owner => what,
            _ => "another display's teardowns",
        }
    }
}

impl Order {
    pub(crate) const fn new() -> Self {
        Self {
            state: Mutex::new(State {
                held: None,
                endings: Vec::new(),
            }),
            bell: Bell::new(),
        }
    }

    /// `owner`'s turn for `what`, waited for up to [`WAIT_MOST`] on `runtime`'s clock; `Err` past
    /// it, logged, with what held it.
    pub(crate) fn turn(
        &'static self,
        runtime: &dyn Runtime,
        owner: Owner,
        what: &'static str,
    ) -> Result<Turn, &'static str> {
        self.wait(runtime, owner, what, For::Any)
    }

    /// [`Order::turn`] for making a context, which waits for the other displays' teardowns too:
    /// those asked for before the context was counted live, as later ones are held.
    pub(crate) fn turn_to_make(
        &'static self,
        runtime: &dyn Runtime,
        owner: Owner,
        what: &'static str,
    ) -> Result<Turn, &'static str> {
        self.wait(runtime, owner, what, For::Making)
    }

    fn wait(
        &'static self,
        runtime: &dyn Runtime,
        owner: Owner,
        what: &'static str,
        wanted: For,
    ) -> Result<Turn, &'static str> {
        let deadline = runtime.deadline_in(WAIT_MOST);
        let thread = std::thread::current().id();
        let had = self.bell.wait_until(runtime, deadline, || {
            self.state
                .lock()
                .take(owner, thread, what, wanted)
                .then_some(())
        });
        if had.is_some() {
            return Ok(Turn {
                order: self,
                owner,
                thread,
            });
        }
        let busy = self.state.lock().busy(owner);
        log::warn!(
            "hardware video: {what} waited {} s for {busy}, which has not ended",
            WAIT_MOST.as_secs()
        );
        Err(busy)
    }

    /// `owner`'s turn for `what` where it may be had now.
    pub(crate) fn try_turn(&'static self, owner: Owner, what: &'static str) -> Option<Turn> {
        let thread = std::thread::current().id();
        let had = self.state.lock().take(owner, thread, what, For::Any);
        had.then(|| Turn {
            order: self,
            owner,
            thread,
        })
    }

    /// A teardown of `owner`'s, asked for now and made once what this returns drops.
    pub(crate) fn ending(&'static self, owner: Owner) -> Ending {
        self.state.lock().endings.push(owner);
        Ending { order: self, owner }
    }
}

/// A turn held, given back as it drops, on any thread.
#[must_use]
pub(crate) struct Turn {
    order: &'static Order,
    owner: Owner,
    /// The thread that took it.
    thread: ThreadId,
}

impl Drop for Turn {
    fn drop(&mut self) {
        {
            let mut state = self.order.state.lock();
            if let Some((holder, _, takers)) = &mut state.held {
                debug_assert!(*holder == self.owner);
                if let Some(at) = takers.iter().position(|thread| *thread == self.thread) {
                    takers.swap_remove(at);
                }
                if takers.is_empty() {
                    state.held = None;
                }
            }
        }
        self.order.bell.ring();
    }
}

/// A teardown still to be made ([`Order::ending`]).
#[must_use]
pub(crate) struct Ending {
    order: &'static Order,
    owner: Owner,
}

impl Drop for Ending {
    fn drop(&mut self) {
        {
            let mut state = self.order.state.lock();
            if let Some(at) = state.endings.iter().position(|owner| *owner == self.owner) {
                state.endings.swap_remove(at);
            }
        }
        self.order.bell.ring();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::runtime::StdRuntime;
    use crate::core::runtime::virtual_time::VirtualRuntime;

    const ONE: Owner = Owner::Display(u64::MAX);
    const OTHER: Owner = Owner::Display(u64::MAX - 1);

    fn order() -> &'static Order {
        Box::leak(Box::new(Order::new()))
    }

    /// Who holds a turn takes it again, from any thread for a display, and another has it once
    /// each was given back.
    #[test]
    fn a_turn_is_its_holders_until_each_take_is_given_back() {
        let order = order();
        let first = order.turn(&StdRuntime, ONE, "an open").unwrap();
        let on_its_call_thread = std::thread::scope(|threads| {
            (threads.spawn(|| order.try_turn(ONE, "a teardown")))
                .join()
                .unwrap()
        });
        assert!(on_its_call_thread.is_some());
        assert!(order.try_turn(OTHER, "an open").is_none());
        drop(first);
        assert!(order.try_turn(OTHER, "an open").is_none(), "one take left");
        drop(on_its_call_thread);
        assert!(order.try_turn(Owner::thread(), "a trial").is_some());
        assert!(order.try_turn(OTHER, "an open").is_some());
    }

    /// A turn whose holder hangs in the driver is waited for no longer than the bound, and the
    /// caller is told what holds it.
    #[test]
    fn a_wait_beside_a_trial_that_hangs_ends_and_names_it() {
        let (order, clock) = (order(), VirtualRuntime::default());
        let _hangs = order.turn(&clock, OTHER, "a trial").unwrap();
        std::thread::scope(|threads| {
            let waits = threads.spawn(|| order.turn(&clock, ONE, "a check").err());
            assert!(clock.wait_for_looks(2, Duration::from_secs(5), || waits.is_finished()));
            assert!(!waits.is_finished(), "ended before its bound");
            clock.advance(WAIT_MOST);
            assert_eq!(waits.join().unwrap(), Some("a trial"));
        });
    }

    /// A context is made once no teardown of another display is still to be made; its own
    /// display's calls order its own.
    #[test]
    fn a_making_waits_for_other_displays_teardowns() {
        let (order, clock) = (order(), VirtualRuntime::default());
        let own = order.ending(ONE);
        drop(order.turn_to_make(&clock, ONE, "a making").unwrap());
        let others = order.ending(OTHER);
        std::thread::scope(|threads| {
            let waits = threads.spawn(|| order.turn_to_make(&clock, ONE, "a making").is_ok());
            assert!(clock.wait_for_looks(2, Duration::from_secs(5), || waits.is_finished()));
            assert!(!waits.is_finished(), "made beside a teardown");
            drop(others);
            assert!(waits.join().unwrap());
        });
        drop(own);
    }

    /// A context whose display's call thread has the turn, for a teardown of its own, still waits
    /// for the other displays' teardowns: that turn ends by itself, and the context would live as
    /// theirs are made. On a thread that has the turn, for a check, they are what waits.
    #[test]
    fn a_making_beside_its_displays_own_teardown_waits_for_other_displays_too() {
        let (order, clock) = (order(), VirtualRuntime::default());
        let others = order.ending(OTHER);
        let check = order.turn(&clock, ONE, "a check").unwrap();
        drop(order.turn_to_make(&clock, ONE, "a making").unwrap());
        std::thread::scope(|threads| {
            // `check` stands for the call thread's from here on.
            let waits = threads.spawn(|| order.turn_to_make(&clock, ONE, "a making").is_ok());
            assert!(clock.wait_for_looks(2, Duration::from_secs(5), || waits.is_finished()));
            assert!(!waits.is_finished(), "made beside another's teardown");
            drop(check);
            let teardown = order.turn(&clock, OTHER, "a teardown").unwrap();
            drop(others);
            assert!(!waits.is_finished(), "made beside another's teardown");
            drop(teardown);
            assert!(waits.join().unwrap());
        });
    }
}
