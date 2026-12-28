//! A display's driver calls, each bounded by the deadline of the frame in
//! hand (`super::wait::current`): the display's call thread, and the gate
//! that keeps the caller's threads out of the driver while that thread
//! makes a call that may wait for the GPU.
//!
//! **What waits**, measured on the RX 7900 XTX and the Radeon 780M
//! (radeonsi, Mesa 26.2.4, libva 2.24.1, 2026-10-26) with the GPU held by
//! a compute shader of the tests' own that spins on the graphics queue, or
//! on 16 compute queues at once (`super::spin`), each call timed on a
//! thread of its own, 4K NV12 surfaces:
//!
//! | call | the graphics ring held | the compute rings held |
//! |---|---|---|
//! | `vaGetImage` | waits | waits |
//! | `vaMapBuffer` of a derived image of a JPEG decode's surface, or a processing run's NV12 target | waits | (its run stalls first) |
//! | `vaSyncSurface` of a processing run's target | returns, the run done | waits |
//! | a decode's or a run's `vaBeginPicture`, `vaRenderPicture`, `vaEndPicture` | return | return |
//! | `vaSyncSurface2` and `vaSyncBuffer` with a timeout of 0 | return | return |
//! | `vaPutImage`, `vaDeriveImage`, `vaMapBuffer` of an image `vaCreateImage` made, `vaExportSurfaceHandle`, creates and destroys | return | return |
//!
//! A run (staged, zero copy) and an encode were held
//! back and waited for by their bounded questions; a decode was not: VCN
//! runs beside both rings. Each call that waited held the display's lock
//! while it did (Mesa's `drv->mutex`): another thread's `vaSyncSurface2`
//! of an idle surface, timeout 0, returned only once it had, 380 ms on.
//! radeonsi copies a surface for `vaGetImage` and for a map on a compute
//! queue, so where one waited with the graphics ring held, it waited on
//! the kernel's page-table updates: a buffer the process destroyed while
//! the ring was held had its unmap's update wait for the spin, and the
//! copy's job wait for that update (**measured** with the GPU scheduler's
//! tracepoints, RX 7900 XTX, 2026-10-26; docs/video/bugs.md, B92, U23).
//! With nothing destroyed, a JPEG decode's derived map ran beside the held
//! graphics ring. A decoder's first `vaEndPicture` waits too: radeonsi
//! begins the context's session there, and waits for that command with
//! the display's lock held, which after an unmap waits for every job then
//! on the GPU; beside a JPEG decode of 8192x8192 on the GPU, a new H.264
//! decoder's first one took 43.5 ms on the RX 7900 XTX and 127.6 ms on the
//! Radeon 780M (`super::buffer`; docs/video/bugs.md, B92, U24).
//!
//! So three kinds of call:
//! - **A call that may wait for the GPU** (`vaGetImage`, `vaMapBuffer` of a
//!   derived image, `vaSyncSurface` where the driver has no
//!   `vaSyncSurface2`, and a decoder's first `vaEndPicture`) is made on
//!   the display's call thread, with the gate held exclusively, and its
//!   caller waits for its answer until the deadline ([`Calls::wait_call`]).
//!   Past it the caller goes on, and the call is left to return on the
//!   thread; what it gives once it does is handed to the caller's late hook
//!   there (a map's unmap). An order not yet begun when its caller left is
//!   never made.
//! - **Every other call** is made on the caller's thread with the gate held
//!   shared ([`Calls::call`]): once the call thread has nothing in hand or
//!   queued, so that no call overtakes one the same thread ordered before
//!   it, and once the gate is had, both by the deadline. So while a call
//!   that waits is in the driver, no other call of ours is, and none waits
//!   in the driver behind it for the display's lock: each waits for the
//!   gate, until its deadline.
//! - **A release** (a destroy, an unmap) is made at once on the caller's
//!   thread where the gate is free and the call thread idle, else ordered
//!   on the call thread behind what it has ([`Calls::release`]); it is
//!   never waited for, and never left out. So nothing a call in hand on
//!   the thread uses (an image, a surface) is destroyed before it returns.
//!
//! The thread starts with the first order, and ends after the display's
//! last, `vaTerminate`.
//!
//! **The process's exit.** Every call, on the call thread and on its
//! caller's alike, runs as a step of the host's exit gate
//! ([`Runtime::exit_step_at`]), as do the display's open's own calls
//! (`Display::open`), begun at the site of the call's caller, carried with
//! an order to the call thread, so that an exit that waits for the step
//! names that call: once the process's exit began, the thread parks
//! for good before the call, and the gate's handler, registered again as
//! each display's driver loads (`Display::open`), waits out a call in
//! progress before the driver's own exit-time destructors run. So no call
//! of ours, a display's last `vaTerminate` among them, runs beside them:
//! **measured** on the Iris Xe of an i9-13900H (intel-media-driver 26.3.5,
//! 2026-11-08), a device's display let go as a test process exited, its
//! `vaTerminate` on the device's thread while the main thread ran the exit's
//! handlers, aborted in iHD's frees ("double free or corruption (out)",
//! "free(): invalid pointer") in 2 of 90 runs of the workspace's tests.
//!
//! **What the gate costs** is the driver's lock's: a call that waits holds
//! the gate as long as Mesa held its lock for it (`vlVaGetImage` and
//! `vlVaMapBuffer2` map under `drv->mutex`, **read** in Mesa 26.2.4). So
//! the crate makes none on radeonsi where it can help it: the decoders'
//! frames are written into host memory of ours and read there
//! (`super::readback`; docs/video/vaapi.md, "What the gate costs").

use std::collections::VecDeque;
use std::panic::Location;
use std::sync::Arc;

#[cfg(any(windows, test))]
use crate::core::device_wait::DEVICE_WAIT;
use crate::core::runtime::{Bell, ExitStep, MonoTime, Runtime, park_for_good};
use crate::core::sync::{Mutex, RwLock};
#[cfg(any(windows, test))]
use crate::driver_order::WAIT_MOST;

use super::ffi::VADisplay;
use super::wait;

/// The name of a display's call thread (ours).
const THREAD_NAME: &str = "reims-vgpu-video.va-calls";

/// A display's handle, as the call thread holds it.
#[derive(Clone, Copy)]
struct Raw(VADisplay);

// SAFETY: libva's functions are thread-safe (va.h, "Multithreading
// Guide"); the handle is only passed to them.
unsafe impl Send for Raw {}
// SAFETY: as above.
unsafe impl Sync for Raw {}

/// An order for the call thread: made with the display's handle, as a step
/// of the exit gate begun at `site`, its caller's.
struct Order {
    make: Box<dyn FnOnce(VADisplay) + Send>,
    site: &'static Location<'static>,
}

/// A display's calls (module docs).
pub(crate) struct Calls {
    shared: Arc<Shared>,
}

struct Shared {
    raw: Raw,
    runtime: Arc<dyn Runtime>,
    /// Held shared by each call on a caller's thread, exclusively by each
    /// of the call thread's.
    gate: RwLock<()>,
    queue: Mutex<Queue>,
    /// Rung as an order is queued, and as the thread goes idle.
    bell: Bell,
}

#[derive(Default)]
struct Queue {
    orders: VecDeque<Order>,
    /// Whether the thread is making an order.
    running: bool,
    thread: Thread,
    /// The teardowns ordered whose turn at the driver is still to be had
    /// ([`Calls::release_in_turn`]).
    #[cfg(any(windows, test))]
    turns: usize,
    /// Set as the [`Calls`] drops.
    ending: bool,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum Thread {
    #[default]
    NotStarted,
    Started,
    /// None started: orders are made on their caller's thread, with no
    /// bound, as the log says.
    None,
}

/// Why a call was not made, or not answered, by its deadline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Late {
    /// The gate, or the call thread, was busy with a call that waits until
    /// the deadline passed: the call was not made.
    NotMade,
    /// The call is in the driver on the call thread still.
    InFlight,
}

impl Queue {
    fn idle(&self) -> bool {
        self.orders.is_empty() && !self.running
    }
}

impl Calls {
    /// The calls of the display `raw`, timed on `runtime`'s clock.
    pub(crate) fn new(raw: VADisplay, runtime: Arc<dyn Runtime>) -> Self {
        Self {
            shared: Arc::new(Shared {
                raw: Raw(raw),
                runtime,
                gate: RwLock::new(()),
                queue: Mutex::new(Queue::default()),
                bell: Bell::new(),
            }),
        }
    }

    /// `call`, made on this thread once the call thread is idle and the
    /// gate is had shared, by `deadline` (module docs), taken only where
    /// either is not so now: a deadline set by its first wait starts at
    /// none. Its step of the exit gate begins at its caller's site.
    #[track_caller]
    pub(crate) fn call<T>(
        &self,
        deadline: impl FnOnce() -> MonoTime,
        call: impl FnOnce(VADisplay) -> T,
    ) -> Result<T, Late> {
        let site = Location::caller();
        let shared = &*self.shared;
        if shared.queue.lock().idle()
            && let Some(_gate) = shared.gate.try_read()
        {
            let _step = exit_step(shared, site);
            return Ok(call(shared.raw.0));
        }
        let deadline = deadline();
        let idle = shared.bell.wait_until(&*shared.runtime, deadline, || {
            shared.queue.lock().idle().then_some(())
        });
        idle.ok_or(Late::NotMade)?;
        let left = deadline.saturating_duration_since(shared.runtime.now());
        let _gate = shared.gate.try_read_for(left).ok_or(Late::NotMade)?;
        let _step = exit_step(shared, site);
        Ok(call(shared.raw.0))
    }

    /// `call`, made on this thread where the call thread is idle and the
    /// gate free now, with no wait: `None` where not.
    #[track_caller]
    pub(crate) fn try_call<T>(&self, call: impl FnOnce(VADisplay) -> T) -> Option<T> {
        let site = Location::caller();
        let shared = &*self.shared;
        if !shared.queue.lock().idle() {
            return None;
        }
        let _gate = shared.gate.try_read()?;
        let _step = exit_step(shared, site);
        Some(call(shared.raw.0))
    }

    /// `call`, a call that may wait for the GPU, made on the call thread
    /// with the gate held exclusively; its answer, waited for until
    /// `deadline`. Past it, [`Late`]: where the call is in the driver,
    /// what it gives once it returns goes to `late` on the thread.
    #[track_caller]
    pub(crate) fn wait_call<T: Send + 'static>(
        &self,
        deadline: MonoTime,
        call: impl FnOnce(VADisplay) -> T + Send + 'static,
        late: impl FnOnce(VADisplay, T) + Send + 'static,
    ) -> Result<T, Late> {
        let site = Location::caller();
        let slot = Arc::new(Slot::new());
        let made = Arc::clone(&slot);
        let make = Box::new(move |raw| {
            if !made.begin() {
                return;
            }
            let value = call(raw);
            if let Some(value) = made.give(value) {
                late(raw, value);
            }
        });
        if !self.order(Order { make, site }) {
            return slot.take().ok_or(Late::NotMade);
        }
        slot.wait_until(&*self.shared.runtime, deadline)
    }

    /// `release`, made now on this thread where the call thread is idle
    /// and the gate free, else ordered on the call thread behind what it
    /// has; never waited for (module docs).
    #[track_caller]
    pub(crate) fn release(&self, release: impl FnOnce(VADisplay) + Send + 'static) {
        let site = Location::caller();
        let shared = &*self.shared;
        let now = shared.queue.lock().idle();
        if now && let Some(_gate) = shared.gate.try_read() {
            let _step = exit_step(shared, site);
            release(shared.raw.0);
            return;
        }
        let make = Box::new(release);
        self.order(Order { make, site });
    }

    /// [`Calls::release`] for a teardown that needs a turn at the driver
    /// (`crate::driver_order`): made now where `turn` is had too, and given
    /// it, else ordered on the call thread, where `wait` waits for one.
    #[cfg(any(windows, test))]
    #[track_caller]
    pub(super) fn release_in_turn<T>(
        &self,
        turn: Option<T>,
        wait: impl FnOnce() -> Option<T> + Send + 'static,
        release: impl FnOnce(VADisplay, Option<T>) + Send + 'static,
    ) {
        let site = Location::caller();
        let shared = &*self.shared;
        if turn.is_some()
            && shared.queue.lock().idle()
            && let Some(_gate) = shared.gate.try_read()
        {
            let _step = exit_step(shared, site);
            release(shared.raw.0, turn);
            return;
        }
        drop(turn);
        shared.queue.lock().turns += 1;
        // No reference that keeps the thread's `Shared`: the order may outlive the display.
        let waits = Arc::downgrade(&self.shared);
        let make = Box::new(move |raw| {
            let turn = wait();
            if let Some(shared) = waits.upgrade() {
                shared.queue.lock().turns -= 1;
                shared.bell.ring();
            }
            release(raw, turn);
        });
        self.order(Order { make, site });
    }

    /// The deadline of the frame in hand on this thread (`super::wait::current`), once each
    /// teardown ordered on the call thread has its turn at the driver, or went on without it. Another
    /// session of the process may have the turn for seconds on a busy host, an encoder being made
    /// among them, and that is no time of the frame's. Each teardown is waited for as long as it may
    /// wait and [`DEVICE_WAIT`] more.
    pub(super) fn due(&self) -> MonoTime {
        let runtime = &*self.shared.runtime;
        #[cfg(any(windows, test))]
        if self.shared.queue.lock().turns != 0 {
            wait::leave_out(runtime, || self.wait_for_turns());
        }
        wait::current_on(runtime)
    }

    /// Waits until no teardown ordered on the call thread waits for its turn, as [`Self::due`] says.
    #[cfg(any(windows, test))]
    fn wait_for_turns(&self) {
        let shared = &*self.shared;
        let mut turns = usize::MAX;
        while turns != 0 {
            let most = (shared.runtime).deadline_in(WAIT_MOST.saturating_add(DEVICE_WAIT));
            let fewer = shared.bell.wait_until(&*shared.runtime, most, || {
                let now = shared.queue.lock().turns;
                (now < turns).then_some(now)
            });
            let Some(now) = fewer else { return };
            turns = now;
        }
    }

    /// The runtime its waits are timed on.
    #[cfg(any(windows, test))]
    pub(super) fn runtime(&self) -> &Arc<dyn Runtime> {
        &self.shared.runtime
    }

    /// Queues `order` on the call thread, starting it where none runs:
    /// `false` where no thread starts, and `order` was made on this thread
    /// instead.
    fn order(&self, order: Order) -> bool {
        let shared = &self.shared;
        let start = {
            let mut queue = shared.queue.lock();
            match queue.thread {
                Thread::None => {
                    drop(queue);
                    let _gate = shared.gate.write();
                    let _step = exit_step(shared, order.site);
                    (order.make)(shared.raw.0);
                    return false;
                }
                Thread::Started => false,
                Thread::NotStarted => {
                    queue.thread = Thread::Started;
                    true
                }
            }
        };
        if start {
            let thread = Arc::clone(shared);
            if let Err(error) = shared
                .runtime
                .spawn(THREAD_NAME, Box::new(move || run(&thread)))
            {
                log::warn!(
                    "no thread {THREAD_NAME} starts, so the VA driver's calls that may wait for \
                     the GPU are made on their callers' threads, with no bound: {error}"
                );
                shared.queue.lock().thread = Thread::None;
                let _gate = shared.gate.write();
                let _step = exit_step(shared, order.site);
                (order.make)(shared.raw.0);
                return false;
            }
        }
        shared.queue.lock().orders.push_back(order);
        shared.bell.ring();
        true
    }
}

/// The call thread: each order in turn, with the gate held exclusively.
/// It lives as long as the display's last handle and what it ordered.
fn run(shared: &Arc<Shared>) {
    loop {
        let order = shared.bell.wait(&*shared.runtime, || {
            let mut queue = shared.queue.lock();
            match queue.orders.pop_front() {
                Some(order) => {
                    queue.running = true;
                    Some(Some(order))
                }
                // The display's last order is its `vaTerminate`, after
                // which no handle orders more.
                None if queue.ending => Some(None),
                None => None,
            }
        });
        let Some(Some(order)) = order else { return };
        {
            let _step = exit_step(shared, order.site);
            let _gate = shared.gate.write();
            (order.make)(shared.raw.0);
        }
        shared.queue.lock().running = false;
        shared.bell.ring();
    }
}

/// A step of the host's exit gate around one call (module docs), on this
/// thread, begun at `site`, the call's caller's: once the process's exit
/// began, the thread parks for good here.
fn exit_step(shared: &Shared, site: &'static Location<'static>) -> ExitStep {
    let Some(step) = shared.runtime.exit_step_at(site) else {
        park_for_good()
    };
    step
}

impl Drop for Calls {
    /// Ends the thread once it has made what it was ordered.
    fn drop(&mut self) {
        self.shared.queue.lock().ending = true;
        self.shared.bell.ring();
    }
}

/// Where a [`Calls::wait_call`]'s answer is, as the caller and the thread
/// see it.
enum State<T> {
    Queued,
    Running,
    Given(T),
    /// The caller left: an order not begun is not made, and one begun
    /// hands its answer to the late hook.
    Left,
}

struct Slot<T> {
    state: Mutex<State<T>>,
    bell: Bell,
}

impl<T> Slot<T> {
    fn new() -> Self {
        Self {
            state: Mutex::new(State::Queued),
            bell: Bell::new(),
        }
    }

    /// Whether the order is to be made: not where its caller has left.
    fn begin(&self) -> bool {
        let mut state = self.state.lock();
        if matches!(*state, State::Queued) {
            *state = State::Running;
            return true;
        }
        false
    }

    /// Gives the caller `value`, or gives it back where the caller has
    /// left.
    fn give(&self, value: T) -> Option<T> {
        let mut state = self.state.lock();
        if matches!(*state, State::Left) {
            return Some(value);
        }
        *state = State::Given(value);
        drop(state);
        self.bell.ring();
        None
    }

    /// The answer, where given.
    fn take(&self) -> Option<T> {
        let mut state = self.state.lock();
        match std::mem::replace(&mut *state, State::Left) {
            State::Given(value) => Some(value),
            other => {
                *state = other;
                None
            }
        }
    }

    /// The answer, waited for until `deadline`: past it the caller leaves.
    fn wait_until(&self, runtime: &dyn Runtime, deadline: MonoTime) -> Result<T, Late> {
        if let Some(value) = self.bell.wait_until(runtime, deadline, || self.take()) {
            return Ok(value);
        }
        let mut state = self.state.lock();
        match std::mem::replace(&mut *state, State::Left) {
            State::Given(value) => Ok(value),
            State::Running => Err(Late::InFlight),
            State::Queued | State::Left => Err(Late::NotMade),
        }
    }
}

#[cfg(test)]
#[cfg(unix)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::mpsc;
    use std::time::Duration;

    use super::super::gated::GatedRuntime;
    use crate::core::runtime::virtual_time::VirtualRuntime;
    use crate::core::runtime::{Rings, StdRuntime, TimedOut};
    use crate::core::sync::{Condvar, MutexGuard};

    use super::*;

    fn calls() -> Calls {
        Calls::new(std::ptr::null_mut(), StdRuntime::shared())
    }

    fn soon() -> MonoTime {
        StdRuntime.deadline_in(Duration::from_millis(30))
    }

    fn later() -> MonoTime {
        StdRuntime.deadline_in(Duration::from_secs(5))
    }

    /// A call that waits until the test sends on the channel this gives,
    /// as a driver's call waits for the GPU.
    fn held<T: Send + 'static>(value: T) -> (mpsc::Sender<()>, impl FnOnce(VADisplay) -> T + Send) {
        let (release, _, call) = held_saying(value);
        (release, call)
    }

    /// [`held`]'s, and a channel the call says on as it begins, so that a
    /// test knows the call thread is in it, where a real deadline only
    /// hopes it is ([`past_the_deadline_in_the_call`]).
    fn held_saying<T: Send + 'static>(
        value: T,
    ) -> (
        mpsc::Sender<()>,
        mpsc::Receiver<()>,
        impl FnOnce(VADisplay) -> T + Send,
    ) {
        let (release, released) = mpsc::channel::<()>();
        let (begun, inside) = mpsc::channel::<()>();
        (release, inside, move |_| {
            let _ = begun.send(());
            let _ = released.recv();
            value
        })
    }

    /// How long a test's caller waits for a call on virtual time
    /// ([`past_the_deadline_in_the_call`]).
    const SOON: Duration = Duration::from_millis(30);

    /// A thread that moves `rt`'s clock [`SOON`] on once the call
    /// [`held_saying`] made is in the driver, or after 5 s: a caller that
    /// waits [`SOON`] for its answer then passes its deadline with the call
    /// in hand, however late the call thread took it. Whether it began.
    fn past_the_deadline_in_the_call(
        rt: &Arc<VirtualRuntime>,
        inside: mpsc::Receiver<()>,
    ) -> std::thread::JoinHandle<bool> {
        let rt = Arc::clone(rt);
        StdRuntime::thread("test-deadline", move || {
            let began = inside.recv_timeout(Duration::from_secs(5)).is_ok();
            rt.advance(SOON);
            began
        })
        .unwrap()
    }

    fn within_5_s(mut ready: impl FnMut() -> bool) -> bool {
        for _ in 0..5000 {
            if ready() {
                return true;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        ready()
    }

    /// std's threads and clock, and steps of the exit gate that record
    /// where each began.
    #[derive(Default)]
    struct Sites(Mutex<Vec<&'static Location<'static>>>);

    impl Runtime for Sites {
        fn spawn(&self, name: &'static str, body: Box<dyn FnOnce() + Send>) -> std::io::Result<()> {
            StdRuntime.spawn(name, body)
        }

        fn now(&self) -> MonoTime {
            StdRuntime.now()
        }

        fn wait_until(
            &self,
            cv: &Condvar,
            rings: &mut MutexGuard<'_, Rings>,
            deadline: MonoTime,
        ) -> TimedOut {
            StdRuntime.wait_until(cv, rings, deadline)
        }

        fn sleep_until(&self, deadline: MonoTime) {
            StdRuntime.sleep_until(deadline);
        }

        fn exit_step_at(&self, site: &'static Location<'static>) -> Option<ExitStep> {
            self.0.lock().push(site);
            Some(ExitStep::default())
        }
    }

    /// Each call's step of the exit gate begins at the call's own site,
    /// made on its caller's thread or ordered on the call thread, so that
    /// an exit that waits for the step names the call, not this module
    #[test]
    fn each_calls_step_begins_where_the_call_was_asked() {
        let sites = Arc::new(Sites::default());
        let calls = Calls::new(std::ptr::null_mut(), Arc::clone(&sites) as Arc<dyn Runtime>);
        let mut asked = Vec::new();
        let (made, at) = (calls.call(later, |_| 1), line!());
        assert_eq!(made, Ok(1));
        asked.push(at);
        let (made, at) = (calls.try_call(|_| 2), line!());
        assert_eq!(made, Some(2));
        asked.push(at);
        asked.push((calls.release(|_| ()), line!()).1);
        let (made, at) = (calls.wait_call(later(), |_| 3, |_, _| ()), line!());
        assert_eq!(made, Ok(3));
        asked.push(at);
        let (release, call) = held(());
        asked.push((calls.wait_call(soon(), call, |_, ()| ()), line!()).1);
        asked.push((calls.release(|_| ()), line!()).1);
        release.send(()).expect("the call waits");
        assert!(within_5_s(|| sites.0.lock().len() == asked.len()));
        let began: Vec<(&str, u32)> = (sites.0.lock().iter())
            .map(|site| (site.file(), site.line()))
            .collect();
        let expected: Vec<(&str, u32)> = asked.iter().map(|&line| (file!(), line)).collect();
        assert_eq!(began, expected);
    }

    #[test]
    fn a_call_that_waits_past_its_deadline_hands_its_answer_to_its_late_hook() {
        let calls = calls();
        let (release, call) = held(7);
        let late = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&late);
        let answer = calls.wait_call(soon(), call, move |_, value| {
            seen.store(value, Ordering::SeqCst);
        });
        assert_eq!(answer, Err(Late::InFlight));
        release.send(()).expect("the call waits");
        assert!(within_5_s(|| late.load(Ordering::SeqCst) == 7));
    }

    #[test]
    fn a_call_on_this_thread_waits_for_the_call_thread_until_its_deadline() {
        let calls = calls();
        // Made at once, the call takes no deadline.
        let at_once = calls.call(|| unreachable!("a deadline taken"), |_| 0);
        assert_eq!(at_once, Ok(0));
        let (release, call) = held(());
        assert_eq!(
            calls.wait_call(soon(), call, |_, ()| {}),
            Err(Late::InFlight)
        );
        let start = StdRuntime.now();
        assert_eq!(calls.call(soon, |_| 1), Err(Late::NotMade));
        let waited = StdRuntime.elapsed_since(start);
        assert!(waited >= Duration::from_millis(25), "{waited:?}");
        assert!(waited < Duration::from_secs(1), "{waited:?}");
        assert_eq!(calls.try_call(|_| 1), None);
        release.send(()).expect("the call waits");
        assert_eq!(calls.call(later, |_| 2), Ok(2));
        assert_eq!(calls.try_call(|_| 3), Some(3));
    }

    #[test]
    fn an_order_its_caller_left_before_it_began_is_never_made() {
        let calls = calls();
        let (release, call) = held(());
        assert_eq!(
            calls.wait_call(soon(), call, |_, ()| {}),
            Err(Late::InFlight)
        );
        let made = Arc::new(AtomicUsize::new(0));
        let making = Arc::clone(&made);
        let late = Arc::clone(&made);
        let behind = calls.wait_call(
            soon(),
            move |_| making.fetch_add(1, Ordering::SeqCst),
            move |_, _| {
                late.fetch_add(10, Ordering::SeqCst);
            },
        );
        assert_eq!(behind, Err(Late::NotMade));
        release.send(()).expect("the call waits");
        assert_eq!(calls.call(later, |_| ()), Ok(()));
        assert_eq!(made.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn a_release_behind_a_call_in_hand_is_made_after_it_and_in_order() {
        let rt = Arc::new(VirtualRuntime::default());
        let calls = Calls::new(std::ptr::null_mut(), Arc::clone(&rt) as Arc<dyn Runtime>);
        let order = Arc::new(Mutex::new(Vec::new()));
        let (release, inside, call) = held_saying(());
        let first = Arc::clone(&order);
        let in_hand = past_the_deadline_in_the_call(&rt, inside);
        assert_eq!(
            calls.wait_call(
                rt.deadline_in(SOON),
                move |raw| {
                    call(raw);
                    first.lock().push("call");
                },
                |_, ()| {}
            ),
            Err(Late::InFlight)
        );
        assert!(in_hand.join().unwrap(), "the call never began");
        for name in ["destroy", "and then"] {
            let order = Arc::clone(&order);
            calls.release(move |_| order.lock().push(name));
        }
        // Room for a release made beside the call to show.
        std::thread::sleep(Duration::from_millis(20));
        assert!(
            order.lock().is_empty(),
            "released while the call was in hand"
        );
        release.send(()).expect("the call waits");
        let later = || rt.deadline_in(Duration::from_secs(5));
        assert_eq!(calls.call(later, |_| ()), Ok(()));
        assert_eq!(*order.lock(), ["call", "destroy", "and then"]);
        // Idle, a release is made at once.
        let now = Arc::clone(&order);
        calls.release(move |_| now.lock().push("now"));
        assert_eq!(order.lock().last(), Some(&"now"));
    }

    #[test]
    fn no_call_on_this_thread_is_in_the_driver_beside_the_call_thread() {
        use std::sync::atomic::AtomicBool;
        let calls = Arc::new(calls());
        // Callers inside, one each; the call thread's count as 1000.
        let inside = Arc::new(AtomicUsize::new(0));
        let crossed = Arc::new(AtomicBool::new(false));
        let enter = |inside: &AtomicUsize, crossed: &AtomicBool, exclusive: bool| {
            let weight = if exclusive { 1000 } else { 1 };
            let before = inside.fetch_add(weight, Ordering::SeqCst);
            if (exclusive && before != 0) || (!exclusive && before >= 1000) {
                crossed.store(true, Ordering::SeqCst);
            }
            std::thread::sleep(Duration::from_micros(200));
            inside.fetch_sub(weight, Ordering::SeqCst);
        };
        std::thread::scope(|scope| {
            for _ in 0..4 {
                let (calls, inside, crossed) = (&calls, &inside, &crossed);
                scope.spawn(move || {
                    for _ in 0..50 {
                        calls
                            .call(later, |_| enter(inside, crossed, false))
                            .expect("made");
                    }
                });
            }
            for _ in 0..50 {
                let (inside, crossed) = (Arc::clone(&inside), Arc::clone(&crossed));
                calls
                    .wait_call(later(), move |_| enter(&inside, &crossed, true), |_, ()| {})
                    .expect("answered");
            }
        });
        assert!(
            !crossed.load(Ordering::SeqCst),
            "a call beside the call thread's"
        );
    }

    #[test]
    fn the_thread_ends_once_its_calls_drop_and_its_orders_are_made() {
        let rt = Arc::new(VirtualRuntime::default());
        let calls = Calls::new(std::ptr::null_mut(), Arc::clone(&rt) as Arc<dyn Runtime>);
        let shared = Arc::downgrade(&calls.shared);
        let (release, inside, call) = held_saying(());
        let in_hand = past_the_deadline_in_the_call(&rt, inside);
        assert_eq!(
            calls.wait_call(rt.deadline_in(SOON), call, |_, ()| {}),
            Err(Late::InFlight)
        );
        assert!(in_hand.join().unwrap(), "the call never began");
        drop(calls);
        // Room for the thread to end in its call to show.
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(shared.strong_count(), 1, "the thread ended in its call");
        release.send(()).expect("the call waits");
        assert!(within_5_s(|| shared.strong_count() == 0));
    }

    /// The child's role in [`no_call_runs_beside_a_drivers_exit_time_destructors`].
    const EXIT_CHILD: &str = "RVG_TEST_CALLS_EXIT_CHILD";

    /// Set by the stand-in for a driver's exit-time destructors.
    static DESTROYED: AtomicBool = AtomicBool::new(false);
    /// The calls that reached the stand-in for the driver.
    static MADE: AtomicUsize = AtomicUsize::new(0);

    /// A driver's exit-time destructors, as one registers them as libva
    /// loads it: before the display's open arms the gate. Each call that
    /// reaches the driver after this would use what it freed.
    extern "C" fn destroy_the_driver() {
        if MADE.load(Ordering::SeqCst) == 0 {
            // SAFETY: ends the process at once, which is the point.
            unsafe { libc::_exit(4) };
        }
        DESTROYED.store(true, Ordering::SeqCst);
        // Room for a call made beside the destructors to show.
        std::thread::sleep(Duration::from_millis(50));
    }

    /// A call of the stand-in driver's: one that would use what the
    /// destructors freed ends the process with 3.
    fn into_the_driver(_raw: VADisplay) {
        if DESTROYED.load(Ordering::SeqCst) {
            // SAFETY: ends the process at once, which is the point.
            unsafe { libc::_exit(3) };
        }
        MADE.fetch_add(1, Ordering::SeqCst);
        std::thread::sleep(Duration::from_micros(200));
    }

    /// A display let go on another thread as the process exits, as a
    /// device's is when its host exits right after releasing it: the
    /// display's releases and calls, made at once on that thread, keep on
    /// as the main thread runs the exit's handlers. With the gate armed as
    /// the driver loads, its hook runs before the driver's destructors and
    /// waits out the call in progress, and the next parks its thread: no
    /// call reaches the driver after its destructors began. Run in a child
    /// process of its own, which exits.
    #[test]
    fn no_call_runs_beside_a_drivers_exit_time_destructors() {
        if std::env::var_os(EXIT_CHILD).is_some() {
            // SAFETY: a plain function that never unwinds.
            assert_eq!(unsafe { libc::atexit(destroy_the_driver) }, 0);
            let runtime: Arc<dyn Runtime> = Arc::new(GatedRuntime);
            runtime.arm_exit();
            let calls = Calls::new(std::ptr::null_mut(), runtime);
            StdRuntime::thread("test-exit-calls", move || {
                loop {
                    calls.release(into_the_driver);
                    let _ = calls.call(soon, into_the_driver);
                    let _ = calls.try_call(into_the_driver);
                }
            })
            .expect("a thread");
            assert!(within_5_s(|| MADE.load(Ordering::SeqCst) > 10));
            std::process::exit(0);
        }
        let name = "vaapi::va::calls::tests::no_call_runs_beside_a_drivers_exit_time_destructors";
        for _ in 0..20 {
            let status = std::process::Command::new(std::env::current_exe().expect("the test"))
                .args(["--exact", name, "--nocapture", "--test-threads=1"])
                .env(EXIT_CHILD, "1")
                .status()
                .expect("a child");
            assert!(
                status.success(),
                "a call reached the driver beside its destructors (3), or none before (4): {status:?}"
            );
        }
    }
}
