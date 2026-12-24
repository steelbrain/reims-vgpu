//! What has Windows connect a radio and end its connection, on a thread of its own.
//!
//! Both calls may wait for the try before: with a driver that had failed in one join, Windows began
//! the next 23 s after macOS had given it up (**measured**, on Windows 11). The radio's thread is to
//! answer the guest meanwhile, so it leaves the calls to this one, and of what it asks before Windows
//! has begun with it the last alone counts: a connect ends the connection there is by itself.

use std::io;
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, Sender};

use parking_lot::Mutex;

use super::super::host::{now, thread};
use super::Tell;
use super::calls::{Act, Acted, Code, Id, Notice};

/// What Windows is to do with the radio `radio`, and by which number it is answered.
pub(super) struct Task {
    pub(super) radio: Id,
    pub(super) act: Act,
    pub(super) number: u32,
}

/// The thread. It ends once this is dropped and Windows is done with what it is at.
pub(super) struct Acts {
    /// What the thread has not begun.
    next: Arc<Mutex<Option<Task>>>,
    told: Sender<()>,
}

impl Acts {
    /// The thread, on which `make` gives what makes the calls; `tell` hears what came of each.
    pub(super) fn start<F>(
        make: impl FnOnce() -> F + Send + 'static,
        tell: Tell,
    ) -> io::Result<Acts>
    where
        F: FnMut(Id, &Act) -> Result<(), Code>,
    {
        let (told, hears) = mpsc::channel();
        let next = Arc::default();
        let takes = Arc::clone(&next);
        thread("reims-vgpu.station-wlan-act", move || {
            run(make(), &hears, &takes, &tell);
        })?;
        Ok(Acts { next, told })
    }

    /// Has the thread do `task`, in the place of one it has not begun.
    pub(super) fn put(&self, task: Task) {
        *self.next.lock() = Some(task);
        // The thread outlives this.
        let _ = self.told.send(());
    }
}

fn run(
    mut carry_out: impl FnMut(Id, &Act) -> Result<(), Code>,
    hears: &Receiver<()>,
    next: &Mutex<Option<Task>>,
    tell: &Tell,
) {
    while hears.recv().is_ok() {
        let task = next.lock().take();
        let Some(Task { radio, act, number }) = task else {
            continue; // done with the one before
        };
        let began = now();
        let result = carry_out(radio, &act);
        let acted = Acted {
            number,
            name: act.name(),
            took: now().duration_since(began),
            result,
        };
        tell(radio, Notice::Acted(acted));
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::Secret;
    use super::super::calls::BAD_PROFILE;
    use super::*;

    /// Windows takes its time for a join: who asks waits for nothing, and of what is asked
    /// meanwhile Windows is asked the last alone
    #[test]
    fn a_call_that_waits_keeps_nobody() {
        let (heard, hears) = mpsc::channel();
        let tell: Tell = Arc::new(move |radio, notice| {
            let _ = heard.send((radio, notice));
        });
        let (begins, begun) = mpsc::channel();
        let (free, waits) = mpsc::channel::<()>();
        let make = move || {
            move |_, act: &Act| {
                begins.send(act.name()).unwrap();
                match act {
                    Act::End => Ok(()),
                    _ => {
                        waits.recv().unwrap();
                        Err(BAD_PROFILE)
                    }
                }
            }
        };
        let acts = Acts::start(make, tell).unwrap();
        let put = |act: Act, number: u32| {
            acts.put(Task {
                radio: 9,
                act,
                number,
            });
        };
        put(Act::By("one".into()), 1);
        assert_eq!(begun.recv(), Ok("a join by a saved profile"));
        put(Act::ByNew(Secret::new(b"two")), 2);
        put(Act::End, 3);
        assert!(hears.try_recv().is_err(), "Windows is still at the first");
        free.send(()).unwrap();
        for answer in [(1, Err(BAD_PROFILE)), (3, Ok(()))] {
            let Ok((9, Notice::Acted(acted))) = hears.recv() else {
                panic!("no answer");
            };
            assert_eq!((acted.number, acted.result), answer);
        }
        drop(acts);
        assert!(hears.recv().is_err(), "the thread has ended");
        assert_eq!(begun.recv(), Ok("the end of a connection"));
        assert!(begun.recv().is_err(), "the second was not begun");
    }
}
