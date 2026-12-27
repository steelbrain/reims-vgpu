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

/// What executes acts and profile deletions on the worker thread, serialized in order.
pub(super) trait Runner {
    fn act(&mut self, radio: Id, act: &Act) -> Result<(), Code>;
    fn forget(&mut self, _radio: Id, _profile: &str) {}
    fn cleanup(&mut self) {}
}

#[derive(Default)]
struct Queue {
    /// What the thread has not begun.
    next: Option<Task>,
    /// Profiles to delete on the worker thread before starting the next act.
    forgets: Vec<(Id, String)>,
}

/// The thread. It ends once this is dropped and Windows is done with what it is at.
pub(super) struct Acts {
    queue: Arc<Mutex<Queue>>,
    told: Sender<()>,
}

impl Acts {
    /// The thread, on which `make` gives what makes the calls; `tell` hears what came of each.
    pub(super) fn start<R>(
        make: impl FnOnce() -> R + Send + 'static,
        tell: Tell,
    ) -> io::Result<Acts>
    where
        R: Runner,
    {
        let (told, hears) = mpsc::channel();
        let queue = Arc::default();
        let takes = Arc::clone(&queue);
        thread("reims-vgpu.station-wlan-act", move || {
            run(make(), &hears, &takes, &tell);
        })?;
        Ok(Acts { queue, told })
    }

    /// Has the thread do `task`, in the place of one it has not begun.
    pub(super) fn put(&self, task: Task) {
        self.queue.lock().next = Some(task);
        // The thread outlives this.
        let _ = self.told.send(());
    }

    /// Cancels an unstarted [`Act::ByNew`] for `(radio, profile)` if queued, and schedules
    /// deleting that profile on the worker thread after any in-flight act finishes.
    pub(super) fn forget(&self, radio: Id, profile: &str) {
        let mut q = self.queue.lock();
        if let Some(Task {
            radio: r,
            act: Act::ByNew(xml),
            ..
        }) = &q.next
            && *r == radio
            && super::profile::profile_name_from_xml(xml.bytes()).as_deref() == Some(profile)
        {
            q.next = None;
        }
        if !q.forgets.iter().any(|(r, p)| *r == radio && p == profile) {
            q.forgets.push((radio, profile.to_owned()));
        }
        drop(q);
        let _ = self.told.send(());
    }
}

fn drain_forgets(runner: &mut impl Runner, queue: &Mutex<Queue>) {
    loop {
        let pending = std::mem::take(&mut queue.lock().forgets);
        if pending.is_empty() {
            return;
        }
        for (radio, profile) in pending {
            runner.forget(radio, &profile);
        }
    }
}

fn run(mut runner: impl Runner, hears: &Receiver<()>, queue: &Mutex<Queue>, tell: &Tell) {
    while hears.recv().is_ok() {
        drain_forgets(&mut runner, queue);
        let task = queue.lock().next.take();
        if let Some(Task { radio, act, number }) = task {
            let began = now();
            let result = runner.act(radio, &act);
            let acted = Acted {
                number,
                name: act.name(),
                took: now().duration_since(began),
                result,
            };
            tell(radio, Notice::Acted(acted));
        }
        drain_forgets(&mut runner, queue);
    }
    drain_forgets(&mut runner, queue);
    runner.cleanup();
}

#[cfg(test)]
mod tests {
    use super::super::super::Secret;
    use super::super::calls::BAD_PROFILE;
    use super::*;

    struct FnRunner<F>(F);
    impl<F: FnMut(Id, &Act) -> Result<(), Code>> Runner for FnRunner<F> {
        fn act(&mut self, radio: Id, act: &Act) -> Result<(), Code> {
            (self.0)(radio, act)
        }
    }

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
            FnRunner(move |_, act: &Act| {
                begins.send(act.name()).unwrap();
                match act {
                    Act::End => Ok(()),
                    _ => {
                        waits.recv().unwrap();
                        Err(BAD_PROFILE)
                    }
                }
            })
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

    /// `forget` runs strictly after an in-flight `ByNew` and cancels a matching unstarted `ByNew`,
    /// never dropped by a subsequent `put`.
    #[test]
    fn forget_serializes_after_inflight_and_cancels_unstarted() {
        struct LogRunner {
            begins: Sender<String>,
            waits: Receiver<()>,
            events: Arc<Mutex<Vec<String>>>,
        }
        impl Runner for LogRunner {
            fn act(&mut self, _: Id, act: &Act) -> Result<(), Code> {
                let label = act.name().to_owned();
                let _ = self.begins.send(label.clone());
                self.events.lock().push(format!("act:{label}"));
                if matches!(act, Act::ByNew(_)) {
                    let _ = self.waits.recv();
                }
                Ok(())
            }
            fn forget(&mut self, _: Id, profile: &str) {
                self.events.lock().push(format!("forget:{profile}"));
            }
            fn cleanup(&mut self) {
                self.events.lock().push("cleanup".to_owned());
            }
        }

        let (heard, hears) = mpsc::channel();
        let tell: Tell = Arc::new(move |radio, notice| {
            let _ = heard.send((radio, notice));
        });
        let (begins, begun) = mpsc::channel();
        let (free, waits) = mpsc::channel::<()>();
        let events: Arc<Mutex<Vec<String>>> = Arc::default();
        let ev = Arc::clone(&events);
        let acts = Acts::start(
            move || LogRunner {
                begins,
                waits,
                events: ev,
            },
            tell,
        )
        .unwrap();

        acts.put(Task {
            radio: 9,
            act: Act::ByNew(Secret::new(b"<WLANProfile><name>Loft</name></WLANProfile>")),
            number: 1,
        });
        assert_eq!(begun.recv(), Ok("a join by a new profile".to_owned()));

        // Queue a second ByNew and immediately cancel/forget it alongside forgetting the in-flight
        // one, then enqueue Act::End; neither forget may be lost.
        acts.put(Task {
            radio: 9,
            act: Act::ByNew(Secret::new(b"<WLANProfile><name>Shed</name></WLANProfile>")),
            number: 2,
        });
        acts.forget(9, "Shed");
        acts.forget(9, "Loft");
        acts.put(Task {
            radio: 9,
            act: Act::End,
            number: 3,
        });

        free.send(()).unwrap();
        let _ = hears.recv().unwrap(); // #1
        let _ = hears.recv().unwrap(); // #3 (Shed #2 was cancelled!)
        drop(acts);
        assert!(hears.recv().is_err(), "worker exited cleanly");

        let log = events.lock().clone();
        assert_eq!(
            log,
            vec![
                "act:a join by a new profile",
                "forget:Shed",
                "forget:Loft",
                "act:the end of a connection",
                "cleanup",
            ]
        );
    }
}
