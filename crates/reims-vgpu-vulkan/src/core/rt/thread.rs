//! `spawn_named` (a named thread of core's) and the "our thread" marker the panic hook reads.
//!
//! Core asks the platform's `Threads` for the threads it runs on (D35): named threads here,
//! and each serial queue's worker (`rt::queue`). This wrapper adds what such a thread needs:
//! the "ours" mark the panic hook reads (6.5), the thread's own last-resort pool, and, in tests,
//! the creator's death slot. Its body starts with no handler.

use std::cell::Cell;
use std::marker::PhantomData;

use crate::core::platform::os::Threads;

thread_local! {
    static OURS: Cell<bool> = const { Cell::new(false) };
}

/// Whether the current thread is ours (a named thread, a queue's worker, or inside an `rvg_`
/// entry point). The panic hook aborts before unwinding on such a thread (6.5).
pub fn is_our_thread() -> bool {
    OURS.with(Cell::get)
}

/// Marks the current thread as ours until the guard drops (every `rvg_` entry point, 6.5).
/// Nesting restores the previous mark. Thread-bound (`!Send`).
#[derive(Debug)]
pub struct OursGuard {
    prev: bool,
    _not_send: PhantomData<*const ()>,
}

/// Enters an "ours" region on this thread.
pub fn enter_ours() -> OursGuard {
    let prev = OURS.with(|o| o.replace(true));
    OursGuard {
        prev,
        _not_send: PhantomData,
    }
}

impl Drop for OursGuard {
    fn drop(&mut self) {
        let prev = self.prev;
        OURS.with(|o| o.set(prev));
    }
}

/// The stack of each of our threads that may call a driver (VA-API, NVDEC, Vulkan and its shader
/// compiler), the platform's runtime among its callers, or let go of the last hold of something a
/// driver made: 8 MiB, what Linux gives a process's main thread, where a driver mostly runs.
/// A driver keeps what it likes on its caller's stack, and one that needs more than it finds
/// ends the process. It is address space until a call uses it. Every serial queue's worker has
/// it, a video session's threads among them.
pub const DRIVER_STACK: usize = 8 << 20;

/// Starts a std thread named `name` that may call a driver, with [`DRIVER_STACK`]: the
/// device's and its decoder's threads, their pools' and the compiles'. `clippy.toml` refuses
/// `std::thread::Builder` elsewhere, so a thread with less says at its start why no driver runs
/// on it. It is ours for its life, so a panic of `body`'s outside a refusal scope ends the
/// process (6.5): a thread gone alone would leave what waits on it waiting for good.
#[expect(
    clippy::disallowed_types,
    reason = "the one start of a std thread for a driver"
)]
pub fn spawn_driver<T: Send + 'static>(
    name: impl Into<String>,
    body: impl FnOnce() -> T + Send + 'static,
) -> std::io::Result<std::thread::JoinHandle<T>> {
    std::thread::Builder::new()
        .name(name.into())
        .stack_size(DRIVER_STACK)
        .spawn(move || {
            become_ours();
            body()
        })
}

/// Runs `body`, which may call a driver, on a thread of its own named `name`, with
/// [`DRIVER_STACK`], and waits for it: for work on a stack of the host's, whose size is not
/// ours. A panic goes on here.
#[expect(clippy::disallowed_types, reason = "it has a driver's stack")]
pub fn on_driver_stack<T: Send>(name: &str, body: impl FnOnce() -> T + Send) -> std::io::Result<T> {
    std::thread::scope(|scope| {
        let thread = std::thread::Builder::new()
            .name(name.to_owned())
            .stack_size(DRIVER_STACK)
            .spawn_scoped(scope, body)?;
        Ok((thread.join()).unwrap_or_else(|panic| std::panic::resume_unwind(panic)))
    })
}

/// A detached thread named `name` with `stack_size` bytes of stack, from the platform's
/// [`Threads::spawn`], whose body runs marked as ours, with the thread's
/// last-resort real pool. The thread ends in this order: `body` returns, the pool is popped
/// ([`crate::core::rt::pool::drain_thread_end`]), and then `target` is dropped, on the thread.
pub fn spawn_named(
    threads: &dyn Threads,
    name: &'static str,
    stack_size: usize,
    target: Box<dyn std::any::Any + Send>,
    body: impl FnOnce() + Send + 'static,
) {
    #[cfg(any(test, feature = "testkit"))]
    let slot = crate::core::testkit::capture::current_slot();
    // The target's release is the thread's too: a death there reaches the test's slot.
    #[cfg(any(test, feature = "testkit"))]
    let target: Box<dyn std::any::Any + Send> = Box::new(InSlot {
        slot: slot.clone(),
        value: Some(target),
    });
    let run = move || {
        crate::core::rt::pool::drain_idle();
        body();
        crate::core::rt::pool::drain_thread_end();
    };
    threads.spawn(
        name,
        stack_size,
        Box::new(move || {
            become_ours();
            #[cfg(any(test, feature = "testkit"))]
            crate::core::testkit::capture::with_slot(slot, run);
            #[cfg(not(any(test, feature = "testkit")))]
            run();
            drop(target);
        }),
    );
}

/// A value dropped with a test's death slot current (`spawn_named`'s target).
#[cfg(any(test, feature = "testkit"))]
struct InSlot {
    slot: Option<std::sync::Arc<crate::core::testkit::capture::DeathSlot>>,
    value: Option<Box<dyn std::any::Any + Send>>,
}

#[cfg(any(test, feature = "testkit"))]
impl Drop for InSlot {
    fn drop(&mut self) {
        let value = self.value.take();
        crate::core::testkit::capture::with_slot(self.slot.take(), move || drop(value));
    }
}

/// Marks the current thread, for its whole life, as ours (6.5): a named thread, a queue's worker and a
/// timer's thread.
pub fn become_ours() {
    OURS.with(|o| o.set(true));
}

/// The death slot of the test that asked for a piece of work, which goes with the work to the
/// thread that runs it: a death there reaches that test. Nothing outside tests.
#[derive(Clone, Default)]
pub(crate) struct TestSlot(
    #[cfg(any(test, feature = "testkit"))]
    Option<std::sync::Arc<crate::core::testkit::capture::DeathSlot>>,
);

impl TestSlot {
    /// This thread's.
    pub(crate) fn current() -> TestSlot {
        TestSlot(
            #[cfg(any(test, feature = "testkit"))]
            crate::core::testkit::capture::current_slot(),
        )
    }

    /// Runs `f` with it.
    pub(crate) fn run<R>(self, f: impl FnOnce() -> R) -> R {
        #[cfg(any(test, feature = "testkit"))]
        return crate::core::testkit::capture::with_slot(self.0, f);
        #[cfg(not(any(test, feature = "testkit")))]
        f()
    }
}

#[cfg(test)]
pub(crate) mod test_threads {
    //! `Threads` over `std::thread` for this module's and its siblings' tests.

    use std::sync::Arc;

    use crate::core::platform::os::Threads;

    /// Spawns detached std threads: named ones with the requested stack, and unnamed queue
    /// workers.
    #[derive(Debug, Default)]
    pub(crate) struct StdThreads;

    impl Threads for StdThreads {
        fn spawn(&self, name: &'static str, stack_size: usize, body: Box<dyn FnOnce() + Send>) {
            #[allow(clippy::disallowed_methods)] // test Threads: no Objective-C runs here (4.5)
            let r = std::thread::Builder::new()
                .name(name.into())
                .stack_size(stack_size.max(8 << 20))
                .spawn(body);
            assert!(r.is_ok());
        }

        fn spawn_worker(&self, _label: &'static str, body: Box<dyn FnOnce() + Send>) {
            #[allow(clippy::disallowed_methods)] // test Threads: no Objective-C runs here (4.5)
            let r = std::thread::Builder::new().stack_size(8 << 20).spawn(body);
            assert!(r.is_ok());
        }

        fn handle(&self) -> Arc<dyn Threads> {
            Arc::new(StdThreads)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::test_threads::StdThreads;
    use super::*;
    use std::sync::mpsc;

    /// A named thread's stack in these tests.
    const STACK: usize = DRIVER_STACK;

    /// Work handed over from a thread of 256 KiB uses 5 MiB of stack, borrows what its caller
    /// has, and answers it
    #[test]
    #[allow(clippy::disallowed_methods)] // a test's own thread, with a small stack
    fn work_on_a_drivers_stack_outgrows_its_callers() {
        let caller = std::thread::Builder::new()
            .stack_size(256 * 1024)
            .spawn(|| {
                let add = String::from("four");
                on_driver_stack("reims-vgpu.test", || {
                    let frame = [1u8; 5 << 20];
                    std::hint::black_box(&frame)
                        .iter()
                        .filter(|&&b| b == 1)
                        .count()
                        + add.len()
                })
            })
            .unwrap();
        assert_eq!(caller.join().unwrap().unwrap(), (5 << 20) + 4);
    }

    /// The spawned body is ours and named
    #[test]
    fn spawned_thread_is_ours() {
        let (tx, rx) = mpsc::channel();
        spawn_named(
            &StdThreads,
            "reims-vgpu.test",
            STACK,
            Box::new(()),
            move || {
                let name = std::thread::current().name().map(str::to_owned);
                let _ = tx.send((is_our_thread(), name));
            },
        );
        let got = rx.recv().ok();
        assert_eq!(got, Some((true, Some("reims-vgpu.test".to_string()))));
        assert!(!is_our_thread());
    }

    /// Sends its name when dropped.
    struct Tell(&'static str, mpsc::Sender<(&'static str, bool)>);

    impl Drop for Tell {
        fn drop(&mut self) {
            let _ = self.1.send((self.0, is_our_thread()));
        }
    }

    /// The thread's end: the body returns, and only then is the target dropped, on
    /// the thread
    #[test]
    fn the_thread_drops_its_target_after_its_body() {
        let (tx, rx) = mpsc::channel();
        let t2 = tx.clone();
        spawn_named(
            &StdThreads,
            "reims-vgpu.test",
            STACK,
            Box::new(Tell("target", tx)),
            move || {
                let _ = t2.send(("body", is_our_thread()));
            },
        );
        let got: Vec<_> = (0..2).map_while(|_| rx.recv().ok()).collect();
        assert_eq!(got, [("body", true), ("target", true)]);
    }

    /// A death in the target's release lands in the creator's slot
    #[test]
    fn death_in_the_targets_release_is_captured() {
        struct Dies;
        impl Drop for Dies {
            fn drop(&mut self) {
                crate::core::testkit::capture::die(
                    crate::core::raise::death::DeathKind::Abort,
                    "named",
                )
            }
        }
        crate::core::testkit::capture::expect_death(
            crate::core::raise::death::DeathSite {
                kind: crate::core::raise::death::DeathKind::Abort,
                file: "named",
                line: 0,
            },
            || {
                spawn_named(&StdThreads, "reims-vgpu.test", STACK, Box::new(Dies), || {});
                loop {
                    std::thread::park();
                }
            },
        );
    }

    /// `enter_ours` nests and restores
    #[test]
    fn ours_guard_nests() {
        assert!(!is_our_thread());
        {
            let _a = enter_ours();
            assert!(is_our_thread());
            {
                let _b = enter_ours();
                assert!(is_our_thread());
            }
            assert!(is_our_thread());
        }
        assert!(!is_our_thread());
    }

    /// A death on a spawned thread lands in the creator's slot
    #[test]
    fn death_on_spawned_thread_is_captured() {
        crate::core::testkit::capture::expect_death(
            crate::core::raise::death::DeathSite {
                kind: crate::core::raise::death::DeathKind::Abort,
                file: "named",
                line: 0,
            },
            || {
                spawn_named(&StdThreads, "reims-vgpu.test", STACK, Box::new(()), || {
                    crate::core::testkit::capture::die(
                        crate::core::raise::death::DeathKind::Abort,
                        "named",
                    )
                });
                loop {
                    std::thread::park();
                }
            },
        );
    }
}
