//! `spawn_named` (a named thread of core's) and the "our thread" marker the panic hook reads.
//!
//! Core asks the platform's `Threads` for the threads it runs on (D35): named threads here,
//! and each serial queue's worker (`work::queue`). This wrapper adds what such a thread needs:
//! the "ours" mark the panic hook reads (6.5), the thread's own last-resort pool, and, in tests,
//! the creator's death slot. Its body starts with no handler.

use std::cell::{Cell, RefCell};
use std::marker::PhantomData;
use std::mem::ManuallyDrop;
use std::time::Duration;

use crate::core::platform::os::Threads;
use crate::core::sync::{Condvar, Mutex};

thread_local! {
    static OURS: Cell<bool> = const { Cell::new(false) };
    /// Whether the thread did [`register_thread_locals`].
    static REGISTERED: Cell<bool> = const { Cell::new(false) };
    /// The name of the work a thread that stood ready took up ([`Named`]), empty on every other.
    static NAME: ManuallyDrop<RefCell<String>> =
        const { ManuallyDrop::new(RefCell::new(String::new())) };
}

/// Has the calling thread use, once and now, each thread-local variable with a destructor that it
/// may use later: parking_lot's, for a thread's first wait on a lock or a condition; std's, for its
/// first on a channel; and on Linux the one that gives the thread's whole name back
/// (`crate::os::register_thread_name`).
///
/// glibc keeps such a destructor, at the first use, under the lock a `dlopen` holds until it has
/// read its library from the disk (**read**, `__cxa_thread_atexit_impl`), on any thread, a new one
/// or not. So each thread of ours does this as it starts ([`become_ours`]), and each of the host's
/// and the runtime's as it first enters the library ([`enter_ours`]), rather than in the middle of
/// what a guest waits for. A thread-local variable of ours has no destructor: what a scope puts in
/// it the scope takes out again, and `cargo xtask check` refuses another.
fn register_thread_locals() {
    if REGISTERED.replace(true) {
        return;
    }
    let lock = Mutex::new(());
    // parking_lot takes the thread's own data up before it looks at the deadline, long past here.
    let _ = Condvar::new().wait_for(&mut lock.lock(), Duration::ZERO);
    // And std the thread's own context, for a channel with no room, whose sender still lives.
    let (_sender, receiver) = std::sync::mpsc::sync_channel::<()>(0);
    let _ = receiver.recv_timeout(Duration::ZERO);
    #[cfg(target_os = "linux")]
    crate::os::register_thread_name();
}

/// The calling thread's name: its work's, on a thread that stood ready ([`super::standby`]), whose
/// own std's `Thread::name` answers.
pub fn thread_name() -> Option<String> {
    let work = NAME.with(|name| name.borrow().clone());
    match work.is_empty() {
        true => std::thread::current().name().map(str::to_owned),
        false => Some(work),
    }
}

/// A thread that stood ready has its work's name until this drops ([`thread_name`]), for the system
/// and the pacing line too.
pub(super) struct Named(PhantomData<*const ()>);

impl Named {
    /// The calling thread takes `name`.
    pub(super) fn take(name: String) -> Named {
        crate::os::name_this_thread(&name);
        NAME.with(|own| own.replace(name));
        Named(PhantomData)
    }
}

impl Drop for Named {
    fn drop(&mut self) {
        NAME.with(|own| own.take());
    }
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
    register_thread_locals();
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

/// Starts a std thread named `name` that may call a driver, with [`DRIVER_STACK`]: what the
/// device's make starts, and work no guest waits for. Its birth can wait for the disk, so work a
/// guest may wait for goes to [`super::standby::start`]. `clippy.toml` refuses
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
/// [`Threads::spawn`], whose body runs marked as ours, with the thread's last-resort real pool,
/// which is popped once `body` returns ([`crate::core::work::pool::drain_thread_end`]).
pub fn spawn_named(
    threads: &dyn Threads,
    name: &'static str,
    stack_size: usize,
    body: impl FnOnce() + Send + 'static,
) {
    let slot = TestSlot::current();
    let run = move || {
        crate::core::work::pool::drain_idle();
        body();
        crate::core::work::pool::drain_thread_end();
    };
    threads.spawn(
        name,
        stack_size,
        Box::new(move || {
            become_ours();
            slot.run(run);
        }),
    );
}

/// Marks the current thread, for its whole life, as ours (6.5): a named thread, a queue's worker and a
/// timer's thread.
pub fn become_ours() {
    register_thread_locals();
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

    /// Spawns detached std threads with at least a driver's stack.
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
        spawn_named(&StdThreads, "reims-vgpu.test", STACK, move || {
            let name = std::thread::current().name().map(str::to_owned);
            let _ = tx.send((is_our_thread(), name));
        });
        let got = rx.recv().ok();
        assert_eq!(got, Some((true, Some("reims-vgpu.test".to_string()))));
        assert!(!is_our_thread());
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
                spawn_named(&StdThreads, "reims-vgpu.test", STACK, || {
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
