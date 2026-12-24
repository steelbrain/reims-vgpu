//! `Threads` over `std::thread`: `FakeThreads`.

use std::sync::Arc;

use crate::core::platform::os::Threads;
use crate::core::sync::Mutex;

/// `Threads` over `std::thread`: no Objective-C runs on a fake thread, so a Rust thread base is
/// harmless here (4.5). Each start is recorded `(name, stack size)`.
#[derive(Clone, Default)]
pub struct FakeThreads {
    inner: Arc<Inner>,
}

#[derive(Default)]
struct Inner {
    spawned: Mutex<Vec<(&'static str, usize)>>,
}

impl std::fmt::Debug for FakeThreads {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FakeThreads")
            .field("spawned", &*self.inner.spawned.lock())
            .finish_non_exhaustive()
    }
}

impl FakeThreads {
    /// Every start so far, in order.
    pub fn spawned(&self) -> Vec<(&'static str, usize)> {
        self.inner.spawned.lock().clone()
    }
}

/// A detached std thread; a refused spawn dies as the system's refusal would end the process.
fn spawn_std(name: &'static str, stack_size: usize, body: Box<dyn FnOnce() + Send>) {
    // The fake's threads carry no Objective-C, so a std thread is allowed (4.5, 17.4). The
    // stack gets headroom: the unoptimised test build needs more than 512 KiB.
    let b = std::thread::Builder::new()
        .name(name.to_owned())
        .stack_size(stack_size.max(8 << 20));
    #[allow(clippy::disallowed_methods)] // see above
    let r = b.spawn(body);
    if r.is_err() {
        crate::core::testkit::capture::die(
            crate::core::raise::death::DeathKind::Abort,
            "testkit/threads.rs",
        )
    }
}

impl Threads for FakeThreads {
    fn spawn(&self, name: &'static str, stack_size: usize, body: Box<dyn FnOnce() + Send>) {
        self.inner.spawned.lock().push((name, stack_size));
        spawn_std(name, stack_size, body);
    }

    fn handle(&self) -> Arc<dyn Threads> {
        Arc::new(self.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    /// Threads are named and recorded
    #[test]
    fn threads() {
        let th = FakeThreads::default();
        let (tx, rx) = mpsc::channel();
        th.spawn(
            "reims-vgpu.test",
            512 * 1024,
            Box::new(move || {
                let _ = tx.send(std::thread::current().name().map(str::to_owned));
            }),
        );
        assert_eq!(rx.recv().unwrap(), Some("reims-vgpu.test".to_string()));
        assert_eq!(th.spawned(), vec![("reims-vgpu.test", 512 * 1024)]);
    }

    /// A queue's worker is named after its queue and has a driver's stack
    #[test]
    fn a_queues_worker_is_named_after_its_queue() {
        let th = FakeThreads::default();
        let queue = crate::core::work::SerialQueue::new(&th, "reims-vgpu.test-queue");
        let (tx, rx) = mpsc::channel();
        queue.exec_async(move || {
            let _ = tx.send(std::thread::current().name().map(str::to_owned));
        });
        assert_eq!(rx.recv().unwrap().as_deref(), Some("reims-vgpu.test-queue"));
        let stack = crate::core::work::DRIVER_STACK;
        assert_eq!(th.spawned(), [("reims-vgpu.test-queue", stack)]);
    }
}
