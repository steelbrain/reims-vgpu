//! One wake for a CUDA stream's copies on Windows.
//!
//! The first sleep of a poll for an incomplete copy may outlast the copy itself.
//! Ask the stream to wake the waiter when it reaches the copies. The callback
//! carries a number. It neither touches CUDA nor owns any of the picture.
//! A context error can suppress the callback. A short timeout, a failed
//! enqueue or an older driver leaves the usual stream query in charge.
//!
//! With the Windows hardware decoder on an RTX 5080, a requested 100 us
//! sleep between stream queries typically took 520 us. The median call
//! that queued both planes of a 1024 by 1024 picture took about 12 us.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use crate::core::runtime::{Answerer, MonoTime, Runtime, answer};
use crate::core::sync::Mutex;

use super::{Stream, ffi};

/// The longest the waiter relies on a notification before asking the
/// driver again. The picture's deadline still takes precedence.
#[cfg_attr(not(windows), allow(dead_code))]
const NOTIFY_FOR: Duration = Duration::from_millis(1);

// A driver may call back before the enqueue returns, after the deadline,
// or never. There is one entry per live wait. A late wake can never name
// a newer wait. No lock is held over an enqueue or a wake.
static NEXT: AtomicUsize = AtomicUsize::new(1);
static PENDING: Mutex<BTreeMap<usize, Answerer<()>>> = Mutex::new(BTreeMap::new());

extern "system" fn reached(data: *mut c_void) {
    let signal = PENDING.lock().remove(&data.addr());
    if let Some(signal) = signal {
        signal.give(());
    }
}

fn listen(
    runtime: &dyn Runtime,
    deadline: MonoTime,
    enqueue: impl FnOnce(*mut c_void) -> bool,
) -> bool {
    if runtime.now() >= deadline {
        return false;
    }
    let Ok(id) = NEXT.try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1)) else {
        return false;
    };
    let (signal, ready) = answer();
    PENDING.lock().insert(id, signal);
    if enqueue(std::ptr::without_provenance_mut(id)) && ready.wait_until(runtime, deadline).is_ok()
    {
        return true;
    }
    let abandoned = PENDING.lock().remove(&id);
    drop(abandoned);
    false
}

impl Stream {
    /// An optional wake ahead of the next stream query. The caller holds
    /// the stream's context current until the query and unmap.
    #[cfg(windows)]
    pub(crate) fn wake_for_copy(&self, runtime: &dyn Runtime, deadline: MonoTime) {
        self.listen_for_tail(runtime, runtime.deadline_in(NOTIFY_FOR).min(deadline));
    }

    fn listen_for_tail(&self, runtime: &dyn Runtime, deadline: MonoTime) -> bool {
        let Some(f) = &self.gpu.cuda().notify else {
            return false;
        };
        listen(runtime, deadline, |number| {
            // SAFETY: the stream is live on its current context. CUDA hands
            // the opaque number back unchanged. Neither side dereferences it.
            let result = unsafe { (f.cuLaunchHostFunc)(self.raw(), reached, number) };
            result == ffi::CUDA_SUCCESS
        })
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use std::sync::Arc;

    use crate::core::runtime::StdRuntime;
    use crate::core::runtime::virtual_time::VirtualRuntime;
    use crate::nvidia::cuda::{Gpu, GpuSelector};

    use super::*;

    #[test]
    fn a_notification_can_arrive_during_enqueue() {
        assert!(listen(&StdRuntime, MonoTime::END, |id| {
            assert!(PENDING.lock().contains_key(&id.addr()));
            reached(id);
            assert!(!PENDING.lock().contains_key(&id.addr()));
            true
        }));
    }

    #[test]
    fn a_late_wake_cannot_take_another_wait() {
        for accepted in [true, false] {
            let clock = VirtualRuntime::default();
            let saved = Cell::new(std::ptr::null_mut());
            let deadline = clock.deadline_in(NOTIFY_FOR);
            assert!(!listen(&clock, deadline, |id| {
                saved.set(id);
                clock.advance(NOTIFY_FOR);
                accepted
            }));
            assert_eq!(clock.looks(), u64::from(accepted));
            assert!(!saved.get().is_null());
            assert!(!PENDING.lock().contains_key(&saved.get().addr()));
            assert!(listen(&StdRuntime, MonoTime::END, |id| {
                assert_ne!(id, saved.get());
                reached(saved.get());
                assert!(PENDING.lock().contains_key(&id.addr()));
                reached(id);
                true
            }));
        }
    }

    #[test]
    fn no_notification_is_ordered_past_the_deadline() {
        let ordered = Cell::new(false);
        assert!(!listen(&StdRuntime, StdRuntime.now(), |_| {
            ordered.set(true);
            false
        }));
        assert!(!ordered.get());
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU with cuLaunchHostFunc"]
    fn cuda_wakes_the_waiter_on_the_same_stream_twice() {
        let gpu = Arc::new(Gpu::open(&GpuSelector::First).expect("an NVIDIA GPU"));
        let stream = Stream::new(&gpu).expect("a CUDA stream");
        let _current = gpu.push().expect("its context");
        for _ in 0..2 {
            let deadline = StdRuntime.deadline_in(Duration::from_secs(5));
            assert!(stream.listen_for_tail(&StdRuntime, deadline));
        }
    }
}
