//! The control thread's sleep on Windows: on [`Wake`], a manual-reset event of the device's own,
//! and on the host's doorbell, an event too (QEMU's `EventNotifier` is a manual-reset event there,
//! which its memory core sets for a doorbell write it matches), waited for together
//! (`WaitForMultipleObjects`). A reset of each that is set, as the sleep ends, takes what woke it,
//! as the pipe's and the eventfd's reads take theirs on Linux and macOS. A signal that comes after
//! the reset sets the event again for the next sleep; one that comes between the look at an event
//! and its reset is taken with it, as two writes an eventfd's one read takes, since the thread
//! looks at what it was woken for only after the sleep has returned. A timed sleep waits on a
//! high-resolution waitable timer of the thread's own as well, armed for the timeout, so a short
//! timeout is not held to the system timer's tick, and cancelled as the sleep ends; where no such
//! timer can be made or armed, the wait's own timeout, in milliseconds, bounds it.

use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle, RawHandle};
#[cfg(any(test, feature = "testkit"))]
use std::sync::atomic::{AtomicU64, Ordering};

use windows_sys::Win32::Foundation::{
    DUPLICATE_SAME_ACCESS, DuplicateHandle, HANDLE, WAIT_OBJECT_0,
};
use windows_sys::Win32::System::Threading::{
    CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, CancelWaitableTimer, CreateEventW,
    CreateWaitableTimerExW, GetCurrentProcess, INFINITE, ResetEvent, SetEvent, SetWaitableTimer,
    TIMER_ALL_ACCESS, WaitForMultipleObjects, WaitForSingleObject,
};

/// Arms a per-thread high-resolution waitable timer for `timeout` and passes its handle to `f`,
/// yielding `None` if high-resolution timers are unavailable, arming fails, or the thread's
/// locals are already being torn down; the timer is cancelled once `f` returns, so one the wait
/// did not end on does not fire later with no waiter.
fn with_high_res_timer<R>(timeout: std::time::Duration, f: impl FnOnce(Option<HANDLE>) -> R) -> R {
    thread_local! {
        static TIMER: Option<OwnedHandle> = {
            // SAFETY: unnamed high-resolution waitable timer; null on pre-1803 Windows.
            let h = unsafe {
                CreateWaitableTimerExW(
                    std::ptr::null(),
                    std::ptr::null(),
                    CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                    TIMER_ALL_ACCESS,
                )
            };
            (!h.is_null()).then(|| {
                // SAFETY: newly created handle owned solely by this thread-local.
                unsafe { OwnedHandle::from_raw_handle(h) }
            })
        };
    }
    let units = timeout.as_nanos().div_ceil(100).max(1);
    let due_time = i64::try_from(units).ok().and_then(i64::checked_neg);
    let handle = TIMER
        .try_with(|slot| {
            slot.as_ref().zip(due_time).and_then(|(h, due)| {
                let raw = h.as_raw_handle();
                // SAFETY: valid waitable timer handle and live due_time pointer.
                let ok = unsafe { SetWaitableTimer(raw, &due, 0, None, std::ptr::null(), 0) };
                (ok != 0).then_some(raw)
            })
        })
        .ok()
        .flatten();
    let result = f(handle);
    if let Some(raw) = handle {
        // SAFETY: the thread's own timer, which its thread-local keeps open until the thread
        // ends, and this thread is still running; cancelling a timer that already fired is a
        // no-op.
        let _ = unsafe { CancelWaitableTimer(raw) };
    }
    result
}

/// The host's doorbell as the device keeps it: a handle it owns a copy of.
pub(crate) type Doorbell = OwnedHandle;
/// The host's doorbell as the host hands it ([`crate::Device::set_doorbell`]) and as the device
/// would hand a queue's bell to the host ([`crate::Host::route_doorbell`], which no Windows
/// device calls: [`bell`] gives none): an event's handle.
pub type RawDoorbell = RawHandle;

/// The device's own wake: a manual-reset event, not inherited by child processes.
#[derive(Debug)]
pub(crate) struct Wake {
    /// The event a wake sets and the control thread waits for.
    event: OwnedHandle,
    /// Moved on once just before [`Self::sleep`]'s wait and once as it returns, so odd while the
    /// thread is in it, and changed by each sleep ([`Self::parked`]).
    #[cfg(any(test, feature = "testkit"))]
    sleeps: AtomicU64,
}

impl Wake {
    /// A new event, or `None` where the host refuses one.
    pub(crate) fn new() -> Option<Wake> {
        // SAFETY: no security attributes (not inherited) and no name; manual reset, not set.
        let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
        if event.is_null() {
            return None;
        }
        Some(Wake {
            // SAFETY: `CreateEventW` made it, and nothing else owns it.
            event: unsafe { OwnedHandle::from_raw_handle(event) },
            #[cfg(any(test, feature = "testkit"))]
            sleeps: AtomicU64::new(0),
        })
    }

    /// Whether the thread that sleeps on it is in its sleep with no wake pending, on its event or
    /// on `doorbell`: as the Unix side's ([`super::unix`]), looked at without taking either,
    /// since a manual-reset event stays set through a wait of no time.
    #[cfg(any(test, feature = "testkit"))]
    pub(crate) fn parked(&self, doorbell: Option<RawDoorbell>) -> bool {
        let sleep = self.sleeps.load(Ordering::SeqCst);
        if sleep % 2 == 0 {
            return false;
        }
        let (handles, count) = self.handles(doorbell);
        // SAFETY: `count` live handles; a timeout of 0 never blocks.
        let waited = unsafe { WaitForMultipleObjects(count, handles.as_ptr(), 0, 0) };
        waited == windows_sys::Win32::Foundation::WAIT_TIMEOUT
            && self.sleeps.load(Ordering::SeqCst) == sleep
    }

    /// The event, for a test that stands it in for a host's doorbell.
    #[cfg(test)]
    pub(crate) fn raw(&self) -> RawDoorbell {
        self.event.as_raw_handle()
    }

    /// Wakes the control thread. An event already set has a wake pending, so a second set loses
    /// nothing.
    pub(crate) fn wake(&self) {
        // SAFETY: an event the struct owns.
        let _ = unsafe { SetEvent(self.event.as_raw_handle()) };
    }

    /// Sleeps until a wake, or until `doorbell` (the host's event, where it gave one) is set,
    /// then takes what either holds.
    pub(crate) fn sleep(&self, doorbell: Option<RawDoorbell>) {
        self.sleep_for(doorbell, None);
    }

    /// [`Self::sleep`], for `timeout` at most where one is given (using a high-resolution waitable
    /// timer when available, falling back to millisecond quantization): what ended it.
    pub(crate) fn sleep_for(
        &self,
        doorbell: Option<RawDoorbell>,
        timeout: Option<std::time::Duration>,
    ) -> super::Woke {
        let own = self.event.as_raw_handle();
        let wait_with = |timer: Option<HANDLE>| {
            let (all, count, timeout_ms) = match (timer, timeout) {
                (Some(t), Some(_)) => match doorbell {
                    Some(d) => ([own, d, t], 3u32, INFINITE),
                    None => ([own, t, std::ptr::null_mut()], 2u32, INFINITE),
                },
                (None, Some(t)) => {
                    let (handles, count) = self.handles(doorbell);
                    let ms = u32::try_from(t.as_nanos().div_ceil(1_000_000))
                        .map_or(INFINITE - 1, |ms| ms.min(INFINITE - 1));
                    ([handles[0], handles[1], std::ptr::null_mut()], count, ms)
                }
                (_, None) => {
                    let (handles, count) = self.handles(doorbell);
                    (
                        [handles[0], handles[1], std::ptr::null_mut()],
                        count,
                        INFINITE,
                    )
                }
            };
            #[cfg(any(test, feature = "testkit"))]
            self.sleeps.fetch_add(1, Ordering::SeqCst);
            // SAFETY: `count` live handles, waited for until any is set or the time passes.
            let waited = unsafe { WaitForMultipleObjects(count, all.as_ptr(), 0, timeout_ms) };
            // Before the resets: until them, a wake that ended the wait is still pending.
            #[cfg(any(test, feature = "testkit"))]
            self.sleeps.fetch_add(1, Ordering::SeqCst);
            let mut woke = super::Woke::default();
            if waited == WAIT_OBJECT_0 {
                // SAFETY: `all[0]` (`own`) was signaled; take its pending signal.
                let _ = unsafe { ResetEvent(all[0]) };
                woke.wake = true;
                if let Some(d) = doorbell {
                    woke.bells = u64::from(take(d));
                }
            } else if doorbell.is_some() && waited == WAIT_OBJECT_0 + 1 {
                // SAFETY: `all[1]` (`doorbell`) was signaled; take its pending signal.
                let _ = unsafe { ResetEvent(all[1]) };
                woke.bells = 1;
                woke.wake = take(all[0]);
            }
            woke
        };
        match timeout {
            Some(t) if !t.is_zero() => with_high_res_timer(t, wait_with),
            _ => wait_with(None),
        }
    }

    /// The handles a sleep waits for, its own event first, and how many there are.
    fn handles(&self, doorbell: Option<RawDoorbell>) -> ([HANDLE; 2], u32) {
        let own = self.event.as_raw_handle();
        match doorbell {
            Some(doorbell) => ([own, doorbell], 2),
            None => ([own, std::ptr::null_mut()], 1),
        }
    }
}

/// A command queue's bell: none on Windows, where the host has no kernel `ioeventfd` to route a
/// queue's doorbell into one, so the queues' doorbells run the device's write as on macOS.
pub(crate) fn bell() -> Option<Doorbell> {
    None
}

/// Resets `event` where it is set: takes the signal that woke the sleep. Whether it was set.
fn take(event: HANDLE) -> bool {
    // SAFETY: a live event; a timeout of 0 never blocks.
    if unsafe { WaitForSingleObject(event, 0) } == WAIT_OBJECT_0 {
        // SAFETY: as above.
        let _ = unsafe { ResetEvent(event) };
        return true;
    }
    false
}

/// A doorbell that is not open, for the tests: a null handle, which no duplicate is made of
/// (unlike -1, the process's own pseudo-handle).
#[cfg(test)]
pub(crate) fn not_open() -> RawDoorbell {
    std::ptr::null_mut()
}

/// The handle `doorbell` holds, to hand to a sleep.
pub(crate) fn raw(doorbell: &Doorbell) -> RawDoorbell {
    doorbell.as_raw_handle()
}

/// A copy of the host's handle `handle`, not inherited by child processes, which the device owns;
/// `None` where `handle` is not open.
pub(crate) fn duplicate(handle: RawDoorbell) -> Option<Doorbell> {
    let mut copy: HANDLE = std::ptr::null_mut();
    // SAFETY: duplicates whatever `handle` names within this process, or fails.
    let copied = unsafe {
        DuplicateHandle(
            GetCurrentProcess(),
            handle,
            GetCurrentProcess(),
            &mut copy,
            0,
            0,
            DUPLICATE_SAME_ACCESS,
        )
    };
    if copied == 0 || copy.is_null() {
        return None;
    }
    // SAFETY: the duplicate is new, and nothing else owns it.
    Some(unsafe { OwnedHandle::from_raw_handle(copy) })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sub-millisecond timed sleeps complete with no wake or doorbell signal.
    #[test]
    fn sub_ms_sleep_for_times_out_cleanly() {
        let wake = Wake::new().unwrap();
        let woke = wake.sleep_for(None, Some(std::time::Duration::from_micros(500)));
        assert_eq!(woke, super::super::Woke::default());
    }

    /// Own wakes and doorbell signals interrupt a timed sleep with exact attribution.
    #[test]
    fn timed_sleep_distinguishes_wake_and_doorbell() {
        let wake = Wake::new().unwrap();
        let bell = Wake::new().unwrap();

        std::thread::scope(|scope| {
            let handle = scope.spawn(|| {
                wake.sleep_for(Some(bell.raw()), Some(std::time::Duration::from_secs(5)))
            });
            let parked = (0..2000).any(|_| {
                std::thread::sleep(std::time::Duration::from_millis(1));
                wake.parked(Some(bell.raw()))
            });
            assert!(parked, "sleeper parked with doorbell and timer");
            wake.wake();
            let woke = handle.join().unwrap();
            assert_eq!((woke.wake, woke.bells), (true, 0));
        });

        std::thread::scope(|scope| {
            let handle = scope.spawn(|| {
                wake.sleep_for(Some(bell.raw()), Some(std::time::Duration::from_secs(5)))
            });
            let parked = (0..2000).any(|_| {
                std::thread::sleep(std::time::Duration::from_millis(1));
                wake.parked(Some(bell.raw()))
            });
            assert!(parked, "sleeper parked with doorbell and timer");
            bell.wake();
            let woke = handle.join().unwrap();
            assert_eq!((woke.wake, woke.bells), (false, 1));
        });
    }
}
