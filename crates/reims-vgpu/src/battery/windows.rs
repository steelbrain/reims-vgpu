//! The battery of a Windows host: `GetSystemPowerStatus`, which tells several as one and gives the
//! time left. A UPS that Windows counts as a battery is left out by what `GetPwrCapabilities` says of
//! it. Windows calls [`power_changed`] where the computer is plugged in or unplugged; the level, which
//! nothing needs at once, is read each [`EVERY`].

use std::ffi::c_void;
use std::io;
use std::ptr;
use std::sync::Arc;
use std::time::Duration;

use parking_lot::{Condvar, Mutex};
use reims_vgpu_graphics::Battery;
use windows_sys::Win32::System::Power::{
    DEVICE_NOTIFY_SUBSCRIBE_PARAMETERS, GetPwrCapabilities, GetSystemPowerStatus, HPOWERNOTIFY,
    PowerSettingRegisterNotification, PowerSettingUnregisterNotification,
    SYSTEM_POWER_CAPABILITIES, SYSTEM_POWER_STATUS,
};
use windows_sys::Win32::System::SystemServices::GUID_ACDC_POWER_SOURCE;
use windows_sys::Win32::UI::WindowsAndMessaging::DEVICE_NOTIFY_CALLBACK;

use super::Woke;

/// `BatteryFlag`'s bits: it charges, there is none, and for the whole byte, Windows does not know.
const CHARGING: u8 = 8;
const NO_BATTERY: u8 = 128;
const UNKNOWN: u8 = 255;
/// The time between two reads while the host has a battery and no change of its power is said.
pub(super) const EVERY: Duration = Duration::from_secs(30);

/// What reads the battery.
pub(super) struct Source {
    asked: Arc<Asked>,
    /// `None` where Windows refuses it; the battery is then read each [`EVERY`] alone.
    _notice: Option<Notice>,
}

/// What asks for a read, and what is told it.
#[derive(Default)]
struct Asked {
    asked: Mutex<Option<Woke>>,
    told: Condvar,
}

/// Windows' word to an [`Asked`] of each change of the computer's power, until it is dropped.
struct Notice(HPOWERNOTIFY);

impl Notice {
    fn new(asked: &Arc<Asked>) -> Option<Notice> {
        // One count stays for good, a few bytes: whether a call can still be under way once the
        // notice is taken back, Windows does not say.
        let context = Arc::into_raw(Arc::clone(asked));
        let mut recipient = DEVICE_NOTIFY_SUBSCRIBE_PARAMETERS {
            Callback: Some(power_changed),
            Context: context.cast_mut().cast(),
        };
        let mut notice = ptr::null_mut();
        // SAFETY: the pointers are to a constant and to locals, which the call reads and writes, and
        // `power_changed` takes the context of the recipient, which is never freed.
        let refused = unsafe {
            PowerSettingRegisterNotification(
                &GUID_ACDC_POWER_SOURCE,
                DEVICE_NOTIFY_CALLBACK,
                ptr::from_mut(&mut recipient).cast(),
                &mut notice,
            )
        };
        (refused == 0).then(|| Notice(notice as HPOWERNOTIFY))
    }
}

impl Drop for Notice {
    fn drop(&mut self) {
        // SAFETY: the handle is the one Windows gave, taken back once.
        unsafe { PowerSettingUnregisterNotification(self.0) };
    }
}

/// Windows calls it as it is registered and at each change, on a thread of its own.
///
/// # Safety
/// `context` is an [`Asked`] that lives.
unsafe extern "system" fn power_changed(
    context: *const c_void,
    _kind: u32,
    _setting: *const c_void,
) -> u32 {
    // SAFETY: the caller's promise.
    let asked = unsafe { &*context.cast::<Asked>() };
    // A read that was asked for takes the change with it.
    asked.asked.lock().get_or_insert(Woke::Changed);
    asked.told.notify_one();
    0
}

/// What ends the source's wait.
pub(crate) struct Waker(Arc<Asked>);

impl Waker {
    /// Ends the wait in progress, else the next at once. Waits for nothing.
    pub(crate) fn wake(&self) {
        *self.0.asked.lock() = Some(Woke::Asked);
        self.0.told.notify_one();
    }
}

impl Source {
    /// The host's, with its waker.
    pub(super) fn new() -> io::Result<(Source, Waker)> {
        let asked = Arc::<Asked>::default();
        let source = Source {
            _notice: Notice::new(&asked),
            asked: Arc::clone(&asked),
        };
        Ok((source, Waker(asked)))
    }

    /// The host's battery now; `None` without one.
    pub(super) fn read(&mut self) -> Option<Battery> {
        let mut status = SYSTEM_POWER_STATUS::default();
        // SAFETY: the pointer is to a local, which the call writes.
        if unsafe { GetSystemPowerStatus(&mut status) } == 0 {
            return None;
        }
        battery(&status).filter(|_| !is_ups())
    }

    /// Sleeps for `time` at most, until it is woken or the computer's power changes.
    pub(super) fn wait(&mut self, time: Duration) -> Woke {
        let mut asked = self.asked.asked.lock();
        if asked.is_none() {
            self.asked.told.wait_for(&mut asked, time);
        }
        asked.take().unwrap_or(Woke::Asked)
    }
}

/// Whether the batteries Windows counts are a UPS's.
fn is_ups() -> bool {
    let mut can = SYSTEM_POWER_CAPABILITIES::default();
    // SAFETY: the pointer is to a local, which the call writes.
    unsafe { GetPwrCapabilities(&mut can) && can.BatteriesAreShortTerm }
}

/// The battery `status` tells of; `None` where there is none, or Windows does not know its charge.
fn battery(status: &SYSTEM_POWER_STATUS) -> Option<Battery> {
    let flags = status.BatteryFlag;
    if flags == UNKNOWN || flags & NO_BATTERY != 0 || status.BatteryLifePercent > 100 {
        return None;
    }
    let on_power = status.ACLineStatus == 1;
    let charging = on_power && flags & CHARGING != 0;
    let percent = u32::from(status.BatteryLifePercent);
    Some(Battery {
        on_power,
        charging,
        full: on_power && !charging && percent == 100,
        percent,
        // Windows gives the time until it is empty alone, and all bits set where it knows none.
        minutes: (!on_power && status.BatteryLifeTime != u32::MAX)
            .then_some(status.BatteryLifeTime / 60),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn status(line: u8, flags: u8, percent: u8, seconds: u32) -> SYSTEM_POWER_STATUS {
        SYSTEM_POWER_STATUS {
            ACLineStatus: line,
            BatteryFlag: flags,
            BatteryLifePercent: percent,
            SystemStatusFlag: 0,
            BatteryLifeTime: seconds,
            BatteryFullLifeTime: u32::MAX,
        }
    }

    /// A battery in use, charging, full and unknown, and a desktop
    #[test]
    fn a_status_is_read_as_windows_gives_it() {
        let in_use = Battery {
            on_power: false,
            charging: false,
            full: false,
            percent: 57,
            minutes: Some(192),
        };
        assert_eq!(battery(&status(0, 0, 57, 192 * 60 + 5)), Some(in_use));
        let unknown = Battery {
            minutes: None,
            ..in_use
        };
        assert_eq!(battery(&status(0, 0, 57, u32::MAX)), Some(unknown));
        let charges = Battery {
            on_power: true,
            charging: true,
            ..unknown
        };
        assert_eq!(battery(&status(1, CHARGING, 57, u32::MAX)), Some(charges));
        let full = Battery {
            on_power: true,
            full: true,
            percent: 100,
            ..unknown
        };
        assert_eq!(battery(&status(1, 1, 100, u32::MAX)), Some(full));
        assert_eq!(battery(&status(1, NO_BATTERY, 255, u32::MAX)), None);
        assert_eq!(battery(&status(255, UNKNOWN, 255, u32::MAX)), None);
    }

    /// The host's own status can be read, and a wake ends the next wait
    #[test]
    fn the_hosts_status_can_be_read() {
        let (mut source, waker) = Source::new().unwrap();
        if let Some(battery) = source.read() {
            assert!(battery.percent <= 100);
        }
        waker.wake();
        assert_eq!(source.wait(Duration::from_secs(60)), Woke::Asked);
    }

    /// Windows takes the notice, and a change of the computer's power ends a wait at once
    #[test]
    fn a_change_of_power_ends_a_wait() {
        let (mut source, _waker) = Source::new().unwrap();
        assert!(Notice::new(&source.asked).is_some());
        let context = Arc::as_ptr(&source.asked).cast();
        // SAFETY: the source, whose `Asked` it is, lives.
        unsafe { power_changed(context, 0, ptr::null()) };
        assert_eq!(source.wait(Duration::from_secs(60)), Woke::Changed);
    }
}
