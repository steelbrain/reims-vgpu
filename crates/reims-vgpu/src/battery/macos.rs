//! The battery of a Mac: IOKit's power sources (`IOKit/ps/IOPowerSources.h` and `IOPSKeys.h`), of
//! which the one of type `InternalBattery` is the Mac's. Any process may read them, with nothing
//! for the user to allow, and macOS gives the time left. Each change of one posts
//! `kIOPSNotifyAnyPowerSource`, which `notify(3)` gives as a descriptor to sleep on.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::io;
use std::os::fd::RawFd;
use std::ptr::NonNull;
use std::time::Duration;

use objc2_core_foundation::{
    CFArray, CFBoolean, CFDictionary, CFNumber, CFRetained, CFString, CFType,
};
use reims_vgpu_graphics::Battery;

use super::{Woke, percent_of, sleep};

pub(super) use super::sleep::Waker;

#[link(name = "IOKit", kind = "framework")]
unsafe extern "C" {
    fn IOPSCopyPowerSourcesInfo() -> *mut CFType;
    fn IOPSCopyPowerSourcesList(info: *const CFType) -> *mut CFArray;
    fn IOPSGetPowerSourceDescription(
        info: *const CFType,
        source: *const c_void,
    ) -> *const CFDictionary;
}

unsafe extern "C" {
    fn notify_register_file_descriptor(
        name: *const c_char,
        descriptor: *mut c_int,
        flags: c_int,
        token: *mut c_int,
    ) -> u32;
    fn notify_cancel(token: c_int) -> u32;
}

/// The longest between two reads while there is a battery: its charge and its time left move by then
/// where no change is said.
pub(super) const EVERY: Duration = Duration::from_secs(30);
/// `kIOPSNotifyAnyPowerSource`: posted as any of a power source's keys changes.
const ANY_SOURCE: &CStr = c"com.apple.system.powersources";

/// A registration with `notify` for [`ANY_SOURCE`], of whose descriptor a token can be read for each
/// change. `notify` closes the descriptor as it ends.
struct Changes {
    descriptor: RawFd,
    token: c_int,
}

impl Changes {
    fn new() -> Option<Changes> {
        let (mut descriptor, mut token) = (-1, 0);
        // SAFETY: the name is a C string, and both pointers are to locals, which the call writes.
        let status = unsafe {
            notify_register_file_descriptor(ANY_SOURCE.as_ptr(), &mut descriptor, 0, &mut token)
        };
        // Made only then: one that drops ends its registration.
        (status == 0).then(|| Changes { descriptor, token })
    }
}

impl Drop for Changes {
    fn drop(&mut self) {
        // SAFETY: the token is this registration's own, ended once.
        unsafe { notify_cancel(self.token) };
    }
}

/// What reads the power sources.
pub(super) struct Source {
    sleeper: sleep::Sleeper,
    /// `None` where `notify` gave none: they are then read by the time alone.
    changes: Option<Changes>,
}

impl Source {
    /// The Mac's, with its waker.
    pub(super) fn new() -> io::Result<(Source, Waker)> {
        let (sleeper, waker) = sleep::pair()?;
        let changes = Changes::new();
        Ok((Source { sleeper, changes }, waker))
    }

    /// The Mac's battery now; `None` without one.
    pub(super) fn read(&mut self) -> Option<Battery> {
        // SAFETY: each call follows Core Foundation's rules: what a Copy answers is the caller's, and
        // a description lives as long as the info it is got of, which outlives its use here.
        unsafe {
            let info = CFRetained::from_raw(NonNull::new(IOPSCopyPowerSourcesInfo())?);
            let list = NonNull::new(IOPSCopyPowerSourcesList(&raw const *info))?;
            let list = CFRetained::from_raw(list);
            (0..list.count()).find_map(|at| {
                let source = list.value_at_index(at);
                let description = IOPSGetPowerSourceDescription(&raw const *info, source);
                battery(&*NonNull::new(description.cast_mut())?.as_ptr())
            })
        }
    }

    /// Sleeps for `time` at most, or until a power source changes.
    pub(super) fn wait(&mut self, time: Duration) -> Woke {
        let descriptor = self.changes.as_ref().map(|changes| changes.descriptor);
        if !self.sleeper.sleep(time, descriptor) {
            return Woke::Asked;
        }
        let mut tokens = [0_u8; 1024];
        let taken = descriptor.map(|descriptor| {
            // SAFETY: the buffer is live and of the length given, and the descriptor, which the poll
            // found readable, is the registration's until it ends.
            unsafe { libc::read(descriptor, tokens.as_mut_ptr().cast(), tokens.len()) }
        });
        if taken.is_some_and(|taken| taken <= 0) {
            self.changes = None;
        }
        Woke::Changed
    }
}

/// The battery of a power source's `description`; `None` where it is none of the Mac's own, or is
/// not there.
fn battery(description: &CFDictionary) -> Option<Battery> {
    let value = |key: &'static str| {
        let key = CFString::from_static_str(key);
        // SAFETY: the dictionary's keys are strings, and its values Core Foundation's objects, which
        // live as long as the dictionary.
        unsafe {
            description
                .value((&raw const *key).cast())
                .cast::<CFType>()
                .as_ref()
        }
    };
    let text = |key| Some(value(key)?.downcast_ref::<CFString>()?.to_string());
    let is = |key| {
        value(key)?
            .downcast_ref::<CFBoolean>()
            .map(CFBoolean::as_bool)
    };
    let number = |key| value(key)?.downcast_ref::<CFNumber>()?.as_i64();
    if text("Type")? != "InternalBattery" || is("Is Present") == Some(false) {
        return None;
    }
    let percent = percent_of(
        number("Current Capacity")? as f64,
        number("Max Capacity")? as f64,
    )?;
    let on_power = text("Power Source State").is_some_and(|state| state == "AC Power");
    let charging = is("Is Charging") == Some(true);
    let minutes = number(if charging {
        "Time to Full Charge"
    } else {
        "Time to Empty"
    });
    Some(Battery {
        on_power,
        charging,
        full: on_power && is("Is Charged") == Some(true),
        percent,
        // Below 0 while macOS works it out.
        minutes: minutes
            .filter(|_| charging || !on_power)
            .and_then(|minutes| u32::try_from(minutes).ok()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A power source's description as macOS gives it, of `kind`.
    fn description(
        kind: &str,
        state: &str,
        charging: bool,
        charged: bool,
    ) -> CFRetained<CFDictionary> {
        let texts = [
            ("Type", CFString::from_str(kind)),
            ("Power Source State", CFString::from_str(state)),
        ];
        let numbers = [
            ("Current Capacity", CFNumber::new_i32(57)),
            ("Max Capacity", CFNumber::new_i32(100)),
            (
                "Time to Empty",
                CFNumber::new_i32(if charging { 0 } else { 192 }),
            ),
            (
                "Time to Full Charge",
                CFNumber::new_i32(if charging { 74 } else { -1 }),
            ),
        ];
        let flags = [
            ("Is Present", CFBoolean::new(true)),
            ("Is Charging", CFBoolean::new(charging)),
            ("Is Charged", CFBoolean::new(charged)),
        ];
        let mut keys = Vec::new();
        let mut values: Vec<&CFType> = Vec::new();
        for (key, value) in &texts {
            keys.push(CFString::from_static_str(key));
            values.push(value);
        }
        for (key, value) in &numbers {
            keys.push(CFString::from_static_str(key));
            values.push(value);
        }
        for (key, value) in &flags {
            keys.push(CFString::from_static_str(key));
            values.push(value);
        }
        let keys: Vec<&CFString> = keys.iter().map(|key| &**key).collect();
        let made = CFDictionary::<CFString, CFType>::from_slices(&keys, &values);
        // SAFETY: a dictionary of known types is one of unknown types.
        unsafe { CFRetained::cast_unchecked(made) }
    }

    /// A Mac's battery in use, charging and full, and a UPS, which is none of the Mac's.
    #[test]
    fn a_power_source_is_read_as_macos_describes_it() {
        let in_use = Battery {
            on_power: false,
            charging: false,
            full: false,
            percent: 57,
            minutes: Some(192),
        };
        let read =
            |kind, state, charging, charged| battery(&description(kind, state, charging, charged));
        let own = "InternalBattery";
        assert_eq!(read(own, "Battery Power", false, false), Some(in_use));
        let charges = Battery {
            on_power: true,
            charging: true,
            minutes: Some(74),
            ..in_use
        };
        assert_eq!(read(own, "AC Power", true, false), Some(charges));
        let full = Battery {
            on_power: true,
            full: true,
            minutes: None,
            ..in_use
        };
        assert_eq!(read(own, "AC Power", false, true), Some(full));
        assert_eq!(read("UPS", "AC Power", false, true), None);
    }

    /// The Mac's own power sources can be read, with or without a battery
    #[test]
    fn the_macs_power_sources_can_be_read() {
        let (mut source, waker) = Source::new().unwrap();
        assert!(source.changes.is_some(), "notify gives a descriptor");
        if let Some(battery) = source.read() {
            assert!(battery.percent <= 100);
        }
        waker.wake();
        assert_eq!(source.wait(Duration::from_secs(60)), Woke::Asked);
    }
}
