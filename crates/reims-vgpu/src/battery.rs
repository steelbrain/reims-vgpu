//! The host's battery, read for the reims-graphics device to tell the guest
//! ([`reims_vgpu_graphics::BatteryLink`]; docs/graphics-kext/design.md, "The host's battery").
//!
//! One thread for each device of the process's platform reads it ([`BatteryWatch`]): at its start,
//! where the host says that its power sources changed, each `EVERY` of the host's module
//! while there is a battery, and where the VM goes on after a sleep of the host's or a suspend
//! ([`BatteryWatch::read_again`]). In between it sleeps. It asks for nothing a host's user has to
//! allow, and changes nothing of the host's.
//!
//! What counts is a battery that runs the computer: not one of a mouse, a headset or a phone, nor
//! a UPS. Several are told as one. Nothing is read or told that says whose battery it is: no serial
//! number, maker or model. Each host's side is a module of its own, which has `Source`, what
//! reads it, and `Waker`, what ends its sleep:
//! - on Linux the kernel's `/sys/class/power_supply`, whose changes its uevents say (`linux`);
//! - on macOS IOKit's power sources, whose changes `notify` says (`macos`);
//! - on Windows `GetSystemPowerStatus`, and Windows' call where the power changes (`windows`).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use reims_vgpu_graphics::{Battery, BatteryLink};

use crate::{entry, singleton};

#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "macos")]
mod macos;
#[cfg(unix)]
mod sleep;
#[cfg(windows)]
mod windows;

#[cfg(target_os = "linux")]
use linux as host;
#[cfg(target_os = "macos")]
use macos as host;
#[cfg(windows)]
use windows as host;

/// The longest between two reads on a host without one, where a battery may yet come.
const EVERY_WITHOUT: Duration = Duration::from_secs(300);
/// The time from a change the host said to the read, which takes the changes that come with it: a
/// laptop's charger and its battery each say their own.
const GATHERS: Duration = Duration::from_millis(300);
/// The time from that read to the next: a laptop's firmware can say that its power was unplugged
/// seconds before its battery says that it discharges.
const SETTLES: Duration = Duration::from_secs(3);
/// The minutes from which a battery's time left is a reading gone wrong: 100 hours.
const UNKNOWN_FROM: u32 = 100 * 60;

/// What ended a source's wait.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Woke {
    /// Its time passed, or its waker asked.
    Asked,
    /// The host said that a power source changed.
    Changed,
}

/// The thread that tells a device the host's battery, until it is dropped: it then ends by itself,
/// waited for by no one, as a read can wait for the laptop's firmware.
pub(crate) struct BatteryWatch {
    ended: Arc<AtomicBool>,
    waker: host::Waker,
}

impl BatteryWatch {
    /// Starts it for the device `link` tells. `None` where the host refuses it what it needs, and a
    /// warning says so: the guest then shows no battery.
    pub(crate) fn start(link: BatteryLink) -> Option<BatteryWatch> {
        Self::start_over(host::Source::new(), move |battery| link.set(battery))
    }

    /// [`Self::start`] over `source`, telling `tell`, which answers whether anyone is left to tell.
    fn start_over(
        source: std::io::Result<(host::Source, host::Waker)>,
        tell: impl Fn(Option<Battery>) -> bool + Send + 'static,
    ) -> Option<BatteryWatch> {
        let ended = Arc::new(AtomicBool::new(false));
        let made = source.and_then(|(source, waker)| {
            let ended = Arc::clone(&ended);
            singleton::spawn_unwaited(
                "reims-vgpu.battery",
                "the guest is told of the battery whenever the thread has read it",
                move || watch(source, &ended, tell),
            )?;
            Ok(waker)
        });
        match made {
            Ok(waker) => Some(BatteryWatch { ended, waker }),
            Err(e) => {
                log::warn!("the host's battery is not read, and the guest shows none: {e}");
                None
            }
        }
    }

    /// Has it read the battery now: the host slept, or the VM goes on after a suspend. Waits for
    /// nothing.
    pub(crate) fn read_again(&self) {
        self.waker.wake();
    }
}

impl Drop for BatteryWatch {
    fn drop(&mut self) {
        self.ended.store(true, Ordering::Release);
        self.waker.wake();
    }
}

/// The thread's work ([`BatteryWatch`]).
fn watch(
    mut source: host::Source,
    ended: &AtomicBool,
    tell: impl Fn(Option<Battery>) -> bool + Send + 'static,
) {
    let mut had = None;
    let mut changed = false;
    while !ended.load(Ordering::Acquire) {
        let read = entry::run(|| {
            let battery = source.read().map(|battery| Battery {
                minutes: battery.minutes.filter(|&minutes| minutes < UNKNOWN_FROM),
                ..battery
            });
            if had.replace(battery.is_some()) != Some(battery.is_some()) {
                say(battery);
            }
            tell(battery).then_some(battery)
        });
        let Some(battery) = read else {
            return;
        };
        changed = source.wait(match battery {
            _ if changed => SETTLES,
            Some(_) => host::EVERY,
            None => EVERY_WITHOUT,
        }) == Woke::Changed;
        if changed {
            std::thread::sleep(GATHERS);
        }
    }
}

/// The log's line of whether the host has a battery: as a VM starts, and where one comes or goes.
fn say(battery: Option<Battery>) {
    match battery {
        Some(battery) => log::info!(
            "the host has a battery, and the guest shows it: {} %, {}",
            battery.percent,
            if battery.on_power {
                "on power"
            } else {
                "in use"
            }
        ),
        None => log::info!("the host has no battery"),
    }
}

/// The share `now` is of `full`, of 100, rounded to the nearest.
#[cfg(unix)]
fn percent_of(now: f64, full: f64) -> Option<u32> {
    (full > 0.0 && now >= 0.0).then(|| ((now / full * 100.0).round() as u32).min(100))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A watch tells the battery as it starts and as it is asked again, and its thread ends once it
    /// is dropped, or once no one is left to tell
    #[test]
    fn a_watch_tells_until_it_is_dropped() {
        let (told, tells) = std::sync::mpsc::channel();
        let watch = BatteryWatch::start_over(host::Source::new(), move |battery| {
            told.send(battery).is_ok()
        });
        let watch = watch.expect("a thread reads the battery");
        let soon = Duration::from_secs(60);
        tells.recv_timeout(soon).expect("told at the start");
        watch.read_again();
        tells.recv_timeout(soon).expect("told again");
        drop(watch);
        // The thread let go of its sender.
        while tells.recv_timeout(soon) != Err(std::sync::mpsc::RecvTimeoutError::Disconnected) {}
    }
}
