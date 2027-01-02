//! The host's battery as the guest is told it ([`RGFX_FEATURE_EXT_BATTERY`];
//! docs/graphics-kext/design.md, "The host's battery"): what the host says it is, what the guest's
//! driver has been told since its start, and so whether a `BATTERY` is due.
//!
//! The log says, at info, what a report of a macOS that shows no battery is read by (reims-ctl's
//! `logs/battery.rs`, which finds the lines by their words): as macOS's driver starts, or comes out
//! of a snapshot, whether it takes the battery, and then what it is told first, and where a battery
//! comes or goes. What the menu bar then shows the host can't know, and the lines don't say. The
//! firmware's drivers, which take no feature but [`RGFX_FEATURE_MULTI_DISPLAY`], have none.

use std::fmt;

use crate::wire::*;

/// A battery as the host reads it, several of them as one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Battery {
    /// The host runs on external power.
    pub on_power: bool,
    /// The battery charges.
    pub charging: bool,
    /// It is as full as the host charges it.
    pub full: bool,
    /// Its charge, of 100.
    pub percent: u32,
    /// The minutes until it is empty, or while it charges until it is full; `None` where the host
    /// does not know.
    pub minutes: Option<u32>,
}

/// As the log has it: `57 %, in use, 192 min to empty`.
impl fmt::Display for Battery {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let power = match (self.on_power, self.charging, self.full) {
            (_, true, _) => "charging",
            (true, _, true) => "on power, full",
            (true, ..) => "on power, not charging",
            (false, ..) => "in use",
        };
        write!(f, "{} %, {power}", self.percent)?;
        match self.minutes {
            Some(minutes) if self.charging => write!(f, ", {minutes} min to full"),
            Some(minutes) => write!(f, ", {minutes} min to empty"),
            None => Ok(()),
        }
    }
}

/// What the guest's driver has been told of the host's battery.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Told {
    /// This: a driver that starts shows none.
    Is(Option<Battery>),
    /// It may show what another host had: it came out of a snapshot.
    Unknown,
}

/// The host's battery and what the guest knows of it.
#[derive(Debug)]
pub(crate) struct BatteryTold {
    /// What the host last said; the outer `None` until it says anything.
    now: Option<Option<Battery>>,
    told: Told,
    /// Whether the log's last line of what the driver was told had a battery; `None` before its
    /// first since the driver's start.
    said: Option<bool>,
    /// The lines.
    #[cfg(test)]
    pub(crate) lines: Vec<String>,
}

impl Default for BatteryTold {
    fn default() -> Self {
        Self {
            now: None,
            told: Told::Is(None),
            said: None,
            #[cfg(test)]
            lines: Vec::new(),
        }
    }
}

impl BatteryTold {
    /// The host's battery is `battery` now, `None` for a host without one: whether that is another
    /// than it said last.
    pub(crate) fn set(&mut self, battery: Option<Battery>) -> bool {
        self.now.replace(battery) != Some(battery)
    }

    /// A reset: the next driver shows none.
    pub(crate) fn reset(&mut self) {
        self.told = Told::Is(None);
        self.said = None;
    }

    /// A driver that took `taken` and `taken_ext` is ready, or goes on after a load: the log says
    /// whether it takes the battery, where it is macOS's.
    pub(crate) fn driver_ready(&mut self, taken: u64, taken_ext: u32) {
        if taken & !RGFX_FEATURE_MULTI_DISPLAY == 0 && taken_ext == 0 {
            return;
        }
        self.say(if taken_ext & RGFX_FEATURE_EXT_BATTERY != 0 {
            "the guest's driver takes the host's battery".to_owned()
        } else {
            "the guest's driver doesn't take the host's battery: it is from before reims-vgpu \
             told one"
                .to_owned()
        });
    }

    fn say(&mut self, line: String) {
        log::info!("{line}");
        #[cfg(test)]
        self.lines.push(line);
    }

    /// The guest goes on after a suspend, of its VM's or its host's: it is told again.
    pub(crate) fn resumed(&mut self) {
        self.told = Told::Unknown;
        self.said = None;
    }

    /// What the guest has to be told, where it has not been.
    pub(crate) fn due(&self) -> Option<Option<Battery>> {
        self.now.filter(|now| self.told != Told::Is(*now))
    }

    /// The guest was told `battery`.
    pub(crate) fn told(&mut self, battery: Option<Battery>) {
        self.told = Told::Is(battery);
        if self.said.replace(battery.is_some()) != Some(battery.is_some()) {
            self.say(match battery {
                Some(battery) => {
                    format!("the guest's driver was told the host's battery: {battery}")
                }
                None => "the guest's driver was told that the host has no battery".to_owned(),
            });
        }
    }
}

/// The `BATTERY` of `battery`, its header left to the caller.
pub(crate) fn event(battery: Option<Battery>) -> RgfxBattery {
    let Some(battery) = battery else {
        return RgfxBattery {
            minutes: RGFX_BATTERY_MINUTES_UNKNOWN,
            ..RgfxBattery::default()
        };
    };
    let bit = |is: bool, bit: u32| if is { bit } else { 0 };
    RgfxBattery {
        flags: RGFX_BATTERY_PRESENT
            | bit(battery.on_power, RGFX_BATTERY_ON_POWER)
            | bit(battery.charging, RGFX_BATTERY_CHARGING)
            | bit(battery.full, RGFX_BATTERY_FULL),
        percent: battery.percent.min(100),
        minutes: battery.minutes.unwrap_or(RGFX_BATTERY_MINUTES_UNKNOWN),
        ..RgfxBattery::default()
    }
}
