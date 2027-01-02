//! The host's battery as the guest is told it ([`RGFX_FEATURE_EXT_BATTERY`];
//! docs/graphics-kext/design.md, "The host's battery"): what the host says it is, what the guest's
//! driver has been told since its start, and so whether a `BATTERY` is due.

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
}

impl Default for BatteryTold {
    fn default() -> Self {
        Self {
            now: None,
            told: Told::Is(None),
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
    }

    /// The guest goes on after a suspend, of its VM's or its host's: it is told again.
    pub(crate) fn resumed(&mut self) {
        self.told = Told::Unknown;
    }

    /// What the guest has to be told, where it has not been.
    pub(crate) fn due(&self) -> Option<Option<Battery>> {
        self.now.filter(|now| self.told != Told::Is(*now))
    }

    /// The guest was told `battery`.
    pub(crate) fn told(&mut self, battery: Option<Battery>) {
        self.told = Told::Is(battery);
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
