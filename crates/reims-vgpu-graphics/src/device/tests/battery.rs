//! The host's battery as the guest is told it (`BATTERY`, docs/graphics-kext/design.md, "The
//! host's battery"): nothing without one or to a driver that did not take the bit, one event at
//! display 0's next refresh for each change, and again to the next driver and to a guest that went
//! on after a suspend.

use zerocopy::FromBytes;

use super::{Rig, load};
use crate::Battery;
use crate::device::Host;
use crate::wire::*;

/// A host that offers `BATTERY` and `RESUMED`, as every host of the library's does, where `0` is
/// true.
struct Offers(bool);

impl Host for Offers {
    fn raise_interrupt(&self, _vector: u32) {}
    fn features_ext(&self) -> u32 {
        RGFX_FEATURE_EXT_RESUMED | if self.0 { RGFX_FEATURE_EXT_BATTERY } else { 0 }
    }
}

/// A battery in use, at `percent`.
fn in_use(percent: u32) -> Battery {
    Battery {
        on_power: false,
        charging: false,
        full: false,
        percent,
        minutes: Some(192),
    }
}

/// The guest's driver writes `DRIVER_FEATURES_EXT` with `bits` and starts the device.
fn take_and_start(rig: &Rig, bits: u32) {
    rig.device
        .mmio_write(RGFX_REG_DRIVER_FEATURES_EXT.into(), bits);
    rig.start();
}

/// The next event, which is a `BATTERY`: its flags, percent and minutes.
fn told(rig: &mut Rig) -> (u32, u32, u32) {
    let event = RgfxBattery::read_from_bytes(&rig.event().expect("a BATTERY")).unwrap();
    assert_eq!(
        (event.header.r#type, event.header.size, event.header.seqno),
        (RGFX_EVT_BATTERY, 32, 0)
    );
    assert_eq!(event.reserved_1c, 0);
    (event.flags, event.percent, event.minutes)
}

/// Nothing is posted over the next refreshes.
fn says_nothing(rig: &mut Rig, when: &str) {
    rig.refresh();
    rig.refresh();
    assert!(rig.quiet_for(100), "{when}");
}

#[test]
fn a_guest_is_told_the_battery_at_its_start_and_at_each_change() {
    let mut rig = Rig::with_host(Box::new(Offers(true)));
    rig.device.set_battery(Some(in_use(57)));
    says_nothing(&mut rig, "before the driver's start");
    take_and_start(&rig, RGFX_FEATURE_EXT_BATTERY);
    rig.refresh();
    assert_eq!(told(&mut rig), (RGFX_BATTERY_PRESENT, 57, 192));
    rig.device.set_battery(Some(in_use(57)));
    says_nothing(&mut rig, "the same battery again");
    // Of two changes between two refreshes the last alone.
    rig.device.set_battery(Some(in_use(56)));
    rig.device.set_battery(Some(Battery {
        on_power: true,
        charging: true,
        minutes: None,
        ..in_use(56)
    }));
    rig.refresh();
    let charges = RGFX_BATTERY_PRESENT | RGFX_BATTERY_ON_POWER | RGFX_BATTERY_CHARGING;
    assert_eq!(told(&mut rig), (charges, 56, RGFX_BATTERY_MINUTES_UNKNOWN));
    rig.device.set_battery(Some(Battery {
        on_power: true,
        full: true,
        minutes: None,
        ..in_use(100)
    }));
    rig.refresh();
    let full = RGFX_BATTERY_PRESENT | RGFX_BATTERY_ON_POWER | RGFX_BATTERY_FULL;
    assert_eq!(told(&mut rig), (full, 100, RGFX_BATTERY_MINUTES_UNKNOWN));
    // A battery taken out.
    rig.device.set_battery(None);
    rig.refresh();
    assert_eq!(told(&mut rig), (0, 0, RGFX_BATTERY_MINUTES_UNKNOWN));
    says_nothing(&mut rig, "told once");
}

#[test]
fn a_guest_on_a_host_without_a_battery_is_told_nothing() {
    let mut rig = Rig::with_host(Box::new(Offers(true)));
    take_and_start(&rig, RGFX_FEATURE_EXT_BATTERY);
    says_nothing(&mut rig, "before the host read anything");
    rig.device.set_battery(None);
    says_nothing(&mut rig, "the host has none");
}

/// The option ROM, a kext built before the bit, and a host built before it
#[test]
fn a_guest_that_did_not_take_the_battery_is_told_nothing() {
    for (offers, takes) in [
        (true, 0),
        (true, RGFX_FEATURE_EXT_RESUMED),
        (false, RGFX_FEATURE_EXT_BATTERY),
    ] {
        let mut rig = Rig::with_host(Box::new(Offers(offers)));
        take_and_start(&rig, takes);
        rig.device.set_battery(Some(in_use(57)));
        says_nothing(&mut rig, &format!("offers {offers}, takes {takes:#x}"));
    }
}

#[test]
fn the_next_boot_s_driver_is_told_the_battery_anew() {
    let mut rig = Rig::with_host(Box::new(Offers(true)));
    take_and_start(&rig, RGFX_FEATURE_EXT_BATTERY);
    rig.device.set_battery(Some(in_use(57)));
    rig.refresh();
    assert_eq!(told(&mut rig).1, 57);
    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    (rig.produced, rig.consumed, rig.seqno) = (0, 0, 0);
    says_nothing(&mut rig, "no driver since the reset");
    take_and_start(&rig, RGFX_FEATURE_EXT_BATTERY);
    rig.refresh();
    assert_eq!(told(&mut rig).1, 57);
}

/// A guest that shows a battery and goes on, after a suspend, on a host without one is told that
/// there is none; and after its host's own sleep the guest is told what the host says then, were
/// it the same
#[test]
fn a_guest_that_went_on_after_a_suspend_is_told_the_battery_again() {
    let mut saver = Rig::with_host(Box::new(Offers(true)));
    take_and_start(&saver, RGFX_FEATURE_EXT_BATTERY | RGFX_FEATURE_EXT_RESUMED);
    saver.device.set_battery(Some(in_use(57)));
    saver.refresh();
    assert_eq!(told(&mut saver).1, 57);
    let mut loader = Rig::with_host(Box::new(Offers(true)));
    load(&saver, &mut loader);
    says_nothing(&mut loader, "the host has read nothing yet");
    loader.device.set_battery(None);
    loader.refresh();
    assert_eq!(told(&mut loader), (0, 0, RGFX_BATTERY_MINUTES_UNKNOWN));
    loader.device.resumed();
    let resumed = RgfxResumed::read_from_bytes(&loader.event().expect("a RESUMED")).unwrap();
    assert_eq!(resumed.header.r#type, RGFX_EVT_RESUMED);
    loader.refresh();
    assert_eq!(told(&mut loader).0, 0);
    says_nothing(&mut loader, "told once");
}

/// A display whose refresh waits with no timer wakes for a battery's change, and for none the
/// guest's driver did not take
#[test]
fn display_0_waits_with_no_timer_while_no_battery_is_due() {
    let rig = Rig::with_host(Box::new(Offers(true)));
    let due = || rig.device.shared.battery_due();
    rig.device.set_battery(Some(in_use(57)));
    assert_eq!(due(), None, "no driver yet");
    take_and_start(&rig, RGFX_FEATURE_EXT_BATTERY);
    assert_eq!(due(), Some(Some(in_use(57))));
    rig.refresh();
    assert_eq!(due(), None, "told");
}
