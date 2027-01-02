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

/// The log's lines of `rig`'s battery since the last look.
fn said(rig: &Rig) -> Vec<String> {
    std::mem::take(&mut rig.device.shared.battery.lock().lines)
}

/// The log says whether macOS's driver takes the battery as it starts, what it is told first, and a
/// battery that goes, but no change of its charge: a report of a macOS that shows none goes by it
#[test]
fn the_log_says_what_a_driver_takes_and_is_told_first() {
    let mut rig = Rig::with_host(Box::new(Offers(true)));
    take_and_start(&rig, RGFX_FEATURE_EXT_BATTERY);
    let takes = "the guest's driver takes the host's battery";
    assert_eq!(said(&rig), [takes]);
    rig.device.set_battery(Some(in_use(57)));
    assert_eq!(said(&rig), [""; 0], "no refresh yet");
    rig.refresh();
    told(&mut rig);
    let was_told = "the guest's driver was told the host's battery: 57 %, in use, 192 min to empty";
    assert_eq!(said(&rig), [was_told]);
    rig.device.set_battery(Some(in_use(56)));
    rig.refresh();
    told(&mut rig);
    assert_eq!(said(&rig), [""; 0], "its charge alone");
    rig.device.set_battery(None);
    rig.refresh();
    told(&mut rig);
    let none = "the guest's driver was told that the host has no battery";
    assert_eq!(said(&rig), [none]);
    // macOS starts again.
    rig.device.set_battery(Some(in_use(57)));
    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    (rig.produced, rig.consumed, rig.seqno) = (0, 0, 0);
    take_and_start(&rig, RGFX_FEATURE_EXT_BATTERY);
    rig.refresh();
    told(&mut rig);
    assert_eq!(said(&rig), [takes, was_told]);
}

/// A kext from before the bit is said to take none, and the firmware's drivers, which start before
/// macOS's, are not taken for one
#[test]
fn the_log_tells_an_older_driver_from_the_firmware_s() {
    let rig = Rig::with_host(Box::new(Offers(true)));
    take_and_start(&rig, 0);
    assert_eq!(said(&rig), [""; 0], "the firmware's");
    let rig = Rig::with_host(Box::new(Offers(true)));
    take_and_start(&rig, RGFX_FEATURE_EXT_RESUMED);
    let older = "the guest's driver doesn't take the host's battery: it is from before reims-vgpu \
                 told one";
    assert_eq!(said(&rig), [older]);
}

/// A guest that goes on after a suspend starts no driver, and the log of its new run says all the
/// same what its driver takes and is told
#[test]
fn the_log_of_a_resumed_guest_says_what_its_driver_takes() {
    let saver = Rig::with_host(Box::new(Offers(true)));
    take_and_start(&saver, RGFX_FEATURE_EXT_BATTERY);
    let mut loader = Rig::with_host(Box::new(Offers(true)));
    load(&saver, &mut loader);
    assert_eq!(
        said(&loader),
        ["the guest's driver takes the host's battery"]
    );
    loader.device.set_battery(Some(in_use(57)));
    loader.refresh();
    told(&mut loader);
    assert_eq!(said(&loader).len(), 1);
}

#[test]
fn a_battery_reads_as_what_it_does() {
    let battery = |on_power, charging, full, minutes| {
        let battery = Battery {
            on_power,
            charging,
            full,
            percent: 80,
            minutes,
        };
        battery.to_string()
    };
    assert_eq!(battery(false, false, false, None), "80 %, in use");
    let charges = "80 %, charging, 40 min to full";
    assert_eq!(battery(true, true, false, Some(40)), charges);
    assert_eq!(battery(true, false, true, None), "80 %, on power, full");
    let held = "80 %, on power, not charging";
    assert_eq!(battery(true, false, false, None), held);
}
