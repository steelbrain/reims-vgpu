//! The battery of a Linux host: the kernel's power supplies, a directory each in
//! `/sys/class/power_supply` whose files are its properties (the kernel's
//! `Documentation/ABI/testing/sysfs-class-power`). Anyone may read them.
//!
//! - A supply of type `Battery` counts where its `scope` is not `Device`, as a mouse's, a
//!   controller's or a pen's is, and where it is `present`.
//! - One of another type but `UPS`, a charger or a USB port, powers the host where its `online` is
//!   not 0. Where none is, as on a laptop that takes its power over USB-C and names its other charger
//!   alone, the host is powered where a battery says that it charges, is full or is kept from
//!   charging, and none discharges. One whose kernel names none runs on power where no battery
//!   discharges. `supplies.txt` beside this has the cases, which reims-ctl's report goes by too.
//! - A battery that says `Not charging` or `Full` while power is drawn, with no charger in use,
//!   discharges. The firmware of some laptops, ASUS' Vivobooks among them, leaves that out every
//!   second or so while they are unplugged. Linux mends it itself from its commit d5a44e41ef07 on,
//!   which 7.3 doesn't have.
//! - Energies are in microwatt-hours and charges in microampere-hours: each battery's are brought to
//!   the first by its voltage, as two batteries of a laptop can have different ones.
//!
//! The time left is the energy over the power drawn, which moves with what the host does each second.
//! So it goes by the power of the last reads together, the last one weighing [`WEIGHT`].

use std::io;
use std::os::fd::{AsRawFd as _, FromRawFd as _, OwnedFd};
use std::path::{Path, PathBuf};
use std::time::Duration;

use reims_vgpu_graphics::Battery;
use reims_vgpu_graphics::trip::now_ns;

use super::{Woke, percent_of, sleep};

pub(super) use super::sleep::Waker;

/// The longest between two reads while there is a battery: its charge and its time left move by then
/// where no change is said.
pub(super) const EVERY: Duration = Duration::from_secs(30);
/// Where the kernel has them.
const SUPPLIES: &str = "/sys/class/power_supply";
/// What the last power read weighs in the one the time left goes by.
const WEIGHT: f64 = 0.25;
/// More than the kernel puts into one uevent.
const UEVENT: usize = 8192;

/// What reads the supplies.
pub(super) struct Source {
    supplies: PathBuf,
    sleeper: sleep::Sleeper,
    /// The kernel's uevents; `None` where the host allows none, as a sandbox can. It is then read by
    /// its time alone.
    uevents: Option<OwnedFd>,
    /// The power the batteries gave or took at the last reads, in microwatts, and whether they
    /// charged.
    power: Option<(bool, f64)>,
}

impl Source {
    /// The host's, with its waker.
    pub(super) fn new() -> io::Result<(Source, Waker)> {
        Self::at(SUPPLIES.into())
    }

    /// One over the supplies in `supplies`.
    pub(super) fn at(supplies: PathBuf) -> io::Result<(Source, Waker)> {
        let (sleeper, waker) = sleep::pair()?;
        let source = Source {
            supplies,
            sleeper,
            uevents: uevents().ok(),
            power: None,
        };
        Ok((source, waker))
    }

    /// The host's battery now; `None` without one.
    pub(super) fn read(&mut self) -> Option<Battery> {
        let sum = Sum::of(&self.supplies);
        let battery = sum.battery()?;
        let charging = battery.charging;
        self.power = sum.power.filter(|&power| power > 0.0).map(|now| {
            let power = match self.power {
                Some((was, power)) if was == charging => power + (now - power) * WEIGHT,
                _ => now,
            };
            (charging, power)
        });
        let left = match (charging, sum.discharging) {
            (true, _) => sum.full - sum.now,
            (_, true) => sum.now,
            _ => return Some(battery),
        };
        let hours = self.power.map(|(_, power)| left.max(0.0) / power);
        Some(Battery {
            minutes: hours.map(|hours| (hours * 60.0).round() as u32),
            ..battery
        })
    }

    /// Sleeps for `time` at most, or until a power supply changes.
    pub(super) fn wait(&mut self, time: Duration) -> Woke {
        let Some(uevents) = self.uevents.as_ref().map(|fd| fd.as_raw_fd()) else {
            self.sleeper.sleep(time, None);
            return Woke::Asked;
        };
        let ends = now_ns().saturating_add(u64::try_from(time.as_nanos()).unwrap_or(u64::MAX));
        // Most uevents are of other devices, and the sleep goes on.
        loop {
            let left = Duration::from_nanos(ends.saturating_sub(now_ns()));
            if !self.sleeper.sleep(left, Some(uevents)) {
                return Woke::Asked;
            }
            if power_changed(uevents) {
                return Woke::Changed;
            }
        }
    }
}

/// The batteries together.
#[derive(Default)]
struct Sum {
    /// What they hold and what they hold when full, in microwatt-hours.
    now: f64,
    full: f64,
    /// The power they give or take; `None` where one of them does not say.
    power: Option<f64>,
    /// How full the kernel says the one battery is.
    percent: Option<u32>,
    batteries: u32,
    charging: bool,
    discharging: bool,
    /// One says that it neither charges nor discharges, and power is drawn.
    drawn: bool,
    /// One says what it does only while the host is powered: it charges, is full or is kept from it.
    powered: bool,
    /// Each says that it is full.
    all_full: bool,
    /// A charger is in use; `None` where none is named.
    online: Option<bool>,
}

impl Sum {
    fn of(supplies: &Path) -> Sum {
        let mut sum = Sum {
            power: Some(0.0),
            all_full: true,
            ..Sum::default()
        };
        for supply in std::fs::read_dir(supplies).into_iter().flatten().flatten() {
            sum.add(&supply.path());
        }
        sum.discharging |= sum.drawn && sum.online != Some(true);
        sum
    }

    /// Adds the supply in `supply`.
    fn add(&mut self, supply: &Path) {
        let text = |file: &str| {
            let text = std::fs::read_to_string(supply.join(file)).ok()?;
            Some(text.trim().to_owned())
        };
        let number = |file: &str| text(file)?.parse::<f64>().ok();
        if text("scope").as_deref() == Some("Device") {
            return;
        }
        match text("type").as_deref() {
            Some("Battery") => {}
            None | Some("UPS") => return,
            Some(_) => {
                if let Some(online) = number("online") {
                    *self.online.get_or_insert(false) |= online != 0.0;
                }
                return;
            }
        }
        if number("present") == Some(0.0) {
            return;
        }
        // Each in microwatt-hours or microwatts, from the amperes at the voltage it is made for.
        let volts = number("voltage_min_design")
            .filter(|&volts| volts > 0.0)
            .or_else(|| number("voltage_now"))
            .map(|microvolts| microvolts / 1e6);
        let energy =
            |watts: &str, amperes: &str| number(watts).or_else(|| Some(number(amperes)? * volts?));
        let percent = number("capacity").map(|percent| percent.clamp(0.0, 100.0));
        let full = energy("energy_full", "charge_full").filter(|&full| full > 0.0);
        let now = energy("energy_now", "charge_now");
        let (now, full) = match (now, full, percent) {
            (Some(now), Some(full), _) => (now, full),
            (_, Some(full), Some(percent)) => (full * percent / 100.0, full),
            // One that says its share alone counts as one of 50 Wh, a common laptop's, whose time
            // left no one knows.
            (_, _, Some(percent)) => {
                self.power = None;
                (percent * 0.5e6, 50e6)
            }
            _ => return,
        };
        self.now += now;
        self.full += full;
        self.batteries += 1;
        self.percent = percent.map(|percent| percent.round() as u32);
        let status = text("status").unwrap_or_default();
        self.charging |= status == "Charging";
        self.discharging |= status == "Discharging";
        self.powered |= matches!(&*status, "Charging" | "Full" | "Not charging");
        let draws = (number("power_now").or_else(|| number("current_now")))
            .is_some_and(|power| power != 0.0);
        self.drawn |= draws && matches!(&*status, "Full" | "Not charging");
        self.all_full &= status == "Full";
        // Some drivers give it below 0 while the battery discharges.
        let power = energy("power_now", "current_now").map(f64::abs);
        self.power = self.power.zip(power).map(|(sum, power)| sum + power);
    }

    /// The battery they are, with no time left. `None` where there is none.
    fn battery(&self) -> Option<Battery> {
        let percent = (self.percent)
            .filter(|_| self.batteries == 1)
            .or_else(|| percent_of(self.now, self.full))?;
        let on_power = match self.online {
            Some(true) => true,
            Some(false) => self.powered && !self.discharging,
            None => !self.discharging,
        };
        Some(Battery {
            on_power,
            // One of two can charge while the other gives the host its power.
            charging: self.charging && on_power,
            full: self.all_full && on_power,
            percent,
            minutes: None,
        })
    }
}

/// A socket of the kernel's uevents, which a user may listen to.
fn uevents() -> io::Result<OwnedFd> {
    let kind = libc::SOCK_RAW | libc::SOCK_CLOEXEC | libc::SOCK_NONBLOCK;
    // SAFETY: a call with no pointers.
    let fd = unsafe { libc::socket(libc::AF_NETLINK, kind, libc::NETLINK_KOBJECT_UEVENT) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: the descriptor was just made, and nothing else has it.
    let fd = unsafe { OwnedFd::from_raw_fd(fd) };
    // SAFETY: a `sockaddr_nl` of zeros is one.
    let mut address: libc::sockaddr_nl = unsafe { std::mem::zeroed() };
    address.nl_family = libc::AF_NETLINK as libc::sa_family_t;
    // The kernel's own, before udev's rules.
    address.nl_groups = 1;
    let length = size_of_val(&address) as libc::socklen_t;
    // SAFETY: the address is live, and of the length given.
    if unsafe { libc::bind(fd.as_raw_fd(), (&raw const address).cast(), length) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(fd)
}

/// Takes every uevent that waits: whether one was a power supply's, or some were lost.
fn power_changed(uevents: libc::c_int) -> bool {
    let mut uevent = [0_u8; UEVENT];
    let mut changed = false;
    loop {
        // SAFETY: the buffer is live and of the length given.
        let got = unsafe { libc::recv(uevents, uevent.as_mut_ptr().cast(), UEVENT, 0) };
        match usize::try_from(got) {
            Ok(got) => changed |= of_a_supply(&uevent[..got.min(UEVENT)]),
            Err(_) if io::Error::last_os_error().raw_os_error() == Some(libc::ENOBUFS) => {
                changed = true;
            }
            Err(_) => return changed,
        }
    }
}

/// Whether `uevent`, its lines ended by zeros, is a power supply's.
fn of_a_supply(uevent: &[u8]) -> bool {
    (uevent.split(|&byte| byte == 0)).any(|line| line == b"SUBSYSTEM=power_supply")
}

#[cfg(test)]
mod tests {
    use super::super::BatteryWatch;
    use super::*;

    /// A made-up `/sys/class/power_supply`, removed as it drops.
    struct Supplies(PathBuf);

    impl Supplies {
        fn new(name: &str) -> Supplies {
            let name = format!("rvg-battery-{name}-{}", std::process::id());
            let supplies = Supplies(std::env::temp_dir().join(name));
            let _ = std::fs::remove_dir_all(&supplies.0);
            std::fs::create_dir(&supplies.0).unwrap();
            supplies
        }

        /// Writes the files of the supply `name`, each `file=value`.
        fn has(&self, name: &str, files: &str) {
            let supply = self.0.join(name);
            std::fs::create_dir_all(&supply).unwrap();
            for file in files.split_whitespace() {
                let (file, value) = file.split_once('=').unwrap();
                let value = value.replace('_', " ");
                std::fs::write(supply.join(file), format!("{value}\n")).unwrap();
            }
        }

        fn source(&self) -> Source {
            Source::at(self.0.clone()).unwrap().0
        }

        fn read(&self) -> Option<Battery> {
            self.source().read()
        }
    }

    impl Drop for Supplies {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// A laptop's battery: half of 60 Wh.
    const HALF: &str =
        "type=Battery present=1 energy_now=30000000 energy_full=60000000 capacity=50";

    fn battery(on_power: bool, charging: bool, percent: u32, minutes: Option<u32>) -> Battery {
        Battery {
            on_power,
            charging,
            full: false,
            percent,
            minutes,
        }
    }

    /// A battery in use, charging, kept from charging at a limit, and full
    #[test]
    fn a_laptops_battery_is_read_in_each_state() {
        let host = Supplies::new("states");
        host.has("AC", "type=Mains online=0");
        host.has("BAT0", HALF);
        host.has("BAT0", "status=Discharging power_now=10000000");
        assert_eq!(host.read(), Some(battery(false, false, 50, Some(180))));
        host.has("AC", "online=1");
        host.has("BAT0", "status=Charging power_now=60000000");
        assert_eq!(host.read(), Some(battery(true, true, 50, Some(30))));
        host.has("BAT0", "status=Not_charging power_now=0");
        assert_eq!(host.read(), Some(battery(true, false, 50, None)));
        host.has("BAT0", "status=Full capacity=100");
        let full = Battery {
            full: true,
            ..battery(true, false, 100, None)
        };
        assert_eq!(host.read(), Some(full));
    }

    /// A host with no battery, one whose battery is out, and one with a mouse's, a pen's and a UPS's
    /// alone: none of them has one
    #[test]
    fn only_a_battery_that_runs_the_host_counts() {
        let host = Supplies::new("none");
        assert_eq!(host.read(), None);
        host.has("AC", "type=Mains online=1");
        host.has(
            "hidpp_battery_0",
            "type=Battery scope=Device present=1 capacity=7",
        );
        host.has("ups", "type=UPS capacity=100 status=Full");
        host.has("BAT0", "type=Battery present=0");
        assert_eq!(host.read(), None);
        host.has("BAT0", "present=1 capacity=80 status=Discharging");
        host.has("AC", "online=0");
        // Its share alone says no time.
        assert_eq!(host.read(), Some(battery(false, false, 80, None)));
        assert_eq!(Source::at("/nowhere".into()).unwrap().0.read(), None);
    }

    /// A battery that goes and comes back while the VM runs, with another charge, is told each time
    #[test]
    fn a_battery_goes_and_comes() {
        let host = Supplies::new("goes");
        host.has("BAT0", HALF);
        let (told, tells) = std::sync::mpsc::channel();
        let source = Source::at(host.0.clone());
        let watch = BatteryWatch::start_over(source, move |battery: Option<Battery>| {
            told.send(battery.map(|battery| battery.percent)).is_ok()
        });
        let watch = watch.expect("a thread reads the battery");
        // A uevent of the host's own can have it read once more in between.
        let comes = |percent| {
            let soon = Duration::from_secs(60);
            while tells.recv_timeout(soon).expect("it is told") != percent {}
        };
        comes(Some(50));
        std::fs::remove_dir_all(host.0.join("BAT0")).unwrap();
        watch.read_again();
        comes(None);
        host.has("BAT0", HALF);
        host.has("BAT0", "energy_now=12000000 capacity=20");
        watch.read_again();
        comes(Some(20));
    }

    /// What a laptop leaves out is left out: no time without the power drawn, no battery without a
    /// charge, and a charge worked out where the kernel gives no share
    #[test]
    fn what_a_laptop_does_not_say_is_not_made_up() {
        let host = Supplies::new("less");
        host.has("AC", "type=Mains online=0");
        host.has("BAT0", HALF);
        host.has("BAT0", "status=Discharging");
        assert_eq!(host.read(), Some(battery(false, false, 50, None)));
        host.has("BAT1", "type=Battery status=Discharging");
        assert_eq!(host.read(), Some(battery(false, false, 50, None)));
        let host = Supplies::new("share");
        host.has(
            "BAT0",
            "type=Battery energy_now=12000000 energy_full=48000000",
        );
        assert_eq!(host.read(), Some(battery(true, false, 25, None)));
    }

    /// A laptop that takes its power over USB-C can name a charger that is not in use alone: its
    /// battery then says that the host is powered, and one that discharges says that it is not
    #[test]
    fn a_laptop_powered_over_usb_c_is_on_power() {
        let host = Supplies::new("usb-c");
        host.has("AC", "type=Mains online=0");
        host.has("BAT0", HALF);
        host.has("BAT0", "status=Charging power_now=60000000");
        assert_eq!(host.read(), Some(battery(true, true, 50, Some(30))));
        host.has("BAT0", "status=Not_charging power_now=0");
        assert_eq!(host.read(), Some(battery(true, false, 50, None)));
        host.has("BAT1", HALF);
        host.has("BAT1", "status=Discharging power_now=10000000");
        assert_eq!(host.read(), Some(battery(false, false, 50, Some(360))));
        // What neither says is not made up.
        host.has("BAT0", "status=Unknown");
        host.has("BAT1", "status=Unknown power_now=0");
        assert_eq!(host.read(), Some(battery(false, false, 50, None)));
    }

    /// A laptop whose firmware leaves out now and then that its battery discharges stays in use, with
    /// its time left, full or not
    #[test]
    fn a_battery_that_gives_power_is_in_use_whatever_it_says() {
        let host = Supplies::new("drawn");
        host.has("AC", "type=Mains online=0");
        host.has("BAT0", HALF);
        for status in ["Discharging", "Not_charging", "Full"] {
            host.has("BAT0", &format!("status={status} power_now=10000000"));
            let in_use = battery(false, false, 50, Some(180));
            assert_eq!(host.read(), Some(in_use), "{status}");
        }
    }

    /// Whether the host runs on its battery is told as reims-ctl's report tells it, in every case
    /// that its test reads too
    #[test]
    fn whether_it_runs_on_its_battery_is_as_a_report_says() {
        let mut read = 0;
        for case in include_str!("supplies.txt").lines() {
            if case.is_empty() || case.starts_with('#') {
                continue;
            }
            let host = Supplies::new("cases");
            let mut parts = case.split('|').map(str::trim);
            let want = match parts.next().unwrap() {
                "power" => Some(true),
                "battery" => Some(false),
                "none" => None,
                _ => panic!("{case}"),
            };
            for supply in parts {
                let (name, files) = supply.split_once(' ').unwrap();
                host.has(name, files);
            }
            assert_eq!(host.read().map(|battery| battery.on_power), want, "{case}");
            read += 1;
        }
        assert!(read >= 25, "{read}");
    }

    /// Charges in ampere-hours are as energies, a current below 0 is as one above it, and a battery
    /// that discharges where no charger is named is in use
    #[test]
    fn a_battery_in_ampere_hours_is_read() {
        let host = Supplies::new("amperes");
        host.has(
            "BAT1",
            "type=Battery status=Discharging charge_now=2000000 charge_full=4000000 \
             current_now=-1000000 voltage_min_design=11400000 voltage_now=12000000 capacity=50",
        );
        assert_eq!(host.read(), Some(battery(false, false, 50, Some(120))));
        host.has("BAT1", "status=Not_charging current_now=0");
        assert_eq!(host.read(), Some(battery(true, false, 50, None)));
    }

    /// The files of a laptop as its kernel gave them, plugged in and kept at its charge limit: its
    /// battery counts in ampere-hours, and its charger has no more than a state
    #[test]
    fn a_real_laptop_at_its_charge_limit_is_read() {
        let host = Supplies::new("laptop");
        host.has("ADP1", "type=Mains online=1");
        host.has(
            "BAT1",
            "type=Battery status=Not_charging present=1 technology=Li-ion cycle_count=0 \
             voltage_min_design=15400000 voltage_now=16564000 current_now=0 \
             charge_full_design=5675000 charge_full=4971000 charge_now=4536000 capacity=91 \
             capacity_level=Normal",
        );
        assert_eq!(host.read(), Some(battery(true, false, 91, None)));
    }

    /// Two batteries count by what they hold: 20 of 20 Wh and 20 of 60 Wh are half, and one that
    /// waits while the other gives the power takes none of the time
    #[test]
    fn two_batteries_are_one() {
        let host = Supplies::new("two");
        host.has("AC", "type=Mains online=0");
        let (a, b) = (
            "energy_now=20000000 energy_full=20000000",
            "energy_now=20000000 energy_full=60000000",
        );
        host.has("BAT0", a);
        host.has(
            "BAT0",
            "type=Battery status=Not_charging capacity=100 power_now=0",
        );
        host.has("BAT1", b);
        host.has(
            "BAT1",
            "type=Battery status=Discharging capacity=33 power_now=8000000",
        );
        assert_eq!(host.read(), Some(battery(false, false, 50, Some(300))));
    }

    /// The time left follows a change of the power drawn over several reads, and starts anew as the
    /// battery charges
    #[test]
    fn the_time_left_goes_by_several_reads() {
        let host = Supplies::new("time");
        host.has("AC", "type=Mains online=0");
        host.has("BAT0", HALF);
        host.has("BAT0", "status=Discharging power_now=10000000");
        let mut source = host.source();
        let mut minutes = || source.read().unwrap().minutes.unwrap();
        assert_eq!(minutes(), 180);
        host.has("BAT0", "power_now=30000000");
        assert_eq!(minutes(), 120, "15 W of 10 W and then 30 W");
        for _ in 0..20 {
            minutes();
        }
        assert_eq!(minutes(), 60);
        host.has("AC", "online=1");
        host.has("BAT0", "status=Charging power_now=60000000");
        assert_eq!(minutes(), 30);
    }

    /// A wait ends at a wake, one from before it among them, and at no uevent but a power supply's
    #[test]
    fn a_wait_ends_at_a_wake_or_a_power_supplys_uevent() {
        let (mut source, waker) = Source::new().unwrap();
        waker.wake();
        assert_eq!(source.wait(Duration::from_secs(60)), Woke::Asked);
        let supply = b"change@/devices/BAT0\0ACTION=change\0SUBSYSTEM=power_supply\0SEQNUM=7\0";
        assert!(of_a_supply(supply));
        assert!(!of_a_supply(
            b"add@/devices/usb1\0ACTION=add\0SUBSYSTEM=usb\0SEQNUM=8\0"
        ));
    }
}
