//! What the host's files say of a card: which it is, whether it is still plugged in, and whether
//! Wi-Fi is switched off.

use std::collections::BTreeSet;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::shown;

/// How many packets the interface called `name` has sent.
pub fn sent(name: &str) -> Option<u64> {
    let of = Path::new("/sys/class/net").join(name);
    word(&of.join("statistics/tx_packets"))?.parse().ok()
}

/// A card as it sits in the computer.
#[derive(Clone, Debug)]
pub struct Seat {
    /// The card's place, driver and maker's numbers, with none of its own address.
    pub name: String,
    /// Its driver's name ([`shown::named`]).
    pub driver: String,
    /// Its maker's number and its own, as the kernel writes them.
    numbers: String,
    /// The kernel's folder of the card's Wi-Fi.
    wifi: PathBuf,
    /// And of the device it is.
    device: PathBuf,
    /// For tests: where its crashes are, in place of the kernel's folder.
    #[cfg(test)]
    pub crashes: Option<PathBuf>,
}

fn word(path: &Path) -> Option<String> {
    fs::read_to_string(path).ok().map(|s| s.trim().to_owned())
}

/// The last part of the folder a link leads to.
fn end(link: &Path) -> Option<String> {
    Some(
        fs::canonicalize(link)
            .ok()?
            .file_name()?
            .to_string_lossy()
            .into_owned(),
    )
}

impl Seat {
    /// That of the card numbered `card`.
    pub fn of(card: u32) -> Option<Seat> {
        let mut seat = Seat::within(Path::new("/sys/class/ieee80211"), card)?;
        let loaded = |module: &str| Path::new("/sys/module").join(module).exists();
        seat.driver = shown::named(&seat.driver, &seat.numbers, loaded);
        // The tests', whose cards all have one driver.
        #[cfg(feature = "testkit")]
        if let Ok(driver) = std::env::var("RVG_TEST_DRIVER") {
            seat.driver = driver;
        }
        Some(seat)
    }

    /// What drivers have left of this card's crashes, by the kernel's names for it, each for some
    /// minutes (drivers/base/devcoredump.c). One more than before is a crash since, which the driver
    /// may have mended by itself.
    pub fn dumps(&self) -> BTreeSet<OsString> {
        #[cfg(test)]
        if let Some(crashes) = &self.crashes {
            return self.dumps_in(crashes);
        }
        self.dumps_in(Path::new("/sys/class/devcoredump"))
    }

    fn dumps_in(&self, all: &Path) -> BTreeSet<OsString> {
        let its = |dump: &fs::DirEntry| {
            let of = fs::canonicalize(dump.path().join("failing_device"));
            of.is_ok_and(|of| of == self.device)
        };
        let all = fs::read_dir(all).into_iter().flatten().flatten();
        all.filter(its).map(|dump| dump.file_name()).collect()
    }

    /// For tests: that of a card which no computer has.
    #[cfg(test)]
    pub fn made_up(driver: &str) -> Seat {
        Seat {
            name: "made up".into(),
            driver: driver.into(),
            numbers: String::new(),
            wifi: PathBuf::from("/nowhere/wifi"),
            device: PathBuf::from("/nowhere/device"),
            crashes: None,
        }
    }

    /// For tests: one whose device is at `device`, and whose crashes leave something in `crashes`.
    #[cfg(test)]
    pub fn made_up_at(driver: &str, device: &Path, crashes: &Path) -> Seat {
        Seat {
            device: device.into(),
            crashes: Some(crashes.into()),
            ..Seat::made_up(driver)
        }
    }

    fn within(cards: &Path, card: u32) -> Option<Seat> {
        let mut cards = fs::read_dir(cards).ok()?.flatten().map(|c| c.path());
        let wifi = cards.find(|c| word(&c.join("index")) == Some(card.to_string()))?;
        let device = fs::canonicalize(wifi.join("device")).ok()?;
        let of = |names: [&str; 2], at: &Path| {
            let [a, b] = names.map(|name| word(&at.join(name)));
            Some(format!("{}:{}", a?, b?))
        };
        // A USB card's numbers are at the device its interface is a part of.
        let numbers = of(["vendor", "device"], &device)
            .or_else(|| of(["idVendor", "idProduct"], device.parent()?))
            .unwrap_or_default();
        let place = device.file_name()?.to_string_lossy().into_owned();
        let driver = end(&device.join("driver")).unwrap_or_default();
        Some(Seat {
            name: format!("{place} {numbers} {driver}"),
            driver,
            numbers,
            wifi,
            device,
            #[cfg(test)]
            crashes: None,
        })
    }

    /// The number its card has now: another one where its driver started it again from nothing.
    pub fn number(&self) -> Option<u32> {
        let mut cards = fs::read_dir(self.device.join("ieee80211")).ok()?.flatten();
        cards.find_map(|c| word(&c.path().join("index"))?.parse().ok())
    }

    /// Whether the device is still in the computer.
    pub fn there(&self) -> bool {
        self.device.exists()
    }

    /// Whether a switch, or a program's, has the card's radio off.
    pub fn off(&self) -> bool {
        let parts = fs::read_dir(&self.wifi).into_iter().flatten().flatten();
        let mut switches = parts.filter(|p| p.file_name().to_string_lossy().starts_with("rfkill"));
        switches.any(|s| {
            ["soft", "hard"]
                .iter()
                .any(|kind| word(&s.path().join(kind)).is_some_and(|w| w != "0"))
        })
    }
}

/// Whether the interface named `name` is up.
pub fn up(name: &str) -> bool {
    let flags = word(&Path::new("/sys/class/net").join(name).join("flags"));
    let flags = flags.and_then(|f| u32::from_str_radix(f.strip_prefix("0x")?, 16).ok());
    flags.is_some_and(|f| f & 1 != 0)
}

/// Whether the interface named `name` carries what is sent: a station's does once its connection
/// stands, its keys agreed on. That is RFC 2863's "up", which the program that joins tells the kernel
/// then and no sooner (wpa_supplicant at its state COMPLETED). By one that leaves it to the kernel an
/// interface is up from the association on: with that the link could be back while the keys are agreed
/// on.
pub fn carries(name: &str) -> bool {
    let is = word(&Path::new("/sys/class/net").join(name).join("operstate"));
    is.is_some_and(|is| !["down", "dormant", "lowerlayerdown", "notpresent"].contains(&&*is))
}

/// The kernel's release.
pub fn release() -> String {
    word(Path::new("/proc/sys/kernel/osrelease")).unwrap_or_default()
}

/// What tells this start of the computer from another.
pub fn start() -> String {
    word(Path::new("/proc/sys/kernel/random/boot_id")).unwrap_or_default()
}

/// How long the computer runs since that, in microseconds, the time asleep among it.
pub fn runs() -> u64 {
    let mut up = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: the time is live. It is left at 0 where there is no such clock.
    unsafe { libc::clock_gettime(libc::CLOCK_BOOTTIME, &raw mut up) };
    let up = Duration::new(
        up.tv_sec.try_into().unwrap_or(0),
        up.tv_nsec.try_into().unwrap_or(0),
    );
    up.as_micros().try_into().unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    #[test]
    fn a_card_is_named_by_its_place_and_numbers() {
        // The links below name what they lead to in full.
        let dir = std::path::absolute(std::env::temp_dir()).unwrap();
        let root = dir.join(format!("rvg-seat-{}", std::process::id()));
        let write = |path: &str, text: &str| {
            let path = root.join(path);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, text).unwrap();
        };
        write("pci/0000:02:00.0/vendor", "0x1\n");
        write("pci/0000:02:00.0/device", "0x2\n");
        write("usb/1-4/idVendor", "0a\n");
        write("usb/1-4/idProduct", "0b\n");
        write("usb/1-4/1-4:1.0/x", "");
        write("drivers/one/x", "");
        write("cards/phy0/index", "0\n");
        write("cards/phy0/rfkill3/soft", "0\n");
        write("cards/phy0/rfkill3/hard", "0\n");
        write("cards/other/index", "7\n");
        symlink(
            root.join("drivers/one"),
            root.join("pci/0000:02:00.0/driver"),
        )
        .unwrap();
        symlink(
            root.join("pci/0000:02:00.0"),
            root.join("cards/phy0/device"),
        )
        .unwrap();
        symlink(
            root.join("usb/1-4/1-4:1.0"),
            root.join("cards/other/device"),
        )
        .unwrap();
        let of = |card| Seat::within(&root.join("cards"), card);
        let (pci, usb) = (of(0).unwrap(), of(7).unwrap());
        assert_eq!(pci.name, "0000:02:00.0 0x1:0x2 one");
        assert_eq!(usb.name, "1-4:1.0 0a:0b ");
        assert_eq!((&*pci.driver, &*usb.driver), ("one", ""));
        assert_eq!((&*pci.numbers, &*usb.numbers), ("0x1:0x2", "0a:0b"));
        assert!(of(1).is_none());
        // A crash of its own, and one of another device's.
        let dumps = root.join("dumps");
        assert!(pci.dumps_in(&dumps).is_empty());
        for (name, of) in [("devcd1", "pci/0000:02:00.0"), ("devcd2", "usb/1-4")] {
            write(&format!("dumps/{name}/data"), "");
            symlink(root.join(of), dumps.join(name).join("failing_device")).unwrap();
        }
        assert_eq!(pci.dumps_in(&dumps), BTreeSet::from(["devcd1".into()]));
        assert_eq!(pci.number(), None);
        write("pci/0000:02:00.0/ieee80211/phy4/index", "4\n");
        assert_eq!(pci.number(), Some(4));
        assert!(!pci.off() && pci.there());
        write("cards/phy0/rfkill3/soft", "1\n");
        assert!(pci.off() && !usb.off());
        fs::remove_dir_all(root.join("usb")).unwrap();
        assert!(!usb.there());
        fs::remove_dir_all(&root).unwrap();
    }
}
