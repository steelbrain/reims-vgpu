//! Whether macOS in an x86-64 VM is to advertise over Bluetooth LE through advertising sets, LE
//! Extended Advertising's, which is how AirDrop in macOS 26 has itself found.
//!
//! macOS 26.7.2 picks its way of advertising by the Bluetooth chip it takes its Mac to have, before
//! it looks at the VM's adapter, and picks one that adapter does not have; the boot argument
//! `bt_pcie_srs=1` has it use the sets ([`crate::opencore::Named::AdapterWithSets`]). On an adapter
//! that offers none the argument costs macOS its Bluetooth LE scan, and with it every LE mouse
//! (**measured**). So each start gives it only where all of this holds, and takes it out otherwise:
//! - the VM's disk holds a macOS of [`RELEASES`], and no other;
//! - the host's adapter leaves a set to the guest. The sharing service gives the host one and the
//!   guest the rest, and writes down how many those are ([`SETS`]) as it takes an adapter. An older
//!   service writes nothing, and tells no guest of sets.
//!
//! Before the service first took the adapter, BlueZ, which then has the adapter itself, says how
//! many sets it has ([`bluez`]), and the service installed has to be the one this reims-ctl carries,
//! as that one gives them to a guest. While the service runs BlueZ has only what it leaves the host.

use crate::bluetooth_address::Address;
use crate::vm::Vm;
use std::path::Path;
use std::process::Command;
use std::time::Duration;

/// The macOS releases that take the argument, by their first number: one is added once a VM with it
/// has advertised so.
const RELEASES: [&str; 1] = ["26"];

/// The file in the sharing service's state that says how many advertising sets a guest gets: the
/// adapter's address, a space and the number, in one line.
pub const SETS: &str = "guest-sets";

/// How long BlueZ may take to answer: it does in some milliseconds.
const LIMIT: Duration = Duration::from_secs(2);

/// Whether macOS in `vm`, which has a Bluetooth adapter, is to use its sets.
pub fn uses_sets(vm: &Vm) -> bool {
    let files = crate::bluetooth_sharing::Files::host();
    files.leaves_sets(&crate::bluetooth_address::of_controller, &bluez) && takes_argument(vm)
}

/// Whether each macOS on `vm`'s disk is of [`RELEASES`], and there is one.
fn takes_argument(vm: &Vm) -> bool {
    let held = crate::macos::on_disk(&vm.disk(), vm.config.disk_format).unwrap_or_default();
    let versions: Vec<&str> = held.iter().map(|m| m.version.as_str()).collect();
    all_take(&versions)
}

/// [`takes_argument`] of a disk that holds `versions`.
fn all_take(versions: &[&str]) -> bool {
    let takes = |v: &&str| v.split('.').next().is_some_and(|v| RELEASES.contains(&v));
    !versions.is_empty() && versions.iter().all(takes)
}

/// How many sets a guest gets on the adapter with `address`, as the service wrote down in `file`;
/// None where it wrote of another adapter or of none.
pub fn written(file: &Path, address: Address) -> Option<u8> {
    let text = std::fs::read_to_string(file).ok()?;
    let (of, sets) = text.strip_suffix('\n')?.split_once(' ')?;
    (Address::parse(&format!("{of}\n")) == Some(address)).then_some(())?;
    sets.parse().ok()
}

/// Whether the host's controller hci`index`, which BlueZ has, has a set for a guest beside the
/// host's. It only reads.
fn bluez(index: u16) -> bool {
    let mut busctl = Command::new("busctl");
    busctl.args(["--system", "get-property", "org.bluez"]);
    busctl.arg(format!("/org/bluez/hci{index}"));
    busctl.arg("org.bluez.LEAdvertisingManager1");
    busctl.args([
        "SupportedSecondaryChannels",
        "ActiveInstances",
        "SupportedInstances",
    ]);
    let said = crate::ask::ask_within(busctl.env("LC_ALL", "C"), LIMIT);
    said.is_ok_and(|o| o.status.success() && has_two_sets(&String::from_utf8_lossy(&o.stdout)))
}

/// Whether busctl's answer `said` is of an adapter with two sets at least: the channels, which
/// BlueZ names only with LE Extended Advertising, and the sets in use and free, a line each
/// (**measured** with BlueZ 5.88 and an adapter of 12 sets).
fn has_two_sets(said: &str) -> bool {
    let mut lines = said.lines();
    let channels = lines.next().and_then(|l| l.strip_prefix("as "));
    let named = channels.is_some_and(|l| l.split(' ').next().is_some_and(|n| n != "0"));
    let mut sets = || lines.next()?.strip_prefix("y ")?.parse::<u16>().ok();
    let (used, free) = (sets(), sets());
    named && used.zip(free).is_some_and(|(used, free)| used + free >= 2)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every macOS on the disk is to take the argument, which the one image gives them all.
    #[test]
    fn each_macos_on_the_disk_takes_the_argument() {
        assert!(all_take(&["26.7.2"]));
        assert!(all_take(&["26.0", "26.7.5"]));
        for no in [
            &[][..],
            &["15.8.2"],
            &["27.0.1"],
            &["26.7.2", "15.8.2"],
            &["2.6"],
            &["260.1"],
        ] {
            assert!(!all_take(no), "{no:?}");
        }
    }

    /// The service's word is of its adapter alone, and whole.
    #[test]
    fn the_services_word_is_of_one_adapter() {
        let env = crate::testenv::Env::new("guest-sets");
        let file = env.root.join(SETS);
        let address = |last| Address::new([2, 0, 0, 0, 0, last]).unwrap();
        assert_eq!(written(&file, address(10)), None);
        for (text, sets) in [
            ("02:00:00:00:00:0a 11\n", Some(11)),
            ("02:00:00:00:00:0a 0\n", Some(0)),
            ("02:00:00:00:00:0b 11\n", None),
            ("02:00:00:00:00:0a 11", None),
            ("02:00:00:00:00:0a\n", None),
            ("02:00:00:00:00:0a many\n", None),
            ("", None),
        ] {
            std::fs::write(&file, text).unwrap();
            assert_eq!(written(&file, address(10)), sets, "{text:?}");
        }
    }

    /// BlueZ's answer counts with its channels and two sets, whether one is in use or not.
    #[test]
    fn bluez_says_whether_there_are_two_sets() {
        let channels = "as 3 \"1M\" \"2M\" \"Coded\"\n";
        assert!(has_two_sets(&format!("{channels}y 0\ny 12\n")));
        assert!(has_two_sets(&format!("{channels}y 1\ny 1\n")));
        assert!(has_two_sets(&format!("{channels}y 12\ny 0\n")));
        for no in [
            format!("{channels}y 0\ny 1\n"),
            format!("{channels}y 12\n"),
            format!("{channels}u 0\nu 12\n"),
            "as 0\ny 0\ny 12\n".to_string(),
            "y 0\ny 12\n".to_string(),
            String::new(),
        ] {
            assert!(!has_two_sets(&no), "{no:?}");
        }
    }
}
