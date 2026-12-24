//! Whether macOS in an x86-64 VM is to advertise over Bluetooth LE through advertising sets, LE
//! Extended Advertising's, which is how AirDrop in macOS 15 and 26 has itself found.
//!
//! macOS 15.8.2 and 26.7.2 pick their way of advertising by the Bluetooth chip they take their Mac
//! to have, before they look at the VM's adapter, and pick one that adapter does not have; the boot
//! argument `bt_pcie_srs=1` has them use the sets ([`crate::opencore::Named::AdapterWithSets`]), as
//! it has 15.7.9 (**measured** on all three: AirDrop's advertisement is then set). On an adapter
//! that offers none the argument costs macOS its Bluetooth LE scan, and with it every LE mouse
//! (**measured** on 26.7.2). So each start gives it only where all of this holds, and takes it out
//! otherwise:
//! - the VM's disk holds a macOS of [`RELEASES`], and no other;
//! - the sharing service installed is the one beside QEMU, so that it and QEMU's adapter model both
//!   know [`VARIABLE`];
//! - the host's adapter leaves a set to the guest. The service gives the host one and the guest the
//!   rest, and writes down how many those are ([`SETS`]) as it takes an adapter: so a VM's first
//!   start after the service's install goes without the argument.
//!
//! The adapter's side goes by the argument too: QEMU gets [`VARIABLE`] where the image holds it and
//! the service is the one beside QEMU ([`told`]), and the service tells no other guest that its
//! adapter has LE Extended Advertising. Of an adapter that lacks it, the service tells none.

use crate::bluetooth_address::Address;
use crate::bluetooth_sharing::Files;
use crate::opencore::Named;
use crate::vm::Vm;
use std::path::Path;

/// The macOS releases that take the argument, by their first numbers: one is added once a VM with
/// it has advertised so.
const RELEASES: [&str; 3] = ["15.7", "15.8", "26"];

/// The file in the sharing service's state that says how many advertising sets a guest gets: the
/// adapter's address, a space and the number, in one line.
pub const SETS: &str = "guest-sets";

/// The variable of QEMU's by which its adapter model names the guest to the service as one that
/// uses advertising sets, with the value 1.
pub const VARIABLE: &str = "REIMS_VGPU_BLUETOOTH_SETS";

/// What the OpenCore image of `vm`, which has a Bluetooth adapter at this start, is to name.
pub fn named(vm: &Vm) -> Named {
    let leaves = Files::host().leaves_sets(&crate::bluetooth_address::of_controller);
    named_where(vm, leaves)
}

/// [`named`] where the host `leaves` a guest sets, or not.
fn named_where(vm: &Vm, leaves: bool) -> Named {
    if leaves && crate::macos::holds_only(vm, &RELEASES) {
        Named::AdapterWithSets
    } else {
        Named::Adapter
    }
}

/// Whether `vm`, which has a Bluetooth adapter at this start, uses its sets: macOS in it has the
/// argument, as its image stands. What the service wrote of the adapter doesn't count here: a VM
/// that comes back from a suspend runs with the argument it had, also where the service was
/// installed anew since and has yet to write.
pub fn told(vm: &Vm) -> bool {
    told_by(vm, &|| Files::host().is_this_installs())
}

/// [`told`] where `this_installs` says whether the service is the one beside QEMU.
fn told_by(vm: &Vm, this_installs: &dyn Fn() -> bool) -> bool {
    crate::opencore::uses_bluetooth_sets(vm) && this_installs()
}

/// How many sets a guest gets on the adapter with `address`, as the service wrote down in `file`;
/// None where it wrote of another adapter or of none.
pub fn written(file: &Path, address: Address) -> Option<u8> {
    let text = std::fs::read_to_string(file).ok()?;
    let (of, sets) = text.strip_suffix('\n')?.split_once(' ')?;
    (Address::parse(&format!("{of}\n")) == Some(address)).then_some(())?;
    sets.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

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

    /// The adapter's sets go with the argument, whoever wrote it, and only with the service of this
    /// install: not to a VM without it, nor to an arm64 one, which has no OpenCore image.
    #[test]
    fn only_a_guest_with_the_argument_is_told_of_sets() {
        let env = crate::testenv::Env::new("guests-told-of-sets");
        for (args, has) in [
            ("-v", false),
            ("bt_pcie_srs=0", false),
            ("bt_pcie_srs=1 bt_pcie_srs=0", false),
            ("bt_pcie_srs=1", true),
            ("bt_pcie_srs=1 -v bt-transport-override=0", true),
        ] {
            let mut vm = crate::opencore::tests::with_boot_args(&env.root, args);
            assert_eq!(told_by(&vm, &|| true), has, "{args}");
            assert!(!told_by(&vm, &|| false), "{args}");
            vm.config.q35 = None;
            vm.config.profile = crate::host::Profile::VmappleArm64;
            assert!(!told_by(&vm, &|| true), "{args}");
        }
    }

    /// A start gives the argument to the releases that take it alone, and with it the sets; both go
    /// where the host leaves it none.
    #[test]
    fn a_start_gives_the_argument_and_the_sets_together() {
        let env = crate::testenv::Env::new("argument-and-sets");
        let vm = crate::opencore::tests::with_boot_args(&env.root, "-v");
        let starts = |leaves| {
            crate::opencore::match_bluetooth(&vm, named_where(&vm, leaves)).unwrap();
            told_by(&vm, &|| true)
        };
        for (version, build, has) in [
            ("14.8.9", "23J631", false),
            ("15.6.1", "24G90", false),
            ("15.7.9", "24G830", true),
            ("15.8.2", "24H232", true),
            ("26.7.2", "25G332", true),
        ] {
            crate::macos::tests::macos_disk(&vm.disk(), version, build);
            assert!(!starts(false), "{version}");
            assert_eq!(starts(true), has, "{version}");
            // As it comes back from a suspend: nothing but its image is asked.
            assert_eq!(told_by(&vm, &|| true), has, "{version}");
            assert!(!starts(false), "{version}");
        }
    }
}
