//! Whether macOS in an x86-64 VM is to advertise over Bluetooth LE through advertising sets, LE
//! Extended Advertising's, which is how AirDrop in macOS 26 has itself found.
//!
//! macOS 26.7.2 picks its way of advertising by the Bluetooth chip it takes its Mac to have, before
//! it looks at the VM's adapter, and picks one that adapter does not have; the boot argument
//! `bt_pcie_srs=1` has it use the sets ([`crate::opencore::Named::AdapterWithSets`]). On an adapter
//! that offers none the argument costs macOS its Bluetooth LE scan, and with it every LE mouse
//! (**measured**). So each start gives it only where all of this holds, and takes it out otherwise:
//! - the VM's disk holds a macOS of [`RELEASES`], and no other;
//! - the sharing service installed is the one beside QEMU, so that it and QEMU's adapter model both
//!   know [`VARIABLE`];
//! - the host's adapter leaves a set to the guest. The service gives the host one and the guest the
//!   rest, and writes down how many those are ([`SETS`]) as it takes an adapter: so a VM's first
//!   start after the service's install goes without the argument.
//!
//! The adapter's side goes by the argument too: QEMU gets [`VARIABLE`] where the image holds it and
//! the same conditions hold ([`told`]), and the service tells no other guest that its adapter has
//! LE Extended Advertising.

use crate::bluetooth_address::Address;
use crate::opencore::Named;
use crate::vm::Vm;
use std::path::Path;

/// The macOS releases that take the argument, by their first numbers: one is added once a VM with it
/// has advertised so.
const RELEASES: [&str; 1] = ["26"];

/// The file in the sharing service's state that says how many advertising sets a guest gets: the
/// adapter's address, a space and the number, in one line.
pub const SETS: &str = "guest-sets";

/// The variable of QEMU's by which its adapter model names the guest to the service as one that
/// uses advertising sets, with the value 1.
pub const VARIABLE: &str = "REIMS_VGPU_BLUETOOTH_SETS";

/// What the OpenCore image of `vm`, which has a Bluetooth adapter at this start, is to name.
pub fn named(vm: &Vm) -> Named {
    if uses(vm, &host_leaves_sets) {
        Named::AdapterWithSets
    } else {
        Named::Adapter
    }
}

/// Whether `vm`, which has a Bluetooth adapter at this start, uses its sets: macOS in it has the
/// argument, as its image stands, and may have it.
pub fn told(vm: &Vm) -> bool {
    told_where(vm, &host_leaves_sets)
}

/// [`told`] where the host leaves a guest sets by `leaves`.
fn told_where(vm: &Vm, leaves: &dyn Fn() -> bool) -> bool {
    crate::opencore::uses_bluetooth_sets(vm) && uses(vm, leaves)
}

/// Whether macOS in `vm` is to use the sets, which the host leaves it by `leaves`.
fn uses(vm: &Vm, leaves: &dyn Fn() -> bool) -> bool {
    leaves() && crate::macos::holds_only(vm, &RELEASES)
}

fn host_leaves_sets() -> bool {
    crate::bluetooth_sharing::Files::host().leaves_sets(&crate::bluetooth_address::of_controller)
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

    const SETS_ARGUMENT: &str = "bt_pcie_srs=1";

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

    /// The argument and the adapter's sets go together: a start gives both to a macOS 26 alone,
    /// where the host leaves it sets, and the sets to no guest without the argument.
    #[test]
    fn only_a_guest_with_the_argument_is_told_of_sets() {
        let env = crate::testenv::Env::new("guests-told-of-sets");
        let vm = crate::opencore::tests::with_boot_args(&env.root, "-v");
        let starts = |vm: &Vm, leaves: bool| {
            let named = match uses(vm, &|| leaves) {
                true => Named::AdapterWithSets,
                false => Named::Adapter,
            };
            crate::opencore::match_bluetooth(vm, named).unwrap();
            told_where(vm, &|| leaves)
        };
        for (version, build, has) in [("15.8.2", "24H222", false), ("26.7.2", "25G332", true)] {
            crate::macos::tests::macos_disk(&vm.disk(), version, build);
            assert!(!told_where(&vm, &|| true), "{version}, before its start");
            assert!(!starts(&vm, false), "{version}, no sets");
            assert_eq!(starts(&vm, true), has, "{version}");
            assert_eq!(crate::opencore::uses_bluetooth_sets(&vm), has, "{version}");
            // A service of another install since, or another adapter.
            assert!(!told_where(&vm, &|| false), "{version}");
            crate::opencore::match_bluetooth(&vm, Named::Nothing).unwrap();
        }
        // An argument the user wrote is as good as reims-ctl's, and as little for macOS 15.
        let vm = crate::opencore::tests::with_boot_args(&env.root, SETS_ARGUMENT);
        for (version, build, has) in [("26.7.2", "25G332", true), ("15.8.2", "24H222", false)] {
            crate::macos::tests::macos_disk(&vm.disk(), version, build);
            assert_eq!(told_where(&vm, &|| true), has, "{version}");
        }
        let vm = crate::opencore::tests::with_boot_args(&env.root, "bt_pcie_srs=0");
        crate::macos::tests::macos_disk(&vm.disk(), "26.7.2", "25G332");
        assert!(!starts(&vm, true));
        // An arm64 VM has no OpenCore image, and so no such argument.
        let mut arm64 = crate::opencore::tests::with_boot_args(&env.root, SETS_ARGUMENT);
        arm64.config.q35 = None;
        arm64.config.profile = crate::host::Profile::VmappleArm64;
        assert!(!told_where(&arm64, &|| true));
    }
}
