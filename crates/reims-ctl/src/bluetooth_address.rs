//! The address a VM's Bluetooth adapter has, which is the host adapter's, kept from one start to
//! the next.
//!
//! macOS deletes the devices paired in a VM once its adapter has another address. Linked to the
//! host's sharing service ([`crate::bluetooth_sharing`]) the VM's adapter has the host adapter's,
//! and until then one of its own, so each start names it the host adapter's ([`keep`]), or, where
//! that says none, the one of the start before.
//!
//! An address tells one computer from every other, so none is in a log, an error or what reims-ctl
//! prints: [`Address`] shows none, and QEMU is given the file it is kept in ([`FILE`]) and not the
//! address, as its command line is in the VM's log and in the host's list of processes.

use crate::vm::Vm;
use std::path::{Path, PathBuf};

/// The file in a VM's directory its adapter's address is kept in, its user's alone.
const FILE: &str = "bluetooth-address";
/// The property of QEMU's adapter that names the file; an older QEMU's has none.
pub const PROPERTY: &str = "host-address-file";

/// A Bluetooth adapter's address, its first byte the most significant.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Address([u8; 6]);

impl std::fmt::Debug for Address {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("(an address)")
    }
}

impl Address {
    /// The address whose bytes are `bytes`; None where all are 0, as of an adapter that never said
    /// its own, or 0xff, which is no adapter's.
    pub fn new(bytes: [u8; 6]) -> Option<Address> {
        (bytes != [0; 6] && bytes != [0xff; 6]).then_some(Address(bytes))
    }

    /// The address the text of a file gives: six pairs of hex digits, with colons, and a line's
    /// end, as [`Address::text`] writes it.
    pub fn parse(text: &str) -> Option<Address> {
        let mut bytes = [0; 6];
        let mut pairs = text.strip_suffix('\n')?.split(':');
        for b in &mut bytes {
            let pair = pairs.next()?;
            let hex = pair.len() == 2 && pair.bytes().all(|c| c.is_ascii_hexdigit());
            *b = u8::from_str_radix(pair, 16).ok().filter(|_| hex)?;
        }
        pairs.next().is_none().then_some(())?;
        Address::new(bytes)
    }

    /// Its text in a file.
    fn text(self) -> String {
        self.0.map(|b| format!("{b:02x}")).join(":") + "\n"
    }

    /// The address in `file`; None where there is none.
    pub fn read(file: &Path) -> Option<Address> {
        Address::parse(&std::fs::read_to_string(file).ok()?)
    }
}

/// The file `vm`'s adapter has its address from.
pub fn file(vm: &Vm) -> PathBuf {
    vm.dir.join(FILE)
}

/// The address kept for `vm` as a log would have it, for a report to take out; None where none is
/// kept.
pub fn kept_text(vm: &Vm) -> Option<String> {
    Address::read(&file(vm)).map(|a| a.text().trim_end().to_string())
}

/// Keeps `now`, the address of the adapter the host shares, for `vm`, in place of the one kept
/// before: at a start, before QEMU reads the file. Where the host says none, the one kept stays.
/// `progress` is told where another adapter took the place of the one before, and the warning
/// returned where macOS may meet another address.
pub fn keep(vm: &Vm, now: Option<Address>, progress: &mut dyn FnMut(&str)) -> Option<String> {
    const MAY: &str = "macOS may forget the Bluetooth devices paired in it";
    let file = file(vm);
    let kept = Address::read(&file);
    let Some(now) = now else {
        return kept.is_none().then(|| {
            format!(
                "{}: this host's Bluetooth adapter doesn't say its address, so {MAY}",
                vm.name()
            )
        });
    };
    if kept == Some(now) {
        return None;
    }
    if let Err(e) = crate::record::replace_private(&file, now.text().as_bytes()) {
        return Some(format!(
            "{}: the address of this host's Bluetooth adapter couldn't be kept ({e}), so {MAY}",
            vm.name()
        ));
    }
    if kept.is_some() {
        progress(
            "this host shares another Bluetooth adapter than at its last start, so macOS forgets \
             the Bluetooth devices paired in it: pair them again",
        );
    }
    None
}

/// The address of the host's controller hci`index`, as the kernel gives it to any user, whether the
/// controller is on or off and blocked (measured, Linux 7.2 and 7.3); None where it gives none.
#[cfg(target_os = "linux")]
pub fn of_controller(index: u16) -> Option<Address> {
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    /// `BTPROTO_HCI` (include/net/bluetooth/bluetooth.h).
    const HCI: libc::c_int = 1;
    /// `HCIGETDEVINFO`, `_IOR('H', 211, int)` (include/net/bluetooth/hci_sock.h).
    const GET_DEV_INFO: u32 = 0x8004_48d3;
    /// `struct hci_dev_info`: the controller's index, its name in 8 bytes, its address, the least
    /// significant byte first, and more, 92 bytes in all.
    #[repr(C, align(4))]
    struct Info([u8; 256]);
    let kind = libc::SOCK_RAW | libc::SOCK_CLOEXEC;
    // SAFETY: the call takes no memory of ours.
    let fd = unsafe { libc::socket(libc::AF_BLUETOOTH, kind, HCI) };
    if fd < 0 {
        return None;
    }
    // SAFETY: the socket just made, which nothing else has.
    let socket = unsafe { OwnedFd::from_raw_fd(fd) };
    let mut info = Info([0; 256]);
    info.0[..2].copy_from_slice(&index.to_ne_bytes());
    // SAFETY: the kernel reads and writes a `struct hci_dev_info` there, which has room for more.
    let asked = unsafe { libc::ioctl(socket.as_raw_fd(), GET_DEV_INFO as _, &raw mut info) };
    if asked < 0 {
        return None;
    }
    let mut address: [u8; 6] = info.0[10..16].try_into().ok()?;
    address.reverse();
    Address::new(address)
}

/// No other host shares its adapter.
#[cfg(not(target_os = "linux"))]
pub fn of_controller(_index: u16) -> Option<Address> {
    None
}

#[cfg(test)]
mod tests;
