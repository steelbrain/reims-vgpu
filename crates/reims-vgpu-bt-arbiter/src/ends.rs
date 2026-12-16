//! A's ends on a Linux host, as its binary opens them: R, a real controller's HCI user channel,
//! and H, a controller of the host's own stack made on /dev/vhci. G's are the guests' streams,
//! from a listening UNIX socket ([`crate::runner`]).
//!
//! R's user channel gives A the controller alone: the kernel's stack lets go of it while A holds
//! it, and takes it back when A's end closes. Its bind needs CAP_NET_ADMIN, and refuses a
//! controller that is up with EBUSY (net/bluetooth/hci_sock.c, hci_sock_bind). Each read gives
//! one packet and each write takes one, its H4 kind byte first.
//!
//! H's controller is made by writing a vendor packet naming its type to a newly opened
//! /dev/vhci, whose answer names the new controller's index in four bytes: the vendor kind, the
//! create's own opcode, then the index (drivers/bluetooth/hci_vhci.c, __vhci_create_device; the
//! kind byte is pushed only onto frames the stack sends, not onto this answer). The kernel's stack
//! then brings it up through A as any controller, and unregisters it when A's end closes. Each
//! read gives one packet and each write takes one, its kind byte first. Opening /dev/vhci needs
//! read and write on it.

use std::fs::{self, OpenOptions};
use std::io::{self, ErrorKind, Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

/// BTPROTO_HCI (include/net/bluetooth/bluetooth.h).
const BTPROTO_HCI: libc::c_int = 1;
/// HCI_CHANNEL_USER (include/net/bluetooth/hci_sock.h).
const HCI_CHANNEL_USER: u16 = 1;
/// HCI_VENDOR_PKT: the kind of vhci's create and of its answer.
const VENDOR: u8 = 0xff;
/// vhci's create's opcode for a primary controller, with no other bit (hci_vhci.c).
const PRIMARY: u8 = 0x00;

/// struct sockaddr_hci (include/net/bluetooth/hci_sock.h).
#[repr(C)]
struct SockaddrHci {
    family: libc::sa_family_t,
    dev: u16,
    channel: u16,
}

/// R: controller `index`'s HCI user channel. A controller on the virtual bus is refused: it is
/// one made on /dev/vhci, H's own among them (its sysfs node is under /sys/devices/virtual).
pub fn real(index: u16) -> io::Result<OwnedFd> {
    let node = fs::canonicalize(format!("/sys/class/bluetooth/hci{index}"))?;
    if node.starts_with("/sys/devices/virtual") {
        let why = "a controller on the virtual bus, not a real one";
        return Err(io::Error::new(ErrorKind::InvalidInput, why));
    }
    user_channel(index)
}

/// Controller `index`'s HCI user channel, whatever bus it is on: [`real`] once it has refused a
/// virtual one, and tier 2's harness for a controller its virtual radio drives on /dev/vhci.
pub fn user_channel(index: u16) -> io::Result<OwnedFd> {
    let family = libc::sa_family_t::try_from(libc::AF_BLUETOOTH)
        .map_err(|_| io::Error::from(ErrorKind::InvalidInput))?;
    let len = libc::socklen_t::try_from(size_of::<SockaddrHci>())
        .map_err(|_| io::Error::from(ErrorKind::InvalidInput))?;
    let kind = libc::SOCK_RAW | libc::SOCK_CLOEXEC;
    // SAFETY: socket takes three ints and no pointer.
    let raw = unsafe { libc::socket(libc::AF_BLUETOOTH, kind, BTPROTO_HCI) };
    if raw < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `raw` is the descriptor socket just made, which nothing else owns or closes.
    let fd = unsafe { OwnedFd::from_raw_fd(raw) };
    let address = SockaddrHci {
        family,
        dev: index,
        channel: HCI_CHANNEL_USER,
    };
    // SAFETY: `address` is a live sockaddr_hci of `len` bytes for the whole call, which bind
    // reads and does not keep, and `fd` is open.
    let r = unsafe { libc::bind(fd.as_raw_fd(), (&raw const address).cast(), len) };
    if r < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(fd)
}

/// H: a new primary controller on /dev/vhci, with its index.
pub fn host() -> io::Result<(OwnedFd, u16)> {
    let mut vhci = OpenOptions::new()
        .read(true)
        .write(true)
        .open("/dev/vhci")?;
    vhci.write_all(&[VENDOR, PRIMARY])?;
    let mut answer = [0u8; 8];
    let n = vhci.read(&mut answer)?;
    let got = answer.get(..n).unwrap_or_default();
    let Some(index) = created(got) else {
        let bytes: Vec<String> = got.iter().map(|b| format!("{b:02x}")).collect();
        let why = format!(
            "vhci's answer to its create was not one: [{}]",
            bytes.join(" ")
        );
        return Err(io::Error::new(ErrorKind::InvalidData, why));
    };
    Ok((vhci.into(), index))
}

/// The new controller's index in vhci's answer to a create of a primary controller: the vendor
/// kind, the create's own opcode, then the index, little-endian, four bytes in all
/// (hci_vhci.c, __vhci_create_device).
fn created(answer: &[u8]) -> Option<u16> {
    let &[VENDOR, PRIMARY, lo, hi] = answer else {
        return None;
    };
    Some(u16::from_le_bytes([lo, hi]))
}

#[cfg(test)]
mod tests {
    use super::created;

    /// vhci answers a create with four bytes, the vendor kind, the create's opcode and the index
    /// (drivers/bluetooth/hci_vhci.c, __vhci_create_device: 0xff, the opcode, then the index as
    /// a little-endian u16; vhci_put_user copies them alone); the five bytes read before (a
    /// second 0xff after the kind) are no answer.
    #[test]
    fn vhci_answers_a_create_with_kind_opcode_and_index() {
        assert_eq!(created(&[0xff, 0x00, 0x02, 0x00]), Some(2));
        assert_eq!(created(&[0xff, 0x00, 0x34, 0x12]), Some(0x1234));
        assert_eq!(created(&[0xff, 0xff, 0x00, 0x02, 0x00]), None);
        assert_eq!(created(&[0xff, 0x00, 0x02]), None);
        assert_eq!(created(&[0x04, 0x00, 0x02, 0x00]), None);
        assert_eq!(created(&[0xff, 0x01, 0x02, 0x00]), None);
    }
}
