//! A's ends on a Linux host, as its binary opens them: R, a real controller's HCI user channel,
//! and H, a controller of the host's own stack made on /dev/vhci. G's are the guests' streams,
//! from a listening UNIX socket ([`crate::runner`]).
//!
//! R's user channel gives A the controller alone: the kernel's stack lets go of it while A holds
//! it, and takes it back, powered off, when A's end closes. Its bind needs CAP_NET_ADMIN, and
//! is refused with EBUSY while the controller is up (net/bluetooth/hci_sock.c, hci_sock_bind),
//! as it is while the host's Bluetooth service uses it. So [`take`] powers it off first, through
//! the kernel's management interface, whose power-off ends each link with its reason
//! (net/bluetooth/hci_sync.c, hci_power_off_sync), and tries again where something powers it on
//! meanwhile. Each read gives one packet and each write takes one, its H4 kind byte first.
//!
//! H's controller is made by writing a vendor packet naming its type to a newly opened
//! /dev/vhci, whose answer names the new controller's index in four bytes: the vendor kind, the
//! create's own opcode, then the index (drivers/bluetooth/hci_vhci.c, __vhci_create_device; the
//! kind byte is pushed only onto frames the stack sends, not onto this answer). The kernel's stack
//! then brings it up through A as any controller, and unregisters it when A's end closes. Each
//! read gives one packet and each write takes one, its kind byte first. Opening /dev/vhci needs
//! read and write on it.

use std::fs::{self, File, OpenOptions};
use std::io::{self, ErrorKind, Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::chosen::{self, Address};
use crate::switch::{self, Switch};

/// BTPROTO_HCI (include/net/bluetooth/bluetooth.h).
const BTPROTO_HCI: libc::c_int = 1;
/// HCI_CHANNEL_USER (include/net/bluetooth/hci_sock.h).
const HCI_CHANNEL_USER: u16 = 1;
/// HCI_CHANNEL_CONTROL: the kernel's management interface.
const HCI_CHANNEL_CONTROL: u16 = 3;
/// HCI_DEV_NONE: a socket of no one controller.
const NO_DEVICE: u16 = 0xffff;
/// HCIDEVDOWN, _IOW('H', 202, int): closes a controller, its links dropped unannounced.
const HCIDEVDOWN: libc::Ioctl = 0x4004_48ca;
/// HCIGETDEVINFO, _IOR('H', 211, int): what the kernel knows of a controller, its struct
/// hci_dev_info (include/net/bluetooth/hci_sock.h), which any user may ask for.
const HCIGETDEVINFO: libc::Ioctl = 0x8004_48d3;
/// Where that struct has the controller's address, after its index and its name.
const INFO_ADDRESS: usize = 10;
/// Read Controller Information's opcode (include/net/bluetooth/mgmt.h, MGMT_OP_READ_INFO).
const READ_INFO: u16 = 0x0004;
/// Set Powered's (MGMT_OP_SET_POWERED).
const SET_POWERED: u16 = 0x0005;
/// The status of a controller the management interface does not have, one the kernel is still
/// setting up among them (MGMT_STATUS_INVALID_INDEX).
const INVALID_INDEX: u8 = 0x11;
/// How often [`take`] tries a controller that is up, [`AGAIN`] apart: 10 s in all, beside the
/// power-offs' own time.
const TRIES: u32 = 40;
/// The time between two tries.
const AGAIN: Duration = Duration::from_millis(250);
/// How often the management interface's answer is waited for, [`ANSWER_MS`] each: 5 s in all.
const ANSWERS: u32 = 20;
/// One wait for its answer, in milliseconds.
const ANSWER_MS: libc::c_int = 250;
/// Where the kernel lists its controllers, and their links beside them.
const CONTROLLERS: &str = "/sys/class/bluetooth";
/// Where the controllers made on /dev/vhci are.
const VIRTUAL: &str = "/sys/devices/virtual";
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

/// R's index where none is given: the controller off the virtual bus that is recorded as
/// `recorded`, or else the lowest of them ([`chosen`]), with its address where the kernel gives
/// one. Indexes change as controllers come and go, so a service names none.
pub fn chosen_real(recorded: Option<Address>) -> io::Result<(u16, Option<Address>)> {
    let found: Vec<_> = reals(&listed()?)
        .map(|index| (index, address(index).ok().flatten()))
        .collect();
    let index = chosen::choose(&found, recorded).ok_or_else(|| {
        let why = "no Bluetooth adapter: the host has no controller but virtual ones";
        io::Error::new(ErrorKind::NotFound, why)
    })?;
    let taken = found.iter().find(|(i, _)| *i == index);
    Ok((index, taken.and_then(|(_, address)| *address)))
}

/// The kernel's controllers and their links, each name with its node.
fn listed() -> io::Result<Vec<(String, PathBuf)>> {
    let mut found = Vec::new();
    for entry in fs::read_dir(CONTROLLERS)? {
        let entry = entry?;
        // One that goes between the listing and here is none.
        if let Ok(node) = fs::canonicalize(entry.path()) {
            found.push((entry.file_name().to_string_lossy().into_owned(), node));
        }
    }
    Ok(found)
}

/// The indexes of the controllers in `found`, each entry of [`CONTROLLERS`] with its node, that
/// are not on the virtual bus. A controller is hciN; its links, hciN:H, are not one.
fn reals(found: &[(String, PathBuf)]) -> impl Iterator<Item = u16> {
    found
        .iter()
        .filter(|(_, node)| !node.starts_with(VIRTUAL))
        .filter_map(|(name, _)| name.strip_prefix("hci")?.parse().ok())
}

/// Controller `index`'s address as the kernel has it, up or down; None where it has none yet.
pub fn address(index: u16) -> io::Result<Option<Address>> {
    /// Longer than the struct, and aligned as it is.
    #[repr(C, align(8))]
    struct Info([u8; 256]);
    let mut info = Info([0; 256]);
    for (to, from) in info.0.iter_mut().zip(index.to_ne_bytes()) {
        *to = from;
    }
    let raw = socket()?;
    // SAFETY: HCIGETDEVINFO reads the index at the pointer's start and writes a struct
    // hci_dev_info, 92 bytes, over it; `info` is longer, aligned and live, and `raw` is an open
    // HCI socket.
    let r = unsafe { libc::ioctl(raw.as_raw_fd(), HCIGETDEVINFO, info.0.as_mut_ptr()) };
    if r < 0 {
        return Err(io::Error::last_os_error());
    }
    let mut address = Address::default();
    for (to, from) in address.iter_mut().zip(info.0.iter().skip(INFO_ADDRESS)) {
        *to = *from;
    }
    Ok(chosen::is_address(address).then_some(address))
}

/// R: controller `index`'s HCI user channel. A controller on the virtual bus is refused: it is
/// one made on /dev/vhci, H's own among them (its sysfs node is under /sys/devices/virtual).
pub fn real(index: u16) -> io::Result<OwnedFd> {
    let node = fs::canonicalize(Path::new(CONTROLLERS).join(format!("hci{index}")))?;
    if node.starts_with(VIRTUAL) {
        let why = "a controller on the virtual bus, not a real one";
        return Err(io::Error::new(ErrorKind::InvalidInput, why));
    }
    take(index)
}

/// Controller `index`'s HCI user channel, whatever bus it is on, the controller powered off
/// first where it is up: [`real`] once it has refused a virtual one, and tier 2's harness for a
/// controller its virtual radio drives on /dev/vhci.
///
/// The bind also refuses a controller that is still being set up, for as long as that takes, so
/// each is tried again for a bounded time. The host's Bluetooth switched off (rfkill), and
/// another program holding the controller's user channel, are refused at once.
pub fn take(index: u16) -> io::Result<OwnedFd> {
    let mut tried = user_channel(index);
    for _ in 0..TRIES {
        match &tried {
            Err(e) if e.raw_os_error() == Some(libc::EBUSY) => {}
            _ => break,
        }
        power_off(index)?;
        std::thread::sleep(AGAIN);
        tried = user_channel(index);
    }
    tried.map_err(|e| match refusal(e.raw_os_error()) {
        Some(why) => io::Error::new(e.kind(), format!("hci{index}: {why}")),
        None => e,
    })
}

/// Why a user channel's bind refused a controller, by its error, where the error's own text does
/// not say.
fn refusal(errno: Option<i32>) -> Option<&'static str> {
    match errno? {
        libc::EBUSY => Some("still up after 10 s of powering it off"),
        libc::ERFKILL => Some("the host's Bluetooth is switched off"),
        libc::EUSERS => Some("another program has taken the adapter"),
        _ => None,
    }
}

/// Powers controller `index` off through the management interface; where that does not answer or
/// refuses, closes it. A controller the interface does not have yet is left to come up.
fn power_off(index: u16) -> io::Result<()> {
    if let Some(0 | INVALID_INDEX) = manage(&set_powered_off(index), SET_POWERED, index)? {
        return Ok(());
    }
    let raw = socket()?;
    // SAFETY: HCIDEVDOWN takes the controller's index as its integer argument, and `raw` is an
    // open HCI socket.
    let r = unsafe { libc::ioctl(raw.as_raw_fd(), HCIDEVDOWN, libc::c_int::from(index)) };
    if r < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// The status the management interface answers `command` with, whose opcode and controller are
/// `opcode` and `index`; None where it does not in time.
fn manage(command: &[u8], opcode: u16, index: u16) -> io::Result<Option<u8>> {
    let mut control = File::from(bound(NO_DEVICE, HCI_CHANNEL_CONTROL)?);
    control.write_all(command)?;
    let mut buf = [0u8; 512];
    for _ in 0..ANSWERS {
        if !readable(&control, ANSWER_MS)? {
            continue;
        }
        let n = control.read(&mut buf)?;
        let status = answered(buf.get(..n).unwrap_or_default(), opcode, index);
        if status.is_some() {
            return Ok(status);
        }
    }
    Ok(None)
}

/// Whether the host's own stack has controller `index`: not one that a program has taken over its
/// user channel, as the service takes R, nor one the kernel is still setting up
/// (net/bluetooth/hci_sock.c, hci_mgmt_cmd).
pub fn is_the_hosts(index: u16) -> io::Result<bool> {
    let [op, op_hi] = READ_INFO.to_le_bytes();
    let [i, i_hi] = index.to_le_bytes();
    let status = manage(&[op, op_hi, i, i_hi, 0, 0], READ_INFO, index)?;
    Ok(status == Some(0))
}

/// Whether the host has a virtual controller under the address of controller `index`, or one that
/// has no address yet: H is one.
pub fn has_a_twin(index: u16) -> io::Result<bool> {
    let own = address(index)?;
    let twins = listed()?.into_iter().filter_map(|(name, node)| {
        let index = name.strip_prefix("hci")?.parse::<u16>().ok()?;
        node.starts_with(VIRTUAL).then_some(index)
    });
    // One that went since is none.
    let mut addresses = twins.filter_map(|index| address(index).ok());
    Ok(addresses.any(|twin| twin.is_none() || twin == own))
}

/// Whether controller `index` is switched off by its switch, in software or in hardware.
pub fn is_switched_off(index: u16) -> io::Result<bool> {
    let switch = match switch_of(index) {
        Ok(switch) => format!("{CONTROLLERS}/hci{index}/rfkill{switch}"),
        // A controller without one.
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(e),
    };
    let is_set = |of: &str| -> io::Result<bool> {
        Ok(fs::read_to_string(Path::new(&switch).join(of))?.trim() == "1")
    };
    Ok(is_set("soft")? || is_set("hard")?)
}

/// Set Powered's bytes for controller `index`, off: the opcode, the index, one byte of
/// parameters, 0.
fn set_powered_off(index: u16) -> [u8; 7] {
    let [op, op_hi] = SET_POWERED.to_le_bytes();
    let [i, i_hi] = index.to_le_bytes();
    [op, op_hi, i, i_hi, 1, 0, 0]
}

/// The status in `event` of the command `opcode`, where that is its answer for controller
/// `index`: a Command Complete (0x0001) or a Command Status (0x0002), the index, the parameters'
/// length, then the command's opcode and its status.
fn answered(event: &[u8], opcode: u16, index: u16) -> Option<u8> {
    let &[1 | 2, 0, i, i_hi, _, _, op, op_hi, status, ..] = event else {
        return None;
    };
    let ours = u16::from_le_bytes([i, i_hi]) == index && u16::from_le_bytes([op, op_hi]) == opcode;
    ours.then_some(status)
}

/// Waits at most `ms` milliseconds for `file` to be readable: false where it was not.
fn readable(file: &File, ms: libc::c_int) -> io::Result<bool> {
    let mut p = libc::pollfd {
        fd: file.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    // SAFETY: `p` is one live pollfd poll reads and writes during the call only.
    let r = unsafe { libc::poll(&raw mut p, 1, ms) };
    if r < 0 {
        let e = io::Error::last_os_error();
        return if e.kind() == ErrorKind::Interrupted {
            Ok(false)
        } else {
            Err(e)
        };
    }
    Ok(r > 0)
}

/// Controller `index`'s HCI user channel as the kernel gives it: refused where the controller is
/// up.
fn user_channel(index: u16) -> io::Result<OwnedFd> {
    bound(index, HCI_CHANNEL_USER)
}

/// An HCI socket on `channel` of controller `dev`.
fn bound(dev: u16, channel: u16) -> io::Result<OwnedFd> {
    let family = libc::sa_family_t::try_from(libc::AF_BLUETOOTH)
        .map_err(|_| io::Error::from(ErrorKind::InvalidInput))?;
    let len = libc::socklen_t::try_from(size_of::<SockaddrHci>())
        .map_err(|_| io::Error::from(ErrorKind::InvalidInput))?;
    let fd = socket()?;
    let address = SockaddrHci {
        family,
        dev,
        channel,
    };
    // SAFETY: `address` is a live sockaddr_hci of `len` bytes for the whole call, which bind
    // reads and does not keep, and `fd` is open.
    let r = unsafe { libc::bind(fd.as_raw_fd(), (&raw const address).cast(), len) };
    if r < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(fd)
}

/// An HCI socket, bound to nothing.
fn socket() -> io::Result<OwnedFd> {
    let kind = libc::SOCK_RAW | libc::SOCK_CLOEXEC;
    // SAFETY: socket takes three ints and no pointer.
    let raw = unsafe { libc::socket(libc::AF_BLUETOOTH, kind, BTPROTO_HCI) };
    if raw < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `raw` is the descriptor socket just made, which nothing else owns or closes.
    Ok(unsafe { OwnedFd::from_raw_fd(raw) })
}

/// The host's switches (rfkill), where it has them.
const SWITCHES: &str = "/dev/rfkill";

/// The index of controller `index`'s switch: the directory rfkillN beside its links.
pub(crate) fn switch_of(index: u16) -> io::Result<u32> {
    for entry in fs::read_dir(Path::new(CONTROLLERS).join(format!("hci{index}")))? {
        let name = entry?.file_name();
        let number = name.to_str().and_then(|n| n.strip_prefix("rfkill"));
        if let Some(n) = number.and_then(|n| n.parse().ok()) {
            return Ok(n);
        }
    }
    Err(ErrorKind::NotFound.into())
}

/// H's switch, `host` its controller, unblocked and watched, and the index of R's, `real` its
/// controller. The kernel sets a new switch's first state no later than the next open of
/// [`SWITCHES`] (rfkill_fop_open), so the unblock stays.
pub fn switches(real: u16, host: u16) -> io::Result<(Switch, u32)> {
    let (real, host) = (switch_of(real)?, switch_of(host)?);
    set_switch(host, false)?;
    let events = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK)
        .open(SWITCHES)?;
    Ok((Switch::new(events.into(), host), real))
}

/// Blocks or unblocks the switch of index `index`.
pub fn set_switch(index: u32, blocked: bool) -> io::Result<()> {
    let mut switches = OpenOptions::new().write(true).open(SWITCHES)?;
    switch::set(&mut switches, index, blocked)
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
    use std::path::PathBuf;

    use super::{INVALID_INDEX, SET_POWERED, created, reals, set_powered_off};

    /// The kernel's list as `reals` takes it.
    fn listed(entries: &[(&str, &str)]) -> Vec<(String, PathBuf)> {
        let one = |(name, node): &(&str, &str)| ((*name).to_owned(), PathBuf::from(node));
        entries.iter().map(one).collect()
    }

    /// The real adapters are the controllers off the virtual bus, an index of two digits among
    /// them: a virtual controller and an adapter's links are passed over.
    #[test]
    fn the_real_adapters_are_those_off_the_virtual_bus() {
        let reals = |found: &[(String, PathBuf)]| reals(found).collect::<Vec<u16>>();
        let usb = "/sys/devices/pci0000:00/0000:00:14.0/usb1/1-7/1-7:1.0/bluetooth";
        let some = listed(&[
            ("hci10", format!("{usb}/hci10").as_str()),
            ("hci0", "/sys/devices/virtual/bluetooth/hci0"),
            ("hci2:11", format!("{usb}/hci2/hci2:11").as_str()),
            ("hci2", format!("{usb}/hci2").as_str()),
        ]);
        assert_eq!(reals(&some), [10, 2]);
        let none = listed(&[
            ("hci0", "/sys/devices/virtual/bluetooth/hci0"),
            ("hci1:3", format!("{usb}/hci1/hci1:3").as_str()),
        ]);
        assert_eq!(reals(&none), []);
        assert_eq!(reals(&[]), []);
    }

    /// Set Powered goes out as mgmt.h lays it out, and only its own answer for its own controller
    /// is taken: a Command Complete with its settings, or a Command Status, not another
    /// command's, another controller's, an event or a short read.
    #[test]
    fn a_power_off_takes_its_own_answer_alone() {
        let answered = |event: &[u8], index| super::answered(event, SET_POWERED, index);
        assert_eq!(set_powered_off(0x0102), [0x05, 0, 0x02, 0x01, 1, 0, 0]);
        let complete = [1, 0, 2, 1, 7, 0, 0x05, 0, 0, 0xd0, 0, 0, 0];
        assert_eq!(answered(&complete, 0x0102), Some(0));
        assert_eq!(answered(&complete, 0x0103), None);
        let status = [2, 0, 2, 1, 3, 0, 0x05, 0, INVALID_INDEX];
        assert_eq!(answered(&status, 0x0102), Some(INVALID_INDEX));
        let other = [1, 0, 2, 1, 7, 0, 0x04, 0, 0, 0xd0, 0, 0, 0];
        assert_eq!(answered(&other, 0x0102), None);
        let settings = [6, 0, 2, 1, 4, 0, 0x05, 0, 0, 0];
        assert_eq!(answered(&settings, 0x0102), None);
        assert_eq!(answered(&complete[..8], 0x0102), None);
    }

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
