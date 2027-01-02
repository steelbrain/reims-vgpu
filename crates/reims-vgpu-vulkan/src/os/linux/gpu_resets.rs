//! Whose work the kernel ended as it reset a GPU, as it tells every user of the host: a line in the
//! log each time, beside a lost device's.
//!
//! A driver's own word does not say it. radv prints "This context is innocent" of any queue whose
//! last job the reset cancelled, the queue whose earlier job hung among them (**read** in Mesa
//! 26.3.3, `radv_amdgpu_winsys_cs_submit`, and Linux 7.3.11, `drm_sched_entity_error`; **seen** on
//! an RX 7900 XTX, whose kernel named this library's submit thread in the same moment). The kernel's
//! log does say it, and most distributions let nobody but root read that.
//!
//! The kernel also sends a uevent of the card as the reset is done (`drm_dev_wedged_event`):
//! `WEDGED=` with what is left to do (`none` after a reset that worked), and from Linux 6.17 `PID=`
//! and `TASK=`, the thread that submitted the work that did not end. amdgpu sends one for a ring's
//! reset too. Any user may listen for uevents (`NL_CFG_F_NONROOT_RECV` in `lib/kobject_uevent.c`),
//! and no other reader misses one for it. Intel's drivers send one only for a GPU they gave up on,
//! and it names no thread. NVIDIA's driver sends none.
//!
//! The thread that waits for them sleeps but for the few uevents a host has (a plug, a battery's
//! level). Another program is not named: reports are public.

use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

use super::LinuxThreads;
use crate::core::work::spawn_named;

/// The kernel's own group of uevents; udev's is 2.
const KERNEL: u32 = 1;

/// The stack of the thread that listens, which calls no driver.
const STACK: usize = 256 << 10;

/// Has each reset of a GPU the kernel tells of from now on written to the log. Without the socket
/// nothing is told, as on a kernel that sends no such uevent.
pub(super) fn tell() {
    let Ok(socket) = listening() else { return };
    spawn_named(&LinuxThreads, "reims-vgpu.gpu-resets", STACK, move || {
        // A uevent is 2 KiB at most (`UEVENT_BUFFER_SIZE`), and its first line with it.
        let mut message = [0_u8; 8 << 10];
        while let Ok(len) = next(&socket, &mut message) {
            let ours =
                |thread: u32| std::path::Path::new(&format!("/proc/self/task/{thread}")).exists();
            if let Some(line) = told(&message[..len], ours) {
                crate::core::logging::write_stderr(&line);
            }
        }
    });
}

/// A socket the kernel's uevents come to.
fn listening() -> io::Result<OwnedFd> {
    let kind = libc::SOCK_DGRAM | libc::SOCK_CLOEXEC;
    // SAFETY: a call with no pointers.
    let fd = unsafe { libc::socket(libc::AF_NETLINK, kind, libc::NETLINK_KOBJECT_UEVENT) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: the descriptor was just made, and nothing else has it.
    let socket = unsafe { OwnedFd::from_raw_fd(fd) };
    // SAFETY: all zeros is a `sockaddr_nl`.
    let mut address: libc::sockaddr_nl = unsafe { std::mem::zeroed() };
    address.nl_family = libc::AF_NETLINK as libc::sa_family_t;
    address.nl_groups = KERNEL;
    let len = size_of_val(&address) as libc::socklen_t;
    // SAFETY: the address is live and of the length given.
    match unsafe { libc::bind(socket.as_raw_fd(), (&raw const address).cast(), len) } {
        0 => Ok(socket),
        _ => Err(io::Error::last_os_error()),
    }
}

/// The length of the next uevent of `socket`, in `message`. A signal and a queue that ran over
/// (`ENOBUFS`, whose lost uevents are nobody's) end no wait.
fn next(socket: &OwnedFd, message: &mut [u8]) -> io::Result<usize> {
    loop {
        // SAFETY: the buffer is live and of the length given.
        let len = unsafe {
            let to = message.as_mut_ptr().cast();
            libc::recv(socket.as_raw_fd(), to, message.len(), 0)
        };
        if let Ok(len) = usize::try_from(len) {
            return Ok(len);
        }
        let error = io::Error::last_os_error();
        if !matches!(error.raw_os_error(), Some(libc::EINTR | libc::ENOBUFS)) {
            return Err(error);
        }
    }
}

/// The log's line for the uevent `message`, `KEY=value` strings each ended by a zero, where it tells
/// of a GPU's reset; `ours` answers whether a thread is this process's.
fn told(message: &[u8], ours: impl Fn(u32) -> bool) -> Option<String> {
    let text = String::from_utf8_lossy(message);
    let value = |key: &str| (text.split('\0')).find_map(|s| s.strip_prefix(key)?.strip_prefix('='));
    let left = value("WEDGED")?;
    // `/devices/pci0000:00/0000:00:08.1/0000:04:00.0/drm/card1`.
    let card = value("DEVPATH").and_then(|path| path.split("/drm/").next()?.rsplit('/').next());
    let whose = match value("PID").and_then(|pid| pid.parse().ok()) {
        Some(thread) if ours(thread) => {
            let name = value("TASK").unwrap_or("?");
            format!("it stopped on this VM's work, submitted by its thread {name}")
        }
        Some(_) => "it stopped on another program's work".to_owned(),
        None => "the kernel names no program".to_owned(),
    };
    Some(format!(
        "reims-vgpu: the kernel tells of a reset of the GPU {} (WEDGED={left}): {whose}\n",
        card.unwrap_or("?")
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A uevent of a card as `kobject_uevent_env` writes it, with `more` of its own.
    fn uevent(more: &[&str]) -> Vec<u8> {
        let path = "/devices/pci0000:00/0000:00:08.1/0000:04:00.0/drm/card1";
        let head = [
            format!("change@{path}"),
            "ACTION=change".into(),
            format!("DEVPATH={path}"),
        ];
        let all = (head.iter().map(String::as_str))
            .chain(["SUBSYSTEM=drm"])
            .chain(more.iter().copied());
        all.flat_map(|s| s.bytes().chain([0])).collect()
    }

    /// The thread whose work did not end is this process's or another program's, which is not
    /// named, and a kernel before 6.17 names none.
    #[test]
    fn a_reset_is_told_with_whose_work_it_ended() {
        let ours = |thread| thread == 12;
        let said = |more: &[&str]| told(&uevent(more), ours);
        let head =
            "reims-vgpu: the kernel tells of a reset of the GPU 0000:04:00.0 (WEDGED=none): ";
        assert_eq!(
            said(&["WEDGED=none", "PID=12", "TASK=m2v-submit", "SEQNUM=7"]),
            Some(format!(
                "{head}it stopped on this VM's work, submitted by its thread m2v-submit\n"
            ))
        );
        assert_eq!(
            said(&["WEDGED=none", "PID=13", "TASK=alices-game"]),
            Some(format!("{head}it stopped on another program's work\n"))
        );
        assert_eq!(
            said(&["WEDGED=none"]),
            Some(format!("{head}the kernel names no program\n"))
        );
        assert_eq!(said(&["HOTPLUG=1"]), None, "a monitor's plug");
        assert_eq!(told(b"", ours), None);
    }

    /// A process with no rights of its own may listen, and its own threads are known as such.
    #[test]
    fn any_user_may_listen() {
        listening().expect("a socket of the kernel's uevents");
        // SAFETY: a call with no arguments.
        let thread = unsafe { libc::gettid() };
        assert!(std::path::Path::new(&format!("/proc/self/task/{thread}")).exists());
    }
}
