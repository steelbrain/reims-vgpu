//! The one packet socket, which the listener's frames go through. It is made before the service
//! hears any guest: bound to nothing, with a filter that passes the link's frames alone and that
//! the kernel lets no one take off again. The right it takes to make one is then given up
//! ([`give_up_the_right`]), so the process can read no other traffic from then on, whatever is
//! made of it. Binding it to a listener takes no right (net/packet/af_packet.c, `packet_bind`).

use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};

use reims_vgpu_awdl::frame::NETWORK;

use crate::session;

/// Every protocol, as it is on the wire.
const ALL: u16 = 3_u16.to_be();
/// The room for frames that wait to be read: a tenth of a second of the fastest the link gets.
const ROOM: libc::c_int = 1 << 20;
/// The longest frame of a listener, header included: 802.11ac's longest is 11,454 bytes, which a
/// node reaches by joining several packets in one.
pub const LONGEST: usize = 12 * 1024;
/// PACKET_IGNORE_OUTGOING: what is sent here doesn't come back, but as the card's outcome.
const IGNORE_OUTGOING: libc::c_int = 23;

/// The socket.
pub struct Packets(OwnedFd);

fn checked(result: libc::c_int) -> io::Result<()> {
    if result < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

/// The filter: past the radiotap header, whose length is its third and fourth byte, the frame's
/// third address is the link's network, or it is one by which nodes agree on block acknowledgement
/// ([`crate::session`]), whose third address may be another.
fn filter() -> [libc::sock_filter; 17] {
    let op = |code: u32, k: u32| libc::sock_filter {
        code: u16::try_from(code).unwrap_or(0),
        jt: 0,
        jf: 0,
        k,
    };
    let unless = |k: u32, skip: u8| libc::sock_filter {
        jf: skip,
        ..op(libc::BPF_JMP | libc::BPF_JEQ | libc::BPF_K, k)
    };
    let [a, b, c, d, e, f] = NETWORK.0;
    let byte = libc::BPF_LD | libc::BPF_B | libc::BPF_ABS;
    let to_x = op(libc::BPF_MISC | libc::BPF_TAX, 0);
    [
        op(byte, 3),
        op(libc::BPF_ALU | libc::BPF_LSH | libc::BPF_K, 8),
        to_x,
        op(byte, 2),
        op(libc::BPF_ALU | libc::BPF_OR | libc::BPF_X, 0),
        to_x,
        op(libc::BPF_LD | libc::BPF_W | libc::BPF_IND, 16),
        unless(u32::from_be_bytes([a, b, c, d]), 3),
        op(libc::BPF_LD | libc::BPF_H | libc::BPF_IND, 20),
        unless(u16::from_be_bytes([e, f]).into(), 1),
        op(libc::BPF_RET | libc::BPF_K, 1 << 18),
        op(libc::BPF_LD | libc::BPF_B | libc::BPF_IND, 0),
        unless(session::ACTION.into(), 3),
        op(libc::BPF_LD | libc::BPF_B | libc::BPF_IND, 24),
        unless(session::CATEGORY.into(), 1),
        op(libc::BPF_RET | libc::BPF_K, 1 << 18),
        op(libc::BPF_RET | libc::BPF_K, 0),
    ]
}

impl Packets {
    /// Makes it. It hears nothing until it is bound.
    ///
    /// # Errors
    /// The kernel's: without CAP_NET_RAW it makes none.
    pub fn new() -> io::Result<Packets> {
        let kind = libc::SOCK_RAW | libc::SOCK_CLOEXEC | libc::SOCK_NONBLOCK;
        // SAFETY: a call with no pointers. The protocol 0 has it hear nothing.
        let fd = unsafe { libc::socket(libc::AF_PACKET, kind, 0) };
        checked(fd)?;
        // SAFETY: the descriptor was just made, and nothing else has it.
        let packets = Packets(unsafe { OwnedFd::from_raw_fd(fd) });
        let mut filter = filter();
        let program = libc::sock_fprog {
            len: u16::try_from(filter.len()).unwrap_or(0),
            filter: filter.as_mut_ptr(),
        };
        packets.set(libc::SOL_SOCKET, libc::SO_ATTACH_FILTER, &program)?;
        packets.set(libc::SOL_SOCKET, libc::SO_LOCK_FILTER, &1_i32)?;
        packets.set(libc::SOL_PACKET, IGNORE_OUTGOING, &1_i32)?;
        packets.set(libc::SOL_SOCKET, libc::SO_RCVBUF, &ROOM)?;
        Ok(packets)
    }

    /// For tests: one whose card is the other end of `fd`.
    #[cfg(test)]
    pub fn made_up(fd: impl Into<OwnedFd>) -> Packets {
        Packets(fd.into())
    }

    fn set<T>(&self, level: libc::c_int, option: libc::c_int, value: &T) -> io::Result<()> {
        let len = u32::try_from(size_of::<T>()).unwrap_or(0);
        // SAFETY: the value is live and of the length given, and a program's instructions, which
        // the kernel copies, are its caller's for the call.
        checked(unsafe {
            libc::setsockopt(
                self.fd(),
                level,
                option,
                std::ptr::from_ref(value).cast(),
                len,
            )
        })
    }

    /// Its descriptor.
    pub fn fd(&self) -> RawFd {
        self.0.as_raw_fd()
    }

    /// Hears and sends through the interface numbered `index` from now on. What waited from
    /// another is gone.
    ///
    /// # Errors
    /// The kernel's.
    pub fn bind(&self, index: u32) -> io::Result<()> {
        // The tests' card has no interfaces.
        #[cfg(test)]
        if let Ok(fd) = self.0.try_clone()
            && std::os::unix::net::UnixDatagram::from(fd)
                .local_addr()
                .is_ok()
        {
            return Ok(());
        }
        let mut buffer = [0; LONGEST];
        while self.next(&mut buffer).is_some() {}
        // SAFETY: a sockaddr_ll is numbers alone, for which zeros are values.
        let mut to: libc::sockaddr_ll = unsafe { std::mem::zeroed() };
        to.sll_family = u16::try_from(libc::AF_PACKET).unwrap_or(0);
        to.sll_protocol = ALL;
        to.sll_ifindex = i32::try_from(index).unwrap_or(-1);
        let len = u32::try_from(size_of_val(&to)).unwrap_or(0);
        // SAFETY: the address is live and of the length given.
        checked(unsafe { libc::bind(self.fd(), (&raw const to).cast(), len) })
    }

    /// The next frame that waits, whole.
    pub fn next<'a>(&self, buffer: &'a mut [u8; LONGEST]) -> Option<&'a [u8]> {
        for _ in 0..2 {
            // SAFETY: the buffer is live and of the length given.
            let got = unsafe {
                libc::recv(
                    self.fd(),
                    buffer.as_mut_ptr().cast(),
                    buffer.len(),
                    libc::MSG_TRUNC,
                )
            };
            if let Ok(got) = usize::try_from(got) {
                // One longer than any is given as nothing, which no reader takes.
                return Some(buffer.get(..got).unwrap_or_default());
            }
            // An interface that went away is told once, before what still waits.
            if io::Error::last_os_error().kind() == io::ErrorKind::WouldBlock {
                break;
            }
        }
        None
    }

    /// Sends one frame, its radiotap header included.
    ///
    /// # Errors
    /// The kernel's: `EMSGSIZE` for a frame longer than the listener takes
    /// ([`crate::kernel::Wifi::listener`]), others where it has no room now.
    pub fn send(&self, frame: &[u8]) -> io::Result<()> {
        // SAFETY: the frame is live and of the length given.
        let sent = unsafe { libc::send(self.fd(), frame.as_ptr().cast(), frame.len(), 0) };
        match usize::try_from(sent) {
            Ok(_) => Ok(()),
            Err(_) => Err(io::Error::last_os_error()),
        }
    }
}

/// CAP_NET_RAW's number (include/uapi/linux/capability.h).
const NET_RAW: u32 = 13;

/// Gives up the right to make packet sockets, for good: from the process's rights now and those
/// it may take again. Its threads to come have it neither.
///
/// # Errors
/// The kernel's.
pub fn give_up_the_right() -> io::Result<()> {
    /// The third form of the kernel's `struct __user_cap_header_struct`, for this thread.
    #[repr(C)]
    struct Header {
        version: u32,
        pid: libc::c_int,
    }
    let mut header = Header {
        version: 0x2008_0522,
        pid: 0,
    };
    // The rights now, those it may take and those it may leave to another program, 32 at a time.
    let mut rights = [[0_u32; 3]; 2];
    // SAFETY: the kernel reads the header and writes the two entries of three numbers, both live.
    let got = unsafe { libc::syscall(libc::SYS_capget, &raw mut header, rights.as_mut_ptr()) };
    if got < 0 {
        return Err(io::Error::last_os_error());
    }
    let [first, _] = &mut rights;
    for set in first {
        *set &= !(1 << NET_RAW);
    }
    // SAFETY: the kernel reads the header and the two entries, both live.
    let set = unsafe { libc::syscall(libc::SYS_capset, &raw mut header, rights.as_ptr()) };
    if set < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 802.11ac's, with its radiotap header: nodes join packets up to that.
    #[test]
    fn the_longest_frame_of_a_node_is_read_whole() {
        let (packets, card) = std::os::unix::net::UnixDatagram::pair().unwrap();
        let frame = vec![7; 64 + 11_454];
        card.send(&frame).unwrap();
        let mut buffer = [0; LONGEST];
        assert_eq!(
            Packets::made_up(packets).next(&mut buffer),
            Some(&frame[..])
        );
    }

    /// Runs the filter as the kernel does, over the kinds of instruction it has.
    fn run(packet: &[u8]) -> u32 {
        let (mut a, mut x, mut at) = (0_u32, 0_u32, 0);
        let program = filter();
        while let Some(i) = program.get(at) {
            at += 1;
            let load = |from: u32, n: usize| {
                let bytes = packet.get(from as usize..from as usize + n)?;
                Some(bytes.iter().fold(0, |v, b| v << 8 | u32::from(*b)))
            };
            let loaded = match u32::from(i.code) {
                0x30 => load(i.k, 1),
                0x40 => load(x + i.k, 4),
                0x50 => load(x + i.k, 1),
                0x48 => load(x + i.k, 2),
                0x64 => Some(a << i.k),
                0x4c => Some(a | x),
                0x07 => {
                    x = a;
                    Some(a)
                }
                0x15 => {
                    at += usize::from(if a == i.k { i.jt } else { i.jf });
                    Some(a)
                }
                0x06 => return i.k,
                code => panic!("{code:#x}"),
            };
            // A load past the end ends the program with nothing.
            let Some(loaded) = loaded else { return 0 };
            a = loaded;
        }
        0
    }

    #[test]
    fn the_filter_passes_the_link_s_network_and_what_nodes_agree_on_alone() {
        for header in [8, 12, 300_usize] {
            let mut packet = vec![0_u8; header];
            packet[2..4].copy_from_slice(&(header as u16).to_le_bytes());
            packet.extend([0xd0; 16]);
            packet.extend(NETWORK.0);
            packet.extend([1; 20]);
            assert!(run(&packet) > 4096);
            for at in header + 16..header + 22 {
                let mut other = packet.clone();
                other[at] ^= 1;
                assert_eq!(run(&other), 0);
            }
            assert_eq!(run(&packet[..header + 20]), 0);
            // An action frame of another network, by its category.
            packet[header + 16..header + 22].fill(2);
            packet[header + 24] = session::CATEGORY;
            assert!(run(&packet) > 4096);
            for (at, value) in [(0, 0x80), (24, 4)] {
                let mut other = packet.clone();
                other[header + at] = value;
                assert_eq!(run(&other), 0);
            }
            assert_eq!(run(&packet[..header + 24]), 0);
        }
        assert_eq!(run(&[]), 0);
    }
}
