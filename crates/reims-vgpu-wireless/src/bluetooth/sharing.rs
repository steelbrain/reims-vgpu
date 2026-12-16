//! The model's link to the Bluetooth sharing arbiter (the crate `reims-vgpu-bt-arbiter`), which
//! shares the host's own adapter between the host's stack and a guest's. Where the arbiter runs,
//! the model is its guest end: the guest's LE reaches the host's adapter through it, while the
//! host keeps every link it has.
//!
//! The model links where its host can be told of bytes that come on their own ([`Host`]): at the
//! device's creation and at each power-on (the BTRS method, the machine's reset), it connects to
//! the arbiter's socket for guests ([`SOCKET`]) and names its guest's LE identity first
//! ([`HELLO`]). Where nothing listens there, where the arbiter takes another guest and closes
//! the link, or where the link fails later, the model answers alone, as with no arbiter; a
//! power-on links again.
//!
//! While linked, the guest's commands that [`forwards`] names go to the arbiter, as do its ACL
//! data, and the arbiter's answers, events and data come back to the guest as they arrive, on a
//! thread of the link's own. The model keeps its identity and answers the rest itself, as
//! without the arbiter: its classic commands, the vendor commands of the guest's bring-up and
//! the writes of its single-valued state. Its claims are its own where it answers, the
//! arbiter's where the arbiter does, and the features both have ([`merge`]): the guest's reads
//! of them go to the arbiter, and its answer is merged with the model's on the way back.

use std::path::PathBuf;
use std::sync::Arc;

use super::commands::{KNOWN, RESET, SUCCESS};
use super::h4;

/// The arbiter's socket for guests, which its binary listens on.
pub const SOCKET: &str = "/run/reims-vgpu-bt-arbiter/guests";

/// The opcode of the model's first packet on a link, before any of the guest's: a command in the
/// vendor group that names the guest's LE identity, which the arbiter takes for itself and never
/// answers. The model never sends the arbiter a vendor command of the guest's, so the two never
/// meet.
pub const HELLO: u16 = 0xfffe;

/// The form of [`HELLO`]'s parameters: this byte, then the identity.
pub const HELLO_FORM: u8 = 1;

/// The longest the model waits for the arbiter to take a packet before it lets the link go: a
/// write past it means the arbiter stopped reading. It is the link's one timed wait: the model
/// writes to the arbiter inside the guest's own write, under the device's lock, which would
/// otherwise wait on the arbiter for good.
pub const WRITE_WAIT_MS: u64 = 1000;

/// What the device asks of its host while linked.
pub trait Host: Send + Sync {
    /// Bytes for the guest came from the arbiter on their own: the host reads them
    /// ([`super::Device::read`]) when it can. Called on the link's thread, with no lock of the
    /// device's held. It calls none of the device's functions: a power-on and the device's
    /// release wait for the link's thread.
    fn bytes_waiting(&self);
}

/// Where the model links to the arbiter, and what it tells it.
#[derive(Clone)]
pub struct Sharing {
    /// The guest's LE identity, in HCI's byte order (least significant first): a static random
    /// address, the top two bits of its last byte set; all zeros where the guest has none.
    pub identity: [u8; 6],
    /// The arbiter's socket for guests.
    pub socket: PathBuf,
    /// The host, told when bytes come.
    pub host: Arc<dyn Host>,
}

impl std::fmt::Debug for Sharing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Sharing")
            .field("socket", &self.socket)
            .finish_non_exhaustive()
    }
}

/// Whether `identity` may be named: all zeros (none), or a static random address, whose two top
/// bits are set and whose other 46 are neither all zeros nor all ones (volume 6, part B,
/// 1.3.2.1).
pub fn valid_identity(identity: [u8; 6]) -> bool {
    if identity == [0; 6] {
        return true;
    }
    let [a, b, c, d, e, f] = identity;
    let random = [a, b, c, d, e, f & 0x3f];
    (f & 0xc0) == 0xc0 && random != [0; 6] && random != [0xff, 0xff, 0xff, 0xff, 0xff, 0x3f]
}

/// The H4 bytes of [`HELLO`] naming `identity`.
pub fn hello(identity: [u8; 6]) -> Vec<u8> {
    let mut out = vec![h4::COMMAND];
    out.extend_from_slice(&HELLO.to_le_bytes());
    out.push(7);
    out.push(HELLO_FORM);
    out.extend_from_slice(&identity);
    out
}

/// The identity a [`HELLO`]'s parameters name, where they are of its form: None for none.
pub fn named(params: &[u8]) -> Option<[u8; 6]> {
    match params {
        [HELLO_FORM, a, b, c, d, e, f] => {
            let identity = [*a, *b, *c, *d, *e, *f];
            (identity != [0; 6] && valid_identity(identity)).then_some(identity)
        }
        _ => None,
    }
}

/// Whether `opcode` is one the arbiter answers in the guest's view of the host's adapter: an LE
/// command, or a command on a link (Disconnect, Read Remote Version Information, Read Encryption
/// Key Size), which are the guest's LE links'.
pub fn shared(opcode: u16) -> bool {
    opcode >> 10 == 0x08 || matches!(opcode, 0x0406 | 0x041d | 0x1408)
}

/// Whether the model sends the guest's `opcode` to the arbiter while linked: the shared commands
/// ([`shared`]); HCI Reset, which resets the guest's view there too and whose answer is the
/// arbiter's; Read Buffer Size, whose ACL buffers are the guest's share of the adapter's; and the
/// reads of the commands and features the model claims, which are merged with the arbiter's
/// ([`merge`]).
pub fn forwards(opcode: u16) -> bool {
    shared(opcode) || matches!(opcode, RESET | 0x1002 | 0x1003 | 0x1004 | 0x1005)
}

/// The return parameters the guest gets for `opcode`, a read of claims the model merges: the
/// model's own (`model`) where the arbiter failed it, else merged with the arbiter's (`theirs`).
/// - Read Local Supported Commands: the model's bit for each command it answers, and the
///   arbiter's for the shared ones ([`shared`]), which are all its guest's map names: the
///   model's table lacks LE commands the arbiter answers (LE Create Connection, the extended
///   advertising commands), so the two are not intersected there.
/// - Read Local Supported Features, and page 0 of Read Local Extended Features: the features both
///   have. The extended features' other pages are the model's.
///
/// Any other opcode's answer is the arbiter's.
pub fn merge(opcode: u16, model: &[u8], theirs: &[u8]) -> Vec<u8> {
    let ok = |r: &[u8]| r.first() == Some(&SUCCESS);
    if !matches!(opcode, 0x1002..=0x1004) {
        return theirs.to_vec();
    }
    if !ok(theirs) || !ok(model) {
        return model.to_vec();
    }
    let mut out = model.to_vec();
    match opcode {
        0x1002 => {
            for k in KNOWN.iter().filter(|k| shared(k.opcode)) {
                if let Some(bit) = k.bit
                    && let Some(o) = out.get_mut(1 + usize::from(bit / 8))
                {
                    *o &= !(1u8 << (bit % 8));
                }
            }
            for (o, t) in out.iter_mut().zip(theirs).skip(1) {
                *o |= t;
            }
        }
        0x1003 => and_from(&mut out, theirs, 1),
        _ if model.get(1) == Some(&0) => and_from(&mut out, theirs, 3),
        _ => {}
    }
    out
}

/// `out`'s bytes from `at` on, each the AND of itself and `theirs`'s at the same place.
fn and_from(out: &mut [u8], theirs: &[u8], at: usize) {
    for (i, o) in out.iter_mut().enumerate().skip(at) {
        *o &= theirs.get(i).copied().unwrap_or(0);
    }
}

#[cfg(test)]
mod tests;
