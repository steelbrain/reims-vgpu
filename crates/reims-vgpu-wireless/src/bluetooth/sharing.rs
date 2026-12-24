//! The model's link to the Bluetooth sharing arbiter (the crate `reims-vgpu-bt-arbiter`), which
//! shares the host's own adapter between the host's stack and a guest's. Where the arbiter runs,
//! the model is its guest end: the guest's Bluetooth, BR/EDR and LE, reaches the host's adapter
//! through it, while the host keeps every link it has.
//!
//! The model links where its host can be told of bytes that come on their own ([`Host`]): at the
//! guest's first packet after a power-on (the device's creation, or the adapter's reset, its USB
//! port's), it connects to the arbiter's socket for guests ([`SOCKET`]) and names its guest's LE
//! identity first ([`HELLO`]). A power-on itself only lets the link go: macOS resets the
//! adapter's port hundreds of times within a second of its boot, before it sends a packet, as it
//! does every device's port. The virtual host controller has each reset done at once, and macOS
//! then sets the port's reset bit anew, some 85 us later (measured on macOS 26.7.2: 2119 resets
//! in 177 ms over the ports in use).
//! Where nothing listens there, where the arbiter takes another guest and closes the link, or
//! where the link fails later, the model answers alone, as with no arbiter, until the first
//! packet after the next power-on, or the guest's next HCI Reset: a guest's stack starts anew
//! with one and then reads everything of its controller again, so an arbiter that came, or came
//! back, while the virtual machine ran is linked to where its user turns Bluetooth off and on.
//!
//! It is linked to without them too. While the model answers alone and the guest uses its
//! controller, having sent it more than an HCI Reset since the last one, as macOS sends one alone
//! where its user turns Bluetooth off, the model looks for the arbiter from time to time
//! (`Pace::look_wait`): it links, and asks the arbiter with a read of its address whether it
//! serves the guest, as a socket that listens may belong to a service that can't. Only the
//! arbiter's answer has the model tell the guest, by the Hardware Error below, that its controller
//! failed, and the guest's reset takes the link over; until it does, the model answers the guest
//! as before. A look that finds no arbiter, or one that lets the link go unanswered, the guest
//! never hears of.
//!
//! While linked, the guest's commands that [`forwards`] names go to the arbiter, as do its ACL
//! and SCO data, and the arbiter's answers, events and data come back to the guest as they
//! arrive, on a thread of the link's own. That is every standard command, BR/EDR's as well as
//! LE's, but the few the model keeps ([`KEPT`]): the read of its version, the stored link keys'
//! commands, and what the guest sets toward its own controller alone. The model answers those
//! itself, as without the arbiter, and refuses the vendor commands as unknown. The guest's
//! address is then the host adapter's, under which its links go on the air, and it stays that
//! once the guest has read it, whether or not the service runs, for as long as the device lives:
//! macOS keeps its Bluetooth keys with the address they were made under, and its Bluetooth daemon,
//! where it starts under another, deletes them all, the user's pairings with them (measured on
//! macOS 26.7.2). A guest that starts while no arbiter runs is to read the adapter's address too,
//! so the host makes the device with it where it knows it.
//!
//! So the guest is never linked to another of the host's adapters than the one it has the address
//! of. The service takes another where its own is gone, unplugged say, and the host has two: a
//! guest on that one would read its address, and lose its pairings for good, the first adapter's
//! return included. Nor can the model tell the guest the first one's address meanwhile: the
//! devices the guest paired know it by that address and keep their keys with it, and a pairing
//! made then would check its values by an address the guest is not on the air under. So a link
//! made while the guest has an adapter's address begins with the model's own read of the
//! service's, the guest's command held until it is answered. Where it is another one, the link is
//! let go and the model answers alone, as with no service: the guest finds no device, and keeps
//! its pairings. The log says so, and the model looks for the first adapter from time to time
//! (`OTHER_ADAPTER_WAIT`). A machine started anew gets the address of the adapter the host has
//! then. The guest has an adapter's address once it read one over a link, or where the device was
//! made with one: an address that is not locally administered, as the ones a host makes up for its
//! machines are (`an_adapters`).
//!
//! The model's claims are its own where it answers, the arbiter's where the arbiter does, and the
//! link manager's features the arbiter's, as the guest's links are the host adapter's
//! ([`merge`]): the guest's reads of them go to the arbiter, and its answer is merged with the
//! model's on the way back.
//! A command the arbiter leaves unanswered as the link ends, as it does another guest's while it
//! has one, the model answers, and an inquiry that ran on the link it ends.
//!
//! Where a link ends that the arbiter had served the guest on, its process having died say, the
//! guest's devices are gone and no one told the guest. The model then sends it Hardware Error,
//! which a controller that failed sends: its stack is to drop its links and reset it, and that
//! reset links again. An arbiter that closes a link before it answered anything, as one that has
//! another guest or no adapter does, brings no such event, and one that dies again after each
//! return brings it a few times in a minute at most, and then ever more rarely, as the looks for
//! a service whose links end soon get further apart, so a guest never resets in a loop.
//!
//! A service that can't share, for want of an adapter say, starts at the model's link, closes it
//! and ends, and systemd starts it no more than a few times in a minute: past that its unit has
//! failed, for every virtual machine, until it is installed again. So the model waits between its
//! links after one that ended with nothing served, longer each time, and makes few enough in a
//! minute whatever ended them (`Pace`). A reset inside the wait makes no link, and the model
//! answers alone until a later one.

#[cfg(unix)]
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;
#[cfg(unix)]
use std::time::{Duration, Instant};

use super::commands::{KNOWN, RESET, SUCCESS};
use super::h4;

/// The arbiter's socket for guests, which its binary listens on.
pub const SOCKET: &str = "/run/reims-vgpu-bt-arbiter/guests";

/// The opcode of the model's first packet on a link, before any of the guest's: a command in the
/// vendor group that names the guest's LE identity, and says whether it uses advertising sets
/// ([`Sharing::sets`]). The arbiter takes it for itself and never answers. The model never sends the
/// arbiter a vendor command of the guest's, so the two never meet.
pub const HELLO: u16 = 0xfffe;

/// The form of [`HELLO`]'s parameters: this byte, then the identity.
pub const HELLO_FORM: u8 = 1;
/// The form of the [`HELLO`] of a guest that uses advertising sets: this byte, then the identity.
pub const HELLO_SETS_FORM: u8 = 2;

/// The environment variable that says the guest uses advertising sets ([`uses_sets`]).
pub const SETS_VAR: &str = "REIMS_VGPU_BLUETOOTH_SETS";

/// Whether `value`, [`SETS_VAR`]'s, says that the guest uses advertising sets: `1`, and nothing
/// else. reims-ctl sets it where it has given the guest's macOS the boot argument that has it use
/// them.
pub fn uses_sets(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|v| v == "1")
}

/// The longest the model waits for the arbiter to take a packet before it lets the link go: a
/// write past it means the arbiter stopped reading. It is the link's one timed wait: the model
/// writes to the arbiter inside the guest's own write, under the device's lock, which would
/// otherwise wait on the arbiter for good.
pub const WRITE_WAIT_MS: u64 = 1000;

/// The most links that may end in [`LINKS_WITHIN`] before the model makes no other: with the next
/// one, a start of the service for each stays below its unit's limit, 5 starts in 60 s
/// (reims-ctl's `bluetooth_sharing.rs`).
#[cfg(unix)]
pub(super) const LINKS_MOST: usize = 4;
/// See [`LINKS_MOST`]: the unit's 60 s, and some more, as the service starts after the link.
#[cfg(unix)]
const LINKS_WITHIN: Duration = Duration::from_secs(70);
/// The wait after a link that the arbiter ended with nothing served, doubled for each one after
/// it, up to [`REFUSED_WAIT_MOST`] (INFERRED: a user who turned the host's adapter on, or another
/// virtual machine off, finds the guest's switch working within it).
#[cfg(unix)]
const REFUSED_WAIT: Duration = Duration::from_secs(5);
/// See [`REFUSED_WAIT`].
#[cfg(unix)]
const REFUSED_WAIT_MOST: Duration = Duration::from_secs(40);

/// The wait before the model looks for the arbiter (INFERRED: one that is started or installed
/// again is found soon after), doubled for each link in a row that ended before it had
/// [`LASTED`], up to [`LOOK_WAIT_MOST`].
#[cfg(unix)]
const LOOK_WAIT: Duration = Duration::from_secs(5);
/// See [`LOOK_WAIT`]: a service that can't share is started, and ends, at most once in it for a
/// virtual machine's looks.
#[cfg(unix)]
const LOOK_WAIT_MOST: Duration = Duration::from_secs(5 * 60);
/// The wait before the model looks again where the service has another adapter than the one the
/// guest has the address of: past the 5 minutes a service with no guest goes on for, so that each
/// look starts it anew, which takes the first adapter once it is back.
#[cfg(unix)]
pub const OTHER_ADAPTER_WAIT: Duration = Duration::from_secs(6 * 60);
/// How long a link that served the guest is up before the service counts as one that stays.
#[cfg(unix)]
const LASTED: Duration = Duration::from_secs(60);

/// When the model may link again, by how its last links ended.
#[cfg(unix)]
#[derive(Debug, Default)]
pub(super) struct Pace {
    /// When the latest links ended that may have cost the service a start, at most
    /// [`LINKS_MOST`].
    ended: VecDeque<Instant>,
    /// The wait after the last of them; none once a link served the guest.
    wait: Duration,
    /// When the last link was made.
    linked: Option<Instant>,
    /// The links in a row the arbiter ended before they had [`LASTED`].
    short: u32,
}

#[cfg(unix)]
impl Pace {
    /// A link was made at `now`.
    pub(super) fn linked(&mut self, now: Instant) {
        self.linked = Some(now);
    }

    /// A link ended at `now`, by the arbiter or as it failed where `by_arbiter` says so, else by
    /// the guest's power-on; `served` says whether the guest had anything from the arbiter on it.
    /// One that served the guest until its own power-on left the service running.
    pub(super) fn ended(&mut self, now: Instant, by_arbiter: bool, served: bool) {
        if served {
            self.wait = Duration::ZERO;
        } else if by_arbiter {
            let next = self.wait.saturating_mul(2);
            self.wait = next.clamp(REFUSED_WAIT, REFUSED_WAIT_MOST);
        }
        if by_arbiter || !served {
            self.cost_a_start(now);
        }
        let up = |at: Instant| now.saturating_duration_since(at);
        if served && self.linked.is_some_and(|at| up(at) >= LASTED) {
            self.short = 0;
        } else if by_arbiter {
            self.short = self.short.saturating_add(1);
        }
    }

    /// A look's link ended at `now` that the guest had not taken over, by the arbiter or as it
    /// failed where `by_arbiter` says so. The guest's own links wait no longer for it.
    pub(super) fn look_ended(&mut self, now: Instant, by_arbiter: bool) {
        self.cost_a_start(now);
        if by_arbiter {
            self.short = self.short.saturating_add(1);
        }
    }

    /// Keeps `now` as the end of a link that may have cost the service a start.
    fn cost_a_start(&mut self, now: Instant) {
        if self.ended.len() >= LINKS_MOST {
            self.ended.pop_front();
        }
        self.ended.push_back(now);
    }

    /// How long from now the model next looks for the arbiter.
    pub(super) fn look_wait(&self) -> Duration {
        let longer = 1u32.checked_shl(self.short).unwrap_or(u32::MAX);
        LOOK_WAIT.saturating_mul(longer).min(LOOK_WAIT_MOST)
    }

    /// Whether the model may link at `now`.
    pub(super) fn may_link(&self, now: Instant) -> bool {
        let since = |at: &Instant| now.saturating_duration_since(*at);
        let recent = self.ended.iter().filter(|at| since(at) < LINKS_WITHIN);
        let waited = self.ended.back().is_none_or(|at| since(at) >= self.wait);
        waited && recent.count() < LINKS_MOST
    }
}

/// What the device asks of its host while linked.
pub trait Host: Send + Sync {
    /// Bytes for the guest came on their own, from the arbiter or as an inquiry of the model's
    /// ended: the host reads them ([`super::Device::read`]) when it can. Called on the link's
    /// thread or the inquiries', with no lock of the device's held. It calls none of the device's
    /// functions: the write that links again and the device's release wait for those threads.
    fn bytes_waiting(&self);
}

/// Where the model links to the arbiter, and what it tells it.
#[derive(Clone)]
pub struct Sharing {
    /// The guest's LE identity, in HCI's byte order (least significant first): a static random
    /// address, the top two bits of its last byte set; all zeros where the guest has none.
    pub identity: [u8; 6],
    /// Whether the guest uses LE Extended Advertising's advertising sets. The arbiter tells no
    /// other guest of them: macOS uses them only with a boot argument, and scans no more with that
    /// where it is told of none.
    pub sets: bool,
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

/// Whether `address`, in HCI's byte order, is an adapter's own and not one a host made up for its
/// machine: its locally administered bit, the second of its most significant byte, is not set.
#[cfg(unix)]
pub(super) fn an_adapters(address: [u8; 6]) -> bool {
    let [.., top] = address;
    top & 0x02 == 0
}

/// The H4 bytes of [`HELLO`] naming `identity`, of a guest that uses advertising sets where `sets`.
pub fn hello(identity: [u8; 6], sets: bool) -> Vec<u8> {
    let mut out = vec![h4::COMMAND];
    out.extend_from_slice(&HELLO.to_le_bytes());
    out.push(7);
    out.push(if sets { HELLO_SETS_FORM } else { HELLO_FORM });
    out.extend_from_slice(&identity);
    out
}

/// Whether a [`HELLO`]'s parameters are of the form of a guest that uses advertising sets.
pub fn named_with_sets(params: &[u8]) -> bool {
    matches!(params, [HELLO_SETS_FORM, _, _, _, _, _, _])
}

/// The identity a [`HELLO`]'s parameters name, where they are of one of its forms: None for none.
pub fn named(params: &[u8]) -> Option<[u8; 6]> {
    match params {
        [HELLO_FORM | HELLO_SETS_FORM, a, b, c, d, e, f] => {
            let identity = [*a, *b, *c, *d, *e, *f];
            (identity != [0; 6] && valid_identity(identity)).then_some(identity)
        }
        _ => None,
    }
}

/// The standard commands the model answers itself while linked, as without the arbiter; every
/// other standard command goes to the arbiter ([`forwards`]).
/// - Read Local Version Information: the guest's controller is the model, whatever adapter the
///   host has. Read BD_ADDR is the arbiter's ([`forwards`]).
/// - The stored link keys' commands, which reach the host's adapter from neither stack: the
///   model keeps no key, and answers that it has none.
/// - The flow control the guest sets toward its controller (Set Controller To Host Flow Control,
///   Host Buffer Size), which is between the guest and the model, and the guest's LE
///   host support, which the model's page 1 of the extended features answers back ([`merge`]):
///   the host adapter's own are the host's. So is the data length the guest suggests for links
///   to come.
/// - LE Read Advertising Physical Channel Tx Power, which an adapter whose advertising sets the
///   arbiter shares refuses, as a command of legacy advertising's (volume 4, part E, 3.1.1).
pub const KEPT: [u16; 11] = [
    0x1001, // Read Local Version Information
    0x0c0d, // Read Stored Link Key
    0x0c11, // Write Stored Link Key
    0x0c12, // Delete Stored Link Key
    0x0c31, // Set Controller To Host Flow Control
    0x0c33, // Host Buffer Size
    0x0c6c, // Read LE Host Support
    0x0c6d, // Write LE Host Support
    0x2007, // LE Read Advertising Physical Channel Tx Power
    0x2023, // LE Read Suggested Default Data Length
    0x2024, // LE Write Suggested Default Data Length
];

/// Whether `opcode` is a standard command's: of groups 1 to 8 (volume 4, part E, 7), neither the
/// vendor group (0x3f) nor group 0, the no-operation.
fn standard(opcode: u16) -> bool {
    (1..=8).contains(&(opcode >> 10))
}

/// Whether `opcode` is one the arbiter answers in its own way in the guest's view of the host's
/// adapter, and whose bit in the map of supported commands is the arbiter's to tell: every
/// standard command, BR/EDR's and LE's, but the ones the model keeps ([`KEPT`]), HCI Reset and
/// the reads of claims and of the address, which the arbiter answers for every guest and whose
/// bits are the model's.
pub fn shared(opcode: u16) -> bool {
    standard(opcode) && !KEPT.contains(&opcode) && !always(opcode)
}

/// Whether `opcode` is one the arbiter answers for every guest, beside the commands it shares
/// ([`shared`]): HCI Reset, the reads of claims, and Read BD_ADDR.
fn always(opcode: u16) -> bool {
    matches!(opcode, RESET | 0x1002..=0x1005 | 0x1009)
}

/// Whether the model sends the guest's `opcode` to the arbiter while linked: every standard
/// command but the ones it keeps ([`KEPT`]). That is the shared commands ([`shared`]); HCI Reset,
/// which resets the guest's view there too and whose answer is the arbiter's; Read Buffer Size,
/// whose buffers are the guest's share of the adapter's; Read BD_ADDR, as the guest's links go
/// on the air under the host adapter's address, from which the guest's own host makes an LE
/// pairing's check values (volume 3, part H, 2.2); and the reads of the commands and features
/// the model claims, which are merged with the arbiter's ([`merge`]).
pub fn forwards(opcode: u16) -> bool {
    shared(opcode) || always(opcode)
}

/// Whether the model keeps the guest's `opcode`, which it forwards, in its own state too: the
/// writes its page 1 of the extended features is made from ([`merge`]) that the arbiter answers,
/// Write Simple Pairing Mode and Write Secure Connections Host Support. The page's third, the LE
/// host support, the model answers itself ([`KEPT`]).
pub fn mirrored(opcode: u16) -> bool {
    matches!(opcode, 0x0c56 | 0x0c7a)
}

/// The return parameters the guest gets for `opcode`, a read of claims the model merges: the
/// model's own (`model`) where the arbiter failed it, else merged with the arbiter's (`theirs`).
/// - Read Local Supported Commands: the model's bit for each command it answers, and the
///   arbiter's for the shared ones ([`shared`]), which are all its guest's map names: the
///   arbiter tells the guest only of the commands it takes from it, and the model's table lacks
///   commands the arbiter answers (LE Create Connection, the extended advertising commands,
///   BR/EDR's connections), so the two are not intersected there.
/// - Read Local Supported Features, and page 0 of Read Local Extended Features: the arbiter's
///   features, BR/EDR's with LE's. The guest's links, its synchronous ones among them, are the
///   host adapter's, so what they can do is what the arbiter tells the guest the adapter can,
///   not the model's own features, which have no synchronous links. The extended features'
///   other pages, and the highest page, are the model's: page 1 is the host features the guest
///   wrote.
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
        0x1003 => copy_from(&mut out, theirs, 1),
        _ if model.get(1) == Some(&0) => copy_from(&mut out, theirs, 3),
        _ => {}
    }
    out
}

/// `out`'s bytes from `at` on, each `theirs`'s at the same place, 0 past its end.
fn copy_from(out: &mut [u8], theirs: &[u8], at: usize) {
    for (i, o) in out.iter_mut().enumerate().skip(at) {
        *o = theirs.get(i).copied().unwrap_or(0);
    }
}

#[cfg(test)]
mod tests;
