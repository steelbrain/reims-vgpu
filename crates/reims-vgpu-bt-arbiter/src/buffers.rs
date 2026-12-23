//! R's ACL data buffers, split between the stacks, and the packets each stack has on R. A host
//! counts the packets it gave the controller against the controller's buffers, and Number Of
//! Completed Packets gives them back by connection handle (volume 4, part E, 4.1.1), so each
//! stack is told a share of R's buffers in its own buffer-size answers and counts against it,
//! and the arbiter gives each completion to the handle's owner: R never holds more packets than
//! it has buffers, and the arbiter holds none but a reset stack's, below.
//! - The guest gets a quarter of R's BR/EDR pool, at most [`GUEST_BREDR_MOST`], and the host
//!   the rest: the host's classic links and call audio live in that pool, and two packets in
//!   flight carry the guest's classic data.
//! - Where R's LE has a pool of its own (LE Read Buffer Size names its packets), the guest gets
//!   half of it besides, rounded down, and the host the rest.
//! - Where LE shares the BR/EDR pool (LE Read Buffer Size answers 0, as adapters of CSR's chips
//!   do), the guest gets one packet of that pool more, for its LE links, and at least two in all.
//!   It is told them as two pools, one packet as LE's own and the rest as BR/EDR's: a user of
//!   macOS with such an adapter reports that a mouse links and no data ever goes to it, as where
//!   macOS counts an LE pool of 0 packets as one with no room (INFERRED). The host is told R's 0, by which its kernel counts
//!   both kinds in the one pool.
//!
//! A guest share of 0 is a typed refusal: where its LE data's share is 0 (an LE pool of one
//! packet, or a shared pool of fewer than 4), the guest's LE creates and connectable
//! advertising are refused ([`connects`]); where its BR/EDR share is 0 (a pool of fewer than
//! 4), its classic creates and accepts are ([`classic_connects`]). Either way it has no link
//! of that kind to send data on.
//!
//! A stack's packet past its share, or on a handle with no link, never reaches R: a stack that
//! counts as a host does sends none. The links table holds at most one entry for each valid
//! handle ([`crate::owners::MAX_OWNED`]), and each link's count at most its stack's share.
//!
//! A link its stack's Reset ended is kept, forgotten, until R's Disconnection Complete frees
//! it: its packets on R still count against its stack's share, as R frees them only then. The
//! stack, reset, counts none of them, so its packets past its room while they are on R are
//! held, not dropped, and go to R in order as R frees room ([`Buffers::release`]):
//! - each stack has a queue for each pool, holding at most its share of the pool (the split
//!   above): the most a stack that keeps to its share has outstanding after its Reset, so a
//!   queue holds at most that many of H4's longest ACL packets, 4 + 65535 bytes each;
//! - once a packet is held, the stack's later packets in its pool queue behind it, so each
//!   link's data keeps its order;
//! - a packet past the queue's bound is refused: only a stack that breaks flow control sends
//!   one;
//! - the held packets of a link that ends go with it, never to a link R makes on its handle
//!   again, and a stack's Reset flushes its queues, as a controller's Reset does.

use crate::arbiter::Stack;
use crate::bounded::{Fifo, Full, Table};
use crate::hci::{handle_at, u8_at, u16_at};
use crate::owners::Owners;

/// The most of R's BR/EDR packets the guest gets: two packets in flight carry the guest's data
/// on that pool, and the rest stay the host's, whose classic links and call audio use it.
pub const GUEST_BREDR_MOST: u16 = 2;

/// The packets of a BR/EDR pool that LE shares which the guest is told as LE's: one in flight
/// carries what its LE devices, mice and keyboards, are sent.
pub const GUEST_LE_OF_SHARED: u16 = 1;

/// The packets a stack may have on R: in the BR/EDR pool, and in LE's own pool where R has one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Share {
    /// Packets in the BR/EDR pool (LE's too, where LE shares it).
    pub acl: u16,
    /// Packets in LE's own pool.
    pub le: u16,
}

/// R's buffers, split between the stacks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Shares {
    /// Whether R's LE has a pool of its own.
    pub own_le: bool,
    /// The host's share.
    pub host: Share,
    /// The guest's share.
    pub guest: Share,
}

impl Shares {
    /// The split of R's `acl` BR/EDR packets and `le` LE packets; `le` 0 when LE shares the
    /// BR/EDR pool.
    pub fn split(acl: u16, le: u16) -> Shares {
        let quarter = acl.checked_div(4).unwrap_or(0).min(GUEST_BREDR_MOST);
        let guest_acl = if le == 0 && quarter > 0 {
            quarter.saturating_add(GUEST_LE_OF_SHARED)
        } else {
            quarter
        };
        let guest_le = le.checked_div(2).unwrap_or(0);
        Shares {
            own_le: le != 0,
            host: Share {
                acl: acl.saturating_sub(guest_acl),
                le: le.saturating_sub(guest_le),
            },
            guest: Share {
                acl: guest_acl,
                le: guest_le,
            },
        }
    }

    /// `stack`'s share.
    pub fn of(&self, stack: Stack) -> Share {
        match stack {
            Stack::Host => self.host,
            Stack::Guest => self.guest,
        }
    }

    /// The packets the guest is told: BR/EDR's, and LE's, which are of the one pool where LE
    /// shares it.
    pub fn guest_told(&self) -> Share {
        let guest = self.guest;
        if self.own_le {
            return guest;
        }
        let le = guest.acl.min(GUEST_LE_OF_SHARED);
        Share {
            acl: guest.acl.saturating_sub(le),
            le,
        }
    }

    /// The packets `stack` may have on R for its links of the kind `le` says.
    pub fn for_links(&self, stack: Stack, le: bool) -> u16 {
        let share = self.of(stack);
        if self.own_le && le {
            share.le
        } else {
            share.acl
        }
    }

    /// Whether the guest may have an LE link: its share of the pool its LE data uses is not 0.
    pub fn guest_connects(&self) -> bool {
        self.for_links(Stack::Guest, true) > 0
    }

    /// Whether the guest may have a classic link: its share of the BR/EDR pool is not 0.
    pub fn guest_classic(&self) -> bool {
        self.for_links(Stack::Guest, false) > 0
    }
}

/// Whether the command `opcode` with `params` would give its stack an LE link: a create, or
/// advertising parameters that take connections (legacy advertising's ADV_IND and ADV_DIRECT_IND,
/// types 0x00, 0x01 and 0x04; an extended set's connectable property, bit 0).
pub fn connects(opcode: u16, params: &[u8]) -> bool {
    match opcode {
        0x200d | 0x2043 => true,
        0x2006 => matches!(u8_at(params, 4), 0x00 | 0x01 | 0x04),
        0x2036 => u16_at(params, 1) & 0x0001 != 0,
        _ => false,
    }
}

/// Whether the command `opcode` would give its stack a classic (BR/EDR ACL) link: Create
/// Connection, or Accept Connection Request (volume 4, part E, 7.1.5 and 7.1.8).
pub fn classic_connects(opcode: u16) -> bool {
    matches!(opcode, 0x0405 | 0x0409)
}

/// A link: whether it is LE's, the packets its stack has on R for it, and, where its stack's
/// Reset ended it, that stack and whether the link's Disconnect went to R.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Link {
    le: bool,
    on_r: u16,
    forgotten: Option<(Stack, bool)>,
}

/// Why a stack's packet did not go to R.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// Its handle names no link R has.
    NoLink,
    /// Its stack has its share of R's buffers on R, or packets of the pool held before it.
    Full,
    /// Its stack's held packets of the pool are its share: the stack sent past its share.
    PastHold,
}

/// R's links, the packets each has on R, and each stack's packets held while links its Reset
/// ended have packets on R.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Buffers {
    shares: Shares,
    links: Table<u16, Link>,
    /// The host's held packets, oldest first: the BR/EDR pool's (LE's too, where LE shares
    /// it), then LE's own pool's, each queue holding at most the host's share of its pool.
    host_held: [Fifo<Vec<u8>>; 2],
    /// The guest's held packets, as the host's.
    guest_held: [Fifo<Vec<u8>>; 2],
}

/// A stack's queues of held packets, each holding at most `share` of its pool.
fn queues(share: Share) -> [Fifo<Vec<u8>>; 2] {
    [
        Fifo::new(usize::from(share.acl)),
        Fifo::new(usize::from(share.le)),
    ]
}

impl Buffers {
    /// No links, R's buffers split as `shares`, room for `capacity` links
    /// ([`crate::owners::MAX_OWNED`] in use; a test fills a smaller one).
    pub fn new(shares: Shares, capacity: usize) -> Buffers {
        Buffers {
            shares,
            links: Table::new(capacity),
            host_held: queues(shares.host),
            guest_held: queues(shares.guest),
        }
    }

    /// The split.
    pub fn shares(&self) -> Shares {
        self.shares
    }

    /// R made a link on `handle`, LE's where `le` says, with no packet on R. R gives a handle
    /// again only once its link ended, so a link it held is gone.
    pub fn opened(&mut self, handle: u16, le: bool) -> Result<(), Full> {
        let link = Link {
            le,
            on_r: 0,
            forgotten: None,
        };
        self.links.insert(handle, link)?;
        Ok(())
    }

    /// `handle`'s link ended: R freed its packets (volume 4, part E, 7.7.5), and its held
    /// packets go with it, never to a link R makes on the handle again. Back: how many went.
    pub fn closed(&mut self, handle: u16) -> usize {
        self.links.remove(&handle);
        let mut gone = 0usize;
        for queue in self.host_held.iter_mut().chain(self.guest_held.iter_mut()) {
            let before = queue.len();
            queue.retain(|p| handle_at(p, 0) != handle);
            gone = gone.saturating_add(before.saturating_sub(queue.len()));
        }
        gone
    }

    /// The packets `stack` has on R for its links of the kind `le` says.
    pub fn on_r(&self, owners: &Owners, stack: Stack, le: bool) -> u32 {
        let pool_le = self.shares.own_le && le;
        let mut n = 0u32;
        for (h, l) in self.links.iter() {
            if owners.owner(*h) == stack && (self.shares.own_le && l.le) == pool_le {
                n = n.saturating_add(u32::from(l.on_r));
            }
        }
        n
    }

    /// Whether `stack` has room on R for a packet on its links of the kind `le` says.
    fn room(&self, owners: &Owners, stack: Stack, le: bool) -> bool {
        self.on_r(owners, stack, le) < u32::from(self.shares.for_links(stack, le))
    }

    /// `stack`'s packet on `handle` (a handle it owns) goes to R, or is refused: on no link,
    /// past its share, or behind packets of its pool held before it.
    pub fn send(&mut self, owners: &Owners, stack: Stack, handle: u16) -> Result<(), Refusal> {
        let le = self.links.get(&handle).ok_or(Refusal::NoLink)?.le;
        if !self.queue(stack, le).is_empty() || !self.room(owners, stack, le) {
            return Err(Refusal::Full);
        }
        let link = self.links.get_mut(&handle).ok_or(Refusal::NoLink)?;
        link.on_r = link.on_r.saturating_add(1);
        Ok(())
    }

    /// `stack`'s ACL packet `packet` on `handle`, which [`Buffers::send`] refused, held until R
    /// has room for it: where packets of its pool are held already, or links its Reset ended
    /// have packets on R in that pool. Refused where neither (the stack is past its share), and
    /// where the queue holds the stack's share.
    pub fn hold(&mut self, stack: Stack, handle: u16, packet: Vec<u8>) -> Result<(), Refusal> {
        let le = self.links.get(&handle).ok_or(Refusal::NoLink)?.le;
        if self.queue(stack, le).is_empty() && !self.freeing(stack, le) {
            return Err(Refusal::Full);
        }
        let queue = self.queue_mut(stack, le);
        queue.push(packet).map_err(|Full| Refusal::PastHold)
    }

    /// The held packets R has room for now, oldest first in each queue, each counted on its
    /// link as it goes to R.
    pub fn release(&mut self, owners: &Owners) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        for stack in [Stack::Host, Stack::Guest] {
            for le in [false, true] {
                while self.room(owners, stack, le) {
                    let Some(packet) = self.queue_mut(stack, le).pop() else {
                        break;
                    };
                    if let Some(link) = self.links.get_mut(&handle_at(&packet, 0)) {
                        link.on_r = link.on_r.saturating_add(1);
                    }
                    out.push(packet);
                }
            }
        }
        out
    }

    /// `stack` reset: its held packets go, as a controller's Reset flushes them.
    pub fn flush(&mut self, stack: Stack) {
        let queues = match stack {
            Stack::Host => &mut self.host_held,
            Stack::Guest => &mut self.guest_held,
        };
        for queue in queues {
            queue.clear();
        }
    }

    /// How many packets `stack` has held.
    pub fn held(&self, stack: Stack) -> usize {
        let [shared, own] = match stack {
            Stack::Host => &self.host_held,
            Stack::Guest => &self.guest_held,
        };
        shared.len().saturating_add(own.len())
    }

    /// The queue of `stack`'s held packets for its links of the kind `le` says.
    fn queue(&self, stack: Stack, le: bool) -> &Fifo<Vec<u8>> {
        let own_pool = self.shares.own_le && le;
        let [shared, own] = match stack {
            Stack::Host => &self.host_held,
            Stack::Guest => &self.guest_held,
        };
        if own_pool { own } else { shared }
    }

    /// [`Buffers::queue`], to change.
    fn queue_mut(&mut self, stack: Stack, le: bool) -> &mut Fifo<Vec<u8>> {
        let own_pool = self.shares.own_le && le;
        let [shared, own] = match stack {
            Stack::Host => &mut self.host_held,
            Stack::Guest => &mut self.guest_held,
        };
        if own_pool { own } else { shared }
    }

    /// Whether links `stack`'s Reset ended have packets on R in the pool its links of the kind
    /// `le` says use.
    fn freeing(&self, stack: Stack, le: bool) -> bool {
        let pool_le = self.shares.own_le && le;
        self.links.iter().any(|(_, l)| {
            l.on_r > 0
                && l.forgotten.is_some_and(|(s, _)| s == stack)
                && (self.shares.own_le && l.le) == pool_le
        })
    }

    /// The handles of R's links.
    pub fn handles(&self) -> impl Iterator<Item = u16> + '_ {
        self.links.iter().map(|(h, _)| *h)
    }

    /// Whether `handle`'s link is LE's: none where R has no such link.
    pub fn is_le(&self, handle: u16) -> Option<bool> {
        self.links.get(&handle).map(|l| l.le)
    }

    /// `stack`'s Reset ended `handle`'s link: false where R has no such link.
    pub fn forget(&mut self, handle: u16, stack: Stack) -> bool {
        let Some(l) = self.links.get_mut(&handle) else {
            return false;
        };
        if l.forgotten.is_none() {
            l.forgotten = Some((stack, false));
        }
        true
    }

    /// Whether `handle`'s link was forgotten.
    pub fn forgotten(&self, handle: u16) -> bool {
        self.links
            .get(&handle)
            .is_some_and(|l| l.forgotten.is_some())
    }

    /// A link `stack` forgot whose Disconnect has not gone to R, marked as gone.
    pub fn to_disconnect(&mut self, stack: Stack) -> Option<u16> {
        let mut links = self.links.iter_mut();
        let (handle, link) = links.find(|(_, l)| l.forgotten == Some((stack, false)))?;
        link.forgotten = Some((stack, true));
        Some(*handle)
    }

    /// R completed `n` of `handle`'s packets.
    pub fn completed(&mut self, handle: u16, n: u16) {
        if let Some(link) = self.links.get_mut(&handle) {
            link.on_r = link.on_r.saturating_sub(n);
        }
    }

    /// How many links it holds.
    pub fn len(&self) -> usize {
        self.links.len()
    }

    /// Whether it holds none.
    pub fn is_empty(&self) -> bool {
        self.links.is_empty()
    }
}

#[cfg(test)]
mod tests;
