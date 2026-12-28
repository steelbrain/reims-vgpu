//! The two ends of a ring the host holds (`wire`'s module doc has the protocol): [`Consumer`], the
//! host's end of a submission ring the guest writes, and [`Producer`], its end of a completion
//! ring the guest reads.
//!
//! The host keeps its own count of each ring, and writes it to the header for the guest; it never
//! reads its own count back from guest memory. The guest's count is read with an acquire load,
//! and checked against the host's before anything is read of the ring: a count that runs ahead by
//! more than the ring holds, or behind the host's, is a broken ring ([`Broken`]).
//!
//! **The completion rings' interrupt.** The host publishes a record, fences, then reads and
//! clears `armed`. A guest consumer already awake (from the buffer's `CB_SCHEDULED`, say) can take
//! that record between the publish and the clear and arm again, so the clear takes an arm made
//! after the take: a vector for a record already taken, and the guest asleep with `armed` 0, for
//! which the host raises nothing more. So a post whose clear read 1 reads `consumer` too, and
//! where the guest has taken every record published, sets `armed` back and raises nothing
//! ([`rearm_or_raise`]). The guest stores `consumer` before it arms, so a clear that read its arm
//! sees its take; only the host writes 0, so the store of 1 undoes nothing of the guest's.
//!
//! **A quiet queue's `CB_SCHEDULED`** ([`Producer::set_quiet`], a queue created with
//! `RGFX_QUEUE_QUIET_SCHEDULED`) raises nothing unless it is wanted: its buffer holds
//! `SCHEDULED_WANTED`, or a thread asked to wait for it (`SCHEDULED_ASK`), both told to
//! [`Producer::want`] before the record can be posted; or the ring's `raise_all` is nonzero. A
//! quiet record is published, then a full fence, and `raise_all` read: at 0 the post leaves
//! `armed` as it is, so the next record that raises finds the ring armed and the quiet one not
//! taken. A guest thread that waits for a quiet record stores `raise_all` before it looks at the
//! ring, with a full fence between, so either it sees the record or the post sees its store. A
//! want that comes once the record is posted raises then, as a post does, posting nothing.
//!
//! The ring keeps a want ahead of its record only for a buffer the queue has begun
//! ([`Producer::begun`]: taken off its submission ring, or offered to the host at a doorbell) and
//! whose `CB_SCHEDULED` and `CB_COMPLETE` are not yet posted. A want of any other seqno past the
//! last record posted names no buffer the host holds, and raises at once, as a want of a posted
//! record does: a wake too many, never one too few. A buffer leaves at its records' post, where
//! one finds the ring broken, and where the host refuses it with nothing posted
//! ([`Producer::forget`]).
//!
//! What the ring keeps is bounded by construction, whatever path leaves a buffer begun with no
//! record to follow (a doorbell's offer of a message the guest rewrote before its take, say): at
//! most as many buffers as the completion ring holds `CB_SCHEDULED` records, 170 for the
//! smallest ring a queue may have, 4 KiB. A buffer begun past them lets go of the lowest seqno
//! begun, and of its want with it. The guest asks for a buffer's record once and then waits for
//! the ring's vector, so a want let go of must still raise at its record's post: a
//! `CB_SCHEDULED` at or below the greatest seqno let go of raises as a wanted one does, and a
//! want of that seqno that comes after raises at once, as for any seqno not begun. A buffer let
//! go of costs at most a wake too many, never a lost one.

use std::collections::BTreeSet;
use std::sync::atomic::{Ordering, fence};

use zerocopy::{FromBytes, IntoBytes};

use crate::region::Region;
use crate::wire::{
    RGFX_CB_OK, RGFX_CONSUMER_ASLEEP, RGFX_CONSUMER_WALKING, RGFX_EVT_CB_COMPLETE,
    RGFX_EVT_CB_SCHEDULED, RGFX_MSG_PAD, RgfxCbComplete, RgfxCbScheduled, RgfxMsgHeader,
};

/// Where a ring is in the region: its header, and its byte ring of `data_size` bytes, a power of
/// two, right after it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RingAt {
    /// The header's offset in the region.
    pub(crate) header: u64,
    /// The byte ring's size.
    pub(crate) data_size: u64,
}

/// The header fields' offsets, from `wire::RgfxRingHeader`.
const PRODUCER: u64 = 0x00;
const COMPLETED_SEQNO: u64 = 0x08;
const PRODUCER_WAITING: u64 = 0x10;
pub(crate) const GUEST_CLOCK_OFFSET: u64 = 0x18;
pub(crate) const GUEST_CLOCK_BOUND: u64 = 0x20;
const CONSUMER: u64 = 0x40;
const CONSUMER_IDLE: u64 = 0x80;
/// [`RgfxRingHeader::memory_room`](crate::wire::RgfxRingHeader::memory_room)'s.
const MEMORY_ROOM: u64 = 0x84;
const ARMED: u64 = 0xc0;
const RAISE_ALL: u64 = 0xc4;
/// Where the byte ring starts, after the header.
const DATA: u64 = crate::wire::RGFX_RING_HEADER_SIZE as u64;
/// A message header's bytes: `type` and `size`, then `seqno`.
const HEADER_SIZE: u64 = size_of::<RgfxMsgHeader>() as u64;

/// What makes a ring broken: the guest wrote counts or a message the protocol does not allow.
/// The host takes nothing more from the ring until the device is reset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Broken {
    /// The guest's count is behind the host's, or ahead of it by more than the ring holds.
    Count {
        /// The guest's count.
        guest: u64,
        /// The host's.
        host: u64,
    },
    /// A message's `size` is not a multiple of 8, is below its header (16 bytes, 8 for a pad),
    /// reaches past the ring's end, or past what the producer published.
    Size {
        /// Where the message starts, as a count.
        at: u64,
        /// Its `size`.
        size: u32,
    },
}

impl std::fmt::Display for Broken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Broken::Count { guest, host } => {
                write!(
                    f,
                    "the guest's count {guest} is out of reach of the host's {host}"
                )
            }
            Broken::Size { at, size } => write!(f, "the message at {at} has a size of {size}"),
        }
    }
}

impl RingAt {
    /// Writes the header of a ring nothing has passed through: both counts 0, `armed`,
    /// `producer_waiting`, the guest's clock offset and its bound and the host's `memory_room` 0,
    /// and `consumer_idle`
    /// [`RGFX_CONSUMER_ASLEEP`] where `consumer_idle`, else 0. A quiet ring's `raise_all`, the
    /// guest's word, stays as it is: one left nonzero costs raises alone.
    pub(crate) fn initialize(&self, region: &Region, consumer_idle: bool) {
        region
            .atomic_u64(self.header + PRODUCER)
            .store(0, Ordering::Release);
        region
            .atomic_u64(self.header + COMPLETED_SEQNO)
            .store(0, Ordering::Release);
        region
            .atomic_u32(self.header + PRODUCER_WAITING)
            .store(0, Ordering::Release);
        region
            .atomic_u32(self.header + GUEST_CLOCK_BOUND)
            .store(0, Ordering::Release);
        region
            .atomic_u64(self.header + GUEST_CLOCK_OFFSET)
            .store(0, Ordering::Release);
        region
            .atomic_u64(self.header + CONSUMER)
            .store(0, Ordering::Release);
        region.atomic_u32(self.header + CONSUMER_IDLE).store(
            if consumer_idle {
                RGFX_CONSUMER_ASLEEP
            } else {
                0
            },
            Ordering::Release,
        );
        region
            .atomic_u32(self.header + MEMORY_ROOM)
            .store(0, Ordering::Release);
        region
            .atomic_u32(self.header + ARMED)
            .store(0, Ordering::Release);
    }

    /// The guest's count of a completion ring here: the bytes it has taken, as it last wrote it.
    /// Read with no lock, as it decides only what is sent when, and the guest may write what it
    /// likes there.
    pub(crate) fn taken(&self, region: &Region) -> u64 {
        region
            .atomic_u64(self.header + CONSUMER)
            .load(Ordering::Acquire)
    }

    /// The byte ring's offset in the region for count `count`.
    fn data_at(&self, count: u64) -> u64 {
        self.header + DATA + (count & (self.data_size - 1))
    }

    /// The bytes from count `count` to the byte ring's end.
    fn left_to_end(&self, count: u64) -> u64 {
        self.data_size - (count & (self.data_size - 1))
    }
}

/// A message taken from a submission ring: its header and its whole bytes, header included.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Message {
    /// Its header.
    pub(crate) header: RgfxMsgHeader,
    /// Its `size` bytes, copied out of the ring.
    pub(crate) bytes: Vec<u8>,
}

/// How far [`Consumer::walk_published`] went: the count through the messages it walked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Walked {
    /// Through every message the guest has published.
    All(u64),
    /// Through the most it was to walk, with more published.
    Most(u64),
    /// Up to a count or a message the protocol refuses, where [`Consumer::peek`] would find the
    /// ring broken.
    Broken(u64),
}

/// The host's end of a submission ring: it reads what the guest produces.
#[derive(Debug)]
pub(crate) struct Consumer {
    /// The ring.
    at: RingAt,
    /// The host's count: what it has taken.
    count: u64,
}

impl Consumer {
    /// The consumer of a ring at `at`, nothing taken yet.
    pub(crate) fn new(at: RingAt) -> Consumer {
        Consumer { at, count: 0 }
    }

    /// Back to a ring nothing has passed through, as [`RingAt::initialize`] writes it, with
    /// `consumer_idle` 1: the guest rings the doorbell for its first message.
    pub(crate) fn reset(&mut self, region: &Region) {
        self.count = 0;
        self.at.initialize(region, true);
    }

    /// The guest's count, checked against the host's: how far it runs ahead.
    fn published(&self, region: &Region) -> Result<u64, Broken> {
        let guest = region
            .atomic_u64(self.at.header + PRODUCER)
            .load(Ordering::Acquire);
        let ahead = guest.wrapping_sub(self.count);
        if ahead > self.at.data_size {
            return Err(Broken::Count {
                guest,
                host: self.count,
            });
        }
        Ok(ahead)
    }

    /// Whether the guest has published bytes the host has not taken.
    pub(crate) fn has_pending(&self, region: &Region) -> Result<bool, Broken> {
        Ok(self.published(region)? > 0)
    }

    /// The host's count: how many bytes it has taken. A reader on another thread waits for this to
    /// reach a snapshot of [`Self::published_count`] to order work that depends on messages the
    /// guest published before it; it never consumes the ring itself, so this ring keeps one consumer.
    pub(crate) fn consumed(&self) -> u64 {
        self.count
    }

    /// Restores the host's consumed byte count from a checkpoint (BAR2 already holds header).
    pub(crate) fn set_count(&mut self, count: u64) {
        self.count = count;
    }

    /// The guest's published count (the ring's producer), read with an acquire load.
    pub(crate) fn published_count(&self, region: &Region) -> u64 {
        region
            .atomic_u64(self.at.header + PRODUCER)
            .load(Ordering::Acquire)
    }

    /// The next message, with the pads before it skipped, and the host's count moved past it and
    /// written to the header; `None` where the guest has published no more.
    pub(crate) fn next(&mut self, region: &Region) -> Result<Option<Message>, Broken> {
        let message = self.peek(region)?;
        if let Some(message) = &message {
            self.take(region, message);
        }
        Ok(message)
    }

    /// [`Self::next`], with the pads before the message skipped but the message itself left on
    /// the ring, for [`Self::take`].
    pub(crate) fn peek(&mut self, region: &Region) -> Result<Option<Message>, Broken> {
        let Some(header) = self.peek_header(region)? else {
            return Ok(None);
        };
        let broken = Broken::Size {
            at: self.count,
            size: header.size,
        };
        let Some(bytes) = region.read(self.at.data_at(self.count), header.size as usize) else {
            return Err(broken);
        };
        // The header as copied with the rest, which the guest leaves as it published it.
        match RgfxMsgHeader::read_from_prefix(&bytes) {
            Ok((copied, _)) if copied.size == header.size => Ok(Some(Message {
                header: copied,
                bytes,
            })),
            _ => Err(broken),
        }
    }

    /// [`Self::peek`], allocating nothing: the next message's header, and its bytes copied into
    /// the start of `out` where they fit (its `size` at most `out`'s length); where they do not,
    /// the header alone, with `out` left as it was.
    pub(crate) fn peek_into(
        &mut self,
        region: &Region,
        out: &mut [u8],
    ) -> Result<Option<RgfxMsgHeader>, Broken> {
        let Some(header) = self.peek_header(region)? else {
            return Ok(None);
        };
        self.copy_at(region, self.count, header, out).map(Some)
    }

    /// The bytes of the message at count `at`, whose `header` was read and checked there, copied
    /// into the start of `out` where they fit, and its header as copied with them; where they do
    /// not fit, `header`, with `out` left as it was.
    fn copy_at(
        &self,
        region: &Region,
        at: u64,
        header: RgfxMsgHeader,
        out: &mut [u8],
    ) -> Result<RgfxMsgHeader, Broken> {
        let Some(out) = out.get_mut(..header.size as usize) else {
            return Ok(header);
        };
        let broken = Broken::Size {
            at,
            size: header.size,
        };
        if !region.read_into(self.at.data_at(at), out) {
            return Err(broken);
        }
        match RgfxMsgHeader::read_from_prefix(out) {
            Ok((copied, _)) if copied.size == header.size => Ok(copied),
            _ => Err(broken),
        }
    }

    /// The header of the next message, with the pads before it skipped (taken), the message
    /// itself left on the ring; its `size` checked against the ring and what the guest published.
    /// The header is read once and answered as it was checked: a guest that rewrites a published
    /// message changes nothing of the size the host goes by.
    fn peek_header(&mut self, region: &Region) -> Result<Option<RgfxMsgHeader>, Broken> {
        let mut at = self.count;
        let header = self.header_at(region, &mut at);
        if at != self.count {
            self.consume(region, at.wrapping_sub(self.count));
        }
        header
    }

    /// The header of the message at count `at`, the host's or that of a message's end past it,
    /// `at` moved past the pads before it, nothing taken; checked as [`Self::peek_header`]'s.
    fn header_at(&self, region: &Region, at: &mut u64) -> Result<Option<RgfxMsgHeader>, Broken> {
        loop {
            let ahead = (self.published(region)?).saturating_sub(at.wrapping_sub(self.count));
            if ahead == 0 {
                return Ok(None);
            }
            let left = self.at.left_to_end(*at);
            let broken = |size| Broken::Size { at: *at, size };
            // A published message has at least its `type` and `size`, which fit before the end:
            // the bytes left there are a multiple of 8. A pad may be those 8 bytes alone, its
            // `seqno` then left 0 here.
            let mut header = RgfxMsgHeader::default();
            let held = left.min(HEADER_SIZE) as usize;
            if !region.read_into(self.at.data_at(*at), &mut header.as_mut_bytes()[..held]) {
                return Err(broken(0));
            }
            let least = if header.r#type == RGFX_MSG_PAD {
                8
            } else {
                HEADER_SIZE
            };
            let size = u64::from(header.size);
            if size % 8 != 0 || size < least || size > left || size > ahead {
                return Err(broken(header.size));
            }
            if header.r#type == RGFX_MSG_PAD {
                *at = at.wrapping_add(size);
                continue;
            }
            return Ok(Some(header));
        }
    }

    /// The message at count `at`, the host's or that of a message's end past it, read ahead of
    /// its take as [`Self::peek_into`] reads the next one, with nothing taken: its header, its
    /// bytes in the start of `out` where they fit, and `at` moved to its end; `None` where the
    /// guest has published nothing there. Allocates nothing.
    pub(crate) fn look_into(
        &self,
        region: &Region,
        at: &mut u64,
        out: &mut [u8],
    ) -> Result<Option<RgfxMsgHeader>, Broken> {
        let Some(header) = self.header_at(region, at)? else {
            return Ok(None);
        };
        let start = *at;
        *at = at.wrapping_add(u64::from(header.size));
        self.copy_at(region, start, header, out).map(Some)
    }

    /// The highest `seqno` of the messages the guest has published and the host not yet taken,
    /// read where they lie, pads skipped, nothing taken; `None` where there are none. A message
    /// the protocol refuses ends the walk there, as [`Self::peek`] would find the ring broken.
    pub(crate) fn highest_published_seqno(&self, region: &Region) -> Option<u64> {
        self.highest_published_seqno_of(region, |_| true)
    }

    /// [`Self::highest_published_seqno`], of the messages whose `type` `kept` answers true for.
    pub(crate) fn highest_published_seqno_of(
        &self,
        region: &Region,
        kept: impl Fn(u32) -> bool,
    ) -> Option<u64> {
        let ahead = self.published(region).ok()?;
        let mut highest = None;
        let mut walked = 0u64;
        while walked < ahead {
            let at = self.count.wrapping_add(walked);
            let start = region.read_array::<8>(self.at.data_at(at))?;
            let r#type = u32::from_le_bytes([start[0], start[1], start[2], start[3]]);
            let size = u64::from(u32::from_le_bytes([start[4], start[5], start[6], start[7]]));
            let least = if r#type == RGFX_MSG_PAD {
                8
            } else {
                HEADER_SIZE
            };
            if size % 8 != 0 || size < least || size > self.at.left_to_end(at) {
                break;
            }
            if size > ahead - walked {
                break;
            }
            if r#type != RGFX_MSG_PAD && kept(r#type) {
                let seqno = region.read_array::<8>(self.at.data_at(at) + 8)?;
                let seqno = u64::from_le_bytes(seqno);
                highest = highest.max(Some(seqno));
            }
            walked += size;
        }
        highest
    }

    /// Walks the messages the guest has published and the host has not taken, in ring order, read
    /// where they lie, pads skipped, nothing taken: from count `from`, where that is past the
    /// host's own count, and at most `most` of them. `visit` is given the count through each, its
    /// `type`, and its 8 bytes at offset 16, its first field past the header, where it holds them.
    pub(crate) fn walk_published(
        &self,
        region: &Region,
        from: u64,
        most: usize,
        mut visit: impl FnMut(u64, u32, Option<u64>),
    ) -> Walked {
        let mut at = from.max(self.count);
        let Ok(ahead) = self.published(region) else {
            return Walked::Broken(at);
        };
        let end = self.count.wrapping_add(ahead);
        let mut walked = 0;
        while at < end {
            if walked == most {
                return Walked::Most(at);
            }
            let Some(start) = region.read_array::<8>(self.at.data_at(at)) else {
                return Walked::Broken(at);
            };
            let r#type = u32::from_le_bytes([start[0], start[1], start[2], start[3]]);
            let size = u64::from(u32::from_le_bytes([start[4], start[5], start[6], start[7]]));
            let least = if r#type == RGFX_MSG_PAD {
                8
            } else {
                HEADER_SIZE
            };
            if size % 8 != 0 || size < least || size > self.at.left_to_end(at) || size > end - at {
                return Walked::Broken(at);
            }
            if r#type != RGFX_MSG_PAD {
                let field = (size >= HEADER_SIZE + 8)
                    .then(|| region.read_array::<8>(self.at.data_at(at) + HEADER_SIZE))
                    .flatten()
                    .map(u64::from_le_bytes);
                walked += 1;
                visit(at + size, r#type, field);
            }
            at += size;
        }
        Walked::All(at)
    }

    /// Takes `message`, which [`Self::peek`] answered last: the host's count moves past it and is
    /// written to the header.
    pub(crate) fn take(&mut self, region: &Region, message: &Message) {
        self.consume(region, u64::from(message.header.size));
    }

    /// [`Self::take`] of the message whose `header` [`Self::peek_into`] answered last.
    pub(crate) fn take_header(&mut self, region: &Region, header: &RgfxMsgHeader) {
        self.consume(region, u64::from(header.size));
    }

    /// Moves the host's count on by `size` and publishes it: the guest may write those bytes
    /// again.
    fn consume(&mut self, region: &Region, size: u64) {
        self.count = self.count.wrapping_add(size);
        region
            .atomic_u64(self.at.header + CONSUMER)
            .store(self.count, Ordering::Release);
    }

    /// Before the host sleeps: sets `consumer_idle`, issues a full fence, and answers whether the
    /// guest published more meanwhile, which the host takes before it sleeps (clearing the flag
    /// again). A broken count answers true, so the host finds it.
    pub(crate) fn sleep_or_pending(&self, region: &Region) -> bool {
        let idle = region.atomic_u32(self.at.header + CONSUMER_IDLE);
        idle.store(RGFX_CONSUMER_ASLEEP, Ordering::SeqCst);
        fence(Ordering::SeqCst);
        let pending = self.has_pending(region).unwrap_or(true);
        if pending {
            idle.store(0, Ordering::SeqCst);
        }
        pending
    }

    /// Tells the guest the memory left for its GPU objects (`memory_room`): `room` bytes in whole
    /// MiB, plus 1, and 0 for no limit.
    pub(crate) fn tell_memory_room(&self, region: &Region, room: Option<u64>) {
        let told = room.map_or(0, |bytes| {
            u32::try_from(bytes >> 20).map_or(u32::MAX, |mib| mib.saturating_add(1))
        });
        region
            .atomic_u32(self.at.header + MEMORY_ROOM)
            .store(told, Ordering::Release);
    }

    /// After a take: a full fence, then whether the guest's
    /// producer waits for room (`producer_waiting` 1), the flag cleared. The guest stores the flag,
    /// fences and looks for room once more, so either its look sees the take or this sees the
    /// flag, and the caller posts the ring's `SUBMIT_ROOM` record.
    pub(crate) fn room_wanted(&self, region: &Region) -> bool {
        fence(Ordering::SeqCst);
        let waiting = region.atomic_u32(self.at.header + PRODUCER_WAITING);
        waiting.load(Ordering::SeqCst) == 1 && waiting.swap(0, Ordering::SeqCst) == 1
    }

    /// While the host works on something other than the ring's take (a walk the queue's service
    /// thread carries out), after which it takes the ring again: sets `consumer_idle` to
    /// [`RGFX_CONSUMER_WALKING`] and issues a full fence, so the guest rings its doorbell for a
    /// command buffer it publishes from then on that asks to be answered there, and the host's
    /// look at the ring after the fence finds what it published before ([`Self::awake`] clears
    /// it again). The guest rings for nothing else it publishes meanwhile: the host takes it once
    /// the walk is done.
    pub(crate) fn mark_walking(&self, region: &Region) {
        region
            .atomic_u32(self.at.header + CONSUMER_IDLE)
            .store(RGFX_CONSUMER_WALKING, Ordering::SeqCst);
        fence(Ordering::SeqCst);
    }

    /// The host woke: clears `consumer_idle`, so the guest rings no doorbell while it takes.
    pub(crate) fn awake(&self, region: &Region) {
        region
            .atomic_u32(self.at.header + CONSUMER_IDLE)
            .store(0, Ordering::SeqCst);
    }
}

/// What a completion ring's post does about its interrupt ([`rearm_or_raise`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Wake {
    /// The guest had not armed the ring: nothing.
    Unarmed,
    /// Armed, with a record the guest has not taken: the ring stays cleared and the vector is
    /// raised.
    Raise,
    /// Armed, with every record taken: the arm is one the guest made after its take, or one it
    /// makes again before it sleeps, so the ring is armed again and nothing is raised.
    Rearm,
}

/// What a post does about the interrupt, from `armed` as its clear read it and the guest's
/// `consumer` read after the clear, against `count`, the host's count with the message published.
pub(crate) fn rearm_or_raise(prev_armed: u32, consumer: u64, count: u64) -> Wake {
    if prev_armed != 1 {
        Wake::Unarmed
    } else if consumer == count {
        Wake::Rearm
    } else {
        Wake::Raise
    }
}

/// What [`Producer::post`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Posted {
    /// The message is in the ring and published. `raise` is whether the guest had armed the
    /// ring and not taken every record ([`rearm_or_raise`]): the host raises the ring's vector.
    Yes {
        /// Raise the ring's interrupt.
        raise: bool,
    },
    /// The ring has no room for it until the guest takes more: nothing was written.
    NoRoom,
    /// The guest's count is out of reach of the host's: nothing was written.
    Broken(Broken),
}

/// Whether a guest's count of `taken` bytes has reached `count`, a count of the host's.
pub(crate) fn reached(taken: u64, count: u64) -> bool {
    taken.wrapping_sub(count).cast_signed() >= 0
}

/// The host's end of a completion ring: it writes what the guest reads.
#[derive(Debug)]
pub(crate) struct Producer {
    /// The ring.
    at: RingAt,
    /// The host's count: what it has published.
    count: u64,
    /// Where the ring is a quiet queue's, its `CB_SCHEDULED`s' state (the module doc).
    quiet: Option<Quiet>,
    /// Tests: what the guest does between a post's publish and its clear of `armed`.
    #[cfg(test)]
    between: Option<Between>,
}

/// A quiet queue's `CB_SCHEDULED`s (the module doc): its buffers' records go in its commit order
/// (`reims-vgpu`'s `Line::post_through`, held by its
/// `a_doorbell_answer_behind_an_order_posts_each_record_once_in_order`), which is the order of
/// their submission seqnos where the guest's seqnos rise. One that does not rise is posted after
/// a greater one: `posted` keeps the greatest, and the buffer's want, kept no longer, raises.
#[derive(Debug, Default)]
struct Quiet {
    /// The greatest seqno of a `CB_SCHEDULED` posted, 0 before the first.
    posted: u64,
    /// The seqnos past `posted` of the buffers begun ([`Producer::begun`]) whose `CB_COMPLETE` is
    /// not yet posted: one for each buffer the host holds, which a want may name ahead of its
    /// record, at most [`Producer::begun_most`] of them.
    begun: BTreeSet<u64>,
    /// Those of `begun` whose `CB_SCHEDULED` is wanted.
    wanted: BTreeSet<u64>,
    /// The greatest seqno let go of from `begun` past its bound, wanted or not: a `CB_SCHEDULED`
    /// at or below it raises as a wanted one does (the module doc). `None` before the first.
    let_go: Option<u64>,
    /// The seqnos of the last [`LOUD_KEPT`] wanted records posted, which raised as they were
    /// posted: a want of one again (told at a buffer's doorbell and again at its take) raises
    /// nothing more. A want of a record posted before them raises as for a quiet one.
    loud: BTreeSet<u64>,
}

/// How many wanted records' seqnos a quiet queue's ring keeps once posted ([`Quiet::loud`]).
const LOUD_KEPT: usize = 64;

impl Quiet {
    /// Forgets the buffers at or below `posted`, whose `CB_SCHEDULED` came: every one of them
    /// where `posted` is the greatest seqno.
    fn forget_posted(&mut self) {
        match self.posted.checked_add(1) {
            Some(next) => {
                self.begun = self.begun.split_off(&next);
                self.wanted = self.wanted.split_off(&next);
            }
            None => {
                self.begun.clear();
                self.wanted.clear();
            }
        }
    }

    /// Forgets the buffer at `seqno`: its `CB_COMPLETE` came, a record of it found the ring
    /// broken, or the host refused it with nothing posted.
    fn forget(&mut self, seqno: u64) {
        self.begun.remove(&seqno);
        self.wanted.remove(&seqno);
    }

    /// Whether a `CB_SCHEDULED` of `seqno` raises as a wanted one: its buffer's want is kept, or
    /// the buffer was let go of past the bound, at or below `let_go`.
    fn raises(&self, seqno: u64) -> bool {
        self.wanted.contains(&seqno) || self.let_go.is_some_and(|let_go| seqno <= let_go)
    }
}

/// The submission seqno of `message` where it is of type `r#type`.
fn seqno_of(message: &[u8], r#type: u32) -> Option<u64> {
    RgfxMsgHeader::read_from_prefix(message)
        .ok()
        .filter(|(header, _)| header.r#type == r#type)
        .map(|(header, _)| header.seqno)
}

/// Tests: a guest's steps between a post's publish and its clear, given the region and the
/// host's count.
#[cfg(test)]
struct Between(BetweenSteps);

/// Tests: what [`Between`] runs.
#[cfg(test)]
type BetweenSteps = Box<dyn FnMut(&Region, u64) + Send>;

#[cfg(test)]
impl std::fmt::Debug for Between {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Between")
    }
}

impl Producer {
    /// The producer of a ring at `at`, nothing published yet.
    pub(crate) fn new(at: RingAt) -> Producer {
        Producer {
            at,
            count: 0,
            quiet: None,
            #[cfg(test)]
            between: None,
        }
    }

    /// Tests: runs `between` in each post from now on, after the publish and before the clear.
    #[cfg(test)]
    pub(crate) fn set_between(&mut self, between: impl FnMut(&Region, u64) + Send + 'static) {
        self.between = Some(Between(Box::new(between)));
    }

    /// Makes the ring a quiet queue's (the module doc), nothing wanted and nothing posted.
    pub(crate) fn set_quiet(&mut self) {
        self.quiet = Some(Quiet::default());
    }

    /// The queue's command buffer at submission `seqno` is begun: taken off its submission ring,
    /// or offered to the host at a doorbell, before anything of it is handed over, so a want of
    /// its `CB_SCHEDULED` is kept until the record is posted (the module doc). Past
    /// [`Self::begun_most`] buffers begun, the lowest seqno is let go of, its want with it, and
    /// its record raises as a wanted one. Nothing where its seqno is not past the last record
    /// posted, or on a ring that is not a quiet queue's.
    pub(crate) fn begun(&mut self, seqno: u64) {
        let most = self.begun_most();
        if let Some(quiet) = &mut self.quiet
            && seqno > quiet.posted
        {
            quiet.begun.insert(seqno);
            if quiet.begun.len() > most
                && let Some(lowest) = quiet.begun.pop_first()
            {
                quiet.wanted.remove(&lowest);
                quiet.let_go = quiet.let_go.max(Some(lowest));
            }
        }
    }

    /// The most buffers a quiet queue's ring keeps begun: as many `CB_SCHEDULED` records as the
    /// completion ring holds (the module doc).
    fn begun_most(&self) -> usize {
        let most = self.at.data_size / size_of::<RgfxCbScheduled>() as u64;
        usize::try_from(most).unwrap_or(usize::MAX)
    }

    /// The queue's command buffer at submission `seqno`, begun, is refused by the host with
    /// nothing posted: it is forgotten, its want with it, and a want of it raises at once from
    /// then on. Nothing on a ring that is not a quiet queue's.
    pub(crate) fn forget(&mut self, seqno: u64) {
        if let Some(quiet) = &mut self.quiet {
            quiet.forget(seqno);
        }
    }

    /// The `CB_SCHEDULED` of the buffer at submission `seqno` is wanted (the module doc): for a
    /// buffer begun and not yet posted, the record raises once posted, and false. Else true where
    /// the guest had armed the ring and not taken every record, the arm cleared (the host raises
    /// the ring's vector, as for a post), and the ring armed again where it had taken them
    /// ([`rearm_or_raise`]): for a record posted already, unless it was wanted already and raised
    /// as it was posted ([`Quiet::loud`]), and for a seqno that names no buffer the host holds.
    /// False on a ring that is not a quiet queue's.
    pub(crate) fn want(&mut self, region: &Region, seqno: u64) -> bool {
        let Some(quiet) = &mut self.quiet else {
            return false;
        };
        if quiet.begun.contains(&seqno) {
            quiet.wanted.insert(seqno);
            return false;
        }
        if quiet.loud.contains(&seqno) {
            return false;
        }
        self.wake(region) == Wake::Raise
    }

    /// Tests: on a quiet queue's ring, how many buffers begun it keeps, and how many of them are
    /// wanted ([`Quiet`]).
    #[cfg(test)]
    pub(crate) fn quiet_kept(&self) -> Option<(usize, usize)> {
        (self.quiet.as_ref()).map(|quiet| (quiet.begun.len(), quiet.wanted.len()))
    }

    /// The host's count: the bytes it has published.
    pub(crate) fn produced(&self) -> u64 {
        self.count
    }

    /// Restores the host's published byte count from a checkpoint (BAR2 already holds header).
    pub(crate) fn set_count(&mut self, count: u64) {
        self.count = count;
    }

    /// Back to a ring nothing has passed through ([`RingAt::initialize`]), `consumer_idle` 0.
    pub(crate) fn reset(&mut self, region: &Region) {
        self.count = 0;
        self.at.initialize(region, false);
    }

    /// Whether [`Self::post`] of a message of `len` bytes would find room now, a pad to the
    /// ring's end included: false too where the guest's count is out of reach. The guest only
    /// makes more room, so a post that follows with no other post between finds it.
    pub(crate) fn has_room(&self, region: &Region, len: usize) -> bool {
        let guest = region
            .atomic_u64(self.at.header + CONSUMER)
            .load(Ordering::Acquire);
        let used = self.count.wrapping_sub(guest);
        let Some(free) = self.at.data_size.checked_sub(used) else {
            return false;
        };
        let len = len as u64;
        let left = self.at.left_to_end(self.count);
        let pad = if left < len { left } else { 0 };
        pad + len <= free
    }

    /// The messages the guest has not taken, by `type`, the most numerous first: what fills a
    /// ring with no room, for the log. The headers are read where they lie, in memory the guest
    /// may write, so the walk ends at the first that is no message's.
    pub(crate) fn untaken_types(&self, region: &Region) -> Vec<(u32, u32)> {
        let mut at = self.at.taken(region);
        let mut types: Vec<(u32, u32)> = Vec::new();
        while self.count.wrapping_sub(at) <= self.at.data_size && at != self.count {
            let Some(start) = region.read_array::<8>(self.at.data_at(at)) else {
                break;
            };
            let r#type = u32::from_le_bytes([start[0], start[1], start[2], start[3]]);
            let size = u64::from(u32::from_le_bytes([start[4], start[5], start[6], start[7]]));
            if size < 8 || !size.is_multiple_of(8) || size > self.at.left_to_end(at) {
                break;
            }
            if r#type != RGFX_MSG_PAD {
                match types.iter_mut().find(|(of, _)| *of == r#type) {
                    Some((_, count)) => *count += 1,
                    None => types.push((r#type, 1)),
                }
            }
            at = at.wrapping_add(size);
        }
        types.sort_by_key(|&(of, count)| (std::cmp::Reverse(count), of));
        types
    }

    /// Writes `message` (its header first, its `size` its length, a multiple of 8, at least 16
    /// and at most the ring) and publishes it: first a pad to the ring's end where the bytes left
    /// there are fewer than the message. Then a full fence, `armed` read and cleared, and where it
    /// read 1, `consumer` read and the ring armed again where the guest took every record
    /// ([`rearm_or_raise`], [`Posted::Yes`]).
    /// On a quiet queue's ring, a `CB_SCHEDULED` no one wants is posted quiet (the module doc).
    pub(crate) fn post(&mut self, region: &Region, message: &[u8]) -> Posted {
        let scheduled = self
            .quiet
            .as_ref()
            .and(seqno_of(message, RGFX_EVT_CB_SCHEDULED));
        let quiet_post = match (&self.quiet, scheduled) {
            (Some(quiet), Some(seqno)) => !quiet.raises(seqno),
            _ => false,
        };
        let posted = self.post_as(region, message, quiet_post);
        let Some(quiet) = &mut self.quiet else {
            return posted;
        };
        match posted {
            Posted::Yes { .. } => {
                if let Some(seqno) = scheduled {
                    quiet.posted = quiet.posted.max(seqno);
                    quiet.forget_posted();
                    if !quiet_post {
                        quiet.loud.insert(seqno);
                        if quiet.loud.len() > LOUD_KEPT {
                            quiet.loud.pop_first();
                        }
                    }
                } else if let Some(seqno) = seqno_of(message, RGFX_EVT_CB_COMPLETE) {
                    quiet.forget(seqno);
                }
            }
            // The record is dropped (the device's `Post::Dropped`): its buffer is forgotten,
            // its want with it.
            Posted::Broken(_) => {
                let completed = || seqno_of(message, RGFX_EVT_CB_COMPLETE);
                if let Some(seqno) = scheduled.or_else(completed) {
                    quiet.forget(seqno);
                }
            }
            Posted::NoRoom => {}
        }
        posted
    }

    /// [`Self::post`], a quiet record where `quiet`: where the ring's `raise_all` reads 0 after the
    /// publish and a full fence, `armed` is left as it is and nothing is raised.
    fn post_as(&mut self, region: &Region, message: &[u8], quiet: bool) -> Posted {
        let len = message.len() as u64;
        debug_assert!(len.is_multiple_of(8) && len >= HEADER_SIZE && len <= self.at.data_size);
        let guest = region
            .atomic_u64(self.at.header + CONSUMER)
            .load(Ordering::Acquire);
        let used = self.count.wrapping_sub(guest);
        if used > self.at.data_size {
            return Posted::Broken(Broken::Count {
                guest,
                host: self.count,
            });
        }
        let free = self.at.data_size - used;
        let left = self.at.left_to_end(self.count);
        let pad = if left < len { left } else { 0 };
        if pad + len > free {
            return Posted::NoRoom;
        }
        if pad > 0 {
            let mut header = [0u8; 8];
            header[0..4].copy_from_slice(&RGFX_MSG_PAD.to_le_bytes());
            // The bytes left are below the ring's size, a u32.
            header[4..8].copy_from_slice(&(pad as u32).to_le_bytes());
            region.write(self.at.data_at(self.count), &header);
            self.count = self.count.wrapping_add(pad);
        }
        region.write(self.at.data_at(self.count), message);
        self.count = self.count.wrapping_add(len);
        // A command buffer that finished: its seqno is the queue's last completed, before its
        // record is published (`RgfxRingHeader::completed_seqno`).
        if let Ok(done) = RgfxCbComplete::read_from_bytes(message)
            && done.header.r#type == RGFX_EVT_CB_COMPLETE
            && done.status == RGFX_CB_OK
        {
            region
                .atomic_u64(self.at.header + COMPLETED_SEQNO)
                .fetch_max(done.header.seqno, Ordering::Release);
        }
        region
            .atomic_u64(self.at.header + PRODUCER)
            .store(self.count, Ordering::Release);
        #[cfg(test)]
        if let Some(between) = &mut self.between {
            (between.0)(region, self.count);
        }
        fence(Ordering::SeqCst);
        if quiet
            && region
                .atomic_u32(self.at.header + RAISE_ALL)
                .load(Ordering::SeqCst)
                == 0
        {
            return Posted::Yes { raise: false };
        }
        Posted::Yes {
            raise: self.wake(region) == Wake::Raise,
        }
    }

    /// `armed` read and cleared, and where it read 1, `consumer` read and the ring armed again
    /// where the guest took every record published ([`rearm_or_raise`]).
    fn wake(&self, region: &Region) -> Wake {
        let armed = region.atomic_u32(self.at.header + ARMED);
        let prev = armed.swap(0, Ordering::SeqCst);
        let wake = if prev == 1 {
            let consumer = region
                .atomic_u64(self.at.header + CONSUMER)
                .load(Ordering::SeqCst);
            rearm_or_raise(prev, consumer, self.count)
        } else {
            Wake::Unarmed
        };
        if wake == Wake::Rearm {
            armed.store(1, Ordering::SeqCst);
        }
        wake
    }
}

/// A message's bytes: `record` (whose first 16 bytes are its header, its `type` and `seqno` set)
/// with its `size` set to its length.
pub(crate) fn sized<T: IntoBytes + zerocopy::Immutable>(record: &T) -> Vec<u8> {
    let mut bytes = record.as_bytes().to_vec();
    set_size(&mut bytes);
    bytes
}

/// Sets the `size` of the message `bytes` holds to its length, which is a multiple of 8.
pub(crate) fn set_size(bytes: &mut [u8]) {
    let size = u32::try_from(bytes.len()).unwrap_or(u32::MAX);
    if let Some(field) = bytes.get_mut(4..8) {
        field.copy_from_slice(&size.to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::{RgfxComplete, RgfxMsgHeader};

    const AT: RingAt = RingAt {
        header: 0,
        data_size: 256,
    };

    /// A guest writing messages into a submission ring at `AT`.
    struct Guest {
        count: u64,
    }

    impl Guest {
        fn write(&mut self, region: &Region, bytes: &[u8]) {
            let left = AT.left_to_end(self.count);
            if left < bytes.len() as u64 {
                let mut pad = [0u8; 8];
                pad[4..8].copy_from_slice(&(left as u32).to_le_bytes());
                region.write(AT.data_at(self.count), &pad);
                self.count += left;
            }
            region.write(AT.data_at(self.count), bytes);
            self.count += bytes.len() as u64;
            region
                .atomic_u64(PRODUCER)
                .store(self.count, Ordering::Release);
        }
    }

    fn message(r#type: u32, seqno: u64, len: usize) -> Vec<u8> {
        let mut bytes = vec![0xab; len];
        bytes[..16].copy_from_slice(RgfxMsgHeader::of(r#type, len, seqno).as_bytes());
        bytes
    }

    /// The size the host goes by is the one it checked: while a guest rewrites a published
    /// message's size, each look at the ring answers the size it published or refuses the message,
    /// never a size past the ring's bytes.
    #[test]
    fn a_size_rewritten_on_the_ring_is_never_taken_unchecked() {
        use std::sync::atomic::AtomicBool;

        /// The message's size, and what the guest rewrites it to.
        const SIZE: u32 = 32;
        const PAST: u32 = 0x10000;
        let region = Region::new(4096).unwrap();
        let mut consumer = Consumer::new(AT);
        consumer.reset(&region);
        Guest { count: 0 }.write(&region, &message(7, 1, SIZE as usize));
        let word = |size: u32| (u64::from(size) << 32) | 7;
        let done = AtomicBool::new(false);
        let (mut whole, mut refused) = (0u32, 0u32);
        std::thread::scope(|threads| {
            threads.spawn(|| {
                let first = region.atomic_u64(AT.data_at(0));
                while !done.load(Ordering::Relaxed) {
                    first.store(word(PAST), Ordering::Relaxed);
                    first.store(word(SIZE), Ordering::Relaxed);
                }
            });
            let mut out = [0u8; SIZE as usize];
            let mut unchecked = None;
            for _ in 0..1_000_000 {
                match consumer.peek_into(&region, &mut out) {
                    Ok(Some(header)) if header.size == SIZE => whole += 1,
                    Err(Broken::Size { .. }) => refused += 1,
                    other => unchecked = Some(format!("{other:?}")),
                }
            }
            // Before the assertion, which would leave the scope waiting for the guest's thread.
            done.store(true, Ordering::Relaxed);
            assert_eq!(unchecked, None);
        });
        assert_eq!(whole + refused, 1_000_000);
    }

    /// Messages come out in order, the pads before the ring's end skipped, and the host's count
    /// reaches the header
    #[test]
    fn a_consumer_takes_messages_in_order_across_the_end() {
        let region = Region::new(4096).unwrap();
        let mut consumer = Consumer::new(AT);
        consumer.reset(&region);
        let mut guest = Guest { count: 0 };
        for seqno in 1..=40u64 {
            let len = 16 + 8 * (seqno as usize % 5);
            guest.write(&region, &message(7, seqno, len));
            let got = consumer.next(&region).unwrap().unwrap();
            assert_eq!(got.header.seqno, seqno);
            assert_eq!(got.bytes.len(), len);
            assert_eq!(consumer.next(&region).unwrap(), None);
            assert_eq!(
                region.atomic_u64(CONSUMER).load(Ordering::Acquire),
                guest.count
            );
        }
    }

    /// A take's room check answers whether the guest's producer waits for room, once: it clears
    /// the flag, so the next take's check is false until the guest sets it again; and a reset
    /// clears it.
    #[test]
    fn a_take_s_room_check_answers_a_waiting_producer_once() {
        let region = Region::new(4096).unwrap();
        let mut consumer = Consumer::new(AT);
        consumer.reset(&region);
        let waiting = region.atomic_u32(PRODUCER_WAITING);
        let mut guest = Guest { count: 0 };
        guest.write(&region, &message(7, 1, 16));
        consumer.next(&region).unwrap().unwrap();
        assert!(!consumer.room_wanted(&region), "no producer waits");
        waiting.store(1, Ordering::SeqCst);
        guest.write(&region, &message(7, 2, 16));
        consumer.next(&region).unwrap().unwrap();
        assert!(consumer.room_wanted(&region), "the waiting producer");
        assert_eq!(waiting.load(Ordering::SeqCst), 0, "the flag cleared");
        assert!(!consumer.room_wanted(&region), "answered once");
        waiting.store(1, Ordering::SeqCst);
        consumer.reset(&region);
        assert_eq!(waiting.load(Ordering::SeqCst), 0, "a reset clears it");
    }

    /// A walk reads what the guest published past the host's count, across the end and its pad,
    /// taking nothing: from where it is asked, at most as many as asked, and up to a message the
    /// protocol refuses.
    #[test]
    fn a_walk_reads_the_published_messages_without_taking_them() {
        let region = Region::new(4096).unwrap();
        let mut consumer = Consumer::new(AT);
        consumer.reset(&region);
        let mut guest = Guest { count: 0 };
        let mut field = |seqno: u64, len: usize| {
            let mut bytes = message(0x200 + seqno as u32, seqno, len);
            if len >= 24 {
                bytes[16..24].copy_from_slice(&(seqno * 10).to_le_bytes());
            }
            guest.write(&region, &bytes);
            guest.count
        };
        let first = field(1, 200);
        let short = field(2, 16);
        consumer.next(&region).unwrap().unwrap();
        // Past the end: a 40-byte pad, then the message at the ring's start.
        let wrapped = field(3, 48);
        assert_eq!(wrapped, 256 + 48);
        let mut seen = Vec::new();
        let walked = consumer.walk_published(&region, 0, usize::MAX, |through, r#type, f| {
            seen.push((through, r#type, f));
        });
        assert_eq!(walked, Walked::All(wrapped));
        assert_eq!(
            seen,
            [(short, 0x202, None), (wrapped, 0x203, Some(30))],
            "from the host's count, the pad skipped"
        );
        assert_eq!(consumer.consumed(), first, "nothing taken");
        seen.clear();
        let walked = consumer.walk_published(&region, short, 1, |through, r#type, f| {
            seen.push((through, r#type, f));
        });
        assert_eq!(walked, Walked::All(wrapped));
        assert_eq!(seen, [(wrapped, 0x203, Some(30))]);
        assert_eq!(
            consumer.walk_published(&region, first, 1, |_, _, _| {}),
            Walked::Most(short)
        );
        // A size the protocol refuses ends the walk there.
        let mut bad = message(0x204, 4, 24);
        bad[4..8].copy_from_slice(&20u32.to_le_bytes());
        region.write(AT.data_at(wrapped), &bad);
        region
            .atomic_u64(PRODUCER)
            .store(wrapped + 24, Ordering::Release);
        assert_eq!(
            consumer.walk_published(&region, wrapped, usize::MAX, |_, _, _| {}),
            Walked::Broken(wrapped)
        );
    }

    /// The highest seqno published and not yet taken is read of the messages of the types asked
    /// for alone, past the end's pad, taking nothing; none where none of them is published.
    #[test]
    fn the_highest_published_seqno_is_read_of_the_types_asked_for() {
        let region = Region::new(4096).unwrap();
        let mut consumer = Consumer::new(AT);
        consumer.reset(&region);
        let mut guest = Guest { count: 0 };
        guest.write(&region, &message(0x201, 1, 200));
        guest.write(&region, &message(0x202, 2, 16));
        guest.write(&region, &message(0x201, 3, 16));
        consumer.next(&region).unwrap().unwrap();
        // Past the end: a pad, then the message at the ring's start.
        guest.write(&region, &message(0x202, 4, 48));
        assert_eq!(consumer.highest_published_seqno(&region), Some(4));
        assert_eq!(
            consumer.highest_published_seqno_of(&region, |t| t == 0x201),
            Some(3),
            "the taken one not counted, the other type's past it skipped"
        );
        assert_eq!(
            consumer.highest_published_seqno_of(&region, |t| t == 0x203),
            None
        );
        assert_eq!(consumer.next(&region).unwrap().unwrap().header.seqno, 2);
        assert_eq!(consumer.next(&region).unwrap().unwrap().header.seqno, 3);
        assert_eq!(
            consumer.highest_published_seqno_of(&region, |t| t == 0x201),
            None,
            "all of its type taken"
        );
    }

    /// A pad of 8 bytes, the least the end can leave, is skipped
    #[test]
    fn an_eight_byte_pad_is_taken() {
        let region = Region::new(4096).unwrap();
        let mut consumer = Consumer::new(AT);
        consumer.reset(&region);
        let mut guest = Guest { count: 0 };
        guest.write(&region, &message(1, 1, 248));
        assert_eq!(consumer.next(&region).unwrap().unwrap().header.seqno, 1);
        guest.write(&region, &message(1, 2, 16));
        assert_eq!(guest.count, 248 + 8 + 16);
        assert_eq!(consumer.next(&region).unwrap().unwrap().header.seqno, 2);
    }

    /// A count out of reach and a size the protocol refuses break the ring
    #[test]
    fn bad_counts_and_sizes_break_the_ring() {
        let region = Region::new(4096).unwrap();
        let mut consumer = Consumer::new(AT);
        consumer.reset(&region);
        region.atomic_u64(PRODUCER).store(257, Ordering::Release);
        assert!(matches!(consumer.next(&region), Err(Broken::Count { .. })));
        for size in [0u32, 12, 8, 264] {
            let mut consumer = Consumer::new(AT);
            consumer.reset(&region);
            let mut bytes = message(1, 1, 16);
            bytes[4..8].copy_from_slice(&size.to_le_bytes());
            region.write(AT.data_at(0), &bytes);
            region.atomic_u64(PRODUCER).store(16, Ordering::Release);
            assert!(
                matches!(consumer.next(&region), Err(Broken::Size { .. })),
                "size {size}"
            );
        }
    }

    /// The idle flag is set before the host sleeps, and cleared where the guest published
    /// meanwhile
    #[test]
    fn the_consumer_sleeps_only_on_an_empty_ring() {
        let region = Region::new(4096).unwrap();
        let mut consumer = Consumer::new(AT);
        consumer.reset(&region);
        assert_eq!(region.atomic_u32(CONSUMER_IDLE).load(Ordering::Acquire), 1);
        assert!(!consumer.sleep_or_pending(&region));
        assert_eq!(region.atomic_u32(CONSUMER_IDLE).load(Ordering::Acquire), 1);
        consumer.awake(&region);
        assert_eq!(region.atomic_u32(CONSUMER_IDLE).load(Ordering::Acquire), 0);
        Guest { count: 0 }.write(&region, &message(1, 1, 16));
        assert!(consumer.sleep_or_pending(&region));
        assert_eq!(region.atomic_u32(CONSUMER_IDLE).load(Ordering::Acquire), 0);
    }

    /// The memory left goes to the guest in whole MiB, plus 1: 1 for less than one, 0 for no
    /// limit, and the most a word holds past it; a ring set up anew tells none
    #[test]
    fn the_memory_left_is_told_in_mib_plus_one() {
        let region = Region::new(4096).unwrap();
        let mut consumer = Consumer::new(AT);
        let told = || region.atomic_u32(MEMORY_ROOM).load(Ordering::Acquire);
        for (room, word) in [
            (Some(0), 1),
            (Some((1 << 20) - 1), 1),
            (Some(5 << 30), 5121),
            (Some(u64::MAX), u32::MAX),
            (None, 0),
            (Some(1 << 20), 2),
        ] {
            consumer.tell_memory_room(&region, room);
            assert_eq!(told(), word, "{room:?}");
        }
        consumer.reset(&region);
        assert_eq!(told(), 0);
    }

    /// A walk marks the ring walking, not asleep, so the guest rings only for what asks to be
    /// answered at the doorbell; the take after it clears the mark
    #[test]
    fn a_walk_marks_the_ring_walking_not_asleep() {
        let region = Region::new(4096).unwrap();
        let mut consumer = Consumer::new(AT);
        consumer.reset(&region);
        consumer.awake(&region);
        consumer.mark_walking(&region);
        assert_eq!(
            region.atomic_u32(CONSUMER_IDLE).load(Ordering::Acquire),
            RGFX_CONSUMER_WALKING
        );
        consumer.awake(&region);
        assert_eq!(region.atomic_u32(CONSUMER_IDLE).load(Ordering::Acquire), 0);
        assert!(!consumer.sleep_or_pending(&region));
        assert_eq!(
            region.atomic_u32(CONSUMER_IDLE).load(Ordering::Acquire),
            RGFX_CONSUMER_ASLEEP
        );
    }

    /// The producer pads to the end, waits for room, and raises only where the guest armed the
    /// ring, clearing `armed`
    #[test]
    fn a_producer_pads_waits_for_room_and_raises_when_armed() {
        let region = Region::new(4096).unwrap();
        let mut producer = Producer::new(AT);
        producer.reset(&region);
        let complete = |seqno| {
            sized(&RgfxComplete {
                header: RgfxMsgHeader::of(crate::wire::RGFX_EVT_COMPLETE, 0, seqno),
                status: 0,
                reserved_14: 0,
            })
        };
        // 10 of 24 bytes fill 240 of 256.
        for seqno in 0..10 {
            assert_eq!(
                producer.post(&region, &complete(seqno)),
                Posted::Yes { raise: false }
            );
        }
        assert_eq!(producer.post(&region, &complete(10)), Posted::NoRoom);
        region.atomic_u64(CONSUMER).store(48, Ordering::Release);
        region.atomic_u32(ARMED).store(1, Ordering::Release);
        // 16 bytes to the end: a pad, then the message from the ring's start.
        assert_eq!(
            producer.post(&region, &complete(10)),
            Posted::Yes { raise: true }
        );
        assert_eq!(region.atomic_u32(ARMED).load(Ordering::Acquire), 0);
        assert_eq!(
            region.atomic_u64(PRODUCER).load(Ordering::Acquire),
            256 + 24
        );
        let pad = region.read(AT.data_at(240), 8).unwrap();
        assert_eq!(pad, [0, 0, 0, 0, 16, 0, 0, 0]);
        let first = region.read(AT.data_at(256), 24).unwrap();
        assert_eq!(
            RgfxComplete::read_from_bytes(&first).unwrap().header.seqno,
            10
        );
        region.atomic_u64(CONSUMER).store(1000, Ordering::Release);
        assert!(matches!(
            producer.post(&region, &complete(11)),
            Posted::Broken(_)
        ));
    }

    /// A command buffer that finished with no error moves the completed seqno, before its record
    /// is published; a failed one, any other event and an earlier seqno leave it, and a reset
    /// clears it
    #[test]
    fn a_finished_command_buffer_moves_the_completed_seqno() {
        let region = Region::new(4096).unwrap();
        let mut producer = Producer::new(AT);
        region
            .atomic_u64(COMPLETED_SEQNO)
            .store(77, Ordering::Release);
        producer.reset(&region);
        let completed = || region.atomic_u64(COMPLETED_SEQNO).load(Ordering::Acquire);
        assert_eq!(completed(), 0);
        let done = |seqno, status| {
            sized(&RgfxCbComplete {
                header: RgfxMsgHeader::of(RGFX_EVT_CB_COMPLETE, 0, seqno),
                cb_obj_id: 0x100 + seqno,
                status,
                ..Default::default()
            })
        };
        let posted = |producer: &mut Producer, bytes: &[u8]| {
            assert!(matches!(producer.post(&region, bytes), Posted::Yes { .. }));
            region.atomic_u64(CONSUMER).store(
                region.atomic_u64(PRODUCER).load(Ordering::Acquire),
                Ordering::Release,
            );
        };
        posted(&mut producer, &done(3, RGFX_CB_OK));
        assert_eq!(completed(), 3);
        posted(&mut producer, &done(5, crate::wire::RGFX_CB_PAGE_FAULT));
        assert_eq!(completed(), 3, "a failed buffer leaves it");
        posted(&mut producer, &done(2, RGFX_CB_OK));
        assert_eq!(completed(), 3, "an earlier seqno leaves it");
        let other = sized(&RgfxComplete {
            header: RgfxMsgHeader::of(crate::wire::RGFX_EVT_COMPLETE, 0, 9),
            status: 0,
            reserved_14: 0,
        });
        posted(&mut producer, &other);
        assert_eq!(completed(), 3, "another event leaves it");
        posted(&mut producer, &done(6, RGFX_CB_OK));
        assert_eq!(completed(), 6);
        producer.reset(&region);
        assert_eq!(completed(), 0);
    }

    /// What the guest has not taken is counted by type, the most numerous first, across the ring's
    /// end and its pad, and a header the guest wrote over ends the count there
    #[test]
    fn what_the_guest_has_not_taken_is_counted_by_type() {
        let region = Region::new(4096).unwrap();
        let mut producer = Producer::new(AT);
        producer.reset(&region);
        let post = |producer: &mut Producer, r#type, size: usize| {
            let mut message = sized(&RgfxMsgHeader::of(r#type, 0, 0));
            message.resize(size, 0);
            set_size(&mut message);
            assert!(matches!(
                producer.post(&region, &message),
                Posted::Yes { .. }
            ));
        };
        assert_eq!(producer.untaken_types(&region), []);
        for _ in 0..5 {
            post(&mut producer, 7, 40);
        }
        assert_eq!(producer.untaken_types(&region), [(7, 5)]);
        // The guest takes four; the next message is past a pad of 56 bytes, at the ring's start.
        region.atomic_u64(CONSUMER).store(160, Ordering::Release);
        assert_eq!(AT.taken(&region), 160);
        post(&mut producer, 9, 64);
        post(&mut producer, 3, 16);
        post(&mut producer, 9, 64);
        assert_eq!(
            producer.untaken_types(&region),
            [(9, 2), (3, 1), (7, 1)],
            "with no pad among them"
        );
        region.write(AT.data_at(256 + 64), &[0; 8]);
        assert_eq!(producer.untaken_types(&region), [(7, 1), (9, 1)]);
        region
            .atomic_u64(CONSUMER)
            .store(u64::MAX, Ordering::Release);
        assert_eq!(producer.untaken_types(&region), [], "a count out of reach");
        assert!(reached(24, 24) && reached(48, 24) && !reached(0, 24));
    }

    /// An unarmed ring raises nothing; an armed one raises while a record is not taken, and is
    /// armed again where every record is
    #[test]
    fn a_post_raises_or_arms_again_by_what_the_guest_took() {
        assert_eq!(rearm_or_raise(0, 0, 24), Wake::Unarmed);
        assert_eq!(rearm_or_raise(0, 24, 24), Wake::Unarmed);
        assert_eq!(rearm_or_raise(2, 24, 24), Wake::Unarmed, "only 1 arms");
        assert_eq!(rearm_or_raise(1, 0, 24), Wake::Raise);
        assert_eq!(rearm_or_raise(1, 16, 24), Wake::Raise);
        assert_eq!(rearm_or_raise(1, 24, 24), Wake::Rearm);
        assert_eq!(rearm_or_raise(1, u64::MAX, u64::MAX), Wake::Rearm);
    }

    /// A guest that takes the record and arms between the post's publish and its clear (a
    /// consumer already awake) keeps its arm, and nothing is raised; one that arms with the
    /// record not taken has it raised and cleared; one that only takes has nothing raised
    #[test]
    fn an_arm_after_the_take_survives_the_post() {
        let region = Region::new(4096).unwrap();
        let mut producer = Producer::new(AT);
        producer.reset(&region);
        let complete = sized(&RgfxComplete {
            header: RgfxMsgHeader::of(crate::wire::RGFX_EVT_COMPLETE, 0, 1),
            status: 0,
            reserved_14: 0,
        });
        let take = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
        let arm = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
        let (t, a) = (take.clone(), arm.clone());
        producer.set_between(move |region, count| {
            if t.load(Ordering::SeqCst) {
                region.atomic_u64(CONSUMER).store(count, Ordering::Release);
            }
            if a.load(Ordering::SeqCst) {
                region.atomic_u32(ARMED).store(1, Ordering::SeqCst);
            }
        });
        let armed = || region.atomic_u32(ARMED).load(Ordering::SeqCst);
        assert_eq!(
            producer.post(&region, &complete),
            Posted::Yes { raise: false }
        );
        assert_eq!(armed(), 1, "the arm made after the take stands");
        take.store(false, Ordering::SeqCst);
        assert_eq!(
            producer.post(&region, &complete),
            Posted::Yes { raise: true }
        );
        assert_eq!(armed(), 0);
        take.store(true, Ordering::SeqCst);
        arm.store(false, Ordering::SeqCst);
        assert_eq!(
            producer.post(&region, &complete),
            Posted::Yes { raise: false }
        );
        assert_eq!(armed(), 0);
    }

    /// A quiet queue's `CB_SCHEDULED` no one wants leaves the guest's arm as it is and raises
    /// nothing, so the next record that raises does, the quiet one not taken; one wanted before
    /// its post, its buffer begun, raises as any record; a want after the post raises then,
    /// posting nothing; and with `raise_all` nonzero every record raises. Other records, and every
    /// record of a ring that is not quiet, raise as before
    #[test]
    fn a_quiet_queue_s_scheduled_record_raises_only_where_wanted() {
        let region = Region::new(4096).unwrap();
        let mut producer = Producer::new(AT);
        producer.reset(&region);
        let scheduled = |seqno| {
            sized(&crate::wire::RgfxCbScheduled {
                header: RgfxMsgHeader::of(RGFX_EVT_CB_SCHEDULED, 0, seqno),
                cb_obj_id: 0x10 + seqno,
            })
        };
        let armed = || region.atomic_u32(ARMED).load(Ordering::SeqCst);
        let arm = || region.atomic_u32(ARMED).store(1, Ordering::SeqCst);
        arm();
        assert_eq!(
            producer.post(&region, &scheduled(1)),
            Posted::Yes { raise: true },
            "not a quiet queue's ring"
        );
        producer.set_quiet();
        arm();
        assert_eq!(
            producer.post(&region, &scheduled(2)),
            Posted::Yes { raise: false }
        );
        assert_eq!(armed(), 1, "the arm stands for the next record");
        assert!(producer.want(&region, 2), "a want after the post raises");
        assert_eq!(armed(), 0);
        producer.begun(4);
        assert!(!producer.want(&region, 4));
        arm();
        assert_eq!(
            producer.post(&region, &scheduled(3)),
            Posted::Yes { raise: false }
        );
        assert_eq!(
            producer.post(&region, &scheduled(4)),
            Posted::Yes { raise: true },
            "wanted before its post"
        );
        arm();
        assert!(
            !producer.want(&region, 4),
            "a want again of a record that raised"
        );
        assert_eq!(armed(), 1);
        arm();
        region.atomic_u32(RAISE_ALL).store(1, Ordering::SeqCst);
        assert_eq!(
            producer.post(&region, &scheduled(5)),
            Posted::Yes { raise: true },
            "raise_all"
        );
        region.atomic_u32(RAISE_ALL).store(0, Ordering::SeqCst);
        arm();
        let complete = sized(&RgfxCbComplete {
            header: RgfxMsgHeader::of(RGFX_EVT_CB_COMPLETE, 0, 5),
            ..Default::default()
        });
        assert_eq!(
            producer.post(&region, &complete),
            Posted::Yes { raise: true },
            "a completion raises"
        );
    }

    /// A quiet queue's ring keeps a want ahead of its record only for a buffer begun whose
    /// records are not yet posted: asks of thousands of seqnos past every one posted that no
    /// buffer begun holds keep nothing, the first raising at once where the guest armed the ring
    /// and has a record untaken; a buffer's `CB_COMPLETE` forgets it, and its `CB_SCHEDULED`
    /// every buffer at or below it
    #[test]
    fn a_quiet_ring_keeps_wants_only_of_the_buffers_it_holds() {
        let region = Region::new(4096).unwrap();
        let mut producer = Producer::new(AT);
        producer.reset(&region);
        producer.set_quiet();
        let scheduled = |seqno| {
            sized(&crate::wire::RgfxCbScheduled {
                header: RgfxMsgHeader::of(RGFX_EVT_CB_SCHEDULED, 0, seqno),
                cb_obj_id: 0x10,
            })
        };
        let complete = |seqno| {
            sized(&RgfxCbComplete {
                header: RgfxMsgHeader::of(RGFX_EVT_CB_COMPLETE, 0, seqno),
                ..Default::default()
            })
        };
        let arm = || region.atomic_u32(ARMED).store(1, Ordering::SeqCst);
        let take_all = |producer: &Producer| {
            (region.atomic_u64(AT.header + CONSUMER)).store(producer.produced(), Ordering::SeqCst)
        };

        arm();
        assert_eq!(
            producer.post(&region, &scheduled(1)),
            Posted::Yes { raise: false }
        );
        assert!(
            producer.want(&region, 2),
            "a want of a seqno no buffer begun holds raises at once"
        );
        for seqno in 3..10_003 {
            assert!(!producer.want(&region, seqno), "the arm is spent");
        }
        assert_eq!(
            producer.quiet_kept(),
            Some((0, 0)),
            "asks that name nothing"
        );

        producer.begun(20);
        producer.begun(21);
        assert!(!producer.want(&region, 20));
        assert!(!producer.want(&region, 21));
        assert_eq!(producer.quiet_kept(), Some((2, 2)));
        take_all(&producer);
        arm();
        assert_eq!(
            producer.post(&region, &complete(21)),
            Posted::Yes { raise: true }
        );
        assert_eq!(producer.quiet_kept(), Some((1, 1)), "21 completed");
        take_all(&producer);
        arm();
        assert_eq!(
            producer.post(&region, &scheduled(20)),
            Posted::Yes { raise: true },
            "wanted"
        );
        assert_eq!(producer.quiet_kept(), Some((0, 0)), "20 posted");
    }

    /// A quiet queue's `CB_SCHEDULED` of seqno `u64::MAX`, the greatest a guest's message can
    /// name, posts with no overflow, forgetting every buffer begun; none is begun past it, and a
    /// want of any seqno then raises at once
    #[test]
    fn a_quiet_ring_posts_a_scheduled_record_of_the_greatest_seqno() {
        let region = Region::new(4096).unwrap();
        let mut producer = Producer::new(AT);
        producer.reset(&region);
        producer.set_quiet();
        let scheduled = |seqno| {
            sized(&crate::wire::RgfxCbScheduled {
                header: RgfxMsgHeader::of(RGFX_EVT_CB_SCHEDULED, 0, seqno),
                cb_obj_id: 0x10,
            })
        };
        producer.begun(30);
        assert!(!producer.want(&region, 30));
        region.atomic_u32(ARMED).store(1, Ordering::SeqCst);
        assert_eq!(
            producer.post(&region, &scheduled(u64::MAX)),
            Posted::Yes { raise: false }
        );
        assert_eq!(
            producer.quiet_kept(),
            Some((0, 0)),
            "every buffer forgotten"
        );
        producer.begun(u64::MAX);
        assert_eq!(producer.quiet_kept(), Some((0, 0)), "none past u64::MAX");
        assert!(
            producer.want(&region, 31),
            "a want of a seqno below the last posted raises at once"
        );
    }

    /// A quiet queue's ring keeps at most as many buffers begun as its ring holds `CB_SCHEDULED`
    /// records, whatever a seeded walk begins, wants, posts, refuses, drops on a broken ring or
    /// leaves with no record (the guest's seqnos rising, as its ring's do, and its wants of any
    /// seqno): a want kept ahead of its record raises at the record's post, the buffer let go of
    /// past the bound or not; a want of a buffer not begun raises at once; and only a want of a
    /// buffer begun or of a record that raised raises nothing
    #[test]
    fn a_quiet_ring_keeps_at_most_its_bound_and_loses_no_wake() {
        /// SplitMix64.
        struct Rng(u64);
        impl Rng {
            fn next(&mut self) -> u64 {
                self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = self.0;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                z ^ (z >> 31)
            }
            fn below(&mut self, n: u64) -> u64 {
                self.next() % n
            }
        }
        let scheduled = |seqno| {
            sized(&RgfxCbScheduled {
                header: RgfxMsgHeader::of(RGFX_EVT_CB_SCHEDULED, 0, seqno),
                cb_obj_id: 0x10,
            })
        };
        let complete = |seqno| {
            sized(&RgfxCbComplete {
                header: RgfxMsgHeader::of(RGFX_EVT_CB_COMPLETE, 0, seqno),
                ..Default::default()
            })
        };
        let most = (AT.data_size / size_of::<RgfxCbScheduled>() as u64) as usize;
        for seed in 0..16 {
            let mut rng = Rng(seed);
            let region = Region::new(4096).unwrap();
            let mut producer = Producer::new(AT);
            producer.reset(&region);
            producer.set_quiet();
            let consumer = region.atomic_u64(AT.header + CONSUMER);
            let arm = || region.atomic_u32(ARMED).store(1, Ordering::SeqCst);
            // The guest takes every record but the last, so an armed ring raises.
            let post = |producer: &mut Producer, message: &[u8]| {
                let posted = producer.post(&region, message);
                let last = producer.produced() - message.len() as u64;
                consumer.store(last, Ordering::SeqCst);
                posted
            };
            assert_eq!(
                post(&mut producer, &complete(0)),
                Posted::Yes { raise: false }
            );
            // The buffers begun whose records the walk may still post, the wants kept ahead of
            // their records, and the records that raised.
            let mut pending = BTreeSet::new();
            let mut owed = BTreeSet::new();
            let mut raised = BTreeSet::new();
            let mut next = 1_u64;
            let mut last = 0_u64;
            for step in 0..4000 {
                let what = format!("seed {seed}, step {step}");
                match rng.below(8) {
                    0 | 1 => {
                        producer.begun(next);
                        pending.insert(next);
                        next += 1 + rng.below(3);
                    }
                    2 | 3 => {
                        let seqno = match rng.below(4) {
                            0 if !pending.is_empty() => {
                                let at = rng.below(pending.len() as u64) as usize;
                                *pending.iter().nth(at).unwrap()
                            }
                            0 | 1 => next.saturating_sub(rng.below(2 * most as u64 + 2)),
                            2 => rng.next(),
                            _ => [0, u64::MAX][rng.below(2) as usize],
                        };
                        arm();
                        if !producer.want(&region, seqno) {
                            assert!(
                                pending.contains(&seqno) || raised.contains(&seqno),
                                "{what}: a want of {seqno}, neither begun nor raised, raised \
                                 nothing"
                            );
                            if pending.contains(&seqno) {
                                owed.insert(seqno);
                            }
                        }
                    }
                    4 => {
                        // The next record in the guest's order, the buffers before it left
                        // with none, as a refusal that posts nothing leaves them.
                        let Some(&seqno) = pending.iter().nth(rng.below(3) as usize) else {
                            continue;
                        };
                        arm();
                        let posted = post(&mut producer, &scheduled(seqno));
                        if owed.contains(&seqno) {
                            assert_eq!(
                                posted,
                                Posted::Yes { raise: true },
                                "{what}: {seqno}'s record, wanted ahead of it, raised nothing"
                            );
                        }
                        if posted == (Posted::Yes { raise: true }) {
                            raised.insert(seqno);
                        }
                        last = last.max(seqno);
                        pending = pending.split_off(&(seqno + 1));
                        owed = owed.split_off(&(seqno + 1));
                    }
                    5 => {
                        let Some(&seqno) = pending.iter().nth(rng.below(4) as usize) else {
                            continue;
                        };
                        arm();
                        assert_eq!(
                            post(&mut producer, &complete(seqno)),
                            Posted::Yes { raise: true },
                            "{what}: a completion raises"
                        );
                        pending.remove(&seqno);
                        owed.remove(&seqno);
                    }
                    6 => {
                        let Some(&seqno) = pending.iter().nth(rng.below(4) as usize) else {
                            continue;
                        };
                        producer.forget(seqno);
                        pending.remove(&seqno);
                        owed.remove(&seqno);
                    }
                    _ => {
                        let Some(&seqno) = pending.iter().nth(rng.below(4) as usize) else {
                            continue;
                        };
                        let taken = consumer.load(Ordering::SeqCst);
                        let broken = producer.produced().wrapping_sub(AT.data_size + 8);
                        consumer.store(broken, Ordering::SeqCst);
                        let message = if rng.below(2) == 0 {
                            scheduled(seqno)
                        } else {
                            complete(seqno)
                        };
                        assert!(
                            matches!(producer.post(&region, &message), Posted::Broken(_)),
                            "{what}"
                        );
                        consumer.store(taken, Ordering::SeqCst);
                        pending.remove(&seqno);
                        owed.remove(&seqno);
                    }
                }
                let (begun, wanted) = producer.quiet_kept().unwrap();
                assert!(
                    begun <= most && wanted <= begun,
                    "{what}: {begun} begun, {wanted} wanted, past the ring's {most} records"
                );
            }
            assert!(last > 0, "seed {seed}: no record posted");
        }
    }
}

#[cfg(test)]
mod interleavings;

#[cfg(test)]
mod wakeups;
