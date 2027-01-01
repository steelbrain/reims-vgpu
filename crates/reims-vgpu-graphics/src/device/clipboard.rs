//! Each direction has a staging area in BAR 2. Ring 0 carries only notifications and
//! acknowledgements. The host worker retains a link from READY and owns reassembly.
//! Clipboard bytes never appear in diagnostics.

use std::sync::Weak;
use std::sync::atomic::Ordering;

use zerocopy::FromBytes;

use super::{Post, Shared, event_header};
use crate::ring::{Message, sized};
use crate::wire::*;

/// Which focus period and host copy a guest update belongs to.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Stamp {
    /// Changed when sharing starts or restarts.
    pub session: u64,
    /// A newer host copy supersedes all guest copies that echo an older value.
    pub set_epoch: u64,
}

/// A command taken from the control ring. The bytes of a PUSH are already private to the host.
pub enum Guest {
    /// A new or resumed guest client awaits ACTIVE.
    Ready,
    /// No client. Discard unfinished transfers.
    Closed,
    /// The guest consumed a SET chunk, and published the item if it was the last chunk.
    Ack {
        /// The SET's stamp.
        stamp: Stamp,
        /// The SET's identifier.
        transfer: u64,
        /// Offset just beyond this chunk.
        end: u32,
    },
    /// One chunk of an item copied in the guest.
    Push {
        /// The guest's view of the current host copy.
        stamp: Stamp,
        /// The guest's identifier for this item.
        transfer: u64,
        /// Offset in the item.
        offset: u32,
        /// Encoded length of the item.
        total: u32,
        /// Exactly this chunk's bytes.
        bytes: Vec<u8>,
    },
}

/// A path back to one guest client. A link holds neither the device nor a connection open.
#[derive(Clone)]
pub struct Link {
    shared: Weak<Shared>,
    epoch: u64,
    client: u64,
}

impl Link {
    fn current(&self, shared: &Shared) -> bool {
        shared.started()
            && shared.driver_took_ext(RGFX_FEATURE_EXT_CLIPBOARD)
            && shared.epoch.load(Ordering::Acquire) == self.epoch
            && shared.clipboard_client.load(Ordering::Acquire) == self.client
    }

    /// Whether a queued operation can still reach the same guest client.
    pub fn live(&self) -> bool {
        self.shared.upgrade().is_some_and(|s| self.current(&s))
    }

    /// Tell the agent to start or stop watching the pasteboard. False if the post failed.
    pub fn active(&self, stamp: Stamp, active: bool) -> bool {
        self.post(
            RgfxClipboard {
                operation: RGFX_CLIPBOARD_ACTIVE,
                session: stamp.session,
                set_epoch: stamp.set_epoch,
                active: u32::from(active),
                ..Default::default()
            },
            &[],
        )
    }

    /// Send one chunk of a complete encoded item. Wait for an ACK of the returned end
    /// before sending the next chunk. None if the link expired or the ring could not take it.
    pub fn set(&self, stamp: Stamp, transfer: u64, offset: u32, item: &[u8]) -> Option<u32> {
        let total = u32::try_from(item.len()).ok()?;
        let length = total.checked_sub(offset)?.min(RGFX_CLIPBOARD_CHUNK);
        if !valid_chunk(transfer, offset, total, length) || (offset == 0 && !valid_item(item)) {
            return None;
        }
        let end = offset + length;
        self.post(
            RgfxClipboard {
                operation: RGFX_CLIPBOARD_SET,
                session: stamp.session,
                set_epoch: stamp.set_epoch,
                transfer,
                total,
                offset,
                length,
                ..Default::default()
            },
            item.get(offset as usize..end as usize)?,
        )
        .then_some(end)
    }

    fn post(&self, mut event: RgfxClipboard, bytes: &[u8]) -> bool {
        let Some(shared) = self.shared.upgrade() else {
            return false;
        };
        // As for Shared::post_event, keep the post and its staging bytes on the same side
        // of a reset or snapshot, and never wait for room in the ring.
        let completion = shared.completion.lock();
        if !self.current(&shared) || shared.quiesced.load(Ordering::Acquire) {
            return false;
        }
        // ACTIVE cancels a pending SET, including a guest read already copying
        // from staging but not yet through its second sequence check.
        let sequence = shared.region.atomic_u64(RGFX_CLIPBOARD_SEQUENCE_OFFSET);
        sequence.store(0, Ordering::Release);
        if !bytes.is_empty() {
            std::sync::atomic::fence(Ordering::SeqCst);
            if !shared.region.write(RGFX_CLIPBOARD_SET_OFFSET, bytes) {
                return false;
            }
            let last = shared.clipboard_sequence.load(Ordering::Relaxed);
            event.sequence = last.wrapping_add(1).max(1);
            shared
                .clipboard_sequence
                .store(event.sequence, Ordering::Relaxed);
            sequence.store(event.sequence, Ordering::Release);
        }
        event.header = event_header(RGFX_EVT_CLIPBOARD);
        event.version = RGFX_CLIPBOARD_VERSION;
        matches!(
            shared.post_held(completion, &sized(&event), self.epoch, true),
            Post::Done
        )
    }
}

impl Shared {
    /// A clipboard command handed over with no ring held.
    pub(crate) fn clipboard_command(&self, message: &Message, epoch: u64) -> u32 {
        if !self.driver_took_ext(RGFX_FEATURE_EXT_CLIPBOARD) {
            return RGFX_STATUS_UNKNOWN_COMMAND;
        }
        let Ok(record) = RgfxClipboard::read_from_bytes(&message.bytes) else {
            return RGFX_STATUS_INVALID_ARGUMENT;
        };
        let Some(command) = guest_command(self, record) else {
            return RGFX_STATUS_INVALID_ARGUMENT;
        };
        let client = if matches!(command, Guest::Ready | Guest::Closed) {
            // Serialize the handover with Link::post. An old worker that has
            // already passed its live check must finish before the handover.
            let _completion = self.completion.lock();
            if self.epoch.load(Ordering::Acquire) != epoch || !self.started() {
                return RGFX_STATUS_REFUSED;
            }
            self.region
                .atomic_u64(RGFX_CLIPBOARD_SEQUENCE_OFFSET)
                .store(0, Ordering::Release);
            self.clipboard_client
                .fetch_add(1, Ordering::AcqRel)
                .wrapping_add(1)
        } else {
            self.clipboard_client.load(Ordering::Acquire)
        };
        let link = Link {
            shared: self.weak_self.get().cloned().unwrap_or_default(),
            epoch,
            client,
        };
        if link.live() && self.host.clipboard(command, link) {
            RGFX_STATUS_OK
        } else {
            RGFX_STATUS_REFUSED
        }
    }
}

fn guest_command(shared: &Shared, c: RgfxClipboard) -> Option<Guest> {
    if c.version != RGFX_CLIPBOARD_VERSION || c.active != 0 || c.sequence != 0 {
        return None;
    }
    let stamp = Stamp {
        session: c.session,
        set_epoch: c.set_epoch,
    };
    let empty = c.total == 0 && c.length == 0;
    let control = empty && c.offset == 0 && c.transfer == 0 && stamp == Stamp::default();
    match c.operation {
        RGFX_CLIPBOARD_READY if control => Some(Guest::Ready),
        RGFX_CLIPBOARD_CLOSED if control => Some(Guest::Closed),
        RGFX_CLIPBOARD_ACK
            if empty && c.transfer != 0 && (1..=RGFX_CLIPBOARD_ITEM_MAX).contains(&c.offset) =>
        {
            Some(Guest::Ack {
                stamp,
                transfer: c.transfer,
                end: c.offset,
            })
        }
        RGFX_CLIPBOARD_PUSH if valid_chunk(c.transfer, c.offset, c.total, c.length) => {
            Some(Guest::Push {
                stamp,
                transfer: c.transfer,
                offset: c.offset,
                total: c.total,
                bytes: shared
                    .region
                    .read(RGFX_CLIPBOARD_PUSH_OFFSET, c.length as usize)?,
            })
        }
        _ => None,
    }
}

fn valid_chunk(transfer: u64, offset: u32, total: u32, length: u32) -> bool {
    transfer != 0
        && (4..=RGFX_CLIPBOARD_ITEM_MAX).contains(&total)
        && (1..=RGFX_CLIPBOARD_CHUNK).contains(&length)
        && offset.checked_add(length).is_some_and(|end| end <= total)
}

/// The aggregate limit excludes framing. Reject duplicate or unknown formats, truncation,
/// trailing bytes and attempts to spend unused framing space on data.
fn valid_item(mut bytes: &[u8]) -> bool {
    fn field(input: &mut &[u8]) -> Option<u32> {
        let (value, rest) = input.split_first_chunk::<4>()?;
        *input = rest;
        Some(u32::from_le_bytes(*value))
    }

    let Some(count @ 0..=5) = field(&mut bytes) else {
        return false;
    };
    let mut seen = 0;
    let mut room = RGFX_CLIPBOARD_MAX;
    for _ in 0..count {
        let Some(format @ RGFX_CLIPBOARD_TEXT..=RGFX_CLIPBOARD_PNG) = field(&mut bytes) else {
            return false;
        };
        let Some(length) = field(&mut bytes) else {
            return false;
        };
        if length > room || seen & (1 << format) != 0 {
            return false;
        }
        let Some(rest) = bytes.get(length as usize..) else {
            return false;
        };
        bytes = rest;
        seen |= 1 << format;
        room -= length;
    }
    bytes.is_empty()
}

/// A malformed or out-of-order transfer. Its partial bytes were discarded.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Invalid;

/// Reassembles a single guest item for the host's clipboard worker.
#[derive(Default)]
pub struct Receiver {
    pending: Option<(Stamp, u64, u32, Vec<u8>)>,
}

impl Receiver {
    /// Whether the current guest transfer still needs more chunks.
    pub fn pending(&self) -> bool {
        self.pending.is_some()
    }

    /// Take one PUSH for the current session. A new first chunk supersedes unfinished work.
    /// On timeout, disable or a change of stamp, drop this receiver.
    pub fn push(&mut self, message: Guest) -> Result<Option<Vec<u8>>, Invalid> {
        let pending = self.pending.take();
        let Guest::Push {
            stamp,
            transfer,
            offset,
            total,
            bytes,
        } = message
        else {
            return Err(Invalid);
        };
        let length = u32::try_from(bytes.len()).map_err(|_| Invalid)?;
        if !valid_chunk(transfer, offset, total, length) {
            return Err(Invalid);
        }
        let mut item = if offset == 0 {
            bytes
        } else {
            let (previous, id, size, mut item) = pending.ok_or(Invalid)?;
            if (previous, id, size, item.len()) != (stamp, transfer, total, offset as usize) {
                return Err(Invalid);
            }
            item.try_reserve_exact(bytes.len()).map_err(|_| Invalid)?;
            item.extend_from_slice(&bytes);
            item
        };
        if item.len() == total as usize {
            return valid_item(&item).then_some(Some(item)).ok_or(Invalid);
        }
        // Grow geometrically up to this transfer's declared size.
        let next = (2 * item.len()).min(total as usize);
        item.try_reserve_exact(next - item.len())
            .map_err(|_| Invalid)?;
        self.pending = Some((stamp, transfer, total, item));
        Ok(None)
    }
}
