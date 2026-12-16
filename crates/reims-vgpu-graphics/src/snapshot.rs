//! The binary codec of a [`Device`](crate::Device)'s snapshot, which
//! [`Device::export_snapshot`](crate::Device::export_snapshot) makes and
//! [`Device::import_snapshot`](crate::Device::import_snapshot) takes: its registers, rings,
//! displays, BAR 2 blocks and queues.

use crate::display::{CursorImage, Mode, Scanout};
use crate::region::RegionBlockSnapshot;

/// Serializable display state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DisplaySnapshot {
    /// Active BAR2 scanout, if any.
    pub scanout: Option<Scanout>,
    /// Whether VBLANK delivery is enabled.
    pub vblank: bool,
    /// Whether the panel is off (`SET_DISPLAY_POWER`).
    pub asleep: bool,
    /// Refresh counter since reset.
    pub refreshes: u64,
    /// Last mode told to the guest.
    pub told: Option<Mode>,
    /// Whether a `DISPLAY_CHANGED` event is owed.
    pub changed: bool,
    /// Current guest cursor image, if any.
    pub cursor_image: Option<CursorImage>,
}

/// Serializable per-command-queue ring state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QueueSnapshot {
    /// Raw `RgfxQueueCreate` wire message bytes.
    pub create_bytes: Vec<u8>,
    /// Accepted `RGFX_QUEUE_*` flags.
    pub flags: u32,
    /// The queue's `maxCommandBufferCount` its create carried (`RGFX_QUEUE_COUNT`); 0 where it
    /// carried none, and in a snapshot of version 2 or before.
    pub max_command_buffer_count: u32,
    /// Highest message seqno taken off the queue's submission ring.
    pub taken_seqno: u64,
    /// Highest command-buffer seqno taken off the queue's submission ring.
    pub taken_buffer_seqno: u64,
    /// Host consumer byte count on the queue's submission ring.
    pub submit_count: u64,
    /// Whether the queue's submission ring was marked broken.
    pub submit_broken: bool,
    /// Host producer byte count on the queue's completion ring.
    pub complete_count: u64,
}

/// A [`Device`](crate::Device)'s state as its snapshot carries it: BAR 0's registers, the rings,
/// the displays, BAR 2's blocks and the queues. It carries neither the displays' connected state
/// nor BAR 5's scanouts ([`Device::snapshot_refusal`](crate::Device::snapshot_refusal)).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceSnapshot {
    /// `STATUS` register value.
    pub status: u32,
    /// Negotiated `DRIVER_FEATURES` bitmask.
    pub driver_features: u64,
    /// Negotiated `DRIVER_FEATURES_EXT` bitmask.
    pub driver_features_ext: u32,
    /// Control submission ring `control_done` count.
    pub control_done: u64,
    /// Control submission ring consumer byte count.
    pub control_submit_count: u64,
    /// Whether control submission ring is broken.
    pub control_submit_broken: bool,
    /// Control completion ring producer byte count.
    pub control_completion_count: u64,
    /// VideoToolbox ring producer byte count.
    pub vt_ring_count: u64,
    /// Doorbell page context bindings (`RGFX_REG_DOORBELL_PAGE_BIND`).
    pub pages: Vec<u32>,
    /// Per-display state.
    pub displays: Vec<DisplaySnapshot>,
    /// Active BAR2 granted/shared blocks.
    pub region_blocks: Vec<RegionBlockSnapshot>,
    /// Active per-queue rings.
    pub queues: Vec<QueueSnapshot>,
}

fn put_u8(o: &mut Vec<u8>, v: u8) {
    o.push(v);
}
fn put_u32(o: &mut Vec<u8>, v: u32) {
    o.extend_from_slice(&v.to_le_bytes());
}
fn put_u64(o: &mut Vec<u8>, v: u64) {
    o.extend_from_slice(&v.to_le_bytes());
}
fn put_bytes(o: &mut Vec<u8>, b: &[u8]) {
    put_u64(o, b.len() as u64);
    o.extend_from_slice(b);
}

fn get_u8(i: &mut &[u8]) -> Option<u8> {
    let (&b, rest) = i.split_first()?;
    *i = rest;
    Some(b)
}
fn get_u32(i: &mut &[u8]) -> Option<u32> {
    if i.len() < 4 {
        return None;
    }
    let (a, rest) = i.split_at(4);
    *i = rest;
    Some(u32::from_le_bytes(a.try_into().ok()?))
}
fn get_u64(i: &mut &[u8]) -> Option<u64> {
    if i.len() < 8 {
        return None;
    }
    let (a, rest) = i.split_at(8);
    *i = rest;
    Some(u64::from_le_bytes(a.try_into().ok()?))
}
fn get_bytes(i: &mut &[u8]) -> Option<Vec<u8>> {
    let n = usize::try_from(get_u64(i)?).ok()?;
    if i.len() < n {
        return None;
    }
    let (a, rest) = i.split_at(n);
    *i = rest;
    Some(a.to_vec())
}
fn checked_count(i: &mut &[u8], min_item_bytes: usize) -> Option<usize> {
    let count = usize::try_from(get_u32(i)?).ok()?;
    let min_bytes = min_item_bytes.max(1);
    if count > i.len() / min_bytes {
        return None;
    }
    Some(count)
}
fn read_vec<T>(
    i: &mut &[u8],
    min_item_bytes: usize,
    mut f: impl FnMut(&mut &[u8]) -> Option<T>,
) -> Option<Vec<T>> {
    let count = checked_count(i, min_item_bytes)?;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        out.push(f(i)?);
    }
    Some(out)
}

/// The version [`DeviceSnapshot::encode`] writes. Version 4 is version 3's layout, written by a
/// host whose guest may have taken `QUEUE_BARRIER` and whose load refuses a snapshot whose guest
/// took a feature it does not offer
/// ([`Device::snapshot_unoffered`](crate::Device::snapshot_unoffered)): a host built before it,
/// which decodes versions 1 to 3 and loads the features as they stand, refuses it by its version.
pub const DEVICE_SNAPSHOT_VERSION: u32 = 4;

impl DeviceSnapshot {
    /// Encodes this device snapshot into `out`.
    pub fn encode(&self, o: &mut Vec<u8>) {
        put_u32(o, DEVICE_SNAPSHOT_VERSION);
        put_u32(o, self.status);
        put_u64(o, self.driver_features);
        put_u32(o, self.driver_features_ext);
        put_u64(o, self.control_done);
        put_u64(o, self.control_submit_count);
        put_u8(o, u8::from(self.control_submit_broken));
        put_u64(o, self.control_completion_count);
        put_u64(o, self.vt_ring_count);

        put_u32(o, self.pages.len() as u32);
        for &p in &self.pages {
            put_u32(o, p);
        }

        put_u32(o, self.displays.len() as u32);
        for d in &self.displays {
            match d.scanout {
                Some(s) => {
                    put_u8(o, 1);
                    put_u32(o, s.width);
                    put_u32(o, s.height);
                    put_u32(o, s.stride);
                    put_u64(o, s.offset);
                }
                None => put_u8(o, 0),
            }
            put_u8(o, u8::from(d.vblank));
            put_u8(o, u8::from(d.asleep));
            put_u64(o, d.refreshes);
            match d.told {
                Some(m) => {
                    put_u8(o, 1);
                    put_u32(o, m.width);
                    put_u32(o, m.height);
                    put_u32(o, m.refresh_mhz);
                    put_u32(o, m.scale_120ths);
                }
                None => put_u8(o, 0),
            }
            put_u8(o, u8::from(d.changed));
            match &d.cursor_image {
                Some(c) => {
                    put_u8(o, 1);
                    put_u32(o, c.width);
                    put_u32(o, c.height);
                    put_u32(o, c.hot_spot.0);
                    put_u32(o, c.hot_spot.1);
                    put_bytes(o, &c.rgba);
                }
                None => put_u8(o, 0),
            }
        }

        put_u32(o, self.region_blocks.len() as u32);
        for b in &self.region_blocks {
            put_u64(o, b.offset);
            put_u64(o, b.size);
            put_u8(o, u8::from(b.shared));
            put_u32(o, b.holders.len() as u32);
            for &h in &b.holders {
                put_u32(o, h);
            }
        }

        put_u32(o, self.queues.len() as u32);
        for q in &self.queues {
            put_bytes(o, &q.create_bytes);
            put_u32(o, q.flags);
            put_u32(o, q.max_command_buffer_count);
            put_u64(o, q.taken_seqno);
            put_u64(o, q.taken_buffer_seqno);
            put_u64(o, q.submit_count);
            put_u8(o, u8::from(q.submit_broken));
            put_u64(o, q.complete_count);
        }
    }

    /// Decodes a device snapshot from `i`.
    pub fn decode(i: &mut &[u8]) -> Option<Self> {
        let version = get_u32(i)?;
        if !(1..=DEVICE_SNAPSHOT_VERSION).contains(&version) {
            return None;
        }
        let status = get_u32(i)?;
        let driver_features = get_u64(i)?;
        let driver_features_ext = if version >= 2 { get_u32(i)? } else { 0 };
        let control_done = get_u64(i)?;
        let control_submit_count = get_u64(i)?;
        let control_submit_broken = get_u8(i)? != 0;
        let control_completion_count = get_u64(i)?;
        let vt_ring_count = get_u64(i)?;

        let pages = read_vec(i, 4, get_u32)?;
        let displays = read_vec(i, 14, |i| {
            let scanout = if get_u8(i)? != 0 {
                Some(Scanout {
                    width: get_u32(i)?,
                    height: get_u32(i)?,
                    stride: get_u32(i)?,
                    offset: get_u64(i)?,
                })
            } else {
                None
            };
            let vblank = get_u8(i)? != 0;
            let asleep = get_u8(i)? != 0;
            let refreshes = get_u64(i)?;
            let told = if get_u8(i)? != 0 {
                Some(Mode {
                    width: get_u32(i)?,
                    height: get_u32(i)?,
                    refresh_mhz: get_u32(i)?,
                    scale_120ths: get_u32(i)?,
                })
            } else {
                None
            };
            let changed = get_u8(i)? != 0;
            let cursor_image = if get_u8(i)? != 0 {
                Some(CursorImage {
                    width: get_u32(i)?,
                    height: get_u32(i)?,
                    hot_spot: (get_u32(i)?, get_u32(i)?),
                    rgba: get_bytes(i)?,
                })
            } else {
                None
            };
            Some(DisplaySnapshot {
                scanout,
                vblank,
                asleep,
                refreshes,
                told,
                changed,
                cursor_image,
            })
        })?;
        let region_blocks = read_vec(i, 21, |i| {
            let offset = get_u64(i)?;
            let size = get_u64(i)?;
            let shared = get_u8(i)? != 0;
            let holders = read_vec(i, 4, get_u32)?;
            Some(RegionBlockSnapshot {
                offset,
                size,
                holders,
                shared,
            })
        })?;
        let queues = read_vec(i, if version >= 3 { 49 } else { 45 }, |i| {
            Some(QueueSnapshot {
                create_bytes: get_bytes(i)?,
                flags: get_u32(i)?,
                max_command_buffer_count: if version >= 3 { get_u32(i)? } else { 0 },
                taken_seqno: get_u64(i)?,
                taken_buffer_seqno: get_u64(i)?,
                submit_count: get_u64(i)?,
                submit_broken: get_u8(i)? != 0,
                complete_count: get_u64(i)?,
            })
        })?;

        Some(DeviceSnapshot {
            status,
            driver_features,
            driver_features_ext,
            control_done,
            control_submit_count,
            control_submit_broken,
            control_completion_count,
            vt_ring_count,
            pages,
            displays,
            region_blocks,
            queues,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_rejects_oversized_counts_without_allocating() {
        // The fixed fields in versions 2 to 4 occupy 53 bytes.
        let mut base = Vec::new();
        let empty = DeviceSnapshot {
            status: 1,
            driver_features: 2,
            driver_features_ext: 1,
            control_done: 3,
            control_submit_count: 4,
            control_submit_broken: false,
            control_completion_count: 5,
            vt_ring_count: 6,
            pages: vec![],
            displays: vec![],
            region_blocks: vec![],
            queues: vec![],
        };
        empty.encode(&mut base);
        let mut s = base.as_slice();
        assert_eq!(DeviceSnapshot::decode(&mut s), Some(empty.clone()));
        assert!(s.is_empty());

        let mut legacy = base.clone();
        legacy[..4].copy_from_slice(&1u32.to_le_bytes());
        legacy.drain(16..20);
        let mut legacy = legacy.as_slice();
        let mut legacy_device = empty;
        legacy_device.driver_features_ext = 0;
        assert_eq!(DeviceSnapshot::decode(&mut legacy), Some(legacy_device));
        assert!(legacy.is_empty());

        // Overwrite each of the 4 top-level collection counts with u32::MAX.
        for offset in [53usize, 57, 61, 65] {
            let mut bad = base.clone();
            bad[offset..offset + 4].copy_from_slice(&u32::MAX.to_le_bytes());
            let mut sl = bad.as_slice();
            assert!(
                DeviceSnapshot::decode(&mut sl).is_none(),
                "offset {offset} must fail"
            );
        }
    }

    /// A queue's `maxCommandBufferCount` (`RGFX_QUEUE_COUNT`) goes through a snapshot of version
    /// 3, and a queue of a snapshot of version 2, which carries none, decodes with 0, as a queue
    /// whose create carried none
    #[test]
    fn a_queue_s_count_goes_through_a_snapshot_and_a_version_2_one_has_none() {
        let queue = QueueSnapshot {
            create_bytes: vec![7; 56],
            flags: crate::wire::RGFX_QUEUE_COUNT,
            max_command_buffer_count: 100,
            taken_seqno: 9,
            taken_buffer_seqno: 8,
            submit_count: 7,
            submit_broken: false,
            complete_count: 6,
        };
        let device = DeviceSnapshot {
            status: 1,
            driver_features: 2,
            driver_features_ext: crate::wire::RGFX_FEATURE_EXT_QUEUE_COUNT,
            control_done: 3,
            control_submit_count: 4,
            control_submit_broken: false,
            control_completion_count: 5,
            vt_ring_count: 6,
            pages: vec![],
            displays: vec![],
            region_blocks: vec![],
            queues: vec![queue],
        };
        let mut bytes = Vec::new();
        device.encode(&mut bytes);
        let mut read = bytes.as_slice();
        assert_eq!(DeviceSnapshot::decode(&mut read), Some(device.clone()));
        assert!(read.is_empty());

        // Version 2: the same bytes with no count after the queue's flags (the fixed fields' 53
        // bytes, the four collections' counts, the create's 64-bit length and bytes, the flags).
        let count_at = 53 + 16 + 8 + 56 + 4;
        let mut older = bytes.clone();
        older[..4].copy_from_slice(&2u32.to_le_bytes());
        older.drain(count_at..count_at + 4);
        let mut read = older.as_slice();
        let mut none = device;
        none.queues[0].max_command_buffer_count = 0;
        assert_eq!(DeviceSnapshot::decode(&mut read), Some(none));
        assert!(read.is_empty());
    }

    /// A snapshot is written as version 4, whose layout is version 3's, so a version 3 snapshot
    /// decodes as the same device; a version past 4, and 0, are refused.
    #[test]
    fn a_snapshot_is_version_4_and_a_version_3_one_decodes_the_same() {
        let device = DeviceSnapshot {
            status: 1,
            driver_features: u64::from(crate::wire::RGFX_FEATURE_QUEUE_BARRIER),
            driver_features_ext: 0,
            control_done: 3,
            control_submit_count: 4,
            control_submit_broken: false,
            control_completion_count: 5,
            vt_ring_count: 6,
            pages: vec![],
            displays: vec![],
            region_blocks: vec![],
            queues: vec![],
        };
        let mut bytes = Vec::new();
        device.encode(&mut bytes);
        assert_eq!(bytes[..4], 4u32.to_le_bytes());
        for (version, decodes) in [(0, false), (3, true), (4, true), (5, false)] {
            let mut written = bytes.clone();
            written[..4].copy_from_slice(&u32::to_le_bytes(version));
            let mut read = written.as_slice();
            let want = decodes.then(|| device.clone());
            assert_eq!(DeviceSnapshot::decode(&mut read), want, "version {version}");
        }
    }
}
