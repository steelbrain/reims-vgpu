//! The binary codec of a [`Device`](crate::Device)'s snapshot, which
//! [`Device::export_snapshot`](crate::Device::export_snapshot) makes and
//! [`Device::import_snapshot`](crate::Device::import_snapshot) takes: its registers, rings,
//! displays, BAR 2 blocks and queues.

use zerocopy::{FromBytes as _, IntoBytes as _};

use crate::display::{CursorImage, Mode, Scanout};
use crate::region::RegionBlockSnapshot;
use crate::wire::RgfxCursorColor;

/// Serializable display state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DisplaySnapshot {
    /// Whether it is plugged in ([`Device::connected`](crate::Device::connected)).
    pub connected: bool,
    /// Active BAR2 scanout, if any.
    pub scanout: Option<Scanout>,
    /// Whether VBLANK delivery is enabled.
    pub vblank: bool,
    /// Whether the panel is off (`SET_DISPLAY_POWER`).
    pub asleep: bool,
    /// Refresh counter since reset.
    pub refreshes: u64,
    /// The modes the guest was last told, the one it prefers first: a display that still offers
    /// them after a load tells the guest no change.
    pub told: Option<Vec<Mode>>,
    /// Whether a `DISPLAY_CHANGED` event is owed.
    pub changed: bool,
    /// Current guest cursor image, if any, before its colour chain.
    pub cursor_image: Option<CursorImage>,
    /// The rate of the mode the guest set, in thousandths of a hertz (`SET_DISPLAY_RATE`).
    pub rate_mhz: Option<u32>,
    /// The `CURSOR_COLOR` that set the cursor's colour chain, its header zeroed; `None` while the
    /// chain is off.
    pub cursor_color: Option<RgfxCursorColor>,
}

/// What the guest told the device of its cursor, its desktop and its pointing devices, each once
/// and never again to a device that goes on.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PointerSnapshot {
    /// The guest's devices that scroll, as its last `SCROLL_DEVICES` named them.
    pub scroll_devices: u32,
    /// Whether the guest reports where its hidden cursor goes (`HIDDEN_PLACES`).
    pub hidden_places: bool,
    /// Whether the hidden cursor followed the tablet since the guest hid it: a game's hide.
    pub followed: bool,
    /// The display the guest's cursor is on.
    pub cursor: u32,
    /// The buttons down on the guest's mouse, as the last `POINTER_MOTION` it was sent left them.
    pub buttons: u32,
    /// Each display's part, display `i`'s at index `i`.
    pub displays: Vec<DisplayPointerSnapshot>,
}

/// A display's part of a [`PointerSnapshot`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DisplayPointerSnapshot {
    /// The display's left, top, right and bottom edges in the guest's desktop
    /// (`DISPLAY_BOUNDS`).
    pub bounds: Option<[i32; 4]>,
    /// Where the guest's last `MOVE_CURSOR` put its cursor, and whether that showed it.
    pub moved: Option<(i32, i32, bool)>,
    /// Whether that showed only the part of the image over the display's edge.
    pub over_edge: bool,
}

/// Serializable per-command-queue ring state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QueueSnapshot {
    /// Raw `RgfxQueueCreate` wire message bytes.
    pub create_bytes: Vec<u8>,
    /// Accepted `RGFX_QUEUE_*` flags.
    pub flags: u32,
    /// The queue's `maxCommandBufferCount` its create carried (`RGFX_QUEUE_COUNT`); 0 where it
    /// carried none.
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
/// the displays, BAR 2's blocks and the queues. The bytes of BAR 2 and of BAR 5's scanouts go
/// beside it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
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
    /// Whether the displays have a connected state
    /// ([`Device::with_connected_screens`](crate::Device::with_connected_screens)).
    pub connect: bool,
    /// Whether BAR 5 may hold bytes of the guest's: a display after display 0 was plugged in while
    /// the guest held it. Where it does not, its bytes are zeros.
    pub scanouts_used: bool,
    /// The guest's last `GUEST_BUNDLE` since the device's reset; 0 for none.
    pub guest_bundle: u32,
    /// Whether the guest's driver left the device at its read of `VERSION` since the reset
    /// ([`Host::guest_driver_left`](crate::Host::guest_driver_left)).
    pub driver_left: bool,
    /// The guest's cursor, desktop and pointing devices.
    pub pointer: PointerSnapshot,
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

fn put_i32(o: &mut Vec<u8>, v: i32) {
    o.extend_from_slice(&v.to_le_bytes());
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
fn get_i32(i: &mut &[u8]) -> Option<i32> {
    get_u32(i).map(u32::cast_signed)
}
/// What `f` reads where the flag before it says it is there.
fn read_option<T>(i: &mut &[u8], f: impl FnOnce(&mut &[u8]) -> Option<T>) -> Option<Option<T>> {
    if get_u8(i)? == 0 {
        return Some(None);
    }
    f(i).map(Some)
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

/// The version [`DeviceSnapshot::encode`] writes, the one [`DeviceSnapshot::decode`] reads: a
/// snapshot loads into the build that wrote it alone.
pub const DEVICE_SNAPSHOT_VERSION: u32 = 8;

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
            put_u8(o, u8::from(d.connected));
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
            put_u8(o, u8::from(d.told.is_some()));
            if let Some(modes) = &d.told {
                put_u32(o, modes.len() as u32);
                for m in modes {
                    put_u32(o, m.width);
                    put_u32(o, m.height);
                    put_u32(o, m.refresh_mhz);
                    put_u32(o, m.scale_120ths);
                }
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
            put_u8(o, u8::from(d.rate_mhz.is_some()));
            if let Some(rate) = d.rate_mhz {
                put_u32(o, rate);
            }
            put_u8(o, u8::from(d.cursor_color.is_some()));
            if let Some(color) = &d.cursor_color {
                put_bytes(o, color.as_bytes());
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
        put_u8(o, u8::from(self.connect));
        put_u8(o, u8::from(self.scanouts_used));
        put_u32(o, self.guest_bundle);
        put_u8(o, u8::from(self.driver_left));

        let pointer = &self.pointer;
        put_u32(o, pointer.scroll_devices);
        put_u8(o, u8::from(pointer.hidden_places));
        put_u8(o, u8::from(pointer.followed));
        put_u32(o, pointer.cursor);
        put_u32(o, pointer.buttons);
        put_u32(o, pointer.displays.len() as u32);
        for d in &pointer.displays {
            put_u8(o, u8::from(d.bounds.is_some()));
            for edge in d.bounds.into_iter().flatten() {
                put_i32(o, edge);
            }
            put_u8(o, u8::from(d.moved.is_some()));
            if let Some((x, y, visible)) = d.moved {
                put_i32(o, x);
                put_i32(o, y);
                put_u8(o, u8::from(visible));
            }
            put_u8(o, u8::from(d.over_edge));
        }
    }

    /// Decodes a device snapshot from `i`.
    pub fn decode(i: &mut &[u8]) -> Option<Self> {
        if get_u32(i)? != DEVICE_SNAPSHOT_VERSION {
            return None;
        }
        let status = get_u32(i)?;
        let driver_features = get_u64(i)?;
        let driver_features_ext = get_u32(i)?;
        let control_done = get_u64(i)?;
        let control_submit_count = get_u64(i)?;
        let control_submit_broken = get_u8(i)? != 0;
        let control_completion_count = get_u64(i)?;
        let vt_ring_count = get_u64(i)?;

        let pages = read_vec(i, 4, get_u32)?;
        let displays = read_vec(i, 17, |i| {
            let connected = get_u8(i)? != 0;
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
            let told = read_option(i, |i| {
                read_vec(i, 16, |i| {
                    Some(Mode {
                        width: get_u32(i)?,
                        height: get_u32(i)?,
                        refresh_mhz: get_u32(i)?,
                        scale_120ths: get_u32(i)?,
                    })
                })
            })?;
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
            let rate_mhz = read_option(i, get_u32)?;
            let cursor_color =
                read_option(i, |i| RgfxCursorColor::read_from_bytes(&get_bytes(i)?).ok())?;
            Some(DisplaySnapshot {
                connected,
                scanout,
                vblank,
                asleep,
                refreshes,
                told,
                changed,
                cursor_image,
                rate_mhz,
                cursor_color,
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
        let queues = read_vec(i, 49, |i| {
            Some(QueueSnapshot {
                create_bytes: get_bytes(i)?,
                flags: get_u32(i)?,
                max_command_buffer_count: get_u32(i)?,
                taken_seqno: get_u64(i)?,
                taken_buffer_seqno: get_u64(i)?,
                submit_count: get_u64(i)?,
                submit_broken: get_u8(i)? != 0,
                complete_count: get_u64(i)?,
            })
        })?;
        let connect = get_u8(i)? != 0;
        let scanouts_used = get_u8(i)? != 0;
        let guest_bundle = get_u32(i)?;
        let driver_left = get_u8(i)? != 0;
        let pointer = PointerSnapshot {
            scroll_devices: get_u32(i)?,
            hidden_places: get_u8(i)? != 0,
            followed: get_u8(i)? != 0,
            cursor: get_u32(i)?,
            buttons: get_u32(i)?,
            displays: read_vec(i, 3, |i| {
                Some(DisplayPointerSnapshot {
                    bounds: read_option(i, |i| {
                        Some([get_i32(i)?, get_i32(i)?, get_i32(i)?, get_i32(i)?])
                    })?,
                    moved: read_option(i, |i| Some((get_i32(i)?, get_i32(i)?, get_u8(i)? != 0)))?,
                    over_edge: get_u8(i)? != 0,
                })
            })?,
        };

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
            connect,
            scanouts_used,
            guest_bundle,
            driver_left,
            pointer,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A snapshot whose every field differs from its neighbours, with one display, block and queue.
    fn full() -> DeviceSnapshot {
        let display = DisplaySnapshot {
            connected: true,
            scanout: Some(Scanout {
                width: 64,
                height: 32,
                stride: 256,
                offset: 4096,
            }),
            vblank: true,
            asleep: false,
            refreshes: 11,
            told: Some(vec![
                Mode {
                    width: 640,
                    height: 480,
                    refresh_mhz: 60_000,
                    scale_120ths: 240,
                },
                Mode {
                    width: 320,
                    height: 200,
                    refresh_mhz: 50_000,
                    scale_120ths: 120,
                },
            ]),
            changed: true,
            cursor_image: Some(CursorImage {
                width: 1,
                height: 1,
                hot_spot: (2, 3),
                rgba: vec![9; 4],
            }),
            rate_mhz: Some(50_000),
            cursor_color: Some(RgfxCursorColor {
                display: 1,
                on: 1,
                to_xyz: [3; 9],
                from_xyz: [4; 9],
                ..Default::default()
            }),
        };
        let unplugged = DisplaySnapshot {
            connected: false,
            scanout: None,
            vblank: false,
            asleep: true,
            refreshes: 0,
            told: None,
            changed: false,
            cursor_image: None,
            rate_mhz: None,
            cursor_color: None,
        };
        DeviceSnapshot {
            status: 1,
            driver_features: 2,
            driver_features_ext: crate::wire::RGFX_FEATURE_EXT_QUEUE_COUNT,
            control_done: 3,
            control_submit_count: 4,
            control_submit_broken: false,
            control_completion_count: 5,
            vt_ring_count: 6,
            pages: vec![7, 0],
            displays: vec![display, unplugged],
            region_blocks: vec![RegionBlockSnapshot {
                offset: 8192,
                size: 4096,
                holders: vec![1, 2],
                shared: true,
            }],
            queues: vec![QueueSnapshot {
                create_bytes: vec![7; 56],
                flags: crate::wire::RGFX_QUEUE_COUNT,
                max_command_buffer_count: 100,
                taken_seqno: 9,
                taken_buffer_seqno: 8,
                submit_count: 7,
                submit_broken: true,
                complete_count: 6,
            }],
            connect: true,
            scanouts_used: true,
            guest_bundle: 0x0102_0304,
            driver_left: true,
            pointer: PointerSnapshot {
                scroll_devices: 15,
                hidden_places: true,
                followed: false,
                cursor: 1,
                buttons: 5,
                displays: vec![
                    DisplayPointerSnapshot {
                        bounds: Some([-1920, -1, 0, 1080]),
                        moved: Some((-3, 70_000, true)),
                        over_edge: false,
                    },
                    DisplayPointerSnapshot {
                        bounds: None,
                        moved: None,
                        over_edge: true,
                    },
                ],
            },
        }
    }

    /// A snapshot decodes as it was encoded, to its last byte, and one cut short anywhere, or of
    /// another version, is refused
    #[test]
    fn a_snapshot_decodes_whole_or_not_at_all() {
        let device = full();
        let mut bytes = Vec::new();
        device.encode(&mut bytes);
        let mut read = bytes.as_slice();
        assert_eq!(DeviceSnapshot::decode(&mut read), Some(device));
        assert!(read.is_empty());
        for end in 0..bytes.len() {
            assert_eq!(DeviceSnapshot::decode(&mut &bytes[..end]), None, "{end}");
        }
        for version in [0, DEVICE_SNAPSHOT_VERSION - 1, DEVICE_SNAPSHOT_VERSION + 1] {
            let mut other = bytes.clone();
            other[..4].copy_from_slice(&version.to_le_bytes());
            assert_eq!(DeviceSnapshot::decode(&mut other.as_slice()), None);
        }
    }

    /// A count larger than the bytes that follow could hold is refused before room is made for it
    #[test]
    fn decode_rejects_oversized_counts_without_allocating() {
        let empty = DeviceSnapshot {
            pages: vec![],
            displays: vec![],
            region_blocks: vec![],
            queues: vec![],
            pointer: PointerSnapshot::default(),
            ..full()
        };
        let mut base = Vec::new();
        empty.encode(&mut base);
        // The fixed fields occupy 53 bytes, and the four collections' counts follow them.
        for offset in [53usize, 57, 61, 65] {
            let mut bad = base.clone();
            assert_eq!(bad[offset..offset + 4], [0; 4]);
            bad[offset..offset + 4].copy_from_slice(&u32::MAX.to_le_bytes());
            assert!(
                DeviceSnapshot::decode(&mut bad.as_slice()).is_none(),
                "offset {offset} must fail"
            );
        }
    }
}
