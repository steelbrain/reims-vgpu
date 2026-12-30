//! Direct Linux evdev multitouch reader for feeding a host touchpad's fingers to the guest's
//! virtual trackpad (`crate::touch`), matching `native/windows/touchpad.rs`.
//!
//! Linux window systems (Wayland/SDL3) only expose scroll deltas and pinch scale—not individual
//! finger coordinates or 3/4-finger gestures—so macOS never sees a native trackpad device through
//! SDL alone. This module reads multitouch Protocol B (`ABS_MT_*`) frames directly from
//! `/dev/input/event*` using `O_RDONLY | O_NONBLOCK | O_CLOEXEC` (no `EVIOCGRAB` needed: the
//! input router suppresses duplicate SDL wheel events while `touches_now()` is active).
//!
//! Where no readable multitouch touchpad is found (e.g. a desktop with no touchpad, or a user not
//! in the `input` group), [`open`] returns `None` and the existing Wayland/X11 scroll fallback
//! (`super::fingers`, `super::x11_fingers`) continues unchanged.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ffi::CStr;
use std::fs::{self, File};
use std::io::Read;
use std::os::fd::AsRawFd;
use std::path::PathBuf;

use crate::touch::Finger;

/// Linux `input.h` event types and codes.
const EV_SYN: u16 = 0x00;
const EV_ABS: u16 = 0x03;

const SYN_REPORT: u16 = 0x00;
const SYN_DROPPED: u16 = 0x03;

const ABS_MT_SLOT: u16 = 0x2f;
const ABS_MT_POSITION_X: u16 = 0x35;
const ABS_MT_POSITION_Y: u16 = 0x36;
const ABS_MT_TRACKING_ID: u16 = 0x39;

/// `INPUT_PROP_POINTER` bit in `EVIOCGPROP`.
const INPUT_PROP_POINTER: usize = 0x00;

/// Default touchpad size in 1/100 mm (105 × 65 mm) when a driver reports `resolution == 0`.
const FALLBACK_WIDTH_100TH_MM: i32 = 10_500;
const FALLBACK_HEIGHT_100TH_MM: i32 = 6_500;

/// Linux `struct input_absinfo` (matches `<linux/input.h>`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct InputAbsInfo {
    value: i32,
    minimum: i32,
    maximum: i32,
    fuzz: i32,
    flat: i32,
    resolution: i32,
}

/// Linux `struct input_event` on 64-bit Linux (matches `<linux/input.h>`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct InputEvent {
    tv_sec: libc::time_t,
    tv_usec: libc::suseconds_t,
    type_: u16,
    code: u16,
    value: i32,
}

/// Compute Linux `_IOC(dir, type, nr, size)`.
const fn ioc(dir: libc::c_ulong, ty: u8, nr: u8, size: usize) -> libc::c_ulong {
    (dir << 30)
        | ((ty as libc::c_ulong) << 8)
        | (nr as libc::c_ulong)
        | ((size as libc::c_ulong) << 16)
}

const IOC_READ: libc::c_ulong = 2;

const fn eviocgname(len: usize) -> libc::c_ulong {
    ioc(IOC_READ, b'E', 0x06, len)
}

const fn eviocgprop(len: usize) -> libc::c_ulong {
    ioc(IOC_READ, b'E', 0x09, len)
}

const fn eviocgbit(ev: u8, len: usize) -> libc::c_ulong {
    ioc(IOC_READ, b'E', 0x20 + ev, len)
}

const fn eviocgabs(abs: u16) -> libc::c_ulong {
    ioc(
        IOC_READ,
        b'E',
        0x40 + (abs as u8),
        std::mem::size_of::<InputAbsInfo>(),
    )
}

fn bit_is_set(bytes: &[u8], bit: usize) -> bool {
    let idx = bit / 8;
    let mask = 1u8 << (bit % 8);
    bytes.get(idx).is_some_and(|&b| b & mask != 0)
}

/// Physical axis range and resolution for converting raw `ABS_MT_POSITION_*` to 1/100 mm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Axis {
    pub(crate) min: i32,
    pub(crate) max: i32,
    /// Units per millimeter from `input_absinfo.resolution`, or 0 if unreported.
    pub(crate) resolution: i32,
}

impl Axis {
    fn span_100th_mm(self, fallback: i32) -> i32 {
        let range = i64::from(self.max) - i64::from(self.min);
        if range <= 0 {
            return fallback;
        }
        if self.resolution > 0 {
            ((range * 100) / i64::from(self.resolution)).clamp(1, i32::MAX as i64) as i32
        } else {
            fallback
        }
    }

    fn to_100th_mm(self, value: i32, fallback: i32) -> i32 {
        let range = i64::from(self.max) - i64::from(self.min);
        if range <= 0 {
            return 0;
        }
        let pos = (i64::from(value) - i64::from(self.min)).clamp(0, range);
        if self.resolution > 0 {
            ((pos * 100) / i64::from(self.resolution)).clamp(0, i32::MAX as i64) as i32
        } else {
            ((pos * i64::from(fallback)) / range).clamp(0, i32::MAX as i64) as i32
        }
    }
}

/// Touchpad geometry in both raw device coordinates and 1/100 mm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PadGeometry {
    pub(crate) x: Axis,
    pub(crate) y: Axis,
}

impl PadGeometry {
    /// Touchpad `(width, height)` in 1/100 mm.
    pub(crate) fn size_100th_mm(self) -> (i32, i32) {
        (
            self.x.span_100th_mm(FALLBACK_WIDTH_100TH_MM),
            self.y.span_100th_mm(FALLBACK_HEIGHT_100TH_MM),
        )
    }

    /// Convert a raw `(x, y)` contact position to 1/100 mm from the top-left corner.
    pub(crate) fn point_100th_mm(self, x: i32, y: i32) -> (i32, i32) {
        (
            self.x.to_100th_mm(x, FALLBACK_WIDTH_100TH_MM),
            self.y.to_100th_mm(y, FALLBACK_HEIGHT_100TH_MM),
        )
    }
}

/// A single decoded contact slot in MT Protocol B.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Slot {
    tracking_id: i32,
    x: i32,
    y: i32,
}

/// A synchronized frame of fingers emitted on `SYN_REPORT` or `SYN_DROPPED`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct MtFrame {
    pub(crate) fingers: Vec<Finger>,
    pub(crate) time_us: u32,
}

/// Pure MT Protocol B state machine.
#[derive(Debug)]
pub(crate) struct MtState {
    geometry: PadGeometry,
    current_slot: i32,
    slots: BTreeMap<i32, Slot>,
    dirty: bool,
    had_fingers: bool,
}

impl MtState {
    pub(crate) fn new(geometry: PadGeometry) -> Self {
        Self {
            geometry,
            current_slot: 0,
            slots: BTreeMap::new(),
            dirty: false,
            had_fingers: false,
        }
    }

    pub(crate) fn pad_size(&self) -> (i32, i32) {
        self.geometry.size_100th_mm()
    }

    /// Feed a single raw `input_event`. Returns `Some(MtFrame)` whenever a frame commits.
    pub(crate) fn feed(
        &mut self,
        type_: u16,
        code: u16,
        value: i32,
        time_us: u32,
    ) -> Option<MtFrame> {
        match (type_, code) {
            (EV_ABS, ABS_MT_SLOT) => {
                self.current_slot = value;
                None
            }
            (EV_ABS, ABS_MT_TRACKING_ID) => {
                if value < 0 {
                    self.slots.remove(&self.current_slot);
                } else {
                    self.slots
                        .entry(self.current_slot)
                        .and_modify(|s| s.tracking_id = value)
                        .or_insert(Slot {
                            tracking_id: value,
                            x: 0,
                            y: 0,
                        });
                }
                self.dirty = true;
                None
            }
            (EV_ABS, ABS_MT_POSITION_X) => {
                if let Some(slot) = self.slots.get_mut(&self.current_slot) {
                    slot.x = value;
                    self.dirty = true;
                }
                None
            }
            (EV_ABS, ABS_MT_POSITION_Y) => {
                if let Some(slot) = self.slots.get_mut(&self.current_slot) {
                    slot.y = value;
                    self.dirty = true;
                }
                None
            }
            (EV_SYN, SYN_DROPPED) => {
                self.slots.clear();
                self.dirty = false;
                if std::mem::take(&mut self.had_fingers) {
                    Some(MtFrame {
                        fingers: Vec::new(),
                        time_us,
                    })
                } else {
                    None
                }
            }
            (EV_SYN, SYN_REPORT) => {
                if !std::mem::take(&mut self.dirty) {
                    return None;
                }
                let fingers: Vec<Finger> = self
                    .slots
                    .values()
                    .map(|slot| Finger {
                        id: slot.tracking_id as u32,
                        at: self.geometry.point_100th_mm(slot.x, slot.y),
                    })
                    .collect();
                let has_fingers = !fingers.is_empty();
                if !has_fingers && !self.had_fingers {
                    return None;
                }
                self.had_fingers = has_fingers;
                Some(MtFrame { fingers, time_us })
            }
            _ => None,
        }
    }
}

/// Live non-blocking reader for a Linux evdev multitouch touchpad.
pub(crate) struct TouchpadReader {
    file: File,
    state: MtState,
}

thread_local! {
    /// The UI thread's evdev touchpad reader, opened once when a window opens.
    static READER: RefCell<Option<Option<TouchpadReader>>> = const { RefCell::new(None) };
}

/// Probe and open the host's multitouch touchpad once on the UI thread.
pub(in super::super) fn init() {
    READER.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            *slot = Some(TouchpadReader::open());
        }
    });
}

/// Whether a readable multitouch touchpad is open on the UI thread.
pub(in super::super) fn has_device() -> bool {
    READER.with(|cell| cell.borrow().as_ref().is_some_and(Option::is_some))
}

/// The open touchpad's `(width, height)` in 1/100 mm.
pub(in super::super) fn pad_size() -> Option<(i32, i32)> {
    READER.with(|cell| {
        cell.borrow()
            .as_ref()
            .and_then(Option::as_ref)
            .map(TouchpadReader::pad_size)
    })
}

/// Drain pending evdev frames from the UI thread's touchpad reader without blocking.
pub(in super::super) fn poll() -> Vec<MtFrame> {
    READER.with(|cell| {
        let mut borrow = cell.borrow_mut();
        match borrow.as_mut().and_then(Option::as_mut) {
            Some(reader) => reader.poll(),
            None => Vec::new(),
        }
    })
}

impl TouchpadReader {
    /// Discover and open the first readable multitouch touchpad under `/dev/input/event*`.
    pub(crate) fn open() -> Option<Self> {
        let entries = fs::read_dir("/dev/input").ok()?;
        let mut paths: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("event"))
            })
            .collect();
        paths.sort();

        for path in paths {
            let Ok(file) = fs::OpenOptions::new().read(true).open(&path) else {
                continue;
            };
            let fd = file.as_raw_fd();
            // SAFETY: setting O_NONBLOCK | O_CLOEXEC on a valid file descriptor we own.
            unsafe {
                let flags = libc::fcntl(fd, libc::F_GETFL);
                if flags >= 0 {
                    libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK);
                }
                let fd_flags = libc::fcntl(fd, libc::F_GETFD);
                if fd_flags >= 0 {
                    libc::fcntl(fd, libc::F_SETFD, fd_flags | libc::FD_CLOEXEC);
                }
            }
            let Some((geometry, name)) = probe_touchpad(fd) else {
                continue;
            };
            log::info!(
                "linux touchpad: opened {name} ({}) size={:?} (1/100 mm)",
                path.display(),
                geometry.size_100th_mm()
            );
            return Some(Self {
                file,
                state: MtState::new(geometry),
            });
        }
        log::info!(
            "linux touchpad: no readable multitouch evdev device found \
             (add user to the `input` group for native trackpad gestures)"
        );
        None
    }

    /// Touchpad `(width, height)` in 1/100 mm.
    pub(crate) fn pad_size(&self) -> (i32, i32) {
        self.state.pad_size()
    }

    /// Drain pending evdev events without blocking and return all committed frames.
    pub(crate) fn poll(&mut self) -> Vec<MtFrame> {
        let mut frames = Vec::new();
        let event_size = std::mem::size_of::<InputEvent>();
        let mut buf = [0u8; std::mem::size_of::<InputEvent>() * 64];

        loop {
            match self.file.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    for chunk in buf[..n].chunks_exact(event_size) {
                        // SAFETY: InputEvent is #[repr(C)] plain integers, read unaligned from chunk.
                        let ev: InputEvent =
                            unsafe { std::ptr::read_unaligned(chunk.as_ptr().cast()) };
                        let time_us = (ev.tv_sec as u64)
                            .wrapping_mul(1_000_000)
                            .wrapping_add(ev.tv_usec as u64)
                            as u32;
                        if let Some(frame) = self.state.feed(ev.type_, ev.code, ev.value, time_us) {
                            frames.push(frame);
                        }
                    }
                }
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => break,
                Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
        frames
    }
}

fn probe_touchpad(fd: libc::c_int) -> Option<(PadGeometry, String)> {
    let mut props = [0u8; 4];
    // SAFETY: ioctl writes at most props.len() bytes into props.
    if unsafe { libc::ioctl(fd, eviocgprop(props.len()), props.as_mut_ptr()) } < 0 {
        return None;
    }
    if !bit_is_set(&props, INPUT_PROP_POINTER) {
        return None;
    }

    let mut abs_bits = [0u8; 8];
    // SAFETY: ioctl writes at most abs_bits.len() bytes into abs_bits.
    if unsafe {
        libc::ioctl(
            fd,
            eviocgbit(EV_ABS as u8, abs_bits.len()),
            abs_bits.as_mut_ptr(),
        )
    } < 0
    {
        return None;
    }
    for code in [
        ABS_MT_SLOT,
        ABS_MT_TRACKING_ID,
        ABS_MT_POSITION_X,
        ABS_MT_POSITION_Y,
    ] {
        if !bit_is_set(&abs_bits, code as usize) {
            return None;
        }
    }

    let mut abs_x = InputAbsInfo::default();
    let mut abs_y = InputAbsInfo::default();
    // SAFETY: ioctl writes one InputAbsInfo into each valid pointer.
    if unsafe { libc::ioctl(fd, eviocgabs(ABS_MT_POSITION_X), &mut abs_x) } < 0
        || unsafe { libc::ioctl(fd, eviocgabs(ABS_MT_POSITION_Y), &mut abs_y) } < 0
    {
        return None;
    }

    let mut name_buf = [0u8; 256];
    // SAFETY: ioctl writes a NUL-terminated string of at most name_buf.len() bytes.
    let name = if unsafe { libc::ioctl(fd, eviocgname(name_buf.len()), name_buf.as_mut_ptr()) } >= 0
    {
        CStr::from_bytes_until_nul(&name_buf)
            .ok()
            .and_then(|s| s.to_str().ok())
            .unwrap_or("unknown touchpad")
            .to_string()
    } else {
        "unknown touchpad".to_string()
    };

    Some((
        PadGeometry {
            x: Axis {
                min: abs_x.minimum,
                max: abs_x.maximum,
                resolution: abs_x.resolution,
            },
            y: Axis {
                min: abs_y.minimum,
                max: abs_y.maximum,
                resolution: abs_y.resolution,
            },
        },
        name,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_geometry() -> PadGeometry {
        PadGeometry {
            x: Axis {
                min: 0,
                max: 3200,
                resolution: 32, // 100.00 mm = 10_000 in 1/100 mm
            },
            y: Axis {
                min: 0,
                max: 1920,
                resolution: 32, // 60.00 mm = 6_000 in 1/100 mm
            },
        }
    }

    #[test]
    fn converts_two_finger_frame_and_lift() {
        let mut st = MtState::new(test_geometry());
        assert_eq!(st.pad_size(), (10_000, 6_000));

        assert_eq!(st.feed(EV_ABS, ABS_MT_SLOT, 0, 100), None);
        assert_eq!(st.feed(EV_ABS, ABS_MT_TRACKING_ID, 41, 100), None);
        assert_eq!(st.feed(EV_ABS, ABS_MT_POSITION_X, 800, 100), None);
        assert_eq!(st.feed(EV_ABS, ABS_MT_POSITION_Y, 640, 100), None);
        assert_eq!(st.feed(EV_ABS, ABS_MT_SLOT, 1, 100), None);
        assert_eq!(st.feed(EV_ABS, ABS_MT_TRACKING_ID, 42, 100), None);
        assert_eq!(st.feed(EV_ABS, ABS_MT_POSITION_X, 1600, 100), None);
        assert_eq!(st.feed(EV_ABS, ABS_MT_POSITION_Y, 960, 100), None);

        let frame = st.feed(EV_SYN, SYN_REPORT, 0, 100).expect("commit frame");
        assert_eq!(
            frame.fingers,
            vec![
                Finger {
                    id: 41,
                    at: (2_500, 2_000)
                },
                Finger {
                    id: 42,
                    at: (5_000, 3_000)
                },
            ]
        );

        // Lift both fingers -> emits empty frame once
        assert_eq!(st.feed(EV_ABS, ABS_MT_SLOT, 0, 200), None);
        assert_eq!(st.feed(EV_ABS, ABS_MT_TRACKING_ID, -1, 200), None);
        assert_eq!(st.feed(EV_ABS, ABS_MT_SLOT, 1, 200), None);
        assert_eq!(st.feed(EV_ABS, ABS_MT_TRACKING_ID, -1, 200), None);
        let lift = st.feed(EV_SYN, SYN_REPORT, 0, 200).expect("lift frame");
        assert!(lift.fingers.is_empty());

        // Redundant SYN_REPORT does not emit anything
        assert_eq!(st.feed(EV_SYN, SYN_REPORT, 0, 300), None);
    }

    #[test]
    fn syn_dropped_releases_active_fingers() {
        let mut st = MtState::new(test_geometry());
        st.feed(EV_ABS, ABS_MT_SLOT, 0, 10);
        st.feed(EV_ABS, ABS_MT_TRACKING_ID, 7, 10);
        st.feed(EV_ABS, ABS_MT_POSITION_X, 1600, 10);
        st.feed(EV_ABS, ABS_MT_POSITION_Y, 960, 10);
        assert!(st.feed(EV_SYN, SYN_REPORT, 0, 10).is_some());

        let dropped = st
            .feed(EV_SYN, SYN_DROPPED, 0, 20)
            .expect("drop lifts fingers");
        assert!(dropped.fingers.is_empty());
        assert_eq!(st.feed(EV_SYN, SYN_DROPPED, 0, 30), None);
    }

    #[test]
    fn falls_back_when_resolution_is_zero() {
        let geo = PadGeometry {
            x: Axis {
                min: -100,
                max: 900,
                resolution: 0,
            },
            y: Axis {
                min: 0,
                max: 500,
                resolution: 0,
            },
        };
        assert_eq!(
            geo.size_100th_mm(),
            (FALLBACK_WIDTH_100TH_MM, FALLBACK_HEIGHT_100TH_MM)
        );
        assert_eq!(
            geo.point_100th_mm(400, 250),
            (FALLBACK_WIDTH_100TH_MM / 2, FALLBACK_HEIGHT_100TH_MM / 2)
        );
    }
}
