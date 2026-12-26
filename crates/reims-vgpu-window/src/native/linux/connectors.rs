//! The refresh rates a screen's DRM connector lists at the screen's size, for a screen SDL lists
//! no rate of but its own: on Wayland (and X11 through XWayland) SDL gives a screen's current rate
//! alone (`super::super::sdl_thread`'s `ui::host_screen`), and the rates of the screen a
//! borderless window fills are those its display offers its guest (`crate::screens`).
//!
//! **A plain read.** Each DRM card's primary node (`/dev/dri/card*`) is opened read-only, and read
//! with two ioctls: `DRM_IOCTL_MODE_GETRESOURCES` for its connectors' ids, and
//! `DRM_IOCTL_MODE_GETCONNECTOR` for each connector's status and modes, asked with room for
//! [`MODES_ROOM`] modes. The kernel probes the display again only for a `GETCONNECTOR` that asks
//! for no modes (`drm_mode_getconnector`); this one always asks for room, so it reads the list the
//! compositor's last probe left. A connector that lists more modes than the room is read as
//! listing none. Opening a card no compositor holds makes this read its DRM master while the card
//! is open, as any opener of a primary node is; each card is closed once read.
//!
//! **Only a card with a screen is opened** ([`cards`]). Opening a card may wake it: amdgpu's open
//! resumes a laptop's second GPU that sleeps, and one whose driver hangs can hold the open for
//! good. So each connector's `status` under `/sys/class/drm` is read first, and a card none of
//! whose connectors says `connected` stays closed, as it has no connector to be the screen's. The
//! file gives the status the kernel keeps of its last probe, the one `GETCONNECTOR` answers with:
//! its read takes no lock of the card's, asks its driver nothing and wakes nothing (**read** in
//! Linux 7.0: `status_show`, `drm_sysfs.c`; `amdgpu_driver_open_kms`, `amdgpu_kms.c`). A card
//! `/sys` does not tell of is opened.
//!
//! **The match** ([`rates_of`]): the screen's connector is the one connected connector, of every
//! card, that lists a mode of the screen's pixels within [`RATE_SLACK_HZ`] of its rate, and its
//! rates are those of its modes of that size, interlaced ones left out. A screen turned a quarter
//! keeps its mode, so its size is matched the other way round ([`own_way`]). Where none does, more
//! than one does (two screens of one model at one mode), or a card cannot be opened or read, there
//! is no answer, and the screen lists its own rate alone: a screen is never offered another's. A
//! card whose driver sets no modes has no connector to be the screen's, and is passed over
//! ([`has_connectors`]): a GPU for compute alone, or NVIDIA's with its mode setting off.

use std::fs::File;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};

use crate::screens::screen_rates;

/// The most modes a connector's read takes.
const MODES_ROOM: usize = 256;

/// How far, in Hz, a connector's mode's rate may be from the screen's for the mode to be the
/// screen's: the guest's kexts' tolerance, within which two rates are one mode to them.
const RATE_SLACK_HZ: f64 = 0.5;

/// `DRM_IOCTL_MODE_GETRESOURCES`: `_IOWR('d', 0xA0, struct drm_mode_card_res)`.
const GET_RESOURCES: u32 = iowr(0xA0, size_of::<CardRes>());
/// `DRM_IOCTL_MODE_GETCONNECTOR`: `_IOWR('d', 0xA7, struct drm_mode_get_connector)`.
const GET_CONNECTOR: u32 = iowr(0xA7, size_of::<GetConnector>());
/// `DRM_MODE_CONNECTED`.
const CONNECTED: u32 = 1;
/// `DRM_MODE_FLAG_INTERLACE` and `DRM_MODE_FLAG_DBLSCAN`.
const INTERLACE: u32 = 1 << 4;
const DBLSCAN: u32 = 1 << 5;

// The kernel's sizes of the three records (`include/uapi/drm/drm_mode.h`).
const _: () = assert!(
    size_of::<CardRes>() == 64 && size_of::<GetConnector>() == 80 && size_of::<ModeInfo>() == 68
);

/// `_IOWR('d', nr, size)`.
const fn iowr(nr: u32, size: usize) -> u32 {
    // An ioctl argument's size, below 2^14.
    (3 << 30) | ((size as u32) << 16) | ((b'd' as u32) << 8) | nr
}

/// `struct drm_mode_card_res`.
#[repr(C)]
#[derive(Default)]
struct CardRes {
    fb_id_ptr: u64,
    crtc_id_ptr: u64,
    connector_id_ptr: u64,
    encoder_id_ptr: u64,
    count_fbs: u32,
    count_crtcs: u32,
    count_connectors: u32,
    count_encoders: u32,
    min_width: u32,
    max_width: u32,
    min_height: u32,
    max_height: u32,
}

/// `struct drm_mode_get_connector`.
#[repr(C)]
#[derive(Default)]
struct GetConnector {
    encoders_ptr: u64,
    modes_ptr: u64,
    props_ptr: u64,
    prop_values_ptr: u64,
    count_modes: u32,
    count_props: u32,
    count_encoders: u32,
    encoder_id: u32,
    connector_id: u32,
    connector_type: u32,
    connector_type_id: u32,
    connection: u32,
    mm_width: u32,
    mm_height: u32,
    subpixel: u32,
    pad: u32,
}

/// `struct drm_mode_modeinfo`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ModeInfo {
    clock: u32,
    hdisplay: u16,
    hsync_start: u16,
    hsync_end: u16,
    htotal: u16,
    hskew: u16,
    vdisplay: u16,
    vsync_start: u16,
    vsync_end: u16,
    vtotal: u16,
    vscan: u16,
    vrefresh: u32,
    flags: u32,
    kind: u32,
    name: [u8; 32],
}

/// A connector's mode: its pixels, its rate in Hz, and whether it is interlaced.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Mode {
    pixels: (u32, u32),
    hz: f64,
    interlaced: bool,
}

impl Mode {
    /// The mode `info` is: its rate its pixel clock over its frame's pixels, a double-scanned or
    /// multi-scanned mode's frame counted at its lines' scans; `None` for a frame of no pixels.
    fn of(info: &ModeInfo) -> Option<Mode> {
        let mut frame = f64::from(info.htotal) * f64::from(info.vtotal);
        if info.flags & DBLSCAN != 0 {
            frame *= 2.0;
        }
        if info.vscan > 1 {
            frame *= f64::from(info.vscan);
        }
        (frame > 0.0).then(|| Mode {
            pixels: (u32::from(info.hdisplay), u32::from(info.vdisplay)),
            hz: f64::from(info.clock) * 1000.0 / frame,
            interlaced: info.flags & INTERLACE != 0,
        })
    }
}

/// The rates, in Hz, the screen's connector lists at `pixels`, for a screen of `pixels` at `hz`
/// (the module doc), its size the other way round where it is `turned` ([`own_way`]): `None` where
/// no connector, or more than one, is the screen's, or a card cannot be read.
pub(crate) fn connector_rates(pixels: (u32, u32), turned: bool, hz: f64) -> Option<Vec<f64>> {
    rates_of(&connected()?, own_way(pixels, turned), hz)
}

/// `pixels`, a screen's as the compositor shows it, the way its connector's modes have them: the
/// other way round where the screen is `turned` a quarter, as a turned screen keeps its mode.
fn own_way(pixels: (u32, u32), turned: bool) -> (u32, u32) {
    if turned { (pixels.1, pixels.0) } else { pixels }
}

/// The rates of the one connector of `connectors` that lists a mode of `pixels` within
/// [`RATE_SLACK_HZ`] of `hz`, at `pixels`; `None` where none or more than one does.
fn rates_of(connectors: &[Vec<Mode>], pixels: (u32, u32), hz: f64) -> Option<Vec<f64>> {
    let at_size = |modes: &[Mode]| -> Vec<Mode> {
        let at = modes.iter().filter(|m| m.pixels == pixels && !m.interlaced);
        at.copied().collect()
    };
    let mut theirs = (connectors.iter().map(|modes| at_size(modes)))
        .filter(|modes| modes.iter().any(|m| (m.hz - hz).abs() <= RATE_SLACK_HZ));
    let only = theirs.next()?;
    if theirs.next().is_some() {
        return None;
    }
    Some(screen_rates(pixels, only.iter().map(|m| (m.pixels, m.hz))))
}

/// The modes of every connected connector of every DRM card; `None` where a card that may have
/// one cannot be opened or read.
fn connected() -> Option<Vec<Vec<Mode>>> {
    let mut connectors = Vec::new();
    for card in cards(Path::new("/dev/dri"), Path::new("/sys/class/drm"))? {
        connectors.extend(card_connectors(&File::open(card).ok()?)?);
    }
    Some(connectors)
}

/// The primary nodes in `dri` of the cards that may have a connected connector, by what `sys`,
/// the kernel's `/sys/class/drm`, says of each ([`may_be_connected`]).
fn cards(dri: &Path, sys: &Path) -> Option<Vec<PathBuf>> {
    let mut cards = Vec::new();
    for entry in std::fs::read_dir(dri).ok()? {
        let name = entry.ok()?.file_name();
        let card = name.to_string_lossy();
        if card.starts_with("card") && may_be_connected(sys, &card) != Some(false) {
            cards.push(dri.join(&name));
        }
    }
    Some(cards)
}

/// Whether a connector of `card` (`cardN`) says `connected` in its `sys/cardN-*/status`; `None`
/// where `sys` has no such card, or it or a connector's status cannot be read.
fn may_be_connected(sys: &Path, card: &str) -> Option<bool> {
    let theirs = format!("{card}-");
    let (mut listed, mut connected) = (false, false);
    for entry in std::fs::read_dir(sys).ok()? {
        let name = entry.ok()?.file_name();
        let name = name.to_string_lossy();
        listed |= name == card;
        if name.starts_with(&theirs) {
            let status = std::fs::read_to_string(sys.join(&*name).join("status")).ok()?;
            connected |= status.trim_end() == "connected";
        }
    }
    listed.then_some(connected)
}

/// The modes of each connected connector of `card`, a primary node opened read-only.
fn card_connectors(card: &File) -> Option<Vec<Vec<Mode>>> {
    let fd = card.as_raw_fd();
    let mut res = CardRes::default();
    if !has_connectors(ioctl(fd, GET_RESOURCES, &mut res))? {
        return Some(Vec::new());
    }
    let mut ids = vec![0u32; usize::try_from(res.count_connectors).ok()?];
    let mut res = CardRes {
        connector_id_ptr: address(ids.as_mut_ptr())?,
        count_connectors: u32::try_from(ids.len()).ok()?,
        ..CardRes::default()
    };
    ioctl(fd, GET_RESOURCES, &mut res).ok()?;
    // Connectors that came between the two reads are left out.
    ids.truncate(usize::try_from(res.count_connectors).ok()?);
    let mut connectors = Vec::new();
    for id in ids {
        let mut infos = vec![ModeInfo::default(); MODES_ROOM];
        let mut connector = GetConnector {
            modes_ptr: address(infos.as_mut_ptr())?,
            count_modes: u32::try_from(MODES_ROOM).ok()?,
            connector_id: id,
            ..GetConnector::default()
        };
        ioctl(fd, GET_CONNECTOR, &mut connector).ok()?;
        let count = usize::try_from(connector.count_modes).ok()?;
        if connector.connection == CONNECTED && count <= MODES_ROOM {
            connectors.push(infos[..count].iter().filter_map(Mode::of).collect());
        }
    }
    Some(connectors)
}

/// Whether a card has connectors to read, by what its first [`GET_RESOURCES`] answered: not one
/// whose driver sets no modes, which the kernel answers `EOPNOTSUPP` before the driver sees the
/// call (`drm_mode_getresources`, `DRIVER_MODESET`); `None` where the card cannot be read, which
/// says nothing of its connectors.
fn has_connectors(resources: Result<(), Option<i32>>) -> Option<bool> {
    match resources {
        Ok(()) => Some(true),
        Err(Some(libc::EOPNOTSUPP)) => Some(false),
        Err(_) => None,
    }
}

/// `pointer`'s address, as the kernel's `__u64` takes it.
fn address<T>(pointer: *mut T) -> Option<u64> {
    u64::try_from(pointer.addr()).ok()
}

/// `ioctl(fd, request, arg)`, again where a signal or the driver interrupted it, as libdrm's
/// `drmIoctl` does; its `errno` where it failed.
fn ioctl<T>(fd: std::ffi::c_int, request: u32, arg: &mut T) -> Result<(), Option<i32>> {
    loop {
        // SAFETY: `request` is a DRM read whose argument is a `T` (its size is in `request`), and
        // the pointers `arg` carries are to buffers of the room it names, alive for the call.
        let r = unsafe { libc::ioctl(fd, libc::Ioctl::from(request), std::ptr::from_mut(arg)) };
        if r == 0 {
            return Ok(());
        }
        let error = std::io::Error::last_os_error().raw_os_error();
        if error != Some(libc::EINTR) && error != Some(libc::EAGAIN) {
            return Err(error);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A card whose driver sets no modes takes no other card's connectors away: its first read
    /// answers `EOPNOTSUPP`, and it has none. A card that cannot be read may hold the screen's
    /// connector, so it still ends the read
    #[test]
    fn a_card_that_sets_no_modes_has_no_connectors() {
        assert_eq!(has_connectors(Ok(())), Some(true));
        assert_eq!(has_connectors(Err(Some(libc::EOPNOTSUPP))), Some(false));
        for error in [Some(libc::EACCES), Some(libc::ENODEV), None] {
            assert_eq!(has_connectors(Err(error)), None, "{error:?}");
        }
        // A file that is no card answers `ENOTTY`.
        assert!(card_connectors(&File::open("/dev/null").unwrap()).is_none());
    }

    /// Only the cards `/sys` tells of a connected connector of are opened, and those it does not
    /// tell of: not one whose connectors are all disconnected, a laptop's second GPU that sleeps
    /// or one whose driver hangs, nor one with none. A card's number is read whole: card1's
    /// screen is not card10's, nor the other way round
    #[test]
    fn a_card_with_no_connected_connector_is_not_opened() {
        let dir = std::env::temp_dir().join(format!("rvg-cards-{}", std::process::id()));
        let (dri, sys) = (dir.join("dri"), dir.join("drm"));
        std::fs::create_dir_all(&dri).unwrap();
        for node in [
            "by-path",
            "card0",
            "card1",
            "card10",
            "card2",
            "card3",
            "card4",
            "renderD128",
        ] {
            std::fs::write(dri.join(node), "").unwrap();
        }
        for card in ["card0", "card1", "card10", "card2", "card4", "renderD128"] {
            std::fs::create_dir_all(sys.join(card)).unwrap();
        }
        for (connector, status) in [
            ("card0-DP-1", "disconnected"),
            ("card0-eDP-1", "connected"),
            ("card1-DP-1", "disconnected"),
            ("card1-Writeback-1", "unknown"),
            ("card10-HDMI-A-1", "connected"),
        ] {
            std::fs::create_dir_all(sys.join(connector)).unwrap();
            std::fs::write(sys.join(connector).join("status"), format!("{status}\n")).unwrap();
        }
        // A connector whose status is gone.
        std::fs::create_dir_all(sys.join("card4-DP-1")).unwrap();
        let mut opened = cards(&dri, &sys).unwrap();
        opened.sort();
        // card2 has no connector, and card3 is not in `/sys`.
        let expected = ["card0", "card10", "card3", "card4"];
        assert_eq!(opened, expected.map(|card| dri.join(card)));
        // Where `/sys` cannot be read, every card is.
        assert_eq!(cards(&dri, &dir.join("none")).unwrap().len(), 6);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Modes as `drm_mode_modeinfo` gives them: pixels, htotal, vtotal, clock in kHz and flags.
    fn modes(read: &[(u16, u16, u16, u16, u32, u32)]) -> Vec<Mode> {
        let info = |&(hdisplay, vdisplay, htotal, vtotal, clock, flags)| ModeInfo {
            hdisplay,
            vdisplay,
            htotal,
            vtotal,
            clock,
            flags,
            ..ModeInfo::default()
        };
        read.iter().map(info).filter_map(|i| Mode::of(&i)).collect()
    }

    /// An RTX 5080 Laptop's eDP-1 panel (card1, NVIDIA 615.71.09), read 2026-12-03.
    fn laptop_edp() -> Vec<Mode> {
        modes(&[
            (3840, 2400, 4000, 2560, 614400, 9),
            (3840, 2400, 4000, 2560, 1228800, 10),
        ])
    }

    /// An Iris Xe host's two HDMI connectors (card0 HDMI-A-2, card1 HDMI-A-1, i915), their modes
    /// at 3840 × 2160 and 2880 × 1800, and card0's at 2560 × 1440, read 2026-12-03: two screens
    /// of one model, each listing those sizes.
    fn two_hdmi_screens() -> [Vec<Mode>; 2] {
        let card0 = modes(&[
            (3840, 2160, 4120, 2205, 545010, 9),
            (3840, 2160, 4400, 2250, 594000, 5),
            (3840, 2160, 4400, 2250, 593410, 5),
            (3840, 2160, 5280, 2250, 594000, 5),
            (3840, 2160, 4400, 2250, 297000, 9),
            (3840, 2160, 4400, 2250, 296700, 5),
            (3840, 2160, 5280, 2250, 297000, 5),
            (3840, 2160, 5500, 2250, 296700, 5),
            (2880, 1800, 3040, 1846, 336720, 9),
            (2560, 1440, 2656, 1491, 570250, 9),
        ]);
        let card1 = modes(&[
            (3840, 2160, 4120, 2205, 545010, 9),
            (3840, 2160, 4400, 2250, 594000, 5),
            (3840, 2160, 4400, 2250, 593407, 5),
            (3840, 2160, 5280, 2250, 594000, 5),
            (3840, 2160, 4400, 2250, 297000, 5),
            (3840, 2160, 5500, 2250, 296703, 5),
            (2880, 1800, 3040, 1846, 336720, 9),
        ]);
        [card0, card1]
    }

    /// The rates rounded to the millihertz.
    fn mhz(rates: Option<Vec<f64>>) -> Option<Vec<u32>> {
        rates.map(|r| r.iter().map(|hz| (hz * 1000.0).round() as u32).collect())
    }

    /// A screen whose mode one connector lists takes that connector's rates at its size, highest
    /// first: the laptop's panel at 120 Hz lists 120 and 60, and so it does at 60
    #[test]
    fn a_screen_takes_the_rates_of_the_one_connector_listing_its_mode() {
        let panel = [laptop_edp()];
        assert_eq!(
            mhz(rates_of(&panel, (3840, 2400), 120.0)),
            Some(vec![120_000, 60_000])
        );
        assert_eq!(
            mhz(rates_of(&panel, (3840, 2400), 60.0)),
            Some(vec![120_000, 60_000])
        );
        let [card0, _] = two_hdmi_screens();
        assert_eq!(
            mhz(rates_of(&[card0], (3840, 2160), 60.0)),
            Some(vec![
                60_000, 59_993, 59_940, 50_000, 30_000, 29_970, 25_000, 23_976
            ])
        );
    }

    /// A screen turned a quarter takes the rates of its connector's modes, which list its size the
    /// other way round: a panel that lies stood up, and one that stands laid down. A size is never
    /// taken for the turned one unasked
    #[test]
    fn a_turned_screen_takes_its_connector_s_rates() {
        let lies = [laptop_edp()];
        let up = (2400, 3840);
        assert_eq!(
            mhz(rates_of(&lies, own_way(up, true), 120.0)),
            Some(vec![120_000, 60_000])
        );
        assert_eq!(rates_of(&lies, own_way(up, false), 120.0), None);
        assert_eq!(rates_of(&lies, own_way((3840, 2400), true), 120.0), None);
        // 800 × 1280 at 60 and 90 Hz, a handheld's panel, shown 1280 × 800.
        let stands = [modes(&[
            (800, 1280, 1000, 1400, 84000, 0),
            (800, 1280, 1000, 1400, 126000, 0),
        ])];
        assert_eq!(
            mhz(rates_of(&stands, own_way((1280, 800), true), 90.0)),
            Some(vec![90_000, 60_000])
        );
        assert_eq!(rates_of(&stands, own_way((1280, 800), false), 90.0), None);
    }

    /// Two connectors that list the screen's mode, as two screens of one model do, give no
    /// answer, nor does a mode no connector lists, at that size or that rate, or an interlaced
    /// one: the screen then lists its own rate alone
    #[test]
    fn two_connectors_listing_the_mode_or_none_give_no_rates() {
        let screens = two_hdmi_screens();
        assert_eq!(rates_of(&screens, (3840, 2160), 60.0), None);
        assert_eq!(rates_of(&screens, (2880, 1800), 60.0), None);
        // A size only card0's read here lists.
        assert_eq!(
            mhz(rates_of(&screens, (2560, 1440), 144.0)),
            Some(vec![143_999])
        );
        assert_eq!(rates_of(&screens, (1920, 1080), 60.0), None);
        // A size the panel does not list, at a rate it lists at another.
        assert_eq!(rates_of(&[laptop_edp()], (1920, 1200), 60.0), None);
        assert_eq!(rates_of(&[laptop_edp()], (3840, 2400), 144.0), None);
        // A size a row off the panel's is another size.
        assert_eq!(rates_of(&[laptop_edp()], (3840, 2401), 120.0), None);
        // A 1080i mode, as CEA-861 times it, asked at the rate its read gives it.
        let interlaced = modes(&[(1920, 1080, 2200, 1125, 74250, INTERLACE | 5)]);
        let hz = interlaced[0].hz;
        assert_eq!(rates_of(&[interlaced], (1920, 1080), hz), None);
        assert_eq!(rates_of(&[], (3840, 2400), 120.0), None);
    }
}
