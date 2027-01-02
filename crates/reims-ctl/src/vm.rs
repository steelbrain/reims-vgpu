//! A VM: its directory, and the settings in its `vm.toml`.
//!
//! A VM's directory holds its `vm.toml`, its disks (unless a disk was used in place),
//! `disk.starts` (what the guest's starts read, `crate::runtime::starts`), its firmware copies,
//! `qemu.pid` while QEMU runs, the QMP socket where the path is short enough, and `logs/`. The
//! registry (`vms.toml` in the config directory) lists each VM by its name and directory, so a VM
//! may live anywhere.
//!
//! A save writes `vm.toml` over the file as it is ([`Vm::save`]), so settings a newer reims-ctl
//! added stay, in their place and form, when an older one saves the VM.

use crate::host::Profile;
use crate::paths;
use crate::webcam::Webcam;
use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::net::Ipv4Addr;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

pub const CONFIG_FILE: &str = "vm.toml";

/// The settings an older reims-ctl wrote that this one reads past, and leaves out of a VM's next
/// save ([`Vm::save`]): apple-gfx's video acceleration, HiDPI and refresh rate, and an x86-64
/// VM's installer kind and SMC key, which settings held before 2026-10-12; and a VM's own QEMU,
/// an x86-64 VM's own accelerator, CPU and option ROM, and the keeping of its OpenCore image as
/// it was, which settings held from 2026-12-11 ([`RETIRED_PER_VM`]).
const RETIRED: [&str; 10] = [
    "video_acceleration",
    "display.hidpi",
    "display.refresh",
    "q35.installer_kind",
    "q35.osk",
    RETIRED_PER_VM[0],
    RETIRED_PER_VM[1],
    RETIRED_PER_VM[2],
    RETIRED_PER_VM[3],
    RETIRED_PER_VM[4],
];

/// The settings of a VM's own QEMU, accelerator, CPU, option ROM and OpenCore image that a
/// reims-ctl of 2026-12-11 wrote: no VM chooses these. Each VM runs the QEMU, accelerator, CPU
/// and ROM reims-ctl gives it, and a start keeps a raw OpenCore image of the user's own that
/// loads the guest's kexts, replacing only their files, and keeps an image it makes new: one in
/// the VM's directory there as [`crate::opencore::OLD_IMAGE`] or [`crate::opencore::OLD_QCOW2`],
/// by its format, and one elsewhere where it is ([`crate::opencore::renew_keeping`]). A
/// VM whose settings name any of them is told once, at the first run of a reims-ctl without
/// them ([`crate::migrate`], migration 7).
pub(crate) const RETIRED_PER_VM: [&str; 5] = [
    "qemu",
    "q35.accel",
    "q35.cpu",
    "q35.graphics_rom",
    "q35.keep_opencore",
];

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VmConfig {
    pub name: String,
    pub profile: Profile,
    /// Its vCPUs, all of its cores' threads together.
    pub cpus: u32,
    /// The threads of each of an x86-64 VM's cores, 1 or 2: `cpus` is that many times the cores.
    /// None, as every VM has where nobody chose it, lays `cpus` out by the host at each start
    /// ([`crate::create::cpu_layout`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threads_per_core: Option<u32>,
    pub memory_mib: u64,
    /// The system disk, relative to the VM's directory unless absolute.
    pub disk: PathBuf,
    #[serde(default)]
    pub disk_format: ImageFormat,
    /// How long `stop` waits for the guest to shut down before it powers the VM off; 0 for no
    /// limit ([`VmConfig::stop_timeout`]).
    #[serde(default = "default_stop_timeout")]
    pub stop_timeout_secs: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_args: Vec<String>,
    /// Whether the guest is given the host's Wi-Fi and Bluetooth ([`crate::wireless`]); saved
    /// only when on.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub wireless: bool,
    /// The host's camera the guest is given while the VM runs ([`crate::webcam`]); saved only when
    /// it is not off.
    #[serde(default, skip_serializing_if = "Webcam::is_off")]
    pub webcam: Webcam,
    /// The guest's graphics device ([`VmConfig::graphics`]): None, as settings an older
    /// reims-ctl saved may have it, is reims-vgpu's own device, the default. A create saves it
    /// by name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graphics: Option<Graphics>,
    #[serde(default)]
    pub display: Display,
    #[serde(default)]
    pub gpu: Gpu,
    #[serde(default)]
    pub audio: Audio,
    #[serde(default)]
    pub network: Network,
    #[serde(default)]
    pub logs: Logs,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub q35: Option<Q35>,
    /// An arm64 VM's own settings ([`crate::host::Profile::VmappleArm64`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vmapple: Option<Vmapple>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra_env: BTreeMap<String, String>,
    /// The host's USB devices the guest is given while the VM runs (usb.rs), on Linux hosts.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub usb: Vec<UsbDevice>,
    /// The host's whole disks the guest is given while the VM runs (disks.rs), x86-64 VMs' on
    /// Linux hosts: `[[host_disk]]` tables.
    #[serde(default, rename = "host_disk", skip_serializing_if = "Vec::is_empty")]
    pub host_disks: Vec<HostDiskChoice>,
}

fn default_stop_timeout() -> u64 {
    DEFAULT_STOP_TIMEOUT.as_secs()
}

/// How long `stop` waits for the guest by default.
pub const DEFAULT_STOP_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(90);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ImageFormat {
    #[default]
    Qcow2,
    Raw,
}

impl ImageFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            ImageFormat::Qcow2 => "qcow2",
            ImageFormat::Raw => "raw",
        }
    }

    /// The extension reims-ctl gives the file of an image it copies in this format.
    pub fn ext(self) -> &'static str {
        match self {
            ImageFormat::Qcow2 => "qcow2",
            ImageFormat::Raw => "img",
        }
    }

    /// The format of the image at `path`, from its first bytes: qcow2's magic, else raw.
    pub fn detect(path: &Path) -> Result<ImageFormat> {
        use std::io::Read;
        let mut magic = [0u8; 4];
        let mut f =
            std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
        let n = f.read(&mut magic)?;
        Ok(if n == 4 && magic == *b"QFI\xfb" {
            ImageFormat::Qcow2
        } else {
            ImageFormat::Raw
        })
    }

    /// The bytes the guest's disk of the image at `path`, in this format, holds: a qcow2 image's
    /// virtual size, from its header, or a raw image's length.
    pub fn guest_bytes(self, path: &Path) -> Result<u64> {
        match self {
            ImageFormat::Qcow2 => {
                use std::io::Read;
                let mut h = [0u8; 32];
                std::fs::File::open(path)
                    .and_then(|mut f| f.read_exact(&mut h))
                    .with_context(|| format!("read {}", path.display()))?;
                if h[..4] != *b"QFI\xfb" {
                    bail!("{} is not a qcow2 image", path.display());
                }
                Ok(u64::from_be_bytes(h[24..32].try_into()?))
            }
            ImageFormat::Raw => Ok(std::fs::metadata(path)
                .with_context(|| format!("read {}", path.display()))?
                .len()),
        }
    }
}

/// The version in the header of the qcow2 image at `path`, its 4 bytes after the magic, big-endian
/// (QEMU's docs/interop/qcow2.txt): 2 or 3. None where the file is no qcow2 image or its header
/// doesn't read.
pub fn qcow2_version(path: &Path) -> Option<u32> {
    use std::io::Read;
    let mut h = [0u8; 8];
    std::fs::File::open(path)
        .and_then(|mut f| f.read_exact(&mut h))
        .ok()?;
    if h[..4] != *b"QFI\xfb" {
        return None;
    }
    Some(u32::from_be_bytes([h[4], h[5], h[6], h[7]]))
}

/// The guest's graphics device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Graphics {
    /// reims-vgpu's own GPU device, QEMU's `reims-graphics-pci`: the guest drives it with
    /// reims-vgpu's kexts, which reims-ctl puts in the VM's OpenCore image
    /// ([`crate::prebuilt`]), on the VM's displays ([`Display`]), each in a window of the
    /// library's. The default. Settings an older reims-ctl saved for apple-gfx, Apple's
    /// paravirtualized GPU, which reims-vgpu no longer has, read as it (a start makes their
    /// OpenCore image again for it, [`crate::runtime::prepare`]).
    #[default]
    #[serde(alias = "apple-gfx")]
    ReimsVgpu,
    /// QEMU's VMware SVGA II: one display, the firmware's framebuffer, with no GPU acceleration
    /// (macOS has no driver for the device), in QEMU's own window.
    VmwareSvga,
}

impl Graphics {
    pub const ALL: [Graphics; 2] = [Graphics::ReimsVgpu, Graphics::VmwareSvga];

    pub fn id(self) -> &'static str {
        match self {
            Graphics::ReimsVgpu => "reims-vgpu",
            Graphics::VmwareSvga => "vmware-svga",
        }
    }

    /// Its name, short, for `list`.
    pub fn name(self) -> &'static str {
        match self {
            Graphics::ReimsVgpu => "reims-vgpu",
            Graphics::VmwareSvga => "VMware SVGA",
        }
    }

    /// Its name for the interface's choice and `show`.
    pub fn describe(self) -> &'static str {
        match self {
            Graphics::ReimsVgpu => "reims-vgpu, with macOS drivers",
            Graphics::VmwareSvga => "VMware SVGA, no acceleration",
        }
    }

    pub fn parse(s: &str) -> Result<Graphics> {
        Graphics::ALL
            .into_iter()
            .find(|g| g.id() == s.trim())
            .with_context(|| format!("graphics is reims-vgpu or vmware-svga, not {s:?}"))
    }

    /// Whether the library runs the device, and draws its displays in their windows.
    pub fn library(self) -> bool {
        self != Graphics::VmwareSvga
    }
}

/// The controller an x86-64 VM's system disk is on, which its settings choose.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DiskController {
    /// A SATA disk on ICH9's AHCI controller, at [`Q35::disk_port`]: the disk of a VM whose
    /// settings choose it, and of one whose settings name no controller, as those of every VM
    /// made before NVMe was the default do, until a start moves it to NVMe
    /// ([`Q35::moves_to_nvme`]).
    #[default]
    Ahci,
    /// An NVMe controller of its own, at slot 10: the disk of every VM reims-ctl makes, whose
    /// settings name it. macOS's Recovery and installer find a new disk on it as on SATA, and an
    /// installed macOS finds its APFS container on either controller.
    Nvme,
    /// A virtio-blk device of its own, at slot 6, which macOS's AppleVirtIO drives. An installed
    /// macOS 26 starts from its APFS container there (docs/qemu.md, "x86-64 macOS guests: the
    /// disk on virtio"); whether macOS 11 to 15 do, and whether macOS's Recovery and installer
    /// find a new disk on it, was not checked.
    Virtio,
}

impl DiskController {
    pub const ALL: [DiskController; 3] = [
        DiskController::Ahci,
        DiskController::Nvme,
        DiskController::Virtio,
    ];

    pub fn id(self) -> &'static str {
        match self {
            DiskController::Ahci => "ahci",
            DiskController::Nvme => "nvme",
            DiskController::Virtio => "virtio",
        }
    }

    pub fn describe(self) -> &'static str {
        match self {
            DiskController::Ahci => "SATA",
            DiskController::Nvme => "NVMe",
            DiskController::Virtio => "virtio",
        }
    }

    pub fn parse(s: &str) -> Result<DiskController> {
        DiskController::ALL
            .into_iter()
            .find(|d| d.id() == s.trim())
            .with_context(|| format!("the disk controller is ahci, nvme or virtio, not {s:?}"))
    }
}

/// reims-vgpu's displays, one by default and up to [`DISPLAYS_MAX`], each in a window of its own:
/// each window opens at its display's size of the resolution ([`Display::window_sizes`]), or keeps
/// its display's shape of it ([`WindowSize::Shape`]), and keeps the size the person gives it,
/// which its display follows, at the refresh rate of the host
/// screen it is on, or at the VM's own refresh rate ([`Display::refresh_rate`]). The guest starts
/// a HiDPI desktop by itself on a display whose window is at least 3840 pixels wide, and offers one
/// in its Displays settings from 2880 (the kext's HiDPI modes, whose pixels halve exactly: the
/// guest is offered the window's pixels, the width rounded down to a multiple of 16 and the height
/// to even). The count an older reims-ctl saved for apple-gfx's displays comes back as
/// reims-vgpu's ([`saved_display_count`]); its HiDPI and refresh rate are read past, and left out
/// of the next save, as is the `capture` an older reims-ctl saved, a setting the windows no longer
/// have.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Display {
    /// The displays, 1 to [`DISPLAYS_MAX`], each in a window of its own; saved only above 1, so
    /// a VM of one display saves as one before the setting did.
    #[serde(
        skip_serializing_if = "Display::is_one",
        deserialize_with = "saved_display_count"
    )]
    pub count: u32,
    /// The size each window opens at, `<width>x<height>`, or the shape it keeps,
    /// `<width>:<height>` ([`WindowSize`]): one for every display, or one for each display,
    /// comma-separated, in the displays' order.
    pub resolution: String,
    /// Borderless windows that fill their screens: every display's.
    pub borderless: bool,
    /// The one refresh rate, in hertz, 1 to [`REFRESH_RATE_MAX_HZ`], that every display offers
    /// the guest each of its sizes at, titled or borderless, and no other; at most the rate of
    /// the host screen its window is on, which a higher one is lowered to (the library's
    /// `REIMS_VGPU_WINDOW_REFRESH_RATE`). None, the default, which is not saved: a titled
    /// window's display offers the rate of the screen it opened on, and a borderless one's the
    /// rates of the screen it fills. Its key is `refresh_rate`, a key of its own: the `refresh`
    /// an older reims-ctl saved for apple-gfx is retired ([`RETIRED`]), read past and left out
    /// of the next save, and never sets it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub refresh_rate: Option<f64>,
}

/// The highest refresh rate a VM's displays take, in hertz ([`Display::refresh_rate`]), the
/// library's own top for `REIMS_VGPU_WINDOW_REFRESH_RATE`.
pub const REFRESH_RATE_MAX_HZ: f64 = 1000.0;

/// The most displays reims-vgpu's device takes (the device's `RGFX_DISPLAYS_MAX`, QEMU's
/// `displays` property's top).
pub const DISPLAYS_MAX: u32 = 4;

/// The display count a VM's settings saved: an older reims-ctl saved apple-gfx's, 1 to 8, which
/// comes back as reims-vgpu's, one above [`DISPLAYS_MAX`] as its most.
fn saved_display_count<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> std::result::Result<u32, D::Error> {
    let n = u32::deserialize(d)?;
    Ok(if (DISPLAYS_MAX + 1..=8).contains(&n) {
        DISPLAYS_MAX
    } else {
        n
    })
}

impl Default for Display {
    fn default() -> Display {
        Display {
            count: 1,
            resolution: "1920x1080".into(),
            borderless: false,
            refresh_rate: None,
        }
    }
}

impl Display {
    fn is_one(count: &u32) -> bool {
        *count == 1
    }

    /// The `displays` reims-vgpu's device is given: none for one, the device's own, which a
    /// QEMU built before the property takes.
    pub fn qemu_displays(&self) -> Option<u32> {
        (self.count != 1).then_some(self.count)
    }

    /// What each of reims-vgpu's windows opens at, display i's at i, from the resolution: one size
    /// or shape for every display, or a comma-separated list of one for each ([`WindowSize`]). A
    /// size is in the host's points (a guest point per host point), shrunk to fit the screen,
    /// which its guest takes in pixels and follows: measured on a Linux desktop at 2.1x, 1280x720
    /// opened 1280x720 points and the guest ran 2688x1512. On a headless start, each display's
    /// mode is its size, or its shape's opening size. An error for an entry that is neither, a
    /// shape refused ([`parse_window_size`]), or a list of another count than the displays.
    pub fn window_sizes(&self) -> Result<Vec<WindowSize>> {
        let sizes = (self.resolution.split(','))
            .map(|s| parse_window_size(s.trim()))
            .collect::<Result<Vec<_>>>()?;
        let count = self.count.max(1) as usize;
        match sizes.len() {
            1 => Ok(vec![sizes[0]; count]),
            n if n == count => Ok(sizes),
            n => bail!(
                "the resolution gives {n} sizes for {count} display{}: give one size or shape for \
                 every display, or one for each display, comma-separated, as 2560x1440,16:9",
                if count == 1 { "" } else { "s" }
            ),
        }
    }

    /// The device's `resolution`, from [`Display::window_sizes`]: none where every display opens
    /// at the device's own 1920x1080, as a QEMU built before the property takes; one size or
    /// shape where every display has it; else each display's, comma-separated, which QEMU's line
    /// writes with each comma doubled ([`crate::qemu::opt`]). None for a resolution reims-ctl does
    /// not take.
    pub fn qemu_resolution(&self) -> Option<String> {
        self.qemu_resolution_of(self.count.max(1))
    }

    /// [`Self::qemu_resolution`] for a device of `displays` displays, at least the VM's: those
    /// past the VM's count, plugged in only while it runs ([`Self::qemu_connected`]), open at
    /// display 0's size.
    pub fn qemu_resolution_of(&self, displays: u32) -> Option<String> {
        let mut sizes = self.window_sizes().ok()?;
        if sizes.iter().all(|s| *s == sizes[0]) {
            (sizes[0] != WindowSize::Size(1920, 1080)).then(|| sizes[0].named())
        } else {
            sizes.resize(sizes.len().max(displays as usize), sizes[0]);
            Some(
                sizes
                    .iter()
                    .map(|s| s.named())
                    .collect::<Vec<_>>()
                    .join(","),
            )
        }
    }

    /// The device's `connected` on an x86-64 VM, whose device has [`DISPLAYS_MAX`] displays with
    /// a connected state: the VM's count plugged in at its start, display i where bit i is set.
    /// `reims-ctl displays NAME --connect N` plugs another in while it runs, and `--disconnect N`
    /// unplugs one, for that run alone.
    pub fn qemu_connected(&self) -> u32 {
        (1 << self.count.clamp(1, DISPLAYS_MAX)) - 1
    }

    /// [`Display::check`], and more than one display refused on VMware SVGA, which has one. A
    /// count kept from reims-vgpu waits unused on VMware SVGA, as the resolution does, so only
    /// a count given with it is checked so.
    pub fn check_on(&self, graphics: Graphics) -> Result<()> {
        self.check()?;
        if graphics == Graphics::VmwareSvga && self.count > 1 {
            bail!(
                "VMware SVGA has one display; more displays take reims-vgpu's own device \
                 (--graphics reims-vgpu)"
            );
        }
        Ok(())
    }

    pub fn check(&self) -> Result<()> {
        if !(1..=DISPLAYS_MAX).contains(&self.count) {
            bail!("a VM has 1 to {DISPLAYS_MAX} displays, not {}", self.count);
        }
        if let Some(hz) = self.refresh_rate {
            check_refresh_rate(hz)?;
        }
        self.window_sizes().map(|_| ())
    }
}

/// A refresh rate as `--refresh-rate` and the interface take it: a number of hertz, 1 to
/// [`REFRESH_RATE_MAX_HZ`], such as 60 or 59.94; or `auto`, none ([`Display::refresh_rate`]).
pub fn parse_refresh_rate(s: &str) -> Result<Option<f64>> {
    let s = s.trim();
    if s.eq_ignore_ascii_case("auto") {
        return Ok(None);
    }
    let hz: f64 = s.parse().ok().with_context(|| {
        format!("a refresh rate is a number of hertz, such as 60 or 59.94, or auto, not {s:?}")
    })?;
    check_refresh_rate(hz)?;
    Ok(Some(hz))
}

/// An error for a refresh rate a VM does not take: 0, a negative one, one above
/// [`REFRESH_RATE_MAX_HZ`], or no number at all (NaN or an infinity).
fn check_refresh_rate(hz: f64) -> Result<()> {
    if !(1.0..=REFRESH_RATE_MAX_HZ).contains(&hz) {
        bail!("a refresh rate is 1 to {REFRESH_RATE_MAX_HZ} Hz, not {hz}");
    }
    Ok(())
}

/// What a display's window opens at, an entry of the resolution ([`parse_window_size`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowSize {
    /// `<width>x<height>`: the window opens at that size, and the person resizes it freely.
    Size(u32, u32),
    /// `<width>:<height>`, as written (16:10 stays 16:10, which is 8:5 reduced): the window keeps
    /// that shape. Every size the person drags it to is a whole number of the shape's steps
    /// ([`shape_step`]), so the guest is offered its pixels whole and fills it, and it opens at
    /// [`WindowSize::opening`]. The library's window does the keeping (reims-vgpu-window's
    /// `geometry::Shape`), as QEMU's `resolution` property gives it the shape; reims-ctl checks
    /// the shape as the library does, and links nothing of it.
    Shape(u32, u32),
}

/// The most pixels a shape's step may be either way ([`shape_step`]): the library's
/// `SHAPE_STEP_MAX`, past which it refuses the shape, as QEMU's `resolution` property does.
pub const SHAPE_STEP_MAX: u32 = 256;

/// The most rows a window of a shape opens at ([`WindowSize::opening`]): the library's
/// `SHAPE_DEFAULT_HEIGHT`.
pub const SHAPE_DEFAULT_HEIGHT: u32 = 1080;

/// The step of shape `a:b`: the least size of its ratio exactly that is a multiple of 16 pixels
/// wide and an even number high, the guest's modes being so; every size a window of the shape
/// takes is a whole number of them. 16:9 steps by 32x18, 16:10 by 16x10, 4:3 by 16x12, 64:27 by
/// 128x54 and 21:9 (7:3) by 112x48.
pub fn shape_step(a: u32, b: u32) -> (u32, u32) {
    let g = gcd(a, b).max(1);
    let (a, b) = (a / g, b / g);
    let lcm = |x: u32, y: u32| x / gcd(x, y) * y;
    let k = lcm(16 / gcd(a, 16), 2 / gcd(b, 2));
    (k * a, k * b)
}

/// The greatest common divisor of `a` and `b`.
fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

impl WindowSize {
    /// The entry as the resolution and QEMU's `resolution` property write it: `2560x1440`, or
    /// `16:9`.
    pub fn named(self) -> String {
        match self {
            WindowSize::Size(w, h) => format!("{w}x{h}"),
            WindowSize::Shape(a, b) => format!("{a}:{b}"),
        }
    }

    /// The size the window opens at: a size's own, or for a shape the largest of whole steps at
    /// most [`SHAPE_DEFAULT_HEIGHT`] high, one step at least (16:9 opens at 1920x1080, 16:10 at
    /// 1728x1080, 4:3 at 1440x1080, 21:9 at 2464x1056), which the window shrinks by whole steps to
    /// fit its screen.
    pub fn opening(self) -> (u32, u32) {
        match self {
            WindowSize::Size(w, h) => (w, h),
            WindowSize::Shape(a, b) => {
                let (w, h) = shape_step(a, b);
                let steps = (SHAPE_DEFAULT_HEIGHT / h).max(1);
                (w * steps, h * steps)
            }
        }
    }
}

/// An entry of the resolution: a size, `<width>x<height>` ([`parse_resolution`]), or a shape,
/// `<width>:<height>`, each side 1 to 65535. A shape whose step is more than [`SHAPE_STEP_MAX`]
/// pixels either way is refused (43:18, 3440x1440's, steps by 688x288), saying its reduced
/// ratio and the nearest shape that is not ([`nearest_shape`]).
pub fn parse_window_size(s: &str) -> Result<WindowSize> {
    let Some((a, b)) = s.split_once(':') else {
        let (w, h) = parse_resolution(s)?;
        return Ok(WindowSize::Size(w, h));
    };
    let side = |v: &str| {
        v.trim()
            .parse::<u32>()
            .ok()
            .filter(|v| (1..=65535).contains(v))
    };
    let (Some(a), Some(b)) = (side(a), side(b)) else {
        bail!("a shape is <width>:<height>, each 1 to 65535, as 16:9, not {s:?}");
    };
    let (w, h) = shape_step(a, b);
    if w > SHAPE_STEP_MAX || h > SHAPE_STEP_MAX {
        let g = gcd(a, b);
        let (a, b) = (a / g, b / g);
        let (p, q) = nearest_shape(a, b);
        let (pw, ph) = shape_step(p, q);
        bail!(
            "a window keeping {a}:{b} could take only sizes in whole steps of {w}x{h} pixels, and \
             a step is at most {SHAPE_STEP_MAX} pixels either way: the nearest shape that works is \
             {p}:{q}, in steps of {pw}x{ph}"
        );
    }
    Ok(WindowSize::Shape(a, b))
}

/// The shape nearest `a:b` whose step is at most [`SHAPE_STEP_MAX`] pixels either way, of sides
/// up to 64: the nearest ratio (by their logarithms' distance), then the smaller step. 43:18 has
/// 12:5, and 683:384 (1366x768's) has 16:9.
pub fn nearest_shape(a: u32, b: u32) -> (u32, u32) {
    let target = (f64::from(a) / f64::from(b)).ln();
    let mut best = ((1, 1), f64::INFINITY, u32::MAX);
    for p in 1..=64 {
        for q in 1..=64 {
            let (w, h) = shape_step(p, q);
            if gcd(p, q) != 1 || w > SHAPE_STEP_MAX || h > SHAPE_STEP_MAX {
                continue;
            }
            let off = ((f64::from(p) / f64::from(q)).ln() - target).abs();
            if off < best.1 || (off == best.1 && w.max(h) < best.2) {
                best = ((p, q), off, w.max(h));
            }
        }
    }
    best.0
}

/// A size of the resolution, `<width>x<height>`, each side 1 to 65535 pixels.
pub fn parse_resolution(s: &str) -> Result<(u32, u32)> {
    let (w, h) = s.split_once(['x', 'X']).with_context(|| {
        format!("resolution must be <width>x<height> or a shape, <width>:<height>, not {s:?}")
    })?;
    let w: u32 = w
        .trim()
        .parse()
        .with_context(|| format!("bad width in {s:?}"))?;
    let h: u32 = h
        .trim()
        .parse()
        .with_context(|| format!("bad height in {s:?}"))?;
    if !(1..=65535).contains(&w) || !(1..=65535).contains(&h) {
        bail!("each side of a resolution is 1 to 65535 pixels, not {s:?}");
    }
    Ok((w, h))
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Gpu {
    /// The Vulkan driver's manifest (ICD JSON) that reaches the GPU. Where [`Gpu::select`] is
    /// none, the loader is limited to it: `VK_DRIVER_FILES`, and each start finds it again first
    /// ([`crate::gpu`], "A VM's driver at its start"), as a driver update can move it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub driver_file: Option<PathBuf>,
    /// The GPU's PCI device ID, where its driver drives several GPUs: the loader keeps that GPU
    /// alone of the driver's where it is limited to [`Gpu::driver_file`],
    /// `VK_LOADER_DEVICE_ID_FILTER`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device_id: Option<u32>,
    /// The GPU's PCI vendor and device IDs in hex, `10de:2204`, which the loader lists first, its
    /// other GPUs of its driver kept: `MESA_VK_DEVICE_SELECT` and `VK_LOADER_DEVICE_SELECT`
    /// ([`crate::gpu`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub select: Option<String>,
    /// The GPU's PCI address, `0000:02:00.0`, where another GPU of its vendor and device IDs is
    /// on the host, which those IDs cannot tell from it: the GPU is then named by its address,
    /// `DRI_PRIME=pci-0000_02_00_0`, which Mesa's device-select layer and the library read
    /// ([`crate::gpu`], "Two GPUs of the same IDs").
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pci: Option<String>,
    /// The GPU's name, for display.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl Gpu {
    /// The vendor and device IDs [`Gpu::select`] names, where it names any.
    pub fn selected(&self) -> Result<Option<(u32, u32)>> {
        let Some(s) = self.select.as_deref() else {
            return Ok(None);
        };
        let hex = |x: &str| {
            (!x.is_empty() && x.len() <= 8 && x.bytes().all(|b| b.is_ascii_hexdigit()))
                .then(|| u32::from_str_radix(x, 16).ok())
                .flatten()
        };
        s.split_once(':')
            .and_then(|(v, d)| Some((hex(v)?, hex(d)?)))
            .map(Some)
            .with_context(|| format!("the GPU's select is vendor:device in hex, not {s:?}"))
    }

    /// `DRI_PRIME`'s value that names the GPU at [`Gpu::pci`], `pci-0000_02_00_0`, where it has
    /// an address: its domain, bus, device and function in hex, as `0000:02:00.0` gives them.
    pub fn dri_prime(&self) -> Result<Option<String>> {
        let Some(a) = self.pci.as_deref() else {
            return Ok(None);
        };
        let hex = |x: &str, len: usize| {
            let ok = x.len() == len && x.bytes().all(|b| b.is_ascii_hexdigit());
            ok.then(|| x.to_ascii_lowercase())
        };
        let parts = (|| {
            let (domain, rest) = a.split_once(':')?;
            let (bus, rest) = rest.split_once(':')?;
            let (device, function) = rest.split_once('.')?;
            let p = [(domain, 4), (bus, 2), (device, 2), (function, 1)];
            p.into_iter()
                .map(|(x, len)| hex(x, len))
                .collect::<Option<Vec<_>>>()
        })();
        let Some(parts) = parts else {
            bail!("the GPU's pci is its PCI address, 0000:02:00.0, not {a:?}");
        };
        Ok(Some(format!("pci-{}", parts.join("_"))))
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Audio {
    pub enabled: bool,
    /// QEMU's audio backend (`pipewire`, `pa`, `alsa`, `coreaudio`, `none`), used as named; by
    /// default, the first whose server or device answers at each start
    /// (`install::default_audio_backend`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    /// How the VM's microphone (the input stream) is routed on the host ([`AudioStream`]): the
    /// host's default device by default, the behaviour a VM with audio on has, so the setting adds
    /// to it and changes nothing on its own. [`AudioStream::Off`] is the user's choice, for the
    /// person's privacy, where the guest is to record silence.
    #[serde(default)]
    pub input: AudioStream,
    /// How the VM's speaker (the output stream) is routed on the host ([`AudioStream`]): the
    /// host's default device by default, so the VM is heard.
    #[serde(default)]
    pub output: AudioStream,
}

/// The backend that plays and records nothing: the guest has its sound devices all the same.
pub const SILENT: &str = "none";

impl Audio {
    /// Has the VM no sound devices (`None`), or ones that are heard on the host, or not. A backend
    /// that was picked is kept, but where it is the other of the two.
    pub fn hear(&mut self, heard: Option<bool>) {
        self.enabled = heard.is_some();
        match heard {
            Some(true) if self.backend.as_deref() == Some(SILENT) => self.backend = None,
            Some(false) => self.backend = Some(SILENT.into()),
            _ => {}
        }
    }
}

impl Default for Audio {
    fn default() -> Audio {
        Audio {
            enabled: true,
            backend: None,
            // Both streams follow the host's default device, the behaviour a VM with audio on had
            // before the setting existed; the setting only adds off and a pinned device to it.
            input: AudioStream::Default,
            output: AudioStream::Default,
        }
    }
}

/// How one of a VM's sound streams, its microphone or its speaker, is routed on the host. The
/// virtio sound device stays present in each case (so an x86-64 macOS guest's Safari still finds
/// an audio device, [`VmConfig::incompatibilities`]); the setting chooses only where its samples
/// come from or go to.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub enum AudioStream {
    /// The stream is routed to a `none` audiodev: the device is there but it records or plays
    /// silence. The host's microphone is never read, and the guest's output is never heard.
    Off,
    /// The stream follows the host's default device, on the chosen audio backend. The default, the
    /// behaviour a VM with audio on had before the setting existed, so a VM saved then keeps it.
    #[default]
    Default,
    /// The stream is pinned to the named host device. Only the Linux backends (`pipewire`, `pa`,
    /// `alsa`) can pin a device; `coreaudio` (macOS) and `dsound` (Windows) always follow the
    /// system default, so a start on them falls back to the default, with a warning
    /// ([`crate::qemu::stream_fallback`]).
    Device(String),
}

impl AudioStream {
    /// Whether the stream is off: the device records or plays silence.
    pub fn is_off(&self) -> bool {
        matches!(self, AudioStream::Off)
    }

    /// The host device this stream is pinned to, where it is pinned.
    pub fn pinned(&self) -> Option<&str> {
        match self {
            AudioStream::Device(d) => Some(d),
            _ => None,
        }
    }
}

impl std::fmt::Display for AudioStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AudioStream::Off => f.write_str("off"),
            AudioStream::Default => f.write_str("default"),
            AudioStream::Device(d) => f.write_str(d),
        }
    }
}

impl std::str::FromStr for AudioStream {
    type Err = std::convert::Infallible;

    /// `off` and `default`, in any case of letters, are the two words; anything else is a device
    /// name, kept as given. Taking them in any case means an old vm.toml that a past reims-ctl saved
    /// as `Off` or `OFF` reads back as off, never as a device of that name; a host device named off
    /// or default cannot be pinned, which the `set` command's help says.
    fn from_str(s: &str) -> std::result::Result<AudioStream, Self::Err> {
        Ok(match s.to_ascii_lowercase().as_str() {
            "off" => AudioStream::Off,
            "default" => AudioStream::Default,
            _ => AudioStream::Device(s.to_string()),
        })
    }
}

impl Serialize for AudioStream {
    fn serialize<S: serde::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        s.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for AudioStream {
    fn deserialize<D: serde::Deserializer<'de>>(
        d: D,
    ) -> std::result::Result<AudioStream, D::Error> {
        let s = String::deserialize(d)?;
        Ok(s.parse().unwrap())
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Network {
    pub enabled: bool,
    /// Whether the card is on the host's own network ([`crate::bridge`]) and not on user
    /// networking, behind the host; saved only when it is. The SSH port and the forwards are kept
    /// then and not made: the guest is reached at its own address.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub bridged: bool,
    pub mac: String,
    /// A host port on 127.0.0.1 forwarded to the guest's SSH port ([`ssh_port`]).
    #[serde(
        skip_serializing_if = "Option::is_none",
        deserialize_with = "saved_ssh_port"
    )]
    pub ssh_port: Option<u16>,
    /// Host ports forwarded into the guest over user networking ([`Forward`]): a guest
    /// service made reachable from the host, and where a forward binds every interface
    /// ([`ForwardBind::All`]) from the host's network, with no change to the guest's own
    /// networking.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub forwards: Vec<Forward>,
}

/// The SSH forward from host port `p`: none for 0, wherever a port is given, as QEMU's
/// `hostfwd` on port 0 forwards a port nobody is told.
pub fn ssh_port(p: u16) -> Option<u16> {
    (p != 0).then_some(p)
}

/// A saved SSH port: 0, which create saved for `--ssh-port 0` before it meant none there too,
/// is none.
fn saved_ssh_port<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> std::result::Result<Option<u16>, D::Error> {
    Ok(Option::<u16>::deserialize(d)?.and_then(ssh_port))
}

/// What `--network` takes and the forms give: no network, the host's own connection by user
/// networking, or a place on the host's network ([`crate::bridge`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NetworkSetting {
    Off,
    Shared,
    Bridged,
}

impl NetworkSetting {
    /// As `--network` spells it.
    pub fn parse(s: &str) -> std::result::Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "false" => Ok(NetworkSetting::Off),
            "true" => Ok(NetworkSetting::Shared),
            "bridged" => Ok(NetworkSetting::Bridged),
            _ => Err("it is true, false or bridged".into()),
        }
    }
}

impl Default for Network {
    fn default() -> Network {
        Network {
            enabled: true,
            bridged: false,
            mac: random_mac(),
            ssh_port: None,
            forwards: Vec::new(),
        }
    }
}

impl Network {
    pub fn set(&mut self, to: NetworkSetting) {
        self.enabled = to != NetworkSetting::Off;
        self.bridged = to == NetworkSetting::Bridged;
    }

    /// Whether the VM has a card and it is on the host's own network.
    pub fn is_bridged(&self) -> bool {
        self.enabled && self.bridged
    }

    /// Refuses forwards QEMU could not take: a port of 0, which forwards a port nobody
    /// is told, as with [`ssh_port`]; and one host port (under one protocol) forwarded
    /// twice, the SSH port's included, which the second `hostfwd` could not bind. The
    /// same port under the other protocol is another forward, and forwards held while
    /// networking is off are refused by nothing: they are not made, and are made again
    /// when it is on.
    pub fn check(&self) -> Result<()> {
        for (i, f) in self.forwards.iter().enumerate() {
            f.check()?;
            if self.forwards[..i]
                .iter()
                .any(|o| o.protocol == f.protocol && o.host_port == f.host_port)
            {
                bail!(
                    "host port {}:{} is forwarded twice",
                    f.protocol.as_str(),
                    f.host_port
                );
            }
        }
        if let Some(p) = self.ssh_port
            && self
                .forwards
                .iter()
                .any(|f| f.protocol == ForwardProtocol::Tcp && f.host_port == p)
        {
            bail!("host port tcp:{p} is forwarded twice, as the SSH port and as a forward");
        }
        Ok(())
    }
}

/// The protocol a forwarded host port speaks, as QEMU's `hostfwd` spells it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ForwardProtocol {
    /// TCP, the default.
    #[default]
    Tcp,
    /// UDP.
    Udp,
}

impl ForwardProtocol {
    pub fn as_str(self) -> &'static str {
        match self {
            ForwardProtocol::Tcp => "tcp",
            ForwardProtocol::Udp => "udp",
        }
    }
}

/// The host address a forwarded port binds: this host alone, or every interface, so the
/// guest's service is reachable from the host's network. It never names one interface:
/// an address picked where the VM was made goes stale when the host's network changes,
/// where binding every interface does not.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ForwardBind {
    /// 127.0.0.1: reachable from this host only. The default.
    #[default]
    Loopback,
    /// 0.0.0.0: every host interface, the host's network included.
    All,
}

impl ForwardBind {
    pub fn addr(self) -> &'static str {
        match self {
            ForwardBind::Loopback => "127.0.0.1",
            ForwardBind::All => "0.0.0.0",
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "127.0.0.1" | "loopback" => Ok(ForwardBind::Loopback),
            "0.0.0.0" | "all" => Ok(ForwardBind::All),
            _ => bail!(
                "a forward binds 127.0.0.1 (this host only) or 0.0.0.0 (every \
                 interface), not {s:?}"
            ),
        }
    }
}

/// One host port forwarded into the guest over user networking: QEMU's `hostfwd`, as
/// `--forward` spells it (`tcp:0.0.0.0:1445-:445`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Forward {
    /// The protocol it speaks. TCP unless named.
    #[serde(default)]
    pub protocol: ForwardProtocol,
    /// The host address it binds. This host alone unless it binds every interface.
    #[serde(default)]
    pub bind: ForwardBind,
    /// The host port it listens on.
    pub host_port: u16,
    /// The guest address it forwards to, where one is named. None is user networking's
    /// own guest address, as QEMU's empty guest address is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guest_addr: Option<Ipv4Addr>,
    /// The guest port it forwards to.
    pub guest_port: u16,
}

impl Forward {
    /// A forward as `--forward` spells one, QEMU's own `hostfwd` spelling with its
    /// protocol optional: `[tcp|udp:]<bind>:<host port>-<guest port>`, and
    /// `[tcp|udp:]<bind>:<host port>-<guest addr>:<guest port>` where the guest address
    /// is named. The bind is 127.0.0.1 or 0.0.0.0 (or `loopback` and `all`).
    pub fn parse(s: &str) -> Result<Self> {
        let (protocol, rest) = match s.split_once(':') {
            Some((p, rest)) if p.eq_ignore_ascii_case("tcp") => (ForwardProtocol::Tcp, rest),
            Some((p, rest)) if p.eq_ignore_ascii_case("udp") => (ForwardProtocol::Udp, rest),
            _ => (ForwardProtocol::Tcp, s),
        };
        let parts: Vec<&str> = rest.split(':').collect();
        let (bind_s, host_s, guest_s) = match parts.as_slice() {
            [bind, host, guest] => (*bind, *host, *guest),
            _ => bail!(
                "a forward is [tcp|udp:]<bind>:<host port>-<guest port> (for example \
                 tcp:0.0.0.0:1445-:445), not {s:?}"
            ),
        };
        // The host port and the guest address share one part, as QEMU spells them:
        // `2222-` (no address named) or `2222-10.0.2.15`.
        let Some((host_s, addr_s)) = host_s.split_once('-') else {
            bail!(
                "a forward is [tcp|udp:]<bind>:<host port>-<guest port> (for example \
                 tcp:0.0.0.0:1445-:445), not {s:?}"
            );
        };
        let bind = ForwardBind::parse(bind_s).with_context(|| {
            format!("a forward is [tcp|udp:]<bind>:<host port>-<guest port>, not {s:?}")
        })?;
        let host_port: u16 = host_s
            .parse()
            .with_context(|| format!("a forward's host port, in {s:?}"))?;
        let guest_port: u16 = guest_s
            .parse()
            .with_context(|| format!("a forward's guest port, in {s:?}"))?;
        let guest_addr = if addr_s.is_empty() {
            None
        } else {
            Some(
                addr_s
                    .parse::<Ipv4Addr>()
                    .with_context(|| format!("a forward's guest address, in {s:?}"))?,
            )
        };
        let forward = Forward {
            protocol,
            bind,
            host_port,
            guest_addr,
            guest_port,
        };
        forward.check()?;
        Ok(forward)
    }

    /// The SSH port's forward from host port `p` ([`Network::ssh_port`]): tcp on 127.0.0.1 to the
    /// guest's port 22.
    pub fn ssh(p: u16) -> Self {
        Forward {
            protocol: ForwardProtocol::Tcp,
            bind: ForwardBind::Loopback,
            host_port: p,
            guest_addr: None,
            guest_port: 22,
        }
    }

    /// Refuses a forward QEMU could not make: a port of 0, which forwards a port nobody
    /// is told.
    pub fn check(&self) -> Result<()> {
        if self.host_port == 0 {
            bail!("a forward's host port is 1 to 65535, not 0");
        }
        if self.guest_port == 0 {
            bail!("a forward's guest port is 1 to 65535, not 0");
        }
        Ok(())
    }

    /// This forward as QEMU's `hostfwd` takes it: `tcp:0.0.0.0:1445-:445`, with the
    /// guest address where one is named.
    pub fn hostfwd(&self) -> String {
        let guest = match &self.guest_addr {
            Some(a) => format!("{a}:{}", self.guest_port),
            None => format!(":{}", self.guest_port),
        };
        format!(
            "{}:{}:{}-{}",
            self.protocol.as_str(),
            self.bind.addr(),
            self.host_port,
            guest
        )
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Logs {
    /// The library's log at `level` and the guest's serial console, into `logs/`. Off, QEMU's log still keeps QEMU's own errors, and the library's warnings,
    /// device resets and pick of a GPU, which reims-ctl's warnings and `show` read.
    pub enabled: bool,
    /// `REIMS_VGPU_LOG`'s filter: a level, and `target=level` pairs.
    pub level: String,
}

impl Default for Logs {
    fn default() -> Logs {
        Logs {
            enabled: false,
            level: "info".into(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Q35 {
    /// The OpenCore image, in the VM's directory: made for it, or a copy of one given.
    pub opencore: PathBuf,
    #[serde(default)]
    pub opencore_format: ImageFormat,
    /// The SHA-256, in lowercase hex, of the image a renewal kept in the VM's directory when it
    /// made the VM's image new, as [`crate::opencore::OLD_IMAGE`] or
    /// [`crate::opencore::OLD_QCOW2`] by its format: the one file the next such renewal replaces,
    /// or removes where it keeps an image of the other format, while its bytes are these
    /// ([`crate::opencore::renew_keeping`]). Two of them, a space between, while a renewal puts
    /// another image there, and after one that was stopped at it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opencore_kept: Option<String>,
    /// OVMF's code and variables (copies in the VM's directory).
    pub firmware_code: PathBuf,
    pub firmware_vars: PathBuf,
    /// The installer, a raw image (reims-util's offline installer, or a recovery image's raw
    /// copy) attached as a disk, whose writes go to a temporary overlay: used in place where
    /// absolute; `installer.img`, the VM's raw copy of a DMG (`create::installer_media`), which a
    /// change of installer deletes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub installer: Option<PathBuf>,
    #[serde(default = "default_cpu_model")]
    pub cpu_model: String,
    #[serde(default = "default_cpu_flags")]
    pub cpu_flags: String,
    /// The system disk's controller, where the settings name one ([`Q35::controller`]): NVMe for
    /// every VM reims-ctl makes. Settings that name none, as those of every VM made before NVMe
    /// was the default do, have the disk on SATA until a start moves it to NVMe and names NVMe
    /// here ([`Q35::moves_to_nvme`]); settings that name SATA keep it there, written as `ahci`.
    /// The settings may move it to another, before macOS is installed or after. OpenCore's saved
    /// boot entry names the controller and the port, so after an installed VM's move an attached
    /// installer may boot instead.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disk_controller: Option<DiskController>,
    /// The system disk's AHCI port, on [`DiskController::Ahci`]: 3, after OpenCore's 2.
    #[serde(default = "default_disk_port")]
    pub disk_port: u32,
}

impl Q35 {
    /// The controller the system disk is on with the settings as they are: the one they name,
    /// or SATA where they name none.
    pub fn controller(&self) -> DiskController {
        self.disk_controller.unwrap_or(DiskController::Ahci)
    }

    /// Whether a start moves the system disk from SATA to NVMe, the controller of every VM
    /// reims-ctl makes, and names NVMe in the settings ([`crate::runtime::prepare`]): where the
    /// settings name no controller, as those of a VM made before NVMe was the default do, and no
    /// installer is attached. An attached installer keeps the disk on SATA until it is ejected:
    /// an install in progress finds its next stage on the disk by its SATA path, and OpenCore,
    /// whose saved boot entry names that path, may boot the installer instead of a disk moved.
    pub fn moves_to_nvme(&self) -> bool {
        self.disk_controller.is_none() && self.installer.is_none()
    }

    /// Names NVMe as the system disk's controller where a start moves the disk there
    /// ([`Q35::moves_to_nvme`]); whether it did.
    pub fn move_to_nvme(&mut self) -> bool {
        let moves = self.moves_to_nvme();
        if moves {
            self.disk_controller = Some(DiskController::Nvme);
        }
        moves
    }

    /// The controller the next start puts the system disk on: NVMe where it moves the disk
    /// there ([`Q35::moves_to_nvme`]), else [`Q35::controller`].
    pub fn controller_at_start(&self) -> DiskController {
        if self.moves_to_nvme() {
            DiskController::Nvme
        } else {
            self.controller()
        }
    }

    /// The AHCI port the installer is attached at: 4, past OpenCore's 2 and the system disk's
    /// 3, or 5 past an AHCI system disk on 4.
    pub fn installer_port(&self) -> u32 {
        if self.controller() == DiskController::Ahci && self.disk_port == 4 {
            5
        } else {
            4
        }
    }

    /// The AHCI ports the host's disks a VM is given take, in their order (disks.rs): ICH9's
    /// six, less OpenCore's, 2, the system disk's where it is on AHCI, and the installer's,
    /// whether one is attached or not, so a disk keeps its port as installers come and go.
    pub fn host_disk_ports(&self) -> Vec<u32> {
        (0..6)
            .filter(|&p| {
                p != 2
                    && p != self.installer_port()
                    && !(self.controller() == DiskController::Ahci && p == self.disk_port)
            })
            .collect()
    }
}

/// An arm64 VM's own settings: what its restore left beside its disk (restore.rs).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Vmapple {
    /// The auxiliary storage, in the VM's directory: iBoot's NVRAM and the boot's records, with
    /// Virtualization.framework's 16 KiB header; `aux.img.trimmed` beside it is the same without
    /// the header, which QEMU attaches ([`Vm::aux_trimmed`]): a start makes it where it is
    /// missing, and the guest keeps its NVRAM there from then on.
    pub aux: PathBuf,
    /// The VM's ECID, which every ticket of its macOS is bound to, and QEMU's `vmapple,uuid`.
    /// Saved as text, `0x` and 16 hex digits: TOML's integers stop at 2^63, below many ECIDs.
    #[serde(with = "ecid")]
    pub ecid: u64,
    /// The serial number macOS reads (`IOPlatformSerialNumber`): a new VM's is a
    /// [`random_serial`]. None, as an earlier reims-ctl left it, is QEMU's own,
    /// [`QEMU_SERIAL`], which such a VM keeps.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub serial: Option<String>,
    /// Whether the VM boots with System Integrity Protection off, which its configuration bundle
    /// tells Ambrosia ([`crate::prebuilt::ambrosia_bundle`]): what `update-opencore --sip` sets.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub sip_off: bool,
}

/// The serial number an arm64 VM has where none is given: `vmapple-cfg`'s default
/// (hw/vmapple/cfg.c).
pub const QEMU_SERIAL: &str = "1234";

/// Refuses a serial number an arm64 VM can't be given: `vmapple-cfg` holds 31 bytes of it, and
/// letters and digits alone reach macOS as they are.
pub fn check_serial(serial: &str) -> Result<()> {
    let ok = (1..=31).contains(&serial.len()) && serial.bytes().all(|b| b.is_ascii_alphanumeric());
    if !ok {
        bail!(
            "a serial number is 1 to 31 letters and digits, such as REIMS4K7PXW2, or new for a \
             random one, not {serial:?}"
        );
    }
    Ok(())
}

/// A serial number of a VM's own: `REIMS` and 7 letters and digits from the OS's random source,
/// without I, O, 0 and 1, which look alike. A Mac's has neither I nor O, by public descriptions of
/// Apple's format, so it is no real Mac's. Its 12 characters are what macOS's push service takes:
/// it refused the 15 that reims-ctl made before (docs/qemu.md, "arm64 guests: the serial number").
pub fn random_serial() -> String {
    const OF: &[u8; 32] = b"ABCDEFGHJKLMNPQRSTUVWXYZ23456789";
    let mut b = [0u8; 7];
    getrandom::fill(&mut b).expect("the OS's random source");
    let own = b.iter().map(|x| char::from(OF[usize::from(x % 32)]));
    "REIMS".chars().chain(own).collect()
}

/// The serial number QEMU's arguments `args` give an arm64 VM, by a `-global` in either of its
/// forms, `vmapple-cfg.serial=X` and `driver=vmapple-cfg,property=serial,value=X`; the last where
/// there are several, as QEMU takes it.
fn serial_in(args: &[String]) -> Option<&str> {
    args.windows(2)
        .rev()
        .filter(|w| matches!(w[0].as_str(), "-global" | "--global"))
        .find_map(|w| {
            if let Some(v) = w[1].strip_prefix("vmapple-cfg.serial=") {
                return Some(v);
            }
            let of = |key| w[1].split(',').find_map(|o| o.strip_prefix(key));
            (of("driver=") == Some("vmapple-cfg") && of("property=") == Some("serial"))
                .then(|| of("value="))
                .flatten()
        })
}

/// Whether QEMU's arguments `args` name the machine's firmware, by `-bios` or by the `firmware` of a
/// `-machine`, either of which goes before the one reims-ctl gives.
fn firmware_in(args: &[String]) -> bool {
    args.windows(2).any(|w| match w[0].trim_start_matches('-') {
        "bios" => true,
        "machine" | "M" => w[1].split(',').any(|o| o.starts_with("firmware=")),
        _ => false,
    })
}

/// An ECID in settings: written as `"0x…"`, and read from that, from decimal text, or from an
/// integer, as settings of an earlier reims-ctl hold it, or settings written by hand: one past
/// 2^63 too, which TOML need not hold and the toml crate reads.
mod ecid {
    use serde::{Deserialize, Deserializer, Serializer, de::Error, de::Unexpected, de::Visitor};

    pub fn serialize<S: Serializer>(v: &u64, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&text(*v))
    }

    fn text(ecid: u64) -> String {
        format!("{ecid:#018x}")
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<u64, D::Error> {
        struct Ecid;
        impl Visitor<'_> for Ecid {
            type Value = u64;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("an ECID, a number from 0 to 2^64 - 1, as \"0xc208f7eafebdc581\"")
            }

            fn visit_u64<E: Error>(self, v: u64) -> Result<u64, E> {
                Ok(v)
            }

            fn visit_i64<E: Error>(self, v: i64) -> Result<u64, E> {
                u64::try_from(v).map_err(|_| E::invalid_value(Unexpected::Signed(v), &self))
            }

            fn visit_str<E: Error>(self, t: &str) -> Result<u64, E> {
                let t = t.trim();
                match t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
                    Some(hex) => u64::from_str_radix(hex, 16),
                    None => t.parse(),
                }
                .map_err(|e| E::custom(format!("ecid {t:?}: {e}")))
            }
        }
        d.deserialize_any(Ecid)
    }

    /// `settings`, the text of a VM's `vm.toml`, with an ECID that is an integer past 2^63 as the
    /// text [`serialize`] writes: a save edits the file with toml_edit, whose integers end there.
    pub fn as_text(mut settings: String) -> String {
        #[derive(Deserialize)]
        struct Settings {
            vmapple: Vmapple,
        }
        #[derive(Deserialize)]
        struct Vmapple {
            ecid: toml::Spanned<u64>,
        }
        if let Ok(s) = toml::from_str::<Settings>(&settings)
            && i64::try_from(*s.vmapple.ecid.get_ref()).is_err()
        {
            let ecid = s.vmapple.ecid;
            settings.replace_range(ecid.span(), &format!("\"{}\"", text(*ecid.get_ref())));
        }
        settings
    }
}

/// Skylake-Client without TSX: macOS boots on it without an OpenCore CPUID spoof, and it has no
/// AVX-512, whose state XNU mishandles on AMD hosts (docs/qemu.md, "x86-64 macOS guests: the CPU
/// model").
pub fn default_cpu_model() -> String {
    "Skylake-Client-noTSX-IBRS".into()
}

pub fn default_cpu_flags() -> String {
    "+ssse3,+sse4.2,+popcnt,+avx,+aes,+xsave,+xsaveopt,check".into()
}

fn default_disk_port() -> u32 {
    3
}

/// A USB device of the host's that the guest is given while the VM runs (usb.rs): one
/// `[[usb]]` table of the settings.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UsbDevice {
    /// Its vendor and product IDs, `vvvv:pppp` in hex, as lsusb shows them: the device wherever
    /// it is plugged in.
    pub id: String,
    /// Where it is plugged in, for a device chosen while the host had another with its IDs:
    /// Linux's name for the port, such as `3-2.1` (bus 3, the hub on port 2, its port 1). With
    /// it the guest gets only the device in that port.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub port: Option<String>,
    /// Its name when it was chosen, shown while it is not plugged in.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub name: String,
    /// For one of Apple's iOS devices chosen on a Linux host, its serial number: the name of the
    /// marker that keeps the host's usbmuxd off it while the VM runs (usb.rs, `UDEV_HOLD_RULE`),
    /// which must be there before the device is plugged in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub serial: Option<String>,
}

impl UsbDevice {
    /// Its vendor and product IDs.
    pub fn ids(&self) -> Result<(u16, u16)> {
        let bad = || {
            anyhow::anyhow!(
                "a USB device's ID is its vendor and product IDs in hex, as lsusb shows them, \
                 such as 1050:0407, not {:?}",
                self.id
            )
        };
        let (v, p) = self.id.split_once(':').ok_or_else(bad)?;
        let hex = |s: &str| {
            (s.len() == 4 && s.bytes().all(|b| b.is_ascii_hexdigit()))
                .then(|| u16::from_str_radix(s, 16).ok())
                .flatten()
        };
        Ok((hex(v).ok_or_else(bad)?, hex(p).ok_or_else(bad)?))
    }

    /// Its port's bus and the port numbers from there, as QEMU's `hostbus` and `hostport` take
    /// them: `3-2.1` is bus 3 and `2.1`.
    pub fn bus_port(&self) -> Result<Option<(u32, &str)>> {
        let Some(p) = self.port.as_deref() else {
            return Ok(None);
        };
        parse_usb_port(p)
            .map(Some)
            .with_context(|| format!("{}: {:?} names no USB port", self.id, p))
    }

    pub fn check(&self) -> Result<()> {
        self.ids()?;
        self.bus_port()?;
        Ok(())
    }
}

/// A whole disk of the host's that the guest is given while the VM runs (disks.rs): one
/// `[[host_disk]]` table of the settings.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostDiskChoice {
    /// Its file: its link in `/dev/disk/by-id`, which follows the disk across reboots and
    /// ports, or a loop device's file in `/dev`.
    pub path: PathBuf,
    /// Its name and size when it was chosen, shown while it is not attached.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub name: String,
}

/// A USB port's name as Linux gives it (`3-2.1`): its bus, and the port numbers from the bus's
/// root hub, at most 7 (USB's tiers).
pub fn parse_usb_port(p: &str) -> Option<(u32, &str)> {
    let (bus, ports) = p.split_once('-')?;
    let number = |s: &str| {
        (1..=3).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_digit()) && !s.starts_with('0')
    };
    if !number(bus) || ports.split('.').count() > 7 || !ports.split('.').all(number) {
        return None;
    }
    Some((bus.parse().ok()?, ports))
}

impl VmConfig {
    /// These settings written over `old`, the text of `file`, a `vm.toml` or a snapshot's copy of
    /// one, where there is one ([`crate::record::text_over`]): the keys this build retired
    /// ([`RETIRED`]) go, and an ECID that is an integer past 2^63 becomes text ([`ecid::as_text`]),
    /// which the edit could not read. The one way to edit a VM's settings.
    pub(crate) fn text_over(&self, file: &Path, old: Option<String>) -> Result<String> {
        let old = old.map(ecid::as_text);
        crate::record::text_over(self, file, old.as_deref(), &RETIRED)
    }

    /// Refuses settings no VM can have, and those that lack the ones of its machine.
    pub fn check(&self) -> Result<()> {
        self.check_settings()?;
        match self.profile {
            Profile::Q35X86_64 if self.q35.is_none() => {
                bail!("{}: no [q35] settings", self.name)
            }
            Profile::VmappleArm64 if self.vmapple.is_none() => {
                bail!("{}: no [vmapple] settings", self.name)
            }
            _ => {}
        }
        if self.q35.as_ref().is_some_and(|q| q.installer.is_some())
            && let Err(e) = check_installer_memory(self.memory_mib)
        {
            bail!(
                "{}: {e}: give it more, or eject the installer if macOS is installed",
                self.name
            );
        }
        if let Some(s) = self.vmapple.as_ref().and_then(|v| v.serial.as_ref()) {
            check_serial(s).with_context(|| self.name.clone())?;
        }
        Ok(())
    }

    /// Refuses more vCPUs than an arm64 VM starts with ([`Profile::cpus_max`]), where they are
    /// chosen. [`VmConfig::check`] takes them, so that a VM that has more already keeps its other
    /// settings changeable; its start says so ([`VmConfig::check_cpus_started`]).
    pub fn check_cpus(&self) -> Result<()> {
        let most = self.profile.cpus_max();
        if self.profile == Profile::VmappleArm64 && self.cpus > most {
            bail!("an arm64 VM takes at most {most} CPUs, not {}", self.cpus);
        }
        Ok(())
    }

    /// Refuses a start of an arm64 VM that would get more vCPUs than one starts with, on a host
    /// that gives this process `present` logical CPUs.
    pub fn check_cpus_started(&self, present: u32) -> Result<()> {
        let (most, name) = (self.profile.cpus_max(), &self.name);
        if self.profile == Profile::VmappleArm64
            && crate::create::vm_cpus(self.cpus, present) > most
        {
            bail!(
                "{name} has {} CPUs, and an arm64 VM starts with at most {most}: reims-ctl set \
                 {name} --cpus {most} gives it that many",
                self.cpus
            );
        }
        Ok(())
    }

    /// [`VmConfig::check`] but for the machine's own settings, which a create has only once the VM
    /// is made.
    pub fn check_settings(&self) -> Result<()> {
        check_name(&self.name)?;
        if self.cpus == 0 || self.cpus > 256 {
            bail!("cpus must be 1 to 256, not {}", self.cpus);
        }
        match self.threads_per_core {
            None => {}
            Some(_) if self.profile != Profile::Q35X86_64 => {
                bail!("threads per core are an x86-64 VM's: an arm64 VM's cores have one each")
            }
            Some(1) => {}
            Some(2) if self.cpus.is_multiple_of(2) => {}
            Some(2) => bail!(
                "{} CPUs can't be cores of 2 threads each: give an even number of CPUs, or 1 \
                 thread per core",
                self.cpus
            ),
            Some(n) => bail!("threads per core must be 1 or 2, not {n}"),
        }
        if self.memory_mib < LEAST_MEMORY_MIB {
            bail!("memory must be at least 2 GB, not {} MB", self.memory_mib);
        }
        self.display.check()?;
        self.gpu.selected()?;
        self.gpu.dri_prime()?;
        for k in self.extra_env.keys() {
            check_env_name(k)?;
        }
        check_mac(&self.network.mac)?;
        self.network.check().with_context(|| self.name.clone())?;
        if self.network.is_bridged() && self.wireless {
            bail!(
                "{}: a VM with Bridge can't have wireless too: its Wi-Fi card would put a second \
                 address of the VM's on your network, which we haven't tried. Take --network true \
                 with wireless, or --network bridged with --wireless false",
                self.name
            );
        }
        self.check_usb()?;
        self.check_host_disks()
    }

    /// The serial number the VM's extra QEMU arguments give an arm64 VM, which goes before
    /// [`Vmapple::serial`].
    pub fn serial_in_extra_args(&self) -> Option<&str> {
        serial_in(&self.extra_args)
    }

    /// Whether the VM's extra QEMU arguments give it a firmware of the user's own in place of the
    /// Ambrosia that reims-ctl pins.
    pub fn firmware_in_extra_args(&self) -> bool {
        firmware_in(&self.extra_args)
    }

    /// Gives an arm64 VM the serial number `serial`, or a random one for `new`. Refused where the
    /// VM's extra QEMU arguments give one, which would go before it.
    pub fn set_serial(&mut self, serial: &str) -> Result<()> {
        let held = self.serial_in_extra_args().map(String::from);
        let Some(v) = &mut self.vmapple else {
            bail!(
                "{}: an x86-64 VM's serial number is in its OpenCore image; only an arm64 VM's \
                 can be set",
                self.name
            );
        };
        if let Some(held) = held {
            bail!(
                "{}: its extra QEMU arguments already give it the serial number {held}, which goes \
                 before a saved one: take -global vmapple-cfg.serial out of them first",
                self.name
            );
        }
        v.serial = Some(if serial == "new" {
            random_serial()
        } else {
            check_serial(serial)?;
            serial.into()
        });
        Ok(())
    }

    /// Refuses USB devices the VM cannot be given: more than its machine takes
    /// ([`crate::usb::devices_max`]), said with what the other machine takes; one named twice,
    /// which QEMU would refuse by its id; and an ID or port that names no device.
    fn check_usb(&self) -> Result<()> {
        let max = |p| crate::usb::devices_max(p);
        // The webcam is one of them.
        let n = self.usb.len() + usize::from(!self.webcam.is_off());
        if n > max(self.profile) {
            let (this, other, other_max) = match self.profile {
                Profile::Q35X86_64 => ("an x86-64", "an arm64", max(Profile::VmappleArm64)),
                Profile::VmappleArm64 => ("an arm64", "an x86-64", max(Profile::Q35X86_64)),
            };
            bail!(
                "{}: {this} VM takes {} USB devices at most ({other} VM takes {other_max}), not {}",
                self.name,
                max(self.profile),
                n
            );
        }
        for (i, u) in self.usb.iter().enumerate() {
            u.check().with_context(|| self.name.clone())?;
            if self.usb[..i]
                .iter()
                .any(|o| crate::usb::qemu_id(o) == crate::usb::qemu_id(u))
            {
                bail!("{}: USB device {} is chosen twice", self.name, u.id);
            }
        }
        crate::webcam::check(self)
    }

    /// Refuses host disks the VM cannot be given: more than the SATA ports its own disks leave
    /// free ([`Q35::host_disk_ports`]), one chosen twice, and a file outside `/dev`.
    fn check_host_disks(&self) -> Result<()> {
        if let Some(q) = &self.q35 {
            let n = q.host_disk_ports().len();
            if self.host_disks.len() > n {
                bail!(
                    "{}: a VM takes {n} of the host's disks at most, on the SATA ports its own \
                     disks leave free, not {}",
                    self.name,
                    self.host_disks.len()
                );
            }
        }
        for (i, d) in self.host_disks.iter().enumerate() {
            if !d.path.starts_with("/dev") {
                bail!(
                    "{}: a disk of the host's is a file in /dev, not {}",
                    self.name,
                    d.path.display()
                );
            }
            if self.host_disks[..i].iter().any(|o| o.path == d.path) {
                bail!(
                    "{}: the disk {} is chosen twice",
                    self.name,
                    d.path.display()
                );
            }
        }
        Ok(())
    }

    /// How long `stop` waits for the guest to shut down before it powers the VM off: `None`
    /// for a timeout of 0, no limit, as an SSH port of 0 is no forward. A stop then waits until
    /// the guest shuts down, which may ask about unsaved documents for as long as they stay
    /// open, or until QEMU pauses the VM for a full disk, which ends it with an error; only a
    /// forced stop powers the VM off.
    pub fn stop_timeout(&self) -> Option<std::time::Duration> {
        stop_timeout(self.stop_timeout_secs)
    }

    /// The guest's graphics device: the settings', else reims-vgpu's own.
    pub fn graphics(&self) -> Graphics {
        self.graphics.unwrap_or_default()
    }
}

impl VmConfig {
    /// What in these settings the VM's guest does not work with, each a sentence to show the
    /// user; empty for an arm64 VM. For an x86-64 VM: audio off, without which the streaming
    /// players of Apple's browser fail (docs/qemu.md, "x86-64 macOS guests: audio").
    pub fn incompatibilities(&self) -> Vec<String> {
        let mut w = Vec::new();
        if self.profile == Profile::Q35X86_64 && !self.audio.enabled {
            w.push(format!(
                "Audio is off, and without an audio device an x86-64 macOS guest's Safari can't \
                 play YouTube or other streaming video. Turn it on; to keep the guest silent, \
                 also run reims-ctl set {} --audio-backend none.",
                self.name
            ));
        }
        w
    }
}

/// A stop timeout of `secs` seconds: `None` for 0, no limit ([`VmConfig::stop_timeout`]).
pub fn stop_timeout(secs: u64) -> Option<std::time::Duration> {
    (secs != 0).then(|| std::time::Duration::from_secs(secs))
}

/// The least memory a VM has.
pub const LEAST_MEMORY_MIB: u64 = 2048;

/// The least memory of a VM with a macOS installer attached: what every installer reims-ctl
/// downloads starts with. macOS 26's keeps what it writes in a file system in memory whose size,
/// 2.5 GB, is its own and not the VM's: where the kernel can't give that, the mount fails, launchd
/// panics with `boot task failure: restore-datapartition`, and the VM restarts without end.
/// **Measured** with the recovery images Apple offered in December 2026: macOS 26's panics so at
/// each boot in 2.5 GB, and starts in 3 GB; macOS 14's starts in 2.5 GB. Which macOS an installer
/// holds is not known of an image the user gives, so the least is one for all.
pub const INSTALLER_LEAST_MEMORY_MIB: u64 = 3072;

/// Refuses less memory than a VM with a macOS installer has at least
/// ([`INSTALLER_LEAST_MEMORY_MIB`]).
pub fn check_installer_memory(memory_mib: u64) -> Result<()> {
    if memory_mib < INSTALLER_LEAST_MEMORY_MIB {
        bail!(
            "a VM with a macOS installer needs at least {} of memory, not {}, as macOS 26's \
             doesn't start with less",
            format_mib(INSTALLER_LEAST_MEMORY_MIB),
            format_mib(memory_mib)
        );
    }
    Ok(())
}

/// What [`check_name`] takes.
pub const NAME_IS: &str = "1 to 64 letters, digits, '-', '_' or '.', not starting with '-' or '.'";

pub fn check_name(name: &str) -> Result<()> {
    let ok = !name.is_empty()
        && name.len() <= 64
        && !name.starts_with(['-', '.'])
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'));
    if !ok {
        bail!("a VM's name is {NAME_IS}: {name:?}");
    }
    Ok(())
}

/// An environment variable's name for QEMU's environment: letters, digits and '_', not
/// starting with a digit, as the shell's `export` in a printed command takes it.
pub fn check_env_name(k: &str) -> Result<()> {
    let ok = k.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
        && k.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
    if !ok {
        bail!(
            "an environment variable's name is letters, digits and '_', not starting with a \
             digit: {k:?}"
        );
    }
    Ok(())
}

/// The two halves of `kv`, KEY=VALUE, split at its first `=`; `what` names the flag or field that
/// takes it where it has none.
pub fn key_value<'a>(kv: &'a str, what: &str) -> Result<(&'a str, &'a str)> {
    kv.split_once('=')
        .with_context(|| format!("{what} takes KEY=VALUE, not {kv:?}"))
}

/// The forwards that the interface's field gives, as `--forward` takes each, a comma between two.
pub fn parse_forwards(text: &str) -> Result<Vec<Forward>> {
    text.split([',', ' '])
        .filter(|typed| !typed.is_empty())
        .map(Forward::parse)
        .collect()
}

/// The variables that the interface's field gives, `KEY=VALUE` pairs as [`split_args`] reads them.
pub fn parse_env(text: &str) -> Result<BTreeMap<String, String>> {
    let what = "extra environment";
    (split_args(text, what)?.iter())
        .map(|kv| {
            let (k, v) = key_value(kv, what)?;
            check_env_name(k)?;
            Ok((k.into(), v.into()))
        })
        .collect()
}

/// The words of `text`, one shell-quoted string as `--extra-args` and the interface's fields take
/// it, read as `sh` reads them. A backslash is taken only between single quotes, where it is
/// itself: outside quotes the shell's quoting drops it, and between double quotes it takes one
/// before `\`, `"`, `$` or a backtick with the next character, so a Windows path such as
/// `D:\vms\a.qcow2` would reach QEMU as `D:vmsa.qcow2`. Such a backslash anywhere else is refused,
/// naming its word and `what`, the flag or field, as unbalanced quotes are. Words already saved
/// are a list and are never split again; a field shows them with [`quote_word`].
pub fn split_args(text: &str, what: &str) -> Result<Vec<String>> {
    if let Some(word) = escaped_word(text) {
        bail!(
            "{what}: a backslash outside single quotes, in {word}: the shell's quoting drops it, \
             or takes it with the next character, between double quotes too. Put a Windows path \
             between single quotes, as 'D:\\vms\\a.qcow2', and quote a space or a quote rather \
             than put a backslash before it"
        );
    }
    shlex::split(text).with_context(|| format!("{what}: unbalanced quotes"))
}

/// The word of `text` that holds its first backslash outside single quotes, as written
/// ([`split_args`]); None where it has none. A backslash outside single quotes escapes the
/// character after it, as the shell's quoting reads it, so that character ends no word or quote.
fn escaped_word(text: &str) -> Option<&str> {
    let mut quote = None;
    let (mut start, mut in_word, mut found, mut escaped) = (0, false, false, false);
    for (i, c) in text.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match quote {
            Some('\'') if c == '\'' => quote = None,
            Some('\'') => {}
            Some(_) => match c {
                '"' => quote = None,
                '\\' => (found, escaped) = (true, true),
                _ => {}
            },
            None if matches!(c, ' ' | '\t' | '\n') => {
                if found {
                    return Some(&text[start..i]);
                }
                in_word = false;
            }
            None => {
                if !in_word {
                    (start, in_word) = (i, true);
                }
                match c {
                    '\'' | '"' => quote = Some(c),
                    '\\' => (found, escaped) = (true, true),
                    _ => {}
                }
            }
        }
    }
    if found { Some(&text[start..]) } else { None }
}

/// `word` written as [`split_args`] reads it back, for a field that shows saved words: shlex's
/// quoting where that writes no backslash, else between single quotes, with each single quote of
/// the word's own between double quotes. shlex writes a backslash of the word's, and a double
/// quote beside a single one, between double quotes with a backslash before it, which
/// `split_args` refuses.
pub fn quote_word(word: &str) -> String {
    match shlex::try_quote(word) {
        Ok(q) if !q.contains('\\') => q.into_owned(),
        _ => format!("'{}'", word.replace('\'', r#"'"'"'"#)),
    }
}

/// A MAC as QEMU's `mac` property takes it: six pairs of hex digits, each pair after the first
/// following a ':' or a '-' (hw/core/qdev-properties-system.c, set_mac).
pub fn check_mac(mac: &str) -> Result<()> {
    let b = mac.as_bytes();
    let ok = b.len() == 17
        && b.chunks(3).all(|p| {
            p[0].is_ascii_hexdigit()
                && p[1].is_ascii_hexdigit()
                && p.get(2).is_none_or(|s| matches!(s, b':' | b'-'))
        });
    if !ok {
        bail!(
            "a MAC is six pairs of hex digits joined by ':' or '-', such as \
             52:54:00:12:34:56, not {mac:?}"
        );
    }
    Ok(())
}

/// A locally administered MAC in QEMU's 52:54:00 prefix, its last three bytes from the OS's
/// random source (the getrandom crate's, on Windows `ProcessPrng`).
pub fn random_mac() -> String {
    let mut b = [0u8; 3];
    getrandom::fill(&mut b).expect("the OS's random source");
    format!("52:54:00:{:02x}:{:02x}:{:02x}", b[0], b[1], b[2])
}

/// A size such as `8 GB`, `8G`, `8GiB`, `512M` or `1.5T`, in MiB; a bare number is GiB.
pub fn parse_size_mib(s: &str) -> Result<u64> {
    let t = s.trim();
    let split = t
        .find(|c: char| !(c.is_ascii_digit() || c == '.'))
        .unwrap_or(t.len());
    let (num, unit) = t.split_at(split);
    let n: f64 = num
        .parse()
        .with_context(|| format!("not a size: {s:?} (try 8 GB or 512 MB)"))?;
    let mul = match unit.trim().to_ascii_lowercase().as_str() {
        "" | "g" | "gb" | "gib" => 1024.0,
        "m" | "mb" | "mib" => 1.0,
        "t" | "tb" | "tib" => 1024.0 * 1024.0,
        _ => bail!("not a size: {s:?} (try 8 GB or 512 MB)"),
    };
    let mib = (n * mul).round();
    if !(1.0..=1e12).contains(&mib) {
        bail!("not a size: {s:?}");
    }
    Ok(mib as u64)
}

/// `mib` as reims-ctl writes sizes everywhere, "8 GB" or "1536 MB", which [`parse_size_mib`] reads.
pub fn format_mib(mib: u64) -> String {
    if mib >= 1024 && mib.is_multiple_of(1024) {
        format!("{} GB", mib / 1024)
    } else {
        format!("{mib} MB")
    }
}

#[derive(Clone, Debug)]
pub struct Vm {
    pub dir: PathBuf,
    pub config: VmConfig,
}

/// Whether `dir`, a VM's directory, is not there: deleted or moved by hand, or on a drive that isn't
/// attached. False where the host can't tell, as of a share that doesn't answer.
pub fn gone(dir: &Path) -> bool {
    std::fs::metadata(dir).is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound)
}

/// Whether `dir`, which is [`gone`], may only be out of reach, on a drive that isn't attached: the
/// outermost directory on its path that isn't there is where a drive goes ([`drive`]), or is a
/// link, to somewhere that isn't there.
pub fn away(dir: &Path) -> bool {
    (dir.ancestors().take_while(|p| gone(p)).last())
        .is_some_and(|first| drive(first) || first.is_symlink())
}

/// Whether `p` is where a host puts a drive: on Windows a drive's root, on macOS a directory in
/// /Volumes, and on Linux one in /mnt, /media or /run/media, or in a user's in the last two.
fn drive(p: &Path) -> bool {
    if cfg!(windows) {
        return p.parent().is_none();
    }
    let below = |base: &str| {
        p.strip_prefix(base)
            .map_or(0, |rest| rest.components().count())
    };
    let one = below("/Volumes") == 1 || below("/mnt") == 1;
    one || matches!(below("/media"), 1 | 2) || matches!(below("/run/media"), 1 | 2)
}

/// What to do about the VM `name`, whose directory is [`gone`], as a command says it.
pub fn ways_on_gone(name: &str) -> String {
    format!(
        "attach the drive it is on, or put the folder back; or take {name} off the list with \
         reims-ctl delete {name}"
    )
}

impl Vm {
    pub fn load(dir: &Path) -> Result<Vm> {
        if gone(dir) {
            bail!("its folder, {}, is not there", paths::tilde(dir));
        }
        let file = dir.join(CONFIG_FILE);
        let text =
            std::fs::read_to_string(&file).with_context(|| format!("read {}", file.display()))?;
        let config: VmConfig =
            toml::from_str(&text).with_context(|| format!("parse {}", file.display()))?;
        Ok(Vm {
            dir: dir.to_path_buf(),
            config,
        })
    }

    /// Writes the settings into `vm.toml`, over the file as it is: what another build of
    /// reims-ctl wrote there and this one does not know stays in its place and form, and the
    /// keys an older build wrote that this one retired go ([`VmConfig::text_over`]). Refused, with
    /// the file left as it is, where this build can't read it, or can't keep what it holds through
    /// the save ([`crate::record::Refused`]);
    /// and while the VM is suspended ([`crate::suspend`]), as it comes back with those it had, or
    /// held by another command ([`crate::hold`]), as a start is by one that saves them too.
    pub fn save(&self) -> Result<()> {
        let _held = crate::hold::of(self, crate::hold::SAVING)?;
        crate::suspend::refuse_saved(self, "its settings can't change")?;
        self.config.check()?;
        let file = self.dir.join(CONFIG_FILE);
        let old = crate::record::old_text(&file)?;
        let text = self.config.text_over(&file, old)?;
        crate::record::replace(&file, text.as_bytes())
            .with_context(|| format!("write {}", file.display()))
    }

    /// Changes the settings of the VM in `dir` by `change` and saves them ([`Vm::save`]): on the
    /// settings as they are once the VM is held for it ([`crate::hold::to_save`]), so what another
    /// command saved until then stays. Nothing is saved where `change` fails. What takes long, as
    /// a look at the host's GPUs, is done before it: it holds the VM. Returns the VM as saved, and
    /// what `change` did.
    pub fn change<T>(dir: &Path, change: impl FnOnce(&mut Vm) -> Result<T>) -> Result<(Vm, T)> {
        let _held = crate::hold::to_save(Vm::load(dir)?.name(), dir)?;
        let mut vm = Vm::load(dir)?;
        crate::suspend::refuse_saved(&vm, "its settings can't change")?;
        let done = change(&mut vm)?;
        vm.save()?;
        Ok((vm, done))
    }

    pub fn name(&self) -> &str {
        &self.config.name
    }

    /// `p` against the VM's directory, unless absolute, in the host's own form
    /// ([`paths::native`]): on Windows the settings of a VM made before reims-ctl wrote its paths
    /// there with `\` alone can name a file with `/` inside its path, as an installer reims-util
    /// downloaded into `~\.local/share\reims-ctl\installers`.
    pub fn path(&self, p: &Path) -> PathBuf {
        paths::native(if p.is_absolute() {
            p.to_path_buf()
        } else {
            self.dir.join(p)
        })
    }

    pub fn disk(&self) -> PathBuf {
        self.path(&self.config.disk)
    }

    pub fn logs_dir(&self) -> PathBuf {
        self.dir.join("logs")
    }

    pub fn qemu_log(&self) -> PathBuf {
        self.logs_dir().join("qemu.log")
    }

    pub fn serial_log(&self) -> PathBuf {
        self.logs_dir().join("serial.log")
    }

    pub fn pidfile(&self) -> PathBuf {
        pidfile_in(&self.dir)
    }

    /// The files the VM runs on, wherever they are: its disk, and its OpenCore image, firmware
    /// and installer.
    pub fn files(&self) -> Vec<PathBuf> {
        let mut v = vec![self.disk()];
        if let Some(q) = &self.config.q35 {
            v.extend([&q.opencore, &q.firmware_code, &q.firmware_vars].map(|p| self.path(p)));
            v.extend(q.installer.as_deref().map(|p| self.path(p)));
        }
        if let Some(a) = &self.config.vmapple {
            v.push(self.path(&a.aux));
            v.push(self.aux_trimmed());
            v.push(self.ambrosia_config());
        }
        v
    }

    /// An arm64 VM's own configuration for Ambrosia, `config.cpio` beside its [`Vmapple::aux`]:
    /// reims-restore writes it for a VM it restores, the patches that swap the guest's
    /// LocalPolicy anchors for the project's, which reims-ctl adds to the bundle the VM boots with
    /// ([`crate::prebuilt::ambrosia_bundle`]). A VM Virtualization.framework installed has none.
    pub fn ambrosia_config(&self) -> PathBuf {
        self.aux_trimmed().with_file_name("config.cpio")
    }

    /// An arm64 VM's auxiliary storage as QEMU attaches it: `<aux>.trimmed`, beside its
    /// [`Vmapple::aux`], without its header ([`crate::runtime::trim_aux`]).
    pub fn aux_trimmed(&self) -> PathBuf {
        let aux = self
            .config
            .vmapple
            .as_ref()
            .map_or_else(|| PathBuf::from("aux.img"), |a| a.aux.clone());
        let mut name = self.path(&aux).into_os_string();
        name.push(".trimmed");
        PathBuf::from(name)
    }

    /// The QMP socket a start makes the VM's QEMU listen on. On Windows it is
    /// [`qmp_socket_outside`] the VM's directory, in the runtime directory, for every VM: Windows
    /// makes a Unix socket a reparse point, which exFAT and FAT32 do not hold, so QEMU could not
    /// listen in a VM's directory on such a drive. Elsewhere it is there too for a VM whose
    /// directory takes no socket ([`crate::os::refuses_sockets`]), and otherwise [`qmp_socket_in`] the VM's
    /// directory where that path fits, and the same socket outside it where it does not.
    pub fn qmp_socket_made(&self) -> PathBuf {
        let (runtime, short) = (paths::runtime_dir(), paths::short_runtime_dir());
        if crate::os::refuses_sockets(&self.dir) {
            qmp_socket_outside(&self.dir, &runtime, &short)
        } else {
            qmp_socket_in(&self.dir, &runtime, &short)
        }
    }

    /// The QMP socket of the VM's QEMU: the one that is there ([`found_socket`]), outside the VM's
    /// directory or in it, and where none is, the one a start makes ([`Vm::qmp_socket_made`]). On
    /// Windows a VM that an earlier reims-ctl started, still running after an update, has it in
    /// `%TEMP%` (before 2026-12-24) or in its directory (before 2026-12-06): it is reached there,
    /// and a stop shuts it down.
    pub fn qmp_socket(&self) -> PathBuf {
        let (runtime, short) = (paths::runtime_dir(), paths::short_runtime_dir());
        let earlier = cfg!(windows).then_some(short.as_path());
        let places = qmp_sockets(&self.dir, &runtime, &short, earlier);
        found_socket(places, |p| std::fs::symlink_metadata(p).is_ok())
            .unwrap_or_else(|| self.qmp_socket_made())
    }

    /// The socket a suspend and a start pass the VM's state on (`suspend/packed.rs`): there
    /// only meanwhile, and outside the VM's directory on every file system, beside where its QMP
    /// socket goes ([`qmp_socket_outside`]).
    pub fn state_socket(&self) -> PathBuf {
        let (runtime, short) = (paths::runtime_dir(), paths::short_runtime_dir());
        qmp_socket_outside(&self.dir, &runtime, &short).with_extension("mig")
    }
}

/// The pid file QEMU writes in a VM's directory while it runs.
pub fn pidfile_in(dir: &Path) -> PathBuf {
    dir.join("qemu.pid")
}

/// The longest path a Unix socket of reims-ctl's takes: std refuses one of sun_path's size or
/// more, which on macOS is 104 bytes (Linux's is 108), though macOS and QEMU take 104 (measured
/// 2026-10-23, M3 Max). Windows' sun_path is 108 bytes, which reims-ctl's own connection takes
/// NUL-terminated (`os::windows::socket`), and QEMU's `-qmp unix:` takes a path of up to 108.
const SOCKET_PATH_MAX: usize = if cfg!(windows) { 107 } else { 103 };

/// Refuses `socket`, a QMP socket's path, where it is longer than a Unix socket's path can be
/// ([`SOCKET_PATH_MAX`]), saying the path and its length, before QEMU runs: on Windows, a long
/// user name, or a profile kept elsewhere, can leave neither `%LOCALAPPDATA%`'s runtime directory
/// nor `%TEMP%`'s room for [`qmp_socket_outside`]'s name. Elsewhere the short runtime directory
/// always has room.
pub fn check_socket_path(socket: &Path) -> Result<()> {
    let len = socket.as_os_str().len();
    if len > SOCKET_PATH_MAX {
        bail!(
            "the VM's QMP socket, {}, is {len} bytes long, past the {SOCKET_PATH_MAX} a Unix \
             socket's path takes: point the user's TMP and TEMP variables, where Windows keeps \
             the user's temporary files, at a shorter directory",
            socket.display()
        );
    }
    Ok(())
}

/// The name of a QMP socket in the VM's own directory.
const OWN_QMP_SOCKET: &str = "qmp.sock";

/// 16 hex digits of the FNV-1a hash of `path`, a name for what belongs to it kept elsewhere.
pub(crate) fn path_hash(path: &Path) -> String {
    let bytes = path.as_os_str().as_encoded_bytes();
    let hash = bytes.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    });
    format!("{hash:016x}")
}

/// The QMP socket of the VM in `dir`: `qmp.sock` in `dir` where that path is shorter than 100
/// bytes, where earlier reims-ctl put it too, so a VM it started is found; else the socket
/// [`qmp_socket_outside`] `dir`, named for the directory, as on Windows. A socket named for the
/// VM would be one socket for same-named VMs of two lists of VMs, and the second QEMU to start
/// would take its path from the first.
pub fn qmp_socket_in(dir: &Path, runtime: &Path, short: &Path) -> PathBuf {
    let own = dir.join(OWN_QMP_SOCKET);
    if own.as_os_str().len() < 100 {
        return own;
    }
    qmp_socket_outside(dir, runtime, short)
}

/// The QMP socket of the VM in `dir`, outside it whatever the file system `dir` is on:
/// `<hash>.qmp` in `runtime`, 16 hex digits of the FNV-1a hash of `dir`'s path as the OS
/// spells it (`std::fs::canonicalize`; `dir` as given where that fails), or in `short` where
/// `runtime` leaves no room for it. A directory holds one VM, so two VMs' sockets never meet,
/// whatever their names, as same-named VMs of two lists of VMs (tests' among them) would. Every
/// spelling of one directory names one socket: `create --start` starts a VM from its `--dir`
/// as typed, with any `/`, trailing separator or `.` the registry drops as it reads
/// ([`Registry::load`]), and `status` and `stop` find it from the registry; and on Windows a
/// path in another case, the drive letter's among them, is the same directory.
pub fn qmp_socket_outside(dir: &Path, runtime: &Path, short: &Path) -> PathBuf {
    let name = format!("{}.qmp", path_hash(&paths::real(dir)));
    let hashed = runtime.join(&name);
    if hashed.as_os_str().len() <= SOCKET_PATH_MAX {
        return hashed;
    }
    short.join(name)
}

/// Where the QMP socket of the VM in `dir` can be, in the order to look: outside `dir` where a
/// start makes it ([`qmp_socket_outside`]), there in the `earlier` runtime directory, where an
/// earlier reims-ctl had another, and `dir`'s own.
fn qmp_sockets(dir: &Path, runtime: &Path, short: &Path, earlier: Option<&Path>) -> Vec<PathBuf> {
    let mut places = vec![qmp_socket_outside(dir, runtime, short)];
    places.extend(earlier.map(|e| qmp_socket_outside(dir, e, short)));
    places.push(dir.join(OWN_QMP_SOCKET));
    places
}

/// The first of `places`, a VM's QMP sockets, that is `present`: its directory's own comes last,
/// as it can be what a crash of an earlier run left.
fn found_socket(places: Vec<PathBuf>, present: impl Fn(&Path) -> bool) -> Option<PathBuf> {
    places.into_iter().find(|p| present(p))
}

// ---------------------------------------------------------------- the registry

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Registry {
    #[serde(default, rename = "vm")]
    pub vms: Vec<Entry>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Entry {
    pub name: String,
    pub dir: PathBuf,
}

impl Registry {
    /// The registry, each VM's directory in the host's own form ([`paths::native`]): on Windows a
    /// reims-ctl from before it wrote its paths there with `\` alone recorded a new VM's directory
    /// with `/` inside it (`C:\Users\me\.local/share\reims-ctl\vms\mac`), which every message
    /// naming the directory or a file in it would show. The next save writes it in that form.
    pub fn load() -> Result<Registry> {
        let file = paths::registry_file();
        let mut reg: Registry = match std::fs::read_to_string(&file) {
            Ok(text) => {
                toml::from_str(&text).with_context(|| format!("parse {}", file.display()))?
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Registry::default(),
            Err(e) => return Err(e).with_context(|| format!("read {}", file.display())),
        };
        for e in &mut reg.vms {
            e.dir = paths::native(std::mem::take(&mut e.dir));
        }
        Ok(reg)
    }

    /// Changes the registry by `change`, on the list as it is then: another reims-ctl that changes
    /// it at once does so before or after, so neither's change is lost ([`changing`]). Refused,
    /// with the list left as it was, where another holds it for [`CHANGE_WAIT`] and changes
    /// nothing. `progress` is told what the user is to know of it.
    pub fn change<T>(
        progress: &mut dyn FnMut(&str),
        change: impl FnOnce(&mut Registry) -> Result<T>,
    ) -> Result<T> {
        Registry::change_within(Some(CHANGE_WAIT), progress, change)
    }

    /// [`Registry::change`], waiting for as long as another holds the list, which `progress` is
    /// told once: for a VM just made, over an hour's download, which no command puts on the list
    /// later.
    pub fn change_once_free<T>(
        progress: &mut dyn FnMut(&str),
        change: impl FnOnce(&mut Registry) -> Result<T>,
    ) -> Result<T> {
        Registry::change_within(None, progress, change)
    }

    /// Fails where the registry's lock can't be opened, so that no change of it can be made
    /// ([`changing`]), with what mends that, or where its disk has no room for a longer list: asked
    /// before a create's download, which would otherwise end in a VM that is on no list.
    pub fn changeable() -> Result<()> {
        let path = paths::registry_file().with_extension("lock");
        std::fs::create_dir_all(paths::config_dir()).map_err(|e| unopened(&path, e))?;
        let began = Instant::now();
        while let Err(e) = open_lock(&path) {
            // On Windows a virus scanner can hold the file for a moment.
            if began.elapsed() >= CHANGE_TELL {
                return Err(unopened(&path, e));
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        // A list with one VM more, beside it: a full disk is told of here too.
        let file = paths::registry_file();
        let beside = crate::record::beside(&paths::real(&file));
        let mut more = std::fs::read(&file).unwrap_or_default();
        more.resize(more.len() + 4096, b'#');
        let wrote = crate::record::private_file(&beside).and_then(|mut f| {
            std::io::Write::write_all(&mut f, &more)?;
            reims_restore::sys::synced(&f)
        });
        let _ = reims_restore::sys::steps::remove_file(&beside);
        wrote.with_context(|| format!("the list of VMs, {}, can't be written", paths::tilde(&file)))
    }

    fn change_within<T>(
        wait: Option<Duration>,
        progress: &mut dyn FnMut(&str),
        change: impl FnOnce(&mut Registry) -> Result<T>,
    ) -> Result<T> {
        let _alone = changing(wait, progress)?;
        let mut reg = Registry::load()?;
        let done = change(&mut reg)?;
        reg.save()?;
        Ok(done)
    }

    /// Writes the registry over its file as it is, keeping what another build of reims-ctl wrote
    /// there in its place and form ([`crate::record::text_over`]); refused, with the file left as
    /// it is, where this build can't read it or keep what it holds ([`crate::record::Refused`]).
    pub fn save(&self) -> Result<()> {
        let file = paths::registry_file();
        std::fs::create_dir_all(file.parent().unwrap())?;
        crate::record::save(self, &file, &[])
    }

    pub fn find(&self, name: &str) -> Option<&Entry> {
        self.vms.iter().find(|e| e.name == name)
    }

    /// Refuses `name` for a new VM where one on the list has it, also one whose directory is
    /// [`gone`], as it may be on a drive that isn't attached: the refusal says what to do then.
    pub fn check_free(&self, name: &str) -> Result<()> {
        match self.find(name) {
            Some(e) if gone(&e.dir) => bail!(
                "a VM named {name} is on the list already, and its folder, {}, is not there: {}",
                paths::tilde(&e.dir),
                ways_on_gone(name)
            ),
            Some(_) => bail!("a VM named {name} already exists"),
            None => Ok(()),
        }
    }

    pub fn add(&mut self, name: &str, dir: &Path) -> Result<()> {
        self.check_free(name)?;
        self.vms.push(Entry {
            name: name.into(),
            dir: dir.to_path_buf(),
        });
        self.vms.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(())
    }

    pub fn remove(&mut self, name: &str) -> Option<Entry> {
        let i = self.vms.iter().position(|e| e.name == name)?;
        Some(self.vms.remove(i))
    }

    /// The entry of the VM named `name`; where there is none, the refusal says what lists them.
    pub fn entry(&self, name: &str) -> Result<&Entry> {
        self.find(name)
            .with_context(|| format!("no VM named {name} (reims-ctl list shows them)"))
    }

    /// The VM named `name`.
    pub fn open(&self, name: &str) -> Result<Vm> {
        let dir = &self.entry(name)?.dir;
        Vm::load(dir).map_err(|e| match gone(dir) {
            true => anyhow!("{name} can't be used: {e:#}: {}", ways_on_gone(name)),
            false => e,
        })
    }
}

/// How long a change of the registry waits for another reims-ctl that holds it and changes
/// nothing ([`changing`]). A change takes milliseconds, and seconds where the disk is busy, as its
/// save waits for the disk. A test's waits longer: it may run where a drive takes longer than this
/// for one save.
const CHANGE_WAIT: Duration = Duration::from_secs(if cfg!(test) { 600 } else { 30 });

/// How long a change waits before it says what for ([`Registry::change_once_free`]).
const CHANGE_TELL: Duration = Duration::from_secs(1);

/// The lock of a change of the registry, let go of as it drops.
struct Changing {
    lock: std::fs::File,
    /// The file that names this process as the lock's holder ([`crate::hold::by`]).
    by: PathBuf,
}

impl Drop for Changing {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.by);
        // Not left to the close, as a hold's (hold.rs): a child another thread forked holds the
        // file on until it runs its program.
        let _ = self.lock.unlock();
    }
}

/// Opens the registry's lock, `path`, made where there is none.
fn open_lock(path: &Path) -> std::io::Result<std::fs::File> {
    let mut o = std::fs::OpenOptions::new();
    o.create(true).truncate(false).write(true).open(path)
}

/// The error of the registry's lock, `path`, that opening it ended in `e`, with what mends it where
/// this can tell: one a reims-ctl run with sudo made is root's.
fn unopened(path: &Path, e: std::io::Error) -> anyhow::Error {
    let dir = path.parent().unwrap_or(path);
    let mend = if path.is_dir() {
        format!(
            ". It is a folder, which reims-ctl never makes. Remove it: rmdir {}",
            quote_word(&path.display().to_string())
        )
    } else if crate::os::is_anothers(path) || crate::os::is_anothers(dir) {
        format!(
            ". It is another user's, as a reims-ctl run with sudo leaves it. Make it yours: sudo \
             chown -R {} {}",
            crate::disks::user(),
            quote_word(&dir.display().to_string())
        )
    } else {
        String::new()
    };
    let lock = paths::tilde(path);
    anyhow::anyhow!(
        "the list of VMs can't be changed: opening its lock, {lock}, failed ({e}){mend}"
    )
}

/// Keeps every other reims-ctl from changing the registry until what it returns drops: a lock on
/// `vms.lock`, beside it, which the OS lets go of however its holder ends, so a dead one keeps
/// nobody out.
///
/// Where another holds it, this waits, and once `wait` is over it waits as long again where the
/// registry changed meanwhile: only one that holds it so long and changes nothing, as one stopped
/// by Ctrl-Z in the middle, ends it in a refusal that names it. With no `wait` it goes on waiting,
/// and `progress` is told once for whom.
///
/// None, and the change goes on without, only where the file system has no locks (some network
/// ones'), where no wait would bring one: `progress` is told so.
fn changing(wait: Option<Duration>, progress: &mut dyn FnMut(&str)) -> Result<Option<Changing>> {
    let registry = paths::registry_file();
    let path = registry.with_extension("lock");
    let by = registry.with_extension("lock-by");
    std::fs::create_dir_all(registry.parent().unwrap()).map_err(|e| unopened(&path, e))?;
    let (began, mut told) = (Instant::now(), false);
    let (mut since, mut seen) = (began, std::fs::read(&registry).ok());
    let mut unopened_since = None;
    loop {
        let opened = open_lock(&path);
        if opened.is_ok() {
            unopened_since = None;
        }
        match opened {
            Ok(lock) => match lock.try_lock() {
                Ok(()) => {
                    let _ = std::fs::write(&by, crate::hold::by("changing it"));
                    return Ok(Some(Changing { lock, by }));
                }
                Err(std::fs::TryLockError::WouldBlock) => {}
                Err(std::fs::TryLockError::Error(_)) => {
                    progress(&format!(
                        "the list of VMs, {}, is on a file system without locks: don't create or \
                         delete VMs with two reims-ctl at once",
                        paths::tilde(&registry)
                    ));
                    return Ok(None);
                }
            },
            // On Windows a virus scanner can hold the file for a moment, at the end of a long wait
            // for another reims-ctl too.
            Err(e) => {
                let first = *unopened_since.get_or_insert_with(Instant::now);
                if first.elapsed() >= wait.unwrap_or(CHANGE_WAIT) {
                    return Err(unopened(&path, e));
                }
                std::thread::sleep(Duration::from_millis(5));
                continue;
            }
        }
        if wait.is_some_and(|w| since.elapsed() >= w) {
            let now = std::fs::read(&registry).ok();
            if now == seen {
                let holder = crate::hold::holder(&by);
                bail!("{}", holder.refusal("the list of VMs", "the list"));
            }
            (since, seen) = (Instant::now(), now);
        }
        if wait.is_none() && !told && began.elapsed() >= CHANGE_TELL {
            told = true;
            progress(&format!(
                "waiting to put the VM on the list of VMs: {}",
                crate::hold::holder(&by).is_doing()
            ));
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A directory that isn't there may be on a drive that isn't attached where the first that
    /// isn't is the drive's own, or a link; a directory deleted from one that is there is not.
    #[test]
    fn a_folder_on_a_drive_that_is_not_attached_is_told_from_a_deleted_one() {
        let env = crate::testenv::Env::new("folder-gone");
        let dir = env.root.join("vms/x");
        assert!(gone(&dir) && !away(&dir));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(!gone(&dir) && !away(&dir));
        #[cfg(windows)]
        assert!(drive(Path::new(r"D:\")) && !drive(Path::new(r"D:\vms")));
        #[cfg(unix)]
        {
            for (p, is) in [
                ("/Volumes/USB", true),
                ("/Volumes/USB/vms", false),
                ("/mnt/data", true),
                ("/media/me", true),
                ("/run/media/me/USB", true),
                ("/run/media/me/USB/vms", false),
                ("/home/me", false),
            ] {
                assert_eq!(drive(Path::new(p)), is, "{p}");
            }
            let link = env.root.join("drive");
            if crate::testenv::links(env.root.join("not-attached"), &link) {
                assert!(gone(&link.join("vms/x")) && away(&link.join("vms/x")));
            }
        }
    }

    /// A sound stream reads back from its word: `off`, `default`, or a device name; anything that
    /// is not one of the two words is a device, round-tripping through the config unchanged. A
    /// device named `off` or `default` cannot be written, which is why the two words win.
    #[test]
    fn an_audio_stream_is_off_default_or_a_device_name() {
        let roundtrip = |s: AudioStream| {
            let toml = toml::to_string(&Audio {
                input: s.clone(),
                ..Audio::default()
            })
            .unwrap();
            let back: Audio = toml::from_str(&toml).unwrap();
            back.input
        };
        assert_eq!("off".parse::<AudioStream>().unwrap(), AudioStream::Off);
        assert_eq!(
            "default".parse::<AudioStream>().unwrap(),
            AudioStream::Default
        );
        assert_eq!(
            "USB Audio".parse::<AudioStream>().unwrap(),
            AudioStream::Device("USB Audio".into())
        );
        assert_eq!(AudioStream::Off.to_string(), "off");
        assert_eq!(AudioStream::Default.to_string(), "default");
        assert_eq!(AudioStream::Device("hw:0".into()).to_string(), "hw:0");
        for s in [
            AudioStream::Off,
            AudioStream::Default,
            AudioStream::Device("alsa_output.pci".into()),
        ] {
            assert_eq!(roundtrip(s.clone()), s);
        }
        assert_eq!(AudioStream::Off.pinned(), None);
        assert_eq!(AudioStream::Device("x".into()).pinned(), Some("x"));
        assert!(AudioStream::Off.is_off() && !AudioStream::Default.is_off());
    }

    /// A save over an existing `vm.toml` keeps each microphone and speaker choice, so `set` is
    /// never refused for a choice the file can't hold (the save refuses what does not read back as
    /// it was given, `crate::record::text_over`). Every direction and every value, device names
    /// with a space, a comma, quotes, a colon and non-ASCII letters among them.
    #[test]
    fn a_saved_audio_choice_reads_back_as_it_was_given() {
        let base = r#"
            name = "t"
            profile = "q35-x86_64"
            cpus = 2
            memory_mib = 4096
            disk = "disk.qcow2"
            [q35]
            opencore = "opencore.qcow2"
            firmware_code = "OVMF_CODE.fd"
            firmware_vars = "OVMF_VARS.fd"
        "#;
        let mut cfg: VmConfig = toml::from_str(base).unwrap();
        let old = toml::to_string_pretty(&cfg).unwrap();
        let devices = [
            AudioStream::Off,
            AudioStream::Default,
            AudioStream::Device("Built-in Microphone".into()),
            AudioStream::Device("alsa_output.pci, HDMI".into()),
            AudioStream::Device("he said \"mic\"".into()),
            AudioStream::Device("hw:CARD=PCH,DEV=0".into()),
            AudioStream::Device("Mikrofon (Büro) 🎙".into()),
        ];
        for a in &devices {
            for b in &devices {
                cfg.audio.input = a.clone();
                cfg.audio.output = b.clone();
                let text = cfg
                    .text_over(Path::new("vm.toml"), Some(old.clone()))
                    .unwrap_or_else(|e| panic!("save refused for {a:?}/{b:?}: {e:#}"));
                let back: VmConfig = toml::from_str(&text).unwrap();
                assert_eq!(&back.audio.input, a, "input {a:?}");
                assert_eq!(&back.audio.output, b, "output {b:?}");
            }
        }
    }

    /// A new VM's microphone and speaker both follow the host's default device, the behaviour a VM
    /// with audio on had before the setting existed, so the setting changes nothing on its own; a
    /// VM saved then, whose `vm.toml` names neither stream, reads back the same, not off.
    #[test]
    fn audio_streams_default_to_following_the_host_default() {
        assert_eq!(Audio::default().input, AudioStream::Default);
        assert_eq!(Audio::default().output, AudioStream::Default);
        assert_eq!(AudioStream::default(), AudioStream::Default);
        let old: Audio = toml::from_str("enabled = true\n").unwrap();
        assert_eq!(old.input, AudioStream::Default);
        assert_eq!(old.output, AudioStream::Default);
    }

    /// A qcow2 image's version is read from its header, 2 or 3; a raw image, a file shorter than
    /// the header and a missing file have none.
    #[test]
    fn a_qcow2_images_version_is_read_from_its_header() {
        let id = std::process::id();
        let dir = std::env::temp_dir().join(format!("reims-ctl-qcow2-version-{id}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = |name: &str, bytes: &[u8]| {
            let p = dir.join(name);
            std::fs::write(&p, bytes).unwrap();
            p
        };
        let header = |v: u32| [&b"QFI\xfb"[..], &v.to_be_bytes(), &[0u8; 96]].concat();
        assert_eq!(qcow2_version(&file("v2.qcow2", &header(2))), Some(2));
        assert_eq!(qcow2_version(&file("v3.qcow2", &header(3))), Some(3));
        assert_eq!(qcow2_version(&file("disk.img", &[0u8; 4096])), None);
        assert_eq!(qcow2_version(&file("short.qcow2", b"QFI\xfb\0\0")), None);
        assert_eq!(qcow2_version(&dir.join("missing.qcow2")), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// `quote_word` writes each word, a Windows path's backslashes, quotes of both kinds and an
    /// empty one among them, so that `split_args` reads it back as it was.
    #[test]
    fn quote_word_reads_back_through_split_args() {
        let words = [
            "plain",
            "",
            "a b",
            r"D:\vms\a.qcow2",
            r"\\srv\share",
            "it's",
            r#"say "hi""#,
            r#"it's "x" \ y"#,
            "$HOME",
            "^x",
            "tab\there",
        ];
        let line = words.map(quote_word).join(" ");
        assert_eq!(split_args(&line, "words").unwrap(), words, "{line}");
    }

    /// A resolution is the window's first size, `<width>x<height>`; reims-vgpu's window opens
    /// at it, and the device's own 1920x1080 names none.
    #[test]
    fn reims_vgpu_s_window_opens_at_the_resolution_s_size() {
        let d = |resolution: &str| Display {
            resolution: resolution.into(),
            ..Default::default()
        };
        assert_eq!(
            d("2560x1440").window_sizes().unwrap(),
            [WindowSize::Size(2560, 1440)]
        );
        assert_eq!(
            d("2560x1440").qemu_resolution().as_deref(),
            Some("2560x1440")
        );
        assert_eq!(
            d(" 3840x2160").qemu_resolution().as_deref(),
            Some("3840x2160")
        );
        assert_eq!(d("1920x1080").qemu_resolution(), None);
        assert!(d("2560x1600").check().is_ok());
        for bad in [
            "host",
            "2560",
            "19x",
            "0x1080",
            "70000x10",
            "",
            "2560x1440,",
        ] {
            assert!(d(bad).check().is_err(), "{bad}");
            assert_eq!(d(bad).qemu_resolution(), None, "{bad}");
        }
    }

    /// A resolution gives one size for every display, or one for each display, comma-separated:
    /// each display's window opens at its own, and the device is given them in the displays'
    /// order. Sizes that are all the same are that one size, and all the device's own none.
    /// Another count of sizes than the displays is refused, saying what to give.
    #[test]
    fn each_display_s_window_opens_at_its_own_size() {
        let d = |count: u32, resolution: &str| Display {
            count,
            resolution: resolution.into(),
            ..Default::default()
        };
        assert_eq!(
            d(3, "2560x1440").window_sizes().unwrap(),
            [WindowSize::Size(2560, 1440); 3]
        );
        let two = d(2, "2560x1440, 1920x1080");
        assert_eq!(
            two.window_sizes().unwrap(),
            [WindowSize::Size(2560, 1440), WindowSize::Size(1920, 1080)]
        );
        assert_eq!(
            two.qemu_resolution().as_deref(),
            Some("2560x1440,1920x1080")
        );
        assert_eq!(
            d(2, "1280x720,1280x720").qemu_resolution().as_deref(),
            Some("1280x720")
        );
        assert_eq!(d(2, "1920x1080,1920x1080").qemu_resolution(), None);
        let wrong = d(3, "2560x1440,1920x1080").check().unwrap_err().to_string();
        assert_eq!(
            wrong,
            "the resolution gives 2 sizes for 3 displays: give one size or shape for every \
             display, or one for each display, comma-separated, as 2560x1440,16:9"
        );
        let one = d(1, "2560x1440,1920x1080").check().unwrap_err().to_string();
        assert!(
            one.starts_with("the resolution gives 2 sizes for 1 display: "),
            "{one}"
        );
        assert!(d(2, "2560x1440,0x1080").check().is_err());
    }

    /// A shape, `<width>:<height>`, keeps a display's window at it: its step the least size of
    /// its ratio a multiple of 16 wide and even high (32:18's is 16:9's), the window opening at
    /// the largest size of whole steps at most 1080 high. It mixes with sizes in a list, one for
    /// each display (16:9,2560x1440 keeps the first window at 16:9 and leaves the second free),
    /// and reaches the device as written.
    #[test]
    fn a_shape_keeps_its_display_s_window_at_it() {
        let d = |count: u32, resolution: &str| Display {
            count,
            resolution: resolution.into(),
            ..Default::default()
        };
        for (shape, step, opening) in [
            ((16, 9), (32, 18), (1920, 1080)),
            ((32, 18), (32, 18), (1920, 1080)),
            ((16, 10), (16, 10), (1728, 1080)),
            ((8, 5), (16, 10), (1728, 1080)),
            ((4, 3), (16, 12), (1440, 1080)),
            ((64, 27), (128, 54), (2560, 1080)),
            ((7, 3), (112, 48), (2464, 1056)),
            ((32, 9), (64, 18), (3840, 1080)),
            ((9, 16), (144, 256), (576, 1024)),
        ] {
            assert_eq!(shape_step(shape.0, shape.1), step, "{shape:?}");
            assert_eq!(
                WindowSize::Shape(shape.0, shape.1).opening(),
                opening,
                "{shape:?}"
            );
        }
        assert_eq!(
            d(1, "16:9").window_sizes().unwrap(),
            [WindowSize::Shape(16, 9)]
        );
        assert_eq!(d(1, " 32:18").qemu_resolution().as_deref(), Some("32:18"));
        assert_eq!(d(1, "21:9").qemu_resolution().as_deref(), Some("21:9"));
        assert_eq!(d(1, "16:10").qemu_resolution().as_deref(), Some("16:10"));
        let mixed = d(2, "16:9,2560x1440");
        assert_eq!(
            mixed.window_sizes().unwrap(),
            [WindowSize::Shape(16, 9), WindowSize::Size(2560, 1440)]
        );
        assert_eq!(mixed.qemu_resolution().as_deref(), Some("16:9,2560x1440"));
        assert_eq!(
            mixed.qemu_resolution_of(4).as_deref(),
            Some("16:9,2560x1440,16:9,16:9")
        );
        assert_eq!(
            d(3, "16:9").window_sizes().unwrap(),
            [WindowSize::Shape(16, 9); 3]
        );
        for bad in [
            "16:", ":9", "0:9", "16:0", "16:9:1", "a:b", "70000:1", "16x9:1",
        ] {
            assert!(d(1, bad).check().is_err(), "{bad}");
            assert_eq!(d(1, bad).qemu_resolution(), None, "{bad}");
        }
    }

    /// A shape whose step is more than 256 pixels either way is refused, saying its step, the
    /// bound and the nearest shape that works: 43:18 (3440x1440's) steps by 688x288, and 12:5 is
    /// nearest; 1366x768's ratio, 683:384, has 16:9. The bound's own shapes pass: 9:16 steps by
    /// 144x256.
    #[test]
    fn a_shape_past_the_step_bound_is_refused_naming_the_nearest() {
        let refused = parse_window_size("43:18").unwrap_err().to_string();
        assert_eq!(
            refused,
            "a window keeping 43:18 could take only sizes in whole steps of 688x288 pixels, and a \
             step is at most 256 pixels either way: the nearest shape that works is 12:5, in steps \
             of 48x20"
        );
        let wide = parse_window_size("3440:1440").unwrap_err().to_string();
        assert!(
            wide.starts_with("a window keeping 43:18 could take "),
            "{wide}"
        );
        assert_eq!(nearest_shape(683, 384), (16, 9));
        assert_eq!(nearest_shape(1, 128), (1, 16));
        assert_eq!(parse_window_size("9:16").unwrap(), WindowSize::Shape(9, 16));
        assert!(parse_window_size("1:128").is_err());
        for a in 1..=64 {
            for b in 1..=64 {
                let g = gcd(a, b);
                let (w, h) = shape_step(a, b);
                assert_eq!((w, h), shape_step(a / g, b / g), "{a}:{b}");
                assert_eq!(w * b, h * a, "{a}:{b}");
                assert!(w % 16 == 0 && h % 2 == 0, "{a}:{b}");
                assert_eq!(
                    parse_window_size(&format!("{a}:{b}")).is_ok(),
                    w <= SHAPE_STEP_MAX && h <= SHAPE_STEP_MAX,
                    "{a}:{b}"
                );
                if g == 1 && (w > SHAPE_STEP_MAX || h > SHAPE_STEP_MAX) {
                    let (p, q) = nearest_shape(a, b);
                    let (pw, ph) = shape_step(p, q);
                    assert!(pw <= SHAPE_STEP_MAX && ph <= SHAPE_STEP_MAX, "{a}:{b}");
                }
            }
        }
    }

    #[test]
    fn sizes() {
        assert_eq!(parse_size_mib("8G").unwrap(), 8192);
        assert_eq!(parse_size_mib("8").unwrap(), 8192);
        assert_eq!(parse_size_mib("512M").unwrap(), 512);
        assert_eq!(parse_size_mib("1.5GiB").unwrap(), 1536);
        assert_eq!(parse_size_mib("1T").unwrap(), 1024 * 1024);
        assert!(parse_size_mib("eight").is_err());
        assert!(parse_size_mib("8Q").is_err());
        assert_eq!(format_mib(8192), "8 GB");
        assert_eq!(format_mib(1536), "1536 MB");
    }

    /// A MAC is what QEMU's mac property takes, and nothing more: a ',' would add options to
    /// the network card's.
    #[test]
    fn macs_are_what_qemu_takes() {
        for good in [
            "52:54:00:12:34:56",
            "52-54-00-12-34-56",
            "52:54-00:12-34:56",
            "AA:bb:CC:dd:EE:ff",
        ] {
            assert!(check_mac(good).is_ok(), "{good:?}");
        }
        for bad in [
            "",
            "52:54:00:12:34",
            "52:54:00:12:34:56:78",
            "52:54:00:12:34:5g",
            "52.54.00.12.34.56",
            "525400123456",
            "5254.0012.3456",
            " 52:54:00:12:34:56",
            "52:54:00:12:34:56 ",
            "2:54:00:12:34:567",
            "52:54:00:12:34:56,romfile=/x",
        ] {
            assert!(check_mac(bad).is_err(), "{bad:?}");
        }
        assert!(check_mac(&random_mac()).is_ok());
        let mut c = x86_64_config();
        assert!(c.check().is_ok());
        c.network.mac = "52:54:00:12:34:56,romfile=/x".into();
        assert!(c.check().is_err());
    }

    #[test]
    fn names() {
        assert!(check_name("macos-26.1_b").is_ok());
        for bad in ["", "-a", ".a", "a b", "a/b", &"x".repeat(65)] {
            assert!(check_name(bad).is_err(), "{bad:?}");
        }
    }

    /// A VM directory too long for its own QMP socket has one that binds, named for the
    /// directory ([`qmp_socket_outside`]), with a runtime directory as long as macOS's
    /// `$TMPDIR/reims-ctl-<uid>`; a directory of the default length keeps its own socket, the path
    /// earlier reims-ctl gave it, byte for byte.
    #[test]
    fn a_long_vm_directory_has_a_qmp_socket_that_binds() {
        let dir = Path::new("/Users/someone/VMs").join("d".repeat(80));
        let runtime = Path::new("/var/folders/rk/50k022t15gq2j9zcy6wcfkh00000gn/T/reims-ctl-501");
        let short = Path::new("/tmp/reims-ctl-501");
        for n in 1..=64 {
            let d = dir.join("n".repeat(n));
            let s = qmp_socket_in(&d, runtime, short);
            assert!(s.as_os_str().len() <= SOCKET_PATH_MAX, "{}", s.display());
            assert_eq!(s, qmp_socket_outside(&d, runtime, short));
            assert_eq!(s.parent(), Some(runtime));
        }
        // The default directories, on macOS and Linux, where alone this naming is used.
        if cfg!(unix) {
            for home in ["/Users/someone", "/home/someone"] {
                let d = PathBuf::from(format!("{home}/.local/share/reims-ctl/vms/macos-26"));
                let own = format!("{home}/.local/share/reims-ctl/vms/macos-26/qmp.sock");
                let s = qmp_socket_in(&d, runtime, short);
                assert_eq!(s.to_str(), Some(own.as_str()));
            }
        }
        assert_eq!(
            qmp_socket_in(Path::new("/vms/a"), runtime, short),
            Path::new("/vms/a/qmp.sock")
        );
        // Bound where it falls, in the runtime directory or the short one: under a `$TMPDIR`
        // too long for even a hashed name, as a CI job's can be, the short one.
        let name = format!("reims-ctl-qmp-{}", std::process::id());
        let tmp = std::env::temp_dir().join(&name);
        #[cfg(unix)]
        let short_tmp = Path::new("/tmp").join(&name);
        // Windows' short directory is in the temporary one too (`paths::short_runtime_dir`).
        #[cfg(windows)]
        let short_tmp = tmp.join("short");
        for d in [&tmp, &short_tmp] {
            std::fs::create_dir_all(d).unwrap();
        }
        let s = qmp_socket_in(&dir, &tmp, &short_tmp);
        let bound =
            crate::os::UnixListener::bind(&s).and_then(|_l| crate::os::UnixStream::connect(&s));
        for d in [&tmp, &short_tmp] {
            let _ = std::fs::remove_dir_all(d);
        }
        assert!(s.as_os_str().len() <= SOCKET_PATH_MAX, "{}", s.display());
        bound.unwrap_or_else(|e| panic!("{}: {e}", s.display()));
    }

    /// On Linux and macOS a VM whose directory takes no socket, as one on an exFAT drive, here one
    /// its user may not write into, has its QMP socket outside it, in the private directory a start
    /// makes for it, and it is found there. In any other directory it stays the VM's own, and
    /// the socket tried there is gone.
    #[cfg(unix)]
    #[test]
    fn a_vm_whose_directory_takes_no_socket_has_its_qmp_socket_outside() {
        use std::os::unix::fs::PermissionsExt;
        // Root may write into any.
        if crate::os::uid() == 0 {
            return;
        }
        let _env = crate::testenv::Env::new("no-sockets");
        // Short, so that `qmp.sock` fits in it where `$TMPDIR` is long.
        let dir = PathBuf::from(format!("/tmp/rctl-no-sock-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mode = |m| std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(m)).unwrap();
        let vm = Vm {
            dir: dir.clone(),
            config: x86_64_config(),
        };
        let own = vm.qmp_socket_made();
        let left = std::fs::read_dir(&dir).unwrap().count();
        mode(0o500);
        let outside = vm.qmp_socket_made();
        let made = crate::qemu::run_dirs(&vm);
        mode(0o700);
        std::fs::create_dir_all(outside.parent().unwrap()).unwrap();
        std::fs::write(&outside, "").unwrap();
        let found = vm.qmp_socket();
        std::fs::remove_file(&outside).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();

        assert_eq!((own, left), (dir.join(OWN_QMP_SOCKET), 0));
        assert_ne!(outside.parent(), Some(dir.as_path()));
        assert_eq!(outside.extension(), Some("qmp".as_ref()));
        assert_eq!(found, outside);
        let of = made
            .iter()
            .find(|d| Some(d.path.as_path()) == outside.parent());
        assert!(of.is_some_and(|d| d.private));
    }

    /// Two VMs of one name, in two lists of VMs, in directories too long for their own sockets,
    /// get two sockets, each named for its VM's directory: one named for the VM would be one
    /// path for both, which the second QEMU to start would take from the first.
    #[test]
    fn two_vms_of_one_name_in_two_long_directories_get_two_sockets() {
        let config: VmConfig = toml::from_str(
            r#"
            name = "mac"
            profile = "q35-x86_64"
            cpus = 2
            memory_mib = 4096
            disk = "disk.qcow2"
            [q35]
            opencore = "opencore.qcow2"
            firmware_code = "OVMF_CODE.fd"
            firmware_vars = "OVMF_VARS.fd"
            "#,
        )
        .unwrap();
        let long = "d".repeat(80);
        let at = |list: &str| Vm {
            dir: PathBuf::from(format!("/Users/someone/{list}/{long}/mac")),
            config: config.clone(),
        };
        let (a, b) = (at("first"), at("second"));
        assert_eq!(a.name(), b.name());
        assert_ne!(a.qmp_socket_made(), b.qmp_socket_made());
        for vm in [&a, &b] {
            let s = vm.qmp_socket_made();
            assert_ne!(s.parent(), Some(vm.dir.as_path()), "{}", s.display());
            assert!(s.as_os_str().len() <= SOCKET_PATH_MAX, "{}", s.display());
        }
    }

    /// A `$TMPDIR` or `$XDG_RUNTIME_DIR` so long that not even a hashed name fits there puts the
    /// socket in the short runtime directory, where every name's fits; one that fits stays
    #[test]
    fn a_long_runtime_dir_puts_the_qmp_socket_in_the_short_one() {
        let dir = Path::new("/Users/someone/VMs").join("d".repeat(80));
        // 103 bytes: no name's socket fits there, on any host (SOCKET_PATH_MAX).
        let runtime = Path::new("/Users/someone").join("t".repeat(88));
        let short = Path::new("/tmp/reims-ctl-4294967295");
        for n in 1..=64 {
            let s = qmp_socket_in(&dir.join("n".repeat(n)), &runtime, short);
            assert!(s.as_os_str().len() <= SOCKET_PATH_MAX, "{}", s.display());
            assert_eq!(s.parent(), Some(short), "{n}");
        }
        let fits = Path::new("/Users/someone").join("t".repeat(60));
        assert_eq!(
            qmp_socket_in(&dir.join("n".repeat(64)), &fits, short).parent(),
            Some(fits.as_path())
        );
        #[cfg(unix)]
        assert!(
            paths::short_runtime_dir()
                .join("0123456789abcdef.qmp")
                .as_os_str()
                .len()
                <= 46
        );
    }

    /// A VM's socket outside its directory is named for the directory: every VM's in the
    /// runtime directory, whatever its directory's file system or length, two VMs' apart however
    /// they are named (same-named VMs of two lists among them), and the same at every ask. A
    /// `%LOCALAPPDATA%` or `%TEMP%` as Windows makes it for the longest profile folder of its
    /// accounts' names (20 characters, then `.` and a computer's or domain's name of 15) has room;
    /// one with no room for it puts it in the short directory.
    #[test]
    fn a_socket_outside_the_vm_s_directory_is_named_for_the_directory() {
        let runtime = Path::new(r"C:\Users\u\AppData\Local\Temp\reims-ctl");
        let short = Path::new(r"C:\s");
        let at = |d: &str| qmp_socket_outside(Path::new(d), runtime, short);
        let dirs = [
            r"E:\vms\mac",
            r"E:\vms2\mac",
            r"C:\Users\u\.local\share\reims-ctl\vms\mac",
            r"E:\a",
        ];
        let socks: Vec<PathBuf> = dirs.into_iter().map(at).collect();
        for (d, s) in dirs.iter().zip(&socks) {
            assert_eq!(s.parent(), Some(runtime), "{d}");
            assert_eq!(*s, at(d));
            let name = s.file_name().unwrap().to_str().unwrap();
            assert!(
                name.len() == 20 && name.ends_with(".qmp") && !name.contains(char::is_uppercase),
                "{name}"
            );
        }
        for (i, a) in socks.iter().enumerate() {
            for b in &socks[i + 1..] {
                assert_ne!(a, b);
            }
        }
        let long_dir = format!(r"E:\{}", "d".repeat(200));
        assert_eq!(at(&long_dir).parent(), Some(runtime));
        // The worst case of Windows' own layout: C:\Users\<profile>\AppData\Local.
        let profile = format!("{}.{}", "u".repeat(20), "D".repeat(15));
        let local = Path::new(r"C:\Users").join(profile).join(r"AppData\Local");
        for at in [r"reims-ctl\run", r"Temp\reims-ctl"] {
            let runtime = local.join(at);
            let s = qmp_socket_outside(Path::new(r"E:\vms\mac"), &runtime, short);
            assert_eq!(s.parent(), Some(runtime.as_path()));
            assert!(s.as_os_str().len() <= SOCKET_PATH_MAX, "{}", s.display());
            check_socket_path(&s).unwrap();
        }
        // The room left: a runtime directory of SOCKET_PATH_MAX less 21 bytes fits, one byte
        // more does not.
        let mac = Path::new(r"E:\vms\mac");
        let room = Path::new("/r").join("t".repeat(SOCKET_PATH_MAX - 21 - 3));
        assert_eq!(room.as_os_str().len(), SOCKET_PATH_MAX - 21);
        let s = qmp_socket_outside(mac, &room, short);
        assert_eq!(s.parent(), Some(room.as_path()));
        assert_eq!(s.as_os_str().len(), SOCKET_PATH_MAX);
        let past = Path::new("/r").join("t".repeat(SOCKET_PATH_MAX - 21 - 2));
        assert_eq!(qmp_socket_outside(mac, &past, short).parent(), Some(short));
    }

    /// Every spelling of a VM's directory names one socket outside it: the directory as typed
    /// (with a trailing separator, `.` or `..` in it, and on Windows with `/` and in another
    /// case, the drive letter's too) and as the registry reads it, so `status` and `stop` reach
    /// the QEMU `create --start` started.
    #[test]
    fn every_spelling_of_a_vm_s_directory_names_one_socket() {
        let id = std::process::id();
        let root = std::env::temp_dir().join(format!("reims-ctl-spelled-{id}"));
        let dir = root.join("Mac");
        std::fs::create_dir_all(&dir).unwrap();
        let (runtime, short) = (Path::new("r"), Path::new("s"));
        let at = |d: &Path| qmp_socket_outside(d, runtime, short);
        let text = dir.to_str().unwrap().to_string();
        let mut spellings = vec![
            PathBuf::from(format!("{text}{}", std::path::MAIN_SEPARATOR)),
            root.join(".").join("Mac"),
            dir.join("..").join("Mac"),
        ];
        if cfg!(windows) {
            spellings.push(PathBuf::from(text.replace('\\', "/")));
            spellings.push(PathBuf::from(text.to_lowercase()));
            spellings.push(PathBuf::from(text.to_uppercase()));
        }
        let one = at(&dir);
        let socks: Vec<PathBuf> = spellings.iter().map(|s| at(s)).collect();
        std::fs::remove_dir_all(&root).unwrap();
        for (s, sock) in spellings.iter().zip(&socks) {
            assert_eq!(*sock, one, "{}", s.display());
        }
    }

    /// The socket a reader asks is the one that is there: the one outside the VM's directory
    /// before one in it, as a VM a reims-ctl from before an update started has it; and between them
    /// the one in the runtime directory an earlier reims-ctl had, `%TEMP%`'s on Windows. Where none
    /// is there it is the one a start makes.
    #[test]
    fn a_reader_finds_the_socket_that_is_there() {
        let (made, earlier) = (
            PathBuf::from("/run/m.qmp"),
            PathBuf::from("/vms/a/qmp.sock"),
        );
        let found = |there: &[&PathBuf]| {
            found_socket(vec![made.clone(), earlier.clone()], |p| {
                there.iter().any(|t| t.as_path() == p)
            })
        };
        let (dir, run, temp) = (Path::new("/vms/a"), Path::new("/run"), Path::new("/temp"));
        let places = qmp_sockets(dir, run, temp, Some(temp));
        assert_eq!(places[0], qmp_socket_outside(dir, run, temp));
        assert_eq!(places[1], temp.join(places[0].file_name().unwrap()));
        assert_eq!(places[2..], [dir.join(OWN_QMP_SOCKET)]);
        for (i, at) in places.iter().enumerate() {
            let found = found_socket(places.clone(), |p| places[i..].iter().any(|t| t == p));
            assert_eq!(found.as_ref(), Some(at));
        }
        let now = [places[0].clone(), places[2].clone()];
        assert_eq!(qmp_sockets(dir, run, temp, None), now);
        assert_eq!(found(&[]), None);
        assert_eq!(found(&[&made]).as_ref(), Some(&made));
        assert_eq!(found(&[&made, &earlier]).as_ref(), Some(&made));
        assert_eq!(found(&[&earlier]).as_ref(), Some(&earlier));
        // A VM's own, with no socket where a start makes it: a directory too long for a socket
        // of its own here, so that one is outside it on every host.
        let id = std::process::id();
        let dir = std::env::temp_dir().join(format!("reims-ctl-found-{id}-{}", "d".repeat(90)));
        std::fs::create_dir_all(&dir).unwrap();
        let mut config = x86_64_config();
        config.name = format!("found-{id}");
        let vm = Vm { dir, config };
        let made = vm.qmp_socket_made();
        assert_ne!(made.parent(), Some(vm.dir.as_path()));
        assert_eq!(vm.qmp_socket(), made);
        let earlier = vm.dir.join(OWN_QMP_SOCKET);
        std::fs::write(&earlier, "").unwrap();
        let alone = vm.qmp_socket();
        std::fs::remove_dir_all(&vm.dir).unwrap();
        assert_eq!(alone, earlier);
    }

    /// On Windows a socket binds in the runtime directory, `%LOCALAPPDATA%\reims-ctl\run`, at a
    /// path of SOCKET_PATH_MAX bytes, and a path a byte longer is refused before Winsock sees it.
    #[cfg(windows)]
    #[test]
    fn a_socket_of_the_longest_path_binds_in_the_runtime_directory() {
        let runtime = paths::runtime_dir();
        std::fs::create_dir_all(&runtime).unwrap();
        let tag = format!("{}-", std::process::id());
        let pad = SOCKET_PATH_MAX - runtime.as_os_str().len() - 1 - tag.len() - 4;
        let s = runtime.join(format!("{tag}{}.qmp", "x".repeat(pad)));
        assert_eq!(s.as_os_str().len(), SOCKET_PATH_MAX);
        let bound =
            crate::os::UnixListener::bind(&s).and_then(|_l| crate::os::UnixStream::connect(&s));
        let _ = std::fs::remove_file(&s);
        bound.unwrap_or_else(|e| panic!("{}: {e}", s.display()));
        let past = runtime.join(format!("{tag}{}.qmp", "x".repeat(pad + 1)));
        assert!(crate::os::UnixListener::bind(&past).is_err());
        let _ = std::fs::remove_file(&past);
    }

    /// A VM with a macOS installer attached has at least the memory the installer starts with, and
    /// one without can have less.
    #[test]
    fn a_vm_with_an_installer_has_the_memory_it_starts_with() {
        let mut c = x86_64_config();
        c.memory_mib = INSTALLER_LEAST_MEMORY_MIB;
        c.check().unwrap();
        c.memory_mib = 2560;
        assert_eq!(
            c.check().unwrap_err().to_string(),
            "t: a VM with a macOS installer needs at least 3 GB of memory, not 2560 MB, as macOS \
             26's doesn't start with less: give it more, or eject the installer if macOS is \
             installed"
        );
        c.q35.as_mut().unwrap().installer = None;
        c.check().unwrap();
    }

    /// A core's threads are 1 or 2, two of an even count alone, and an arm64 VM's settings name
    /// none; a VM's file has none where nobody chose them.
    #[test]
    fn a_core_has_one_or_two_threads() {
        let checked = |cpus, threads| {
            let c = VmConfig {
                cpus,
                threads_per_core: threads,
                ..x86_64_config()
            };
            c.check().map_err(|e| format!("{e:#}"))
        };
        for (cpus, threads) in [(7, None), (7, Some(1)), (16, Some(2))] {
            assert_eq!(checked(cpus, threads), Ok(()));
        }
        let odd = checked(7, Some(2)).unwrap_err();
        let said = "7 CPUs can't be cores of 2 threads each: give an even number of CPUs";
        assert!(odd.contains(said), "{odd}");
        let three = checked(12, Some(3)).unwrap_err();
        assert!(three.contains("must be 1 or 2, not 3"), "{three}");
        let file = toml::to_string(&x86_64_config()).unwrap();
        assert!(!file.contains("threads_per_core"), "{file}");
    }

    pub(crate) fn x86_64_config() -> VmConfig {
        VmConfig {
            name: "t".into(),
            profile: Profile::Q35X86_64,
            cpus: 4,
            threads_per_core: None,
            memory_mib: 8192,
            disk: "disk.qcow2".into(),
            disk_format: ImageFormat::Qcow2,
            stop_timeout_secs: 90,
            extra_args: vec!["-boot".into(), "menu=on".into()],
            wireless: false,
            webcam: Webcam::Off,
            graphics: None,
            display: Display::default(),
            gpu: Gpu {
                driver_file: Some("/usr/share/vulkan/icd.d/nvidia_icd.json".into()),
                device_id: Some(0x2204),
                select: Some("10de:2204".into()),
                pci: None,
                name: None,
            },
            audio: Audio::default(),
            network: Network {
                enabled: true,
                bridged: false,
                mac: "52:54:00:01:02:03".into(),
                ssh_port: Some(2222),
                forwards: Vec::new(),
            },
            logs: Logs::default(),
            q35: Some(Q35 {
                opencore: "opencore.qcow2".into(),
                opencore_format: ImageFormat::Qcow2,
                opencore_kept: None,
                firmware_code: "OVMF_CODE.fd".into(),
                firmware_vars: "OVMF_VARS.fd".into(),
                installer: Some("/isos/BaseSystem.img".into()),
                cpu_model: default_cpu_model(),
                cpu_flags: default_cpu_flags(),
                disk_controller: Some(DiskController::Nvme),
                disk_port: 3,
            }),
            vmapple: None,
            extra_env: BTreeMap::from([("A".into(), "b".into())]),
            usb: vec![],
            host_disks: vec![],
        }
    }

    /// The host's disks a VM is given are kept as `[[host_disk]]` tables, each once, by a file
    /// in /dev, and no more than the SATA ports the VM's own disks leave free: OpenCore's 2, an
    /// AHCI system disk's, and the installer's, attached or not.
    #[test]
    fn host_disks_are_checked_against_the_free_sata_ports() {
        let mut c = x86_64_config();
        let d = |p: &str| HostDiskChoice {
            path: p.into(),
            name: String::new(),
        };
        c.host_disks = vec![HostDiskChoice {
            path: "/dev/disk/by-id/ata-WDC_WD40EFRX_1".into(),
            name: "WDC WD40EFRX, 4 TB".into(),
        }];
        assert!(c.check().is_ok());
        let text = toml::to_string_pretty(&c).unwrap();
        assert_eq!(toml::from_str::<VmConfig>(&text).unwrap(), c);
        assert!(
            text.ends_with(
                "\n[[host_disk]]\npath = \"/dev/disk/by-id/ata-WDC_WD40EFRX_1\"\n\
                 name = \"WDC WD40EFRX, 4 TB\"\n"
            ),
            "{text}"
        );
        let refused = |c: &VmConfig| format!("{:#}", c.check().unwrap_err());
        // On NVMe, with the installer on 4: ports 0, 1, 3 and 5.
        let q = c.q35.clone().unwrap();
        assert_eq!(q.host_disk_ports(), [0, 1, 3, 5]);
        c.host_disks = (1..=5)
            .map(|i| d(&format!("/dev/disk/by-id/ata-D_{i}")))
            .collect();
        assert!(
            refused(&c).contains("4 of the host's disks at most"),
            "{}",
            refused(&c)
        );
        c.host_disks.pop();
        assert!(c.check().is_ok());
        // On SATA at 3: 0, 1 and 5; at 4, the installer goes to 5: 0, 1 and 3.
        let sata = |port| Q35 {
            disk_controller: Some(DiskController::Ahci),
            disk_port: port,
            ..q.clone()
        };
        assert_eq!(sata(3).host_disk_ports(), [0, 1, 5]);
        assert_eq!(sata(4).host_disk_ports(), [0, 1, 3]);
        c.q35 = Some(sata(3));
        assert!(
            refused(&c).contains("3 of the host's disks at most"),
            "{}",
            refused(&c)
        );
        c.host_disks = vec![d("/dev/sdb"), d("/dev/sdb")];
        assert!(refused(&c).contains("chosen twice"), "{}", refused(&c));
        c.host_disks = vec![d("/home/u/disk.img")];
        assert!(refused(&c).contains("a file in /dev"), "{}", refused(&c));
    }

    /// The USB devices a VM is given are kept as `[[usb]]` tables, checked as QEMU takes them:
    /// at most what the VM's machine takes, each once, by IDs and a port that name a device.
    #[test]
    fn usb_devices_are_checked_as_qemu_takes_them() {
        let mut c = x86_64_config();
        c.usb = vec![UsbDevice {
            id: "1050:0407".into(),
            port: Some("3-2.1".into()),
            name: "Yubico YubiKey".into(),
            serial: None,
        }];
        assert!(c.check().is_ok());
        let text = toml::to_string_pretty(&c).unwrap();
        assert_eq!(toml::from_str::<VmConfig>(&text).unwrap(), c);
        assert!(
            text.ends_with(
                "\n[[usb]]\nid = \"1050:0407\"\nport = \"3-2.1\"\nname = \"Yubico YubiKey\"\n"
            ),
            "{text}"
        );
        let u = |id: &str, port: Option<&str>| UsbDevice {
            id: id.into(),
            port: port.map(String::from),
            name: String::new(),
            serial: None,
        };
        // Saved without a port or a name, it reads back so.
        c.usb = vec![u("0403:6001", None)];
        let text = toml::to_string_pretty(&c).unwrap();
        assert!(text.ends_with("\n[[usb]]\nid = \"0403:6001\"\n"), "{text}");
        assert_eq!(toml::from_str::<VmConfig>(&text).unwrap(), c);
        let refused = |c: &VmConfig| format!("{:#}", c.check().unwrap_err());
        // An x86-64 VM takes 96, what 17 controllers hold less the 4 ports a start leaves free;
        // an arm64 VM 4, on the machine's own controller. Each refusal says both.
        let many = |n: usize| -> Vec<UsbDevice> {
            (1..=n).map(|i| u(&format!("1050:{i:04x}"), None)).collect()
        };
        c.usb = many(97);
        assert_eq!(
            refused(&c),
            format!(
                "{}: an x86-64 VM takes 96 USB devices at most (an arm64 VM takes 4), not 97",
                c.name
            )
        );
        c.usb.pop();
        assert!(c.check().is_ok());
        let mut a = x86_64_config();
        a.profile = Profile::VmappleArm64;
        a.q35 = None;
        a.vmapple = Some(Vmapple {
            aux: "aux.img".into(),
            ecid: 0x9e35_f01e_dc0c_5536,
            serial: None,
            sip_off: false,
        });
        a.usb = many(5);
        assert_eq!(
            refused(&a),
            format!(
                "{}: an arm64 VM takes 4 USB devices at most (an x86-64 VM takes 96), not 5",
                a.name
            )
        );
        a.usb.pop();
        assert!(a.check().is_ok());
        c.usb = vec![u("1050:0407", None), u("1050:0407", None)];
        assert!(refused(&c).contains("chosen twice"), "{}", refused(&c));
        // Two alike, each in its port, are two devices.
        c.usb = vec![u("0403:6001", Some("1-4")), u("0403:6001", Some("2-1.2"))];
        assert!(c.check().is_ok());
        for bad in [
            "1050:407",
            "1050-0407",
            "10500407",
            "1050:04g7",
            ":0407",
            "1050:0407 ",
        ] {
            c.usb = vec![u(bad, None)];
            assert!(refused(&c).contains("such as 1050:0407"), "{bad:?}");
        }
        for bad in [
            "3",
            "3-",
            "0-1",
            "3-0",
            "3-2.1,x=y",
            "3-2.1.1.1.1.1.1.1",
            "3-02",
            "a-1",
        ] {
            c.usb = vec![u("1050:0407", Some(bad))];
            assert!(refused(&c).contains("names no USB port"), "{bad:?}");
        }
        assert_eq!(parse_usb_port("3-2.1"), Some((3, "2.1")));
        assert_eq!(parse_usb_port("1-10"), Some((1, "10")));
    }

    #[test]
    fn config_round_trips_through_toml() {
        let mut c = x86_64_config();
        let text = toml::to_string_pretty(&c).unwrap();
        assert_eq!(toml::from_str::<VmConfig>(&text).unwrap(), c);
        for g in Graphics::ALL {
            c.graphics = Some(g);
            let text = toml::to_string_pretty(&c).unwrap();
            assert!(
                text.contains(&format!("graphics = \"{}\"\n", g.id())),
                "{text}"
            );
            assert_eq!(toml::from_str::<VmConfig>(&text).unwrap(), c);
        }
    }

    /// A VM whose settings name no graphics runs reims-vgpu's own device. Settings an older
    /// reims-ctl saved for apple-gfx read as reims-vgpu, and save naming it; the names parse
    /// back to their devices.
    #[test]
    fn a_vm_naming_no_graphics_or_apple_gfx_runs_reims_vgpu() {
        let mut c = x86_64_config();
        let text = toml::to_string_pretty(&c).unwrap();
        assert!(!text.contains("graphics"), "{text}");
        let loaded = toml::from_str::<VmConfig>(&text).unwrap();
        assert_eq!(loaded.graphics(), Graphics::ReimsVgpu);
        assert_eq!(toml::to_string_pretty(&loaded).unwrap(), text);
        c.graphics = Some(Graphics::ReimsVgpu);
        let ours = toml::to_string_pretty(&c).unwrap();
        let apple = ours.replace("graphics = \"reims-vgpu\"", "graphics = \"apple-gfx\"");
        assert_ne!(apple, ours);
        let loaded = toml::from_str::<VmConfig>(&apple).unwrap();
        assert_eq!(loaded.graphics, Some(Graphics::ReimsVgpu));
        assert_eq!(toml::to_string_pretty(&loaded).unwrap(), ours);
        for g in Graphics::ALL {
            assert_eq!(Graphics::parse(g.id()).unwrap(), g);
        }
        for gone in ["apple-gfx", "vga"] {
            assert!(Graphics::parse(gone).is_err(), "{gone}");
        }
    }

    /// A VM whose settings name no controller has its disk on SATA until a start moves it to
    /// NVMe, which it does only with no installer attached; one whose settings name SATA saves
    /// it as `ahci`, and keeps it there.
    #[test]
    fn a_vm_naming_no_disk_controller_moves_to_nvme_and_one_naming_sata_stays() {
        let mut c = x86_64_config();
        let text = toml::to_string_pretty(&c).unwrap();
        assert!(text.contains("disk_controller = \"nvme\"\n"), "{text}");
        let none = text.replace("disk_controller = \"nvme\"\n", "");
        let mut q = toml::from_str::<VmConfig>(&none).unwrap().q35.unwrap();
        assert_eq!(q.disk_controller, None);
        assert_eq!(q.controller(), DiskController::Ahci);
        c.q35.as_mut().unwrap().disk_controller = None;
        assert_eq!(toml::to_string_pretty(&c).unwrap(), none);
        // With its installer attached, it stays on SATA.
        assert!(q.installer.is_some());
        assert!(!q.moves_to_nvme());
        assert_eq!(q.controller_at_start(), DiskController::Ahci);
        assert!(!q.move_to_nvme());
        assert_eq!(q.disk_controller, None);
        // Ejected, it moves, once.
        q.installer = None;
        assert!(q.moves_to_nvme());
        assert_eq!(q.controller_at_start(), DiskController::Nvme);
        assert!(q.move_to_nvme());
        assert_eq!(q.disk_controller, Some(DiskController::Nvme));
        assert!(!q.move_to_nvme());
        // SATA chosen is written, and read back as chosen: it never moves.
        let sata = text.replace("\"nvme\"", "\"ahci\"");
        c.q35.as_mut().unwrap().disk_controller = Some(DiskController::Ahci);
        assert_eq!(toml::to_string_pretty(&c).unwrap(), sata);
        let mut q = toml::from_str::<VmConfig>(&sata).unwrap().q35.unwrap();
        q.installer = None;
        assert_eq!(q.disk_controller, Some(DiskController::Ahci));
        assert!(!q.moves_to_nvme());
        assert!(!q.move_to_nvme());
        assert_eq!(q.controller_at_start(), DiskController::Ahci);
        // The settings name each controller by the id `set --disk-controller` takes.
        for d in DiskController::ALL {
            assert_eq!(DiskController::parse(d.id()).unwrap(), d);
            let named = text.replace("\"nvme\"", &format!("\"{}\"", d.id()));
            let q = toml::from_str::<VmConfig>(&named).unwrap().q35.unwrap();
            assert_eq!(q.disk_controller, Some(d));
            assert_eq!(q.controller(), d);
        }
        let e = DiskController::parse("sata").unwrap_err().to_string();
        assert!(e.contains("ahci, nvme or virtio"), "{e}");
    }

    /// Settings that name SATA keep `disk_controller = "ahci"` through a save over their file,
    /// and settings that name none keep naming none ([`Vm::save`]).
    #[test]
    fn a_save_keeps_sata_chosen_apart_from_none_named() {
        let env = crate::testenv::Env::new("vm-sata-kept");
        let dir = env.root.join("vm");
        std::fs::create_dir_all(&dir).unwrap();
        let mut c = x86_64_config();
        c.q35.as_mut().unwrap().disk_controller = None;
        let none = toml::to_string_pretty(&c).unwrap();
        assert!(!none.contains("disk_controller"), "{none}");
        std::fs::write(dir.join(CONFIG_FILE), &none).unwrap();
        let mut vm = Vm::load(&dir).unwrap();
        vm.config.cpus += 1;
        vm.save().unwrap();
        let saved = std::fs::read_to_string(dir.join(CONFIG_FILE)).unwrap();
        assert!(!saved.contains("disk_controller"), "{saved}");
        vm.config.q35.as_mut().unwrap().disk_controller = Some(DiskController::Ahci);
        vm.save().unwrap();
        let saved = std::fs::read_to_string(dir.join(CONFIG_FILE)).unwrap();
        assert!(saved.contains("disk_controller = \"ahci\"\n"), "{saved}");
        let vm = Vm::load(&dir).unwrap();
        let q = vm.config.q35.as_ref().unwrap();
        assert_eq!(q.disk_controller, Some(DiskController::Ahci));
    }

    /// What an older reims-ctl saved for apple-gfx alone (video acceleration, HiDPI and the
    /// refresh rate) is read past, and left out of the next save. The displays' count it saved
    /// (1 to 8) comes back as reims-vgpu's, one above 4 as 4, and is saved only above 1.
    #[test]
    fn apple_gfx_s_settings_are_read_past() {
        let c = x86_64_config();
        let text = toml::to_string_pretty(&c).unwrap();
        assert!(!text.contains("count"), "{text}");
        for (saved, count) in [(1, 1), (2, 2), (3, 3), (4, 4), (5, 4), (8, 4)] {
            let old = text.replace(
                "[display]\n",
                &format!(
                    "video_acceleration = false\n\n[display]\ncount = {saved}\nhidpi = true\n\
                     refresh = 120\n"
                ),
            );
            assert_ne!(old, text);
            let loaded = toml::from_str::<VmConfig>(&old).unwrap();
            let mut want = c.clone();
            want.display.count = count;
            assert_eq!(loaded, want, "{saved}");
            assert_eq!(loaded.display.refresh_rate, None, "refresh sets no rate");
            assert!(loaded.check().is_ok(), "{saved}");
            let saved_again = toml::to_string_pretty(&loaded).unwrap();
            if count == 1 {
                assert_eq!(saved_again, text);
            } else {
                assert_eq!(
                    saved_again,
                    text.replace("[display]\n", &format!("[display]\ncount = {count}\n"))
                );
            }
        }
    }

    /// A VM's refresh rate is a number of hertz, 1 to 1000, or auto, none; 0, a negative rate, one
    /// above 1000 and what is no number are refused with a plain message, at set and at save.
    /// It is saved as `refresh_rate`, and comes back as it was, a whole number written by hand
    /// too; none is not saved. apple-gfx's retired `refresh` never sets it
    /// ([`apple_gfx_s_settings_are_read_past`]).
    #[test]
    fn a_refresh_rate_is_a_number_of_hertz() {
        assert_eq!(parse_refresh_rate("60").unwrap(), Some(60.0));
        assert_eq!(parse_refresh_rate(" 59.94 ").unwrap(), Some(59.94));
        assert_eq!(parse_refresh_rate("1").unwrap(), Some(1.0));
        assert_eq!(parse_refresh_rate("1000").unwrap(), Some(1000.0));
        assert_eq!(parse_refresh_rate("auto").unwrap(), None);
        assert_eq!(parse_refresh_rate("Auto").unwrap(), None);
        for (bad, says) in [
            ("0", "a refresh rate is 1 to 1000 Hz, not 0"),
            ("-60", "not -60"),
            ("0.5", "not 0.5"),
            ("1000.5", "not 1000.5"),
            ("NaN", "not NaN"),
            ("inf", "not inf"),
            (
                "60Hz",
                "a number of hertz, such as 60 or 59.94, or auto, not \"60Hz\"",
            ),
            ("", "a number of hertz"),
            ("fast", "a number of hertz"),
        ] {
            let e = parse_refresh_rate(bad).unwrap_err().to_string();
            assert!(e.contains(says), "{bad:?}: {e}");
        }
        let mut c = x86_64_config();
        let text = toml::to_string_pretty(&c).unwrap();
        assert!(!text.contains("refresh"), "none is not saved: {text}");
        c.display.refresh_rate = Some(120.0);
        assert!(c.check().is_ok());
        let saved = toml::to_string_pretty(&c).unwrap();
        assert!(saved.contains("refresh_rate = 120.0\n"), "{saved}");
        assert_eq!(toml::from_str::<VmConfig>(&saved).unwrap(), c);
        let whole = saved.replace("refresh_rate = 120.0\n", "refresh_rate = 120\n");
        assert_eq!(toml::from_str::<VmConfig>(&whole).unwrap(), c);
        for bad in [0.0, -60.0, 1001.0, f64::NAN] {
            c.display.refresh_rate = Some(bad);
            let e = c.check().unwrap_err().to_string();
            assert!(e.contains("a refresh rate is 1 to 1000 Hz"), "{bad}: {e}");
        }
    }

    /// A save keeps what a newer reims-ctl wrote into a VM's settings, as an interface open since
    /// before an update, or an older build a switch of channel installed, saves them. A key of the
    /// newer build's own, one in a table this build has, and a table of its own stay as written,
    /// byte for byte, and only the changed setting's line differs. A save that changes nothing
    /// writes the same bytes.
    #[test]
    fn a_save_keeps_what_a_newer_build_wrote() {
        let env = crate::testenv::Env::new("newer-settings");
        let dir = env.root.join("t");
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join(CONFIG_FILE);
        Vm {
            dir: dir.clone(),
            config: x86_64_config(),
        }
        .save()
        .unwrap();
        let ours = std::fs::read_to_string(&file).unwrap();
        let newer = ours
            .replacen(
                "stop_timeout_secs = 90\n",
                "stop_timeout_secs = 90\npacing = \"smooth\"\n",
                1,
            )
            .replacen("[display]\n", "[display]\nhdr = \"pq\"\n", 1)
            .replacen(
                "[q35]\n",
                "[snapshots]\nkeep = 3\nnames = [\"a\", \"b\"]\n\n[q35]\n",
                1,
            );
        for added in ["pacing = ", "hdr = ", "[snapshots]"] {
            assert!(newer.contains(added), "{added}: {newer}");
        }
        std::fs::write(&file, &newer).unwrap();
        let mut vm = Vm::load(&dir).unwrap();
        assert_eq!(vm.config, x86_64_config());
        vm.save().unwrap();
        assert_eq!(std::fs::read_to_string(&file).unwrap(), newer);
        vm.config.memory_mib = 16384;
        vm.save().unwrap();
        let edited = newer.replacen("memory_mib = 8192\n", "memory_mib = 16384\n", 1);
        assert_ne!(edited, newer);
        assert_eq!(std::fs::read_to_string(&file).unwrap(), edited);
    }

    /// Every kind of change a save makes keeps what a newer build wrote: a cleared setting's key
    /// goes, a key is added to a table, a `[[usb]]` table removed beside one kept leaves the kept
    /// one's own keys, and a `[[host_disk]]` table is added. What an older build wrote and this
    /// one retired goes ([`RETIRED`]).
    #[test]
    fn every_kind_of_change_keeps_what_a_newer_build_wrote() {
        let env = crate::testenv::Env::new("newer-settings-changes");
        let dir = env.root.join("t");
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join(CONFIG_FILE);
        let usb = |id: &str, name: &str| UsbDevice {
            id: id.into(),
            port: None,
            name: name.into(),
            serial: None,
        };
        let mut c = x86_64_config();
        c.usb = vec![usb("1050:0407", "key"), usb("046d:c52b", "receiver")];
        Vm {
            dir: dir.clone(),
            config: c,
        }
        .save()
        .unwrap();
        let ours = std::fs::read_to_string(&file).unwrap();
        let newer = ours
            .replacen(
                "stop_timeout_secs = 90\n",
                "stop_timeout_secs = 90\npacing = \"smooth\"\nvideo_acceleration = false\n",
                1,
            )
            .replacen("[display]\n", "[display]\nhdr = \"pq\"\nhidpi = true\n", 1)
            .replacen(
                "id = \"046d:c52b\"\n",
                "id = \"046d:c52b\"\nspeed = \"high\"\n",
                1,
            );
        assert!(newer.contains("speed = "), "{newer}");
        std::fs::write(&file, &newer).unwrap();
        let mut vm = Vm::load(&dir).unwrap();
        vm.config.q35.as_mut().unwrap().installer = None;
        vm.config.extra_env.insert("B".into(), "c".into());
        vm.config.usb.remove(0);
        vm.config.host_disks.push(HostDiskChoice {
            path: "/dev/disk/by-id/ata-disk".into(),
            name: String::new(),
        });
        vm.save().unwrap();
        let saved = std::fs::read_to_string(&file).unwrap();
        assert_eq!(Vm::load(&dir).unwrap().config, vm.config);
        for kept in [
            "pacing = \"smooth\"\n",
            "[display]\nhdr = \"pq\"\n",
            "id = \"046d:c52b\"\nspeed = \"high\"\n",
            "B = \"c\"\n",
            "[[host_disk]]\n",
        ] {
            assert!(saved.contains(kept), "{kept}: {saved}");
        }
        for gone in ["video_acceleration", "hidpi", "installer = ", "1050:0407"] {
            assert!(!saved.contains(gone), "{gone}: {saved}");
        }
    }

    /// A save over settings this build can't read, here a graphics device a newer build added,
    /// is refused, naming the file, and leaves the file as it was: a plain write would drop
    /// what this build doesn't know.
    #[test]
    fn a_save_over_settings_this_build_cannot_read_leaves_them() {
        let env = crate::testenv::Env::new("unreadable-settings");
        let dir = env.root.join("t");
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join(CONFIG_FILE);
        let vm = Vm {
            dir: dir.clone(),
            config: x86_64_config(),
        };
        vm.save().unwrap();
        let newer = format!(
            "graphics = \"a-newer-device\"\n{}",
            std::fs::read_to_string(&file).unwrap()
        );
        std::fs::write(&file, &newer).unwrap();
        let e = vm.save().unwrap_err();
        let refused = e
            .downcast_ref::<crate::record::Refused>()
            .unwrap_or_else(|| panic!("not refused: {e:#}"));
        assert_eq!(refused.file, file);
        assert_eq!(std::fs::read_to_string(&file).unwrap(), newer);
        assert_eq!(crate::record::left_beside(&file), Vec::<PathBuf>::new());
    }

    /// A save over settings whose file is there and this build can't read, as one that isn't
    /// UTF-8 or that its mode keeps from the user, is refused, naming the file, and leaves the file
    /// byte for byte: taken for no file, it would be written over with this build's settings.
    #[test]
    fn a_save_over_a_settings_file_this_build_cannot_read_leaves_it() {
        let env = crate::testenv::Env::new("unreadable-settings-file");
        let dir = env.root.join("t");
        let vm = Vm {
            dir: dir.clone(),
            config: x86_64_config(),
        };
        let file = dir.join(CONFIG_FILE);
        crate::record::assert_unreadable_refused(&file, &|| vm.save());
        assert_eq!(crate::record::left_beside(&file), Vec::<PathBuf>::new());
    }

    /// The registry's save over a file this build can't read, as one that isn't UTF-8 or that its
    /// mode keeps from the user, is refused, naming the file, and leaves the file byte for byte.
    #[test]
    fn the_registry_s_save_over_a_file_this_build_cannot_read_leaves_it() {
        let _env = crate::testenv::Env::new("unreadable-registry");
        let mut reg = Registry::default();
        reg.add("a", Path::new("/vms/a")).unwrap();
        crate::record::assert_unreadable_refused(&paths::registry_file(), &|| reg.save());
    }

    /// A VM's settings and the list of VMs are each on the disk before the save's rename gives them
    /// their name.
    #[test]
    fn a_vms_settings_and_the_list_are_synced_before_they_are_renamed() {
        let env = crate::testenv::Env::new("synced-settings");
        let vm = Vm {
            dir: env.root.join("t"),
            config: x86_64_config(),
        };
        let synced = crate::record::assert_synced_before_renamed;
        synced(&vm.dir.join(CONFIG_FILE), &|| vm.save());
        let mut reg = Registry::default();
        reg.add("a", Path::new("/vms/a")).unwrap();
        synced(&paths::registry_file(), &|| reg.save());
    }

    /// Changes of a VM's settings made at once, as by two `reims-ctl set`, here from two threads,
    /// each of another setting over and over, all stay; one that fails saves nothing. The two start
    /// each change together, so that one waits for one change of the other's, however long a busy
    /// disk makes a save, and not for all of them.
    #[test]
    fn two_changes_of_a_vms_settings_at_once_are_both_kept() {
        let env = crate::testenv::Env::new("vm-two-changes");
        let vm = Vm {
            dir: env.root.join("t"),
            config: x86_64_config(),
        };
        std::fs::create_dir_all(&vm.dir).unwrap();
        vm.save().unwrap();
        let (timeout, memory) = (vm.config.stop_timeout_secs, vm.config.memory_mib);
        let together = std::sync::Barrier::new(2);
        // Each one's refusals: a panic would leave the other at the barrier.
        let changes = |change: fn(&mut VmConfig)| -> Vec<String> {
            let each = |_| {
                together.wait();
                let done = Vm::change(&vm.dir, |vm| {
                    change(&mut vm.config);
                    Ok(())
                });
                done.err().map(|e| format!("{e:#}"))
            };
            (0..50).filter_map(each).collect()
        };
        let refused = std::thread::scope(|s| {
            let other = s.spawn(|| changes(|c| c.stop_timeout_secs += 1));
            [changes(|c| c.memory_mib += 1), other.join().unwrap()].concat()
        });
        assert!(refused.is_empty(), "{refused:?}");
        let failed = Vm::change(&vm.dir, |vm| -> Result<()> {
            vm.config.memory_mib = 1;
            bail!("no")
        });
        assert_eq!(failed.unwrap_err().to_string(), "no");
        let now = Vm::load(&vm.dir).unwrap().config;
        assert_eq!(
            (now.stop_timeout_secs, now.memory_mib),
            (timeout + 50, memory + 50)
        );
    }

    /// Saves two lists of VMs over each other from two threads, each its own 100 times through
    /// `save`, and gives each save's refusal, once it checked that every read of the registry
    /// meanwhile was one list whole, never a mix of the two or a cut, and that no save left its
    /// file behind. The two start each save together, so that one waits for one save of the other's,
    /// however long a busy disk makes it, and not for all of them.
    fn two_savers_of_the_registry(save: fn(&Registry) -> Result<()>) -> Vec<String> {
        let list = |name: &str| {
            let mut reg = Registry::default();
            // Many VMs, so that a write takes a while.
            for n in 0..200 {
                let dir = PathBuf::from(format!("/vms/{name}{n}"));
                reg.add(&format!("{name}{n}"), &dir).unwrap();
            }
            reg
        };
        let lists = [list("a"), list("b")];
        lists[0].save().unwrap();
        let done = std::sync::atomic::AtomicBool::new(false);
        let together = &std::sync::Barrier::new(2);
        let (refused, torn) = std::thread::scope(|s| {
            let savers = lists.each_ref().map(|reg| {
                s.spawn(move || {
                    let each = |_| {
                        together.wait();
                        save(reg).err().map(|e| format!("{e:#}"))
                    };
                    (0..100).filter_map(each).collect::<Vec<String>>()
                })
            });
            // How many reads were not one list whole, and the first few.
            let reader = s.spawn(|| {
                let mut torn = (0, Vec::new());
                while !done.load(std::sync::atomic::Ordering::Relaxed) {
                    let why = match Registry::load() {
                        Ok(read) if lists.contains(&read) => continue,
                        Ok(read) => format!("a list of {} VMs", read.vms.len()),
                        Err(e) => format!("{e:#}"),
                    };
                    torn.0 += 1;
                    if torn.1.len() < 3 {
                        torn.1.push(why);
                    }
                }
                torn
            });
            let refused: Vec<String> = savers.into_iter().flat_map(|t| t.join().unwrap()).collect();
            done.store(true, std::sync::atomic::Ordering::Relaxed);
            (refused, reader.join().unwrap())
        });
        assert_eq!(torn.0, 0, "reads not one list whole, as {:?}", torn.1);
        assert_eq!(
            crate::record::left_beside(&paths::registry_file()),
            Vec::<PathBuf>::new()
        );
        refused
    }

    /// Two saves of the registry at once, as two reims-ctl open make them ([`Registry::change`],
    /// which takes the registry's lock), leave one list whole, and each succeeds.
    #[test]
    fn two_saves_of_the_registry_at_once_both_succeed() {
        let _env = crate::testenv::Env::new("registry-two-saves");
        let refused = two_savers_of_the_registry(|list| {
            Registry::change(&mut |_| (), |now| {
                now.clone_from(list);
                Ok(())
            })
        });
        assert!(refused.is_empty(), "{refused:?}");
    }

    /// Two saves that take no lock, as where the file system has none, leave one list whole too.
    /// That each succeeds is no promise of reims-ctl's, whose changes of the registry take the
    /// lock: Windows refuses a rename onto a file that another save is replacing, and a save it
    /// refuses for [`crate::os::HELD_FILE`] fails, as one did in CI. It names the file then.
    #[test]
    fn two_saves_of_the_registry_without_its_lock_leave_one_list_whole() {
        let _env = crate::testenv::Env::new("registry-two-saves-unlocked");
        let refused = two_savers_of_the_registry(Registry::save);
        let file = paths::registry_file().display().to_string();
        assert!(refused.iter().all(|e| e.contains(&file)), "{refused:?}");
        assert!(refused.len() < 200, "no save succeeded: {:?}", refused[0]);
        assert!(cfg!(windows) || refused.is_empty(), "{refused:?}");
    }

    /// Two reims-ctl that change the registry at once, here two threads, one putting VMs on it and
    /// one taking others off, each a VM at a time: every VM put on it stays, and every one taken
    /// off is gone, on a busy disk too, where each change takes 0.1 s and one of the two waits for
    /// many of the other's.
    #[test]
    fn two_changes_of_the_registry_at_once_are_both_kept() {
        let _env = crate::testenv::Env::new("registry-two-changes");
        let names = |of: &str| -> Vec<String> { (0..30).map(|n| format!("{of}{n:02}")).collect() };
        let (new, old) = (names("new"), names("old"));
        for each in [Duration::ZERO, Duration::from_millis(100)] {
            let add = |name: &String, each| {
                Registry::change(&mut |_| (), |reg| {
                    std::thread::sleep(each);
                    reg.add(name, &Path::new("/vms").join(name))
                })
                .unwrap();
            };
            Registry::default().save().unwrap();
            old.iter().for_each(|name| add(name, Duration::ZERO));
            std::thread::scope(|s| {
                s.spawn(|| new.iter().for_each(|name| add(name, each)));
                s.spawn(|| {
                    for name in &old {
                        let gone = Registry::change(&mut |_| (), |reg| {
                            std::thread::sleep(each);
                            Ok(reg.remove(name))
                        });
                        assert!(gone.unwrap().is_some(), "{name}");
                    }
                });
            });
            let left = Registry::load().unwrap().vms;
            assert_eq!(
                left.iter().map(|e| &e.name).collect::<Vec<_>>(),
                new.iter().collect::<Vec<_>>(),
                "{each:?} a change"
            );
        }
    }

    /// The registry's lock as another process, 4242, holds it.
    pub(crate) fn changing_by_another() -> std::fs::File {
        let file = paths::registry_file();
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        let lock = std::fs::File::create(file.with_extension("lock")).unwrap();
        lock.lock().unwrap();
        let by = "4242\nreims-ctl create\nchanging it\n";
        std::fs::write(file.with_extension("lock-by"), by).unwrap();
        lock
    }

    /// A change is refused, naming who holds the registry, where that one never lets go and
    /// changes nothing, and the list stays as it was; it is made once the other one ended, though
    /// the file that named it is still there.
    #[test]
    fn a_change_of_the_registry_never_goes_past_a_stuck_one() {
        let _env = crate::testenv::Env::new("registry-stuck-change");
        let add = |name: &str| {
            let wait = Some(Duration::from_millis(300));
            Registry::change_within(wait, &mut |_| (), |reg| reg.add(name, Path::new("/vms/x")))
        };
        add("a").unwrap();
        let list = || std::fs::read(paths::registry_file()).unwrap();
        let (before, stuck) = (list(), changing_by_another());
        assert_eq!(
            format!("{:#}", add("b").unwrap_err()),
            "the list of VMs is busy: another reims-ctl (pid 4242, reims-ctl create) is changing \
             it. Try again once that is done. If it never ends, end that process: the list is then \
             free at once"
        );
        assert_eq!(list(), before);
        drop(stuck);
        add("b").unwrap();
        assert!(Registry::load().unwrap().find("b").is_some());
    }

    /// A lock that can't be opened is said to be so with what mends it: a folder is removed, and
    /// what a reims-ctl run with sudo left to root is given back.
    #[test]
    fn a_lock_that_cannot_be_opened_says_what_mends_it() {
        let env = crate::testenv::Env::new("registry-unopened");
        let lock = env.root.join("vms.lock");
        let said = |p: &Path| unopened(p, std::io::Error::other("why")).to_string();
        assert!(said(&lock).ends_with(" failed (why)"));
        std::fs::create_dir(&lock).unwrap();
        assert!(said(&lock).contains(". Remove it: rmdir "));
        #[cfg(unix)]
        if crate::os::uid() != 0 {
            let said = said(Path::new("/etc/passwd"));
            let mend = format!(
                ". Make it yours: sudo chown -R {} /etc",
                crate::disks::user()
            );
            assert!(said.ends_with(&mend), "{said}");
        }
    }

    /// A list of VMs that can't be written, as one on a full disk can't, is told of before a create
    /// downloads: the look for it writes a longer one beside it, and leaves nothing.
    #[test]
    fn a_list_that_cannot_be_written_is_told_of_at_once() {
        let env = crate::testenv::Env::new("registry-unwritable");
        Registry::change(&mut |_| {}, |reg| reg.add("a", &env.root.join("a"))).unwrap();
        let list = paths::registry_file();
        let before = std::fs::read(&list).unwrap();
        let names = || std::fs::read_dir(list.parent().unwrap()).unwrap().count();
        Registry::changeable().unwrap();
        let there = names();
        let mut told = Vec::new();
        reims_restore::sys::steps::refused_in_turn(
            |turn| turn.run(Registry::changeable),
            |answer, step| {
                assert_eq!(std::fs::read(&list).unwrap(), before, "{step}");
                if let Err(e) = answer {
                    let e = format!("{e:#}");
                    assert!(
                        e.contains("the list of VMs") && names() == there,
                        "{step}: {e}"
                    );
                    told.push(step.split(' ').next().unwrap().to_string());
                }
            },
        );
        assert_eq!(told, ["private_file", "sync"]);
    }

    /// A lock that can't be opened for a moment, as where a virus scanner holds it on Windows, ends
    /// no change, also at the end of a wait for another reims-ctl: its time runs from the first open
    /// that failed, not from the wait's start. Here its mode keeps the file from the test's user,
    /// from before the wait's end to after it.
    #[cfg(unix)]
    #[test]
    fn a_lock_that_does_not_open_for_a_moment_ends_no_long_wait() {
        use std::os::unix::fs::PermissionsExt;
        if crate::os::uid() == 0 {
            eprintln!("skipped: no mode keeps a file from root");
            return;
        }
        let _env = crate::testenv::Env::new("registry-lock-held-a-moment");
        // Where the host was so busy that the lock closed only after the wait's end, or stayed
        // closed for as long as one, the round says nothing: a longer one follows.
        for wait in [3, 12, 48].map(Duration::from_secs) {
            let other = changing_by_another();
            let began = Instant::now();
            let theirs = std::thread::spawn(move || {
                let until = |t: Duration| std::thread::sleep(t.saturating_sub(began.elapsed()));
                let lock = paths::registry_file().with_extension("lock");
                let mode =
                    |m| std::fs::set_permissions(&lock, PermissionsExt::from_mode(m)).unwrap();
                until(wait * 2 / 3);
                let closes = began.elapsed();
                mode(0o000);
                let closed = began.elapsed();
                until(wait * 4 / 3);
                drop(other);
                mode(0o644);
                closed < wait && began.elapsed() - closes < wait
            });
            let ours = |reg: &mut Registry| reg.add("ours", Path::new("/vms/ours"));
            let changed = Registry::change_within(Some(wait), &mut |_| (), ours);
            if theirs.join().unwrap() {
                return changed.unwrap();
            }
            let _ = std::fs::remove_file(paths::registry_file());
        }
        panic!("this host never closed and opened a file within a minute's wait");
    }

    /// A change waits for another's however long they take together, as long as it gets them done;
    /// and a VM just made waits past any bound, saying once for whom.
    #[test]
    fn a_change_of_the_registry_waits_while_another_gets_its_own_done() {
        let _env = crate::testenv::Env::new("registry-long-changes");
        // They go on past two whole waits, and say how many changes they made and the longest they
        // went without one.
        let busy = |lets_go: Duration| {
            let mut last = Instant::now();
            let lock = changing_by_another();
            std::thread::spawn(move || {
                let since = Instant::now();
                let mut longest = Duration::ZERO;
                let mut reg = Registry::load().unwrap();
                // Replaced whole, as `save` does it, but with no wait for the drive. A list read twice
                // between a cut and its write would be empty both times, as if none changed it.
                while since.elapsed() < lets_go {
                    std::thread::sleep(Duration::from_millis(100));
                    let name = format!("theirs{}", reg.vms.len());
                    reg.add(&name, Path::new("/vms/theirs")).unwrap();
                    let list = toml::to_string(&reg).unwrap();
                    let file = paths::registry_file();
                    let beside = file.with_extension("theirs");
                    std::fs::write(&beside, list).unwrap();
                    crate::os::rename_held(&beside, &file, CHANGE_WAIT).unwrap();
                    longest = longest.max(last.elapsed());
                    last = Instant::now();
                }
                drop(lock);
                (reg.vms.len(), longest.max(last.elapsed()))
            })
        };
        // Where the host was so busy that they changed nothing for a whole wait, its refusal was
        // right and the round says nothing: a longer one follows.
        let waited = [2, 12, 48]
            .map(Duration::from_secs)
            .into_iter()
            .any(|wait| {
                let other = busy(wait * 5 / 2);
                let ours = |reg: &mut Registry| reg.add("ours", Path::new("/vms/ours"));
                let changed = Registry::change_within(Some(wait), &mut |_| (), ours);
                let (theirs, longest) = other.join().unwrap();
                if changed.is_err() && longest >= wait {
                    std::fs::remove_file(paths::registry_file()).unwrap();
                    return false;
                }
                changed.unwrap();
                assert_eq!(Registry::load().unwrap().vms.len(), theirs + 1);
                true
            });
        assert!(waited, "this host kept a file from being written for 48 s");

        // Let go of once the wait has said for whom it waits.
        let mut stuck = Some(changing_by_another());
        let mut said = Vec::new();
        let mut progress = |s: &str| {
            said.push(s.to_string());
            drop(stuck.take());
        };
        Registry::change_once_free(&mut progress, |reg| reg.add("made", Path::new("/vms/made")))
            .unwrap();
        assert_eq!(
            said,
            [
                "waiting to put the VM on the list of VMs: another reims-ctl (pid 4242, reims-ctl \
                 create) is changing it"
            ]
        );
        assert!(Registry::load().unwrap().find("made").is_some());
    }

    /// The registry's save keeps what a newer reims-ctl wrote into it: a key of its own, a key in
    /// a VM's `[[vm]]` table and a table of its own stay as written, byte for byte, as a VM is
    /// added, whose table is all that changes.
    #[test]
    fn the_registry_s_save_keeps_what_a_newer_build_wrote() {
        let env = crate::testenv::Env::new("newer-registry");
        let (a, b) = (env.root.join("a"), env.root.join("b"));
        let mut reg = Registry::default();
        reg.add("a", &a).unwrap();
        reg.save().unwrap();
        let file = paths::registry_file();
        let ours = std::fs::read_to_string(&file).unwrap();
        let pinned = ours.replacen("name = \"a\"\n", "name = \"a\"\npinned = true\n", 1);
        assert_ne!(pinned, ours);
        let newer = format!("version = 2\n\n{pinned}\n[groups]\nwork = [\"a\"]\n");
        std::fs::write(&file, &newer).unwrap();
        let mut reg = Registry::load().unwrap();
        reg.add("b", &b).unwrap();
        reg.save().unwrap();
        let mut both = Registry::default();
        both.add("a", &a).unwrap();
        both.add("b", &b).unwrap();
        let both = toml::to_string_pretty(&both).unwrap();
        let b_table = both.strip_prefix(ours.as_str()).unwrap();
        let want = newer.replacen("\n[groups]", &format!("{b_table}\n[groups]"), 1);
        assert_eq!(std::fs::read_to_string(&file).unwrap(), want);
        assert_eq!(Registry::load().unwrap(), reg);
    }

    /// A VM has 1 to 4 displays, the device's most; any other count saved by hand is refused.
    #[test]
    fn a_vm_has_1_to_4_displays() {
        let mut c = x86_64_config();
        for n in 1..=DISPLAYS_MAX {
            c.display.count = n;
            assert!(c.check().is_ok(), "{n}");
            assert_eq!(c.display.qemu_displays(), (n > 1).then_some(n));
            assert_eq!(c.display.qemu_connected(), (1 << n) - 1);
            let text = toml::to_string_pretty(&c).unwrap();
            assert_eq!(toml::from_str::<VmConfig>(&text).unwrap(), c);
        }
        let text = toml::to_string_pretty(&c).unwrap();
        for bad in [0, 9, 100] {
            let hand = text.replace("count = 4", &format!("count = {bad}"));
            let loaded = toml::from_str::<VmConfig>(&hand).unwrap();
            let e = format!("{:#}", loaded.check().unwrap_err());
            assert!(e.contains("1 to 4 displays"), "{bad}: {e}");
        }
    }

    /// VMware SVGA has one display: more are refused where they are given with it, and a count
    /// kept from reims-vgpu waits unused there, as the resolution does.
    #[test]
    fn vmware_svga_has_one_display() {
        let mut d = Display::default();
        for g in Graphics::ALL {
            assert!(d.check_on(g).is_ok(), "{g:?}");
        }
        d.count = 2;
        assert!(d.check_on(Graphics::ReimsVgpu).is_ok());
        let e = format!("{:#}", d.check_on(Graphics::VmwareSvga).unwrap_err());
        assert!(e.contains("VMware SVGA has one display"), "{e}");
        d.count = 0;
        let e = format!("{:#}", d.check_on(Graphics::ReimsVgpu).unwrap_err());
        assert!(e.contains("1 to 4 displays"), "{e}");
        let mut c = x86_64_config();
        c.display.count = 2;
        c.graphics = Some(Graphics::VmwareSvga);
        assert!(c.check().is_ok());
    }

    /// The `capture` an older reims-ctl saved, on or off, is read past with no error, and the
    /// next save leaves it out: the windows have no such setting.
    #[test]
    fn a_saved_capture_is_read_past_and_left_out() {
        let c = x86_64_config();
        let text = toml::to_string_pretty(&c).unwrap();
        assert!(!text.contains("capture"), "{text}");
        for saved in ["capture = false", "capture = true"] {
            let old = text.replacen("[display]\n", &format!("[display]\n{saved}\n"), 1);
            assert!(old.contains(saved), "{old}");
            let read = toml::from_str::<VmConfig>(&old).unwrap();
            assert_eq!(read, c);
            assert!(!toml::to_string_pretty(&read).unwrap().contains("capture"));
        }
    }

    /// A VM an earlier create saved with an SSH port of 0 has no forward, as `set --ssh-port 0`
    /// gives.
    #[test]
    fn a_saved_ssh_port_of_0_is_no_forward() {
        let mut c = x86_64_config();
        let text = toml::to_string_pretty(&c).unwrap();
        assert!(text.contains("ssh_port = 2222"), "{text}");
        let zero = text.replace("ssh_port = 2222", "ssh_port = 0");
        assert_eq!(
            toml::from_str::<VmConfig>(&zero).unwrap().network.ssh_port,
            None
        );
        c.network.ssh_port = None;
        let none = toml::to_string_pretty(&c).unwrap();
        assert_eq!(toml::from_str::<VmConfig>(&none).unwrap(), c);
    }

    /// A forward as `--forward` spells one reads as the forward it names, and goes back
    /// to QEMU as the `hostfwd` it was given, protocol and guest address included; what
    /// is not a forward (no `-` before the guest port, a port of 0, a bind that is
    /// neither this host alone nor every interface) is refused.
    #[test]
    fn a_forward_parses_as_qemu_spells_it() {
        let cases = [
            (
                "tcp:127.0.0.1:2222-:22",
                Forward {
                    protocol: ForwardProtocol::Tcp,
                    bind: ForwardBind::Loopback,
                    host_port: 2222,
                    guest_addr: None,
                    guest_port: 22,
                },
                "tcp:127.0.0.1:2222-:22",
            ),
            (
                "tcp:0.0.0.0:1445-:445",
                Forward {
                    protocol: ForwardProtocol::Tcp,
                    bind: ForwardBind::All,
                    host_port: 1445,
                    guest_addr: None,
                    guest_port: 445,
                },
                "tcp:0.0.0.0:1445-:445",
            ),
            (
                "udp:0.0.0.0:5353-:5353",
                Forward {
                    protocol: ForwardProtocol::Udp,
                    bind: ForwardBind::All,
                    host_port: 5353,
                    guest_addr: None,
                    guest_port: 5353,
                },
                "udp:0.0.0.0:5353-:5353",
            ),
            (
                "127.0.0.1:5900-:5900",
                Forward {
                    protocol: ForwardProtocol::Tcp,
                    bind: ForwardBind::Loopback,
                    host_port: 5900,
                    guest_addr: None,
                    guest_port: 5900,
                },
                "tcp:127.0.0.1:5900-:5900",
            ),
            (
                "tcp:loopback:2222-10.0.2.15:22",
                Forward {
                    protocol: ForwardProtocol::Tcp,
                    bind: ForwardBind::Loopback,
                    host_port: 2222,
                    guest_addr: Some(Ipv4Addr::new(10, 0, 2, 15)),
                    guest_port: 22,
                },
                "tcp:127.0.0.1:2222-10.0.2.15:22",
            ),
            (
                "TCP:all:8080-:80",
                Forward {
                    protocol: ForwardProtocol::Tcp,
                    bind: ForwardBind::All,
                    host_port: 8080,
                    guest_addr: None,
                    guest_port: 80,
                },
                "tcp:0.0.0.0:8080-:80",
            ),
        ];
        for (given, want, hostfwd) in cases {
            let forward = Forward::parse(given).unwrap();
            assert_eq!(forward, want, "{given}");
            assert_eq!(forward.hostfwd(), hostfwd, "{given}");
        }
        for given in [
            "",
            "none",
            "tcp:127.0.0.1:2222:22",
            "tcp:127.0.0.1:2222-:0",
            "tcp:127.0.0.1:0-:22",
            "tcp:127.0.0.1:99999-:22",
            "sctp:127.0.0.1:2222-:22",
            "tcp:10.0.2.2:2222-:22",
            "tcp:127.0.0.1:2222-not-an-ip:22",
            "tcp:127.0.0.1-:22",
        ] {
            assert!(Forward::parse(given).is_err(), "{given}");
        }
    }

    /// Forwards a VM was given are saved and read back; settings that hold none, as
    /// every VM made before them does, read with none and save without any.
    #[test]
    fn forwards_round_trip_and_settings_without_any_have_none() {
        let mut c = x86_64_config();
        c.network.forwards = vec![
            Forward::parse("tcp:0.0.0.0:1445-:445").unwrap(),
            Forward::parse("udp:127.0.0.1:5353-10.0.2.15:5353").unwrap(),
        ];
        let text = toml::to_string_pretty(&c).unwrap();
        assert!(text.contains("forwards"), "{text}");
        assert_eq!(toml::from_str::<VmConfig>(&text).unwrap(), c);

        let plain = x86_64_config();
        let text = toml::to_string_pretty(&plain).unwrap();
        assert!(!text.contains("forwards"), "{text}");
        assert_eq!(toml::from_str::<VmConfig>(&text).unwrap(), plain);
    }

    /// A saved forward that leaves its protocol and bind out is TCP on this host alone,
    /// as `--forward` without them is.
    #[test]
    fn a_saved_forward_may_leave_its_protocol_and_bind_to_the_defaults() {
        let n: Network =
            toml::from_str("forwards = [{ host_port = 1445, guest_port = 445 }]\n").unwrap();
        assert_eq!(
            n.forwards,
            vec![Forward {
                protocol: ForwardProtocol::Tcp,
                bind: ForwardBind::Loopback,
                host_port: 1445,
                guest_addr: None,
                guest_port: 445,
            }]
        );
    }

    /// One host port under one protocol forwarded twice (the SSH port's included) and a
    /// port of 0 are refused, where the same port under the other protocol is another
    /// forward, and forwards under a networking that is off are held, not refused.
    #[test]
    fn a_forward_given_twice_or_over_the_ssh_port_is_refused() {
        let mut c = x86_64_config();
        let smb = Forward::parse("tcp:0.0.0.0:1445-:445").unwrap();
        c.network.forwards = vec![smb, smb];
        assert!(c.check().is_err());

        let same_port_this_host = Forward::parse("tcp:127.0.0.1:1445-:445").unwrap();
        c.network.forwards = vec![smb, same_port_this_host];
        assert!(c.check().is_err());

        let udp = Forward::parse("udp:0.0.0.0:1445-:1445").unwrap();
        c.network.forwards = vec![smb, udp];
        c.check().unwrap();

        // The fixture's SSH forward is tcp on 2222.
        let ssh_again = Forward::parse("tcp:0.0.0.0:2222-:22").unwrap();
        c.network.forwards = vec![ssh_again];
        assert!(c.check().is_err());

        c.network.forwards = vec![Forward {
            protocol: ForwardProtocol::Tcp,
            bind: ForwardBind::Loopback,
            host_port: 0,
            guest_addr: None,
            guest_port: 22,
        }];
        assert!(c.check().is_err());

        let mut off = x86_64_config();
        off.network.enabled = false;
        off.network.forwards = vec![Forward::parse("tcp:0.0.0.0:1445-:445").unwrap()];
        off.check().unwrap();
    }

    /// A VM a reims-ctl from before its paths on Windows had `\` alone made there: the registry
    /// names its directory, and its settings its installer, with `/` inside the path, as that
    /// reims-ctl joined `.local/share` in one part (`C:\Users\me\.local/share\reims-ctl\vms\old`).
    /// On Windows both are read in Windows' own form, so the messages and QEMU's command that
    /// name them, or a file in the directory, show `\` alone, and the registry's next save
    /// writes the directory so; a QEMU started from the recorded directory still runs the VM.
    /// Elsewhere a path is kept as recorded.
    #[test]
    fn a_vm_recorded_with_slashes_inside_is_named_in_the_host_s_form() {
        use std::path::MAIN_SEPARATOR_STR as SEP;
        let env = crate::testenv::Env::new("mixed-dir");
        let data = format!("{}{SEP}.local/share{SEP}reims-ctl", env.root.display());
        let dir = PathBuf::from(format!("{data}{SEP}vms{SEP}old"));
        let installer = PathBuf::from(format!("{data}{SEP}installers{SEP}BaseSystem.img"));
        std::fs::create_dir_all(&dir).unwrap();
        let mut c = x86_64_config();
        c.name = "old".into();
        c.q35.as_mut().unwrap().installer = Some(installer.clone());
        let old = Vm {
            dir: dir.clone(),
            config: c,
        };
        old.save().unwrap();
        std::fs::create_dir_all(paths::config_dir()).unwrap();
        std::fs::write(
            paths::registry_file(),
            format!(
                "[[vm]]\nname = \"old\"\ndir = \"{}\"\n",
                crate::testenv::toml_path(&dir)
            ),
        )
        .unwrap();

        // A QEMU that reims-ctl started from the recorded directory, which names its pid file so.
        let mut qemu = crate::runtime::test_qemu(&pidfile_in(&dir));
        let reg = Registry::load().unwrap();
        let vm = reg.open("old").unwrap();
        let running = crate::runtime::running(&vm);
        let _ = qemu.kill();
        let _ = qemu.wait();
        assert!(running, "{}", vm.pidfile().display());
        let shown = |p: &Path| p.display().to_string();
        if cfg!(windows) {
            assert_eq!(shown(&vm.dir), shown(&dir).replace('/', "\\"));
            let named = [reg.find("old").unwrap().dir.clone(), vm.qemu_log()];
            for p in named.iter().chain(&vm.files()) {
                assert!(!shown(p).contains('/'), "{}", shown(p));
            }
            let want = shown(&installer).replace('/', "\\");
            assert!(vm.files().iter().any(|p| shown(p) == want), "{want}");
            reg.save().unwrap();
            let text = std::fs::read_to_string(paths::registry_file()).unwrap();
            assert!(!text.contains('/'), "{text}");
        } else {
            assert_eq!(vm.dir, dir);
            assert!(vm.files().contains(&installer));
        }
    }

    /// A VM is an x86-64 one, with its [q35] settings; VMware SVGA is one of its devices.
    #[test]
    fn a_vm_has_its_q35_settings() {
        let mut c = x86_64_config();
        c.graphics = Some(Graphics::parse("vmware-svga").unwrap());
        assert!(c.check().is_ok());
        c.q35 = None;
        let e = format!("{:#}", c.check().unwrap_err());
        assert!(e.contains("no [q35] settings"), "{e}");
    }

    /// A GPU's PCI address is `domain:bus:device.function` in hex, which names it to
    /// `DRI_PRIME` as `pci-domain_bus_device_function`; the check refuses anything else.
    #[test]
    fn a_gpu_s_pci_address_names_it_to_dri_prime() {
        let mut c = x86_64_config();
        assert_eq!(c.gpu.dri_prime().unwrap(), None);
        c.gpu.pci = Some("0000:02:00.0".into());
        let prime = c.gpu.dri_prime().unwrap();
        assert_eq!(prime.as_deref(), Some("pci-0000_02_00_0"));
        c.gpu.pci = Some("0000:C7:1F.7".into());
        let prime = c.gpu.dri_prime().unwrap();
        assert_eq!(prime.as_deref(), Some("pci-0000_c7_1f_7"));
        assert!(c.check().is_ok());
        for bad in [
            "",
            "02:00.0",
            "0000:02:00",
            "0000:2:00.0",
            "0000:02:00.10",
            "0000_02_00_0",
        ] {
            c.gpu.pci = Some(bad.into());
            assert!(c.check().is_err(), "{bad:?}");
        }
    }

    /// A GPU's select names its vendor and device IDs in hex, as `MESA_VK_DEVICE_SELECT` takes
    /// them; the check refuses anything else.
    #[test]
    fn a_gpu_s_select_is_its_vendor_and_device_in_hex() {
        let mut c = x86_64_config();
        assert_eq!(c.gpu.selected().unwrap(), Some((0x10de, 0x2204)));
        c.gpu.select = Some("10005:0".into());
        assert_eq!(c.gpu.selected().unwrap(), Some((0x10005, 0)));
        for bad in [
            "",
            "10de",
            "10de:",
            ":2204",
            "0x10de:0x2204",
            "10de:2204!",
            "10de:22g4",
            "123456789:0",
        ] {
            c.gpu.select = Some(bad.into());
            assert!(c.check().is_err(), "{bad:?}");
        }
        c.gpu.select = None;
        assert_eq!(c.gpu.selected().unwrap(), None);
        assert!(c.check().is_ok());
    }

    /// Wireless is saved only when on, and read back so; settings without it, as every VM made
    /// before it, read with it off.
    #[test]
    fn wireless_is_saved_only_when_on() {
        let mut c = x86_64_config();
        let text = toml::to_string_pretty(&c).unwrap();
        assert!(!text.contains("wireless"), "{text}");
        assert_eq!(toml::from_str::<VmConfig>(&text).unwrap(), c);
        c.wireless = true;
        let text = toml::to_string_pretty(&c).unwrap();
        assert!(text.contains("\nwireless = true\n"), "{text}");
        assert_eq!(toml::from_str::<VmConfig>(&text).unwrap(), c);
    }

    /// An arm64 VM is given at most the vCPUs one starts with, and one that has more, as those made
    /// before had, still loads and saves, and its start names the command that lowers them; not
    /// where the host has no more to give. An x86-64 VM can have as many as before.
    #[test]
    fn an_arm64_vm_takes_and_starts_with_at_most_16_cpus() {
        let most = crate::host::ARM64_CPUS_MAX;
        let mut c = x86_64_config();
        c.cpus = 256;
        assert!(c.check_cpus().is_ok() && c.check_cpus_started(256).is_ok());
        c.profile = Profile::VmappleArm64;
        c.cpus = most;
        assert!(c.check_cpus().is_ok() && c.check_cpus_started(256).is_ok());
        c.cpus = most + 1;
        let e = c.check_cpus().unwrap_err().to_string();
        assert_eq!(e, "an arm64 VM takes at most 16 CPUs, not 17");
        c.check_settings().unwrap();
        let e = c.check_cpus_started(most + 1).unwrap_err().to_string();
        assert_eq!(
            e,
            format!(
                "{0} has 17 CPUs, and an arm64 VM starts with at most 16: reims-ctl set {0} --cpus \
                 16 gives it that many",
                c.name
            )
        );
        c.check_cpus_started(most).unwrap();
    }

    /// A bridged VM is saved so, and settings without that, as every VM made before it, are not. It
    /// can't have wireless too, but one with its network off may keep both.
    #[test]
    fn bridged_is_saved_only_when_on_and_not_with_wireless() {
        let mut c = x86_64_config();
        let text = toml::to_string_pretty(&c).unwrap();
        assert!(!text.contains("bridged"), "{text}");
        assert_eq!(toml::from_str::<VmConfig>(&text).unwrap(), c);
        c.network.set(NetworkSetting::Bridged);
        let text = toml::to_string_pretty(&c).unwrap();
        assert!(text.contains("\nbridged = true\n"), "{text}");
        assert_eq!(toml::from_str::<VmConfig>(&text).unwrap(), c);
        c.check_settings().unwrap();
        c.wireless = true;
        let e = format!("{:#}", c.check_settings().unwrap_err());
        assert!(
            e.contains("a VM with Bridge can't have wireless too"),
            "{e}"
        );
        c.network.enabled = false;
        c.check_settings().unwrap();
        c.network.set(NetworkSetting::Shared);
        assert!(!c.network.is_bridged());
    }

    #[test]
    fn incompatibilities_are_an_x86_64_vms_silence() {
        let mut c = x86_64_config();
        assert!(c.incompatibilities().is_empty());
        // A wide window is none.
        c.display.resolution = "2560x1600".into();
        assert!(c.incompatibilities().is_empty());
        c.audio.enabled = false;
        let w = c.incompatibilities();
        assert_eq!(w.len(), 1);
        assert!(
            w[0].contains("reims-ctl set t --audio-backend none"),
            "{w:?}"
        );
        c.profile = Profile::VmappleArm64;
        assert!(c.incompatibilities().is_empty());
    }

    /// Silent audio keeps the sound devices, and heard again leaves a backend that was picked.
    #[test]
    fn audio_can_be_on_and_silent() {
        let mut a = Audio {
            enabled: false,
            backend: Some("pa".into()),
            ..Audio::default()
        };
        a.hear(Some(true));
        assert_eq!((a.enabled, a.backend.as_deref()), (true, Some("pa")));
        a.hear(Some(false));
        assert_eq!((a.enabled, a.backend.as_deref()), (true, Some(SILENT)));
        a.hear(None);
        assert_eq!((a.enabled, a.backend.as_deref()), (false, Some(SILENT)));
        a.hear(Some(true));
        assert_eq!((a.enabled, a.backend), (true, None));
    }

    /// An arm64 VM's ECID is saved as hex text, which TOML holds whole where its integers stop at
    /// 2^63, and read from that, decimal text, or the integer earlier settings hold.
    #[test]
    fn an_ecid_past_tomls_integers_is_saved_as_text() {
        let a = Vmapple {
            aux: "aux.img".into(),
            ecid: 13_981_697_631_839_962_497,
            serial: None,
            sip_off: false,
        };
        let text = toml::to_string(&a).unwrap();
        assert_eq!(text, "aux = \"aux.img\"\necid = \"0xc208f7eafebdc581\"\n");
        assert_eq!(toml::from_str::<Vmapple>(&text).unwrap(), a);
        for ecid in ["\"13981697631839962497\"", "\"0xC208F7EAFEBDC581\""] {
            let read: Vmapple =
                toml::from_str(&format!("aux = \"aux.img\"\necid = {ecid}")).unwrap();
            assert_eq!(read, a, "{ecid}");
        }
        let small: Vmapple =
            toml::from_str("aux = \"aux.img\"\necid = 7075345111536996972").unwrap();
        assert_eq!(small.ecid, 7_075_345_111_536_996_972);
        assert!(toml::from_str::<Vmapple>("aux = \"a\"\necid = \"0xzz\"").is_err());
        for no_ecid in ["-1", "18446744073709551616", "true"] {
            let e = toml::from_str::<Vmapple>(&format!("aux = \"a\"\necid = {no_ecid}"));
            let e = e.unwrap_err().to_string();
            assert!(e.contains("an ECID, a number from 0"), "{no_ecid}: {e}");
        }
    }

    /// Settings written by hand with the ECID as an integer past 2^63, in any of TOML's forms,
    /// open, as they did in the first arm64 VMs' reims-ctl. A save writes that integer as text in
    /// its place, and leaves the rest of the file, the line's comment among it, as it was.
    #[test]
    fn an_ecid_that_is_an_integer_past_tomls_opens_and_saves() {
        let env = crate::testenv::Env::new("ecid-integer");
        let dir = env.root.join("t");
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join(CONFIG_FILE);
        let mut config = x86_64_config();
        config.profile = Profile::VmappleArm64;
        config.q35 = None;
        config.vmapple = Some(Vmapple {
            aux: "aux.img".into(),
            ecid: 0xc208_f7ea_febd_c581,
            serial: None,
            sip_off: false,
        });
        let vm = Vm {
            dir: dir.clone(),
            config,
        };
        vm.save().unwrap();
        let ours = std::fs::read_to_string(&file).unwrap();
        let text = "ecid = \"0xc208f7eafebdc581\"";
        assert_eq!(ours.matches(text).count(), 1, "{ours}");
        for integer in [
            "13981697631839962497",
            "13_981_697_631_839_962_497",
            "0xC208_F7EA_FEBD_C581",
        ] {
            let hand = ours.replace(text, &format!("ecid = {integer} # this Mac's"));
            std::fs::write(&file, &hand).unwrap();
            let mut read = Vm::load(&dir).unwrap_or_else(|e| panic!("{integer}: {e:#}"));
            assert_eq!(read.config, vm.config, "{integer}");
            read.config.cpus += 1;
            read.save().unwrap_or_else(|e| panic!("{integer}: {e:#}"));
            assert_eq!(Vm::load(&dir).unwrap().config, read.config, "{integer}");
            let cpus = |n: u32| format!("\ncpus = {n}\n");
            assert_eq!(
                std::fs::read_to_string(&file).unwrap(),
                ours.replace(text, &format!("{text} # this Mac's"))
                    .replace(&cpus(vm.config.cpus), &cpus(read.config.cpus)),
                "{integer}"
            );
        }
    }

    /// A random serial number is `REIMS` and ten letters and digits, another each time, longer
    /// than a real Mac's; what `vmapple-cfg` can't hold, or is no letter or digit, is refused.
    #[test]
    fn a_vms_own_serial_number_is_no_macs_and_others_are_checked() {
        let (a, b) = (random_serial(), random_serial());
        assert_ne!(a, b);
        for s in [&a, &b] {
            // macOS's push service takes 12 characters of this form, and refuses 15.
            assert!(s.len() == 12 && s.starts_with("REIMS"), "{s}");
            assert!(!s[5..].contains(['I', 'O', '0', '1']), "{s}");
            check_serial(s).unwrap();
        }
        for good in ["1234", "a", &"Z".repeat(31)] {
            check_serial(good).unwrap();
        }
        for bad in ["", "A B", "A-1", "A,B", "Ä1", &"Z".repeat(32)] {
            let e = check_serial(bad).unwrap_err().to_string();
            assert!(e.contains("1 to 31 letters and digits"), "{bad}: {e}");
        }
    }

    /// A firmware that extra QEMU arguments give is found as `-bios` and as a `-machine`'s
    /// `firmware`, and in no other argument.
    #[test]
    fn a_firmware_in_the_extra_arguments_is_found() {
        let of = |args| firmware_in(&split_args(args, "--extra-args").unwrap());
        assert!(of("-bios /tmp/own.bin"));
        assert!(of("-vnc :1 --bios own.bin"));
        assert!(of("-machine gic-version=3,firmware=own.bin"));
        assert!(of("-M firmware=own.bin"));
        assert!(!of(""));
        assert!(!of("-machine gic-version=3 -device x,firmware=y"));
        assert!(!of("-drive file=-bios"));
    }

    /// The serial number extra QEMU arguments give is found in both of `-global`'s forms, the last
    /// of several, and in no other argument.
    #[test]
    fn a_serial_number_in_the_extra_arguments_is_found() {
        let of = |args: &str| {
            let args = split_args(args, "--extra-args").unwrap();
            serial_in(&args).map(String::from)
        };
        let found = |s: &str| Some(s.to_string());
        assert_eq!(of("-global vmapple-cfg.serial=AB1"), found("AB1"));
        assert_eq!(of("-S --global vmapple-cfg.serial=AB1 -m 4G"), found("AB1"));
        assert_eq!(
            of("-global driver=vmapple-cfg,property=serial,value=AB2"),
            found("AB2")
        );
        assert_eq!(
            of("-global vmapple-cfg.serial=AB1 -global vmapple-cfg.serial=AB2"),
            found("AB2")
        );
        for other in [
            "",
            "-global",
            "-global vmapple-cfg.model=X",
            "-global driver=vmapple-cfg,property=model,value=X",
            "-device nvme,serial=X",
        ] {
            assert_eq!(of(other), None, "{other}");
        }
    }
}
