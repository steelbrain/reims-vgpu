//! What reims-ctl carries for reims-vgpu's own GPU device ([`crate::vm::Graphics::ReimsVgpu`]),
//! built into its binary from the repository:
//! - the device's option ROM, `firmware/prebuilt/ReimsGraphics.rom`, which QEMU's
//!   `reims-graphics-pci` has no default for: its `romfile` ([`graphics_rom`]);
//! - the guest's kexts, the set `guest/prebuilt/set.toml` lists, which build.rs embeds in the
//!   set's order, and which reims-ctl adds to the OpenCore image of a VM on reims-vgpu
//!   ([`guest_kexts`]): OpenCore loads them in that order;
//! - for an arm64 VM, which boots on Ambrosia: the arm64 guest's kexts, the set
//!   `guest/prebuilt-arm64e/set.toml` lists, and the device's driver module for Ambrosia, which
//!   build.rs builds from `firmware/ambrosia/ReimsGraphicsModule.c`. Its QEMU loads them into
//!   the guest as Ambrosia's configuration bundle ([`ambrosia_bundle`]), the bundle
//!   `make -C firmware/ambrosia config-bundle` makes of the same files; under KVM with
//!   `firmware/ambrosia/kvm.plist`'s patches added, as `config-bundle KVM=1` adds them, at
//!   the VM's first boot with [`FIRST_BOOT_ARGS`], and with the Wi-Fi card's driver where the VM
//!   has wireless on.
//!
//! Embedded, they are the ones of the commit reims-ctl was built from, however
//! scripts/install-ctl.sh installed it (`cargo install --path`, with or without the QEMU of that
//! commit), and need nothing installed beside them.
//!
//! Each is written where it is used, into the data directory's `prebuilt`, under a name of its
//! content's hash: the ROM and the bundle where a VM's QEMU command is made, the set where
//! reims-util makes an image with it. One already there is used as it is where its bytes are the embedded ones, and
//! written again otherwise, into a file or a directory beside it that is renamed into its place,
//! so neither two reims-ctl writing at once nor one of another commit leaves one half-written or
//! changes one a running QEMU reads.

use crate::paths;
use crate::vm::Vm;
use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};

/// The option ROM of reims-vgpu's own device: `make -C firmware prebuilt` writes it, and
/// `firmware/prebuilt/ReimsGraphics.toml` records the sources it was built from.
pub static GRAPHICS_ROM: &[u8] = include_bytes!("../../../firmware/prebuilt/ReimsGraphics.rom");

/// A kext of the guest's set: its bundle's name, which is its `BundlePath` in OpenCore's
/// `Kernel > Add`, its executable's path in the bundle (none for a kext without code), the
/// Darwin versions OpenCore loads it on (`MinKernel` and `MaxKernel`, X.Y.Z; none is no bound),
/// and each of its files, by its path in the bundle.
#[derive(Debug)]
pub struct Kext {
    pub bundle: &'static str,
    pub executable: Option<&'static str>,
    pub min_kernel: Option<&'static str>,
    pub max_kernel: Option<&'static str>,
    pub files: &'static [(&'static str, &'static [u8])],
}

/// The guest's drivers for QEMU's Wi-Fi card, `reims-wlan`, each for macOS releases of its own, as
/// their Darwin versions say: the kexts of the set only a VM with wireless on ([`crate::wireless`])
/// has in its OpenCore image. An arm64 VM's are [`ambrosia_wifi`]'s.
pub const WIFI_KEXTS: [&str; 6] = [
    "ReimsWlan.kext",
    "ReimsWlan15.kext",
    "ReimsWlan14.kext",
    "ReimsWlan13.kext",
    "ReimsWlan12.kext",
    "ReimsWlan11.kext",
];

/// [`WIFI_KEXTS`] with AWDL, AirDrop's direct link between two computers, for a VM whose card has it
/// ([`crate::airdrop`]). Each matches the same card with the higher score, so it stands right before
/// the plain driver of its macOS in the set, and an image with it holds both: the plain one takes the
/// card where Graft refuses this one. On a card without AWDL each is the plain driver.
pub const AWDL_KEXTS: [&str; 6] = [
    "ReimsWlanAwdl.kext",
    "ReimsWlan15Awdl.kext",
    "ReimsWlan14Awdl.kext",
    "ReimsWlan13Awdl.kext",
    "ReimsWlan12Awdl.kext",
    "ReimsWlan11Awdl.kext",
];

/// The drivers of QEMU's Wi-Fi card a VM's OpenCore image is to hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WifiDrivers {
    /// None: the VM has wireless off.
    None,
    /// [`WIFI_KEXTS`].
    Plain,
    /// Those and [`AWDL_KEXTS`].
    WithAwdl,
}

impl WifiDrivers {
    /// Those of a VM that has wireless on where `wireless`, and is given AirDrop's link where
    /// `airdrop`.
    pub fn of(wireless: bool, airdrop: bool) -> WifiDrivers {
        match (wireless, airdrop) {
            (false, _) => WifiDrivers::None,
            (true, false) => WifiDrivers::Plain,
            (true, true) => WifiDrivers::WithAwdl,
        }
    }
}

impl Kext {
    /// Whether the OpenCore image of a VM that is to have `drivers` is to hold it: each of the set,
    /// but the Wi-Fi card's drivers only as `drivers` says.
    pub fn is_for(&self, drivers: WifiDrivers) -> bool {
        if self.has_awdl() {
            drivers == WifiDrivers::WithAwdl
        } else {
            drivers != WifiDrivers::None || !self.drives_wifi()
        }
    }

    /// Whether it is one of [`AWDL_KEXTS`].
    pub fn has_awdl(&self) -> bool {
        AWDL_KEXTS
            .iter()
            .any(|awdl| self.bundle.eq_ignore_ascii_case(awdl))
    }

    /// Whether it is one of the Wi-Fi card's drivers ([`WIFI_KEXTS`]).
    pub fn drives_wifi(&self) -> bool {
        WIFI_KEXTS
            .iter()
            .any(|k| self.bundle.eq_ignore_ascii_case(k))
    }

    /// Its executable's bytes, where it has one.
    pub fn executable_bytes(&self) -> Option<&'static [u8]> {
        let exe = self.executable?;
        self.files.iter().find(|(p, _)| *p == exe).map(|(_, b)| *b)
    }
}

// What build.rs embeds: the sets, `SET` and `SET_ARM64E`, each None where the checkout it was
// built from had none, and `AMBROSIA_MODULE`, None where clang could not build it.
include!(concat!(env!("OUT_DIR"), "/set.rs"));

/// The config.plist of the device's bundle for Ambrosia, `firmware/ambrosia/config.plist`: it
/// names the module, the vtables Ambrosia hands Graft, and the kernel patch that refuses Intel
/// programs, which macOS's kernel panics at in a VM (the file says why and where it was measured).
pub static AMBROSIA_CONFIG: &[u8] = include_bytes!("../../../firmware/ambrosia/config.plist");

/// What an arm64 VM's configuration adds under KVM, `firmware/ambrosia/kvm.plist`: its
/// `Kernel > Patch` alone, which rewrites the pre-indexed store macOS's kernel sets up each GIC
/// redistributor with, which KVM's in-kernel vGIC can't take, and adds an `isb` that kernel leaves
/// out, without which it panics on a Cortex-A720 (the file says why and where each was measured).
pub static AMBROSIA_KVM: &[u8] = include_bytes!("../../../firmware/ambrosia/kvm.plist");

/// The kernel command line of an arm64 VM's first boot ([`crate::first_boot`]), its bundle's
/// `BootArgs`: the kernel writes its console to the serial port, which goes to no file
/// (crate::qemu). It lowers how often that boot's template migration fails by chance, and does not
/// end it: the tries of reims-restore's finish stay needed (crates/reims-restore/docs/design.md,
/// "The Data volume, by EACS", has the rates measured). No later boot has it.
const FIRST_BOOT_ARGS: &str = "serial=3";

/// The SIP flags, `CsrActiveConfig`, of the bundle of a VM with System Integrity Protection off
/// ([`crate::vm::Vmapple::sip_off`]): the kernel's `CSR_ALLOW_` bits that Ambrosia's
/// docs/configuration.md gives for it.
const SIP_OFF: u32 = 0x7F;

/// Each kext of the arm64 guest's configuration, in `Kernel > Add` order, Graft before the two
/// kexts that run on it: its bundle's name in the bundle and its `CFBundleIdentifier`, by which
/// it is found in the set. They are `firmware/ambrosia/tools/stage-config.py`'s `KEXTS`.
const AMBROSIA_KEXTS: [(&str, &str); 3] = [
    ("Graft.kext", "ai.aneesiqbal.graft"),
    ("ReimsGraphics.kext", "ai.aneesiqbal.ReimsGraphics"),
    ("RgfxGate.kext", "ai.aneesiqbal.RgfxGate"),
];
/// The drivers of QEMU's Wi-Fi card, for macOS 26, 27, 15 and 14, which come after them in the bundle
/// of a VM with wireless on alone: stage-config.py's `WLAN`. Ambrosia places all on any macOS, and
/// Graft and the kexts themselves keep each from starting on one it does not know.
const AMBROSIA_WIFI: [(&str, &str); 4] = [
    ("ReimsWlan.kext", "ai.aneesiqbal.ReimsWlan"),
    ("ReimsWlan27.kext", "ai.aneesiqbal.ReimsWlan27"),
    ("ReimsWlan15.kext", "ai.aneesiqbal.ReimsWlan15"),
    ("ReimsWlan14.kext", "ai.aneesiqbal.ReimsWlan14"),
];
/// The driver with AWDL, for macOS 26, right before those for a VM whose card has the link:
/// stage-config.py's `WLAN_AWDL`. As in [`AWDL_KEXTS`], it takes the card on the release it knows,
/// and the plain one of that macOS where Graft refuses it.
const AMBROSIA_AWDL: (&str, &str) = ("ReimsWlanAwdl.kext", "ai.aneesiqbal.ReimsWlanAwdl");

/// The Wi-Fi card's drivers in the bundle of an arm64 VM that is to have `drivers`, in
/// `Kernel > Add` order.
fn ambrosia_wifi(drivers: WifiDrivers) -> Vec<(&'static str, &'static str)> {
    match drivers {
        WifiDrivers::None => Vec::new(),
        WifiDrivers::Plain => AMBROSIA_WIFI.to_vec(),
        WifiDrivers::WithAwdl => [&[AMBROSIA_AWDL], &AMBROSIA_WIFI[..]].concat(),
    }
}

/// How many displays' nodes the bundle names (`Graphics > DisplayNode`, `reims-display0` on),
/// one for each display a device can have: stage-config.py's `DISPLAY_NODES`.
const AMBROSIA_DISPLAY_NODES: usize = 4;

/// The guest's kexts, in the order OpenCore loads them; an error where this reims-ctl was built
/// from a checkout without them.
pub fn set() -> Result<&'static [Kext]> {
    carried().context(
        "this reims-ctl was built without reims-vgpu's guest kexts (guest/prebuilt/set.toml): \
         run reims-ctl update",
    )
}

/// Each of [`set`] the OpenCore image of a VM is to hold, with `drivers` for its Wi-Fi card
/// ([`Kext::is_for`]).
pub fn set_for(drivers: WifiDrivers) -> Result<Vec<&'static Kext>> {
    Ok(set()?.iter().filter(|k| k.is_for(drivers)).collect())
}

/// Whether this reims-ctl carries one of [`AWDL_KEXTS`].
pub fn carries_awdl() -> bool {
    set().is_ok_and(|set| set.iter().any(Kext::has_awdl))
}

/// The set reims-ctl carries: the embedded one.
#[cfg(not(test))]
fn carried() -> Option<&'static [Kext]> {
    SET
}

/// The set reims-ctl's tests carry: one of their own, whatever the checkout holds.
#[cfg(test)]
fn carried() -> Option<&'static [Kext]> {
    Some(tests::SET)
}

/// The arm64 guest's kexts and the module reims-ctl carries: the embedded ones.
#[cfg(not(test))]
fn carried_arm64() -> (Option<&'static [Kext]>, Option<&'static [u8]>) {
    (SET_ARM64E, AMBROSIA_MODULE)
}

/// The arm64 guest's kexts and the module reims-ctl's tests carry: their own.
#[cfg(test)]
fn carried_arm64() -> (Option<&'static [Kext]>, Option<&'static [u8]>) {
    (Some(tests::SET_ARM64E), Some(b"\x7fELF module"))
}

/// The directory the embedded files are written into.
fn dir() -> PathBuf {
    paths::data_dir().join("prebuilt")
}

/// The ROM's file, written there if it is not: its `romfile`.
pub fn graphics_rom() -> Result<PathBuf> {
    rom_in(&dir(), GRAPHICS_ROM)
}

/// Where [`graphics_rom`] writes it.
pub fn graphics_rom_path() -> PathBuf {
    rom_file(&dir(), GRAPHICS_ROM)
}

/// `rom`'s file in `dir`: `ReimsGraphics-<hash>.rom`.
fn rom_file(dir: &Path, rom: &[u8]) -> PathBuf {
    content_file(dir, "ReimsGraphics", "rom", rom)
}

/// `bytes`' file in `dir`: `<stem>-<hash>.<ext>`.
fn content_file(dir: &Path, stem: &str, ext: &str, bytes: &[u8]) -> PathBuf {
    dir.join(format!("{stem}-{}.{ext}", hash([bytes])))
}

/// An arm64 VM's configuration bundle for Ambrosia, written there if it is not: QEMU loads it
/// into the guest's memory, where Ambrosia reads it. It is ours, with the VM's own patches where
/// it has them, its [`Vm::ambrosia_config`]'s, where the VM runs on KVM (`kvm`),
/// [`AMBROSIA_KVM`]'s after them, where its first boot is left, [`FIRST_BOOT_ARGS`], where its System
/// Integrity Protection is off, [`SIP_OFF`], and `drivers` for its Wi-Fi card. Its display's kexts
/// are early ([`config_bundle`]). The file is named by what it holds, so VMs whose bundles are the
/// same share one, and a VM with settings of its own has one of its own.
pub fn ambrosia_bundle(vm: &Vm, accel: &str, drivers: WifiDrivers) -> Result<PathBuf> {
    let (set, module) = carried_arm64();
    let set = set.context(
        "this reims-ctl was built without reims-vgpu's arm64 guest kexts \
         (guest/prebuilt-arm64e/set.toml): run reims-ctl update",
    )?;
    let module = module.with_context(|| {
        format!(
            "this reims-ctl was built without the device's driver module for Ambrosia, which clang \
             builds as reims-ctl is built: {}",
            crate::install::install_again_with("clang")
        )
    })?;
    let patches = patches(&vm.ambrosia_config(), accel == "kvm")?;
    let bundle = config_bundle(set, module, drivers, patches, boot(vm))?;
    file_in(&dir(), "Config", "cpio", &bundle)
}

/// Whether this reims-ctl carries what an arm64 VM's bundle is made of: the arm64 guest's kexts
/// and the device's module for Ambrosia.
pub fn carries_arm64() -> bool {
    matches!(carried_arm64(), (Some(_), Some(_)))
}

/// Whether the display's kexts of `vm` are `Early` ([`config_bundle`]): under the Ambrosia that
/// reims-ctl pins. A firmware the user gives the VM may be an Ambrosia before 0.1.6, which stops the
/// boot on the key.
fn displays_early(vm: &Vm) -> bool {
    !vm.config.firmware_in_extra_args()
}

/// Where [`ambrosia_bundle`] writes it, or None where this reims-ctl can't make one.
pub fn ambrosia_bundle_path(vm: &Vm, accel: &str, drivers: WifiDrivers) -> Option<PathBuf> {
    let (Some(set), Some(module)) = carried_arm64() else {
        return None;
    };
    let patches = patches(&vm.ambrosia_config(), accel == "kvm").ok()?;
    let bundle = config_bundle(set, module, drivers, patches, boot(vm)).ok()?;
    Some(content_file(&dir(), "Config", "cpio", &bundle))
}

/// What a bundle says of the boot beside its kexts and patches; by default, nothing.
#[derive(Clone, Copy, Default)]
struct Boot<'a> {
    /// Its `BootArgs`, where it has them.
    args: Option<&'a str>,
    /// Whether the display's kexts are `Early`.
    early: bool,
    /// Whether it turns System Integrity Protection off, by [`SIP_OFF`]. Without it the bundle has
    /// no `CsrActiveConfig`, and the guest's own LocalPolicy says, which keeps the protection on.
    sip_off: bool,
}

/// `vm`'s [`Boot`].
fn boot(vm: &Vm) -> Boot<'static> {
    Boot {
        args: boot_args(vm),
        early: displays_early(vm),
        sip_off: vm.config.vmapple.as_ref().is_some_and(|a| a.sip_off),
    }
}

/// The kernel command line `vm`'s bundle holds: [`FIRST_BOOT_ARGS`] while its first boot is left,
/// and none after it.
fn boot_args(vm: &Vm) -> Option<&'static str> {
    crate::first_boot::left(vm).then_some(FIRST_BOOT_ARGS)
}

/// The `Kernel > Patch` entries of an arm64 VM's bundle: its own ([`vm_patches`]), then, where
/// it runs on KVM, [`kvm_patches`].
fn patches(vm_config: &Path, kvm: bool) -> Result<Vec<plist::Value>> {
    let mut patches = vm_patches(vm_config)?;
    if kvm {
        patches.extend(kvm_patches()?);
    }
    Ok(patches)
}

/// [`AMBROSIA_KVM`]'s `Kernel > Patch` entries.
fn kvm_patches() -> Result<Vec<plist::Value>> {
    let config = plist::Value::from_reader(std::io::Cursor::new(AMBROSIA_KVM))
        .context("read firmware/ambrosia/kvm.plist")?;
    match config
        .as_dictionary()
        .and_then(|d| d.get("Kernel"))
        .and_then(plist::Value::as_dictionary)
        .and_then(|k| k.get("Patch"))
    {
        Some(plist::Value::Array(patches)) => Ok(patches.clone()),
        _ => bail!("firmware/ambrosia/kvm.plist has no Kernel > Patch array"),
    }
}

/// The `Kernel > Patch` entries of a VM's own configuration, `vm_config`
/// ([`crate::vm::Vm::ambrosia_config`]), which the VM's bundle takes after its own: none where
/// the VM has none. reims-restore writes it with those entries alone, and one with anything else
/// is refused, rather than booted without it.
fn vm_patches(vm_config: &Path) -> Result<Vec<plist::Value>> {
    let bytes = match std::fs::read(vm_config) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e).with_context(|| format!("read {}", vm_config.display())),
    };
    let what = || vm_config.display().to_string();
    let plist = newc_config_plist(&bytes).with_context(what)?;
    let config = plist::Value::from_reader(std::io::Cursor::new(plist))
        .with_context(|| format!("{}'s config.plist", what()))?;
    let only = |v: &plist::Value, key: &str| -> Result<plist::Value> {
        let d = v
            .as_dictionary()
            .with_context(|| format!("{}: its configuration is not a dictionary", what()))?;
        if let Some(k) = d.keys().find(|k| *k != key) {
            bail!(
                "{}: its configuration has {k}, and reims-ctl takes only its Kernel > Patch",
                what()
            );
        }
        d.get(key)
            .cloned()
            .with_context(|| format!("{}: its configuration has no Kernel > Patch", what()))
    };
    match only(&only(&config, "Kernel")?, "Patch")? {
        plist::Value::Array(patches) => Ok(patches),
        _ => bail!("{}: its Kernel > Patch is not an array", what()),
    }
}

/// The data of the first member of the "newc" archive `bytes`, which must be `config.plist`, as
/// in every Ambrosia configuration bundle. The header's hex digits may be of either case.
fn newc_config_plist(bytes: &[u8]) -> Result<&[u8]> {
    let header = bytes
        .get(..110)
        .and_then(|h| std::str::from_utf8(h).ok())
        .filter(|h| h.starts_with("070701"))
        .context("not a configuration bundle: no newc header at its start")?;
    let field = |i: usize| {
        usize::from_str_radix(&header[6 + 8 * i..14 + 8 * i], 16)
            .context("not a configuration bundle: a newc header field is not hex")
    };
    let (size, name_size) = (field(6)?, field(11)?);
    let name = bytes
        .get(110..110 + name_size)
        .context("not a configuration bundle: it ends in its first name")?;
    if name != b"config.plist\0" {
        bail!("not a configuration bundle: its first file is not config.plist");
    }
    let at = (110 + name_size).next_multiple_of(4);
    bytes
        .get(at..at + size)
        .context("not a configuration bundle: it ends in its config.plist")
}

/// The configuration bundle of `set` and `module`, as `make -C firmware/ambrosia config-bundle`
/// makes it: a cpio archive in the "newc" format, Ambrosia's, of `config.plist`, which is
/// [`AMBROSIA_CONFIG`] with a `Kernel > Add` entry for each kext and the displays' nodes, then
/// the module as `Drivers/ReimsGraphics.elf`, then each kext's files under
/// `Kexts/<its name>.kext/`, all of them in byte order of their paths. The Wi-Fi card's
/// `drivers` are the last of the kexts ([`ambrosia_wifi`]). A VM's own `patches`
/// ([`vm_patches`]) follow the configuration's in its `Kernel > Patch`, and `boot` says its
/// `BootArgs` and `CsrActiveConfig`.
///
/// Where [`Boot::early`] is set, the entries of [`AMBROSIA_KEXTS`] are `Early`: the kernel registers
/// those kexts with its own, not once macOS's kernelmanagerd has made its checks, which take a second or
/// two on a CPU of the host's. On an emulated one they take longer than the 30 seconds
/// WindowServer waits for the displays, and a guest set to log in by itself came to the login
/// window instead; and Graft, which reads the kernel's symbol names in memory the kernel has given
/// back, found them overwritten in a guest that had used up its other memory by then
/// (docs/graphics-kext/design.md, "Displays that come after WindowServer's wait"). The three go
/// together, since the accelerator settles on what RgfxGate has done as WindowServer opens a
/// display.
fn config_bundle(
    set: &[Kext],
    module: &[u8],
    drivers: WifiDrivers,
    patches: Vec<plist::Value>,
    boot: Boot,
) -> Result<Vec<u8>> {
    let mut config = match plist::Value::from_reader(std::io::Cursor::new(AMBROSIA_CONFIG))
        .context("read firmware/ambrosia/config.plist")?
    {
        plist::Value::Dictionary(d) => d,
        _ => bail!("firmware/ambrosia/config.plist is not a dictionary"),
    };
    let mut kexts = Vec::new();
    for (name, identifier) in AMBROSIA_KEXTS.into_iter().chain(ambrosia_wifi(drivers)) {
        let kext = set
            .iter()
            .find(|k| bundle_identifier(k).as_deref() == Some(identifier))
            .with_context(|| format!("the arm64 guest's kexts have no {identifier} for {name}"))?;
        kexts.push((name, kext));
    }
    let section = |config: &mut plist::Dictionary, key: &str| -> Result<plist::Dictionary> {
        match config.remove(key) {
            None => Ok(plist::Dictionary::new()),
            Some(plist::Value::Dictionary(d)) => Ok(d),
            Some(_) => bail!("firmware/ambrosia/config.plist's {key} is not a dictionary"),
        }
    };
    let mut kernel = section(&mut config, "Kernel")?;
    let add = kexts
        .iter()
        .enumerate()
        .map(|(i, (name, _))| {
            let mut entry = plist::Dictionary::new();
            entry.insert("BundlePath".into(), format!("Kexts/{name}").into());
            if boot.early && i < AMBROSIA_KEXTS.len() {
                entry.insert("Early".into(), true.into());
            }
            plist::Value::Dictionary(entry)
        })
        .collect();
    kernel.insert("Add".into(), plist::Value::Array(add));
    let Some(plist::Value::Array(mut all)) = kernel.remove("Patch") else {
        bail!("firmware/ambrosia/config.plist's Kernel > Patch is not an array");
    };
    all.extend(patches);
    kernel.insert("Patch".into(), plist::Value::Array(all));
    config.insert("Kernel".into(), plist::Value::Dictionary(kernel));
    if let Some(args) = boot.args {
        config.insert("BootArgs".into(), args.into());
    }
    if boot.sip_off {
        config.insert("CsrActiveConfig".into(), SIP_OFF.into());
    }
    let mut graphics = section(&mut config, "Graphics")?;
    let nodes = (0..AMBROSIA_DISPLAY_NODES)
        .map(|i| format!("reims-display{i}").into())
        .collect();
    graphics.insert("DisplayNode".into(), plist::Value::Array(nodes));
    config.insert("Graphics".into(), plist::Value::Dictionary(graphics));
    let mut plist_bytes = Vec::new();
    plist::Value::Dictionary(config)
        .to_writer_xml(&mut plist_bytes)
        .context("write the bundle's config.plist")?;

    let mut files: Vec<(String, bool, &[u8])> = Vec::new();
    for (name, kext) in &kexts {
        for (path, bytes) in kext.files {
            let executable = path.starts_with("Contents/MacOS/");
            files.push((format!("Kexts/{name}/{path}"), executable, *bytes));
        }
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    let mut out = Vec::new();
    let mut ino = 0;
    let mut member = |out: &mut Vec<u8>, path: &str, mode: u32, data: &[u8]| -> Result<()> {
        ino += 1;
        newc_member(out, ino, mode, path, data)
    };
    member(&mut out, "config.plist", NEWC_FILE, &plist_bytes)?;
    member(
        &mut out,
        "Drivers/ReimsGraphics.elf",
        NEWC_EXECUTABLE,
        module,
    )?;
    for (path, executable, data) in files {
        let mode = if executable {
            NEWC_EXECUTABLE
        } else {
            NEWC_FILE
        };
        member(&mut out, &path, mode, data)?;
    }
    newc_member(&mut out, 0, 0, NEWC_TRAILER, &[])?;
    Ok(out)
}

/// The `CFBundleIdentifier` of `kext`'s `Contents/Info.plist`.
fn bundle_identifier(kext: &Kext) -> Option<String> {
    let (_, info) = kext
        .files
        .iter()
        .find(|(p, _)| *p == "Contents/Info.plist")?;
    let info = plist::Value::from_reader(std::io::Cursor::new(*info)).ok()?;
    info.as_dictionary()?
        .get("CFBundleIdentifier")?
        .as_string()
        .map(str::to_string)
}

/// A regular file's mode in the bundle, `rw-r--r--`, and an executable's, `rwxr-xr-x`: the
/// modes Ambrosia's own bundle writer gives them.
const NEWC_FILE: u32 = 0o100_644;
const NEWC_EXECUTABLE: u32 = 0o100_755;
/// The name of the member that ends a "newc" archive.
const NEWC_TRAILER: &str = "TRAILER!!!";

/// Appends to `out` a "newc" member: a 110-byte header of the magic and 13 fields of 8 lowercase
/// hex digits (inode, mode, uid, gid, links, mtime, size, the device numbers, the name's size
/// with its NUL, a checksum of 0), its NUL-terminated name padded to 4 bytes, then its data
/// padded to 4 bytes. Nothing of the host goes in: owners, times and devices are 0.
fn newc_member(out: &mut Vec<u8>, ino: u32, mode: u32, path: &str, data: &[u8]) -> Result<()> {
    let size = u32::try_from(data.len()).with_context(|| format!("{path} is over 4 GiB"))?;
    let name_size = u32::try_from(path.len() + 1).context("a path over 4 GiB")?;
    let fields = [ino, mode, 0, 0, 1, 0, size, 0, 0, 0, 0, name_size, 0];
    out.extend_from_slice(b"070701");
    for f in fields {
        out.extend_from_slice(format!("{f:08x}").as_bytes());
    }
    out.extend_from_slice(path.as_bytes());
    out.push(0);
    out.resize(out.len().next_multiple_of(4), 0);
    out.extend_from_slice(data);
    out.resize(out.len().next_multiple_of(4), 0);
    Ok(())
}

/// The bundles of the guest's kexts, written there if they are not, in the set's order; for
/// every OpenCore image reims-util makes with them. Refused where this reims-ctl was updated
/// since it started: the image would hold this build's kexts, which don't match the installed
/// QEMU ([`crate::update::refuse_replaced`]).
pub fn guest_kexts() -> Result<Vec<PathBuf>> {
    crate::update::refuse_replaced()?;
    kexts_in(&dir(), set()?)
}

/// 16 hex digits of the FNV-1a hash of `parts`, each its length then its bytes: a name for
/// content, whose bytes are compared before it is used.
fn hash<'a>(parts: impl IntoIterator<Item = &'a [u8]>) -> String {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    let mut eat = |bytes: &[u8]| {
        for b in bytes {
            h = (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3);
        }
    };
    for p in parts {
        eat(&(p.len() as u64).to_le_bytes());
        eat(p);
    }
    format!("{h:016x}")
}

/// `rom` in `dir`, as [`rom_file`] names it.
fn rom_in(dir: &Path, rom: &[u8]) -> Result<PathBuf> {
    file_in(dir, "ReimsGraphics", "rom", rom)
}

/// `bytes` in `dir`, as [`content_file`] names them.
fn file_in(dir: &Path, stem: &str, ext: &str, bytes: &[u8]) -> Result<PathBuf> {
    let file = content_file(dir, stem, ext, bytes);
    if std::fs::read(&file).is_ok_and(|b| b == bytes) {
        return Ok(file);
    }
    std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
    crate::record::replace(&file, bytes).with_context(|| format!("write {}", file.display()))?;
    Ok(file)
}

/// Whether `bundle` holds `kext`'s files with their bytes (other files there aside).
fn holds(bundle: &Path, kext: &Kext) -> bool {
    kext.files
        .iter()
        .all(|(p, b)| std::fs::read(bundle.join(p)).is_ok_and(|on| on == *b))
}

/// `set` in `dir`, as the bundles of `kexts-<hash>`.
fn kexts_in(dir: &Path, set: &[Kext]) -> Result<Vec<PathBuf>> {
    let parts = set.iter().flat_map(|k| {
        [
            k.bundle.as_bytes(),
            k.executable.unwrap_or_default().as_bytes(),
        ]
        .into_iter()
        .chain(k.files.iter().flat_map(|(p, b)| [p.as_bytes(), *b]))
    });
    let place = dir.join(format!("kexts-{}", hash(parts)));
    let bundles = |at: &Path| -> Vec<PathBuf> { set.iter().map(|k| at.join(k.bundle)).collect() };
    let whole = |at: &Path| set.iter().all(|k| holds(&at.join(k.bundle), k));
    if whole(&place) {
        return Ok(bundles(&place));
    }
    let tmp = crate::record::beside(&place);
    let write = || -> std::io::Result<()> {
        for k in set {
            for (p, b) in k.files {
                let file = tmp.join(k.bundle).join(p);
                std::fs::create_dir_all(file.parent().unwrap_or(&tmp))?;
                std::fs::write(&file, b)?;
            }
        }
        Ok(())
    };
    if let Err(e) = write() {
        let _ = std::fs::remove_dir_all(&tmp);
        return Err(e).with_context(|| format!("write {}", place.display()));
    }
    // One that is not whole, left by an earlier write that stopped, goes aside first; one a writer
    // at once with this one renamed into place first is whole, and stays.
    if place.exists() && !whole(&place) {
        let old = crate::record::beside(&place);
        if crate::os::rename_held(&place, &old, crate::os::HELD_FOLDER).is_ok() {
            let _ = std::fs::remove_dir_all(&old);
        }
    }
    let renamed = crate::os::rename_held(&tmp, &place, crate::os::HELD_FOLDER);
    let _ = std::fs::remove_dir_all(&tmp);
    if !whole(&place) {
        match renamed {
            Err(e) => return Err(e).with_context(|| format!("write {}", place.display())),
            Ok(()) => bail!("{} changed as it was written", place.display()),
        }
    }
    Ok(bundles(&place))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The set the tests carry ([`carried`]).
    pub static SET: &[Kext] = &[
        Kext {
            bundle: "A.kext",
            executable: Some("Contents/MacOS/A"),
            min_kernel: Some("25.4.0"),
            max_kernel: Some("25.99.99"),
            files: &[
                ("Contents/Info.plist", b"<plist>a</plist>"),
                ("Contents/MacOS/A", b"\xcf\xfa\xed\xfe a"),
            ],
        },
        Kext {
            bundle: "B.kext",
            executable: None,
            min_kernel: None,
            max_kernel: None,
            files: &[("Contents/Info.plist", b"<plist>b</plist>")],
        },
        Kext {
            bundle: "ReimsWlanAwdl.kext",
            executable: Some("Contents/MacOS/ReimsWlan"),
            min_kernel: Some("25.0.0"),
            max_kernel: None,
            files: &[
                ("Contents/Info.plist", b"<plist>wa</plist>"),
                ("Contents/MacOS/ReimsWlan", b"\xcf\xfa\xed\xfe wa"),
            ],
        },
        Kext {
            bundle: "ReimsWlan.kext",
            executable: Some("Contents/MacOS/ReimsWlan"),
            min_kernel: Some("25.0.0"),
            max_kernel: None,
            files: &[
                ("Contents/Info.plist", b"<plist>w</plist>"),
                ("Contents/MacOS/ReimsWlan", b"\xcf\xfa\xed\xfe w"),
            ],
        },
        Kext {
            bundle: "ReimsWlan15Awdl.kext",
            executable: Some("Contents/MacOS/ReimsWlan15"),
            min_kernel: Some("24.6.0"),
            max_kernel: Some("24.99.99"),
            files: &[
                ("Contents/Info.plist", b"<plist>w15a</plist>"),
                ("Contents/MacOS/ReimsWlan15", b"\xcf\xfa\xed\xfe w15a"),
            ],
        },
        Kext {
            bundle: "ReimsWlan15.kext",
            executable: Some("Contents/MacOS/ReimsWlan15"),
            min_kernel: Some("24.6.0"),
            max_kernel: Some("24.99.99"),
            files: &[
                ("Contents/Info.plist", b"<plist>w15</plist>"),
                ("Contents/MacOS/ReimsWlan15", b"\xcf\xfa\xed\xfe w15"),
            ],
        },
        Kext {
            bundle: "ReimsWlan14Awdl.kext",
            executable: Some("Contents/MacOS/ReimsWlan14"),
            min_kernel: Some("23.6.0"),
            max_kernel: Some("23.99.99"),
            files: &[
                ("Contents/Info.plist", b"<plist>w14a</plist>"),
                ("Contents/MacOS/ReimsWlan14", b"\xcf\xfa\xed\xfe w14a"),
            ],
        },
        Kext {
            bundle: "ReimsWlan14.kext",
            executable: Some("Contents/MacOS/ReimsWlan14"),
            min_kernel: Some("23.6.0"),
            max_kernel: Some("23.99.99"),
            files: &[
                ("Contents/Info.plist", b"<plist>w14</plist>"),
                ("Contents/MacOS/ReimsWlan14", b"\xcf\xfa\xed\xfe w14"),
            ],
        },
        Kext {
            bundle: "ReimsWlan13Awdl.kext",
            executable: Some("Contents/MacOS/ReimsWlan13"),
            min_kernel: Some("22.6.0"),
            max_kernel: Some("22.99.99"),
            files: &[
                ("Contents/Info.plist", b"<plist>w13a</plist>"),
                ("Contents/MacOS/ReimsWlan13", b"\xcf\xfa\xed\xfe w13a"),
            ],
        },
        Kext {
            bundle: "ReimsWlan13.kext",
            executable: Some("Contents/MacOS/ReimsWlan13"),
            min_kernel: Some("22.6.0"),
            max_kernel: Some("22.99.99"),
            files: &[
                ("Contents/Info.plist", b"<plist>w13</plist>"),
                ("Contents/MacOS/ReimsWlan13", b"\xcf\xfa\xed\xfe w13"),
            ],
        },
        Kext {
            bundle: "ReimsWlan12Awdl.kext",
            executable: Some("Contents/MacOS/ReimsWlan12"),
            min_kernel: Some("21.6.0"),
            max_kernel: Some("21.99.99"),
            files: &[
                ("Contents/Info.plist", b"<plist>w12a</plist>"),
                ("Contents/MacOS/ReimsWlan12", b"\xcf\xfa\xed\xfe w12a"),
            ],
        },
        Kext {
            bundle: "ReimsWlan12.kext",
            executable: Some("Contents/MacOS/ReimsWlan12"),
            min_kernel: Some("21.6.0"),
            max_kernel: Some("21.99.99"),
            files: &[
                ("Contents/Info.plist", b"<plist>w12</plist>"),
                ("Contents/MacOS/ReimsWlan12", b"\xcf\xfa\xed\xfe w12"),
            ],
        },
        Kext {
            bundle: "ReimsWlan11Awdl.kext",
            executable: Some("Contents/MacOS/ReimsWlan11"),
            min_kernel: Some("20.6.0"),
            max_kernel: Some("20.99.99"),
            files: &[
                ("Contents/Info.plist", b"<plist>w11a</plist>"),
                ("Contents/MacOS/ReimsWlan11", b"\xcf\xfa\xed\xfe w11a"),
            ],
        },
        Kext {
            bundle: "ReimsWlan11.kext",
            executable: Some("Contents/MacOS/ReimsWlan11"),
            min_kernel: Some("20.6.0"),
            max_kernel: Some("20.99.99"),
            files: &[
                ("Contents/Info.plist", b"<plist>w11</plist>"),
                ("Contents/MacOS/ReimsWlan11", b"\xcf\xfa\xed\xfe w11"),
            ],
        },
    ];

    /// An Info.plist that names `$id` as its bundle's identifier.
    macro_rules! info {
        ($id:literal) => {
            concat!(
                "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<plist version=\"1.0\"><dict>",
                "<key>CFBundleIdentifier</key><string>",
                $id,
                "</string></dict></plist>\n"
            )
            .as_bytes()
        };
    }

    /// The arm64 set the tests carry ([`carried_arm64`]): out of the bundle's order, and Graft
    /// under its arm64e build's name, as `guest/prebuilt-arm64e` has it.
    pub static SET_ARM64E: &[Kext] = &[
        Kext {
            bundle: "RgfxGate.kext",
            executable: Some("Contents/MacOS/RgfxGate"),
            min_kernel: Some("23.0.0"),
            max_kernel: None,
            files: &[
                ("Contents/Info.plist", info!("ai.aneesiqbal.RgfxGate")),
                ("Contents/MacOS/RgfxGate", b"rgfxgate"),
            ],
        },
        Kext {
            bundle: "Graft-arm64e.kext",
            executable: Some("Contents/MacOS/Graft"),
            min_kernel: Some("23.0.0"),
            max_kernel: None,
            files: &[
                ("Contents/MacOS/Graft", b"graft"),
                ("Contents/Info.plist", info!("ai.aneesiqbal.graft")),
            ],
        },
        Kext {
            bundle: "ReimsGraphics.kext",
            executable: Some("Contents/MacOS/ReimsGraphics"),
            min_kernel: Some("23.0.0"),
            max_kernel: None,
            files: &[
                ("Contents/Info.plist", info!("ai.aneesiqbal.ReimsGraphics")),
                ("Contents/MacOS/ReimsGraphics", b"reims graphics"),
            ],
        },
        Kext {
            bundle: "ReimsWlan.kext",
            executable: Some("Contents/MacOS/ReimsWlan"),
            min_kernel: Some("23.0.0"),
            max_kernel: None,
            files: &[
                ("Contents/Info.plist", info!("ai.aneesiqbal.ReimsWlan")),
                ("Contents/MacOS/ReimsWlan", b"reims wlan"),
            ],
        },
        Kext {
            bundle: "ReimsWlanAwdl.kext",
            executable: Some("Contents/MacOS/ReimsWlan"),
            min_kernel: Some("23.0.0"),
            max_kernel: None,
            files: &[
                ("Contents/Info.plist", info!("ai.aneesiqbal.ReimsWlanAwdl")),
                ("Contents/MacOS/ReimsWlan", b"reims wlan awdl"),
            ],
        },
        Kext {
            bundle: "ReimsWlan14.kext",
            executable: Some("Contents/MacOS/ReimsWlan"),
            min_kernel: Some("23.0.0"),
            max_kernel: None,
            files: &[
                ("Contents/Info.plist", info!("ai.aneesiqbal.ReimsWlan14")),
                ("Contents/MacOS/ReimsWlan", b"reims wlan 14"),
            ],
        },
        Kext {
            bundle: "ReimsWlan15.kext",
            executable: Some("Contents/MacOS/ReimsWlan"),
            min_kernel: Some("23.0.0"),
            max_kernel: None,
            files: &[
                ("Contents/Info.plist", info!("ai.aneesiqbal.ReimsWlan15")),
                ("Contents/MacOS/ReimsWlan", b"reims wlan 15"),
            ],
        },
        Kext {
            bundle: "ReimsWlan27.kext",
            executable: Some("Contents/MacOS/ReimsWlan"),
            min_kernel: Some("23.0.0"),
            max_kernel: None,
            files: &[
                ("Contents/Info.plist", info!("ai.aneesiqbal.ReimsWlan27")),
                ("Contents/MacOS/ReimsWlan", b"reims wlan 27"),
            ],
        },
    ];

    /// The members of a "newc" archive, its trailer's aside, as Ambrosia reads them: each one's
    /// name, mode and data. Every header field but those is checked: 0, or 1 links.
    fn members(a: &[u8]) -> Vec<(String, u32, Vec<u8>)> {
        let mut out = Vec::new();
        let mut at = 0;
        let mut ino = 0;
        loop {
            let h = std::str::from_utf8(&a[at..at + 110]).unwrap();
            assert_eq!(&h[..6], "070701");
            let field = |i: usize| u32::from_str_radix(&h[6 + 8 * i..14 + 8 * i], 16).unwrap();
            assert!(
                h[6..]
                    .bytes()
                    .all(|b| b.is_ascii_digit() || b.is_ascii_lowercase())
            );
            let (mode, size, name_size) = (field(1), field(6) as usize, field(11) as usize);
            for i in [2, 3, 5, 7, 8, 9, 10, 12] {
                assert_eq!(field(i), 0, "field {i} of {h}");
            }
            assert_eq!(field(4), 1);
            let name = &a[at + 110..at + 110 + name_size];
            assert_eq!(name.last(), Some(&0));
            let name = std::str::from_utf8(&name[..name_size - 1])
                .unwrap()
                .to_string();
            let data_at = (at + 110 + name_size).next_multiple_of(4);
            if name == NEWC_TRAILER {
                assert_eq!((field(0), mode, size), (0, 0, 0));
                assert_eq!(a.len(), data_at);
                return out;
            }
            ino += 1;
            assert_eq!(field(0), ino);
            out.push((name, mode, a[data_at..data_at + size].to_vec()));
            at = (data_at + size).next_multiple_of(4);
        }
    }

    /// A member's header and padding are Ambrosia's own writer's, field by field
    /// (ambrosia-bundle's newc.rs, `header_fields`).
    #[test]
    fn a_bundle_member_is_ambrosias_newc() {
        let mut a = Vec::new();
        newc_member(&mut a, 1, NEWC_EXECUTABLE, "config.plist", b"abc").unwrap();
        newc_member(&mut a, 0, 0, NEWC_TRAILER, &[]).unwrap();
        let h = std::str::from_utf8(&a[..110]).unwrap();
        let field = |i: usize| &h[6 + 8 * i..14 + 8 * i];
        assert_eq!(&h[..6], "070701");
        assert_eq!(field(0), "00000001");
        assert_eq!(field(1), "000081ed");
        assert_eq!(field(6), "00000003");
        assert_eq!(field(11), "0000000d");
        assert_eq!(&a[110..124], b"config.plist\0\0");
        assert_eq!(&a[124..128], b"abc\0");
        assert_eq!(&a[238..249], b"TRAILER!!!\0");
        assert_eq!(a.len(), 252);
    }

    /// The bundle holds config.plist first, with an entry for each kext in Graft's, ReimsGraphics'
    /// and RgfxGate's order and the four displays' nodes, then the module, then the kexts' files
    /// in byte order under their roles' names, executables 0755.
    #[test]
    fn the_ambrosia_bundle_holds_the_config_module_and_kexts() {
        let a = config_bundle(
            SET_ARM64E,
            b"\x7fELF module",
            WifiDrivers::None,
            Vec::new(),
            Boot::default(),
        )
        .unwrap();
        let m = members(&a);
        let names: Vec<_> = m.iter().map(|(n, ..)| n.as_str()).collect();
        assert_eq!(
            names,
            [
                "config.plist",
                "Drivers/ReimsGraphics.elf",
                "Kexts/Graft.kext/Contents/Info.plist",
                "Kexts/Graft.kext/Contents/MacOS/Graft",
                "Kexts/ReimsGraphics.kext/Contents/Info.plist",
                "Kexts/ReimsGraphics.kext/Contents/MacOS/ReimsGraphics",
                "Kexts/RgfxGate.kext/Contents/Info.plist",
                "Kexts/RgfxGate.kext/Contents/MacOS/RgfxGate",
            ]
        );
        let modes: Vec<_> = m.iter().map(|(_, mode, _)| *mode).collect();
        assert_eq!(
            modes,
            [
                0o100_644, 0o100_755, 0o100_644, 0o100_755, 0o100_644, 0o100_755, 0o100_644,
                0o100_755
            ]
        );
        assert_eq!(m[1].2, b"\x7fELF module");
        assert_eq!(m[3].2, b"graft");
        let config = plist::Value::from_reader(std::io::Cursor::new(&m[0].2)).unwrap();
        let config = config.as_dictionary().unwrap();
        let section = |k: &str| config.get(k).unwrap().as_dictionary().unwrap();
        let strings = |v: &plist::Value| -> Vec<String> {
            v.as_array()
                .unwrap()
                .iter()
                .map(|s| s.as_string().unwrap().to_string())
                .collect()
        };
        let add: Vec<_> = section("Kernel")["Add"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| {
                e.as_dictionary().unwrap()["BundlePath"]
                    .as_string()
                    .unwrap()
            })
            .collect();
        assert_eq!(
            add,
            [
                "Kexts/Graft.kext",
                "Kexts/ReimsGraphics.kext",
                "Kexts/RgfxGate.kext"
            ]
        );
        assert_eq!(
            strings(&section("Kernel")["ExportVtableDiscriminators"]).len(),
            3
        );
        assert_eq!(
            section("Graphics")["Driver"].as_string(),
            Some("Drivers/ReimsGraphics.elf")
        );
        assert_eq!(
            strings(&section("Graphics")["DisplayNode"]),
            [
                "reims-display0",
                "reims-display1",
                "reims-display2",
                "reims-display3"
            ]
        );
        // The same files make the same bytes, written once under their hash.
        assert_eq!(
            config_bundle(
                SET_ARM64E,
                b"\x7fELF module",
                WifiDrivers::None,
                Vec::new(),
                Boot::default()
            )
            .unwrap(),
            a
        );
        let d = scratch("bundle");
        let f = file_in(&d, "Config", "cpio", &a).unwrap();
        assert_eq!(f, content_file(&d, "Config", "cpio", &a));
        assert_eq!(std::fs::read(&f).unwrap(), a);
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// A VM reims-restore restored boots with its own patches: the `Kernel > Patch` of the
    /// `config.cpio` reims-restore writes beside its disks is the bundle's, after the rest of our
    /// configuration. A VM without one gets none, and one whose configuration holds anything
    /// else is refused.
    #[test]
    fn a_restored_vms_patches_are_its_bundles() {
        let d = scratch("vm-config");
        std::fs::create_dir_all(&d).unwrap();
        let file = d.join("config.cpio");
        assert!(vm_patches(&file).unwrap().is_empty());
        let mut patch = plist::Dictionary::new();
        patch.insert("Identifier".into(), "com.example.kext".into());
        patch.insert("Find".into(), plist::Value::Data(vec![1, 2, 3]));
        patch.insert("Replace".into(), plist::Value::Data(vec![4, 5, 6]));
        let patches = vec![plist::Value::Dictionary(patch)];
        let mut kernel = plist::Dictionary::new();
        kernel.insert("Patch".into(), plist::Value::Array(patches.clone()));
        let mut config = plist::Dictionary::new();
        config.insert("Kernel".into(), plist::Value::Dictionary(kernel));
        std::fs::write(
            &file,
            reims_restore::anchors::config_bundle(&config).unwrap(),
        )
        .unwrap();
        assert_eq!(vm_patches(&file).unwrap(), patches);
        let patched = vm_patches(&file).unwrap();
        let bundle = members(
            &config_bundle(
                SET_ARM64E,
                b"m",
                WifiDrivers::None,
                patched,
                Boot::default(),
            )
            .unwrap(),
        );
        let plist = plist::Value::from_reader(std::io::Cursor::new(&bundle[0].2)).unwrap();
        let kernel = plist.as_dictionary().unwrap()["Kernel"]
            .as_dictionary()
            .unwrap();
        assert_eq!(kernel["Patch"], plist::Value::Array(after_ours(patches)));
        assert!(kernel.contains_key("Add") && kernel.contains_key("ExportVtableDiscriminators"));

        config.insert(
            "Misc".into(),
            plist::Value::Dictionary(plist::Dictionary::new()),
        );
        std::fs::write(
            &file,
            reims_restore::anchors::config_bundle(&config).unwrap(),
        )
        .unwrap();
        let e = vm_patches(&file).unwrap_err();
        assert!(e.to_string().contains("has Misc"), "{e:#}");
        std::fs::write(&file, b"not a bundle").unwrap();
        assert!(vm_patches(&file).is_err());
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// config.plist's own `Kernel > Patch` entries, then `patches`: what a bundle holds.
    fn after_ours(patches: Vec<plist::Value>) -> Vec<plist::Value> {
        let config = plist::Value::from_reader(std::io::Cursor::new(AMBROSIA_CONFIG)).unwrap();
        let kernel = config.as_dictionary().unwrap()["Kernel"].as_dictionary();
        let mut all = kernel.unwrap()["Patch"].as_array().unwrap().clone();
        all.extend(patches);
        all
    }

    /// Every arm64 VM's kernel looks for Rosetta's runtime at a path no file has, so that an Intel
    /// program is refused, not started into the kernel's panic. A kernel without the path boots
    /// as it is: the entry has no `Expect`, which would stop the boot.
    #[test]
    fn an_arm64_vm_refuses_intel_programs() {
        let patches = after_ours(Vec::new());
        assert_eq!(patches.len(), 1);
        let p = patches[0].as_dictionary().unwrap();
        assert_eq!(p["Identifier"].as_string(), Some("com.apple.kernel"));
        let (find, replace) = (p["Find"].as_data(), p["Replace"].as_data());
        assert_eq!(find, Some(&b"/usr/libexec/rosetta/runtime\0"[..]));
        assert_eq!(replace, Some(&b"/usr/libexec/rosetta/refused\0"[..]));
        assert_eq!(p["Count"].as_signed_integer(), Some(1));
        assert!(!p.contains_key("Expect"));
        let bundle = members(
            &config_bundle(
                SET_ARM64E,
                b"m",
                WifiDrivers::None,
                Vec::new(),
                Boot::default(),
            )
            .unwrap(),
        );
        let plist = plist::Value::from_reader(std::io::Cursor::new(&bundle[0].2)).unwrap();
        let kernel = plist.as_dictionary().unwrap()["Kernel"].as_dictionary();
        assert_eq!(kernel.unwrap()["Patch"], plist::Value::Array(patches));
    }

    /// A VM on KVM boots with kvm.plist's patches, for macOS's GIC setup and for the `isb` its
    /// kernel leaves out, after the VM's own; on HVF and TCG its bundle has none of them.
    #[test]
    fn a_vm_on_kvm_boots_with_kvm_plist_s_patches() {
        let kvm = kvm_patches().unwrap();
        assert_eq!(kvm.len(), 2);
        let p = kvm[0].as_dictionary().unwrap();
        assert_eq!(p["Identifier"].as_string(), Some("com.apple.kernel"));
        assert_eq!(
            p["Find"].as_data(),
            Some(
                &[
                    0x09, 0xc0, 0xaf, 0x12, 0x09, 0x0d, 0x08, 0xb8, 0x09, 0x00, 0xa1, 0x52, 0x09,
                    0x81, 0x00, 0xb9
                ][..]
            )
        );
        assert_eq!(
            p["Replace"].as_data(),
            Some(
                &[
                    0x09, 0xc0, 0xaf, 0x12, 0x09, 0x81, 0x00, 0xb9, 0x09, 0x00, 0xa1, 0x52, 0x09,
                    0x01, 0x01, 0xb9
                ][..]
            )
        );
        assert_eq!(p["Expect"].as_signed_integer(), Some(1));

        // The second has the `isb` between the question and the read of its answer, in as many
        // instructions, and a kernel without that code still boots.
        let p = kvm[1].as_dictionary().unwrap();
        assert_eq!(p["Identifier"].as_string(), Some("com.apple.kernel"));
        let [find, replace] = ["Find", "Replace"].map(|k| p[k].as_data().unwrap());
        let (at, isb, mrs) = (
            0xd508_7820_u32.to_le_bytes(), // at s1e1w, x0
            0xd503_3fdf_u32.to_le_bytes(), // isb
            0xd538_7401_u32.to_le_bytes(), // mrs x1, par_el1
        );
        assert!(find.starts_with(&[at, mrs].concat()));
        assert!(replace.starts_with(&[at, isb, mrs].concat()));
        assert_eq!(find.len(), replace.len());
        assert!(!p.contains_key("Expect"));

        let d = scratch("kvm-patches");
        std::fs::create_dir_all(&d).unwrap();
        let none = d.join("config.cpio");
        assert!(patches(&none, false).unwrap().is_empty());
        assert_eq!(patches(&none, true).unwrap(), kvm);

        let mut own = plist::Dictionary::new();
        own.insert("Identifier".into(), "com.example.kext".into());
        own.insert("Find".into(), plist::Value::Data(vec![1, 2, 3]));
        own.insert("Replace".into(), plist::Value::Data(vec![4, 5, 6]));
        let mut kernel = plist::Dictionary::new();
        kernel.insert(
            "Patch".into(),
            plist::Value::Array(vec![plist::Value::Dictionary(own.clone())]),
        );
        let mut config = plist::Dictionary::new();
        config.insert("Kernel".into(), plist::Value::Dictionary(kernel));
        let file = d.join("restored.cpio");
        std::fs::write(
            &file,
            reims_restore::anchors::config_bundle(&config).unwrap(),
        )
        .unwrap();
        let mut want = vec![plist::Value::Dictionary(own)];
        assert_eq!(patches(&file, false).unwrap(), want);
        want.extend(kvm);
        assert_eq!(patches(&file, true).unwrap(), want);
        let patched = patches(&file, true).unwrap();
        let bundle = members(
            &config_bundle(
                SET_ARM64E,
                b"m",
                WifiDrivers::None,
                patched,
                Boot::default(),
            )
            .unwrap(),
        );
        let plist = plist::Value::from_reader(std::io::Cursor::new(&bundle[0].2)).unwrap();
        let kernel = plist.as_dictionary().unwrap()["Kernel"]
            .as_dictionary()
            .unwrap();
        assert_eq!(kernel["Patch"], plist::Value::Array(after_ours(want)));
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// A VM whose first boot is left, which the restore's copies in its directory mark, boots with
    /// the kernel's console on its serial port, the bundle's `BootArgs`, and one past it with no
    /// boot arguments of ours: nothing else in the two bundles differs.
    #[test]
    fn only_a_first_boots_bundle_has_boot_arguments() {
        use reims_restore::pipeline::{EACS_AUX, EACS_ISC};
        let d = scratch("first-boot-bundle");
        std::fs::create_dir_all(&d).unwrap();
        let config = "name = \"t\"\nprofile = \"vmapple-arm64\"\ncpus = 2\nmemory_mib = 4096\n\
                      disk = \"disk.img\"\ndisk_format = \"raw\"\n\n[vmapple]\naux = \"aux.img\"\n\
                      ecid = \"0x7\"\n";
        let vm = Vm {
            dir: d.clone(),
            config: toml::from_str(config).unwrap(),
        };
        let of = |vm: &Vm| {
            let made = config_bundle(
                SET_ARM64E,
                b"m",
                WifiDrivers::None,
                Vec::new(),
                Boot {
                    early: false,
                    ..boot(vm)
                },
            )
            .unwrap();
            let mut files = members(&made);
            let plist = files.remove(0).2;
            let plist = plist::Value::from_reader(std::io::Cursor::new(plist)).unwrap();
            (plist.into_dictionary().unwrap(), files)
        };
        let (after, after_files) = of(&vm);
        assert!(!after.contains_key("BootArgs"));
        for f in [EACS_ISC, EACS_AUX] {
            std::fs::write(vm.dir.join(f), "").unwrap();
        }
        let (mut first, first_files) = of(&vm);
        assert_eq!(first.remove("BootArgs"), Some("serial=3".into()));
        assert_eq!(first, after);
        assert!(first_files == after_files);
        for f in [EACS_ISC, EACS_AUX] {
            std::fs::remove_file(vm.dir.join(f)).unwrap();
        }
        assert!(!of(&vm).0.contains_key("BootArgs"));
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// The bundle of a VM with System Integrity Protection off gives Ambrosia the flags for it, as
    /// the integer it reads, and is otherwise the one of every VM with it on, which has no such
    /// key; so each has a file of its own, and turned on again a VM has the shared one back.
    #[test]
    fn a_vm_with_sip_off_has_a_bundle_of_its_own() {
        let vm = |sip: &str| Vm {
            dir: "/v".into(),
            config: toml::from_str(&format!(
                "name = \"t\"\nprofile = \"vmapple-arm64\"\ncpus = 2\nmemory_mib = 4096\n\
                 disk = \"disk.img\"\ndisk_format = \"raw\"\n\n[vmapple]\naux = \"aux.img\"\n\
                 ecid = \"0x7\"\n{sip}"
            ))
            .unwrap(),
        };
        let of = |vm: &Vm| {
            config_bundle(SET_ARM64E, b"m", WifiDrivers::None, Vec::new(), boot(vm)).unwrap()
        };
        let read = |bundle: &[u8]| {
            let mut files = members(bundle);
            let plist = files.remove(0).2;
            let plist = plist::Value::from_reader(std::io::Cursor::new(plist)).unwrap();
            (plist.into_dictionary().unwrap(), files)
        };
        let (on, off) = (of(&vm("")), of(&vm("sip_off = true\n")));
        let ((plain, plain_files), (mut with, with_files)) = (read(&on), read(&off));
        assert!(!plain.contains_key("CsrActiveConfig"));
        let flags = with.remove("CsrActiveConfig").unwrap();
        assert_eq!(flags.as_unsigned_integer(), Some(0x7F));
        assert_eq!(with, plain);
        assert!(with_files == plain_files);
        let file = |bundle: &[u8]| content_file(Path::new("/p"), "Config", "cpio", bundle);
        assert_ne!(file(&on), file(&off));
        assert_eq!(file(&of(&vm("sip_off = false\n"))), file(&on));
    }

    /// The display's three kexts are `Early` in a VM's bundle, and the Wi-Fi card's drivers are not;
    /// nothing else of the bundle differs, and without it no entry has the key.
    #[test]
    fn the_displays_kexts_are_early() {
        let of = |early| {
            let drivers = WifiDrivers::Plain;
            let boot = Boot {
                early,
                ..Boot::default()
            };
            let made = config_bundle(SET_ARM64E, b"m", drivers, Vec::new(), boot).unwrap();
            let mut files = members(&made);
            let plist = files.remove(0).2;
            let plist = plist::Value::from_reader(std::io::Cursor::new(plist)).unwrap();
            (plist.into_dictionary().unwrap(), files)
        };
        let (mut early, early_files) = of(true);
        let (plain, plain_files) = of(false);
        assert!(early_files == plain_files);
        let add = early["Kernel"].as_dictionary().unwrap()["Add"].as_array();
        let mut add = add.unwrap().clone();
        let marked: Vec<_> = add
            .iter_mut()
            .map(|e| e.as_dictionary_mut().unwrap().remove("Early"))
            .collect();
        let yes = Some(plist::Value::Boolean(true));
        assert_eq!(
            marked,
            [yes.clone(), yes.clone(), yes, None, None, None, None]
        );
        let kernel = early.get_mut("Kernel").unwrap().as_dictionary_mut();
        kernel.unwrap().insert("Add".into(), add.into());
        assert_eq!(early, plain);
    }

    /// Ambrosia reads `Early` from 0.1.6 on, and 0.1.5 stops the boot on it. So the pinned one, whose
    /// bytes a start checks, is 0.1.6 or later, and a VM whose extra QEMU arguments give it a
    /// firmware of the user's own gets no `Early`. Every other arm64 VM gets it.
    #[test]
    fn no_firmware_that_refuses_early_is_given_it() {
        let part = |i| crate::ambrosia::VERSION.split('.').nth(i)?.parse().ok();
        let version: [Option<u32>; 3] = [part(0), part(1), part(2)];
        assert!(version >= [Some(0), Some(1), Some(6)], "{version:?}");
        let vm = |extra: &str| {
            let config = format!(
                "name = \"t\"\nprofile = \"vmapple-arm64\"\ncpus = 2\nmemory_mib = 4096\n\
                 disk = \"disk.img\"\ndisk_format = \"raw\"\nextra_args = [{extra}]\n\n\
                 [vmapple]\naux = \"aux.img\"\necid = \"0x7\"\n"
            );
            Vm {
                dir: "/v".into(),
                config: toml::from_str(&config).unwrap(),
            }
        };
        assert!(displays_early(&vm("")));
        assert!(displays_early(&vm("\"-vnc\", \":1\"")));
        assert!(!displays_early(&vm("\"-bios\", \"own.bin\"")));
        assert!(!displays_early(&vm("\"-machine\", \"firmware=own.bin\"")));
    }

    /// A set without a kext of a role makes no bundle, and says which.
    #[test]
    fn a_set_without_a_role_makes_no_bundle() {
        let e = config_bundle(
            &SET_ARM64E[..2],
            b"m",
            WifiDrivers::None,
            Vec::new(),
            Boot::default(),
        )
        .unwrap_err();
        assert!(
            e.to_string().contains("ai.aneesiqbal.ReimsGraphics"),
            "{e:#}"
        );
    }

    /// Every reims-ctl carries the arm64 guest's set, Windows' among them (build.rs): a checkout
    /// without guest/prebuilt-arm64e fails here.
    #[test]
    fn the_arm64_set_is_carried() {
        let set = super::SET_ARM64E.expect("guest/prebuilt-arm64e/set.toml");
        assert!(!set.is_empty());
    }

    /// The module build.rs built is an aarch64 ELF static PIE, the module format Ambrosia loads:
    /// a checkout whose clang can't build it fails here, not at an arm64 VM's start, on every host
    /// reims-ctl builds on, Windows among them.
    #[test]
    fn the_module_is_built() {
        let elf = AMBROSIA_MODULE.expect(
            "build.rs built no module for Ambrosia: its warning says why (is clang installed?)",
        );
        assert_eq!(&elf[..4], b"\x7fELF");
        assert_eq!(elf[4], 2, "ELFCLASS64");
        assert_eq!(u16::from_le_bytes([elf[16], elf[17]]), 3, "ET_DYN");
        assert_eq!(u16::from_le_bytes([elf[18], elf[19]]), 183, "EM_AARCH64");
    }

    /// The bundle of a VM with wireless on has the Wi-Fi card's drivers, last of the kexts its
    /// configuration lists, and nothing else of it changes: the plain ones alone, but where the VM
    /// is given AirDrop's link, and then the one with AWDL right before them.
    #[test]
    fn the_ambrosia_bundle_holds_the_wifi_drivers_with_wireless_alone() {
        let of = |wireless, airdrop| {
            let drivers = WifiDrivers::of(wireless, airdrop);
            members(&config_bundle(SET_ARM64E, b"m", drivers, Vec::new(), Boot::default()).unwrap())
        };
        let (without, with, linked) = (of(false, false), of(true, false), of(true, true));
        assert!(of(false, true) == without);
        let names = |m: &[(String, u32, Vec<u8>)]| -> Vec<String> {
            m.iter().map(|(n, ..)| n.clone()).collect()
        };
        assert!(!names(&without).iter().any(|n| n.contains("ReimsWlan")));
        let (wifi, rest): (Vec<_>, Vec<_>) = with
            .iter()
            .cloned()
            .partition(|(n, ..)| n.starts_with("Kexts/ReimsWlan"));
        assert_eq!(
            names(&wifi),
            [
                "Kexts/ReimsWlan.kext/Contents/Info.plist",
                "Kexts/ReimsWlan.kext/Contents/MacOS/ReimsWlan",
                "Kexts/ReimsWlan14.kext/Contents/Info.plist",
                "Kexts/ReimsWlan14.kext/Contents/MacOS/ReimsWlan",
                "Kexts/ReimsWlan15.kext/Contents/Info.plist",
                "Kexts/ReimsWlan15.kext/Contents/MacOS/ReimsWlan",
                "Kexts/ReimsWlan27.kext/Contents/Info.plist",
                "Kexts/ReimsWlan27.kext/Contents/MacOS/ReimsWlan"
            ]
        );
        assert_eq!(rest[1..], without[1..]);
        let add = |m: &[(String, u32, Vec<u8>)]| -> Vec<plist::Value> {
            let config = plist::Value::from_reader(std::io::Cursor::new(&m[0].2)).unwrap();
            let kernel = config.as_dictionary().unwrap()["Kernel"].clone();
            let add = &kernel.as_dictionary().unwrap()["Add"];
            add.as_array().unwrap().clone()
        };
        let (mut before, after) = (add(&without), add(&with));
        for name in [
            "ReimsWlan.kext",
            "ReimsWlan27.kext",
            "ReimsWlan15.kext",
            "ReimsWlan14.kext",
        ] {
            let mut last = plist::Dictionary::new();
            last.insert("BundlePath".into(), format!("Kexts/{name}").into());
            before.push(plist::Value::Dictionary(last));
        }
        assert_eq!(after, before);

        let awdl = |m: &[(String, u32, Vec<u8>)]| -> (Vec<_>, Vec<_>) {
            m.iter()
                .cloned()
                .partition(|(n, ..)| n.starts_with("Kexts/ReimsWlanAwdl.kext/"))
        };
        assert_eq!(awdl(&with).0, []);
        let (awdl, rest) = awdl(&linked);
        assert_eq!(
            names(&awdl),
            [
                "Kexts/ReimsWlanAwdl.kext/Contents/Info.plist",
                "Kexts/ReimsWlanAwdl.kext/Contents/MacOS/ReimsWlan"
            ]
        );
        assert_eq!(rest[1..], with[1..]);
        let mut entry = plist::Dictionary::new();
        entry.insert("BundlePath".into(), "Kexts/ReimsWlanAwdl.kext".into());
        before.insert(AMBROSIA_KEXTS.len(), plist::Value::Dictionary(entry));
        assert_eq!(add(&linked), before);
    }

    /// The bundle of the embedded set and module, without the Wi-Fi card's drivers, with them and
    /// with the one that has AWDL too, is the one `make -C firmware/ambrosia config-bundle` makes of
    /// them: the same files, in the same order, with the same bytes, and a config.plist of the same
    /// values (tools/stage-config.py writes it, with Python's plist writer), the display's kexts
    /// `Early` in both.
    #[cfg(not(windows))]
    #[test]
    fn the_embedded_bundle_is_the_makefiles() {
        for drivers in [WifiDrivers::None, WifiDrivers::Plain, WifiDrivers::WithAwdl] {
            embedded_bundle_is_the_makefiles(drivers);
        }
    }

    #[cfg(not(windows))]
    fn embedded_bundle_is_the_makefiles(drivers: WifiDrivers) {
        let set = super::SET_ARM64E.expect("guest/prebuilt-arm64e/set.toml");
        let module = AMBROSIA_MODULE.expect("the module (the_module_is_built)");
        let boot = Boot {
            early: true,
            ..Boot::default()
        };
        let ours = members(&config_bundle(set, module, drivers, Vec::new(), boot).unwrap());
        let d = scratch(&format!("stage-config-{drivers:?}"));
        let bundles = kexts_in(&d.join("set"), set).unwrap();
        std::fs::write(d.join("ReimsGraphics.elf"), module).unwrap();
        let dir = std::env::var_os("CARGO_MANIFEST_DIR").unwrap();
        let ambrosia = Path::new(&dir).join("../../firmware/ambrosia");
        let mut cmd = std::process::Command::new("python3");
        cmd.args(["-I", "-B"])
            .arg(ambrosia.join("tools/stage-config.py"))
            .arg(d.join("out"))
            .arg(ambrosia.join("config.plist"))
            .arg(d.join("ReimsGraphics.elf"));
        for (_, identifier) in AMBROSIA_KEXTS.into_iter().chain(ambrosia_wifi(drivers)) {
            let i = set
                .iter()
                .position(|k| bundle_identifier(k).as_deref() == Some(identifier))
                .unwrap();
            cmd.arg(&bundles[i]);
        }
        let out = cmd.output().unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        // The Makefile's order: config.plist, the module, then `find Kexts -type f | LC_ALL=C
        // sort`.
        fn files(root: &Path, dir: &Path, out: &mut Vec<String>) {
            for e in std::fs::read_dir(dir).unwrap() {
                let p = e.unwrap().path();
                if p.is_dir() {
                    files(root, &p, out);
                } else {
                    let rel: Vec<_> = p
                        .strip_prefix(root)
                        .unwrap()
                        .iter()
                        .map(|n| n.to_str().unwrap().to_string())
                        .collect();
                    out.push(rel.join("/"));
                }
            }
        }
        let staged = d.join("out");
        let mut kexts = Vec::new();
        files(&staged, &staged.join("Kexts"), &mut kexts);
        kexts.sort();
        let theirs: Vec<_> = ["config.plist", "Drivers/ReimsGraphics.elf"]
            .into_iter()
            .map(str::to_string)
            .chain(kexts)
            .collect();
        let ours_names: Vec<_> = ours.iter().map(|(n, ..)| n.clone()).collect();
        assert_eq!(ours_names, theirs);
        for (name, _, data) in &ours[1..] {
            assert_eq!(std::fs::read(staged.join(name)).unwrap(), *data, "{name}");
        }
        let parse = |b: &[u8]| plist::Value::from_reader(std::io::Cursor::new(b)).unwrap();
        assert_eq!(
            parse(&ours[0].2),
            parse(&std::fs::read(staged.join("config.plist")).unwrap())
        );
        std::fs::remove_dir_all(&d).unwrap();
    }

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("reims-ctl-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    /// The ROM is written once under its content's name, written again where its file's bytes
    /// changed, and a ROM of other bytes gets a file of its own.
    #[test]
    fn the_rom_is_written_by_its_content() {
        let d = scratch("rom");
        let f = rom_in(&d, b"rom one").unwrap();
        assert_eq!(std::fs::read(&f).unwrap(), b"rom one");
        assert_eq!(rom_in(&d, b"rom one").unwrap(), f);
        std::fs::write(&f, b"rom on").unwrap();
        assert_eq!(rom_in(&d, b"rom one").unwrap(), f);
        assert_eq!(std::fs::read(&f).unwrap(), b"rom one");
        let other = rom_in(&d, b"rom two").unwrap();
        assert_ne!(other, f);
        assert!(f.is_file());
        // Nothing is left beside them.
        assert_eq!(std::fs::read_dir(&d).unwrap().count(), 2);
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// The set is written whole, its bundles in its order, and written again where a file of it
    /// is missing or changed.
    #[test]
    fn the_set_is_written_whole_in_its_order() {
        let d = scratch("kexts");
        let bundles = kexts_in(&d, SET).unwrap();
        let names: Vec<_> = bundles.iter().map(|b| b.file_name().unwrap()).collect();
        assert_eq!(names, [&["A.kext", "B.kext"][..], &with_awdl()].concat());
        assert_eq!(
            std::fs::read(bundles[0].join("Contents/MacOS/A")).unwrap(),
            b"\xcf\xfa\xed\xfe a"
        );
        assert_eq!(SET[0].executable_bytes(), Some(&b"\xcf\xfa\xed\xfe a"[..]));
        assert_eq!(SET[1].executable_bytes(), None);
        assert_eq!(kexts_in(&d, SET).unwrap(), bundles);
        std::fs::remove_file(bundles[1].join("Contents/Info.plist")).unwrap();
        std::fs::write(bundles[0].join("Contents/MacOS/A"), b"stale").unwrap();
        assert_eq!(kexts_in(&d, SET).unwrap(), bundles);
        assert!(holds(&bundles[0], &SET[0]) && holds(&bundles[1], &SET[1]));
        assert_eq!(
            std::fs::read_dir(&d).unwrap().count(),
            1,
            "nothing beside it"
        );
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// [`WIFI_KEXTS`], each of [`AWDL_KEXTS`] before the plain one of its macOS.
    fn with_awdl() -> Vec<&'static str> {
        let (paired, alone) = WIFI_KEXTS.split_at(AWDL_KEXTS.len());
        let pairs = AWDL_KEXTS.iter().zip(paired).flat_map(|(a, p)| [*a, *p]);
        pairs.chain(alone.iter().copied()).collect()
    }

    /// The Wi-Fi card's drivers are for a VM with wireless on alone, those with AWDL for one that
    /// has AirDrop, each before the plain one of its macOS; every other kext is for every VM.
    #[test]
    fn the_wifi_drivers_are_for_wireless_vms_alone() {
        let names = |drivers| -> Vec<&str> {
            let set = set_for(drivers).unwrap();
            set.iter().map(|k| k.bundle).collect()
        };
        let every = ["A.kext", "B.kext"];
        assert_eq!(names(WifiDrivers::None), every);
        assert_eq!(
            names(WifiDrivers::Plain),
            [&every[..], &WIFI_KEXTS[..]].concat()
        );
        assert_eq!(
            names(WifiDrivers::WithAwdl),
            [&every[..], &with_awdl()[..]].concat()
        );
    }

    /// Of the set embedded, where the checkout has one, a VM with wireless off is to have what every
    /// VM had before reims-ctl had wireless, in that order.
    #[test]
    fn a_vm_without_wireless_has_the_kexts_it_had() {
        let Some(set) = super::SET else { return };
        let of_every_vm = set.iter().filter(|k| k.is_for(WifiDrivers::None));
        assert_eq!(
            of_every_vm.map(|k| k.bundle).collect::<Vec<_>>(),
            ["Graft.kext", "ReimsGraphics.kext", "RgfxGate.kext"]
        );
    }

    /// The set embedded, where the checkout has one, is whole: each kext's executable is one of
    /// its files, and its bounds are X.Y.Z. Each driver of the Wi-Fi card it has is one of
    /// [`WIFI_KEXTS`] or [`AWDL_KEXTS`]: a VM without the card would be given it otherwise.
    #[test]
    fn the_embedded_set_is_whole() {
        let Some(set) = super::SET else { return };
        assert!(!set.is_empty());
        for k in set {
            assert!(k.bundle.ends_with(".kext"), "{k:?}");
            let wifi = k.bundle.to_ascii_lowercase().contains("wlan");
            assert_eq!(wifi, k.drives_wifi() || k.has_awdl(), "{}", k.bundle);
            assert!(
                k.executable.is_none() || k.executable_bytes().is_some(),
                "{}: its executable is not in the bundle",
                k.bundle
            );
            assert!(
                k.files.iter().any(|(p, _)| *p == "Contents/Info.plist"),
                "{}",
                k.bundle
            );
        }
    }

    /// No macOS is given two of the set's Wi-Fi kexts, which are one source built for each of
    /// macOS 26 and 15 to 11 (guest/wlan): two would match the one device. The exceptions are
    /// [`AWDL_KEXTS`], whose place [`an_awdl_driver_comes_right_before_the_plain_one`] holds.
    #[test]
    fn a_release_is_given_one_wifi_kext_at_most() {
        let Some(set) = super::SET else { return };
        let numbers =
            |v: &str| -> Vec<u32> { v.split('.').map(|n| n.parse().expect("X.Y.Z")).collect() };
        for release in [
            "20.5.0", "20.6.0", "21.6.0", "22.6.0", "23.6.0", "24.6.0", "25.6.0",
        ] {
            let darwin = numbers(release);
            let given: Vec<&str> = set
                .iter()
                .filter(|k| k.bundle.starts_with("ReimsWlan") && !k.has_awdl())
                .filter(|k| k.min_kernel.is_none_or(|v| numbers(v) <= darwin))
                .filter(|k| k.max_kernel.is_none_or(|v| darwin <= numbers(v)))
                .map(|k| k.bundle)
                .collect();
            let most = usize::from(darwin >= numbers("20.6.0"));
            assert!(given.len() <= most, "Darwin {release}: {given:?}");
        }
    }

    /// A driver with AWDL, in a set that has it, comes after Graft and right before the plain one
    /// for the same macOS, with the same bounds: both match the card, and Graft takes them in this
    /// order.
    #[test]
    fn an_awdl_driver_comes_right_before_the_plain_one() {
        let at = |set: &[Kext], bundle| set.iter().position(|k| k.bundle == bundle);
        for (awdl, plain) in AWDL_KEXTS.into_iter().zip(WIFI_KEXTS) {
            assert!(at(SET, awdl).is_some());
            for set in [SET, super::SET.unwrap_or_default()] {
                let Some(place) = at(set, awdl) else {
                    continue;
                };
                let (awdl, next) = (&set[place], &set[place + 1]);
                assert_eq!(next.bundle, plain);
                assert_eq!(
                    (awdl.min_kernel, awdl.max_kernel),
                    (next.min_kernel, next.max_kernel)
                );
                assert!(at(set, "Graft.kext").is_none_or(|graft| graft < place));
            }
        }
    }

    /// The ROM embedded is the one committed, which firmware/prebuilt/ReimsGraphics.toml
    /// records, and the record's sources are the tree's: a change to what the ROM is built
    /// from without `make -C firmware prebuilt` fails here (firmware/prebuilt.sh --check).
    #[test]
    fn the_prebuilt_rom_is_built_from_the_trees_sources() {
        // Read at run time, as install.rs's tests read it, so the test is the same binary in
        // every worktree.
        let dir = std::env::var_os("CARGO_MANIFEST_DIR")
            .expect("CARGO_MANIFEST_DIR: run the tests with cargo");
        let firmware = Path::new(&dir).join("../../firmware");
        assert_eq!(
            std::fs::read(firmware.join("prebuilt/ReimsGraphics.rom")).unwrap(),
            GRAPHICS_ROM
        );
        let out = std::process::Command::new("sh")
            .arg(firmware.join("prebuilt.sh"))
            .arg("--check")
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    /// The ROM's record takes of the wire header what the ROM uses alone: a new op, a changed one
    /// or another comment needs no new ROM, while a value, a struct or a name the ROM's sources
    /// use fails the check once it changes.
    #[test]
    fn the_roms_record_takes_what_the_rom_uses_of_the_wire_header() {
        const WIRE: &str = "crates/reims-vgpu-graphics/include/reims_graphics_wire.h";
        let env = crate::testenv::Env::new("rom-record");
        let dir = std::env::var_os("CARGO_MANIFEST_DIR")
            .expect("CARGO_MANIFEST_DIR: run the tests with cargo");
        let tree = Path::new(&dir).join("../..");
        let copy = |file: &str| {
            let to = env.root.join(file);
            std::fs::create_dir_all(to.parent().unwrap()).unwrap();
            std::fs::copy(tree.join(file), to).unwrap();
        };
        copy(WIRE);
        copy("firmware/prebuilt.sh");
        copy("firmware/prebuilt/ReimsGraphics.rom");
        copy("firmware/prebuilt/ReimsGraphics.toml");
        copy("firmware/Makefile");
        for source in std::fs::read_dir(tree.join("firmware/src")).unwrap() {
            let name = source.unwrap().file_name().into_string().unwrap();
            copy(&format!("firmware/src/{name}"));
        }
        let header = std::fs::read_to_string(tree.join(WIRE)).unwrap();
        let line = |start: &str| {
            let mut found = header.lines().filter(|l| l.starts_with(start));
            let line = found.next().unwrap_or_else(|| panic!("no {start}"));
            assert_eq!(found.next(), None, "{start}");
            line.to_owned()
        };
        // What the check says of the tree with `from`, which is there once, made `to`.
        let check = |from: &str, to: &str| {
            assert_eq!(header.matches(from).count(), 1, "{from}");
            std::fs::write(env.root.join(WIRE), header.replacen(from, to, 1)).unwrap();
            let out = std::process::Command::new("sh")
                .arg(env.root.join("firmware/prebuilt.sh"))
                .arg("--check")
                .output()
                .unwrap();
            let said = String::from_utf8_lossy(&out.stderr).into_owned();
            assert_eq!(out.status.success(), said.is_empty(), "{said}");
            said
        };
        let include = "#include <stdint.h>\n";
        let other = line("#define RGFX_ICB_OP_DRAW ");
        let other_struct = "} RgfxIcbDraw;";
        for (from, to) in [
            (include, include.to_owned()),
            (
                include,
                format!("{include}// RGFX_VERSION /* told */ of\n/* here\n#define A 1 */\n"),
            ),
            (include, format!("{include}#define RGFX_A_NEW_OP 9\n")),
            (
                include,
                format!("{include}typedef struct {{\n  uint32_t a;\n}} RgfxNew;\n"),
            ),
            (other.as_str(), format!("{other}0")),
            (other_struct, format!("  uint64_t more;\n{other_struct}")),
        ] {
            assert_eq!(check(from, &to), "", "{to}");
        }
        let version = line("#define RGFX_VERSION ");
        let message = "} RgfxMsgHeader;";
        for (from, to) in [
            (version.as_str(), format!("{version}0")),
            (version.as_str(), String::new()),
            (message, format!("  uint64_t more;\n{message}")),
            // A name the ROM's sources have for something else, and what is no definition.
            (include, format!("{include}#define EFI_SUCCESS 1\n")),
            (include, format!("{include}#pragma pack(1)\n")),
        ] {
            let said = check(from, &to);
            assert!(
                said.contains(&format!("what the ROM uses of {WIRE} changed")),
                "{to}: {said}"
            );
        }
    }
}
