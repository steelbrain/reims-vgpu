//! An x86-64 VM's OpenCore image: the Mac it presents, and making the VM a new one.
//!
//! reims-util makes a VM's image when the VM is made (reims_util.rs). A VM on reims-vgpu's own
//! GPU device needs the guest's kexts this reims-ctl carries ([`crate::prebuilt`]), which an
//! image of the user's own may lack ([`missing_guest_kexts`]), and one an older reims-ctl made
//! holds other builds of, or an older set of, until the VM's next start makes it again
//! ([`older_guest_kexts`]). [`renew`] replaces a VM's image with one the
//! installed reims-util makes for the VM's graphics, presenting the same Mac, so macOS sees no
//! new machine. reims-ctl keeps no copy of that identity: it is read from the old image's
//! config.plist. A start's renewal, and a change of graphics's ([`renew_keeping`]), keep a raw
//! image of the user's own that already loads the guest's kexts, in their order, replacing only
//! their files on its FAT32 volume, so the kexts, drivers and patches of its own stay. An image
//! they make new instead, raw or qcow2, is kept: one in the VM's directory there as
//! [`OLD_IMAGE`] or [`OLD_QCOW2`], and one elsewhere where it is; a file at that name that is not
//! the image kept there stops the renewal ([`KeepsImage`]).
//!
//! The kexts that drive the Wi-Fi card, each on macOS releases of its own, are only for a VM with
//! wireless on ([`Kext::is_for`]): the next start after it is turned on makes the image again with
//! them, and turning it off leaves the image as it is, as they do nothing without the card. So are
//! those with AWDL, [`AWDL_KEXTS`](prebuilt::AWDL_KEXTS), for a VM with AirDrop
//! ([`crate::airdrop`]), which are the plain drivers on a card without it.
//!
//! An image is read as reims-util writes it: qcow2 (or raw), a GPT, and a FAT32 EFI system
//! partition holding EFI/OC/config.plist.

use crate::os::FileExt;
use crate::prebuilt::{Kext, WifiDrivers};
use crate::vm::{Graphics, ImageFormat, Vm};
use crate::{paths, prebuilt, reims_util, runtime};
use anyhow::{Context, Result, bail, ensure};
use reims_apfs::gpt;
use reims_apfs::ondisk::part;
use reims_restore::sys::{steps, synced};
use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, SystemTime};

mod nvram;
mod sip;
pub use nvram::Named;
pub use sip::Sip;

/// The kexts of reims-vgpu's own that images held before today's set, by bundle name: only
/// reims-util put them in one, so an image that lists any is one an older reims-ctl made. Lilu,
/// which they loaded through, is not among them: an image of the user's own may load it for kexts
/// of its own.
const OWN_LEGACY_KEXTS: [&str; 11] = [
    // Before Graft (11-08), beside ReimsGraphics and RgfxGate.
    "ReimsGraphicsLoader.kext",
    "RgfxIOGraphicsFamilyBridge.kext",
    "RgfxAppleGraphicsDeviceControlBridge.kext",
    // For apple-gfx, Apple's paravirtualized GPU, which reims-vgpu had until 11-07: in every
    // image from 10-13.
    "ReimsVgpu.kext",
    // For apple-gfx too, from 10-17 to 11-05: Apple's arm64 GPU driver ported to x86-64.
    "AppleParavirtGPULoader.kext",
    "IOGPUFamilyBridge.kext",
    "IOGraphicsFamilyBridge.kext",
    "AppleGraphicsDeviceControlBridge.kext",
    "AppleParavirtIOSurface.kext",
    "AppleParavirtGPUIOGPUFamily.kext",
    "APVDisplayPort.kext",
];

/// Apple's NVRAM GUID: the section of NVRAM > Add and Delete whose variables are the Mac's,
/// prev-lang:kbd among them (the installer's language).
const APPLE_NVRAM: &str = "7C436110-AB2A-4BBB-A880-FE41995C9F82";

/// The Mac an OpenCore image presents: its config.plist's PlatformInfo > Generic, which
/// reims-util takes as `--model`, `--serial`, `--mlb`, `--uuid` and `--rom`.
#[derive(Clone, Debug, PartialEq)]
pub struct Identity {
    pub model: String,
    pub serial: String,
    pub mlb: String,
    pub uuid: String,
    /// Six bytes, as 12 hex digits.
    pub rom: String,
}

/// An OpenCore image's config.plist.
pub struct Config(plist::Dictionary);

impl Config {
    pub fn read(path: &Path, format: ImageFormat) -> Result<Config> {
        let bytes = read_file(path, format, "EFI/OC/config.plist")?
            .context("its EFI system partition has no EFI/OC/config.plist")?;
        Config::parse(&bytes)
    }

    pub(crate) fn parse(bytes: &[u8]) -> Result<Config> {
        match plist::Value::from_reader(std::io::Cursor::new(bytes)).context("read config.plist")? {
            plist::Value::Dictionary(d) => Ok(Config(d)),
            _ => bail!("config.plist holds no dictionary"),
        }
    }

    /// The dictionary at `path`, key by key; None where a key is absent or holds no dictionary.
    fn dict(&self, path: &[&str]) -> Option<&plist::Dictionary> {
        path.iter()
            .try_fold(&self.0, |d, key| d.get(key)?.as_dictionary())
    }

    fn generic(&self) -> Option<&plist::Dictionary> {
        self.dict(&["PlatformInfo", "Generic"])
    }

    /// The text at `key` of PlatformInfo > Generic, whatever else the identity lacks.
    pub fn generic_text(&self, key: &str) -> Option<&str> {
        self.generic()?.get(key)?.as_string()
    }

    /// PlatformInfo > Generic's ROM in hex, of any length.
    pub fn rom_hex(&self) -> Option<String> {
        let rom = self.generic()?.get("ROM")?.as_data()?;
        Some(rom.iter().map(|b| format!("{b:02X}")).collect())
    }

    pub fn identity(&self) -> Result<Identity> {
        let generic = self
            .generic()
            .context("config.plist has no PlatformInfo > Generic")?;
        let text = |key: &str| {
            generic
                .get(key)
                .and_then(plist::Value::as_string)
                .filter(|s| !s.trim().is_empty())
                .map(String::from)
                .with_context(|| format!("config.plist's PlatformInfo > Generic has no {key}"))
        };
        let rom = generic
            .get("ROM")
            .and_then(plist::Value::as_data)
            .filter(|d| d.len() == 6)
            .context("config.plist's PlatformInfo > Generic has no six-byte ROM")?;
        Ok(Identity {
            model: text("SystemProductName")?,
            serial: text("SystemSerialNumber")?,
            mlb: text("MLB")?,
            uuid: text("SystemUUID")?,
            rom: rom.iter().map(|b| format!("{b:02X}")).collect(),
        })
    }

    fn kext_entries(&self) -> impl Iterator<Item = &plist::Dictionary> {
        self.dict(&["Kernel"])
            .and_then(|k| k.get("Add"))
            .and_then(plist::Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(plist::Value::as_dictionary)
    }

    /// Every bundle listed in Kernel > Add, including disabled entries.
    pub fn configured_kexts(&self) -> Vec<&str> {
        self.kext_entries()
            .filter_map(|e| e.get("BundlePath").and_then(plist::Value::as_string))
            .collect()
    }

    /// The enabled entry of Kernel > Add that names `bundle`: the first, which OpenCore loads it
    /// by.
    fn kext_entry(&self, bundle: &str) -> Option<&plist::Dictionary> {
        self.kext_entries().find(|e| {
            e.get("Enabled").and_then(plist::Value::as_boolean) == Some(true)
                && e.get("BundlePath")
                    .and_then(plist::Value::as_string)
                    .is_some_and(|b| b.eq_ignore_ascii_case(bundle))
        })
    }

    /// The kexts OpenCore loads, in its order: the bundle each enabled entry of Kernel > Add
    /// names (its BundlePath, under EFI/OC/Kexts).
    pub fn loaded_kexts(&self) -> Vec<&str> {
        self.kext_entries()
            .filter(|e| e.get("Enabled").and_then(plist::Value::as_boolean) == Some(true))
            .filter_map(|e| e.get("BundlePath").and_then(plist::Value::as_string))
            .collect()
    }

    /// Whether OpenCore shows its boot picker at each start: Misc > Boot > ShowPicker. Hidden,
    /// it boots the default entry, macOS's startup disk.
    pub fn shows_picker(&self) -> bool {
        self.dict(&["Misc", "Boot"])
            .and_then(|b| b.get("ShowPicker"))
            .and_then(plist::Value::as_boolean)
            == Some(true)
    }

    /// The installer's language the image sets, as NVRAM's prev-lang:kbd holds it (`en-US:0`,
    /// `zh-Hans:252`), which starts the installer in that language rather than asking; None
    /// where the image sets none, or sets an empty value, so the installer asks.
    pub fn prev_lang(&self) -> Option<String> {
        let vars = self.dict(&["NVRAM", "Add", APPLE_NVRAM])?;
        let data = vars.get("prev-lang:kbd")?.as_data()?;
        std::str::from_utf8(data)
            .ok()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
    }

    /// PlatformInfo > Generic > ProcessorType, Apple's processor type OpenCore writes into the
    /// guest's SMBIOS (processor.rs), 0 for OpenCore's own pick; None where the key is absent.
    pub fn processor_type(&self) -> Option<u64> {
        self.generic()?.get("ProcessorType")?.as_unsigned_integer()
    }
}

/// The config.plist `bytes` with PlatformInfo > Generic > ProcessorType `value`, of the same
/// length, so a write of it changes no cluster of the volume's but its own: the integer's digits
/// replaced, and the whitespace before and after its element shortened or lengthened by as many
/// characters as they add or take away, which a property list's reader ignores. It is read back
/// whole and must hold what `bytes` holds with that one value changed.
fn with_processor_type(bytes: &[u8], value: u16) -> Result<Vec<u8>> {
    let find = |from: usize, what: &[u8]| {
        bytes[from..]
            .windows(what.len())
            .position(|w| w == what)
            .map(|i| from + i)
    };
    let is_space = |b: &u8| b.is_ascii_whitespace();
    let absent =
        || anyhow::anyhow!("its config.plist has no PlatformInfo > Generic > ProcessorType");
    let platform = find(0, b"<key>PlatformInfo</key>").ok_or_else(absent)?;
    let generic = find(platform, b"<key>Generic</key>").ok_or_else(absent)?;
    let end = find(generic, b"</dict>").ok_or_else(absent)?;
    let key = find(generic, b"<key>ProcessorType</key>")
        .filter(|&k| k < end)
        .ok_or_else(absent)?;
    let after_key = key + b"<key>ProcessorType</key>".len();
    let open = after_key
        + bytes[after_key..]
            .iter()
            .take_while(|b| is_space(b))
            .count();
    ensure!(
        bytes[open..].starts_with(b"<integer>"),
        "its config.plist's ProcessorType is not an integer"
    );
    let digits = open + b"<integer>".len();
    let close =
        find(digits, b"</integer>").context("its config.plist's ProcessorType is cut short")?;
    let after = close + b"</integer>".len();
    let next = after + bytes[after..].iter().take_while(|b| is_space(b)).count();
    let number = value.to_string();
    let (mut before_ws, mut after_ws) = (&bytes[after_key..open], &bytes[after..next]);
    let longer = number.len() as isize - (close - digits) as isize;
    let mut pad = Vec::new();
    if longer > 0 {
        let n = longer as usize;
        ensure!(
            before_ws.len() + after_ws.len() >= n,
            "its config.plist's ProcessorType has too little room around it"
        );
        let from_before = n.min(before_ws.len());
        before_ws = &before_ws[from_before..];
        after_ws = &after_ws[n - from_before..];
    } else {
        pad = vec![b' '; longer.unsigned_abs()];
    }
    let mut out = Vec::with_capacity(bytes.len());
    out.extend_from_slice(&bytes[..after_key]);
    out.extend_from_slice(&pad);
    out.extend_from_slice(before_ws);
    out.extend_from_slice(b"<integer>");
    out.extend_from_slice(number.as_bytes());
    out.extend_from_slice(b"</integer>");
    out.extend_from_slice(after_ws);
    out.extend_from_slice(&bytes[next..]);
    ensure!(
        out.len() == bytes.len(),
        "the new config.plist is of another length"
    );
    let mut wanted = Config::parse(bytes)?;
    if let Some(g) = wanted
        .0
        .get_mut("PlatformInfo")
        .and_then(plist::Value::as_dictionary_mut)
        .and_then(|p| p.get_mut("Generic"))
        .and_then(plist::Value::as_dictionary_mut)
    {
        g.insert("ProcessorType".into(), plist::Value::Integer(value.into()));
    }
    ensure!(
        Config::parse(&out)?.0 == wanted.0,
        "the new config.plist does not read as the old one with ProcessorType {value}"
    );
    Ok(out)
}

/// What [`match_processor_type`] did.
#[derive(Clone, Debug, PartialEq)]
pub enum ProcessorTypeChange {
    /// The image already had the value, or has no ProcessorType to change, or is not OpenCore's.
    Kept,
    /// It had another, and now has this one.
    Written { from: u64, to: u16 },
}

/// Gives a stopped x86-64 VM's OpenCore image PlatformInfo > Generic > ProcessorType `value`
/// where it has another (processor.rs), so the guest's About This Mac names the processor as
/// `value` does from its next boot; refused while the VM runs, or another VM runs or is suspended
/// on the same image. The value goes into a copy of the image beside it, `<image>.part`, which is
/// read back and then renamed over the image, so a write stopped at any point leaves the image as
/// it was, byte for byte, or the whole new one at the VM's path, and either boots. Only
/// config.plist's own clusters change, its length kept ([`with_processor_type`]): the image's other
/// files, its volume's tables and the qcow2's are the same. A read-only image's copy is made
/// writable, as a merge's is, and so the VM's image is writable from then on.
pub fn match_processor_type(vm: &Vm, value: u16) -> Result<ProcessorTypeChange> {
    let Some(q) = vm.config.q35.as_ref() else {
        return Ok(ProcessorTypeChange::Kept);
    };
    let image = vm.path(&q.opencore);
    let format = q.opencore_format;
    let Some(from) = Config::read(&image, format)?.processor_type() else {
        return Ok(ProcessorTypeChange::Kept);
    };
    if from == u64::from(value) {
        return Ok(ProcessorTypeChange::Kept);
    }
    rewrite_config(
        vm,
        |config| with_processor_type(config, value).map(Some),
        |config| {
            ensure!(
                config.processor_type() == Some(u64::from(value)),
                "the copy does not read back with ProcessorType {value}"
            );
            Ok(())
        },
    )?;
    Ok(ProcessorTypeChange::Written { from, to: value })
}

/// Writes `edit`'s config.plist, made of the one there, into the OpenCore image of the x86-64 VM
/// `vm`, as [`match_processor_type`] says, and whether it did: `edit` gives None for one to be left
/// as it is. The copy must read back as `check` wants. One of the same length is written into the
/// file's own clusters ([`Fat32::overwrite`]), another as a merge replaces a file
/// ([`Fat32::replace`]).
fn rewrite_config(
    vm: &Vm,
    edit: impl Fn(&[u8]) -> Result<Option<Vec<u8>>>,
    check: impl Fn(&Config) -> Result<()>,
) -> Result<bool> {
    let q = vm.config.q35.as_ref().context("no [q35] settings")?;
    let name = vm.name();
    let image = vm.path(&q.opencore);
    let format = q.opencore_format;
    let _held = crate::hold::of(vm, "writing its OpenCore image")?;
    if runtime::running(vm) {
        bail!("{name} is running: stop it first");
    }
    runtime::refuse_running_image(vm)?;
    runtime::refuse_suspended_image(vm)?;
    let config = read_file(&image, format, CONFIG_PLIST)?
        .context("its EFI system partition has no EFI/OC/config.plist")?;
    let Some(edited) = edit(&config)? else {
        return Ok(false);
    };
    let mut part = image.clone().into_os_string();
    part.push(".part");
    let part = PathBuf::from(part);
    let written = (|| -> Result<()> {
        // One a write stopped part way left may be read-only, which no copy writes over.
        let _ = steps::remove_file(&part);
        steps::copy(&image, &part).with_context(|| format!("copy {}", image.display()))?;
        // A copy of a read-only image is read-only too.
        crate::os::make_writable(&part)
            .with_context(|| format!("make {} writable", part.display()))?;
        let disk = Disk::open_rw(&part, format)?;
        let volume = Fat32::open(&disk, esp(&disk)?)?;
        if edited.len() == config.len() {
            volume.overwrite(CONFIG_PLIST, &edited)?;
        } else {
            volume.replace(CONFIG_PLIST, &edited)?;
        }
        disk.sync()?;
        check(&Config::read(&part, format)?)?;
        #[cfg(test)]
        tests::STOP_BEFORE_RENAME.with(|s| {
            if s.get() {
                bail!("stopped before the rename");
            }
            Ok(())
        })?;
        rename_over(&part, &image).with_context(|| format!("replace {}", image.display()))
    })();
    if let Err(e) = written {
        let _ = steps::remove_file(&part);
        return Err(e);
    }
    KEPT.lock()
        .unwrap_or_else(PoisonError::into_inner)
        .remove(&image);
    Ok(true)
}

/// Where config.plist has the time, in microseconds, that OpenCore gives macOS to TRIM a volume's
/// free space as it mounts it at a start.
const START_TRIM: [&str; 3] = ["Kernel", "Quirks", "SetApfsTrimTimeout"];

/// The config.plist `bytes` with macOS's own time to TRIM its free space at a start (-1) in place
/// of none (0), as reims-util's images have it; None for one with another value, which its user
/// chose, or without the key. It keeps its length where the whitespace between its tags gives the
/// room ([`nvram::fit`]).
fn with_start_trim(bytes: &[u8]) -> Result<Option<Vec<u8>>> {
    let mut wanted = Config::parse(bytes)?;
    let [kernel, quirks, key] = START_TRIM;
    let Some(value) = (wanted.0.get_mut(kernel))
        .and_then(plist::Value::as_dictionary_mut)
        .and_then(|k| k.get_mut(quirks))
        .and_then(plist::Value::as_dictionary_mut)
        .and_then(|q| q.get_mut(key))
        .filter(|v| v.as_signed_integer() == Some(0))
    else {
        return Ok(None);
    };
    *value = plist::Value::Integer((-1).into());
    let old = std::str::from_utf8(bytes).context("its config.plist is not UTF-8 text")?;
    let at = nvram::value(old, &START_TRIM)?.context("its config.plist has no such quirk")?;
    let mut text = old.to_string();
    text.replace_range(at.all, "<integer>-1</integer>");
    let text = nvram::fit(text, old.len()).into_bytes();
    ensure!(
        Config::parse(&text)?.0 == wanted.0,
        "the new config.plist does not read as the old one but for {key}"
    );
    Ok(Some(text))
}

/// Has a stopped x86-64 VM's macOS TRIM its volumes' free space at each start, where its OpenCore
/// image has it TRIM none, and whether that changed the image; written and refused as
/// [`match_processor_type`] says. What macOS freed while its disk's TRIMs reached no host, under a
/// reims-ctl that dropped them, then goes back to the host: macOS TRIMs a range once as it frees
/// it, and the image can't tell that range from one in use.
pub fn trim_at_start(vm: &Vm) -> Result<bool> {
    let Some(q) = vm.config.q35.as_ref() else {
        return Ok(false);
    };
    // Most starts end here: the copy of the image is made only for a change.
    let now = read_file(&vm.path(&q.opencore), q.opencore_format, CONFIG_PLIST)?;
    let Some(wanted) = now.map(|c| with_start_trim(&c)).transpose()?.flatten() else {
        return Ok(false);
    };
    let wanted = Config::parse(&wanted)?;
    rewrite_config(vm, with_start_trim, |config| {
        ensure!(
            config.0 == wanted.0,
            "the copy does not read back with macOS's own time for its TRIMs"
        );
        Ok(())
    })
}

/// Has a stopped x86-64 VM's OpenCore image name the VM's Bluetooth adapter to macOS as `named`
/// says, or no longer (nvram.rs), and whether that changed it; written and refused as
/// [`match_processor_type`] says.
pub fn match_bluetooth(vm: &Vm, named: Named) -> Result<bool> {
    let Some(q) = vm.config.q35.as_ref() else {
        return Ok(false);
    };
    let edit = |config: &[u8]| nvram::with_bluetooth(config, named);
    let now = match read_file(&vm.path(&q.opencore), q.opencore_format, CONFIG_PLIST) {
        Ok(Some(now)) => now,
        // An image without a config.plist is not OpenCore's; and one that does not read has none of
        // these names that this could take out.
        Ok(None) => return Ok(false),
        Err(_) if named == Named::Nothing => return Ok(false),
        Err(e) => return Err(e),
    };
    let Some(wanted) = edit(&now)? else {
        return Ok(false);
    };
    let wanted = Config::parse(&wanted)?;
    rewrite_config(vm, edit, |config| {
        ensure!(
            config.0 == wanted.0,
            "the copy does not read back with the Bluetooth adapter's names"
        );
        Ok(())
    })
}

/// Whether a VM's OpenCore image has macOS use its Bluetooth adapter's advertising sets
/// ([`Named::AdapterWithSets`]), whoever wrote the argument there; not for one that does not read.
pub fn uses_bluetooth_sets(vm: &Vm) -> bool {
    (vm.config.q35.as_ref())
        .and_then(|q| Config::read(&vm.path(&q.opencore), q.opencore_format).ok())
        .is_some_and(|config| nvram::uses_sets(&config.0))
}

/// The drivers of the Wi-Fi card that a VM's OpenCore image has OpenCore load, by the names this
/// reims-ctl has for them; None for an image it can't read, or a VM with no OpenCore.
pub fn wifi_drivers(vm: &Vm) -> Option<Vec<&'static str>> {
    let q = vm.config.q35.as_ref()?;
    let config = Config::read(&vm.path(&q.opencore), q.opencore_format).ok()?;
    let loaded = config.loaded_kexts();
    let all = prebuilt::AWDL_KEXTS.into_iter().chain(prebuilt::WIFI_KEXTS);
    Some(
        all.filter(|own| loaded.iter().any(|b| b.eq_ignore_ascii_case(own)))
            .collect(),
    )
}

/// Whether a VM's OpenCore image shows its boot picker; `None` for an image reims-ctl cannot
/// read, or a VM with no OpenCore.
pub fn shows_picker(vm: &Vm) -> Option<bool> {
    let q = vm.config.q35.as_ref()?;
    Config::read(&vm.path(&q.opencore), q.opencore_format)
        .ok()
        .map(|c| c.shows_picker())
}

/// What a VM's OpenCore image makes of System Integrity Protection where it is not on
/// ([`Sip::changed`]), or an arm64 VM's settings, where it is off ([`crate::vm::Vmapple::sip_off`]);
/// None too for an image reims-ctl cannot read.
pub fn sip_changed(vm: &Vm) -> Option<String> {
    if let Some(a) = &vm.config.vmapple {
        return a.sip_off.then(|| "off".into());
    }
    let q = vm.config.q35.as_ref()?;
    let config = Config::read(&vm.path(&q.opencore), q.opencore_format).ok()?;
    config.sip().changed()
}

/// How an image holds the guest's kexts for reims-vgpu's own device.
#[derive(Clone, Debug, PartialEq)]
enum GuestKexts {
    /// Each, in the set's order, with the executable reims-ctl carries.
    Held,
    /// Not these, which it does not load, and it lists none of reims-vgpu's own kexts, of this
    /// set or of an older one ([`OWN_LEGACY_KEXTS`]): an image of the user's own may be so, whose
    /// other contents a new image would not carry over.
    Lacks(Vec<&'static str>),
    /// Not these, which it does not load, but it lists others of reims-vgpu's own kexts, of this
    /// set or of an older one, which only reims-util put in an image: an image an older reims-util
    /// made with an older set, as one made before 11-08 lacks Graft.
    Older(Vec<&'static str>),
    /// Each, but these are other builds than reims-ctl's, or out of the set's order.
    Other(Vec<&'static str>),
}

/// How an image whose OpenCore loads `loaded`, in its order, and lists `listed` (Kernel > Add's
/// bundles, disabled ones too), holds `set`; `same` tells whether it holds a kext's executable as
/// reims-ctl carries it, which is asked where the kext has one.
fn guest_kexts(
    set: &[&'static Kext],
    loaded: &[&str],
    listed: &[&str],
    same: &mut dyn FnMut(&Kext) -> bool,
) -> GuestKexts {
    let at = |k: &Kext| loaded.iter().position(|b| b.eq_ignore_ascii_case(k.bundle));
    let lacks: Vec<_> = set
        .iter()
        .filter(|k| at(k).is_none())
        .map(|k| k.bundle)
        .collect();
    if !lacks.is_empty() {
        let own = set
            .iter()
            .map(|k| k.bundle)
            .chain(OWN_LEGACY_KEXTS)
            .any(|own| listed.iter().any(|b| b.eq_ignore_ascii_case(own)));
        return if own {
            GuestKexts::Older(lacks)
        } else {
            GuestKexts::Lacks(lacks)
        };
    }
    let mut last = None;
    let other: Vec<_> = set
        .iter()
        .filter(|&&k| {
            let i = at(k);
            let in_order = last < i;
            last = i;
            let other_build = k.executable.is_some() && !same(k);
            !in_order || other_build
        })
        .map(|k| k.bundle)
        .collect();
    if other.is_empty() {
        GuestKexts::Held
    } else {
        GuestKexts::Other(other)
    }
}

/// How an image holds the guest's kexts this reims-ctl carries, by the VM it is for
/// ([`Kext::is_for`]): a VM's wireless can be turned on and off with the image as it was.
#[derive(Clone, Debug, PartialEq)]
struct ImageKexts {
    /// Those of a VM without wireless. The Wi-Fi card's drivers, where the image has them, are not
    /// looked at: they do nothing in a guest without the card.
    wired: GuestKexts,
    /// Those of a VM with wireless on: the whole set, but the driver with AWDL only where the image
    /// loads it, as it then takes the card, whether or not the VM has AirDrop.
    wireless: GuestKexts,
    /// Those of a VM with AirDrop: the whole set.
    airdrop: GuestKexts,
}

impl ImageKexts {
    /// How the image holds those `vm` is to have, but for the driver AirDrop adds
    /// ([`OlderKexts::NoAwdl`]).
    fn of(&self, vm: &Vm) -> &GuestKexts {
        if vm.config.wireless {
            &self.wireless
        } else {
            &self.wired
        }
    }
}

/// How a VM's OpenCore image holds the guest's kexts this reims-ctl carries; None where the
/// image cannot be read, an error where reims-ctl carries no set. What a read of the image finds
/// is kept while its file stays as it was ([`KEPT`]): the interface's VM pane asks at each draw,
/// a few times a second, and a read reads the image's config.plist and the kexts' executables,
/// megabytes.
fn image_guest_kexts(vm: &Vm) -> Option<Result<ImageKexts>> {
    let q = vm.config.q35.as_ref()?;
    let image = vm.path(&q.opencore);
    let format = q.opencore_format;
    let now = SystemTime::now();
    let stamp = Stamp::of(&image);
    {
        let mut kept = KEPT.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(k) = kept.get(&image)
            && Some(k.stamp) == stamp
            && k.format == format
        {
            return Some(Ok(k.kexts.clone()));
        }
        kept.remove(&image);
    }
    let read = guest_kexts_in(&image, format, prebuilt::set);
    if let (Some(Ok(kexts)), Some(stamp)) = (&read, stamp)
        && stamp.settled(now)
    {
        let kexts = kexts.clone();
        let mut kept = KEPT.lock().unwrap_or_else(PoisonError::into_inner);
        kept.insert(
            image,
            Kept {
                format,
                stamp,
                kexts,
            },
        );
    }
    read
}

/// What a read of an image found of the guest's kexts, and its file as the read found it.
struct Kept {
    format: ImageFormat,
    stamp: Stamp,
    kexts: ImageKexts,
}

/// What reads of images found, by the image's path ([`image_guest_kexts`]). A read's answer is
/// kept only where its file was last written more than [`SETTLED`] before the read began, and
/// given again only while the file has the stamp it had then ([`Stamp`]): a write after the read
/// gives the file a later time of last write. Any other stamp drops the answer. A new image
/// reims-ctl makes ([`renew`]) drops its path's answer whatever its stamp.
static KEPT: Mutex<BTreeMap<PathBuf, Kept>> = Mutex::new(BTreeMap::new());

/// How long before a read of an image its file must have been last written for the read's answer
/// to be kept ([`KEPT`]). FAT keeps a file's time of last write to two seconds, coarser than the
/// other file systems a host may keep a VM on, and a kernel may take that time from a clock some
/// milliseconds behind: a second more covers it, so a write after the read cannot leave the file
/// the time it had.
const SETTLED: Duration = Duration::from_secs(3);

/// An image's file as a read of it found it: its length, when it was last written, and when it
/// last changed ([`crate::os::changed`]: its inode's ctime on macOS and Linux, its change time on
/// Windows' NTFS), which a program that sets the file's time of last write back, as `cp -p` and
/// `rsync -t` do, moves to the present.
#[derive(Clone, Copy, PartialEq)]
struct Stamp {
    len: u64,
    modified: SystemTime,
    changed: Option<SystemTime>,
}

impl Stamp {
    fn of(path: &Path) -> Option<Stamp> {
        let m = steps::metadata(path).ok()?;
        Some(Stamp {
            len: m.len(),
            modified: m.modified().ok()?,
            changed: crate::os::changed(path, &m),
        })
    }

    /// Whether the file was last written more than [`SETTLED`] before `now`.
    fn settled(&self, now: SystemTime) -> bool {
        let since = now.duration_since(self.modified);
        since.is_ok_and(|d| d > SETTLED)
    }
}

/// How the image at `image` holds the guest's kexts `set` gives; None where the image cannot be
/// read, an error where `set` gives one. Each executable is compared whole, however large
/// ([`Fat32::holds`]), and once.
fn guest_kexts_in(
    image: &Path,
    format: ImageFormat,
    set: impl FnOnce() -> Result<&'static [Kext]>,
) -> Option<Result<ImageKexts>> {
    let disk = Disk::open(image, format).ok()?;
    let fat = Fat32::open(&disk, esp(&disk).ok()?).ok()?;
    let config = fat.read_file("EFI/OC/config.plist").ok()??;
    let config = Config::parse(&config).ok()?;
    let set = match set() {
        Ok(s) => s,
        Err(e) => return Some(Err(e)),
    };
    let mut compared = BTreeMap::new();
    let mut same = |k: &Kext| {
        *compared.entry(k.bundle).or_insert_with(|| {
            let (Some(exe), Some(carried)) = (k.executable, k.executable_bytes()) else {
                return false;
            };
            let file = format!("EFI/OC/Kexts/{}/{exe}", k.bundle);
            matches!(fat.holds(&file, carried), Ok(Some(true)))
        })
    };
    let (loaded, listed) = (config.loaded_kexts(), config.configured_kexts());
    let mut held = |drivers| {
        let set: Vec<_> = set.iter().filter(|k| k.is_for(drivers)).collect();
        guest_kexts(&set, &loaded, &listed, &mut same)
    };
    let awdl = |b: &&str| {
        let is = |awdl: &str| b.eq_ignore_ascii_case(awdl);
        prebuilt::AWDL_KEXTS.into_iter().any(is)
    };
    let airdrop = held(WifiDrivers::WithAwdl);
    let wireless = if loaded.iter().any(awdl) {
        airdrop.clone()
    } else {
        held(WifiDrivers::Plain)
    };
    Some(Ok(ImageKexts {
        wired: held(WifiDrivers::None),
        wireless,
        airdrop,
    }))
}

/// What to tell of a VM on reims-vgpu's own GPU device whose OpenCore image lacks the guest's
/// kexts this reims-ctl carries, with wireless on those of its Wi-Fi card among them, and lists none
/// of reims-vgpu's own, as an image of the user's own may, which no start makes again: a new image
/// would not carry over what else the user put in it, which is told too. None where it holds them, holds other builds of them, or lists reims-vgpu's own kexts of an
/// older set, as the image of a VM an older reims-ctl made does after an update, which the VM's
/// next start makes again with these ([`older_guest_kexts`]); None also where the VM is on
/// another device, or the image cannot be read.
pub fn missing_guest_kexts(vm: &Vm) -> Option<String> {
    if vm.config.graphics() != Graphics::ReimsVgpu {
        return None;
    }
    match image_guest_kexts(vm)?.map(|kexts| kexts.of(vm).clone()) {
        Err(e) => Some(format!("{e:#}")),
        Ok(GuestKexts::Held | GuestKexts::Other(_) | GuestKexts::Older(_)) => None,
        Ok(GuestKexts::Lacks(b)) => {
            let drives_wifi = |k: &&Kext| k.drives_wifi() && b.contains(&k.bundle);
            let wifi = prebuilt::set().is_ok_and(|set| set.iter().any(|k| drives_wifi(&k)));
            Some(format!(
                "Its OpenCore image lacks reims-vgpu's macOS drivers ({}), without which macOS has \
                 no driver for its GPU device{}. To make it a new image that has this reims-ctl's, \
                 presenting the same Mac, press U in reims-ctl or run reims-ctl update-opencore {}. \
                 The new one has nothing else that was changed in this one, and may replace its \
                 file: copy the image first to keep it.",
                b.join(", "),
                if wifi { " and its Wi-Fi card" } else { "" },
                vm.name()
            ))
        }
    }
}

/// Whether a VM on reims-vgpu's own GPU device has an OpenCore image that does not hold the
/// guest's kexts this reims-ctl carries as it carries them, lacking them or holding other builds,
/// or reims-ctl carries none; false where the image cannot be read.
pub fn guest_kexts_differ(vm: &Vm) -> bool {
    vm.config.graphics() == Graphics::ReimsVgpu
        && image_guest_kexts(vm)
            .is_some_and(|read| !matches!(read, Ok(kexts) if *kexts.of(vm) == GuestKexts::Held))
}

/// Whether a VM on reims-vgpu's own device has an OpenCore image that holds the guest's kexts this
/// reims-ctl carries, each in the set's order and of its build, the Wi-Fi card's drivers aside.
pub fn holds_guest_kexts(vm: &Vm) -> bool {
    vm.config.graphics() == Graphics::ReimsVgpu
        && matches!(image_guest_kexts(vm), Some(Ok(kexts)) if kexts.wired == GuestKexts::Held)
}

/// Whether `vm`'s OpenCore image holds the guest's kexts this reims-ctl carries
/// ([`holds_guest_kexts`]) once a start's [`crate::runtime::prepare`] has renewed it: yes where
/// it holds other builds of them or an older set ([`older_guest_kexts`]), which prepare replaces
/// with this reims-ctl's; no where the VM is on another device ([`holds_unused_guest_kexts`]); and
/// where neither, as it does now. A command printed before the start (`reims-ctl command`, whose
/// script readies the VM as a start does) is then the one the start runs.
pub fn holds_guest_kexts_once_prepared(vm: &Vm) -> bool {
    if older_guest_kexts(vm).is_some() {
        return true;
    }
    holds_guest_kexts(vm)
}

/// What a VM on reims-vgpu's own GPU device has in an OpenCore image an older reims-ctl made,
/// which a start makes again ([`crate::runtime::prepare`]) so the guest runs the kexts that came
/// with this reims-ctl: each of the guest's kexts, but other builds of some than this reims-ctl
/// carries, or out of the set's order ([`OlderKexts::Builds`]); or an older set of reims-vgpu's
/// own kexts, without some of this set's, as an image made before Graft (11-08) has
/// ([`OlderKexts::Set`]); or, for a VM with wireless on, all but the Wi-Fi card's drivers, as one
/// made while it was off has ([`OlderKexts::NoWifi`]), or, for one that has AirDrop, all but its
/// driver ([`OlderKexts::NoAwdl`]). None for any other image, or one that cannot be read: one that
/// has AirDrop's driver keeps it once the VM has no AirDrop, as that driver runs the card's Wi-Fi
/// without it too.
pub fn older_guest_kexts(vm: &Vm) -> Option<OlderKexts> {
    let has_airdrop =
        || crate::wireless::drivers(vm, crate::host::Host::current()) == WifiDrivers::WithAwdl;
    older_guest_kexts_with(vm, &has_airdrop)
}

/// [`older_guest_kexts`], where a start gives the VM AirDrop as `has_airdrop` says, which is asked
/// only where it matters.
fn older_guest_kexts_with(vm: &Vm, has_airdrop: &dyn Fn() -> bool) -> Option<OlderKexts> {
    if vm.config.graphics() != Graphics::ReimsVgpu {
        return None;
    }
    let kexts = image_guest_kexts(vm)?.ok()?;
    match kexts.of(vm).clone() {
        GuestKexts::Held if kexts.airdrop != GuestKexts::Held && has_airdrop() => {
            Some(OlderKexts::NoAwdl)
        }
        GuestKexts::Other(_) => Some(OlderKexts::Builds),
        GuestKexts::Older(lacks) if lacks_wifi_alone(&lacks) => Some(OlderKexts::NoWifi),
        GuestKexts::Older(lacks) => Some(OlderKexts::Set(lacks)),
        _ => None,
    }
}

/// Whether `lacks`, what an image has not of the set, is every driver of the Wi-Fi card, and no
/// other kext.
fn lacks_wifi_alone(lacks: &[&str]) -> bool {
    let set = prebuilt::set().unwrap_or_default();
    let wifi = set.iter().filter(|k| k.drives_wifi()).map(|k| k.bundle);
    !lacks.is_empty() && wifi.eq(lacks.iter().copied())
}

/// What to tell as wireless is turned on for a VM whose OpenCore image has no driver for its Wi-Fi
/// card, or none for AirDrop where it has that: that its next start replaces the image
/// ([`renew_keeping`]), and where the one it has, which may be one the user gave, is then. None
/// where the image has it, or no start would add it.
pub fn wifi_driver_note(vm: &Vm) -> Option<String> {
    let of = match older_guest_kexts(vm)? {
        OlderKexts::NoWifi => "of its Wi-Fi card",
        OlderKexts::NoAwdl => "for AirDrop",
        _ => return None,
    };
    Some(format!(
        "its next start makes it a new OpenCore image, which adds the driver {of}, \
         presenting the same Mac, and keeps the one it has as {}",
        paths::tilde(&kept_at(vm)?)
    ))
}

/// What an OpenCore image an older reims-ctl made holds of the guest's kexts
/// ([`older_guest_kexts`]).
#[derive(Clone, Debug, PartialEq)]
pub enum OlderKexts {
    /// Each, but other builds of some, or out of the set's order.
    Builds,
    /// An older set, without these of this one's.
    Set(Vec<&'static str>),
    /// Each but the drivers of the Wi-Fi card, which the VM has with wireless on.
    NoWifi,
    /// Each but the Wi-Fi card's driver with AWDL, which the VM has with AirDrop.
    NoAwdl,
}

/// Whether a VM's OpenCore image has OpenCore load any of reims-vgpu's own kexts, of this set or
/// of an older one ([`OWN_LEGACY_KEXTS`]); None where the image can't be read, or reims-ctl
/// carries no set.
fn loads_guest_kexts(vm: &Vm) -> Option<bool> {
    let q = vm.config.q35.as_ref()?;
    let config = Config::read(&vm.path(&q.opencore), q.opencore_format).ok()?;
    let loaded = config.loaded_kexts();
    let set = prebuilt::set().ok()?;
    Some(
        set.iter()
            .map(|k| k.bundle)
            .chain(OWN_LEGACY_KEXTS)
            .any(|own| loaded.iter().any(|b| b.eq_ignore_ascii_case(own))),
    )
}

/// Whether a VM on another device than reims-vgpu's own has an OpenCore image that loads the
/// guest's kexts for it, as one made for reims-vgpu does. On a macOS they load on, OpenCore loads
/// them with no device of theirs there (measured on apple-gfx with a macOS 26.7.2 guest:
/// ReimsGraphicsLoader and RgfxGate loaded), and RgfxGate installs its Metal bundle in
/// /Library/GPUBundles and sets AppleGVA's gvaForceAMDKE at each boot (guest/rgfxgate).
pub fn holds_unused_guest_kexts(vm: &Vm) -> bool {
    vm.config.graphics() != Graphics::ReimsVgpu && loads_guest_kexts(vm) == Some(true)
}

/// Whether a VM's OpenCore image is made for other graphics than the VM runs: on reims-vgpu,
/// lacking the guest's kexts or holding other builds ([`guest_kexts_differ`]); on another
/// device, loading them ([`holds_unused_guest_kexts`]).
pub fn made_for_other_graphics(vm: &Vm) -> bool {
    match vm.config.graphics() {
        Graphics::ReimsVgpu => guest_kexts_differ(vm),
        _ => holds_unused_guest_kexts(vm),
    }
}

/// Replaces a stopped VM's OpenCore image with one the installed reims-util makes, presenting
/// the same Mac, with its boot picker shown where `show_picker` says, or as the old image shows
/// it when `None`; refused while the VM runs, while another VM runs on the same image, and,
/// where the image is in the VM's directory, while another VM is suspended on it. The new image is
/// made beside the old one, which stays as it was if that fails: reims-util writes it through a
/// file of its own that it syncs and renames, and it is read back and then renamed over the old
/// one, so a renewal stopped at any point leaves the old image or the whole new one at the VM's
/// path, and either boots.
/// It holds the kexts for the VM's graphics ([`reims_util::kext_args`]): on reims-vgpu's own
/// device, the guest's that this reims-ctl carries, the Wi-Fi card's drivers among them where the VM
/// has wireless on. It keeps the installer's language the old image sets, where it sets one
/// ([`Config::prev_lang`]), and what it makes of System Integrity Protection ([`Config::sip`]), so a
/// renewal changes neither the image's Mac, nor its language, nor its protection. The VM
/// keeps its OVMF: its variables hold its boot entries. The image is set in the VM's settings as they are once it is made, which
/// `vm` becomes: others may be saved meanwhile. Returns what happened, and, where the old image
/// loaded reims-vgpu's kexts on other graphics, what they left in the guest
/// ([`crate::macos::gva_note`]).
/// This is what update-opencore and the interface's "Make a new OpenCore image" ask for: a new
/// image, whatever the old one holds. A start's renewal, and a change of graphics's, keep an
/// image a merge can take instead ([`renew_keeping`]).
pub fn renew(
    vm: &mut Vm,
    show_picker: Option<bool>,
    progress: &mut dyn FnMut(&str),
) -> Result<String> {
    renewal(vm, show_picker, None, false, progress)
}

/// [`renew`], with System Integrity Protection on or off as `sip` says, or as the old image has it
/// when `None`: what update-opencore's `--sip` asks for. macOS takes it from its next boot on, and
/// each later renewal keeps it.
///
/// An arm64 VM boots no OpenCore: `sip` alone is for it too, and goes into its settings, from which
/// each start makes its configuration bundle ([`crate::prebuilt::ambrosia_bundle`]), so the VM may
/// run meanwhile. Refused while it is suspended, as every change of its settings is.
pub fn renew_with_sip(
    vm: &mut Vm,
    show_picker: Option<bool>,
    sip: Option<bool>,
    progress: &mut dyn FnMut(&str),
) -> Result<String> {
    if vm.config.vmapple.is_none() {
        return renewal(vm, show_picker, sip, false, progress);
    }
    let name = vm.name();
    let (Some(on), None) = (sip, show_picker) else {
        bail!("{name} is an arm64 VM, which boots without OpenCore: only --sip is for it");
    };
    (*vm, _) = Vm::change(&vm.dir, |vm| {
        let settings = vm
            .config
            .vmapple
            .as_mut()
            .context("no [vmapple] settings")?;
        settings.sip_off = !on;
        Ok(())
    })?;
    let said = said_of_sip(sip, if on { &Sip::On } else { &Sip::Off });
    Ok(format!("{}: {}", vm.name(), said.trim_start_matches("; ")))
}

/// Renews a stopped VM's OpenCore image as a start does, where its image holds other builds of
/// the guest's kexts or an older set ([`older_guest_kexts`]), and as a change of graphics does:
/// an image of the user's own that a merge can take ([`mergeable_set`]), where `show_picker`
/// asks for no other boot selection than its own, keeps everything but the guest's kext files,
/// which are replaced ([`merge_guest_kexts`]); any other is made new, as [`renew`] makes it,
/// except that the old image, raw or qcow2, is never removed: one in the VM's directory stays
/// there under the name for its format, [`OLD_IMAGE`] or [`OLD_QCOW2`], and one elsewhere, or a
/// link's target, where it is ([`old_image`]). The line returned names where it is.
pub fn renew_keeping(
    vm: &mut Vm,
    show_picker: Option<bool>,
    progress: &mut dyn FnMut(&str),
) -> Result<String> {
    renewal(vm, show_picker, None, true, progress)
}

/// [`renew_with_sip`], or, where `keep` says, [`renew_keeping`], whose merge keeps the image's
/// config.plist, and so what it makes of System Integrity Protection.
fn renewal(
    vm: &mut Vm,
    show_picker: Option<bool>,
    sip: Option<bool>,
    keep: bool,
    progress: &mut dyn FnMut(&str),
) -> Result<String> {
    let _held = crate::hold::of(vm, "making its OpenCore image")?;
    let name = vm.name().to_string();
    if runtime::running(vm) {
        bail!("{name} is running: stop it first");
    }
    runtime::refuse_running_image(vm)?;
    crate::snapshot::refuse_waiting(vm)?;
    let q = vm
        .config
        .q35
        .clone()
        .context("only x86-64 VMs boot OpenCore")?;
    let old = vm.path(&q.opencore);
    // Only an image in the VM's directory is replaced: one elsewhere stays as it is, and a VM
    // suspended on it still comes back.
    if let (Some(e), Ok(dir)) = (entry(&old), steps::canonicalize(&vm.dir))
        && e.starts_with(dir)
    {
        runtime::refuse_suspended_image(vm)?;
    }
    let read = || format!("read the Mac {} presents", paths::tilde(&old));
    let config = Config::read(&old, q.opencore_format).with_context(read)?;
    let id = config.identity().with_context(read)?;
    let picker = show_picker.unwrap_or_else(|| config.shows_picker());
    let prev_lang = config.prev_lang().unwrap_or_default();
    let protection = match sip {
        Some(true) => Sip::On,
        Some(false) => Sip::Off,
        None => config.sip(),
    };
    // An image of the user's own that already loads reims-vgpu's kexts, with the support kexts,
    // drivers and patches it may hold: keep all of it, replacing only the guest's kext files,
    // where the boot selection asked for is the one its config.plist, which a merge keeps,
    // holds. A new image would not carry them over, and macOS would not boot.
    if keep
        && show_picker.is_none_or(|p| p == config.shows_picker())
        && let Some(set) = mergeable_set(vm, &config, &old)?
    {
        return merge_guest_kexts(vm, &old, &config, &set, &id, picker, progress);
    }
    let image = vm.dir.join("opencore.qcow2");
    let new = vm.dir.join("opencore.new.qcow2");
    // A failure removes what is at `new`: never the VM's own image.
    refuse_at(&name, &old, &new)?;
    // A start's or a change of graphics's renewal removes no image: it keeps the old one.
    let aside = if keep {
        Some(old_image(vm, &name, &old, &image, q.opencore_format)?)
    } else {
        None
    };
    let dropped = holds_unused_guest_kexts(vm);
    let drivers = crate::wireless::drivers(vm, crate::host::Host::current());
    let kexts = reims_util::kext_args(vm.config.graphics(), drivers)?;
    let made = reims_util::opencore_as(&new, &id, picker, &kexts, &prev_lang, progress).and_then(|()| {
        // reims-util leaves it on.
        if protection != Sip::On {
            let value = match protection {
                Sip::Other(_) => sip::written(&config_plist(&old, q.opencore_format)?),
                _ => Ok(sip::OFF_WRITTEN.to_string()),
            };
            write_sip(&new, &value?).context("set System Integrity Protection in the new image")?;
        }
        let config = Config::read(&new, ImageFormat::Qcow2)
            .context("read the new OpenCore image before replacing the old one")?;
        ensure!(
            !config
                .configured_kexts()
                .iter()
                .any(|k| ["Lilu.kext"]
                    .into_iter()
                    .chain(OWN_LEGACY_KEXTS)
                    .any(|old| k.eq_ignore_ascii_case(old))),
            "the installed reims-util still includes obsolete guest kexts: {}, which installs the \
             reims-util it needs",
            crate::install::run_install_again()
        );
        // reims-util hides the picker unless --show-picker asks for it; an older one shows it.
        ensure!(
            config.shows_picker() == picker,
            "the installed reims-util did not {} OpenCore's picker: {}, which installs the \
             reims-util it needs",
            if picker { "show" } else { "hide" },
            crate::install::run_install_again()
        );
        ensure!(
            config.sip() == protection,
            "the installed reims-util did not leave System Integrity Protection on: {}, which \
             installs the reims-util it needs",
            crate::install::run_install_again()
        );
        Ok(())
    });
    if let Err(e) = made {
        let _ = steps::remove_file(&new);
        return Err(e);
    }
    // Recorded before the old image goes to its kept name, beside what is recorded there: wherever
    // this stops from here on, the next renewal knows the file there for a kept image.
    if let Some(a) = &aside
        && let Some(digest) = &a.digest
        && let Err(e) = also_kept(vm, digest)
    {
        let _ = steps::remove_file(&new);
        return Err(e);
    }
    // An old image at the made image's path is kept before the new one replaces it, where it and
    // the file there are as they were checked: a write of the user's since is never replaced.
    if let Some(a) = aside.as_ref().filter(|a| matches!(a.keep, Keep::Linked)) {
        let kept = if a.unchanged(&old) {
            link_or_copy(&old, &a.at)
                .map_err(|e| format!("couldn't be kept as {} ({e:#})", paths::tilde(&a.at)))
        } else {
            Err(format!(
                "or {}, where a renewal keeps it, changed while a new image was made",
                paths::tilde(&a.at)
            ))
        };
        if let Err(why) = kept {
            let _ = steps::remove_file(&new);
            return Err(KeepsImage(format!(
                "{name}'s OpenCore image, {}, {why}, so no new image replaced it",
                paths::tilde(&old)
            ))
            .into());
        }
    }
    if let Err(e) = rename_over(&new, &image) {
        let _ = steps::remove_file(&new);
        return Err(e).with_context(|| format!("replace {}", image.display()));
    }
    name_image(vm, &image, ImageFormat::Qcow2, &old, aside.as_ref())?;
    let kept = match &aside {
        Some(a) => keep_old(vm, a, &old)?,
        None => String::new(),
    };
    let mut s = format!(
        "{name}: a new OpenCore image, presenting {}{kept}{}",
        the_same(&id, picker),
        said_of_sip(sip, &protection)
    );
    if guest_kexts_differ(vm) {
        s.push_str(&format!(
            "; the installed reims-util did not put reims-vgpu's macOS drivers in it as given: \
             {}, which installs the reims-util it needs, and make it again",
            crate::install::run_install_again()
        ));
    }
    // What the kexts left in the guest stays there.
    if dropped && let Some(n) = crate::macos::gva_note(vm) {
        s.push_str("; ");
        s.push_str(&n);
    }
    Ok(s)
}

/// Records in the settings of `vm`, as they are now, that a file with the SHA-256 `digest` at a kept
/// image's name is one a renewal kept, as those recorded there are.
fn also_kept(vm: &mut Vm, digest: &str) -> Result<()> {
    *vm = Vm::load(&vm.dir)?;
    let Some(q) = vm.config.q35.as_mut() else {
        return Ok(());
    };
    if is_kept(q.opencore_kept.as_deref(), digest) {
        return Ok(());
    }
    let mut kept = q.opencore_kept.take().unwrap_or_default();
    if !kept.is_empty() {
        kept.push(' ');
    }
    kept.push_str(digest);
    q.opencore_kept = Some(kept);
    vm.save()
}

/// Whether `digest` is among the `recorded` ones of a VM's kept image.
fn is_kept(recorded: Option<&str>, digest: &str) -> bool {
    recorded.is_some_and(|kept| kept.split(' ').any(|k| k == digest))
}

/// Makes `image` of `format`, just put in the VM's directory, the image its settings name, and
/// saves them. An old image kept already, before the new one replaced it (`aside`), is recorded
/// with it; one moved there is recorded once it is ([`keep_old`]). With no old image kept, the
/// file `old` names is removed where it is another in the VM's directory.
fn name_image(
    vm: &mut Vm,
    image: &Path,
    format: ImageFormat,
    old: &Path,
    aside: Option<&OldImage>,
) -> Result<()> {
    // Compared with links, '.' and '..' resolved, so a path given as "../x" or
    // "sub/../opencore.qcow2" is neither taken for one in the directory nor for another file.
    let name = image.file_name().context("an image has a name")?;
    let replaced = steps::canonicalize(&vm.dir)
        .ok()
        .and_then(|dir| Some((entry(old)?, dir)))
        .filter(|(e, dir)| e.starts_with(dir) && *e != dir.join(name))
        .map(|(e, _)| e);
    // The new image is read at the next ask, whatever its stamp: a file system may keep it with
    // the old one's length and time of last write, as one keeping times to two seconds may.
    KEPT.lock()
        .unwrap_or_else(PoisonError::into_inner)
        .remove(image);
    *vm = Vm::load(&vm.dir)?;
    if let Some(q) = vm.config.q35.as_mut() {
        q.opencore = name.into();
        q.opencore_format = format;
        if let Some(a) = aside.filter(|a| matches!(a.keep, Keep::There | Keep::Linked)) {
            q.opencore_kept = a.digest.clone();
        }
    }
    vm.save()?;
    // An image the VM was given under another name, in its directory, is replaced too, where
    // that name is not the new image's own, as a name in another case may be.
    if aside.is_none()
        && let Some(e) = replaced
        && other_files(&e, image)
    {
        let _ = steps::remove_file(e);
    }
    Ok(())
}

/// An OpenCore image's config.plist.
fn config_plist(image: &Path, format: ImageFormat) -> Result<Vec<u8>> {
    read_file(image, format, CONFIG_PLIST)?
        .context("its EFI system partition has no EFI/OC/config.plist")
}

/// Writes `value` as the csr-active-config of `new`, a qcow2 image reims-util just made
/// ([`sip::with`]).
fn write_sip(new: &Path, value: &str) -> Result<()> {
    let made = config_plist(new, ImageFormat::Qcow2)?;
    let edited = sip::with(&made, value)?;
    let disk = Disk::open_rw(new, ImageFormat::Qcow2)?;
    let volume = Fat32::open(&disk, esp(&disk)?)?;
    if edited.len() == made.len() {
        volume.overwrite(CONFIG_PLIST, &edited)?;
    } else {
        volume.replace(CONFIG_PLIST, &edited)?;
    }
    disk.sync()
}

/// What a renewal's line says of System Integrity Protection, which the image makes `now`: what
/// `asked` changed, from macOS's next boot on, or that it stays other than on; empty where it stays
/// on.
fn said_of_sip(asked: Option<bool>, now: &Sip) -> String {
    match (asked, now.changed()) {
        (Some(on), _) => format!(
            "; System Integrity Protection is {} from its next start",
            if on { "on" } else { "off" }
        ),
        (None, Some(changed)) => format!("; System Integrity Protection stays {changed}"),
        (None, None) => String::new(),
    }
}

/// What a renewed image keeps, as its line tells it: the Mac it presents, the macOS that Mac
/// runs, and its boot selection.
fn the_same(id: &Identity, picker: bool) -> String {
    let runs = reims_util::model_runs(&id.model)
        .map(|r| format!(", which runs {r}"))
        .unwrap_or_default();
    format!(
        "the same {}{runs} (serial {}), its boot selection {}",
        id.model,
        id.serial,
        if picker { "on" } else { "off" }
    )
}

/// The name in a VM's directory under which a start's renewal, or a change of graphics's, keeps a
/// raw image it makes new ([`renew_keeping`]), and [`OLD_QCOW2`] a qcow2 one: a VM keeps one, as
/// the next such renewal replaces it, and removes the other where it is the one kept
/// ([`keep_old`]).
pub const OLD_IMAGE: &str = "opencore.old.img";

/// The name in a VM's directory under which a renewal keeps a qcow2 image it makes new
/// ([`OLD_IMAGE`]).
pub const OLD_QCOW2: &str = "opencore.old.qcow2";

/// The name under which [`renew_keeping`] keeps an image of `format` it makes new.
pub fn kept_name(format: ImageFormat) -> &'static str {
    match format {
        ImageFormat::Raw => OLD_IMAGE,
        ImageFormat::Qcow2 => OLD_QCOW2,
    }
}

/// A refusal of [`renew_keeping`]'s to make an image new, where it would lose the old one or
/// could not keep it ([`old_image`]): its text names the file to move. update-opencore, which
/// makes an image new keeping no old one, is no way past it, and a start's warning of it names no
/// such command ([`crate::runtime::prepare`]).
#[derive(Debug)]
pub struct KeepsImage(String);

impl std::fmt::Display for KeepsImage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for KeepsImage {}

/// How [`renew_keeping`] keeps the image it makes new ([`old_image`]).
enum Keep {
    /// It stays where it is: outside the VM's directory, or a link's target, which a renewal
    /// neither moves nor removes.
    Stays,
    /// It is the image kept already, which the VM's settings name.
    There,
    /// It goes there from its entry in the VM's directory once the new image is in place.
    Moved(PathBuf),
    /// It is at the made image's path, which the new image replaces: it is linked or copied there
    /// before ([`link_or_copy`]).
    Linked,
}

/// Where [`renew_keeping`] leaves the image it makes new ([`old_image`]).
struct OldImage {
    /// How it gets there.
    keep: Keep,
    /// Where it is once the new image is made: the VM's kept image ([`kept_name`]), or where it
    /// stays.
    at: PathBuf,
    /// The kept image's name for the other format, where the image kept before may be.
    other: PathBuf,
    /// Its SHA-256, which the VM's settings record once it is kept
    /// ([`crate::vm::Q35::opencore_kept`]); None where it stays.
    digest: Option<String>,
    /// What the settings recorded of the image kept before.
    before: Option<String>,
    /// The old image's file and the one at `at`, as they were checked: a renewal replaces neither
    /// where either changed since, as a write of the user's would change it.
    looks: (Look, Look),
}

impl OldImage {
    /// Whether `old`, the old image, and the file at `at` are as [`old_image`] found them.
    fn unchanged(&self, old: &Path) -> bool {
        (look(old), look(&self.at)) == self.looks
    }
}

/// What tells a file unchanged between two looks at it ([`OldImage`]): which file it is, and its
/// [`Stamp`]; None where there is none.
type Look = Option<(Option<(u64, u64)>, Option<Stamp>)>;

/// The [`Look`] of the file at `p`.
fn look(p: &Path) -> Look {
    steps::symlink_metadata(p).ok()?;
    Some((identity(p), Stamp::of(p)))
}

/// The entry of `old`, an image of `vm`'s of `format`, where it is a file in the VM's directory,
/// which a renewal keeps there under the name for its format ([`kept_name`]); None for one outside
/// it or a link, whose file stays where it is. And where it is then.
fn old_image_at(vm: &Vm, old: &Path, format: ImageFormat) -> Result<(Option<PathBuf>, PathBuf)> {
    // Compared as a made image's old one is ([`renewal`]): links, '.' and '..' resolved. A folder
    // that can't be asked is no other folder: an image taken for one outside the VM's is not kept.
    let read = |p: &Path| format!("read where {} is", paths::tilde(p));
    let dir = steps::canonicalize(&vm.dir).with_context(|| read(&vm.dir))?;
    let link = steps::symlink_metadata(old)
        .with_context(|| read(old))?
        .is_symlink();
    let from = entry(old).with_context(|| read(old))?;
    if from.starts_with(dir) && !link {
        return Ok((Some(from), vm.dir.join(kept_name(format))));
    }
    // A link's target, named as the link names it.
    let at = match steps::read_link(old) {
        Ok(target) if link => old.parent().unwrap_or(Path::new("")).join(target),
        _ => old.to_path_buf(),
    };
    Ok((None, at))
}

/// Where a renewal that keeps `vm`'s OpenCore image leaves it ([`renew_keeping`]).
pub fn kept_at(vm: &Vm) -> Option<PathBuf> {
    let q = vm.config.q35.as_ref()?;
    old_image_at(vm, &vm.path(&q.opencore), q.opencore_format)
        .ok()
        .map(|(_, at)| at)
}

/// Where [`renew_keeping`] leaves `old`, `name`'s image of `format`, when it makes the VM a new
/// one at `image`: one in the VM's directory is kept there under the name for its format
/// ([`kept_name`]), replacing the image an earlier renewal kept there, whose SHA-256 the VM's
/// settings record ([`crate::vm::Q35::opencore_kept`]); one at `image`, as the qcow2 image of a VM
/// made or given one is, is linked or copied there before the new image replaces it. One outside
/// the directory, or a link's target, stays where it is. A file at the kept name whose bytes are
/// not those recorded is refused, before anything is made: it is one the user put there, or the
/// kept image changed since, which may be the user's work. So is anything there but a regular
/// file, which is not read: a FIFO's read may never end. So is an image whose file reims-ctl
/// can't tell from the made image's or the kept one's ([`identity`]). Each refusal is a
/// [`KeepsImage`].
fn old_image(
    vm: &Vm,
    name: &str,
    old: &Path,
    image: &Path,
    format: ImageFormat,
) -> Result<OldImage> {
    let refused = |e: anyhow::Error| anyhow::Error::new(KeepsImage(format!("{e:#}")));
    let before = vm.config.q35.as_ref().and_then(|q| q.opencore_kept.clone());
    let other = vm.dir.join(match format {
        ImageFormat::Raw => OLD_QCOW2,
        ImageFormat::Qcow2 => OLD_IMAGE,
    });
    let (from, at) = old_image_at(vm, old, format).map_err(refused)?;
    let Some(from) = from else {
        return Ok(OldImage {
            keep: Keep::Stays,
            at,
            other,
            digest: None,
            before,
            looks: (None, None),
        });
    };
    let is_the_made_one =
        tell_apart(name, old, image, "where a renewal writes its new image").map_err(refused)?;
    let is_the_kept_one =
        tell_apart(name, old, &at, "where a renewal keeps the old one").map_err(refused)?;
    // Before either is read, so a write since shows.
    let looks = (look(old), look(&at));
    let digest = Some(sha256_of(old).map_err(refused)?);
    let keep = if is_the_kept_one {
        Keep::There
    } else {
        // Read only where it is a regular file: a read of a FIFO or a device may never end.
        let kept_there = match steps::symlink_metadata(&at) {
            Err(e) => e.kind() == std::io::ErrorKind::NotFound,
            Ok(m) => m.is_file() && sha256_of(&at).is_ok_and(|d| is_kept(before.as_deref(), &d)),
        };
        ensure!(
            kept_there,
            KeepsImage(format!(
                "{name}'s directory holds {}, which is not the image a renewal kept there: move \
                 it, and the next renewal keeps {} there",
                paths::tilde(&at),
                paths::tilde(old)
            ))
        );
        if is_the_made_one {
            Keep::Linked
        } else {
            Keep::Moved(from)
        }
    };
    Ok(OldImage {
        keep,
        at,
        other,
        digest,
        before,
        looks,
    })
}

/// Puts the image [`renew_keeping`] made new where [`old_image`] said, once the new image is in
/// place and `vm`'s settings name it, recording it there once it is, and removes the image kept
/// before under the other format's name, where it holds the bytes the settings recorded of it: a
/// VM keeps one. A move that fails leaves the old image where it was, and the settings recording
/// the image kept before, which is still there; so does a change to either file since
/// [`old_image`] checked them. Returns what the renewal's line says of it.
fn keep_old(vm: &mut Vm, a: &OldImage, old: &Path) -> Result<String> {
    let at = paths::tilde(&a.at);
    match &a.keep {
        Keep::Stays => return Ok(format!("; its old image stays at {at}")),
        Keep::Moved(from) => {
            // Where it, or the file there, changed since it was checked, neither is replaced.
            if !a.unchanged(old) {
                return Ok(format!(
                    "; its old image stays at {}, as it or {at} changed while the new one was \
                     made",
                    paths::tilde(old)
                ));
            }
            if let Err(e) = rename_over(from, &a.at) {
                return Ok(format!(
                    "; its old image stays at {}, as it couldn't be moved to {at} ({e})",
                    paths::tilde(old)
                ));
            }
            // The image that was kept there is gone.
            if let Some(q) = vm.config.q35.as_mut() {
                q.opencore_kept = a.digest.clone();
            }
            vm.save()?;
        }
        Keep::There | Keep::Linked => {}
    }
    if a.before.is_some()
        && steps::symlink_metadata(&a.other).is_ok_and(|m| m.is_file())
        && other_files(&a.other, &a.at)
        && sha256_of(&a.other).is_ok_and(|d| is_kept(a.before.as_deref(), &d))
    {
        let _ = steps::remove_file(&a.other);
    }
    Ok(format!("; its old image is kept as {at}"))
}

/// Puts the file at `from` at `to` as well, through `to`'s `.part` file renamed over it, so `to`
/// holds the file it held or the whole of `from`'s at any point: a hard link where the file system
/// makes one, as it takes no room, or else a copy, as on FAT's, on the disk before its name is.
pub fn link_or_copy(from: &Path, to: &Path) -> Result<()> {
    let mut part = to.as_os_str().to_owned();
    part.push(".part");
    let part = PathBuf::from(part);
    let _ = steps::remove_file(&part);
    let done = steps::hard_link(from, &part)
        .or_else(|_| crate::copy::file(from, &part, &mut |_| {}))
        .and_then(|()| rename_over(&part, to).map_err(Into::into));
    if done.is_err() {
        let _ = steps::remove_file(&part);
    }
    done
}

/// The SHA-256 of the file at `p`, in lowercase hex.
fn sha256_of(p: &Path) -> Result<String> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let mut f = steps::open(p).with_context(|| format!("read {}", p.display()))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        match f.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => h.update(&buf[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e).with_context(|| format!("read {}", p.display())),
        }
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// The guest's kexts this reims-ctl carries for the VM ([`Kext::is_for`]), where `old`'s image can
/// take them without being made again: a raw image whose config loads each of them, in the set's
/// order, and names each's executable at the path the set gives, with every file the set writes
/// already on its EFI system partition. Then everything else the image holds, as the support kexts,
/// drivers and patches of an image of the user's own, stays as it is. None where the image is
/// qcow2, whose unallocated clusters no write can take ([`Qcow2::write`]), or lacks one of those:
/// it is made again, the old one kept ([`old_image`]). Every image reims-ctl makes is qcow2
/// (reims-util's and [`renew`]'s), so an image of reims-ctl's own is made new, as before merges,
/// and so is a qcow2 image the user gave: create --opencore copies an image in its own format.
/// An image that loads the set out of its order, which holds it as an older image does
/// ([`guest_kexts`]), is made again: a merge keeps its config, which would leave it so, merged
/// again at every start. So is one whose first enabled entry for a kext of the set loads it
/// otherwise than reims-util's entry does ([`loads_as_the_set_does`]): with no executable, or
/// another, OpenCore would load none of its code, and on other Darwin versions not where the set
/// is meant to load. So is one larger than a merge copies ([`MERGE_MOST`]), judged before the set's
/// files are looked for on its volume, so no chain there that a merge could not follow stops its
/// renewal. A file of the set whose chain on the volume a merge could not follow, or that is a
/// directory, is an error ([`Fat32::file_chain`]), before the image is copied.
fn mergeable_set(vm: &Vm, config: &Config, old: &Path) -> Result<Option<Vec<&'static Kext>>> {
    let Some(q) = vm.config.q35.as_ref() else {
        return Ok(None);
    };
    if vm.config.graphics() != Graphics::ReimsVgpu || q.opencore_format != ImageFormat::Raw {
        return Ok(None);
    }
    let drivers = crate::wireless::drivers(vm, crate::host::Host::current());
    let set = prebuilt::set_for(drivers)?;
    let loaded = config.loaded_kexts();
    let disk = Disk::open(old, q.opencore_format)?;
    if disk.size() > merge_most() {
        return Ok(None);
    }
    let fat = Fat32::open(&disk, esp(&disk)?)?;
    let mut last = None;
    for k in &set {
        let at = loaded.iter().position(|b| b.eq_ignore_ascii_case(k.bundle));
        if at.is_none() || at <= last {
            return Ok(None);
        }
        last = at;
        let Some(entry) = config.kext_entry(k.bundle) else {
            return Ok(None);
        };
        if !loads_as_the_set_does(entry, k) {
            return Ok(None);
        }
        for (path, _) in k.files {
            let path = format!("EFI/OC/Kexts/{}/{}", k.bundle, path);
            let Some(e) = fat.find(&path)? else {
                return Ok(None);
            };
            // Before the image is copied: a chain the merge could not follow is refused here.
            fat.file_chain(&path, &e)?;
        }
    }
    Ok(Some(set))
}

/// The largest raw image a merge takes: it copies the whole image before it writes into the copy
/// ([`merge_guest_kexts`]). 1 GiB, eight times the 128 MiB image reims-util makes, room for an
/// image of the user's own with kexts and drivers of its own. A larger one is made new, the old
/// one kept, as any image a merge can't take is ([`mergeable_set`]).
const MERGE_MOST: u64 = 1 << 30;

/// [`MERGE_MOST`], or in a test the bound it sets on its thread (`tests::MERGE_MOST_HERE`), so a
/// test of the bound needs no image of a gibibyte.
fn merge_most() -> u64 {
    #[cfg(test)]
    if let Some(most) = tests::MERGE_MOST_HERE.get() {
        return most;
    }
    MERGE_MOST
}

/// Whether OpenCore loads `k` by `entry`, an enabled entry of Kernel > Add naming its bundle, as
/// by the entry reims-util writes for it ([`reims_util::kext_args`]): its executable at the set's
/// path and its plist at Contents/Info.plist, matched without regard to case, as FAT matches
/// names; on x86-64 (Arch x86_64 or Any, or none); and on the Darwin versions the set gives it,
/// MinKernel and MaxKernel as reims-util writes them (empty for no bound, and MinKernel 0.0.0
/// where the set gives a MaxKernel alone). Each of these keys is absent or a string: one of
/// another type, as an integer, is not what reims-util writes, nor what OpenCore reads as a path
/// or a bound, though it would read here as absent.
fn loads_as_the_set_does(entry: &plist::Dictionary, k: &Kext) -> bool {
    const KEYS: [&str; 5] = [
        "ExecutablePath",
        "PlistPath",
        "Arch",
        "MinKernel",
        "MaxKernel",
    ];
    let other_type = |key: &&str| entry.get(key).is_some_and(|v| v.as_string().is_none());
    if KEYS.iter().any(other_type) {
        return false;
    }
    let text = |key: &str| {
        entry
            .get(key)
            .and_then(plist::Value::as_string)
            .unwrap_or("")
    };
    fn min(v: &str) -> &str {
        if v == "0.0.0" { "" } else { v }
    }
    text("ExecutablePath").eq_ignore_ascii_case(k.executable.unwrap_or(""))
        && text("PlistPath").eq_ignore_ascii_case("Contents/Info.plist")
        && ["", "Any", "x86_64"]
            .iter()
            .any(|a| text("Arch").eq_ignore_ascii_case(a))
        && min(text("MinKernel")) == min(k.min_kernel.unwrap_or(""))
        && text("MaxKernel") == k.max_kernel.unwrap_or("")
}

/// Replaces the guest's kext files in a copy of `old`, keeping everything else, and makes it the
/// VM's image: the support kexts, drivers, patches and config.plist an older image holds stay,
/// so macOS boots as it did. The copy is read back before it replaces the old image, which
/// stays as it was if any step fails. The VM's image becomes its directory's opencore.img: a
/// merge is refused, before anything is copied, where another file than `old` is there.
fn merge_guest_kexts(
    vm: &mut Vm,
    old: &Path,
    config: &Config,
    set: &[&'static Kext],
    id: &Identity,
    picker: bool,
    progress: &mut dyn FnMut(&str),
) -> Result<String> {
    let name = vm.name().to_string();
    let image = vm.dir.join("opencore.img");
    let new = vm.dir.join("opencore.new.img");
    // A failure removes what is at `new`: never the VM's own image.
    refuse_at(&name, old, &new)?;
    // The kept image replaces the directory's opencore.img. reims-ctl writes that file only as an
    // image the VM's settings then name (create --opencore's copy, a merge's): another file there
    // was put there by hand, and may be the user's.
    ensure!(
        steps::symlink_metadata(&image).is_err() || same_file(old, &image),
        "{name}'s directory holds {}, which is not the OpenCore image its settings name, {}: move \
         it, and its next start keeps that image",
        paths::tilde(&image),
        paths::tilde(old)
    );
    progress(&format!(
        "keeping {}, replacing reims-vgpu's macOS drivers in it",
        paths::tilde(&image)
    ));
    let written = (|| -> Result<()> {
        let _ = steps::remove_file(&new);
        steps::copy(old, &new)
            .with_context(|| format!("copy {} to {}", old.display(), new.display()))?;
        // A copy of a read-only image is read-only too.
        crate::os::make_writable(&new)
            .with_context(|| format!("make {} writable", new.display()))?;
        let disk = Disk::open_rw(&new, ImageFormat::Raw)?;
        let fat = Fat32::open(&disk, esp(&disk)?)?;
        for k in set {
            for (path, bytes) in k.files {
                let at = format!("EFI/OC/Kexts/{}/{}", k.bundle, path);
                fat.replace(&at, bytes)
                    .with_context(|| format!("replace {at}"))?;
            }
        }
        disk.sync()?;
        let new_config =
            Config::read(&new, ImageFormat::Raw).context("read the kept image back")?;
        ensure!(
            new_config.identity()? == *id,
            "the kept image does not present the same Mac"
        );
        ensure!(
            new_config.shows_picker() == picker,
            "the kept image does not keep its boot picker"
        );
        ensure!(
            new_config.loaded_kexts() == config.loaded_kexts(),
            "the kept image does not load the same kexts"
        );
        ensure!(
            new_config.sip() == config.sip(),
            "the kept image does not keep its System Integrity Protection setting"
        );
        for k in set {
            for (path, bytes) in k.files {
                let at = format!("EFI/OC/Kexts/{}/{}", k.bundle, path);
                ensure!(
                    read_file(&new, ImageFormat::Raw, &at)?.as_deref() == Some(*bytes),
                    "{at} was not written as given"
                );
            }
        }
        rename_over(&new, &image).with_context(|| format!("replace {}", image.display()))
    })();
    if let Err(e) = written {
        let _ = steps::remove_file(&new);
        return Err(e);
    }
    name_image(vm, &image, ImageFormat::Raw, old, None)?;
    let bundles: Vec<&str> = set.iter().map(|k| k.bundle).collect();
    Ok(format!(
        "{name}: kept its OpenCore image, with reims-vgpu's macOS drivers ({}) replaced by this \
         reims-ctl's; it presents {}{}",
        bundles.join(", "),
        the_same(id, picker),
        said_of_sip(None, &config.sip())
    ))
}

/// The directory entry `p` names, its directory's path resolved (links, '.' and '..'): the file
/// a removal of `p` unlinks, a link itself where `p` names one. None where `p` ends in '..', or
/// its directory does not resolve.
fn entry(p: &Path) -> Option<std::path::PathBuf> {
    let name = p.file_name()?;
    Some(steps::canonicalize(p.parent()?).ok()?.join(name))
}

/// The identity of the file `p` names, a link followed, as [`crate::os::file_id`] tells it: None
/// where `p` names none, or its identity can't be read, as Windows may not give it.
fn identity(p: &Path) -> Option<(u64, u64)> {
    #[cfg(test)]
    if tests::NO_IDENTITY.get() {
        return None;
    }
    steps::metadata(p)
        .ok()
        .and_then(|m| crate::os::file_id(p, &m))
}

/// Whether `a` and `b` name one file ([`identity`]): two names that differ in case alone do on a
/// file system that matches names without regard to case, as APFS and NTFS do by default, as do
/// two hard links, or a link and its target. False where either names none, or either's identity
/// can't be read.
fn same_file(a: &Path, b: &Path) -> bool {
    identity(a).is_some_and(|a| Some(a) == identity(b))
}

/// Whether `a` and `b` name two files, each of whose identities is known ([`identity`]): what a
/// removal of `a` that must never take `b` asks. False where either's identity can't be read.
fn other_files(a: &Path, b: &Path) -> bool {
    matches!((identity(a), identity(b)), (Some(a), Some(b)) if a != b)
}

/// Refuses a renewal of `name`'s image at `old` where `old` may be `at`, the file the renewal
/// writes and removes on a failure: where it is, and where `old`'s identity can't be read, or
/// `at`'s while it names a file ([`tell_apart`]).
fn refuse_at(name: &str, old: &Path, at: &Path) -> Result<()> {
    ensure!(
        !tell_apart(name, old, at, "where a renewal writes its new image")?,
        "{name}'s OpenCore image is {}, where a renewal writes its new image: move it, and name \
         it where it is in the VM's settings",
        paths::tilde(at)
    );
    Ok(())
}

/// Whether `old` and `at` are one file ([`identity`]). Refuses where `old`'s identity can't be read,
/// or `at`'s while it names a file, or may: which file each is can't be told then. `what` says what
/// `at` is.
fn tell_apart(name: &str, old: &Path, at: &Path, what: &str) -> Result<bool> {
    let ids = (identity(old), identity(at));
    let none = |e: std::io::Error| e.kind() == std::io::ErrorKind::NotFound;
    ensure!(
        ids.0.is_some() && (ids.1.is_some() || steps::symlink_metadata(at).is_err_and(none)),
        "reims-ctl can't tell {name}'s OpenCore image, {}, from {}, {what}: it can't read which \
         file {} is",
        paths::tilde(old),
        paths::tilde(at),
        paths::tilde(if ids.0.is_none() { old } else { at })
    );
    Ok(ids.0 == ids.1)
}

/// Renames `from` over `to`. Windows refuses a rename over a read-only file, as an image given
/// read-only, or kept from one, may be: there a read-only file at `to` is made writable first,
/// and read-only again where the rename fails. The attribute is the file's, so each other name a
/// hard link gives it is made writable with it. A link at `to` is left as it is: its target is
/// not what the rename replaces. Elsewhere a rename needs no write permission on the file it
/// replaces.
fn rename_over(from: &Path, to: &Path) -> std::io::Result<()> {
    let read_only = steps::symlink_metadata(to)
        .ok()
        .filter(|m| cfg!(windows) && m.is_file() && m.permissions().readonly())
        .map(|m| m.permissions());
    if read_only.is_some() {
        let _ = crate::os::make_writable(to);
    }
    let renamed = crate::os::rename_held(from, to, crate::os::HELD_FILE);
    if let (Err(_), Some(perm)) = (&renamed, read_only) {
        let _ = steps::set_permissions(to, perm);
    }
    renamed
}

/// OpenCore's configuration, on the image's EFI system partition.
const CONFIG_PLIST: &str = "EFI/OC/config.plist";

/// The file at `path` (as [`Fat32::read_file`] takes it) on the EFI system partition of the
/// image at `image`; None where there is none.
pub(crate) fn read_file(image: &Path, format: ImageFormat, path: &str) -> Result<Option<Vec<u8>>> {
    let disk = Disk::open(image, format)?;
    Fat32::open(&disk, esp(&disk)?)?.read_file(path)
}

const SECTOR: u64 = 512;

/// Where the GPT's EFI system partition is, in bytes: its first, and one past its last, which
/// bounds its volume ([`Fat32::open`]) as the image may hold another partition, or the GPT's
/// backup, after it.
fn esp(disk: &Disk) -> Result<(u64, u64)> {
    let table = gpt::read_unchecked(disk)?.context("it has no GPT")?;
    let p = (table.partitions.iter())
        .find(|p| p.type_guid == part::EFI_SYSTEM)
        .context("its GPT has no EFI system partition")?;
    ensure!(
        p.first_lba <= p.last_lba,
        "its GPT's EFI system partition ends before it starts"
    );
    let (start, len) = p.byte_range(table.sector_size);
    Ok((start, start.saturating_add(len)))
}

/// Where each APFS partition starts, and its length, in bytes, in the GPT's order; none on a disk
/// with no GPT.
pub(crate) fn apfs_partitions(disk: &Disk) -> Result<Vec<(u64, u64)>> {
    let table = gpt::read_unchecked(disk)?;
    Ok((table.iter())
        .flat_map(|t| t.partitions.iter().map(|p| (p, t.sector_size)))
        .filter(|(p, _)| p.type_guid == part::APFS)
        .map(|(p, sector)| p.byte_range(sector))
        .collect())
}

/// An image's bytes as the guest sees them.
pub(crate) enum Disk {
    Raw { file: File, size: u64 },
    Qcow2(Qcow2),
}

impl Disk {
    pub(crate) fn open(path: &Path, format: ImageFormat) -> Result<Disk> {
        let file = steps::open(path).with_context(|| format!("open {}", path.display()))?;
        Disk::of(file, format)
    }

    /// The image at `path`, open for [`Disk::write`] too. A qcow2 image with internal snapshots
    /// is refused: a cluster a snapshot shares would change in the snapshot as well.
    fn open_rw(path: &Path, format: ImageFormat) -> Result<Disk> {
        let file = steps::open_rw(path).with_context(|| format!("open {}", path.display()))?;
        let disk = Disk::of(file, format)?;
        if let Disk::Qcow2(q) = &disk {
            ensure!(q.snapshots == 0, "a qcow2 image with snapshots");
        }
        Ok(disk)
    }

    fn of(file: File, format: ImageFormat) -> Result<Disk> {
        Ok(match format {
            ImageFormat::Raw => Disk::Raw {
                size: file.metadata()?.len(),
                file,
            },
            ImageFormat::Qcow2 => Disk::Qcow2(Qcow2::open(file)?),
        })
    }

    /// The image's size, as the guest sees it.
    fn size(&self) -> u64 {
        match self {
            Disk::Raw { size, .. } => *size,
            Disk::Qcow2(q) => q.size,
        }
    }

    pub(crate) fn read(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        #[cfg(test)]
        {
            let (reads, bytes) = tests::READS.get();
            tests::READS.set((reads + 1, bytes + buf.len() as u64));
        }
        ensure!(
            offset.saturating_add(buf.len() as u64) <= self.size(),
            "a read at {offset:#x}, past the image's end"
        );
        match self {
            Disk::Raw { file, .. } => file.read_exact_at(buf, offset)?,
            Disk::Qcow2(q) => q.read(offset, buf)?,
        }
        Ok(())
    }
    /// Writes `buf` at `offset` of what the guest sees, in place: on a qcow2 image only into
    /// clusters it has, which keeps its tables as they are.
    fn write(&self, offset: u64, buf: &[u8]) -> Result<()> {
        ensure!(
            offset.saturating_add(buf.len() as u64) <= self.size(),
            "a write at {offset:#x}, past the image's end"
        );
        match self {
            Disk::Raw { file, .. } => file.write_all_at(buf, offset)?,
            Disk::Qcow2(q) => q.write(offset, buf)?,
        }
        Ok(())
    }

    /// Waits for what was written to reach the disk.
    fn sync(&self) -> Result<()> {
        match self {
            Disk::Raw { file, .. } => synced(file)?,
            Disk::Qcow2(q) => synced(&q.file)?,
        }
        Ok(())
    }
}

impl reims_apfs::source::ReadAt for Disk {
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = (self.size().saturating_sub(offset)).min(buf.len() as u64) as usize;
        self.read(offset, &mut buf[..n])
            .map_err(std::io::Error::other)?;
        Ok(n)
    }
    fn len(&self) -> u64 {
        self.size()
    }
}

/// Bits 9 to 55 of a qcow2 L1 or L2 entry: where the L2 table or the cluster is in the file.
const QCOW2_OFFSET: u64 = 0x00ff_ffff_ffff_fe00;

/// A qcow2 image (QEMU's docs/interop/qcow2.txt) with no backing file: each guest cluster
/// found through the L1 and L2 tables, unallocated and zero clusters reading as zeros.
pub(crate) struct Qcow2 {
    file: File,
    cluster_bits: u32,
    size: u64,
    l1: Vec<u64>,
    /// How many internal snapshots it has.
    snapshots: u32,
}

impl Qcow2 {
    fn open(file: File) -> Result<Qcow2> {
        let mut h = [0u8; 48];
        file.read_exact_at(&mut h, 0)?;
        ensure!(&h[..4] == b"QFI\xfb", "not a qcow2 image");
        ensure!(be64(&h, 8) == 0, "a qcow2 image with a backing file");
        // Version 3's incompatible features: an external data file (bit 2) or extended L2
        // entries (bit 4) lay the clusters out otherwise.
        if be32(&h, 4) >= 3 {
            let mut f = [0u8; 8];
            file.read_exact_at(&mut f, 72)?;
            ensure!(
                u64::from_be_bytes(f) & (1 << 2 | 1 << 4) == 0,
                "a qcow2 image with an external data file or extended L2 entries"
            );
        }
        let cluster_bits = be32(&h, 20);
        ensure!(
            (9..=21).contains(&cluster_bits),
            "qcow2 clusters of 2^{cluster_bits} bytes"
        );
        let mut l1 = vec![0u8; be32(&h, 36).min(1 << 20) as usize * 8];
        file.read_exact_at(&mut l1, be64(&h, 40))?;
        // nb_snapshots, in version 2's header and 3's.
        let mut snapshots = [0u8; 4];
        file.read_exact_at(&mut snapshots, 60)?;
        Ok(Qcow2 {
            file,
            cluster_bits,
            size: be64(&h, 24),
            l1: l1.as_chunks::<8>().0.iter().map(|e| be64(e, 0)).collect(),
            snapshots: u32::from_be_bytes(snapshots),
        })
    }

    /// Where guest cluster `index` is in the file; None where it reads as zeros.
    fn cluster(&self, index: u64) -> Result<Option<u64>> {
        let per_table = 1u64 << (self.cluster_bits - 3);
        let l1 = self
            .l1
            .get((index / per_table) as usize)
            .copied()
            .unwrap_or(0);
        if l1 & QCOW2_OFFSET == 0 {
            return Ok(None);
        }
        let mut e = [0u8; 8];
        self.file
            .read_exact_at(&mut e, (l1 & QCOW2_OFFSET) + index % per_table * 8)?;
        let e = u64::from_be_bytes(e);
        ensure!(e & 1 << 62 == 0, "a qcow2 image with compressed clusters");
        // Bit 0: a zero cluster.
        Ok((e & 1 == 0 && e & QCOW2_OFFSET != 0).then_some(e & QCOW2_OFFSET))
    }

    /// Writes `buf` at `offset` of what the guest sees into the clusters the image has there;
    /// refused where it has none, as a write there would need new ones.
    fn write(&self, offset: u64, buf: &[u8]) -> Result<()> {
        let cluster = 1u64 << self.cluster_bits;
        let mut done = 0;
        while done < buf.len() {
            let at = offset + done as u64;
            let within = at & (cluster - 1);
            let n = ((cluster - within) as usize).min(buf.len() - done);
            let c = self.cluster(at >> self.cluster_bits)?.with_context(|| {
                format!("a write at {at:#x}, where the qcow2 image has no cluster")
            })?;
            self.file.write_all_at(&buf[done..done + n], c + within)?;
            done += n;
        }
        Ok(())
    }

    fn read(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        let cluster = 1u64 << self.cluster_bits;
        let mut done = 0;
        while done < buf.len() {
            let at = offset + done as u64;
            let within = at & (cluster - 1);
            let n = ((cluster - within) as usize).min(buf.len() - done);
            let part = &mut buf[done..done + n];
            match self.cluster(at >> self.cluster_bits)? {
                Some(c) => self.file.read_exact_at(part, c + within)?,
                None => part.fill(0),
            }
            done += n;
        }
        Ok(())
    }
}

/// The most of a directory, or of a file read whole, reims-ctl reads. The volume is the guest's to
/// write, and a corrupt or hostile one may give a directory a chain that loops, which only the
/// FAT's end mark would end, as a directory's entry gives no size, or give a file's entry a size
/// of up to 4 GiB. The one file read whole is config.plist, of tens of KiB; the guest's kexts are
/// compared as they are read ([`Fat32::holds`]), and none of this bounds them. A file a merge
/// replaces is bounded by it ([`Fat32::file_chain`]): the guest's executables are of a few MiB.
const MOST: u64 = 16 << 20;

/// A FAT32 volume (Microsoft's FAT specification, 1.03).
struct Fat32<'a> {
    disk: &'a Disk,
    /// Where the FAT that reads take the chains from is in the image: the first, or, on a volume
    /// that keeps its FATs apart (BPB_ExtFlags bit 7), the one it names active.
    fat: u64,
    /// Where each FAT a change to the chains is written into is: every copy the volume has where
    /// it mirrors them, as a volume does by default, so the copies stay equal; else the active
    /// one alone.
    fats: Vec<u64>,
    /// Where its FSInfo sector is, where it has one whose three signatures hold: the count of
    /// free clusters and the hint of the next free one, which a change to the chains keeps.
    fsinfo: Option<u64>,
    /// Where its cluster 2 is in the image.
    data: u64,
    cluster_size: u64,
    root: u32,
    /// One past the last cluster number the volume's FAT and data area hold.
    clusters: u32,
}

impl<'a> Fat32<'a> {
    fn open(disk: &'a Disk, (start, end): (u64, u64)) -> Result<Fat32<'a>> {
        let mut b = [0u8; SECTOR as usize];
        disk.read(start, &mut b)?;
        let sector = u64::from(le16(&b, 11));
        let per_cluster = u64::from(b[13]);
        let reserved = u64::from(le16(&b, 14));
        let fat_sectors = u64::from(le32(&b, 36));
        ensure!(
            b[510..] == [0x55, 0xaa] && le16(&b, 22) == 0 && fat_sectors > 0,
            "its EFI system partition is not FAT32"
        );
        // A directory's 32-byte entries fill each sector, so none lies across two clusters.
        ensure!(
            matches!(sector, 512 | 1024 | 2048 | 4096),
            "a FAT32 volume of {sector}-byte sectors, where FAT32's are of 512 to 4096"
        );
        ensure!(per_cluster > 0, "a FAT32 volume of no clusters");
        let count = u64::from(b[16]);
        ensure!(count > 0, "a FAT32 volume of no FAT");
        let data = (reserved + count * fat_sectors)
            .checked_mul(sector)
            .and_then(|n| n.checked_add(start))
            .context("its FAT32 volume lies past any image")?;
        let cluster_size = per_cluster * sector;
        // The image's bytes as far as the partition's end, past which it may hold another
        // partition, or the GPT's backup.
        let size = disk.size().min(end);
        ensure!(size > data, "its FAT32 volume has no data area");
        // The FAT's entries, the clusters the partition holds after cluster 2, and those the
        // volume's own count of sectors holds (BPB_TotSec16, else BPB_TotSec32; none where both
        // are 0): whichever ends first bounds the volume. A FAT, a whole number of sectors, may
        // have entries past the volume's end. Cluster numbers end below 0x0ffffff7, the bad
        // cluster's mark, past which FAT32's 28-bit entries hold the end marks.
        let entries = fat_sectors * sector / 4;
        let data_clusters = (size - data) / cluster_size + 2;
        let total = match le16(&b, 19) {
            0 => u64::from(le32(&b, 32)),
            n => u64::from(n),
        };
        let volume_clusters = if total == 0 {
            u64::MAX
        } else {
            let after = (total * sector)
                .checked_sub(data - start)
                .context("its FAT32 volume has no data area")?;
            after / cluster_size + 2
        };
        let clusters = entries
            .min(data_clusters)
            .min(volume_clusters)
            .min(0x0fff_fff7) as u32;
        ensure!(clusters > 2, "a FAT32 volume of no data clusters");
        // BPB_ExtFlags: bit 7 clear, the FATs are mirrored; set, bits 0 to 3 name the one in use.
        let ext_flags = le16(&b, 40);
        let first = start + reserved * sector;
        let nth = |n: u64| first + n * fat_sectors * sector;
        let (fat, fats) = if ext_flags & 0x80 == 0 {
            (first, (0..count).map(nth).collect())
        } else {
            let active = u64::from(ext_flags & 0x0f);
            ensure!(
                active < count,
                "its FAT32 volume names FAT {active} in use, of {count}"
            );
            (nth(active), vec![nth(active)])
        };
        // BPB_FSInfo: its sector, among the reserved ones; 0 and 0xffff name none.
        let fsinfo = match u64::from(le16(&b, 48)) {
            n @ 1..0xffff if n < reserved => {
                let at = start + n * sector;
                let mut s = [0u8; SECTOR as usize];
                disk.read(at, &mut s)?;
                (le32(&s, 0) == 0x4161_5252
                    && le32(&s, 484) == 0x6141_7272
                    && le32(&s, 508) == 0xaa55_0000)
                    .then_some(at)
            }
            _ => None,
        };
        Ok(Fat32 {
            disk,
            fat,
            fats,
            fsinfo,
            data,
            cluster_size,
            root: le32(&b, 44),
            clusters,
        })
    }

    /// The cluster after `c` in its chain, as the FAT reads take the chains from holds it; an
    /// error where `c` is not one of the volume's clusters, as a corrupt or hostile chain may
    /// name, whose FAT entry and data would lie past the volume's.
    fn next(&self, c: u32) -> Result<u32> {
        let mut next = [0u8; 4];
        self.disk.read(self.fat_entry(self.fat, c)?, &mut next)?;
        Ok(u32::from_le_bytes(next) & 0x0fff_ffff)
    }

    /// Where cluster `c`'s entry of the FAT at `fat` is; an error where `c` is not one of the
    /// volume's clusters.
    fn fat_entry(&self, fat: u64, c: u32) -> Result<u64> {
        ensure!(
            (2..self.clusters).contains(&c),
            "a cluster chain leaves its FAT32 volume, at cluster {c:#x}"
        );
        Ok(fat + u64::from(c) * 4)
    }

    /// Where cluster `c`'s data is; an error where `c` is not one of the volume's clusters.
    fn cluster(&self, c: u32) -> Result<u64> {
        self.fat_entry(self.fat, c)?;
        Ok(self.data + u64::from(c - 2) * self.cluster_size)
    }

    /// Links cluster `c` to `value` (the next cluster, an end of chain, or 0 for free) in every
    /// FAT a change is written into ([`Fat32::fats`]), keeping the entry's top four bits, which
    /// FAT32 reserves.
    fn set_next(&self, c: u32, value: u32) -> Result<()> {
        for &fat in &self.fats {
            let at = self.fat_entry(fat, c)?;
            let mut old = [0u8; 4];
            self.disk.read(at, &mut old)?;
            let kept = u32::from_le_bytes(old) & 0xf000_0000;
            self.disk
                .write(at, &(kept | value & 0x0fff_ffff).to_le_bytes())?;
        }
        Ok(())
    }

    /// Keeps the FSInfo sector's count of free clusters, where it knows one, as `taken` clusters
    /// are allocated and `freed` freed; a count the volume could not have becomes unknown
    /// (0xffffffff), which a reader works out from the FAT. Its hint of the next free cluster
    /// becomes the cluster after `last`, the last allocated, where one was.
    fn note_free(&self, taken: u32, freed: u32, last: Option<u32>) -> Result<()> {
        let Some(at) = self.fsinfo else {
            return Ok(());
        };
        let mut s = [0u8; SECTOR as usize];
        self.disk.read(at, &mut s)?;
        let free = le32(&s, 488);
        if free != u32::MAX {
            let now = (i64::from(free) - i64::from(taken) + i64::from(freed))
                .try_into()
                .ok()
                .filter(|n: &u32| *n <= self.clusters - 2)
                .unwrap_or(u32::MAX);
            s[488..492].copy_from_slice(&now.to_le_bytes());
        }
        if let Some(c) = last {
            let hint = if c + 1 < self.clusters { c + 1 } else { 2 };
            s[492..496].copy_from_slice(&hint.to_le_bytes());
        }
        self.disk.write(at, &s)
    }

    /// The entry at `path`, `/` between its names, matched without regard to case as FAT
    /// matches them, and where it is: its directory's first cluster and its offset there; None
    /// where there is none.
    fn find_slot(&self, path: &str) -> Result<Option<(u32, usize, Entry)>> {
        let mut dir = self.root;
        let mut names = path.split('/').peekable();
        while let Some(name) = names.next() {
            let bytes = self.read_chain(dir, MOST)?;
            let Some((at, e)) = entries(&bytes).into_iter().find(|(_, e)| e.is(name)) else {
                return Ok(None);
            };
            if names.peek().is_none() {
                return Ok(Some((dir, at, e)));
            }
            if !e.dir {
                return Ok(None);
            }
            dir = e.cluster;
        }
        Ok(None)
    }

    /// The entry at `path`; None where there is none.
    fn find(&self, path: &str) -> Result<Option<Entry>> {
        Ok(self.find_slot(path)?.map(|(_, _, e)| e))
    }

    /// The file at `path` (as [`Fat32::find`] takes it), read whole; None where there is none.
    fn read_file(&self, path: &str) -> Result<Option<Vec<u8>>> {
        let Some(e) = self.find(path)? else {
            return Ok(None);
        };
        let size = u64::from(e.size);
        ensure!(
            size <= MOST,
            "{path} is of {size} bytes, more than reims-ctl reads"
        );
        let bytes = self.read_chain(e.cluster, size)?;
        ensure!(bytes.len() as u64 == size, "{path} is cut short");
        Ok(Some(bytes))
    }

    /// Writes `bytes` over the file at `path` (as [`Fat32::find`] takes it), which holds as many,
    /// into its own clusters: its entry, the FAT and every other cluster stay as they are.
    fn overwrite(&self, path: &str, bytes: &[u8]) -> Result<()> {
        let e = self
            .find(path)?
            .with_context(|| format!("there is no {path}"))?;
        ensure!(
            u64::from(e.size) == bytes.len() as u64,
            "{path} is of {} bytes, not {}",
            e.size,
            bytes.len()
        );
        let mut spans = Vec::new();
        let mut c = e.cluster;
        let mut given = 0;
        while (2..0x0fff_fff8).contains(&c) && given < bytes.len() as u64 {
            let n = (bytes.len() as u64 - given).min(self.cluster_size);
            spans.push((self.cluster(c)?, given, n));
            given += n;
            c = self.next(c)?;
        }
        ensure!(given == bytes.len() as u64, "{path} is cut short");
        for (at, from, n) in spans {
            self.disk
                .write(at, &bytes[from as usize..(from + n) as usize])?;
        }
        Ok(())
    }

    /// Replaces the file at `path` (as [`Fat32::find`] takes it) with `bytes`: its clusters hold
    /// them, more allocated from the volume's free ones or the old ones freed, and its directory
    /// entry's size and first cluster follow, as do each FAT a change is written into and the
    /// FSInfo sector's free count ([`Fat32::set_next`], [`Fat32::note_free`]). Everything else
    /// stays as it is. A file whose chain disagrees with its size ([`Fat32::file_chain`]), or a
    /// volume without the free clusters it needs, is an error before anything is written.
    fn replace(&self, path: &str, bytes: &[u8]) -> Result<()> {
        ensure!(bytes.len() <= u32::MAX as usize, "{path} is too large");
        let (dir, slot, e) = self
            .find_slot(path)?
            .with_context(|| format!("there is no {path}"))?;
        let need = bytes.len().div_ceil(self.cluster_size as usize);
        // The file's chain as it is, and the directory cluster its entry is in.
        let mut chain = self.file_chain(path, &e)?;
        let entry_at = self.cluster(self.cluster_at(dir, slot as u64 / self.cluster_size)?)?
            + (slot as u64 % self.cluster_size);
        let had = chain.len();
        let more = need.saturating_sub(had);
        ensure!(
            self.free_clusters(more)? == more,
            "its EFI system partition has no room for {path}: it needs {more} free clusters more"
        );
        let mut last = None;
        while chain.len() < need {
            let c = self.alloc(last.map_or(2, |l| l + 1))?;
            chain.push(c);
            last = Some(c);
        }
        // The clusters the file no longer needs are free, and the rest linked.
        for &c in &chain[need..] {
            self.set_next(c, 0)?;
        }
        let freed = chain.len() - need;
        chain.truncate(need);
        let mut done = 0usize;
        for (i, &c) in chain.iter().enumerate() {
            let link = if i + 1 == chain.len() {
                0x0fff_ffffu32
            } else {
                chain[i + 1]
            };
            self.set_next(c, link)?;
            let at = self.cluster(c)?;
            let n = (bytes.len() - done).min(self.cluster_size as usize);
            if n > 0 {
                self.disk.write(at, &bytes[done..done + n])?;
            }
            if (n as u64) < self.cluster_size {
                let zero = vec![0u8; (self.cluster_size - n as u64) as usize];
                self.disk.write(at + n as u64, &zero)?;
            }
            done += n;
        }
        ensure!(done == bytes.len(), "{path} is cut short");
        // The entry's first cluster and size, in the directory cluster that holds it.
        let mut entry = [0u8; 32];
        self.disk.read(entry_at, &mut entry)?;
        let first = chain.first().copied().unwrap_or(0);
        entry[20..22].copy_from_slice(&((first >> 16) as u16).to_le_bytes());
        entry[26..28].copy_from_slice(&(first as u16).to_le_bytes());
        entry[28..32].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
        self.disk.write(entry_at, &entry)?;
        let taken = need.saturating_sub(had);
        self.note_free(taken as u32, freed as u32, last)
    }

    /// The first free cluster from `from`, marked as the end of a chain and zeroed; an error where
    /// the volume has none there. A replacement allocates from the cluster after the one it last
    /// allocated, so its allocations read the FAT once.
    fn alloc(&self, from: u32) -> Result<u32> {
        let mut found = None;
        self.scan_free(from, &mut |c| {
            found = Some(c);
            false
        })?;
        let found = found.context("its EFI system partition has no free cluster")?;
        self.set_next(found, 0x0fff_ffff)?;
        self.disk
            .write(self.cluster(found)?, &vec![0u8; self.cluster_size as usize])?;
        Ok(found)
    }

    /// How many free clusters the volume has, up to `most`: the FAT is read until it has found
    /// as many, or to its end.
    fn free_clusters(&self, most: usize) -> Result<usize> {
        let mut n = 0;
        if most > 0 {
            self.scan_free(2, &mut |_| {
                n += 1;
                n < most
            })?;
        }
        Ok(n)
    }

    /// Gives `found` each free cluster from `from` to the volume's last, in order, while it
    /// returns true, reading the FAT reads take the chains from a chunk at a time.
    fn scan_free(&self, from: u32, found: &mut dyn FnMut(u32) -> bool) -> Result<()> {
        const CHUNK: usize = 64 << 10;
        let mut buf = vec![0u8; CHUNK];
        let mut c = from.max(2);
        while c < self.clusters {
            let n = ((self.clusters - c) as usize).min(CHUNK / 4);
            let bytes = &mut buf[..n * 4];
            self.disk.read(self.fat_entry(self.fat, c)?, bytes)?;
            for (i, e) in bytes.as_chunks::<4>().0.iter().enumerate() {
                if u32::from_le_bytes(*e) & 0x0fff_ffff == 0 && !found(c + i as u32) {
                    return Ok(());
                }
            }
            c += n as u32;
        }
        Ok(())
    }

    /// The clusters of `e`, the file at `path`, in its chain's order: as many as its size takes,
    /// none for an empty file. An error, before anything is written, where it is a directory, is
    /// larger than reims-ctl reads ([`MOST`]), or its chain leaves the volume, loops, ends before
    /// or runs past its size, or ends on an entry that reads as free or reserved rather than the
    /// end mark, whose cluster an allocation would take while the file holds it: the walk is
    /// bounded by the size, and so by `MOST`, however many clusters the volume has.
    fn file_chain(&self, path: &str, e: &Entry) -> Result<Vec<u32>> {
        ensure!(!e.dir, "{path} is a directory");
        let size = u64::from(e.size);
        ensure!(
            size <= MOST,
            "{path} is of {size} bytes, more than reims-ctl reads"
        );
        let clusters = size.div_ceil(self.cluster_size) as usize;
        let mut chain = Vec::with_capacity(clusters);
        let mut c = e.cluster;
        while (2..0x0fff_fff8).contains(&c) {
            ensure!(
                chain.len() < clusters,
                "{path}'s cluster chain runs past its size, or loops"
            );
            chain.push(c);
            c = self.next(c)?;
        }
        ensure!(
            chain.len() == clusters,
            "{path}'s cluster chain ends before its size"
        );
        ensure!(
            chain.is_empty() || c >= 0x0fff_fff8,
            "{path}'s cluster chain ends at {c:#x}, not at its end mark"
        );
        Ok(chain)
    }

    /// The cluster `index` clusters after `first` in its chain.
    fn cluster_at(&self, first: u32, index: u64) -> Result<u32> {
        let mut c = first;
        for _ in 0..index {
            ensure!(
                (2..0x0fff_fff8).contains(&c),
                "a cluster chain is cut short"
            );
            c = self.next(c)?;
        }
        ensure!(
            (2..0x0fff_fff8).contains(&c),
            "a cluster chain is cut short"
        );
        self.fat_entry(self.fat, c)?;
        Ok(c)
    }

    /// Whether the file at `path` (as [`Fat32::find`] takes it) holds `bytes`, however many: its
    /// entry's size first, then its clusters, a cluster at a time, to the first that differs, so
    /// none of it is read where its size differs, and no more than `bytes` holds where it does;
    /// None where there is no such file.
    fn holds(&self, path: &str, bytes: &[u8]) -> Result<Option<bool>> {
        let Some(e) = self.find(path)? else {
            return Ok(None);
        };
        if u64::from(e.size) != bytes.len() as u64 {
            return Ok(Some(false));
        }
        let mut rest = bytes;
        self.chain(e.cluster, bytes.len() as u64, &mut |part| {
            let same = rest.starts_with(part);
            if same {
                rest = &rest[part.len()..];
            }
            same
        })?;
        // A chain that ends before the file's size does not hold the rest.
        Ok(Some(rest.is_empty()))
    }

    /// The bytes of the clusters from `first`, at most `most`.
    fn read_chain(&self, first: u32, most: u64) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        self.chain(first, most, &mut |part| {
            out.extend_from_slice(part);
            true
        })?;
        Ok(out)
    }

    /// Gives `part` the bytes of the clusters from `first`, a cluster at a time, until the chain
    /// ends, `most` bytes are given (the last cluster's cut to them), or `part` returns false. A
    /// chain of more clusters than the volume has loops, and one naming a cluster it does not have
    /// leaves it: either is an error.
    fn chain(&self, first: u32, most: u64, part: &mut dyn FnMut(&[u8]) -> bool) -> Result<()> {
        let mut buf = vec![0u8; self.cluster_size as usize];
        let mut c = first;
        let mut given = 0;
        let mut clusters = 0u32;
        while (2..0x0fff_fff8).contains(&c) && given < most {
            ensure!(clusters < self.clusters, "a cluster chain loops");
            clusters += 1;
            let n = (most - given).min(self.cluster_size) as usize;
            self.disk.read(self.cluster(c)?, &mut buf[..n])?;
            if !part(&buf[..n]) {
                break;
            }
            given += n as u64;
            if given == most {
                break;
            }
            c = self.next(c)?;
        }
        Ok(())
    }
}

/// A directory entry: its long name where one precedes it, and its 8.3 name.
struct Entry {
    long: Option<String>,
    short: String,
    cluster: u32,
    size: u32,
    /// Whether it is a directory's (ATTR_DIRECTORY).
    dir: bool,
}

impl Entry {
    fn is(&self, name: &str) -> bool {
        self.long
            .as_deref()
            .is_some_and(|l| l.eq_ignore_ascii_case(name))
            || self.short.eq_ignore_ascii_case(name)
    }
}

/// A directory's entries, deleted ones and the volume label left out, with each's offset in the
/// directory's bytes.
fn entries(bytes: &[u8]) -> Vec<(usize, Entry)> {
    // The long name's parts, in the order they are stored: its last part first.
    let mut parts: Vec<[u16; 13]> = Vec::new();
    let mut out = Vec::new();
    for (i, e) in bytes.as_chunks::<32>().0.iter().enumerate() {
        let attr = e[11];
        match e[0] {
            0 => break,
            0xe5 => parts.clear(),
            _ if attr & 0x3f == 0x0f => {
                if e[0] & 0x40 != 0 {
                    parts.clear();
                }
                let offsets = [1, 3, 5, 7, 9, 14, 16, 18, 20, 22, 24, 28, 30];
                parts.push(offsets.map(|o| le16(e, o)));
            }
            _ if attr & 0x08 != 0 => parts.clear(),
            _ => {
                let long = (!parts.is_empty()).then(|| {
                    let units: Vec<u16> = parts
                        .iter()
                        .rev()
                        .flatten()
                        .copied()
                        .take_while(|&u| u != 0)
                        .collect();
                    String::from_utf16_lossy(&units)
                });
                parts.clear();
                let base = String::from_utf8_lossy(&e[..8]).trim_end().to_string();
                let ext = String::from_utf8_lossy(&e[8..11]).trim_end().to_string();
                out.push((
                    i * 32,
                    Entry {
                        long,
                        short: format!("{base}.{ext}").trim_end_matches('.').to_string(),
                        cluster: u32::from(le16(e, 20)) << 16 | u32::from(le16(e, 26)),
                        size: le32(e, 28),
                        dir: attr & 0x10 != 0,
                    },
                ));
            }
        }
    }
    out
}

fn le16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}

fn le32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

fn be32(b: &[u8], o: usize) -> u32 {
    u32::from_be_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

fn be64(b: &[u8], o: usize) -> u64 {
    u64::from(be32(b, o)) << 32 | u64::from(be32(b, o + 4))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use reims_restore::sys::steps::Turns;
    use std::cell::Cell;

    thread_local! {
        /// The reads of images this thread made ([`Disk::read`]), and the bytes they read.
        pub(crate) static READS: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
        /// Whether [`match_processor_type`] stops before its rename on this thread, as a write
        /// killed there does.
        pub(crate) static STOP_BEFORE_RENAME: Cell<bool> = const { Cell::new(false) };
        /// Whether [`identity`] reads no file's identity on this thread, as Windows may not give
        /// one.
        pub(crate) static NO_IDENTITY: Cell<bool> = const { Cell::new(false) };
        /// The largest image a merge takes on this thread ([`merge_most`]), where a test sets
        /// one.
        pub(crate) static MERGE_MOST_HERE: Cell<Option<u64>> = const { Cell::new(None) };
    }

    /// A directory entry of `name`, an 8.3 name, with no long name before it.
    fn short(name: &[u8; 11], attr: u8, cluster: u32, size: u32) -> [u8; 32] {
        let mut e = [0u8; 32];
        e[..11].copy_from_slice(name);
        e[11] = attr;
        e[20..22].copy_from_slice(&((cluster >> 16) as u16).to_le_bytes());
        e[26..28].copy_from_slice(&(cluster as u16).to_le_bytes());
        e[28..32].copy_from_slice(&size.to_le_bytes());
        e
    }

    /// The long-name entries of `name`, last part first, as FAT stores them.
    fn long(name: &str) -> Vec<[u8; 32]> {
        let mut units: Vec<u16> = name.encode_utf16().collect();
        units.push(0);
        while !units.len().is_multiple_of(13) {
            units.push(0xffff);
        }
        let n = units.len() / 13;
        (0..n)
            .rev()
            .map(|i| {
                let mut e = [0u8; 32];
                e[0] = (i + 1) as u8 | if i == n - 1 { 0x40 } else { 0 };
                e[11] = 0x0f;
                let offsets = [1, 3, 5, 7, 9, 14, 16, 18, 20, 22, 24, 28, 30];
                for (o, u) in offsets.into_iter().zip(&units[i * 13..]) {
                    e[o..o + 2].copy_from_slice(&u.to_le_bytes());
                }
                e
            })
            .collect()
    }

    #[test]
    fn entries_have_their_long_names() {
        let mut dir: Vec<[u8; 32]> = vec![short(b"EFI        ", 0x08, 0, 0)];
        dir.push(short(b"OC         ", 0x10, 0x1_0005, 0));
        dir.extend(long("config.plist"));
        dir.push(short(b"CONFIG~1PLI", 0x20, 7, 12345));
        let mut deleted = short(b"OLD     TXT", 0x20, 9, 1);
        deleted[0] = 0xe5;
        dir.push(deleted);
        dir.push([0; 32]);
        dir.push(short(b"AFTER      ", 0x20, 10, 1));
        let e = entries(&dir.concat());
        // The volume label, the deleted entry and what follows the end are not entries.
        assert_eq!(e.len(), 2);
        let (at, oc) = &e[0];
        let (config_at, config) = &e[1];
        assert_eq!(*at, 32);
        assert!(oc.is("oc") && oc.long.is_none() && oc.cluster == 0x1_0005);
        assert_eq!(*config_at, 96);
        assert!(config.is("config.plist") && config.is("CONFIG~1.PLI"));
        assert_eq!((config.cluster, config.size), (7, 12345));
    }

    fn config(kexts: &str) -> Config {
        Config::parse(plist(kexts).as_bytes()).unwrap()
    }

    /// A config.plist, Kernel > Add holding `kexts`.
    pub(crate) fn plist(kexts: &str) -> String {
        format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Kernel</key><dict><key>Add</key><array>{kexts}</array></dict>
  <key>PlatformInfo</key><dict>
    <key>Automatic</key><true/>
    <key>Generic</key><dict>
      <key>MLB</key><string>C02029100GU0000JA</string>
      <key>ROM</key><data>UlQAAQID</data>
      <key>SystemProductName</key><string>iMac20,1</string>
      <key>SystemSerialNumber</key><string>C02D40VEPN5T</string>
      <key>SystemUUID</key><string>4A2B8C1D-0E3F-4A5B-8C6D-7E8F9A0B1C2D</string>
    </dict>
  </dict>
</dict></plist>"#
        )
    }

    /// A raw OpenCore image laid out as reims-util's: a GPT whose one partition, the EFI system
    /// partition, is FAT32, a sector a cluster, holding EFI/OC/`config_plist`.
    pub(crate) fn image(config_plist: &[u8]) -> Vec<u8> {
        image_of(&[("EFI/OC/config.plist", config_plist)])
    }

    /// [`image`]'s layout holding `files`, each at its path from the volume's root, `/` between
    /// its names: each directory and file in a chain of its own, in the order first named.
    pub(crate) fn image_of(files: &[(&str, &[u8])]) -> Vec<u8> {
        image_laid_out(files, Layout::default())
    }

    /// How [`image_laid_out`] lays out its FAT32 volume beyond [`image_of`]'s.
    #[derive(Clone, Copy)]
    struct Layout {
        /// Its FATs: 1 in [`image_of`]'s layout, 2 as most volumes have.
        fats: u8,
        /// The FAT in use where the volume keeps its FATs apart (BPB_ExtFlags bit 7 and bits 0
        /// to 3); None where it mirrors them.
        active: Option<u8>,
        /// An FSInfo sector after the boot sector, with this count of free clusters
        /// (0xffffffff: unknown) and no hint of the next free one; None for no FSInfo.
        fsinfo: Option<u32>,
        /// Bytes of 0xaa after the volume, which the image holds and the volume does not, as
        /// another partition's would be: the boot sector's count of sectors ends the volume
        /// before them, while its FAT has entries for clusters past its end, as a FAT, a whole
        /// number of sectors, may.
        trailing: usize,
    }

    impl Default for Layout {
        fn default() -> Layout {
            Layout {
                fats: 1,
                active: None,
                fsinfo: None,
                trailing: 0,
            }
        }
    }

    /// Where [`image_laid_out`]'s volume starts.
    const ESP_AT: usize = 64 * 512;

    /// The FATs of an image [`image_laid_out`] made, in order.
    fn fats_of(img: &[u8]) -> Vec<&[u8]> {
        let b = &img[ESP_AT..ESP_AT + 512];
        let reserved = usize::from(le16(b, 14));
        let sectors = le32(b, 36) as usize;
        (0..usize::from(b[16]))
            .map(|n| &img[ESP_AT + (reserved + n * sectors) * 512..][..sectors * 512])
            .collect()
    }

    /// The free clusters of an image [`image_laid_out`] made, as its first FAT has them, of the
    /// clusters its boot sector's count of sectors holds.
    fn free_in_fat(img: &[u8]) -> u32 {
        let b = &img[ESP_AT..ESP_AT + 512];
        let used = usize::from(le16(b, 14)) + usize::from(b[16]) * le32(b, 36) as usize;
        let clusters = le32(b, 32) as usize - used + 2;
        let fat = fats_of(img)[0];
        (2..clusters)
            .filter(|&c| le32(fat, c * 4) & 0x0fff_ffff == 0)
            .count() as u32
    }

    /// The FSInfo sector's count of free clusters and hint of the next free one, of an image
    /// [`image_laid_out`] made with one.
    fn fsinfo_of(img: &[u8]) -> (u32, u32) {
        (le32(img, ESP_AT + 512 + 488), le32(img, ESP_AT + 512 + 492))
    }

    /// The free clusters [`image_laid_out`]'s volumes have after the allocated ones.
    const FREE: usize = 8;

    /// [`image_of`]'s volume holding `files`, laid out as `layout` says.
    fn image_laid_out(files: &[(&str, &[u8])], layout: Layout) -> Vec<u8> {
        enum Node {
            Dir(Vec<(String, usize)>),
            File(Vec<u8>),
        }
        let mut nodes = vec![Node::Dir(Vec::new())];
        for (path, bytes) in files {
            let names: Vec<&str> = path.split('/').collect();
            let mut at = 0;
            for (i, name) in names.iter().enumerate() {
                let Node::Dir(children) = &nodes[at] else {
                    panic!("{path}: a file on its way")
                };
                if let Some((_, c)) = children.iter().find(|(n, _)| n == name) {
                    at = *c;
                    continue;
                }
                nodes.push(if i + 1 == names.len() {
                    Node::File(bytes.to_vec())
                } else {
                    Node::Dir(Vec::new())
                });
                let c = nodes.len() - 1;
                if let Node::Dir(children) = &mut nodes[at] {
                    children.push((name.to_string(), c));
                }
                at = c;
            }
        }
        // A directory's entries: each child's long name, then its 8.3 entry; then the end.
        let entries_of = |children: &[(String, usize)], first: &[usize]| -> Vec<u8> {
            let mut d = Vec::new();
            for (name, c) in children {
                d.extend(long(name).concat());
                let short_name: [u8; 11] = format!("N{c:07}   ").into_bytes().try_into().unwrap();
                let (attr, size) = match &nodes[*c] {
                    Node::Dir(_) => (0x10, 0),
                    Node::File(b) => (0x20, b.len() as u32),
                };
                d.extend(short(&short_name, attr, first[*c] as u32, size));
            }
            d.extend([0u8; 32]);
            d
        };
        // Each node's clusters, 16 entries to a directory's, and its first (0 for an empty
        // file), the root's 2.
        let sizes: Vec<usize> = nodes
            .iter()
            .map(|n| match n {
                Node::Dir(children) => (children
                    .iter()
                    .map(|(name, _)| long(name).len() + 1)
                    .sum::<usize>()
                    + 1)
                .div_ceil(16),
                Node::File(b) => b.len().div_ceil(512),
            })
            .collect();
        let mut first = Vec::new();
        let mut next = 2;
        for s in &sizes {
            first.push(if *s == 0 { 0 } else { next });
            next += s;
        }
        const ESP: usize = ESP_AT;
        // Free clusters after the allocated ones, where an image's file can grow.
        let total = next + FREE;
        let put = |img: &mut Vec<u8>, at: usize, bytes: &[u8]| {
            img[at..at + bytes.len()].copy_from_slice(bytes)
        };
        // The boot sector, the FSInfo sector where there is one, the FATs, then cluster 2.
        let reserved = if layout.fsinfo.is_some() { 2 } else { 1 };
        let fat_sectors = (total * 4).div_ceil(512);
        let fat = |n: usize| ESP + (reserved + n * fat_sectors) * 512;
        let data = fat(usize::from(layout.fats));
        let cluster = |c: usize| data + (c - 2) * 512;
        let mut img = vec![0u8; cluster(total)];
        img.resize(cluster(total) + layout.trailing, 0xaa);
        put(&mut img, 512, b"EFI PART");
        put(&mut img, 512 + 72, &2u64.to_le_bytes());
        put(&mut img, 512 + 80, &1u32.to_le_bytes());
        put(&mut img, 512 + 84, &128u32.to_le_bytes());
        put(&mut img, 1024, &part::EFI_SYSTEM.to_bytes_le());
        put(&mut img, 1024 + 32, &(ESP as u64 / 512).to_le_bytes());
        put(
            &mut img,
            1024 + 40,
            &(cluster(total) as u64 / 512 - 1).to_le_bytes(),
        );
        put(&mut img, ESP + 11, &512u16.to_le_bytes());
        img[ESP + 13] = 1;
        put(&mut img, ESP + 14, &(reserved as u16).to_le_bytes());
        img[ESP + 16] = layout.fats;
        put(
            &mut img,
            ESP + 32,
            &(((cluster(total) - ESP) / 512) as u32).to_le_bytes(),
        );
        put(&mut img, ESP + 36, &(fat_sectors as u32).to_le_bytes());
        if let Some(a) = layout.active {
            put(&mut img, ESP + 40, &(0x80 | u16::from(a)).to_le_bytes());
        }
        put(&mut img, ESP + 44, &2u32.to_le_bytes());
        put(&mut img, ESP + 510, &[0x55, 0xaa]);
        if let Some(free) = layout.fsinfo {
            put(&mut img, ESP + 48, &1u16.to_le_bytes());
            let s = ESP + 512;
            put(&mut img, s, &0x4161_5252u32.to_le_bytes());
            put(&mut img, s + 484, &0x6141_7272u32.to_le_bytes());
            put(&mut img, s + 488, &free.to_le_bytes());
            put(&mut img, s + 492, &u32::MAX.to_le_bytes());
            put(&mut img, s + 508, &0xaa55_0000u32.to_le_bytes());
        }
        // The chains go into every FAT where the volume mirrors them, into the one in use alone
        // where it keeps them apart: the others read as all free.
        let chained: Vec<usize> = match layout.active {
            None => (0..usize::from(layout.fats)).map(fat).collect(),
            Some(a) => vec![fat(usize::from(a))],
        };
        for (n, (at, size)) in nodes.iter().zip(first.iter().zip(&sizes)) {
            for c in *at..*at + *size {
                let link = if c + 1 == at + size {
                    0x0fff_ffff
                } else {
                    c as u32 + 1
                };
                for f in &chained {
                    put(&mut img, f + c * 4, &link.to_le_bytes());
                }
            }
            let bytes = match n {
                Node::Dir(children) => entries_of(children, &first),
                Node::File(b) => b.clone(),
            };
            if *size > 0 {
                put(&mut img, cluster(*at), &bytes);
            }
        }
        img
    }

    /// `raw` as a qcow2 image, the format reims-util writes: version 2, clusters of 512 bytes,
    /// one L1 table, then the L2 tables, then each cluster holding a byte other than zero; a
    /// cluster of zeros is left unallocated.
    pub(crate) fn qcow2(raw: &[u8]) -> Vec<u8> {
        const BITS: u32 = 9;
        const CLUSTER: usize = 1 << BITS;
        const PER_TABLE: usize = CLUSTER / 8;
        let clusters = raw.len().div_ceil(CLUSTER);
        let tables = clusters.div_ceil(PER_TABLE).max(1);
        let l1_clusters = (tables * 8).div_ceil(CLUSTER);
        let l2_at = |t: usize| (1 + l1_clusters + t) * CLUSTER;
        let mut img = vec![0u8; l2_at(tables)];
        img[..4].copy_from_slice(b"QFI\xfb");
        img[4..8].copy_from_slice(&2u32.to_be_bytes());
        img[20..24].copy_from_slice(&BITS.to_be_bytes());
        img[24..32].copy_from_slice(&(raw.len() as u64).to_be_bytes());
        img[36..40].copy_from_slice(&(tables as u32).to_be_bytes());
        img[40..48].copy_from_slice(&(CLUSTER as u64).to_be_bytes());
        // Bit 63 of an entry: the cluster is used once, as QEMU marks the clusters it writes.
        for t in 0..tables {
            let e = l2_at(t) as u64 | 1 << 63;
            img[CLUSTER + t * 8..CLUSTER + t * 8 + 8].copy_from_slice(&e.to_be_bytes());
        }
        for (c, data) in raw.chunks(CLUSTER).enumerate() {
            if data.iter().all(|&b| b == 0) {
                continue;
            }
            let at = img.len();
            img.extend_from_slice(data);
            img.resize(at + CLUSTER, 0);
            let e = (at as u64 | 1 << 63).to_be_bytes();
            let slot = l2_at(c / PER_TABLE) + c % PER_TABLE * 8;
            img[slot..slot + 8].copy_from_slice(&e);
        }
        img
    }

    #[test]
    fn an_image_reads_as_reims_util_lays_it_out() {
        let d = std::env::temp_dir().join(format!("reims-ctl-oc-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join("opencore.img");
        std::fs::write(&p, image(plist("").as_bytes())).unwrap();
        let c = Config::read(&p, ImageFormat::Raw).unwrap();
        assert_eq!(c.identity().unwrap().serial, "C02D40VEPN5T");
        let p = d.join("opencore.qcow2");
        std::fs::write(&p, qcow2(&image(plist("").as_bytes()))).unwrap();
        let c = Config::read(&p, ImageFormat::Qcow2).unwrap();
        assert_eq!(c.identity().unwrap().serial, "C02D40VEPN5T");
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// An image rewritten in place to the length and the time of last write it had, as `cp -p`
    /// or `rsync -t` over it leave it, has another stamp: the time its file last changed, its
    /// ctime on macOS and Linux and its change time on Windows (NTFS's), which no program sets
    /// back, is later. So the pane reads it again (the [`KEPT`] answer drops).
    #[test]
    fn a_rewrite_keeping_length_and_time_of_last_write_changes_the_stamp() {
        let d = std::env::temp_dir().join(format!("reims-ctl-stamp-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join("opencore.img");
        let an_hour_ago = SystemTime::now() - Duration::from_secs(3600);
        let write = |bytes: &[u8]| {
            std::fs::write(&p, bytes).unwrap();
            let f = std::fs::File::options().write(true).open(&p).unwrap();
            f.set_modified(an_hour_ago).unwrap();
        };
        write(b"holds");
        let before = Stamp::of(&p).unwrap();
        // Past a tick of the clock the file system takes its times from: Windows' can be 16 ms.
        std::thread::sleep(Duration::from_millis(50));
        write(b"lacks");
        let after = Stamp::of(&p).unwrap();
        let _ = std::fs::remove_dir_all(&d);
        assert_eq!((after.len, after.modified), (before.len, before.modified));
        assert!(after.changed.is_some(), "no change time");
        assert!(after != before, "the rewrite kept the stamp");
    }

    /// The new image is set in the VM's settings as they are once it is made: what was saved
    /// while reims-util made it stays.
    #[test]
    fn renew_keeps_settings_saved_while_the_image_is_made() {
        let env = crate::testenv::Env::new("renew");
        let dir = env.root.join("vm");
        std::fs::create_dir_all(&dir).unwrap();
        let made = env.root.join("made.img");
        std::fs::write(&made, qcow2(&image(plist("").as_bytes()))).unwrap();
        std::fs::write(dir.join("opencore.img"), image(plist("").as_bytes())).unwrap();
        let config = |memory: u64| {
            format!(
                r#"
                name = "t"
                profile = "q35-x86_64"
                cpus = 2
                memory_mib = {memory}
                disk = "disk.qcow2"
                [q35]
                opencore = "opencore.img"
                opencore_format = "raw"
                firmware_code = "OVMF_CODE.fd"
                firmware_vars = "OVMF_VARS.fd"
                "#
            )
        };
        std::fs::write(dir.join(crate::vm::CONFIG_FILE), config(4096)).unwrap();
        let mut vm = Vm::load(&dir).unwrap();
        // reims-util makes the image, and meanwhile the VM's memory is saved (reims-ctl set).
        let util = env.root.join("reims-util");
        let argv = env.root.join("argv");
        let script = format!(
            "#!/bin/sh\nprintf '%s\\n' \"$@\" > {argv}\n\
             while [ \"$1\" != -o ]; do shift; done\ncp {made} \"$2\"\n\
             cat > {toml} <<'EOF'\n{config}\nEOF\necho '{{\"event\":\"done\",\"result\":{{}}}}'\n",
            argv = crate::testenv::sh(&argv),
            made = crate::testenv::sh(&made),
            toml = crate::testenv::sh(&dir.join(crate::vm::CONFIG_FILE)),
            config = config(8192),
        );
        let util = crate::testenv::program(&util, &script);
        env.set("REIMS_CTL_UTIL", &util);

        let said = renew(&mut vm, None, &mut |_| {}).unwrap();
        assert!(
            said.contains("the same iMac20,1, which runs macOS 10.15.6 to 26"),
            "{said}"
        );
        let saved = Vm::load(&dir).unwrap();
        assert_eq!(saved.config.memory_mib, 8192);
        let q = saved.config.q35.as_ref().unwrap();
        assert_eq!(q.opencore, Path::new("opencore.qcow2"));
        assert_eq!(q.opencore_format, ImageFormat::Qcow2);
        assert_eq!(vm.config, saved.config);
        // The old image sets no language, so the renewal sets none either.
        let argv = std::fs::read_to_string(&argv).unwrap();
        assert!(!argv.lines().any(|l| l == "--prev-lang"), "{argv}");
        // The image it replaced, the VM's own under another name, is gone.
        assert!(dir.join("opencore.qcow2").is_file());
        assert!(!dir.join("opencore.img").exists());
    }

    /// A renewal keeps the installer's language the old image sets, so a VM created with one
    /// keeps it, as it keeps the image's Mac.
    #[test]
    fn renew_keeps_the_installers_language() {
        let env = crate::testenv::Env::new("renew-lang");
        let dir = env.root.join("vm");
        std::fs::create_dir_all(&dir).unwrap();
        let made = env.root.join("made.img");
        std::fs::write(&made, qcow2(&image(plist("").as_bytes()))).unwrap();
        // The old image sets one, as an image made with --prev-lang zh-Hans:252 does.
        let old = plist("").replacen(
            "</dict></plist>",
            "<key>NVRAM</key><dict><key>Add</key><dict>\
             <key>7C436110-AB2A-4BBB-A880-FE41995C9F82</key><dict>\
             <key>prev-lang:kbd</key><data>emgtSGFuczoyNTI=</data>\
             </dict></dict></dict></dict></plist>",
            1,
        );
        std::fs::write(dir.join("opencore.img"), image(old.as_bytes())).unwrap();
        std::fs::write(
            dir.join(crate::vm::CONFIG_FILE),
            r#"
            name = "t"
            profile = "q35-x86_64"
            cpus = 2
            memory_mib = 4096
            disk = "disk.qcow2"
            [q35]
            opencore = "opencore.img"
            opencore_format = "raw"
            firmware_code = "OVMF_CODE.fd"
            firmware_vars = "OVMF_VARS.fd"
            "#,
        )
        .unwrap();
        let argv = env.root.join("argv");
        let script = format!(
            "#!/bin/sh\nprintf '%s\\n' \"$@\" > {argv}\n\
             while [ \"$1\" != -o ]; do shift; done\ncp {made} \"$2\"\n\
             echo '{{\"event\":\"done\",\"result\":{{}}}}'\n",
            argv = crate::testenv::sh(&argv),
            made = crate::testenv::sh(&made)
        );
        let util = crate::testenv::program(&env.root.join("reims-util"), &script);
        env.set("REIMS_CTL_UTIL", &util);
        let mut vm = Vm::load(&dir).unwrap();
        renew(&mut vm, None, &mut |_| {}).unwrap();
        let argv = std::fs::read_to_string(&argv).unwrap();
        let argv: Vec<&str> = argv.lines().collect();
        let at = argv
            .iter()
            .position(|l| *l == "--prev-lang")
            .unwrap_or_else(|| panic!("{argv:?}"));
        assert_eq!(argv.get(at + 1), Some(&"zh-Hans:252"), "{argv:?}");
    }

    /// The old image goes only where its path, resolved, names a file in the VM's directory
    /// other than the new image: an OpenCore path edited to `../other/oc.img` leaves that file
    /// be, and one spelling the new image's place another way, `sub/../opencore.qcow2`, leaves
    /// the new image.
    #[test]
    fn renew_deletes_no_file_but_an_old_one_in_the_vms_directory() {
        let env = crate::testenv::Env::new("renew-outside");
        let made = env.root.join("made.img");
        std::fs::write(&made, qcow2(&image(plist("").as_bytes()))).unwrap();
        let util = env.root.join("reims-util");
        let script = format!(
            "#!/bin/sh\nwhile [ \"$1\" != -o ]; do shift; done\ncp {} \"$2\"\n\
             echo '{{\"event\":\"done\",\"result\":{{}}}}'\n",
            crate::testenv::sh(&made)
        );
        let util = crate::testenv::program(&util, &script);
        env.set("REIMS_CTL_UTIL", &util);
        let renewed = |vm_dir: &str, opencore: &str, old: &Path| {
            let dir = env.root.join(vm_dir);
            std::fs::create_dir_all(dir.join("sub")).unwrap();
            std::fs::create_dir_all(old.parent().unwrap()).unwrap();
            std::fs::write(old, image(plist("").as_bytes())).unwrap();
            let config = format!(
                r#"
                name = "{vm_dir}"
                profile = "q35-x86_64"
                cpus = 2
                memory_mib = 4096
                disk = "disk.qcow2"
                [q35]
                opencore = "{opencore}"
                opencore_format = "raw"
                firmware_code = "OVMF_CODE.fd"
                firmware_vars = "OVMF_VARS.fd"
                "#
            );
            std::fs::write(dir.join(crate::vm::CONFIG_FILE), config).unwrap();
            let mut vm = Vm::load(&dir).unwrap();
            renew(&mut vm, None, &mut |_| {}).unwrap();
            dir
        };
        let outside = env.root.join("other/oc.img");
        let dir = renewed("a", "../other/oc.img", &outside);
        assert!(dir.join("opencore.qcow2").is_file());
        assert!(
            outside.is_file(),
            "a file outside the VM's directory was deleted"
        );
        let dir = renewed(
            "b",
            "sub/../opencore.qcow2",
            &env.root.join("b/opencore.qcow2"),
        );
        assert!(
            dir.join("opencore.qcow2").is_file(),
            "the new image was deleted"
        );
    }

    /// The image of a VM is made for its graphics: on reims-vgpu with the guest's kexts the
    /// tests carry, in their order, written to the data directory; on VMware SVGA with none.
    #[test]
    fn renew_makes_the_image_for_the_vms_graphics() {
        let env = crate::testenv::Env::new("renew-graphics");
        let dir = env.root.join("vm");
        std::fs::create_dir_all(&dir).unwrap();
        let made = env.root.join("made.img");
        std::fs::write(&made, qcow2(&image(plist("").as_bytes()))).unwrap();
        std::fs::write(dir.join("opencore.img"), image(plist("").as_bytes())).unwrap();
        let args = env.root.join("args");
        let util = env.root.join("reims-util");
        let script = format!(
            "#!/bin/sh\nprintf '%s\\n' \"$@\" > {args}\n\
             while [ \"$1\" != -o ]; do shift; done\ncp {made} \"$2\"\n\
             echo '{{\"event\":\"done\",\"result\":{{\"kexts\":[]}}}}'\n",
            args = crate::testenv::sh(&args),
            made = crate::testenv::sh(&made),
        );
        let util = crate::testenv::program(&util, &script);
        env.set("REIMS_CTL_UTIL", &util);
        let config = |graphics: &str| {
            format!(
                r#"
                name = "t"
                profile = "q35-x86_64"
                cpus = 2
                memory_mib = 4096
                disk = "disk.qcow2"
                {graphics}
                [q35]
                opencore = "opencore.img"
                opencore_format = "raw"
                firmware_code = "OVMF_CODE.fd"
                firmware_vars = "OVMF_VARS.fd"
                "#
            )
        };
        std::fs::write(dir.join(crate::vm::CONFIG_FILE), config("")).unwrap();
        let mut vm = Vm::load(&dir).unwrap();
        renew(&mut vm, None, &mut |_| {}).unwrap();
        let given = std::fs::read_to_string(&args).unwrap();
        let given: Vec<&str> = given.lines().collect();
        let added: Vec<&str> = given
            .windows(2)
            .filter(|w| w[0] == "--add-kext")
            .map(|w| w[1])
            .collect();
        let kexts = env.root.join("data").join("prebuilt");
        assert_eq!(added.len(), 2, "{given:?}");
        let sep = std::path::MAIN_SEPARATOR;
        assert!(
            added[0].starts_with(kexts.to_str().unwrap())
                && added[0].ends_with(&format!("{sep}A.kext,25.4.0,25.99.99")),
            "{added:?}"
        );
        assert!(added[1].ends_with(&format!("{sep}B.kext")), "{added:?}");
        let a = added[0].split(',').next().unwrap();
        assert!(Path::new(a).join("Contents/MacOS/A").is_file());
        assert!(!given.contains(&"--no-kexts"), "{given:?}");
        std::fs::write(dir.join("opencore.img"), image(plist("").as_bytes())).unwrap();
        std::fs::write(
            dir.join(crate::vm::CONFIG_FILE),
            config("graphics = \"vmware-svga\""),
        )
        .unwrap();
        let mut vm = Vm::load(&dir).unwrap();
        renew(&mut vm, None, &mut |_| {}).unwrap();
        let given = std::fs::read_to_string(&args).unwrap();
        assert!(!given.contains("--add-kext"), "{given}");
    }

    /// An image on reims-vgpu that already loads reims-vgpu's kexts, and other kexts and drivers
    /// of its own, keeps all of them: renewal replaces the guest's files only, allocating the
    /// room a larger executable needs, and leaves its config.plist as it was. The start after
    /// finds the image holding this reims-ctl's kexts, and changes nothing more.
    #[test]
    fn renew_keeps_an_images_other_kexts_and_drivers() {
        let env = crate::testenv::Env::new("renew-merge");
        let dir = env.root.join("vm");
        std::fs::create_dir_all(&dir).unwrap();
        let kexts = set_entries();
        let more: &[(&str, &[u8])] = &[
            ("EFI/OC/Drivers/apfs_aligned.efi", b"apfs"),
            (
                "EFI/OC/Kexts/Lilu.kext/Contents/Info.plist",
                b"<plist>lilu</plist>",
            ),
            ("EFI/OC/Kexts/Lilu.kext/Contents/MacOS/Lilu", b"lilu"),
        ];
        // A.kext's executable is empty, so replacing it needs a cluster the image has not
        // allocated.
        let image = image_loading(&kexts, b"", more);
        let old_config = plist(&kexts).into_bytes();
        let mut vm = on_reims_vgpu(&dir, &image, ImageFormat::Raw);
        let said = renew_keeping(&mut vm, None, &mut |_| {}).unwrap();
        assert!(said.contains("kept its OpenCore image"), "{said}");
        let q = vm.config.q35.as_ref().unwrap();
        assert_eq!(q.opencore, Path::new("opencore.img"));
        assert_eq!(q.opencore_format, ImageFormat::Raw);
        assert!(holds_guest_kexts(&vm));
        let read =
            |path: &str| read_file(&dir.join("opencore.img"), ImageFormat::Raw, path).unwrap();
        assert_eq!(
            read("EFI/OC/Kexts/A.kext/Contents/MacOS/A").as_deref(),
            Some(carried_a())
        );
        assert_eq!(
            read("EFI/OC/Kexts/A.kext/Contents/Info.plist").as_deref(),
            Some(&b"<plist>a</plist>"[..])
        );
        assert_eq!(
            read("EFI/OC/Kexts/B.kext/Contents/Info.plist").as_deref(),
            Some(&b"<plist>b</plist>"[..])
        );
        assert_eq!(
            read("EFI/OC/Kexts/Lilu.kext/Contents/MacOS/Lilu").as_deref(),
            Some(&b"lilu"[..])
        );
        assert_eq!(
            read("EFI/OC/Drivers/apfs_aligned.efi").as_deref(),
            Some(&b"apfs"[..])
        );
        assert_eq!(read(CONFIG_PLIST).unwrap(), old_config);
        // The next start finds it holding this reims-ctl's kexts: nothing is made or merged.
        assert!(older_guest_kexts(&vm).is_none() && !guest_kexts_differ(&vm));
    }

    /// An image of the user's own that loads the guest's kexts, each of its files on its volume,
    /// but out of the set's order, which a merge would keep, is made new, as an older image is:
    /// merged, it would still hold them out of order, and every start would merge it again.
    /// The start after the new image tells nothing.
    #[test]
    fn an_image_loading_the_set_out_of_order_is_made_new_once() {
        let env = crate::testenv::Env::new("merge-order");
        let dir = env.root.join("vm");
        std::fs::create_dir_all(&dir).unwrap();
        let kexts = set_entry("B.kext") + &set_entry("A.kext");
        let image = image_loading(&kexts, b"another build", &[]);
        let (mut v, args) = older_set_vm(&env, &dir, &image);
        assert_eq!(older_guest_kexts(&v), Some(OlderKexts::Builds));
        let mut said = Vec::new();
        let warned = crate::runtime::prepare(&mut v, &mut |s| said.push(s.to_string()));
        assert!(warned.is_empty(), "{warned:?}");
        assert!(
            said.iter().any(|s| s.contains("a new OpenCore image")),
            "{said:?}"
        );
        assert!(
            std::fs::read_to_string(&args)
                .unwrap()
                .contains("--add-kext")
        );
        assert_eq!(
            v.config.q35.as_ref().unwrap().opencore,
            Path::new("opencore.qcow2")
        );
        std::fs::remove_file(&args).unwrap();
        let mut said = Vec::new();
        crate::runtime::prepare(&mut v, &mut |s| said.push(s.to_string()));
        assert!(said.is_empty() && !args.exists(), "{said:?}");
    }

    /// With no network, a start whose new image needs a download waits for nothing: reims-util ends
    /// at its first failure, the start says once that the VM runs on the image it has, which stays
    /// as it was, and the next start with a network makes the new one.
    #[test]
    fn a_start_with_no_network_keeps_the_image_it_has() {
        let env = crate::testenv::Env::new("renew-offline");
        let dir = env.root.join("vm");
        std::fs::create_dir_all(&dir).unwrap();
        let image = qcow2(&image_loading(&set_entries(), b"another build", &[]));
        let (_, args) = older_set_vm(&env, &dir, &image);
        let mut v = on_reims_vgpu(&dir, &image, ImageFormat::Qcow2);
        // A reims-util that needs a file it can't have, and would try again for long.
        let tries = "#!/bin/sh\n\
                     echo '{\"event\":\"step\",\"message\":\"Downloading OpenCore 1.0.8\"}'\n\
                     echo '{\"event\":\"note\",\"message\":\"Network is unreachable: trying again \
                     in 2 s\"}'\nsleep 60\n";
        let made = std::env::var("REIMS_CTL_UTIL").unwrap();
        let util = crate::testenv::program(&env.root.join("reims-util-offline"), tries);
        env.set("REIMS_CTL_UTIL", &util);
        reims_util::tests::OFFLINE_HERE.set(Some(true));
        let mut said = Vec::new();
        let warned = crate::runtime::prepare(&mut v, &mut |s| said.push(s.to_string()));
        assert_eq!(warned.len(), 1, "{warned:?}");
        assert!(
            warned[0].contains("downloading OpenCore 1.0.8: this computer has no network")
                && warned[0].contains("starts on the image it has")
                && !warned[0].contains("update-opencore"),
            "{warned:?}"
        );
        assert!(!said.iter().any(|s| s.contains("trying again")), "{said:?}");
        assert_eq!(std::fs::read(dir.join("opencore.qcow2")).unwrap(), image);
        assert!(older_guest_kexts(&v).is_some() && !args.exists());
        // Back online, the next start makes it.
        env.set("REIMS_CTL_UTIL", &made);
        reims_util::tests::OFFLINE_HERE.set(Some(false));
        let warned = crate::runtime::prepare(&mut v, &mut |_| {});
        assert!(warned.is_empty() && args.exists(), "{warned:?}");
        assert!(older_guest_kexts(&v).is_none());
    }

    /// An image a merge can't take is made new, by the installed reims-util, as before merges:
    /// a qcow2 one, as every image reims-ctl makes is and one the user gave may be; a raw one
    /// lacking one of the files the set writes, or whose entry for a kext of the set loads it
    /// otherwise than reims-util's does (no executable, another executable or plist, another
    /// architecture, other Darwin versions, or a key of another type than a string); and, on other
    /// graphics, one that loads the set with every file, which is made without it. The old image
    /// stays in the VM's directory, as opencore.old.img or opencore.old.qcow2 by its format.
    #[test]
    fn an_image_a_merge_cannot_take_is_made_new() {
        let env = crate::testenv::Env::new("merge-not");
        let dir = env.root.join("vm");
        std::fs::create_dir_all(&dir).unwrap();
        let set = set_entries();
        let whole = image_loading(&set, b"another build", &[]);
        let no_info: Vec<u8> = image_of(&[
            ("EFI/OC/config.plist", plist(&set).as_bytes()),
            (
                "EFI/OC/Kexts/A.kext/Contents/MacOS/A",
                &b"another build"[..],
            ),
            (
                "EFI/OC/Kexts/B.kext/Contents/Info.plist",
                &b"<plist>b</plist>"[..],
            ),
        ]);
        let no_path = image_loading(
            &(enabled("A.kext") + &enabled("B.kext")),
            b"another build",
            &[],
        );
        // A.kext's entry changed as `from` to `to`.
        let a_entry = |from: &str, to: &str| {
            let a = set_entry("A.kext");
            assert!(a.contains(from), "{from}");
            let kexts = a.replace(from, to) + &set_entry("B.kext");
            image_loading(&kexts, b"another build", &[])
        };
        // B.kext's entry, which names no executable, changed as `from` to `to`.
        let b_entry = |from: &str, to: &str| {
            let b = set_entry("B.kext");
            assert!(b.contains(from), "{from}");
            let kexts = set_entry("A.kext") + &b.replace(from, to);
            image_loading(&kexts, b"another build", &[])
        };
        for (case, image, format) in [
            ("qcow2", qcow2(&whole), ImageFormat::Qcow2),
            ("a file lacking", no_info, ImageFormat::Raw),
            ("no executable path", no_path, ImageFormat::Raw),
            (
                "another executable path",
                a_entry(">Contents/MacOS/A<", ">Contents/MacOS/B<"),
                ImageFormat::Raw,
            ),
            (
                "another plist path",
                a_entry(">Contents/Info.plist<", ">Contents/Other.plist<"),
                ImageFormat::Raw,
            ),
            (
                "another architecture",
                a_entry(">x86_64<", ">i386<"),
                ImageFormat::Raw,
            ),
            (
                "a MaxKernel below the set's",
                a_entry(">25.99.99<", ">24.0.0<"),
                ImageFormat::Raw,
            ),
            (
                "a MinKernel above the set's",
                a_entry(">25.4.0<", ">26.0.0<"),
                ImageFormat::Raw,
            ),
            (
                "an executable path of another type than a string",
                b_entry(
                    "<key>ExecutablePath</key><string></string>",
                    "<key>ExecutablePath</key><integer>1</integer>",
                ),
                ImageFormat::Raw,
            ),
        ] {
            let (_, args) = older_set_vm(&env, &dir, &[]);
            let mut v = on_reims_vgpu(&dir, &image, format);
            let said = renew_keeping(&mut v, None, &mut |_| {}).unwrap();
            assert!(said.contains("a new OpenCore image"), "{case}: {said}");
            assert!(
                std::fs::read_to_string(&args)
                    .unwrap()
                    .contains("--add-kext"),
                "{case}"
            );
            assert!(holds_guest_kexts(&v), "{case}");
            std::fs::remove_file(&args).unwrap();
            // The old image stays as the VM's kept one, under the name for its format.
            let old = dir.join(kept_name(format));
            assert!(said.contains("its old image is kept as"), "{case}: {said}");
            assert_eq!(std::fs::read(&old).unwrap(), image, "{case}");
            std::fs::remove_file(&old).unwrap();
            if format == ImageFormat::Raw {
                assert!(!dir.join("opencore.img").exists(), "{case}");
            } else {
                // The empty raw image older_set_vm gave the VM before its qcow2 one, which its
                // settings no longer name.
                std::fs::remove_file(dir.join("opencore.img")).unwrap();
            }
        }
        // On VMware SVGA, the image is made without the set.
        let (_, args) = older_set_vm(&env, &dir, &[]);
        let mut v = on_reims_vgpu(&dir, &whole, ImageFormat::Raw);
        v.config.graphics = Some(Graphics::VmwareSvga);
        v.save().unwrap();
        let said = renew_keeping(&mut v, None, &mut |_| {}).unwrap();
        assert!(said.contains("a new OpenCore image"), "{said}");
        assert!(
            !std::fs::read_to_string(&args)
                .unwrap()
                .contains("--add-kext")
        );
    }

    /// An image listing a kext of the set in a disabled entry, naming no executable, before the
    /// enabled entry OpenCore loads it by is kept: the enabled entry is the one read.
    #[test]
    fn a_disabled_entry_before_a_kexts_own_is_passed_over() {
        let env = crate::testenv::Env::new("merge-disabled");
        let dir = env.root.join("vm");
        std::fs::create_dir_all(&dir).unwrap();
        let kexts = disabled("A.kext") + &set_entries();
        let image = image_loading(&kexts, b"another build", &[]);
        let mut vm = on_reims_vgpu(&dir, &image, ImageFormat::Raw);
        let said = renew_keeping(&mut vm, None, &mut |_| {}).unwrap();
        assert!(said.contains("kept its OpenCore image"), "{said}");
    }

    /// A merge keeps the image's config.plist, which holds its boot selection: the selection it
    /// has, given, keeps the image, and another makes it new, by the installed reims-util, as
    /// given.
    #[test]
    fn a_boot_selection_other_than_the_images_makes_it_new() {
        let env = crate::testenv::Env::new("merge-picker");
        let dir = env.root.join("vm");
        std::fs::create_dir_all(&dir).unwrap();
        let shown = plist(&set_entries()).replacen(
            "<key>Kernel</key>",
            "<key>Misc</key><dict><key>Boot</key><dict><key>ShowPicker</key><true/></dict></dict>\
             <key>Kernel</key>",
            1,
        );
        let image = image_of_config(&shown, b"another build", &[]);
        let (mut v, args) = older_set_vm(&env, &dir, &image);
        let said = renew_keeping(&mut v, Some(true), &mut |_| {}).unwrap();
        assert!(said.contains("kept its OpenCore image"), "{said}");
        assert!(!args.exists());
        let said = renew_keeping(&mut v, Some(false), &mut |_| {}).unwrap();
        assert!(said.contains("a new OpenCore image"), "{said}");
        assert!(said.contains("its boot selection off"), "{said}");
        assert!(
            std::fs::read_to_string(&args)
                .unwrap()
                .contains("--add-kext")
        );
    }

    /// What update-opencore and the interface's "Make a new OpenCore image" ask for ([`renew`]) is
    /// a new image, by the installed reims-util, of an image a merge could keep as well.
    #[test]
    fn an_asked_for_renewal_makes_a_new_image_of_one_a_merge_could_keep() {
        let env = crate::testenv::Env::new("merge-asked");
        let dir = env.root.join("vm");
        std::fs::create_dir_all(&dir).unwrap();
        let image = image_loading(&set_entries(), b"another build", &[]);
        let (mut v, args) = older_set_vm(&env, &dir, &image);
        let said = renew(&mut v, None, &mut |_| {}).unwrap();
        assert!(said.contains("a new OpenCore image"), "{said}");
        assert!(
            std::fs::read_to_string(&args)
                .unwrap()
                .contains("--add-kext")
        );
        assert_eq!(
            v.config.q35.as_ref().unwrap().opencore,
            Path::new("opencore.qcow2")
        );
        assert!(holds_guest_kexts(&v));
    }

    /// A start's renewal that makes a raw image new, one of the user's own whose entries load the
    /// set on every Darwin version, with no MinKernel or MaxKernel, never removes it: it stays in
    /// the VM's directory as opencore.old.img, which the start's line names. The next such
    /// renewal replaces that file, so a VM keeps one; a file there that is not the image kept, or
    /// that changed since, is refused before reims-util runs, with the image, the settings and
    /// that file as they were, and the start's warning says to move it, naming no command that
    /// would make the image new keeping none. An image outside the VM's directory stays where it
    /// is, which the line names.
    #[test]
    fn a_raw_image_a_start_makes_new_stays_in_the_vms_directory() {
        let env = crate::testenv::Env::new("made-kept");
        let dir = env.root.join("vm");
        std::fs::create_dir_all(&dir).unwrap();
        let kept = dir.join("opencore.old.img");
        let unbounded = |a: &[u8]| {
            let kexts = set_entries();
            assert!(kexts.contains(">25.4.0<") && kexts.contains(">25.99.99<"));
            let kexts = kexts.replace(">25.4.0<", "><").replace(">25.99.99<", "><");
            image_loading(&kexts, a, &[])
        };
        // `v` given `bytes` as its raw image, at `named` (in its directory, where relative).
        let given = |v: &mut Vm, named: &Path, bytes: &[u8]| {
            std::fs::write(v.path(named), bytes).unwrap();
            let q = v.config.q35.as_mut().unwrap();
            q.opencore = named.to_path_buf();
            q.opencore_format = ImageFormat::Raw;
            v.save().unwrap();
        };
        // What a start of `v` says, and warns of.
        let started = |v: &mut Vm| {
            let mut said = Vec::new();
            let warned = crate::runtime::prepare(v, &mut |s| said.push(s.to_string()));
            (said.join("\n"), warned.join("\n"))
        };

        let first = unbounded(b"first build");
        let (mut v, args) = older_set_vm(&env, &dir, &first);
        let (said, warned) = started(&mut v);
        assert!(warned.is_empty(), "{warned}");
        assert!(said.contains("a new OpenCore image"), "{said}");
        assert!(
            said.contains("its old image is kept as") && said.contains("opencore.old.img"),
            "{said}"
        );
        assert_eq!(std::fs::read(&kept).unwrap(), first);
        assert!(!dir.join("opencore.img").exists());
        std::fs::remove_file(&args).unwrap();

        // Given a raw image again, the next start that makes it new replaces the one kept.
        let second = unbounded(b"second build");
        given(&mut v, Path::new("opencore.img"), &second);
        let (said, warned) = started(&mut v);
        assert!(warned.is_empty(), "{warned}");
        assert!(said.contains("its old image is kept as"), "{said}");
        assert_eq!(std::fs::read(&kept).unwrap(), second);
        assert!(!dir.join("opencore.img").exists());
        std::fs::remove_file(&args).unwrap();

        // A file there that is not the image kept, as one the user put there or changed is not.
        std::fs::write(&kept, b"the user's").unwrap();
        let third = unbounded(b"third build");
        given(&mut v, Path::new("opencore.img"), &third);
        let settings = std::fs::read(dir.join(crate::vm::CONFIG_FILE)).unwrap();
        let (said, warned) = started(&mut v);
        assert!(
            warned.contains("opencore.old.img, which is not the image a renewal kept there"),
            "{said} {warned}"
        );
        // The warning names no command that makes the image new keeping no old one, as
        // update-opencore does: it says what to move, and what the next start then does.
        assert!(
            !warned.contains("update-opencore")
                && warned.contains("move it")
                && warned.contains("its next start then makes it"),
            "{warned}"
        );
        assert!(!args.exists());
        assert_eq!(std::fs::read(&kept).unwrap(), b"the user's");
        assert_eq!(std::fs::read(dir.join("opencore.img")).unwrap(), third);
        assert_eq!(
            std::fs::read(dir.join(crate::vm::CONFIG_FILE)).unwrap(),
            settings
        );

        // An image outside the VM's directory stays where it is.
        let outside = env.root.join("outside.img");
        let fourth = unbounded(b"fourth build");
        given(&mut v, &outside, &fourth);
        let (said, warned) = started(&mut v);
        assert!(warned.is_empty(), "{warned}");
        assert!(
            said.contains("its old image stays at") && said.contains("outside.img"),
            "{said}"
        );
        assert_eq!(std::fs::read(&outside).unwrap(), fourth);
        assert_eq!(std::fs::read(&kept).unwrap(), b"the user's");
    }

    /// A start's renewal that makes a qcow2 image new keeps it, as it keeps a raw one: one given
    /// to create --opencore, which copies a qcow2 image to opencore.qcow2, where the new image is
    /// made, that loads a kext of the user's own and an older set, stays in the VM's directory as
    /// opencore.old.qcow2, which the start's line names and the VM's settings record. It takes
    /// the place of the raw image an earlier renewal kept as opencore.old.img, a VM keeping one:
    /// that file goes where its bytes are those recorded, and a file of the user's there stays. A
    /// link at opencore.qcow2 is replaced, and its target stays as it was, which the line names.
    #[test]
    fn a_qcow2_image_a_start_makes_new_is_kept() {
        let env = crate::testenv::Env::new("made-kept-qcow2");
        let dir = env.root.join("vm");
        std::fs::create_dir_all(&dir).unwrap();
        let (kept_raw, kept) = (dir.join("opencore.old.img"), dir.join("opencore.old.qcow2"));
        // What a start of `v` says, and warns of.
        let started = |v: &mut Vm| {
            let mut said = Vec::new();
            let warned = crate::runtime::prepare(v, &mut |s| said.push(s.to_string()));
            (said.join("\n"), warned.join("\n"))
        };
        // The SHA-256 the VM's settings record of the image kept.
        let recorded = || Vm::load(&dir).unwrap().config.q35.unwrap().opencore_kept;
        // A qcow2 image of the user's own, loading a kext of its own and B.kext of the set alone.
        let own = |build: &[u8]| {
            qcow2(&image_loading(
                &(enabled("Own.kext") + &enabled("B.kext")),
                build,
                &[],
            ))
        };

        // An earlier renewal kept the VM's raw image.
        let raw = image_of(&[("EFI/OC/config.plist", plist(&enabled("B.kext")).as_bytes())]);
        let (mut v, _) = older_set_vm(&env, &dir, &raw);
        let (said, warned) = started(&mut v);
        assert!(
            warned.is_empty() && said.contains("opencore.old.img"),
            "{said} {warned}"
        );
        assert_eq!(std::fs::read(&kept_raw).unwrap(), raw);

        // Given a qcow2 image, at opencore.qcow2, the next start that makes it new keeps it.
        let given = own(b"first build");
        std::fs::write(dir.join("opencore.qcow2"), &given).unwrap();
        let (said, warned) = started(&mut v);
        assert!(warned.is_empty(), "{warned}");
        assert!(
            said.contains("its old image is kept as") && said.contains("opencore.old.qcow2"),
            "{said}"
        );
        assert_eq!(std::fs::read(&kept).unwrap(), given);
        assert_eq!(recorded(), Some(sha256_of(&kept).unwrap()));
        assert!(!kept_raw.exists());
        assert!(holds_guest_kexts(&v));

        // A file of the user's at opencore.old.img stays; the qcow2 image kept is replaced.
        std::fs::write(&kept_raw, b"the user's").unwrap();
        let again = own(b"second build");
        std::fs::write(dir.join("opencore.qcow2"), &again).unwrap();
        let (said, warned) = started(&mut v);
        assert!(
            warned.is_empty() && said.contains("its old image is kept as"),
            "{said} {warned}"
        );
        assert_eq!(std::fs::read(&kept).unwrap(), again);
        assert_eq!(std::fs::read(&kept_raw).unwrap(), b"the user's");

        // A link at opencore.qcow2 is replaced; its target, outside, stays as it was.
        #[cfg(unix)]
        {
            let outside = env.root.join("outside.qcow2");
            let third = own(b"third build");
            std::fs::write(&outside, &third).unwrap();
            std::fs::remove_file(dir.join("opencore.qcow2")).unwrap();
            std::os::unix::fs::symlink(&outside, dir.join("opencore.qcow2")).unwrap();
            let (said, warned) = started(&mut v);
            assert!(warned.is_empty(), "{warned}");
            assert!(
                said.contains("its old image stays at") && said.contains("outside.qcow2"),
                "{said}"
            );
            assert_eq!(std::fs::read(&outside).unwrap(), third);
            let made = std::fs::symlink_metadata(dir.join("opencore.qcow2")).unwrap();
            assert!(made.is_file());
            assert_eq!(std::fs::read(&kept).unwrap(), again);
        }
    }

    /// A raw image of the user's own that a merge can't take, loading B.kext of the set alone,
    /// told from others by `build`, in a file of its own.
    fn raw_of(build: &[u8]) -> Vec<u8> {
        let config = plist(&enabled("B.kext"));
        image_of(&[
            ("EFI/OC/config.plist", config.as_bytes()),
            ("EFI/OC/build.txt", build),
        ])
    }

    /// `v` given `bytes` as its raw image, at `named` (in its directory, where relative).
    fn given_raw(v: &mut Vm, named: &Path, bytes: &[u8]) {
        std::fs::write(v.path(named), bytes).unwrap();
        let q = v.config.q35.as_mut().unwrap();
        q.opencore = named.to_path_buf();
        q.opencore_format = ImageFormat::Raw;
        v.save().unwrap();
    }

    /// A start's renewal whose move of the old image to opencore.old.img fails, as one out of a
    /// directory that keeps its entries does, leaves it where it was, which the line names, and
    /// the VM's settings recording the image kept before, which is still there: the next renewal
    /// that makes a raw image new replaces that one, its bytes being those recorded. The line
    /// names the old image as the VM's settings name it, '..' and all.
    #[cfg(unix)]
    #[test]
    fn a_failed_move_of_the_old_image_leaves_the_kept_one_recorded() {
        use std::os::unix::fs::PermissionsExt;
        let env = crate::testenv::Env::new("made-kept-stuck");
        let dir = env.root.join("vm");
        let sub = dir.join("sub");
        std::fs::create_dir_all(&sub).unwrap();
        let kept = dir.join("opencore.old.img");
        let recorded = || Vm::load(&dir).unwrap().config.q35.unwrap().opencore_kept;
        let first = raw_of(b"first");
        let (mut v, _) = older_set_vm(&env, &dir, &first);
        renew_keeping(&mut v, None, &mut |_| {}).unwrap();
        assert_eq!(std::fs::read(&kept).unwrap(), first);
        let first_kept = recorded();
        assert_eq!(first_kept, Some(sha256_of(&kept).unwrap()));

        let second = raw_of(b"second");
        given_raw(&mut v, Path::new("sub/../sub/opencore.img"), &second);
        let mode = |m: u32| {
            std::fs::set_permissions(&sub, std::fs::Permissions::from_mode(m)).unwrap();
        };
        mode(0o555);
        // As root, the directory's mode keeps nothing in it: no move fails to test.
        if std::fs::write(sub.join("probe"), b"").is_ok() {
            mode(0o755);
            return;
        }
        let said = renew_keeping(&mut v, None, &mut |_| {});
        mode(0o755);
        let said = said.unwrap();
        assert!(
            said.contains("its old image stays at") && said.contains("couldn't be moved to"),
            "{said}"
        );
        // Named as the VM's settings named it.
        let named = paths::tilde(&dir.join("sub/../sub/opencore.img"));
        assert!(said.contains(&format!("stays at {named},")), "{said}");
        assert_eq!(std::fs::read(sub.join("opencore.img")).unwrap(), second);
        assert_eq!(std::fs::read(&kept).unwrap(), first);
        // Beside it, the image that was to go there: a renewal stopped at the move may have moved
        // it.
        let both = recorded().unwrap();
        assert!(both.split(' ').any(|d| Some(d) == first_kept.as_deref()));

        let third = raw_of(b"third");
        given_raw(&mut v, Path::new("opencore.img"), &third);
        let said = renew_keeping(&mut v, None, &mut |_| {}).unwrap();
        assert!(said.contains("its old image is kept as"), "{said}");
        assert_eq!(std::fs::read(&kept).unwrap(), third);
    }

    /// A start's renewal leaves the image kept before as it is where it changed while the new
    /// image was made, as a write of the user's to it would change it: a raw image to be moved
    /// over it stays where it was, which the line names, and a qcow2 image at the made image's
    /// path, to be linked over it, refuses the renewal, the image, the settings and that file as
    /// they were.
    #[test]
    fn a_kept_image_written_while_a_renewal_runs_stays() {
        let env = crate::testenv::Env::new("made-kept-written");
        let dir = env.root.join("vm");
        std::fs::create_dir_all(&dir).unwrap();
        let (kept_raw, kept) = (dir.join("opencore.old.img"), dir.join("opencore.old.qcow2"));
        let first = raw_of(b"first");
        let (mut v, _) = older_set_vm(&env, &dir, &first);
        let util = std::env::var_os("REIMS_CTL_UTIL").unwrap();
        renew_keeping(&mut v, None, &mut |_| {}).unwrap();
        assert_eq!(std::fs::read(&kept_raw).unwrap(), first);
        // A reims-util that writes a byte to `file` as it makes the new image.
        let writing = |file: &Path, n: u32| {
            let script = format!(
                "#!/bin/sh\nprintf x >> {file}\nwhile [ \"$1\" != -o ]; do shift; done\n\
                 cp {made} \"$2\"\necho '{{\"event\":\"done\",\"result\":{{}}}}'\n",
                file = crate::testenv::sh(file),
                made = crate::testenv::sh(&env.root.join("made.img")),
            );
            crate::testenv::program(&env.root.join(format!("reims-util-writing-{n}")), &script)
        };
        let written = |bytes: &[u8]| [bytes, &b"x"[..]].concat();

        let second = raw_of(b"second");
        given_raw(&mut v, Path::new("opencore.img"), &second);
        env.set("REIMS_CTL_UTIL", writing(&kept_raw, 1));
        let said = renew_keeping(&mut v, None, &mut |_| {}).unwrap();
        assert!(
            said.contains("its old image stays at") && said.contains("changed while"),
            "{said}"
        );
        assert_eq!(std::fs::read(&kept_raw).unwrap(), written(&first));
        assert_eq!(std::fs::read(dir.join("opencore.img")).unwrap(), second);

        // The VM's image, which reims-util made, is kept as opencore.old.qcow2 at the next.
        env.set("REIMS_CTL_UTIL", &util);
        let made = std::fs::read(dir.join("opencore.qcow2")).unwrap();
        renew_keeping(&mut v, None, &mut |_| {}).unwrap();
        assert_eq!(std::fs::read(&kept).unwrap(), made);
        let image = identity(&dir.join("opencore.qcow2"));
        let settings = std::fs::read(dir.join(crate::vm::CONFIG_FILE)).unwrap();
        env.set("REIMS_CTL_UTIL", writing(&kept, 2));
        let e = renew_keeping(&mut v, None, &mut |_| {}).unwrap_err();
        assert!(
            e.is::<KeepsImage>() && format!("{e:#}").contains("changed while"),
            "{e:#}"
        );
        assert_eq!(identity(&dir.join("opencore.qcow2")), image);
        assert_eq!(std::fs::read(&kept).unwrap(), written(&made));
        assert_eq!(
            std::fs::read(dir.join(crate::vm::CONFIG_FILE)).unwrap(),
            settings
        );
        assert!(!dir.join("opencore.new.qcow2").exists());
    }

    /// A FIFO at opencore.old.img, or any other file there that is not a regular one, is refused
    /// by name before anything reads it, as a read of a FIFO no program writes would wait for
    /// good: no reims-util runs, and the image, the settings and the FIFO stay as they were.
    #[cfg(unix)]
    #[test]
    fn a_fifo_at_the_kept_images_name_is_refused_unread() {
        use std::os::unix::fs::FileTypeExt;
        use std::sync::atomic::{AtomicBool, Ordering};
        let env = crate::testenv::Env::new("made-kept-fifo");
        let dir = env.root.join("vm");
        std::fs::create_dir_all(&dir).unwrap();
        let kept = dir.join("opencore.old.img");
        let (mut v, args) = older_set_vm(&env, &dir, &raw_of(b"first"));
        renew_keeping(&mut v, None, &mut |_| {}).unwrap();
        std::fs::remove_file(&kept).unwrap();
        let fifo = std::process::Command::new("mkfifo").arg(&kept).status();
        assert!(fifo.unwrap().success());
        let second = raw_of(b"second");
        given_raw(&mut v, Path::new("opencore.img"), &second);
        let settings = std::fs::read(dir.join(crate::vm::CONFIG_FILE)).unwrap();
        std::fs::remove_file(&args).unwrap();
        // A read of the FIFO would never return: the test ends there instead.
        let done = std::sync::Arc::new(AtomicBool::new(false));
        let watch = done.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_secs(30));
            if !watch.load(Ordering::SeqCst) {
                eprintln!("the renewal still reads the FIFO after 30 s");
                std::process::abort();
            }
        });
        let refused = renew_keeping(&mut v, None, &mut |_| {});
        done.store(true, Ordering::SeqCst);
        let e = refused.unwrap_err();
        assert!(
            e.is::<KeepsImage>()
                && format!("{e:#}").contains("opencore.old.img, which is not the image a renewal"),
            "{e:#}"
        );
        assert!(!args.exists());
        assert!(
            std::fs::symlink_metadata(&kept)
                .unwrap()
                .file_type()
                .is_fifo()
        );
        assert_eq!(std::fs::read(dir.join("opencore.img")).unwrap(), second);
        assert_eq!(
            std::fs::read(dir.join(crate::vm::CONFIG_FILE)).unwrap(),
            settings
        );
    }

    /// A raw image the VM's settings name at opencore.qcow2, where a renewal writes the image it
    /// makes, is kept by a start's renewal that makes it new, as one elsewhere in the VM's
    /// directory is, as opencore.old.img: before the new image replaces it. reims-ctl writes no
    /// such settings: create copies a raw image it is given to opencore.img, a made image is
    /// qcow2, and settings that name no format read as qcow2. Only settings edited by hand name
    /// one.
    #[test]
    fn a_raw_image_at_the_made_images_path_is_kept() {
        let env = crate::testenv::Env::new("made-at-qcow2");
        let dir = env.root.join("vm");
        std::fs::create_dir_all(&dir).unwrap();
        let image = image_of(&[("EFI/OC/config.plist", plist(&enabled("B.kext")).as_bytes())]);
        let (mut v, args) = older_set_vm(&env, &dir, &image);
        std::fs::rename(dir.join("opencore.img"), dir.join("opencore.qcow2")).unwrap();
        let q = v.config.q35.as_mut().unwrap();
        q.opencore = "opencore.qcow2".into();
        assert_eq!(q.opencore_format, ImageFormat::Raw);
        v.save().unwrap();
        let said = renew_keeping(&mut v, None, &mut |_| {}).unwrap();
        assert!(
            said.contains("its old image is kept as") && said.contains("opencore.old.img"),
            "{said}"
        );
        assert!(args.exists());
        assert_eq!(std::fs::read(dir.join("opencore.old.img")).unwrap(), image);
        let q = v.config.q35.clone().unwrap();
        assert_eq!(q.opencore, Path::new("opencore.qcow2"));
        assert_eq!(q.opencore_format, ImageFormat::Qcow2);
        assert!(holds_guest_kexts(&v));
    }

    /// The start after a start's renewal renews nothing, and runs no reims-util, whether the
    /// renewal kept the image or made it new: for an image of the user's own that loads the set as
    /// reims-util's does, or its executable path in another case; one with a disabled entry of a
    /// kext of ours before its own; one with files of its own in our kexts' bundles, which stay;
    /// one that loads the set in another order; and one with a kext of ours disabled.
    #[test]
    fn the_start_after_a_renewal_renews_nothing() {
        let env = crate::testenv::Env::new("merge-once");
        let none: &[(&str, &[u8])] = &[];
        let extra: &[(&str, &[u8])] = &[
            ("EFI/OC/Kexts/A.kext/Contents/Resources/extra.txt", b"x"),
            (
                "EFI/OC/Kexts/B.kext/Contents/PlugIns/C.kext/Contents/Info.plist",
                b"<plist>c</plist>",
            ),
        ];
        let a_disabled = set_entry("A.kext").replace("<true/>", "<false/>");
        let lower = set_entry("A.kext").replace(">Contents/MacOS/A<", ">contents/macos/a<");
        for (case, kexts, more, kept) in [
            ("as reims-util's", set_entries(), none, true),
            ("in another case", lower + &set_entry("B.kext"), none, true),
            (
                "a disabled entry first",
                disabled("A.kext") + &set_entries(),
                none,
                true,
            ),
            ("files of its own", set_entries(), extra, true),
            (
                "in another order",
                set_entry("B.kext") + &set_entry("A.kext"),
                none,
                false,
            ),
            (
                "a kext disabled",
                a_disabled + &set_entry("B.kext"),
                none,
                false,
            ),
        ] {
            let dir = env.root.join(case.replace(' ', "-"));
            std::fs::create_dir_all(&dir).unwrap();
            let image = image_loading(&kexts, b"another build", more);
            let (mut v, args) = older_set_vm(&env, &dir, &image);
            assert!(older_guest_kexts(&v).is_some(), "{case}");
            let mut said = Vec::new();
            let warned = crate::runtime::prepare(&mut v, &mut |s| said.push(s.to_string()));
            assert!(warned.is_empty(), "{case}: {warned:?}");
            let done = if kept {
                "kept its OpenCore image"
            } else {
                "a new OpenCore image"
            };
            assert!(said.iter().any(|s| s.contains(done)), "{case}: {said:?}");
            assert_eq!(args.exists(), !kept, "{case}");
            assert!(holds_guest_kexts(&v), "{case}");
            let q = v.config.q35.clone().unwrap();
            for (path, bytes) in more {
                let read = read_file(&v.path(&q.opencore), q.opencore_format, path).unwrap();
                assert_eq!(read.as_deref(), Some(*bytes), "{case}: {path}");
            }
            let _ = std::fs::remove_file(&args);
            let mut said = Vec::new();
            let warned = crate::runtime::prepare(&mut v, &mut |s| said.push(s.to_string()));
            assert!(
                warned.is_empty() && said.is_empty() && !args.exists(),
                "{case}: {said:?} {warned:?}"
            );
        }
    }

    /// Where A.kext's executable is in [`set_files`]' images.
    const A_EXE: &str = "EFI/OC/Kexts/A.kext/Contents/MacOS/A";

    /// The files of an image of the user's own that loads the set the tests carry, A's
    /// executable `a`: ten other kexts listed before the set's, so the set's entries are past the
    /// first cluster of EFI/OC/Kexts, and twenty other files before A's executable, so its
    /// entry is past the first two of its directory's.
    fn set_files(config: &str, a: &'static [u8]) -> Vec<(String, Vec<u8>)> {
        let mut files = vec![(
            "EFI/OC/config.plist".to_string(),
            config.as_bytes().to_vec(),
        )];
        files.extend((0..10).map(|i| {
            (
                format!("EFI/OC/Kexts/Other{i:02}.kext/Contents/Info.plist"),
                b"<plist>o</plist>".to_vec(),
            )
        }));
        files.extend((0..20).map(|i| {
            (
                format!("EFI/OC/Kexts/A.kext/Contents/MacOS/tool{i:02}"),
                b"t".to_vec(),
            )
        }));
        for (path, bytes) in [
            (
                "EFI/OC/Kexts/A.kext/Contents/Info.plist",
                &b"<plist>a</plist>"[..],
            ),
            (A_EXE, a),
            (
                "EFI/OC/Kexts/B.kext/Contents/Info.plist",
                &b"<plist>b</plist>"[..],
            ),
        ] {
            files.push((path.to_string(), bytes.to_vec()));
        }
        files
    }

    /// [`image_laid_out`] of `files`.
    fn laid_out(files: &[(String, Vec<u8>)], layout: Layout) -> Vec<u8> {
        let files: Vec<(&str, &[u8])> = files
            .iter()
            .map(|(p, b)| (p.as_str(), b.as_slice()))
            .collect();
        image_laid_out(&files, layout)
    }

    /// A merge into a volume of two FATs, as most have, writes each change of a chain into both,
    /// which stay equal, and keeps the FSInfo sector's count of free clusters equal to the FAT's,
    /// its hint of the next free cluster after the one it allocated: as A's executable grows,
    /// from no cluster to one, and as it shrinks, from six to one. The entries it changes are
    /// past the first cluster of their directories, as in a directory of many entries.
    #[test]
    fn a_merge_writes_every_fat_and_the_free_count() {
        let env = crate::testenv::Env::new("merge-fats");
        let dir = env.root.join("vm");
        std::fs::create_dir_all(&dir).unwrap();
        let config = plist(&set_entries());
        let layout = Layout {
            fats: 2,
            fsinfo: Some(FREE as u32),
            ..Layout::default()
        };
        // A's executable, of this reims-ctl's set, takes one cluster.
        assert!(carried_a().len() <= 512);
        for (case, old_a, free_after) in [
            ("grows", &[][..], FREE as u32 - 1),
            ("shrinks", &[7u8; 3000][..], FREE as u32 + 5),
        ] {
            let image = laid_out(&set_files(&config, old_a), layout);
            assert_eq!(free_in_fat(&image), FREE as u32, "{case}");
            {
                let p = env.root.join("before.img");
                std::fs::write(&p, &image).unwrap();
                let disk = Disk::open(&p, ImageFormat::Raw).unwrap();
                let fat = Fat32::open(&disk, esp(&disk).unwrap()).unwrap();
                for path in ["EFI/OC/Kexts/A.kext", A_EXE] {
                    let (_, slot, _) = fat.find_slot(path).unwrap().unwrap();
                    assert!(slot >= 512, "{case}: {path} at {slot}");
                }
            }
            let mut vm = on_reims_vgpu(&dir, &image, ImageFormat::Raw);
            let said = renew_keeping(&mut vm, None, &mut |_| {}).unwrap();
            assert!(said.contains("kept its OpenCore image"), "{case}: {said}");
            let merged = std::fs::read(dir.join("opencore.img")).unwrap();
            let fats = fats_of(&merged);
            assert!(fats[0] == fats[1], "{case}: the FATs differ");
            assert_ne!(fats_of(&image)[0], fats[0], "{case}: no chain changed");
            let free = free_in_fat(&merged);
            assert_eq!(free, free_after, "{case}");
            let (count, hint) = fsinfo_of(&merged);
            assert_eq!(count, free, "{case}");
            let first = {
                let disk = Disk::open(&dir.join("opencore.img"), ImageFormat::Raw).unwrap();
                let fat = Fat32::open(&disk, esp(&disk).unwrap()).unwrap();
                assert_eq!(
                    fat.read_file(A_EXE).unwrap().as_deref(),
                    Some(carried_a()),
                    "{case}"
                );
                fat.find(A_EXE).unwrap().unwrap().cluster
            };
            if old_a.is_empty() {
                assert_eq!(hint, first + 1, "{case}");
            } else {
                assert_eq!(hint, u32::MAX, "{case}");
            }
        }
    }

    /// A volume that keeps its FATs apart (BPB_ExtFlags bit 7) is read through the one it names
    /// in use, and a merge writes that one alone: the other, which reads as all free here, stays
    /// as it was.
    #[test]
    fn a_volume_keeping_its_fats_apart_is_merged_in_the_one_in_use() {
        let env = crate::testenv::Env::new("merge-active-fat");
        let dir = env.root.join("vm");
        std::fs::create_dir_all(&dir).unwrap();
        let config = plist(&set_entries());
        let layout = Layout {
            fats: 2,
            active: Some(1),
            ..Layout::default()
        };
        let image = laid_out(&set_files(&config, b""), layout);
        let mut vm = on_reims_vgpu(&dir, &image, ImageFormat::Raw);
        let said = renew_keeping(&mut vm, None, &mut |_| {}).unwrap();
        assert!(said.contains("kept its OpenCore image"), "{said}");
        let merged = std::fs::read(dir.join("opencore.img")).unwrap();
        assert!(fats_of(&merged)[0].iter().all(|&b| b == 0));
        assert_ne!(fats_of(&image)[1], fats_of(&merged)[1]);
        assert_eq!(
            read_file(&dir.join("opencore.img"), ImageFormat::Raw, A_EXE)
                .unwrap()
                .as_deref(),
            Some(carried_a())
        );
    }

    /// A volume whose FAT has entries past the volume's end, with more bytes of the image after
    /// it, as another partition's would be: a file that needs more clusters than the volume has
    /// free is refused before anything is written, and one that needs as many as it has free
    /// takes them, writing nothing past the volume's end.
    #[test]
    fn a_merge_allocates_nothing_past_the_volume() {
        let env = crate::testenv::Env::new("merge-past");
        std::fs::create_dir_all(&env.root).unwrap();
        let config = plist(&set_entries());
        let layout = Layout {
            trailing: 64 << 10,
            ..Layout::default()
        };
        let image = laid_out(&set_files(&config, b""), layout);
        let p = env.root.join("opencore.img");
        std::fs::write(&p, &image).unwrap();
        let disk = Disk::open_rw(&p, ImageFormat::Raw).unwrap();
        let fat = Fat32::open(&disk, esp(&disk).unwrap()).unwrap();
        let refused = fat
            .replace(A_EXE, &[1u8; (FREE + 4) * 512])
            .unwrap_err()
            .to_string();
        assert!(refused.contains("has no room for"), "{refused}");
        assert!(
            std::fs::read(&p).unwrap() == image,
            "a write before the refusal"
        );
        // In the image as it was, as many as it has free are taken.
        drop(fat);
        drop(disk);
        std::fs::write(&p, &image).unwrap();
        let disk = Disk::open_rw(&p, ImageFormat::Raw).unwrap();
        let fat = Fat32::open(&disk, esp(&disk).unwrap()).unwrap();
        fat.replace(A_EXE, &[1u8; FREE * 512]).unwrap();
        assert_eq!(
            fat.read_file(A_EXE).unwrap().as_deref(),
            Some(&[1u8; FREE * 512][..])
        );
        let after = std::fs::read(&p).unwrap();
        assert!(after[after.len() - (64 << 10)..].iter().all(|&b| b == 0xaa));
    }

    /// A volume the guest wrote, which may be corrupt or hostile, is read and merged into with an
    /// error where its chains or fields are wrong, never a panic, a loop or a write past the
    /// volume: each cluster's FAT entry set in turn to free, reserved, itself, past the volume or
    /// the bad cluster's mark; the entry of A's executable's directory naming no cluster or one
    /// past the volume; and the boot sector's fields naming no cluster, no FAT or a FAT past the
    /// image. Where A's executable's own chain loops or leaves the volume, its replacement is
    /// refused, naming that. The directory entry's rows check only that the replacement is
    /// refused, whatever the error, and the boot sector's rows only that nothing panics, loops or
    /// writes past the volume, whatever the reads and the replacement answer.
    #[test]
    fn a_corrupt_volume_is_an_error_never_a_panic_a_loop_or_a_write_past_it() {
        let env = crate::testenv::Env::new("merge-corrupt");
        std::fs::create_dir_all(&env.root).unwrap();
        let config = plist(&set_entries());
        const TRAILING: usize = 4096;
        let layout = Layout {
            fats: 2,
            fsinfo: Some(FREE as u32),
            trailing: TRAILING,
            ..Layout::default()
        };
        let base = laid_out(&set_files(&config, &[3u8; 1300]), layout);
        let p = env.root.join("opencore.img");
        std::fs::write(&p, &base).unwrap();
        let (a_chain, a_dir_entry, clusters, fat_at) = {
            let disk = Disk::open(&p, ImageFormat::Raw).unwrap();
            let fat = Fat32::open(&disk, esp(&disk).unwrap()).unwrap();
            let mut chain = vec![fat.find(A_EXE).unwrap().unwrap().cluster];
            while chain.len() < 3 {
                let mut next = [0u8; 4];
                disk.read(fat.fat + u64::from(*chain.last().unwrap()) * 4, &mut next)
                    .unwrap();
                chain.push(u32::from_le_bytes(next));
            }
            let (dir, slot, _) = fat
                .find_slot("EFI/OC/Kexts/A.kext/Contents/MacOS")
                .unwrap()
                .unwrap();
            let c = fat.cluster_at(dir, slot as u64 / 512).unwrap();
            let entry = fat.data + u64::from(c - 2) * 512 + slot as u64 % 512;
            (chain, entry as usize, fat.clusters, fat.fat as usize)
        };
        let fat_len = fats_of(&base)[0].len();
        // What each read and the replacement give, the replacement's error where it has one.
        let run = |img: &[u8]| -> Option<String> {
            std::fs::write(&p, img).unwrap();
            let disk = Disk::open_rw(&p, ImageFormat::Raw).unwrap();
            let fat = Fat32::open(&disk, esp(&disk).ok()?).ok()?;
            let _ = fat.read_file(CONFIG_PLIST);
            let _ = fat.holds(A_EXE, carried_a());
            let replaced = fat.replace(A_EXE, &[9u8; 2000]);
            let after = std::fs::read(&p).unwrap();
            assert!(
                after[after.len() - TRAILING..].iter().all(|&b| b == 0xaa),
                "a write past the volume"
            );
            replaced.err().map(|e| e.to_string())
        };
        let set = |img: &mut Vec<u8>, at: usize, v: u32| {
            img[at..at + 4].copy_from_slice(&v.to_le_bytes());
        };
        for c in 2..clusters {
            for v in [0, 1, c, clusters, clusters + 5, 0x0fff_fff0, 0x0fff_fff7] {
                let mut img = base.clone();
                for f in 0..2 {
                    set(&mut img, fat_at + f * fat_len + c as usize * 4, v);
                }
                let refused = run(&img);
                if a_chain[..2].contains(&c) && v != 0 && v != 1 {
                    let refused = refused.unwrap_or_default();
                    let named = if v == c {
                        "loops"
                    } else {
                        "leaves its FAT32 volume"
                    };
                    assert!(refused.contains(named), "{c} -> {v:#x}: {refused}");
                }
            }
        }
        for v in [0u32, 1, clusters, 0x0fff_fff0] {
            let mut img = base.clone();
            img[a_dir_entry + 20..a_dir_entry + 22]
                .copy_from_slice(&((v >> 16) as u16).to_le_bytes());
            img[a_dir_entry + 26..a_dir_entry + 28].copy_from_slice(&(v as u16).to_le_bytes());
            assert!(run(&img).is_some(), "{v:#x}");
        }
        for (at, bytes) in [
            (11, &[0u8, 0][..]),
            (13, &[0]),
            (16, &[0]),
            (36, &[0xff, 0xff, 0xff, 0x0f]),
            (44, &[0, 0, 0, 0]),
            (44, &[0xf0, 0xff, 0xff, 0x0f]),
        ] {
            let mut img = base.clone();
            let at = ESP_AT + at;
            img[at..at + bytes.len()].copy_from_slice(bytes);
            run(&img);
        }
    }

    /// A volume the guest or another program wrote, which may be corrupt or hostile, each row
    /// [`set_files`]' volume of two mirrored FATs and an FSInfo sector changed one way: its
    /// replacement of A's executable ends in an error naming what is wrong, with the image as it
    /// was, or in the right bytes, with both FATs equal and the FSInfo sector's count of free
    /// clusters the FAT's; and nothing is ever written past the volume.
    #[test]
    fn a_hostile_volume_ends_in_an_error_or_the_right_bytes() {
        let env = crate::testenv::Env::new("merge-hostile");
        std::fs::create_dir_all(&env.root).unwrap();
        const TRAILING: usize = 4096;
        let layout = Layout {
            fats: 2,
            fsinfo: Some(FREE as u32),
            trailing: TRAILING,
            ..Layout::default()
        };
        let base = laid_out(&set_files(&plist(&set_entries()), &[3u8; 1300]), layout);
        let p = env.root.join("opencore.img");
        std::fs::write(&p, &base).unwrap();
        // A's executable's chain and directory entry, its directory's chain, and the FAT.
        let (a, a_entry, dir, clusters, fat_at) = {
            let disk = Disk::open(&p, ImageFormat::Raw).unwrap();
            let fat = Fat32::open(&disk, esp(&disk).unwrap()).unwrap();
            let (dir, slot, e) = fat.find_slot(A_EXE).unwrap().unwrap();
            let a = fat.file_chain(A_EXE, &e).unwrap();
            let c = fat.cluster_at(dir, slot as u64 / 512).unwrap();
            let a_entry = (fat.cluster(c).unwrap() + slot as u64 % 512) as usize;
            let mut chain = vec![dir];
            while chain.len() < 3 {
                chain.push(fat.next(*chain.last().unwrap()).unwrap());
            }
            (a, a_entry, chain, fat.clusters, fat.fat as usize)
        };
        assert_eq!(a.len(), 3);
        let fat_len = fats_of(&base)[0].len();
        // How a row changes the volume: not at all; a byte; bytes from an offset; cluster `c`'s
        // entry in both FATs, to `v`; or A's chain's entries, their reserved bits set.
        enum Change {
            None,
            Byte(usize, u8),
            Put(usize, Vec<u8>),
            Link(u32, u32),
            Reserved,
        }
        let link = |img: &mut Vec<u8>, c: u32, v: u32| {
            for f in 0..2 {
                let at = fat_at + f * fat_len + c as usize * 4;
                img[at..at + 4].copy_from_slice(&v.to_le_bytes());
            }
        };
        let change = |img: &mut Vec<u8>, how: &Change| match how {
            Change::None => {}
            Change::Byte(at, b) => img[*at] = *b,
            Change::Put(at, bytes) => img[*at..*at + bytes.len()].copy_from_slice(bytes),
            Change::Link(c, v) => link(img, *c, *v),
            Change::Reserved => {
                for (i, &c) in a.iter().enumerate() {
                    let next = a.get(i + 1).copied().unwrap_or(0x0fff_ffff);
                    link(img, c, 0xa000_0000 | next);
                }
            }
        };
        let bpb = |at: usize| ESP_AT + at;
        let le = |v: u64, n: usize| v.to_le_bytes()[..n].to_vec();
        let new_a = [9u8; 2000];
        let full = [9u8; (FREE + 4) * 512];
        let (new_a, full, none) = (&new_a[..], &full[..], &[][..]);
        let leaves = Some("leaves its FAT32 volume");
        let early = Some("ends before its size");
        for (case, how, bytes, refused) in [
            (
                "its long names, its directory across clusters",
                Change::None,
                new_a,
                None,
            ),
            ("an empty new file", Change::None, none, None),
            (
                "FAT entries with their reserved bits set",
                Change::Reserved,
                new_a,
                None,
            ),
            ("no FAT", Change::Byte(bpb(16), 0), new_a, Some("no FAT")),
            (
                "FATs of no sectors",
                Change::Put(bpb(36), le(0, 4)),
                new_a,
                Some("not FAT32"),
            ),
            (
                "sectors of no bytes",
                Change::Put(bpb(11), le(0, 2)),
                new_a,
                Some("0-byte sectors"),
            ),
            (
                "sectors of 256 bytes",
                Change::Put(bpb(11), le(256, 2)),
                new_a,
                Some("256-byte sectors"),
            ),
            (
                "clusters of no sectors",
                Change::Byte(bpb(13), 0),
                new_a,
                Some("no clusters"),
            ),
            (
                "a count of sectors ending in its FATs",
                Change::Put(bpb(32), le(3, 4)),
                new_a,
                Some("no data area"),
            ),
            (
                "a FAT in use past its FATs",
                Change::Put(bpb(40), le(0x85, 2)),
                new_a,
                Some("names FAT 5 in use"),
            ),
            (
                "a GPT whose entries lie past any image",
                Change::Put(512 + 72, le(u64::MAX / 2, 8)),
                new_a,
                Some("past the image's end"),
            ),
            (
                "a GPT whose EFI system partition lies past any image",
                Change::Put(1024 + 32, le(u64::MAX / 2, 8)),
                new_a,
                Some("ends before it starts"),
            ),
            (
                "a chain naming cluster 0",
                Change::Link(a[0], 0),
                new_a,
                early,
            ),
            (
                "a chain naming cluster 1",
                Change::Link(a[0], 1),
                new_a,
                early,
            ),
            (
                "a chain naming the bad cluster's mark",
                Change::Link(a[0], 0x0fff_fff7),
                new_a,
                leaves,
            ),
            (
                "a chain naming a cluster past the volume",
                Change::Link(a[0], clusters),
                new_a,
                leaves,
            ),
            (
                "a chain that loops",
                Change::Link(a[1], a[0]),
                new_a,
                Some("loops"),
            ),
            (
                "a chain ending early",
                Change::Link(a[1], 0x0fff_ffff),
                new_a,
                early,
            ),
            (
                "a size its chain runs past",
                Change::Put(a_entry + 28, le(1000, 4)),
                new_a,
                Some("runs past its size"),
            ),
            (
                "a size past what reims-ctl reads",
                Change::Put(a_entry + 28, le(MOST + 1, 4)),
                new_a,
                Some("more than reims-ctl reads"),
            ),
            (
                "a size with no first cluster",
                Change::Put(a_entry + 26, le(0, 2)),
                new_a,
                early,
            ),
            (
                "a first cluster past the volume",
                Change::Put(a_entry + 26, le(u64::from(clusters), 2)),
                new_a,
                leaves,
            ),
            (
                "a directory of the file's name",
                Change::Byte(a_entry + 11, 0x10),
                new_a,
                Some("is a directory"),
            ),
            (
                "its directory's chain naming a cluster past the volume",
                Change::Link(dir[0], clusters),
                new_a,
                leaves,
            ),
            (
                "its directory's chain looping",
                Change::Link(dir[1], dir[0]),
                new_a,
                Some("loops"),
            ),
            (
                "sectors of 600 bytes",
                Change::Put(bpb(11), le(600, 2)),
                new_a,
                Some("600-byte sectors"),
            ),
            (
                "sectors of 8192 bytes",
                Change::Put(bpb(11), le(8192, 2)),
                new_a,
                Some("8192-byte sectors"),
            ),
            (
                "no count of sectors, a FAT past its partition",
                Change::Put(bpb(32), le(0, 4)),
                full,
                Some("has no room"),
            ),
            (
                "a chain ending in a free cluster",
                Change::Link(a[2], 0),
                new_a,
                Some("not at its end mark"),
            ),
            (
                "a chain ending in a reserved entry",
                Change::Link(a[2], 1),
                new_a,
                Some("not at its end mark"),
            ),
            (
                "a volume too full for the new file",
                Change::None,
                full,
                Some("has no room"),
            ),
        ] {
            let mut img = base.clone();
            change(&mut img, &how);
            std::fs::write(&p, &img).unwrap();
            let replaced = (|| -> Result<()> {
                let disk = Disk::open_rw(&p, ImageFormat::Raw)?;
                Fat32::open(&disk, esp(&disk)?)?.replace(A_EXE, bytes)
            })();
            let after = std::fs::read(&p).unwrap();
            assert!(
                after[after.len() - TRAILING..].iter().all(|&b| b == 0xaa),
                "{case}: a write past the volume"
            );
            match (replaced, refused) {
                (Err(e), Some(named)) => {
                    let e = format!("{e:#}");
                    assert!(e.contains(named), "{case}: {e}");
                    assert!(after == img, "{case}: written before its error");
                }
                (Ok(()), None) => {
                    let read = read_file(&p, ImageFormat::Raw, A_EXE).unwrap();
                    assert_eq!(read.as_deref(), Some(bytes), "{case}");
                    let fats = fats_of(&after);
                    assert!(fats[0] == fats[1], "{case}: the FATs differ");
                    assert_eq!(fsinfo_of(&after).0, free_in_fat(&after), "{case}");
                }
                (got, _) => panic!("{case}: {got:?}"),
            }
        }
        // The reserved bits of the entries a replacement rewrites stay as they were.
        let mut img = base.clone();
        change(&mut img, &Change::Reserved);
        std::fs::write(&p, &img).unwrap();
        {
            let disk = Disk::open_rw(&p, ImageFormat::Raw).unwrap();
            let fat = Fat32::open(&disk, esp(&disk).unwrap()).unwrap();
            fat.replace(A_EXE, new_a).unwrap();
        }
        let after = std::fs::read(&p).unwrap();
        for f in fats_of(&after) {
            for &c in &a {
                assert_eq!(le32(f, c as usize * 4) >> 28, 0xa, "cluster {c}");
            }
        }
    }

    /// An image whose file of the set has a chain a merge could not follow is refused before it
    /// is copied: the renewal's error names the chain, and the image, the VM's settings and its
    /// directory stay as they were.
    #[test]
    fn a_merge_refuses_a_broken_chain_before_it_copies() {
        let env = crate::testenv::Env::new("merge-broken");
        let dir = env.root.join("vm");
        std::fs::create_dir_all(&dir).unwrap();
        let layout = Layout {
            fats: 2,
            ..Layout::default()
        };
        let probe = env.root.join("probe.img");
        std::fs::write(
            &probe,
            laid_out(&set_files(&plist(&set_entries()), &[3u8; 1300]), layout),
        )
        .unwrap();
        {
            let disk = Disk::open_rw(&probe, ImageFormat::Raw).unwrap();
            let fat = Fat32::open(&disk, esp(&disk).unwrap()).unwrap();
            let e = fat.find(A_EXE).unwrap().unwrap();
            let a = fat.file_chain(A_EXE, &e).unwrap();
            fat.set_next(a[1], a[0]).unwrap();
        }
        let image = std::fs::read(&probe).unwrap();
        let mut v = on_reims_vgpu(&dir, &image, ImageFormat::Raw);
        let listed = |d: &Path| {
            let mut names: Vec<_> = std::fs::read_dir(d)
                .unwrap()
                .map(|e| e.unwrap().file_name())
                .filter(|n| n != crate::hold::LOCK)
                .collect();
            names.sort();
            names
        };
        let before = listed(&dir);
        let settings = std::fs::read(dir.join(crate::vm::CONFIG_FILE)).unwrap();
        let refused = renew_keeping(&mut v, None, &mut |_| {}).unwrap_err();
        assert!(format!("{refused:#}").contains("loops"), "{refused:#}");
        assert_eq!(std::fs::read(dir.join("opencore.img")).unwrap(), image);
        assert_eq!(
            std::fs::read(dir.join(crate::vm::CONFIG_FILE)).unwrap(),
            settings
        );
        assert_eq!(listed(&dir), before);
    }

    /// A merge never removes the VM's image, nor the image of the user's own it was given, and
    /// never leaves the VM's settings naming no image, nor a copy behind: for an image named in
    /// another case than the one a merge writes, which a file system that matches names without
    /// regard to case (APFS's and NTFS's default) takes for that one; one outside the VM's
    /// directory, which stays; a link in it to one outside, which goes while its target stays; a
    /// read-only one; one at the path a merge writes its copy at, and one whose directory holds
    /// another file or a directory where the kept image goes, which are refused before the copy;
    /// and a merge that fails after the copy, on a volume too full for the new kexts. A refusal
    /// or a failure leaves the image, the settings and the other file as they were.
    #[test]
    fn a_merge_keeps_the_vms_image_and_the_users_own() {
        let env = crate::testenv::Env::new("merge-files");
        std::fs::create_dir_all(env.root.join("elsewhere")).unwrap();
        let image = image_loading(&set_entries(), b"another build", &[]);
        // An image whose A.kext executable is empty and whose volume has no free cluster.
        let full = {
            let p = env.root.join("full.img");
            std::fs::write(&p, image_loading(&set_entries(), b"", &[])).unwrap();
            {
                let disk = Disk::open_rw(&p, ImageFormat::Raw).unwrap();
                let fat = Fat32::open(&disk, esp(&disk).unwrap()).unwrap();
                let mut free = Vec::new();
                fat.scan_free(2, &mut |c| {
                    free.push(c);
                    true
                })
                .unwrap();
                for c in free {
                    fat.set_next(c, 0x0fff_ffff).unwrap();
                }
            }
            std::fs::read(&p).unwrap()
        };
        // A VM in a directory of its own whose settings name `named` as its image, with `bytes`
        // at `at` (in its directory, where relative).
        let vm_with = |case: &str, named: &str, at: &Path, bytes: &[u8]| {
            let dir = env.root.join(case.replace(' ', "-"));
            std::fs::create_dir_all(&dir).unwrap();
            on_reims_vgpu(&dir, bytes, ImageFormat::Raw);
            std::fs::remove_file(dir.join("opencore.img")).unwrap();
            std::fs::write(dir.join(at), bytes).unwrap();
            let file = dir.join(crate::vm::CONFIG_FILE);
            let settings = std::fs::read_to_string(&file)
                .unwrap()
                .replace("\"opencore.img\"", &format!("{named:?}"));
            std::fs::write(&file, settings).unwrap();
            (dir.clone(), Vm::load(&dir).unwrap())
        };
        let merged = |case: &str, dir: &Path, v: &mut Vm| {
            let said = renew_keeping(v, None, &mut |_| {}).unwrap();
            assert!(said.contains("kept its OpenCore image"), "{case}: {said}");
            let q = v.config.q35.clone().unwrap();
            assert_eq!(q.opencore, Path::new("opencore.img"), "{case}");
            assert_eq!(Vm::load(dir).unwrap().config, v.config, "{case}");
            assert!(v.path(&q.opencore).is_file(), "{case}");
            assert!(holds_guest_kexts(v), "{case}");
            assert!(!dir.join("opencore.new.img").exists(), "{case}");
        };
        let refused = |case: &str, dir: &Path, v: &mut Vm, named: &str| {
            let file = dir.join(crate::vm::CONFIG_FILE);
            let settings = std::fs::read(&file).unwrap();
            let q = v.config.q35.clone().unwrap();
            let before = std::fs::read(v.path(&q.opencore)).unwrap();
            let e = renew_keeping(v, None, &mut |_| {}).unwrap_err();
            assert!(format!("{e:#}").contains(named), "{case}: {e:#}");
            assert_eq!(std::fs::read(&file).unwrap(), settings, "{case}");
            assert_eq!(
                std::fs::read(v.path(&q.opencore)).unwrap(),
                before,
                "{case}"
            );
            assert!(
                !dir.join("opencore.new.img").exists()
                    || q.opencore == Path::new("opencore.new.img"),
                "{case}"
            );
        };

        let case = "in another case";
        let (dir, mut v) = vm_with(case, "OpenCore.img", Path::new("OpenCore.img"), &image);
        merged(case, &dir, &mut v);

        let case = "outside its directory";
        let user = env.root.join("elsewhere").join("user.img");
        let (dir, mut v) = vm_with(case, user.to_str().unwrap(), &user, &image);
        merged(case, &dir, &mut v);
        assert_eq!(std::fs::read(&user).unwrap(), image, "{case}");

        #[cfg(unix)]
        {
            let case = "a link to one outside";
            let target = env.root.join("elsewhere").join("target.img");
            std::fs::write(&target, &image).unwrap();
            let (dir, mut v) = vm_with(case, "link.img", Path::new("spare.img"), &image);
            std::os::unix::fs::symlink(&target, dir.join("link.img")).unwrap();
            merged(case, &dir, &mut v);
            assert!(
                std::fs::symlink_metadata(dir.join("link.img")).is_err(),
                "{case}"
            );
            assert_eq!(std::fs::read(&target).unwrap(), image, "{case}");
        }

        let case = "read-only";
        let (dir, mut v) = vm_with(case, "opencore.img", Path::new("opencore.img"), &image);
        let mut perm = std::fs::metadata(dir.join("opencore.img"))
            .unwrap()
            .permissions();
        perm.set_readonly(true);
        std::fs::set_permissions(dir.join("opencore.img"), perm).unwrap();
        merged(case, &dir, &mut v);

        let case = "at the copy's path";
        let (dir, mut v) = vm_with(
            case,
            "opencore.new.img",
            Path::new("opencore.new.img"),
            &image,
        );
        refused(case, &dir, &mut v, "where a renewal writes its new image");

        let case = "a volume too full";
        let (dir, mut v) = vm_with(case, "opencore.img", Path::new("opencore.img"), &full);
        refused(case, &dir, &mut v, "has no room");

        let not_its_own = "which is not the OpenCore image its settings name";
        let case = "another file where the image goes";
        let (dir, mut v) = vm_with(case, "user.img", Path::new("user.img"), &image);
        std::fs::write(dir.join("opencore.img"), b"the user's").unwrap();
        refused(case, &dir, &mut v, not_its_own);
        assert_eq!(
            std::fs::read(dir.join("opencore.img")).unwrap(),
            b"the user's"
        );

        let case = "a directory where the image goes";
        let (dir, mut v) = vm_with(case, "user.img", Path::new("user.img"), &image);
        std::fs::create_dir_all(dir.join("opencore.img").join("held")).unwrap();
        refused(case, &dir, &mut v, not_its_own);
        assert!(dir.join("opencore.img").join("held").is_dir());
    }

    /// A merge over a link at the VM's image path, to a read-only image outside the VM's
    /// directory, replaces the link and leaves its target as it was: no write to it, nor a change
    /// of its permissions, as making it writable for the rename would be.
    #[cfg(unix)]
    #[test]
    fn a_merge_leaves_a_links_read_only_target_as_it_was() {
        let env = crate::testenv::Env::new("merge-link-target");
        let dir = env.root.join("vm");
        std::fs::create_dir_all(&dir).unwrap();
        let image = image_loading(&set_entries(), b"another build", &[]);
        let target = env.root.join("read-only.img");
        std::fs::write(&target, &image).unwrap();
        let mut perm = std::fs::metadata(&target).unwrap().permissions();
        perm.set_readonly(true);
        std::fs::set_permissions(&target, perm).unwrap();
        let mut v = on_reims_vgpu(&dir, &image, ImageFormat::Raw);
        std::fs::remove_file(dir.join("opencore.img")).unwrap();
        std::os::unix::fs::symlink(&target, dir.join("opencore.img")).unwrap();
        let said = renew_keeping(&mut v, None, &mut |_| {}).unwrap();
        assert!(said.contains("kept its OpenCore image"), "{said}");
        let perm = std::fs::metadata(&target).unwrap().permissions();
        assert!(perm.readonly());
        assert_eq!(std::fs::read(&target).unwrap(), image);
        let kept = std::fs::symlink_metadata(dir.join("opencore.img"));
        assert!(kept.unwrap().is_file());
    }

    /// A merge copies the whole image before it writes into the copy, so a raw image larger than
    /// a merge takes ([`MERGE_MOST`]), which loads the set with every file, is not merged: the
    /// start's renewal makes it new, by the installed reims-util, as it makes any image a merge
    /// can't take, warning of nothing, and keeps the old one as opencore.old.img, byte for byte,
    /// its SHA-256 recorded in the VM's settings. One of the bound's size is merged. The bound is
    /// set below and at the image's size here, so the test makes no image of a gibibyte.
    #[test]
    fn an_image_larger_than_a_merge_copies_is_made_new_and_the_old_kept() {
        let env = crate::testenv::Env::new("merge-large");
        let dir = env.root.join("vm");
        std::fs::create_dir_all(&dir).unwrap();
        let image = image_loading(&set_entries(), b"another build", &[]);
        let size = image.len() as u64;
        // What a start of `v` says, and warns of, with the bound at `most`.
        let started = |v: &mut Vm, most: u64| {
            let mut said = Vec::new();
            MERGE_MOST_HERE.set(Some(most));
            let warned = crate::runtime::prepare(v, &mut |s| said.push(s.to_string()));
            MERGE_MOST_HERE.set(None);
            (said.join("\n"), warned.join("\n"))
        };

        let (mut v, args) = older_set_vm(&env, &dir, &image);
        assert_eq!(older_guest_kexts(&v), Some(OlderKexts::Builds));
        let (said, warned) = started(&mut v, size - 1);
        assert!(warned.is_empty(), "{warned}");
        assert!(said.contains("a new OpenCore image"), "{said}");
        assert!(
            std::fs::read_to_string(&args)
                .unwrap()
                .contains("--add-kext")
        );
        assert_eq!(
            v.config.q35.as_ref().unwrap().opencore,
            Path::new("opencore.qcow2")
        );
        assert!(holds_guest_kexts(&v));
        let kept = dir.join(OLD_IMAGE);
        assert!(
            said.contains("its old image is kept as") && said.contains(OLD_IMAGE),
            "{said}"
        );
        assert_eq!(std::fs::read(&kept).unwrap(), image);
        assert!(!dir.join("opencore.img").exists());
        assert_eq!(
            Vm::load(&dir).unwrap().config.q35.unwrap().opencore_kept,
            Some(sha256_of(&kept).unwrap())
        );
        std::fs::remove_file(&args).unwrap();

        // One of the bound's size is merged, with no reims-util run.
        let dir = env.root.join("at-the-bound");
        std::fs::create_dir_all(&dir).unwrap();
        let mut v = on_reims_vgpu(&dir, &image, ImageFormat::Raw);
        let (said, warned) = started(&mut v, size);
        assert!(warned.is_empty(), "{warned}");
        assert!(said.contains("kept its OpenCore image"), "{said}");
        assert!(!args.exists());
    }

    /// A merge whose copy can't be made, a directory being where it goes, is an error naming that
    /// path, with the image, the settings and the directory as they were.
    #[test]
    fn a_merge_names_the_copy_it_could_not_make() {
        let env = crate::testenv::Env::new("merge-copy-dir");
        let dir = env.root.join("vm");
        std::fs::create_dir_all(dir.join("opencore.new.img")).unwrap();
        let image = image_loading(&set_entries(), b"another build", &[]);
        let mut v = on_reims_vgpu(&dir, &image, ImageFormat::Raw);
        let settings = std::fs::read(dir.join(crate::vm::CONFIG_FILE)).unwrap();
        let e = renew_keeping(&mut v, None, &mut |_| {}).unwrap_err();
        assert!(format!("{e:#}").contains("opencore.new.img"), "{e:#}");
        assert_eq!(std::fs::read(dir.join("opencore.img")).unwrap(), image);
        assert_eq!(
            std::fs::read(dir.join(crate::vm::CONFIG_FILE)).unwrap(),
            settings
        );
        assert!(dir.join("opencore.new.img").is_dir());
    }

    /// A VM on VMware SVGA whose image loads a kext of the guest's set, as one made for
    /// reims-vgpu does, has its image made for other graphics; one whose image loads none does
    /// not. On reims-vgpu, an image lacking them is made for other graphics.
    #[test]
    fn an_image_follows_the_graphics_by_the_guest_kexts_it_loads() {
        let env = crate::testenv::Env::new("follow");
        let dir = env.root.join("vm");
        std::fs::create_dir_all(&dir).unwrap();
        let entry = |bundle: &str| {
            format!(
                "<dict><key>BundlePath</key><string>{bundle}</string>\
                 <key>Enabled</key><true/></dict>"
            )
        };
        let vm = |graphics: &str, kexts: &str| {
            std::fs::write(dir.join("opencore.img"), image(plist(kexts).as_bytes())).unwrap();
            let config = format!(
                r#"
                name = "t"
                profile = "q35-x86_64"
                cpus = 2
                memory_mib = 4096
                disk = "disk.img"
                disk_format = "raw"
                graphics = "{graphics}"
                [q35]
                opencore = "opencore.img"
                opencore_format = "raw"
                firmware_code = "OVMF_CODE.fd"
                firmware_vars = "OVMF_VARS.fd"
                "#
            );
            std::fs::write(dir.join(crate::vm::CONFIG_FILE), config).unwrap();
            Vm::load(&dir).unwrap()
        };
        let lilu = entry("Lilu.kext");
        let ours = lilu.clone() + &entry("A.kext") + &entry("B.kext");
        let v = vm("vmware-svga", &ours);
        assert!(holds_unused_guest_kexts(&v) && made_for_other_graphics(&v));
        let v = vm("vmware-svga", &lilu);
        assert!(!holds_unused_guest_kexts(&v) && !made_for_other_graphics(&v));
        let v = vm("reims-vgpu", &ours);
        assert!(!holds_unused_guest_kexts(&v));
        let v = vm("reims-vgpu", &lilu);
        assert!(!holds_unused_guest_kexts(&v) && made_for_other_graphics(&v));
    }

    /// A start of a VM on VMware SVGA whose image loads the guest's kexts, as one made for
    /// reims-vgpu does, makes it a new image for VMware SVGA, without them, first, telling of the
    /// AppleGVA setting they left in its guest; a start on reims-vgpu leaves an image lacking
    /// them be, which its warnings tell of.
    #[test]
    fn a_start_makes_an_image_without_the_guest_kexts_for_other_graphics() {
        let env = crate::testenv::Env::new("start-follow");
        let dir = env.root.join("vm");
        std::fs::create_dir_all(&dir).unwrap();
        let entry = |bundle: &str| {
            format!(
                "<dict><key>BundlePath</key><string>{bundle}</string>\
                 <key>Enabled</key><true/></dict>"
            )
        };
        let lilu = entry("Lilu.kext");
        let made = env.root.join("made.img");
        std::fs::write(&made, qcow2(&image(plist("").as_bytes()))).unwrap();
        let args = env.root.join("args");
        let util = env.root.join("reims-util");
        let script = format!(
            "#!/bin/sh\nprintf '%s\\n' \"$@\" > {args}\n\
             while [ \"$1\" != -o ]; do shift; done\ncp {made} \"$2\"\n\
             echo '{{\"event\":\"done\",\"result\":{{}}}}'\n",
            args = crate::testenv::sh(&args),
            made = crate::testenv::sh(&made),
        );
        let util = crate::testenv::program(&util, &script);
        env.set("REIMS_CTL_UTIL", &util);
        let vm = |graphics: &str, kexts: &str| {
            std::fs::write(dir.join("opencore.img"), image(plist(kexts).as_bytes())).unwrap();
            let config = format!(
                r#"
                name = "t"
                profile = "q35-x86_64"
                cpus = 2
                memory_mib = 4096
                disk = "disk.img"
                disk_format = "raw"
                graphics = "{graphics}"
                [q35]
                opencore = "opencore.img"
                opencore_format = "raw"
                firmware_code = "OVMF_CODE.fd"
                firmware_vars = "OVMF_VARS.fd"
                "#
            );
            std::fs::write(dir.join(crate::vm::CONFIG_FILE), config).unwrap();
            Vm::load(&dir).unwrap()
        };
        // Its guest keeps what RgfxGate wrote, which the new image's note tells of.
        crate::macos::tests::gva_disk(&dir.join("disk.img"));
        let mut v = vm(
            "vmware-svga",
            &(lilu.clone() + &entry("A.kext") + &entry("B.kext")),
        );
        let mut said = Vec::new();
        let warned = crate::runtime::prepare(&mut v, &mut |s| said.push(s.to_string()));
        assert!(warned.is_empty(), "{warned:?}");
        assert!(said.iter().any(|s| s.contains("without them")), "{said:?}");
        assert!(said.iter().any(|s| s.contains("AppleGVA")), "{said:?}");
        assert!(
            !std::fs::read_to_string(&args)
                .unwrap()
                .contains("--add-kext")
        );
        let q = v.config.q35.as_ref().unwrap();
        assert_eq!(q.opencore, Path::new("opencore.qcow2"));
        assert!(!holds_unused_guest_kexts(&v));
        std::fs::remove_file(&args).unwrap();
        // Started again, it makes no image, and tells nothing again.
        let mut said = Vec::new();
        crate::runtime::prepare(&mut v, &mut |s| said.push(s.to_string()));
        assert!(said.is_empty() && !args.exists(), "{said:?}");
        // Lacking them on reims-vgpu, the image stays.
        let mut v = vm("reims-vgpu", &lilu);
        crate::runtime::prepare(&mut v, &mut |_| {});
        assert!(!args.exists());
        assert_eq!(
            v.config.q35.as_ref().unwrap().opencore,
            Path::new("opencore.img")
        );
    }

    /// A start of a VM on reims-vgpu whose image loads the guest's kexts in other builds than
    /// reims-ctl carries, as one an older reims-ctl made does, makes it a new image with these
    /// first; one lacking them stays.
    #[test]
    fn a_start_makes_an_image_with_the_guest_kexts_carried_for_other_builds() {
        let env = crate::testenv::Env::new("start-builds");
        let dir = env.root.join("vm");
        std::fs::create_dir_all(&dir).unwrap();
        let entry = |bundle: &str| {
            format!(
                "<dict><key>BundlePath</key><string>{bundle}</string>\
                 <key>Enabled</key><true/></dict>"
            )
        };
        let lilu = entry("Lilu.kext");
        let made = env.root.join("made.img");
        std::fs::write(&made, qcow2(&image(plist("").as_bytes()))).unwrap();
        let args = env.root.join("args");
        let util = env.root.join("reims-util");
        let script = format!(
            "#!/bin/sh\nprintf '%s\\n' \"$@\" > {args}\n\
             while [ \"$1\" != -o ]; do shift; done\ncp {made} \"$2\"\n\
             echo '{{\"event\":\"done\",\"result\":{{}}}}'\n",
            args = crate::testenv::sh(&args),
            made = crate::testenv::sh(&made),
        );
        let util = crate::testenv::program(&util, &script);
        env.set("REIMS_CTL_UTIL", &util);
        let config = r#"
            name = "t"
            profile = "q35-x86_64"
            cpus = 2
            memory_mib = 4096
            disk = "disk.img"
            disk_format = "raw"
            graphics = "reims-vgpu"
            [q35]
            opencore = "opencore.img"
            opencore_format = "raw"
            firmware_code = "OVMF_CODE.fd"
            firmware_vars = "OVMF_VARS.fd"
            "#;
        std::fs::write(dir.join(crate::vm::CONFIG_FILE), config).unwrap();
        // Each kext loaded, in order, but none with the executable reims-ctl carries.
        let ours = lilu.clone() + &entry("A.kext") + &entry("B.kext");
        std::fs::write(dir.join("opencore.img"), image(plist(&ours).as_bytes())).unwrap();
        let mut v = Vm::load(&dir).unwrap();
        assert!(older_guest_kexts(&v).is_some() && !holds_unused_guest_kexts(&v));
        let mut said = Vec::new();
        let warned = crate::runtime::prepare(&mut v, &mut |s| said.push(s.to_string()));
        assert!(warned.is_empty(), "{warned:?}");
        assert!(said.iter().any(|s| s.contains("other builds")), "{said:?}");
        assert!(
            std::fs::read_to_string(&args)
                .unwrap()
                .contains("--add-kext")
        );
        let q = v.config.q35.as_ref().unwrap();
        assert_eq!(q.opencore, Path::new("opencore.qcow2"));
        std::fs::remove_file(&args).unwrap();
        // Lacking them, as the image the stand-in reims-util made does, it stays.
        assert!(older_guest_kexts(&v).is_none());
        let mut said = Vec::new();
        crate::runtime::prepare(&mut v, &mut |s| said.push(s.to_string()));
        assert!(said.is_empty() && !args.exists(), "{said:?}");
    }

    /// A VM on reims-vgpu in `dir` whose image is `image` (raw, `opencore.img`), with a stand-in
    /// reims-util that makes `made` and records its arguments in `args`.
    fn older_set_vm(env: &crate::testenv::Env, dir: &Path, image: &[u8]) -> (Vm, PathBuf) {
        let made = env.root.join("made.img");
        std::fs::write(&made, qcow2(&image_with_set(carried_a(), &[]))).unwrap();
        let args = env.root.join("args");
        let script = format!(
            "#!/bin/sh\nprintf '%s\\n' \"$@\" > {args}\n\
             while [ \"$1\" != -o ]; do shift; done\ncp {made} \"$2\"\n\
             echo '{{\"event\":\"done\",\"result\":{{}}}}'\n",
            args = crate::testenv::sh(&args),
            made = crate::testenv::sh(&made),
        );
        let util = crate::testenv::program(&env.root.join("reims-util"), &script);
        env.set("REIMS_CTL_UTIL", &util);
        (on_reims_vgpu(dir, image, ImageFormat::Raw), args)
    }

    /// [`image_with_set`] with the first `n` of the Wi-Fi card's drivers too, the last's executable
    /// `w`, or as carried.
    fn image_with_wifi(n: usize, w: Option<&[u8]>) -> Vec<u8> {
        let set = prebuilt::set().unwrap();
        image_with_drivers(set.iter().filter(|k| k.drives_wifi()).take(n), w)
    }

    /// [`image_with_set`] with `drivers` too, the last's executable `w`, or as carried.
    fn image_with_drivers(
        drivers: impl Iterator<Item = &'static Kext>,
        w: Option<&[u8]>,
    ) -> Vec<u8> {
        let drivers: Vec<_> = drivers.collect();
        let entries: String = drivers.iter().map(|k| set_entry(k.bundle)).collect();
        let mut files: Vec<(String, &[u8])> = Vec::new();
        for (i, k) in drivers.iter().enumerate() {
            for (path, bytes) in k.files {
                let last = i + 1 == drivers.len();
                let other = w.filter(|_| last && k.executable == Some(*path));
                let at = format!("EFI/OC/Kexts/{}/{path}", k.bundle);
                files.push((at, other.unwrap_or(bytes)));
            }
        }
        let more: Vec<_> = files.iter().map(|(p, b)| (p.as_str(), *b)).collect();
        image_loading(&(set_entries() + &entries), carried_a(), &more)
    }

    /// The drivers of the Wi-Fi card are wanted of the image of a VM with wireless on alone. One
    /// without them is then to be made new, which is told with where the image it has goes; it still
    /// holds the kexts of the VM's graphics. One with some of them, as made before a release's was
    /// added, has an older set, and one of another build is another build, with wireless on, and
    /// either is nothing with it off.
    #[test]
    fn the_wifi_cards_driver_is_wanted_with_wireless_on() {
        let env = crate::testenv::Env::new("wifi-driver");
        let dir = env.root.join("vm");
        std::fs::create_dir_all(&dir).unwrap();
        let wants = |image: &[u8], wireless| {
            let mut v = on_reims_vgpu(&dir, image, ImageFormat::Raw);
            v.config.wireless = wireless;
            assert!(holds_guest_kexts(&v) && holds_guest_kexts_once_prepared(&v));
            assert_eq!(missing_guest_kexts(&v), None);
            assert_eq!(made_for_other_graphics(&v), older_guest_kexts(&v).is_some());
            (older_guest_kexts(&v), wifi_driver_note(&v))
        };
        let without = image_with_set(carried_a(), &[]);
        assert_eq!(wants(&without, false), (None, None));
        let (older, note) = wants(&without, true);
        assert_eq!(older, Some(OlderKexts::NoWifi));
        let note = note.unwrap();
        assert!(
            note.starts_with("its next start makes it a new OpenCore image")
                && note.ends_with("opencore.old.img"),
            "{note}"
        );
        let all = prebuilt::WIFI_KEXTS.len();
        let with = image_with_wifi(all, None);
        assert_eq!(wants(&with, false), (None, None));
        assert_eq!(wants(&with, true), (None, None));
        let some = image_with_wifi(1, None);
        assert_eq!(wants(&some, false), (None, None));
        let lacks = prebuilt::WIFI_KEXTS[1..].to_vec();
        assert_eq!(wants(&some, true), (Some(OlderKexts::Set(lacks)), None));
        let other = image_with_wifi(all, Some(b"another build"));
        assert_eq!(wants(&other, false), (None, None));
        assert_eq!(wants(&other, true), (Some(OlderKexts::Builds), None));

        // A VM on VMware SVGA is to have none of the set, with wireless on as with it off.
        let mut v = on_reims_vgpu(&dir, &without, ImageFormat::Raw);
        v.config.wireless = true;
        v.config.graphics = Some(Graphics::VmwareSvga);
        assert!(older_guest_kexts(&v).is_none() && wifi_driver_note(&v).is_none());
        assert!(holds_unused_guest_kexts(&v));
        // An image of the user's own that lists none of the set is left as it is, and warned of.
        let own = image_of(&[("EFI/OC/config.plist", plist(&enabled("C.kext")).as_bytes())]);
        let mut v = on_reims_vgpu(&dir, &own, ImageFormat::Raw);
        v.config.wireless = true;
        assert!(older_guest_kexts(&v).is_none() && wifi_driver_note(&v).is_none());
        let said = missing_guest_kexts(&v).unwrap();
        let all = [&["A.kext", "B.kext"][..], &prebuilt::WIFI_KEXTS[..]].concat();
        assert!(said.contains(&format!("({})", all.join(", "))), "{said}");
        assert!(said.contains("its GPU device and its Wi-Fi card"), "{said}");
        assert!(said.contains("copy the image first"), "{said}");
        v.config.wireless = false;
        let said = missing_guest_kexts(&v).unwrap();
        assert!(!said.contains("Wi-Fi"), "{said}");
    }

    /// The driver with AWDL is wanted of the image of a VM that a start gives AirDrop, and one
    /// without it alone is then to be made new, which is told. An image that has it keeps it when
    /// AirDrop goes, but it must be this reims-ctl's build then too, as it still takes the card.
    #[test]
    fn airdrops_driver_is_wanted_with_airdrop_and_kept_after() {
        let env = crate::testenv::Env::new("airdrop-driver");
        let dir = env.root.join("vm");
        std::fs::create_dir_all(&dir).unwrap();
        let wants = |image: &[u8], airdrop: bool| {
            let mut v = on_reims_vgpu(&dir, image, ImageFormat::Raw);
            v.config.wireless = true;
            assert_eq!(missing_guest_kexts(&v), None);
            older_guest_kexts_with(&v, &|| airdrop)
        };
        let of = |drivers: WifiDrivers, w| {
            let set = prebuilt::set().unwrap();
            let wifi = set.iter().filter(|k| !k.is_for(WifiDrivers::None));
            image_with_drivers(wifi.filter(|k| k.is_for(drivers)), w)
        };
        let plain = of(WifiDrivers::Plain, None);
        assert_eq!(wants(&plain, false), None);
        assert_eq!(wants(&plain, true), Some(OlderKexts::NoAwdl));
        assert_eq!(
            wants(&of(WifiDrivers::None, None), true),
            Some(OlderKexts::NoWifi)
        );
        let whole = of(WifiDrivers::WithAwdl, None);
        assert_eq!(
            [false, true].map(|airdrop| wants(&whole, airdrop)),
            [None, None]
        );
        let set = prebuilt::set().unwrap();
        let mut stale = whole;
        let carried = set.iter().find(|k| k.has_awdl()).unwrap();
        let exe = carried.executable_bytes().unwrap();
        let at = stale
            .windows(exe.len() + 1)
            .position(|w| w[..exe.len()] == *exe && w[exe.len()] == 0)
            .unwrap();
        stale[at + exe.len() - 1] ^= 1;
        assert_eq!(
            [false, true].map(|airdrop| wants(&stale, airdrop)),
            [Some(OlderKexts::Builds), Some(OlderKexts::Builds)]
        );
        // With wireless off it has no card to take.
        let mut v = on_reims_vgpu(&dir, &stale, ImageFormat::Raw);
        v.config.wireless = false;
        assert_eq!(older_guest_kexts(&v), None);
    }

    /// The first start with wireless on makes the VM's image new with the Wi-Fi card's drivers,
    /// saying before where the image it has goes, one of the user's own that a merge would keep
    /// too; the next leaves it. With wireless off again the image stays as it is, and one made new
    /// then has no such driver.
    #[test]
    fn the_first_start_with_wireless_on_adds_the_wifi_cards_driver() {
        let env = crate::testenv::Env::new("wifi-driver-start");
        // The host's Bluetooth is not for this VM, whose image has no room for its names: a QEMU
        // without the adapter's device.
        let qemu = crate::testenv::program(&env.root.join("qemu"), "#!/bin/sh\n");
        env.set("REIMS_CTL_QEMU", &qemu);
        let dir = env.root.join("vm");
        std::fs::create_dir_all(&dir).unwrap();
        let own = image_with_set(carried_a(), &[("EFI/OC/Drivers/Own.efi", b"own")]);
        let (mut v, args) = older_set_vm(&env, &dir, &own);
        let started = |v: &mut Vm| {
            let mut said = Vec::new();
            let warned = crate::runtime::prepare(v, &mut |s| said.push(s.to_string()));
            assert!(warned.is_empty(), "{warned:?}");
            said
        };
        let switch = |v: &mut Vm, wireless| {
            v.config.wireless = wireless;
            v.save().unwrap();
        };
        assert_eq!(started(&mut v), Vec::<String>::new());

        switch(&mut v, true);
        let with = qcow2(&image_with_wifi(prebuilt::WIFI_KEXTS.len(), None));
        std::fs::write(env.root.join("made.img"), &with).unwrap();
        let said = started(&mut v);
        assert!(
            said[0]
                .starts_with("its OpenCore image has no driver for the VM's Wi-Fi card: keeping")
                && said[0].contains("opencore.old.img and making it a new one that has it"),
            "{said:?}"
        );
        assert_eq!(std::fs::read(dir.join(OLD_IMAGE)).unwrap(), own);
        let given = std::fs::read_to_string(&args).unwrap();
        assert!(
            (prebuilt::WIFI_KEXTS.iter()).all(|k| given.contains(k)),
            "{given}"
        );
        assert!(older_guest_kexts(&v).is_none() && v.config.wireless);
        std::fs::remove_file(&args).unwrap();

        for wireless in [true, false] {
            switch(&mut v, wireless);
            assert_eq!(started(&mut v), Vec::<String>::new());
            assert!(!args.exists());
            assert_eq!(std::fs::read(dir.join("opencore.qcow2")).unwrap(), with);
        }
        renew(&mut v, None, &mut |_| {}).unwrap();
        let given = std::fs::read_to_string(&args).unwrap();
        assert!(
            given.contains("B.kext") && !given.contains("ReimsWlan"),
            "{given}"
        );
    }

    /// The kexts an image reims-util made before today's set lists, by when it did, all but Lilu
    /// reims-vgpu's own.
    const OLDER_IMAGES: [(&str, &[&str]); 3] = [
        ("from 10-13", &["Lilu.kext", "ReimsVgpu.kext"]),
        (
            "from 10-17",
            &[
                "Lilu.kext",
                "ReimsVgpu.kext",
                "AppleParavirtGPULoader.kext",
                "IOGPUFamilyBridge.kext",
                "IOGraphicsFamilyBridge.kext",
                "AppleGraphicsDeviceControlBridge.kext",
                "AppleParavirtIOSurface.kext",
                "AppleParavirtGPUIOGPUFamily.kext",
                "APVDisplayPort.kext",
            ],
        ),
        (
            "from 11-05",
            &[
                "Lilu.kext",
                "ReimsGraphicsLoader.kext",
                "RgfxIOGraphicsFamilyBridge.kext",
                "RgfxAppleGraphicsDeviceControlBridge.kext",
            ],
        ),
    ];

    /// A VM of each age of reims-ctl's before today's kexts starts with its image made again, the
    /// old one kept, whatever its settings say of its graphics: nothing, as those from before
    /// 11-05 do, apple-gfx, which reims-vgpu no longer has, or reims-vgpu. On VMware SVGA the new
    /// image has none of them, and an old one's names are compared case aside.
    #[test]
    fn a_vm_of_every_age_starts_with_its_image_made_again() {
        let env = crate::testenv::Env::new("start-every-age");
        let dir = env.root.join("vm");
        std::fs::create_dir_all(&dir).unwrap();
        let old = dir.join("opencore.old.img");
        for (age, kexts) in OLDER_IMAGES {
            let listed: String = kexts.iter().map(|k| enabled(k)).collect();
            let shouted: String = (kexts.iter())
                .map(|k| enabled(&k.to_ascii_uppercase()))
                .collect();
            for (graphics, listed) in [
                ("", &listed),
                ("graphics = \"apple-gfx\"", &listed),
                ("graphics = \"reims-vgpu\"", &shouted),
                ("graphics = \"vmware-svga\"", &listed),
            ] {
                let case = format!("an image {age}, {graphics:?}");
                let image = image_of(&[("EFI/OC/config.plist", plist(listed).as_bytes())]);
                let (_, args) = older_set_vm(&env, &dir, &image);
                let file = dir.join(crate::vm::CONFIG_FILE);
                let settings = std::fs::read_to_string(&file).unwrap();
                let settings = settings.replace("graphics = \"reims-vgpu\"", graphics);
                std::fs::write(&file, settings).unwrap();
                let mut v = Vm::load(&dir).unwrap();
                assert!(made_for_other_graphics(&v), "{case}");
                let warned = crate::runtime::prepare(&mut v, &mut |_| {});
                assert!(warned.is_empty(), "{case}: {warned:?}");
                assert_eq!(std::fs::read(&old).unwrap(), image, "{case}");
                let v = Vm::load(&dir).unwrap();
                let q = v.config.q35.as_ref().unwrap();
                assert_eq!(q.opencore, Path::new("opencore.qcow2"), "{case}");
                let given = std::fs::read_to_string(&args).unwrap();
                let ours = !graphics.contains("vmware");
                assert_eq!(given.contains("--add-kext"), ours, "{case}: {given}");
                assert_eq!(holds_guest_kexts(&v), ours, "{case}");
                for f in [&args, &old, &dir.join("opencore.qcow2")] {
                    std::fs::remove_file(f).unwrap();
                }
            }
        }
    }

    /// An image that an installed reims-util of that age makes, with one of the kexts of those days
    /// in it, enabled or not, replaces none: a start's renewal fails, naming what is wrong, and the
    /// VM's image and settings stay as they were.
    #[test]
    fn an_image_an_old_reims_util_makes_replaces_none() {
        let env = crate::testenv::Env::new("start-old-util");
        let dir = env.root.join("vm");
        std::fs::create_dir_all(&dir).unwrap();
        let listed: String = OLDER_IMAGES[2].1.iter().map(|k| enabled(k)).collect();
        let image = image_of(&[("EFI/OC/config.plist", plist(&listed).as_bytes())]);
        let (mut v, _) = older_set_vm(&env, &dir, &image);
        let settings = std::fs::read(dir.join(crate::vm::CONFIG_FILE)).unwrap();
        for kext in ["Lilu.kext"].into_iter().chain(OWN_LEGACY_KEXTS) {
            let disabled = enabled(kext).replace("<true/>", "<false/>");
            let made = qcow2(&image_loading(&disabled, carried_a(), &[]));
            std::fs::write(env.root.join("made.img"), made).unwrap();
            let e = renew_keeping(&mut v, None, &mut |_| {}).unwrap_err();
            let said = format!("{e:#}");
            assert!(
                said.contains("still includes obsolete guest kexts"),
                "{kext}: {said}"
            );
            let kept = |file: &str| std::fs::read(dir.join(file)).unwrap();
            assert_eq!(kept("opencore.img"), image, "{kext}");
            assert_eq!(kept(crate::vm::CONFIG_FILE), settings, "{kext}");
            for left in ["opencore.old.img", "opencore.new.qcow2", "opencore.qcow2"] {
                assert!(!dir.join(left).exists(), "{kext}: {left}");
            }
        }
    }

    /// A start of a VM on reims-vgpu whose image lacks some of the guest's kexts but lists
    /// others of reims-vgpu's own, of this set or of the one before Graft, as an image an older
    /// reims-util made with an older set does (one made before 11-08 lists ReimsGraphicsLoader,
    /// its two shims, ReimsGraphics and RgfxGate, and no Graft), makes it a new image with this
    /// reims-ctl's set first, warning of nothing; only reims-util put those kexts in an image.
    #[test]
    fn a_start_makes_an_image_of_an_older_set_again() {
        let env = crate::testenv::Env::new("start-older-set");
        let dir = env.root.join("vm");
        std::fs::create_dir_all(&dir).unwrap();
        let host = crate::host::Host {
            os: crate::host::Os::Windows,
            arch: crate::host::Arch::X86_64,
        };
        let pre_graft = enabled("Lilu.kext")
            + &enabled("ReimsGraphicsLoader.kext")
            + &enabled("RgfxIOGraphicsFamilyBridge.kext")
            + &enabled("RgfxAppleGraphicsDeviceControlBridge.kext")
            + &enabled("B.kext");
        // B.kext of the set alone, lacking A.kext; the old set's loader alone, listed disabled.
        let disabled_loader = "<dict><key>BundlePath</key><string>ReimsGraphicsLoader.kext</string>\
                               <key>Enabled</key><false/></dict>";
        for kexts in [pre_graft, enabled("B.kext"), disabled_loader.to_string()] {
            let image = image_of(&[("EFI/OC/config.plist", plist(&kexts).as_bytes())]);
            let (mut v, args) = older_set_vm(&env, &dir, &image);
            assert!(older_guest_kexts(&v).is_some(), "{kexts}");
            assert_eq!(missing_guest_kexts(&v), None, "{kexts}");
            let mut said = Vec::new();
            let warned = crate::runtime::prepare(&mut v, &mut |s| said.push(s.to_string()));
            assert!(warned.is_empty(), "{warned:?}");
            assert!(
                said.iter().any(|s| s.contains(
                    "an older set of reims-vgpu's macOS drivers, \
                                                without A.kext"
                )),
                "{said:?}"
            );
            assert!(
                std::fs::read_to_string(&args)
                    .unwrap()
                    .contains("--add-kext")
            );
            assert!(holds_guest_kexts(&v) && crate::runtime::warnings(&v, host).is_empty());
            std::fs::remove_file(&args).unwrap();
            let _ = std::fs::remove_file(dir.join("opencore.qcow2"));
            let old = dir.join("opencore.old.img");
            assert_eq!(std::fs::read(&old).unwrap(), image, "{kexts}");
            std::fs::remove_file(&old).unwrap();
        }
    }

    /// An image that lists none of reims-vgpu's own kexts, as an image of the user's own may, is
    /// not made again at a start, which would drop what else the user put in it, but warned of,
    /// naming the command that makes it again; Lilu, which an image of the user's own may load,
    /// is not reims-vgpu's.
    #[test]
    fn a_start_leaves_an_image_listing_none_of_reims_vgpus_kexts() {
        let env = crate::testenv::Env::new("start-own-image");
        let dir = env.root.join("vm");
        std::fs::create_dir_all(&dir).unwrap();
        for kexts in [
            String::new(),
            enabled("Lilu.kext") + &enabled("WhateverGreen.kext"),
        ] {
            let image = image_of(&[("EFI/OC/config.plist", plist(&kexts).as_bytes())]);
            let (mut v, args) = older_set_vm(&env, &dir, &image);
            assert!(older_guest_kexts(&v).is_none(), "{kexts}");
            let mut said = Vec::new();
            let warned = crate::runtime::prepare(&mut v, &mut |s| said.push(s.to_string()));
            assert!(warned.is_empty() && said.is_empty(), "{warned:?} {said:?}");
            assert!(!args.exists(), "{kexts}");
            let told = missing_guest_kexts(&v).unwrap();
            assert!(
                told.contains("lacks reims-vgpu's macOS drivers (A.kext, B.kext)")
                    && told.contains("reims-ctl update-opencore t"),
                "{told}"
            );
            assert_eq!(std::fs::read(dir.join("opencore.img")).unwrap(), image);
        }
    }

    /// A renewal stopped part way, its reims-util killed as it writes the new image, leaves the
    /// old image as it was at the VM's path, and the VM's settings naming it, so the VM still
    /// boots it; the next start makes the new one.
    #[cfg(unix)]
    #[test]
    fn a_renewal_stopped_part_way_leaves_the_old_image() {
        let env = crate::testenv::Env::new("renew-killed");
        let dir = env.root.join("vm");
        std::fs::create_dir_all(&dir).unwrap();
        let image = image_of(&[("EFI/OC/config.plist", plist(&enabled("B.kext")).as_bytes())]);
        let (mut v, _) = older_set_vm(&env, &dir, &image);
        let settings = std::fs::read(dir.join(crate::vm::CONFIG_FILE)).unwrap();
        let killed = crate::testenv::program(
            &env.root.join("reims-util-killed"),
            "#!/bin/sh\nwhile [ \"$1\" != -o ]; do shift; done\n\
             head -c 4096 /dev/zero > \"$2.part\"\nhead -c 512 /dev/zero > \"$2\"\n\
             kill -9 $$\n",
        );
        let util = std::env::var_os("REIMS_CTL_UTIL").unwrap();
        env.set("REIMS_CTL_UTIL", &killed);
        let mut said = Vec::new();
        let warned = crate::runtime::prepare(&mut v, &mut |s| said.push(s.to_string()));
        assert!(
            warned.len() == 1 && warned[0].contains("couldn't be made ("),
            "{warned:?}"
        );
        assert_eq!(std::fs::read(dir.join("opencore.img")).unwrap(), image);
        assert_eq!(
            std::fs::read(dir.join(crate::vm::CONFIG_FILE)).unwrap(),
            settings
        );
        assert!(older_guest_kexts(&Vm::load(&dir).unwrap()).is_some());
        // The next start, its reims-util whole, makes the new image.
        env.set("REIMS_CTL_UTIL", &util);
        let mut v = Vm::load(&dir).unwrap();
        let warned = crate::runtime::prepare(&mut v, &mut |_| {});
        assert!(warned.is_empty(), "{warned:?}");
        assert!(holds_guest_kexts(&v));
    }

    /// Where reims-ctl can't read which file an image is, as Windows may not say, a renewal is
    /// refused before reims-util runs, and removes nothing. A VM whose settings name its image in
    /// another case than the made image's name, which a file system that matches names without
    /// regard to case (APFS's and NTFS's default) takes for that file, would otherwise lose the
    /// new image to the removal of the old name. Two files whose identities can't be read are
    /// never taken for two others, of which one may go.
    #[test]
    fn a_renewal_that_cant_tell_files_apart_removes_none() {
        let env = crate::testenv::Env::new("renew-no-identity");
        let dir = env.root.join("vm");
        std::fs::create_dir_all(&dir).unwrap();
        let image = image_of(&[("EFI/OC/config.plist", plist(&enabled("B.kext")).as_bytes())]);
        let (mut v, args) = older_set_vm(&env, &dir, &image);
        std::fs::remove_file(dir.join("opencore.img")).unwrap();
        std::fs::write(dir.join("OpenCore.qcow2"), qcow2(&image)).unwrap();
        let q = v.config.q35.as_mut().unwrap();
        q.opencore = "OpenCore.qcow2".into();
        q.opencore_format = ImageFormat::Qcow2;
        v.save().unwrap();
        let settings = std::fs::read(dir.join(crate::vm::CONFIG_FILE)).unwrap();
        NO_IDENTITY.set(true);
        let renewed = renew(&mut v, None, &mut |_| {});
        NO_IDENTITY.set(false);
        let saved = Vm::load(&dir).unwrap();
        let q = saved.config.q35.clone().unwrap();
        assert!(
            saved.path(&q.opencore).is_file(),
            "{renewed:?}: the image the VM's settings name is gone"
        );
        let e = renewed.unwrap_err();
        assert!(format!("{e:#}").contains("can't tell"), "{e:#}");
        assert!(!args.exists());
        assert_eq!(
            std::fs::read(dir.join(crate::vm::CONFIG_FILE)).unwrap(),
            settings
        );
        assert_eq!(
            std::fs::read(dir.join("OpenCore.qcow2")).unwrap(),
            qcow2(&image)
        );
        // Nor is a removal that must never take another file ([`other_files`]): two files whose
        // identities can't be read are not told apart, so neither is taken for one to remove.
        let (a, b) = (dir.join("OpenCore.qcow2"), dir.join(crate::vm::CONFIG_FILE));
        assert!(other_files(&a, &b));
        NO_IDENTITY.set(true);
        let told = (other_files(&a, &b), same_file(&a, &a));
        NO_IDENTITY.set(false);
        assert_eq!(told, (false, false));
    }

    /// A renewal is refused before reims-util runs while another VM runs on the same image,
    /// which its settings name by hand: the new image would replace the file it boots from.
    #[test]
    fn a_renewal_waits_for_another_vm_on_its_image() {
        let env = crate::testenv::Env::new("renew-shared");
        let dir = env.root.join("vms/t");
        let other = env.root.join("vms/o");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::create_dir_all(&other).unwrap();
        let image = image_of(&[("EFI/OC/config.plist", plist(&enabled("B.kext")).as_bytes())]);
        let (mut v, args) = older_set_vm(&env, &dir, &image);
        let shared = dir.join("opencore.img");
        let config = format!(
            r#"
            name = "o"
            profile = "q35-x86_64"
            cpus = 2
            memory_mib = 4096
            disk = "disk.img"
            disk_format = "raw"
            graphics = "reims-vgpu"
            [q35]
            opencore = "{}"
            opencore_format = "raw"
            firmware_code = "OVMF_CODE.fd"
            firmware_vars = "OVMF_VARS.fd"
            "#,
            crate::testenv::toml_path(&shared)
        );
        std::fs::write(other.join(crate::vm::CONFIG_FILE), config).unwrap();
        let mut reg = crate::vm::Registry::default();
        reg.add("t", &dir).unwrap();
        reg.add("o", &other).unwrap();
        reg.save().unwrap();
        let o = Vm::load(&other).unwrap();
        let mut qemu = crate::runtime::test_qemu(&o.pidfile());
        let refused = renew(&mut v, None, &mut |_| {}).unwrap_err().to_string();
        assert!(
            refused.contains("o is running on t's OpenCore image"),
            "{refused}"
        );
        assert!(!args.exists());
        assert_eq!(std::fs::read(&shared).unwrap(), image);
        let _ = qemu.kill();
        let _ = qemu.wait();
        // Shut down but suspended, it still comes back with the image as it was.
        std::fs::create_dir(o.dir.join("suspended")).unwrap();
        let refused = renew(&mut v, None, &mut |_| {}).unwrap_err().to_string();
        assert!(
            refused.contains("o is suspended on t's OpenCore image"),
            "{refused}"
        );
        assert_eq!(std::fs::read(&shared).unwrap(), image);
        // o's own new image goes into its directory, and leaves t's, suspended on it, as it was.
        assert!(crate::suspend::discard(&o).unwrap());
        std::fs::create_dir(dir.join("suspended")).unwrap();
        let mut o = o;
        renew(&mut o, None, &mut |_| {}).unwrap();
        assert_eq!(
            o.path(&o.config.q35.as_ref().unwrap().opencore),
            other.join("opencore.qcow2")
        );
        assert_eq!(std::fs::read(&shared).unwrap(), image);
    }

    /// A Kernel > Add entry loading `bundle`.
    pub(crate) fn enabled(bundle: &str) -> String {
        format!(
            "<dict><key>BundlePath</key><string>{bundle}</string><key>Enabled</key><true/></dict>"
        )
    }

    /// The Kernel > Add entry reims-util writes for `bundle`, a kext of the set the tests carry:
    /// enabled, with its executable, its plist, its architecture and its Darwin versions.
    fn set_entry(bundle: &str) -> String {
        let k = crate::prebuilt::set()
            .unwrap()
            .iter()
            .find(|k| k.bundle == bundle)
            .unwrap();
        format!(
            "<dict><key>Arch</key><string>x86_64</string>\
             <key>BundlePath</key><string>{bundle}</string><key>Enabled</key><true/>\
             <key>ExecutablePath</key><string>{}</string>\
             <key>MaxKernel</key><string>{}</string><key>MinKernel</key><string>{}</string>\
             <key>PlistPath</key><string>Contents/Info.plist</string></dict>",
            k.executable.unwrap_or(""),
            k.max_kernel.unwrap_or(""),
            k.min_kernel.unwrap_or("")
        )
    }

    /// [`set_entry`] of each kext of the set the tests carry, in its order.
    pub(crate) fn set_entries() -> String {
        set_entry("A.kext") + &set_entry("B.kext")
    }

    /// A Kernel > Add entry naming `bundle`, disabled, with no executable.
    fn disabled(bundle: &str) -> String {
        format!(
            "<dict><key>BundlePath</key><string>{bundle}</string><key>Enabled</key><false/></dict>"
        )
    }

    /// An image as reims-util makes it with the set the tests carry: config.plist loading A.kext
    /// then B.kext, and each bundle's files under EFI/OC/Kexts, A's executable `a`; then `more`.
    fn image_with_set(a: &[u8], more: &[(&str, &[u8])]) -> Vec<u8> {
        image_loading(&(enabled("A.kext") + &enabled("B.kext")), a, more)
    }

    /// [`image_with_set`]'s files, its config.plist's Kernel > Add holding `kexts`.
    pub(crate) fn image_loading(kexts: &str, a: &[u8], more: &[(&str, &[u8])]) -> Vec<u8> {
        image_of_config(&plist(kexts), a, more)
    }

    /// [`image_loading`]'s files, its config.plist `config`.
    pub(crate) fn image_of_config(config: &str, a: &[u8], more: &[(&str, &[u8])]) -> Vec<u8> {
        let mut files: Vec<(&str, &[u8])> = vec![
            ("EFI/OC/config.plist", config.as_bytes()),
            (
                "EFI/OC/Kexts/A.kext/Contents/Info.plist",
                &b"<plist>a</plist>"[..],
            ),
            ("EFI/OC/Kexts/A.kext/Contents/MacOS/A", a),
            (
                "EFI/OC/Kexts/B.kext/Contents/Info.plist",
                &b"<plist>b</plist>"[..],
            ),
        ];
        files.extend(more);
        image_of(&files)
    }

    /// A VM on reims-vgpu in `dir` whose OpenCore image is `image`, in `format`, its disk on NVMe
    /// as a VM reims-ctl makes has it.
    pub(crate) fn on_reims_vgpu(dir: &Path, image: &[u8], format: ImageFormat) -> Vm {
        let (file, format) = match format {
            ImageFormat::Raw => ("opencore.img", "raw"),
            ImageFormat::Qcow2 => ("opencore.qcow2", "qcow2"),
        };
        std::fs::write(dir.join(file), image).unwrap();
        let config = format!(
            r#"
            name = "t"
            profile = "q35-x86_64"
            cpus = 2
            memory_mib = 4096
            disk = "disk.img"
            disk_format = "raw"
            graphics = "reims-vgpu"
            [q35]
            opencore = "{file}"
            opencore_format = "{format}"
            firmware_code = "OVMF_CODE.fd"
            firmware_vars = "OVMF_VARS.fd"
            disk_controller = "nvme"
            "#
        );
        std::fs::write(dir.join(crate::vm::CONFIG_FILE), config).unwrap();
        Vm::load(dir).unwrap()
    }

    /// A VM in `dir` on reims-vgpu's device, whose raw OpenCore image has the boot arguments
    /// `args`.
    pub(crate) fn with_boot_args(dir: &Path, args: &str) -> Vm {
        let config = nvram::tests::config(&nvram::tests::made(args));
        on_reims_vgpu(dir, &image(config.as_bytes()), ImageFormat::Raw)
    }

    /// The executable of A.kext the tests carry.
    pub(crate) fn carried_a() -> &'static [u8] {
        crate::prebuilt::set().unwrap()[0]
            .executable_bytes()
            .unwrap()
    }

    /// The kexts an image holds once a start's prepare has renewed it: this reims-ctl's where it
    /// holds them already, and where it holds other builds of them, which prepare replaces; none
    /// where it loads none of them, which prepare leaves as it is.
    #[test]
    fn the_kexts_held_after_a_start_s_prepare_are_foreseen() {
        let env = crate::testenv::Env::new("kexts-once-prepared");
        let dir = env.root.join("vm");
        std::fs::create_dir_all(&dir).unwrap();
        let held = |image: Vec<u8>| {
            let v = on_reims_vgpu(&dir, &image, ImageFormat::Raw);
            (holds_guest_kexts(&v), holds_guest_kexts_once_prepared(&v))
        };
        assert_eq!(held(image_with_set(carried_a(), &[])), (true, true));
        let older = image_with_set(b"\xcf\xfa\xed\xfe an older a", &[]);
        assert_eq!(held(older), (false, true));
        assert_eq!(held(image_loading("", carried_a(), &[])), (false, false));
    }

    /// An image reims-util made with the guest's kexts this reims-ctl carries holds them, read
    /// through qcow2 as through raw, whatever else its volume comes to hold beside them (what
    /// OpenCore or a guest's macOS may write to it while it runs: a log in its root, a directory
    /// of its own, a directory of many entries). One whose executable is another build's holds
    /// other builds, of another size or of the same.
    #[test]
    fn an_image_holds_the_guest_kexts_it_was_made_with() {
        let env = crate::testenv::Env::new("made-with");
        let dir = env.root.join("vm");
        std::fs::create_dir_all(&dir).unwrap();
        let names: Vec<String> = (0..40)
            .map(|i| format!("a file of a long name {i}"))
            .collect();
        let mut more: Vec<(&str, &[u8])> = vec![
            ("opencore-2026-11-23-120000.txt", &[b'x'; 3000][..]),
            ("EFI/APPLE/UPDATERS/MULTIUPDATER/flash.bin", &[1u8; 700][..]),
        ];
        let paths: Vec<String> = names.iter().map(|n| format!(".fseventsd/{n}")).collect();
        more.extend(paths.iter().map(|p| (p.as_str(), &b"event"[..])));
        for format in [ImageFormat::Raw, ImageFormat::Qcow2] {
            let as_made = |raw: Vec<u8>| match format {
                ImageFormat::Raw => raw,
                ImageFormat::Qcow2 => qcow2(&raw),
            };
            let v = on_reims_vgpu(&dir, &as_made(image_with_set(carried_a(), &[])), format);
            assert!(holds_guest_kexts(&v), "{format:?}");
            let v = on_reims_vgpu(&dir, &as_made(image_with_set(carried_a(), &more)), format);
            assert!(holds_guest_kexts(&v), "{format:?}");
            let mut same_size = carried_a().to_vec();
            *same_size.last_mut().unwrap() ^= 1;
            for other in [&b"\xcf\xfa\xed\xfe an older a"[..], &same_size[..]] {
                let v = on_reims_vgpu(&dir, &as_made(image_with_set(other, &more)), format);
                assert!(
                    !holds_guest_kexts(&v) && older_guest_kexts(&v).is_some(),
                    "{format:?}"
                );
            }
        }
    }

    /// A kext's executable is compared whole, however large: one of more than 16 MiB, as
    /// RgfxGate's may come to be with the Metal bundle it embeds, is held where each of its bytes
    /// is the carried one's, read through qcow2 as through raw, and another build where only its
    /// last byte differs.
    #[test]
    fn an_image_holds_an_executable_of_more_than_16_mib_as_carried() {
        let big: &'static [u8] =
            Vec::leak((0..(16 << 20) + 4099u32).map(|i| (i % 251) as u8).collect());
        let files: &'static [(&'static str, &'static [u8])] =
            Vec::leak(vec![("Contents/MacOS/Big", big)]);
        let set: &'static [Kext] = Vec::leak(vec![Kext {
            bundle: "Big.kext",
            executable: Some("Contents/MacOS/Big"),
            min_kernel: None,
            max_kernel: None,
            files,
        }]);
        let d = std::env::temp_dir().join(format!("reims-ctl-big-kext-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join("opencore.img");
        let config = plist(&enabled("Big.kext"));
        let mut other = big.to_vec();
        *other.last_mut().unwrap() ^= 1;
        for format in [ImageFormat::Raw, ImageFormat::Qcow2] {
            let held = |exe: &[u8]| {
                let raw = image_of(&[
                    ("EFI/OC/config.plist", config.as_bytes()),
                    ("EFI/OC/Kexts/Big.kext/Contents/MacOS/Big", exe),
                ]);
                let image = match format {
                    ImageFormat::Raw => raw,
                    ImageFormat::Qcow2 => qcow2(&raw),
                };
                std::fs::write(&p, image).unwrap();
                let read = guest_kexts_in(&p, format, || Ok(set)).unwrap().unwrap();
                assert_eq!(read.wired, read.wireless);
                read.wired
            };
            assert_eq!(held(big), GuestKexts::Held, "{format:?}");
            assert_eq!(
                held(&other),
                GuestKexts::Other(vec!["Big.kext"]),
                "{format:?}"
            );
        }
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// After an update of reims-ctl, the image of a VM an older reims-ctl made holds other builds
    /// of the guest's kexts, or an older set of them, until the VM's next start makes it again
    /// with these (`runtime::prepare`); a VM running since before the update keeps it, as a macOS
    /// install, which keeps its VM running for an hour or more, does. Its warnings tell nothing of
    /// it, and a change of its graphics to reims-vgpu makes it again all the same. An image that
    /// lacks them and lists none of reims-vgpu's own, as one of the user's own may, which no start
    /// makes again, is warned of.
    #[test]
    fn an_image_an_older_reims_ctl_made_is_not_warned_of() {
        let env = crate::testenv::Env::new("older-build");
        let dir = env.root.join("vm");
        std::fs::create_dir_all(&dir).unwrap();
        let host = crate::host::Host {
            os: crate::host::Os::Windows,
            arch: crate::host::Arch::X86_64,
        };
        let of_drivers = |v: &Vm| -> Vec<String> {
            crate::runtime::warnings(v, host)
                .into_iter()
                .filter(|w| w.contains("drivers"))
                .collect()
        };
        let older = image_with_set(b"\xcf\xfa\xed\xfe an older a", &[]);
        let v = on_reims_vgpu(&dir, &qcow2(&older), ImageFormat::Qcow2);
        assert!(older_guest_kexts(&v).is_some() && made_for_other_graphics(&v));
        assert_eq!(missing_guest_kexts(&v), None);
        assert_eq!(of_drivers(&v), Vec::<String>::new());
        // Lacking A.kext but loading B.kext of the set, an older set: not warned of either.
        let older = image_of(&[("EFI/OC/config.plist", plist(&enabled("B.kext")).as_bytes())]);
        let v = on_reims_vgpu(&dir, &qcow2(&older), ImageFormat::Qcow2);
        assert!(older_guest_kexts(&v).is_some() && made_for_other_graphics(&v));
        assert_eq!(missing_guest_kexts(&v), None);
        assert_eq!(of_drivers(&v), Vec::<String>::new());
        // Listing none of them, it is warned of, with how to make it again.
        let lacking = image_of(&[("EFI/OC/config.plist", plist(&enabled("C.kext")).as_bytes())]);
        let v = on_reims_vgpu(&dir, &qcow2(&lacking), ImageFormat::Qcow2);
        let said = missing_guest_kexts(&v).unwrap();
        assert!(
            said.contains("lacks reims-vgpu's macOS drivers (A.kext, B.kext)")
                && said.contains("update-opencore t"),
            "{said}"
        );
        assert_eq!(of_drivers(&v), [said]);
        assert!(older_guest_kexts(&v).is_none() && made_for_other_graphics(&v));
    }

    /// An image holds the guest's kexts where OpenCore loads each, in the set's order, with
    /// the executable reims-ctl carries; one it does not load is lacking, from an older set where
    /// the image lists another of reims-vgpu's own kexts (this set's, or an older one's, enabled or
    /// not) and else from none, and one out of order or of another build is another.
    #[test]
    fn an_image_holds_the_guest_kexts_loaded_in_order_as_carried() {
        let set = &crate::prebuilt::set_for(WifiDrivers::None).unwrap();
        let kexts =
            |loaded: &[&str], listed: &[&str]| guest_kexts(set, loaded, listed, &mut |_| true);
        let all = ["Lilu.kext", "ReimsVgpu.kext", "a.KEXT", "B.kext"];
        assert_eq!(kexts(&all, &all), GuestKexts::Held);
        assert_eq!(
            kexts(&["Lilu.kext", "B.kext"], &["Lilu.kext", "B.kext"]),
            GuestKexts::Older(vec!["A.kext"])
        );
        assert_eq!(
            kexts(
                &["Lilu.kext"],
                &["Lilu.kext", "rgfxiographicsfamilybridge.kext"]
            ),
            GuestKexts::Older(vec!["A.kext", "B.kext"])
        );
        assert_eq!(
            kexts(&["Lilu.kext"], &["Lilu.kext", "WhateverGreen.kext"]),
            GuestKexts::Lacks(vec!["A.kext", "B.kext"])
        );
        assert_eq!(
            kexts(&["B.kext", "A.kext"], &["B.kext", "A.kext"]),
            GuestKexts::Other(vec!["B.kext"])
        );
        // An executable the image holds otherwise than carried, or not at all.
        let mut asked = Vec::new();
        let other = guest_kexts(
            set,
            &["A.kext", "B.kext"],
            &["A.kext", "B.kext"],
            &mut |k| {
                asked.push(k.bundle);
                false
            },
        );
        assert_eq!(other, GuestKexts::Other(vec!["A.kext"]));
        // B.kext has no executable to compare.
        assert_eq!(asked, ["A.kext"]);
        let entries = "<dict><key>BundlePath</key><string>A.kext</string><key>Enabled</key><true/></dict>\
             <dict><key>BundlePath</key><string>B.kext</string><key>Enabled</key><false/></dict>";
        assert_eq!(config(entries).loaded_kexts(), ["A.kext"]);
    }

    #[test]
    fn identity_is_platform_infos_generic() {
        assert_eq!(
            config("").identity().unwrap(),
            Identity {
                model: "iMac20,1".into(),
                serial: "C02D40VEPN5T".into(),
                mlb: "C02029100GU0000JA".into(),
                uuid: "4A2B8C1D-0E3F-4A5B-8C6D-7E8F9A0B1C2D".into(),
                rom: "525400010203".into(),
            }
        );
    }

    #[test]
    fn the_picker_shows_where_misc_boot_show_picker_is_true() {
        let with = |boot: &str| {
            let plist = format!(
                "<plist><dict><key>Misc</key><dict><key>Boot</key><dict>{boot}</dict></dict>\
                 </dict></plist>"
            );
            Config::parse(plist.as_bytes()).unwrap()
        };
        assert!(!config("").shows_picker());
        assert!(!with("").shows_picker());
        assert!(!with("<key>ShowPicker</key><false/>").shows_picker());
        assert!(with("<key>ShowPicker</key><true/>").shows_picker());
    }

    /// The installer's language is NVRAM's prev-lang:kbd, the Apple GUID's data; an image
    /// without it, or with an empty value, leaves the installer to ask.
    #[test]
    fn the_installers_language_is_nvrams_prev_lang() {
        let with = |vars: &str| {
            let plist = format!(
                "<plist><dict><key>NVRAM</key><dict><key>Add</key><dict>\
                 <key>7C436110-AB2A-4BBB-A880-FE41995C9F82</key><dict>{vars}</dict>\
                 </dict></dict></dict></plist>"
            );
            Config::parse(plist.as_bytes()).unwrap().prev_lang()
        };
        let key = "<key>prev-lang:kbd</key>";
        assert_eq!(
            with(&format!("{key}<data>ZW4tVVM6MA==</data>")),
            Some("en-US:0".into())
        );
        assert_eq!(
            with(&format!("{key}<data>emgtSGFuczoyNTI=</data>")),
            Some("zh-Hans:252".into())
        );
        assert_eq!(with(&format!("{key}<data></data>")), None);
        assert_eq!(with(""), None);
        assert_eq!(config("").prev_lang(), None);
    }

    /// [`plist`]'s config.plist with PlatformInfo > Generic > ProcessorType `value`, laid out as
    /// reims-util writes it: an element a line, tabs before it.
    fn with_processor_type_key(plist: &str, value: u64) -> String {
        let at = "      <key>ROM</key>";
        assert!(plist.contains(at));
        plist.replacen(
            at,
            &format!("\t\t\t<key>ProcessorType</key>\n\t\t\t<integer>{value}</integer>\n{at}"),
            1,
        )
    }

    /// A new ProcessorType keeps config.plist's length, whatever its digits, and changes
    /// nothing else it holds; one whose element has too little whitespace around it for the
    /// digits it gains, and one without the key, are refused.
    #[test]
    fn a_processor_type_keeps_config_plists_length() {
        let zero = with_processor_type_key(&plist(&enabled("A.kext")), 0);
        let mut last = zero.clone().into_bytes();
        for value in [0x0709, 0x0F01, 7, 0x1009, 65535, 0, 0x0609] {
            let out = with_processor_type(&last, value).unwrap();
            assert_eq!(out.len(), zero.len(), "{value:#x}");
            let c = Config::parse(&out).unwrap();
            assert_eq!(c.processor_type(), Some(u64::from(value)));
            assert_eq!(
                c.identity().unwrap(),
                Config::parse(zero.as_bytes()).unwrap().identity().unwrap()
            );
            assert_eq!(c.loaded_kexts(), ["A.kext"]);
            last = out;
        }
        let tight = plist("").replacen(
            "      <key>ROM</key>",
            "<key>ProcessorType</key><integer>0</integer><key>ROM</key>",
            1,
        );
        let refused = with_processor_type(tight.as_bytes(), 0x0709).unwrap_err();
        assert!(refused.to_string().contains("too little room"), "{refused}");
        // One digit for one keeps the length with no room.
        assert!(with_processor_type(tight.as_bytes(), 7).is_ok());
        let refused = with_processor_type(plist("").as_bytes(), 0x0709).unwrap_err();
        assert!(
            refused
                .to_string()
                .contains("no PlatformInfo > Generic > ProcessorType")
        );
    }

    /// The value goes into the image, raw or qcow2, through a copy renamed over it: the image
    /// keeps its length, every other file it holds and its identity, and no copy stays beside
    /// it. The same value again writes nothing; 0 gives the name back to OpenCore's own pick.
    #[test]
    fn the_image_takes_the_processor_type() {
        let env = crate::testenv::Env::new("processor-type");
        for format in [ImageFormat::Raw, ImageFormat::Qcow2] {
            let dir = env.root.join(format!("{format:?}"));
            std::fs::create_dir_all(&dir).unwrap();
            let config = with_processor_type_key(&plist(&enabled("A.kext")), 0);
            let raw = image_of_config(&config, carried_a(), &[]);
            let image = match format {
                ImageFormat::Raw => raw,
                ImageFormat::Qcow2 => qcow2(&raw),
            };
            let v = on_reims_vgpu(&dir, &image, format);
            let path = v.path(&v.config.q35.as_ref().unwrap().opencore);
            let id = Config::read(&path, format).unwrap().identity().unwrap();
            let changed = match_processor_type(&v, 0x0709).unwrap();
            assert_eq!(
                changed,
                ProcessorTypeChange::Written {
                    from: 0,
                    to: 0x0709
                }
            );
            let after = std::fs::read(&path).unwrap();
            assert_eq!(after.len(), image.len(), "{format:?}");
            let c = Config::read(&path, format).unwrap();
            assert_eq!(c.processor_type(), Some(0x0709));
            assert_eq!(c.identity().unwrap(), id);
            let disk = Disk::open(&path, format).unwrap();
            let fat = Fat32::open(&disk, esp(&disk).unwrap()).unwrap();
            assert_eq!(
                fat.read_file("EFI/OC/Kexts/A.kext/Contents/MacOS/A")
                    .unwrap()
                    .unwrap(),
                carried_a()
            );
            let part = dir.join(format!(
                "{}.part",
                path.file_name().unwrap().to_string_lossy()
            ));
            assert!(!part.exists());
            assert_eq!(
                match_processor_type(&v, 0x0709).unwrap(),
                ProcessorTypeChange::Kept
            );
            assert_eq!(std::fs::read(&path).unwrap(), after);
            assert_eq!(
                match_processor_type(&v, 0).unwrap(),
                ProcessorTypeChange::Written {
                    from: 0x0709,
                    to: 0
                }
            );
            assert_eq!(
                Config::read(&path, format).unwrap().processor_type(),
                Some(0)
            );
        }
        // An image without the key is left as it is.
        let dir = env.root.join("nokey");
        std::fs::create_dir_all(&dir).unwrap();
        let image = image_loading(&enabled("A.kext"), carried_a(), &[]);
        let v = on_reims_vgpu(&dir, &image, ImageFormat::Raw);
        assert_eq!(
            match_processor_type(&v, 0x0709).unwrap(),
            ProcessorTypeChange::Kept
        );
        assert_eq!(std::fs::read(dir.join("opencore.img")).unwrap(), image);
    }

    /// [`plist`]'s config.plist with Kernel > Quirks > SetApfsTrimTimeout `value`, laid out as
    /// reims-util writes it.
    fn with_trim_timeout(plist: &str, value: &str) -> String {
        let kernel = "<key>Kernel</key>";
        let at = plist.find(kernel).unwrap() + kernel.len();
        let at = at + plist[at..].find("<dict>").unwrap() + "<dict>".len();
        let quirk = format!(
            "\n\t\t<key>Quirks</key>\n\t\t<dict>\n\t\t\t<key>SetApfsTrimTimeout</key>\n\t\t\t{value}\n\t\t</dict>"
        );
        format!("{}{quirk}{}", &plist[..at], &plist[at..])
    }

    /// An image that keeps macOS from TRIMming its free space at a start, as reims-util makes each,
    /// is given macOS's own time for it, once, and keeps its length and all else it holds; one with
    /// any other time, or without the key, is its user's and stays as it is.
    #[test]
    fn a_start_has_macos_trim_its_free_space() {
        let env = crate::testenv::Env::new("start-trim");
        let none = with_trim_timeout(&plist(&enabled("A.kext")), "<integer>0</integer>");
        let own = with_trim_timeout(&plist(&enabled("A.kext")), "<integer>-1</integer>");
        for format in [ImageFormat::Raw, ImageFormat::Qcow2] {
            let dir = env.root.join(format.as_str());
            std::fs::create_dir_all(&dir).unwrap();
            let image = |config: &str| {
                let raw = image_of_config(config, carried_a(), &[]);
                match format {
                    ImageFormat::Raw => raw,
                    ImageFormat::Qcow2 => qcow2(&raw),
                }
            };
            let v = on_reims_vgpu(&dir, &image(&none), format);
            let path = v.path(&v.config.q35.as_ref().unwrap().opencore);
            assert!(trim_at_start(&v).unwrap(), "{format:?}");
            assert_eq!(
                Config::read(&path, format).unwrap().0,
                Config::parse(own.as_bytes()).unwrap().0
            );
            let written = std::fs::read(&path).unwrap();
            assert_eq!(written.len(), image(&none).len());
            assert!(!trim_at_start(&v).unwrap(), "{format:?}");
            assert_eq!(std::fs::read(&path).unwrap(), written);
        }
        let config = with_start_trim(none.as_bytes()).unwrap().unwrap();
        assert_eq!(config.len(), none.len());
        for kept in ["<integer>-1</integer>", "<integer>4294967295</integer>"] {
            let config = with_trim_timeout(&plist(""), kept);
            assert_eq!(with_start_trim(config.as_bytes()).unwrap(), None, "{kept}");
        }
        assert_eq!(with_start_trim(plist("").as_bytes()).unwrap(), None);
    }

    /// A start changes that in the image of a stopped VM whose TRIMs reach the host. A suspended VM
    /// comes back on its image as it was, and a disk whose TRIMs QEMU drops gives nothing back.
    #[test]
    fn a_start_changes_the_trim_only_where_the_host_gets_it() {
        use crate::vm::DiskController::{Ahci, Nvme, Virtio};
        let env = crate::testenv::Env::new("start-trim-where");
        let kexts = enabled("A.kext") + &enabled("B.kext");
        let config = with_trim_timeout(&plist(&kexts), "<integer>0</integer>");
        let image = image_of_config(&config, carried_a(), &[]);
        // A raw disk passes TRIMs on virtio, on every host.
        for (controller, suspended, changes) in [
            (Virtio, false, true),
            (Virtio, true, false),
            (Nvme, false, false),
            (Ahci, false, false),
        ] {
            let at = format!("{controller:?}, suspended {suspended}");
            let dir = env.root.join(&at);
            std::fs::create_dir_all(&dir).unwrap();
            let mut v = on_reims_vgpu(&dir, &image, ImageFormat::Raw);
            v.config.q35.as_mut().unwrap().disk_controller = Some(controller);
            if suspended {
                std::fs::create_dir(dir.join("suspended")).unwrap();
            }
            let mut said = Vec::new();
            let warned = crate::runtime::prepare(&mut v, &mut |s| said.push(s.to_string()));
            assert!(warned.is_empty(), "{at}: {warned:?}");
            assert_eq!(said.len(), usize::from(changes), "{at}: {said:?}");
            let now = std::fs::read(dir.join("opencore.img")).unwrap();
            assert_eq!(now != image, changes, "{at}");
        }
    }

    /// A write stopped part way, killed after the copy took the value and before the rename,
    /// leaves the image as it was, byte for byte, and the VM's settings naming it; a copy an
    /// earlier write left beside it is no matter to the next, which writes the value.
    #[test]
    fn a_processor_type_write_stopped_part_way_leaves_the_image() {
        let env = crate::testenv::Env::new("processor-type-killed");
        let dir = env.root.join("vm");
        std::fs::create_dir_all(&dir).unwrap();
        let config = with_processor_type_key(&plist(&enabled("A.kext")), 0);
        let image = qcow2(&image_of_config(&config, carried_a(), &[]));
        let v = on_reims_vgpu(&dir, &image, ImageFormat::Qcow2);
        let settings = std::fs::read(dir.join(crate::vm::CONFIG_FILE)).unwrap();
        let part = dir.join("opencore.qcow2.part");
        std::fs::write(&part, b"left by a write killed before").unwrap();
        STOP_BEFORE_RENAME.set(true);
        let stopped = match_processor_type(&v, 0x0709);
        STOP_BEFORE_RENAME.set(false);
        assert!(stopped.is_err());
        assert_eq!(std::fs::read(dir.join("opencore.qcow2")).unwrap(), image);
        assert_eq!(
            std::fs::read(dir.join(crate::vm::CONFIG_FILE)).unwrap(),
            settings
        );
        std::fs::write(&part, b"left by a write killed before").unwrap();
        assert_eq!(
            match_processor_type(&v, 0x0709).unwrap(),
            ProcessorTypeChange::Written {
                from: 0,
                to: 0x0709
            }
        );
        let c = Config::read(&dir.join("opencore.qcow2"), ImageFormat::Qcow2).unwrap();
        assert_eq!(c.processor_type(), Some(0x0709));
        assert!(!part.exists());
    }

    /// A read-only image takes the value as another does, and one given through a link leaves its
    /// target as it was. A read-only copy that an earlier write left beside it is replaced.
    #[test]
    fn a_read_only_image_takes_the_processor_type() {
        let env = crate::testenv::Env::new("processor-type-read-only");
        let read_only = |p: &Path| {
            let mut perm = std::fs::metadata(p).unwrap().permissions();
            perm.set_readonly(true);
            std::fs::set_permissions(p, perm).unwrap();
        };
        let config = with_processor_type_key(&plist(&enabled("A.kext")), 0);
        let raw = image_of_config(&config, carried_a(), &[]);
        let written = ProcessorTypeChange::Written {
            from: 0,
            to: 0x0709,
        };
        for (format, file) in [
            (ImageFormat::Raw, "opencore.img"),
            (ImageFormat::Qcow2, "opencore.qcow2"),
        ] {
            let dir = env.root.join(format!("{format:?}"));
            std::fs::create_dir_all(&dir).unwrap();
            let image = match format {
                ImageFormat::Raw => raw.clone(),
                ImageFormat::Qcow2 => qcow2(&raw),
            };
            let v = on_reims_vgpu(&dir, &image, format);
            let (path, part) = (dir.join(file), dir.join(format!("{file}.part")));
            read_only(&path);
            std::fs::write(&part, b"left by a write killed before").unwrap();
            read_only(&part);
            assert_eq!(match_processor_type(&v, 0x0709).unwrap(), written);
            let c = Config::read(&path, format).unwrap();
            assert_eq!(c.processor_type(), Some(0x0709));
            assert!(!part.exists());
        }
        #[cfg(unix)]
        {
            let dir = env.root.join("link");
            std::fs::create_dir_all(&dir).unwrap();
            let v = on_reims_vgpu(&dir, &raw, ImageFormat::Raw);
            let (path, target) = (dir.join("opencore.img"), env.root.join("target.img"));
            std::fs::rename(&path, &target).unwrap();
            read_only(&target);
            std::os::unix::fs::symlink(&target, &path).unwrap();
            assert_eq!(match_processor_type(&v, 0x0709).unwrap(), written);
            assert!(std::fs::metadata(&target).unwrap().permissions().readonly());
            assert_eq!(std::fs::read(&target).unwrap(), raw);
            let c = Config::read(&path, ImageFormat::Raw).unwrap();
            assert_eq!(c.processor_type(), Some(0x0709));
        }
    }

    /// The write is refused before any copy while another VM runs on the same image, which its
    /// settings name by hand: the rename would replace the file it boots from.
    #[test]
    fn a_processor_type_waits_for_another_vm_on_its_image() {
        let env = crate::testenv::Env::new("processor-type-shared");
        let dir = env.root.join("vms/t");
        let other = env.root.join("vms/o");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::create_dir_all(&other).unwrap();
        let config = with_processor_type_key(&plist(&enabled("A.kext")), 0);
        let image = image_of_config(&config, carried_a(), &[]);
        let v = on_reims_vgpu(&dir, &image, ImageFormat::Raw);
        let shared = dir.join("opencore.img");
        let settings = format!(
            r#"
            name = "o"
            profile = "q35-x86_64"
            cpus = 2
            memory_mib = 4096
            disk = "disk.img"
            disk_format = "raw"
            graphics = "reims-vgpu"
            [q35]
            opencore = "{}"
            opencore_format = "raw"
            firmware_code = "OVMF_CODE.fd"
            firmware_vars = "OVMF_VARS.fd"
            "#,
            crate::testenv::toml_path(&shared)
        );
        std::fs::write(other.join(crate::vm::CONFIG_FILE), settings).unwrap();
        let mut reg = crate::vm::Registry::default();
        reg.add("t", &dir).unwrap();
        reg.add("o", &other).unwrap();
        reg.save().unwrap();
        let o = Vm::load(&other).unwrap();
        let mut qemu = crate::runtime::test_qemu(&o.pidfile());
        let refused = match_processor_type(&v, 0x0709).unwrap_err().to_string();
        assert!(
            refused.contains("o is running on t's OpenCore image"),
            "{refused}"
        );
        assert_eq!(std::fs::read(&shared).unwrap(), image);
        assert!(!dir.join("opencore.img.part").exists());
        let _ = qemu.kill();
        let _ = qemu.wait();
        // Shut down but suspended, it still comes back with the image as it was.
        std::fs::create_dir(o.dir.join("suspended")).unwrap();
        let refused = match_processor_type(&v, 0x0709).unwrap_err().to_string();
        assert!(
            refused.contains("o is suspended on t's OpenCore image"),
            "{refused}"
        );
        assert_eq!(std::fs::read(&shared).unwrap(), image);
    }

    /// A start writes the host's processor type after it makes an image of an older set again,
    /// whose reims-util writes OpenCore's own pick, 0: the new image boots with the host's. A host
    /// whose CPU states no family gives the name back to OpenCore.
    #[test]
    fn a_start_names_the_hosts_processor_after_a_new_image() {
        let env = crate::testenv::Env::new("start-processor-type");
        let dir = env.root.join("vm");
        std::fs::create_dir_all(&dir).unwrap();
        let old = with_processor_type_key(&plist(&enabled("B.kext")), 0x0905);
        let image = image_of(&[("EFI/OC/config.plist", old.as_bytes())]);
        let (mut v, args) = older_set_vm(&env, &dir, &image);
        let config = with_processor_type_key(&plist(&(enabled("A.kext") + &enabled("B.kext"))), 0);
        std::fs::write(
            env.root.join("made.img"),
            qcow2(&image_of_config(&config, carried_a(), &[])),
        )
        .unwrap();
        let mut said = Vec::new();
        let warned = crate::host::tests::with_cpu_brand(
            Some("AMD Ryzen 7 7840HS w/ Radeon 780M Graphics"),
            || crate::runtime::prepare(&mut v, &mut |s| said.push(s.to_string())),
        );
        assert!(warned.is_empty(), "{warned:?}");
        assert!(args.exists(), "reims-util made the image again");
        assert!(holds_guest_kexts(&v));
        let q = v.config.q35.clone().unwrap();
        let image = v.path(&q.opencore);
        let read = || {
            Config::read(&image, q.opencore_format)
                .unwrap()
                .processor_type()
        };
        assert_eq!(read(), Some(0x0709));
        assert!(
            said.last()
                .unwrap()
                .contains("names the processor Intel Core i7"),
            "{said:?}"
        );
        let mut said = Vec::new();
        let warned =
            crate::host::tests::with_cpu_brand(Some("Intel(R) Pentium(R) Gold 7505"), || {
                crate::runtime::prepare(&mut v, &mut |s| said.push(s.to_string()))
            });
        assert!(warned.is_empty(), "{warned:?}");
        assert_eq!(read(), Some(0));
        assert!(said.last().unwrap().contains("to OpenCore"), "{said:?}");
    }

    /// What a start's renewal leaves of a VM where a step of it is refused, or a kill cuts it off
    /// there: settings that name a whole image, the old or the new, the image the user gave
    /// wherever a new one was to replace it, and nothing in the way of the next start, which has the
    /// VM's image be this reims-ctl's and leaves none of a renewal's own files.
    fn a_renewal_refused_or_cut_off_at_any_step_leaves_an_image_that_boots(turns: Turns) {
        // An entry that loads a kext on every Darwin version is one a merge can't take.
        let kexts = |old: &str| match old {
            "merged" => set_entries(),
            _ => enabled("A.kext") + &enabled("B.kext"),
        };
        let image = |old: &str, build: &str| image_loading(&kexts(old), build.as_bytes(), &[]);
        let mut bad = Vec::new();
        for (old, format, kept_before) in [
            ("merged", ImageFormat::Raw, None),
            ("raw", ImageFormat::Raw, Some(ImageFormat::Raw)),
            ("qcow2", ImageFormat::Qcow2, Some(ImageFormat::Raw)),
        ] {
            let bytes = |build: &str, format: ImageFormat| match format {
                ImageFormat::Raw => image(old, build),
                ImageFormat::Qcow2 => qcow2(&image(old, build)),
            };
            // `v` given an image of `format` of its own, as an older reims-ctl's or the user's.
            let given = |v: &mut Vm, build: &str, format: ImageFormat| {
                let named = match format {
                    ImageFormat::Raw => "opencore.img",
                    ImageFormat::Qcow2 => "opencore.qcow2",
                };
                std::fs::write(v.dir.join(named), bytes(build, format)).unwrap();
                *v = Vm::load(&v.dir).unwrap();
                let q = v.config.q35.as_mut().unwrap();
                q.opencore = named.into();
                q.opencore_format = format;
                v.save().unwrap();
            };
            let started = |v: &mut Vm| crate::runtime::prepare(v, &mut |_| {}).join("\n");
            let env = std::cell::RefCell::new(None);
            let run = |turn: &steps::Turn| {
                drop(env.take());
                let made = crate::testenv::Env::new("renewal-steps");
                let dir = made.root.join("vm");
                std::fs::create_dir_all(&dir).unwrap();
                let (mut v, _) = older_set_vm(&made, &dir, &bytes("first", ImageFormat::Raw));
                std::fs::remove_file(dir.join("opencore.img")).unwrap();
                if let Some(before) = kept_before {
                    given(&mut v, "kept before", before);
                    assert_eq!(started(&mut v), "");
                }
                given(&mut v, "the old", format);
                env.replace(Some(made));
                let warned = turn.run(|| started(&mut v));
                (dir, warned)
            };
            let look = |(dir, warned): (PathBuf, String), step: &str| {
                let at = format!("{old}, {kept_before:?} kept before, {step}");
                let names = || -> Vec<String> {
                    let there = std::fs::read_dir(&dir).unwrap();
                    there
                        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
                        .collect()
                };
                let holds = |bytes: &[u8]| {
                    (names().iter()).any(|n| std::fs::read(dir.join(n)).is_ok_and(|b| b == bytes))
                };
                let mut v = match Vm::load(&dir) {
                    Ok(v) => v,
                    Err(e) => return bad.push(format!("{at}: {e:#}")),
                };
                let q = v.config.q35.clone().unwrap();
                let named = std::fs::read(v.path(&q.opencore)).unwrap_or_default();
                let theirs = bytes("the old", format);
                let new = !guest_kexts_differ(&v)
                    && Config::read(&v.path(&q.opencore), q.opencore_format).is_ok();
                if named != theirs && !new {
                    bad.push(format!(
                        "{at}: no whole image is named, {:?}: {warned}",
                        names()
                    ));
                }
                if old != "merged" && !holds(&theirs) {
                    bad.push(format!(
                        "{at}: the old image is lost, {:?}: {warned}",
                        names()
                    ));
                }
                // The next start, and one after another image of the user's.
                for again in ["the next start", "a later one"] {
                    if again == "a later one" {
                        given(&mut v, "another", format);
                    }
                    let warned = started(&mut v);
                    if guest_kexts_differ(&v) || !warned.is_empty() {
                        bad.push(format!("{at}: {again}: {:?}: {warned}", names()));
                    }
                }
                let left: Vec<_> = (names().into_iter())
                    .filter(|n| n.contains(".part") || n.contains(".new."))
                    .collect();
                if !left.is_empty() {
                    bad.push(format!("{at}: left {left:?}"));
                }
            };
            let steps = turns.take(run, look);
            assert!(steps.len() * turns.of > 15, "{old}: {steps:#?}");
        }
        assert!(bad.is_empty(), "{} findings: {bad:#?}", bad.len());
    }
    crate::testenv::share_turns!(
        a_renewal_refused_or_cut_off_at_any_step_leaves_an_image_that_boots
    );
}
