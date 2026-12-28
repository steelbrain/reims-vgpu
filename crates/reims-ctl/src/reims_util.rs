//! reims-util (<https://github.com/steelbrain/reims-util>) makes what a new x86-64 VM boots from:
//! an OpenCore image, with OVMF's code and variables beside it, and a macOS installer, downloaded
//! from Apple and checked against Apple's chunklists. It also makes an existing VM a new OpenCore
//! image presenting the same Mac (opencore.rs). For a VM on reims-vgpu's own device, an image
//! holds the guest's kext set reims-ctl carries (Graft, ReimsGraphics and RgfxGate), each given
//! by `--add-kext` in the set's order ([`kext_args`]); for one on another device, no kext.
//! reims-ctl runs it with `--json`: each line on its stdout is an event, `step`, `progress` or
//! `note`, and the last is `done`, with what it made, or `error`.
//!
//! It is installed beside reims-ctl, at [`REV`], by `cargo install` from its repository
//! ([`install`]). `reims-ctl __record-install`, which scripts/install-ctl.sh runs last, installs
//! it on Linux, where x86-64 VMs need it, and on any host where one is beside reims-ctl already
//! ([`beside`]), which moves to [`REV`]. So the update that brings a reims-ctl that needs it
//! installs it too, though that update runs the script it started with, which predates
//! reims-util. `REIMS_CTL_UTIL` names a binary to use instead.
//!
//! A reims-ctl installed some other way (`cargo install --path`) runs whatever reims-util is
//! beside it or on PATH, which can be from an older commit than [`REV`]: one that makes OpenCore
//! images with what an earlier reims-ctl wanted. reims-ctl says so where cargo's records show it
//! ([`stale`]): `doctor` fails on it, and the first run of it in a process says it.
//!
//! An install builds it in an empty target directory: cargo 1.98.1 judges a git package's binary
//! up to date across commits (measured 2026-10-13): from a target directory an earlier commit was
//! built in, `cargo install --rev` of a later one installs the earlier commit's binary and records
//! it as the later one's. cargo replaces a reims-util installed from another commit or from a
//! path, and leaves one already at [`REV`] as it is, building nothing (measured 2026-10-26, cargo
//! 1.98.1), so an install moves it to the pin and no further. The build takes 12 s on an M3 Max.
//!
//! Installers go in the data directory's `installers`, shared by every VM: a VM uses an offline
//! installer in place, and a raw copy of an online one, a DMG (create.rs). A download stopped
//! part way is continued by the next, and an installer already there is checked against Apple's
//! chunklists and kept. One reims-util at a time writes there ([`lock`]).

use crate::ask::ask;
use crate::opencore::Identity;
use crate::paths;
use crate::prebuilt::{self, Kext, WifiDrivers};
use crate::vm::Graphics;
use crate::work::DownloadLine;
use anyhow::{Context, Result, bail};
pub(crate) use reims_restore::pipeline::size;
use serde::Deserialize;
use std::ffi::OsStr;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

pub const REPO: &str = "https://github.com/steelbrain/reims-util";
/// The commit [`install`] installs.
pub const REV: &str = "03cc8f5d2b0cadef7194bbbd1834c44615fff115";

/// The reims-util binary: `REIMS_CTL_UTIL`, else the one beside reims-ctl, where both are
/// installed, else the first on PATH.
pub fn binary() -> Result<PathBuf> {
    if let Some(p) = std::env::var_os("REIMS_CTL_UTIL") {
        return Ok(paths::native(PathBuf::from(p)));
    }
    beside().or_else(|| which(UTIL_FILE)).with_context(|| {
        format!(
            "reims-util is not installed: {}, which installs it",
            crate::install::run_install_again()
        )
    })
}

/// cargo's file name: `cargo`, and `cargo.exe` on Windows.
const CARGO_FILE: &str = if cfg!(windows) { "cargo.exe" } else { "cargo" };

/// reims-util's file name: `reims-util`, and `reims-util.exe` on Windows.
const UTIL_FILE: &str = if cfg!(windows) {
    "reims-util.exe"
} else {
    "reims-util"
};

/// The reims-util beside the running reims-ctl, in the bin directory cargo installed both into.
pub fn beside() -> Option<PathBuf> {
    std::env::current_exe()
        .ok()
        .and_then(|e| e.parent().map(|d| d.join(UTIL_FILE)))
        .filter(|p| p.is_file())
}

/// The commit cargo installed the reims-util at `bin` from, where it installed it from reims-util's
/// repository: the install root holding `bin/` keeps cargo's record of each package it installed,
/// `.crates2.json`, keyed `reims-util 0.1.0 (git+<repository>?rev=<rev>#<commit>)`.
pub fn installed_commit(bin: &Path) -> Option<String> {
    let root = bin.parent()?.parent()?;
    let text = std::fs::read_to_string(root.join(".crates2.json")).ok()?;
    let record: serde_json::Value = serde_json::from_str(&text).ok()?;
    record
        .get("installs")?
        .as_object()?
        .iter()
        .find_map(|(key, install)| {
            let bins = install.get("bins")?.as_array()?;
            if !bins.iter().any(|b| b.as_str() == Some("reims-util")) {
                return None;
            }
            let source = key.split_once(" (")?.1.strip_suffix(')')?;
            let git = source.strip_prefix("git+")?;
            let (url, commit) = git.rsplit_once('#')?;
            url.starts_with(REPO).then(|| commit.to_string())
        })
}

/// Where the reims-util at `bin` is from a commit of reims-util's repository other than [`REV`],
/// what to say: it may make what an earlier reims-ctl wanted. None where it is at [`REV`], or
/// where cargo keeps no record of its commit (a build from a path, `REIMS_CTL_UTIL`'s binary).
pub fn stale(bin: &Path) -> Option<String> {
    if std::env::var_os("REIMS_CTL_UTIL").is_some() {
        return None;
    }
    let commit = installed_commit(bin)?;
    (commit != REV).then(|| {
        format!(
            "{} is reims-util's commit {}, not {}, the one this reims-ctl runs: {}, which \
             installs it",
            bin.display(),
            &commit[..commit.len().min(7)],
            &REV[..7],
            crate::install::run_install_again()
        )
    })
}

/// [`stale`]'s note of the reims-util reims-ctl runs ([`binary`]), where it has one.
pub fn stale_note() -> Option<String> {
    binary().ok().and_then(|b| stale(&b))
}

/// What a warning of an OpenCore image's failed renewal says before its `reims-ctl
/// update-opencore NAME`: where `stale`, [`stale`]'s note of the reims-util reims-ctl runs, says
/// it is from another commit than [`REV`], that note and "then", since update-opencore runs the
/// same reims-util and would fail as the renewal did; else nothing.
pub fn before_update_opencore(stale: Option<&str>) -> String {
    stale.map(|n| format!("{n}; then ")).unwrap_or_default()
}

/// `reims-util --version`: "reims-util 2026-12-25.03cc8f5", the version of the commit it was built
/// from.
pub fn version(bin: &Path) -> Option<String> {
    let o = ask(Command::new(bin).arg("--version")).ok()?;
    let v = String::from_utf8_lossy(&o.stdout).trim().to_string();
    (o.status.success() && !v.is_empty()).then_some(v)
}

/// Installs reims-util at [`REV`] with `cargo install`, into the bin directory it installed
/// reims-ctl into, building afresh in the cache directory from `repo`, the reims-vgpu checkout,
/// whose rust-toolchain.toml picks the toolchain. One from another commit or source is replaced,
/// and one at [`REV`] is left as it is (the module doc).
#[expect(clippy::disallowed_methods, reason = "a build")]
pub fn install(repo: &Path) -> Result<()> {
    let cargo = which(CARGO_FILE)
        .or_else(|| {
            let home = std::env::var_os("CARGO_HOME")
                .map(PathBuf::from)
                .unwrap_or_else(|| paths::home().join(".cargo"));
            Some(home.join("bin").join(CARGO_FILE)).filter(|p| p.is_file())
        })
        .context("cargo is not installed")?;
    // An earlier commit's build there would be installed as this one's (the module's doc).
    // The installer names a directory where the cache's path is one the build cannot read
    // (scripts/install-ctl.sh, BUILDS).
    let target = std::env::var_os("CARGO_TARGET_DIR")
        .map_or_else(paths::cache_dir, |d| repo.join(d))
        .join("util-target");
    let _ = std::fs::remove_dir_all(&target);
    let status = Command::new(&cargo)
        .args([
            "install", "--locked", "--quiet", "--git", REPO, "--rev", REV,
        ])
        .arg("reims-util")
        .env("CARGO_TARGET_DIR", &target)
        .current_dir(repo)
        .stdin(Stdio::null())
        .status()
        .with_context(|| format!("run {}", cargo.display()))?;
    let _ = std::fs::remove_dir_all(&target);
    if !status.success() {
        bail!("cargo install of reims-util failed ({status})");
    }
    Ok(())
}

fn which(name: &str) -> Option<PathBuf> {
    std::env::split_paths(&std::env::var_os("PATH")?)
        .map(|d| d.join(name))
        .find(|p| p.is_file())
}

/// A macOS reims-util has installers for, as `online-installer list` gives it.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Version {
    /// "macOS Tahoe 26".
    pub name: String,
    /// What names it on reims-util's command line: "tahoe".
    pub slug: String,
}

impl Version {
    /// Its number: "26", "10.15".
    pub fn number(&self) -> &str {
        self.name.rsplit(' ').next().unwrap_or_default()
    }

    /// Its name without "macOS " and its number: "Big Sur".
    pub fn short_name(&self) -> &str {
        let n = self.name.strip_prefix("macOS ").unwrap_or(&self.name);
        n.strip_suffix(self.number()).unwrap_or(n).trim()
    }
}

/// The oldest macOS reims-ctl downloads, by its major number: macOS 11, Big Sur. reims-util
/// lists older ones too (10.13 to 10.15), which reims-ctl neither offers nor downloads. An
/// installer or disk of the user's own is used whatever macOS it holds.
pub const OLDEST_DOWNLOAD: u32 = 11;

/// Whether reims-ctl downloads macOS `version` ("26", "10.15", "10.15.7"): macOS 11 and later.
pub fn downloads(version: &str) -> bool {
    major(version) >= OLDEST_DOWNLOAD
}

/// What a create says as it refuses to download macOS `version`, one below 11.
pub fn not_downloaded(version: &str) -> String {
    format!("reims-ctl downloads macOS {OLDEST_DOWNLOAD} and later, not macOS {version}")
}

/// Every version reims-util has installers for, newest first, as `online-installer list` gives
/// them, macOS below 11 among them. reims-util knows them without the network.
pub fn listed() -> Result<Vec<Version>> {
    let r = run(&["online-installer".as_ref(), "list".as_ref()], &mut |_| {})?;
    serde_json::from_value(r).context("read reims-util's list of versions")
}

/// The versions reims-ctl downloads, newest first: those of reims-util's list it downloads
/// ([`downloadable`]). The interface offers these, and its first is the newest.
pub fn versions() -> Result<Vec<Version>> {
    Ok(downloadable(listed()?))
}

/// Of `list`, the versions reims-ctl downloads ([`downloads`]), in their order.
fn downloadable(list: Vec<Version>) -> Vec<Version> {
    list.into_iter().filter(|v| downloads(v.number())).collect()
}

/// macOS to download for a new VM.
#[derive(Clone, Debug, PartialEq)]
pub struct Download {
    /// What reims-util takes: a name ("tahoe"), a number ("26") or `latest`, and for an offline
    /// installer also a release ("26.6.2") or a build ("25G83").
    pub version: String,
    /// An offline installer, of one release, which installs with no network, rather than an
    /// online one, Apple's recovery image, whose Reinstall macOS downloads the newest release.
    pub offline: bool,
}

/// An installer reims-util made.
#[derive(Clone, Debug)]
pub struct Installer {
    pub image: PathBuf,
    /// Its macOS's version: the macOS's number ("26") for an online installer, the release
    /// ("26.6.2") for an offline one.
    pub version: String,
}

#[derive(Deserialize)]
struct OnlineResult {
    title: String,
    image: PathBuf,
}

#[derive(Deserialize)]
struct OfflineResult {
    installer: OfflineRelease,
    image: PathBuf,
}

#[derive(Deserialize)]
struct OfflineRelease {
    version: String,
}

/// Downloads `d`'s installer into the installers directory, or continues its download, or
/// checks the one there.
pub fn installer(d: &Download, progress: &mut dyn FnMut(&str)) -> Result<Installer> {
    let v = d.version.trim();
    if v.is_empty() || v.eq_ignore_ascii_case("list") {
        bail!(
            "give the macOS to download, macOS {OLDEST_DOWNLOAD} or later: a name (tahoe), a \
             number (26) or latest"
        );
    }
    let dir = paths::installers_dir();
    std::fs::create_dir_all(&dir).with_context(|| format!("create {}", dir.display()))?;
    let _lock = lock(&dir, progress)?;
    let kind = if d.offline {
        "offline-installer"
    } else {
        "online-installer"
    };
    let r = run(
        &[kind.as_ref(), v.as_ref(), "-o".as_ref(), dir.as_os_str()],
        progress,
    )?;
    Ok(if d.offline {
        let o: OfflineResult = serde_json::from_value(r).context("read reims-util's result")?;
        Installer {
            image: o.image,
            version: o.installer.version,
        }
    } else {
        let o: OnlineResult = serde_json::from_value(r).context("read reims-util's result")?;
        Installer {
            image: o.image,
            version: o.title.rsplit(' ').next().unwrap_or_default().to_string(),
        }
    })
}

#[derive(Deserialize)]
struct OpencoreResult {
    smbios: Smbios,
}

#[derive(Deserialize)]
struct Smbios {
    model: String,
    serial: String,
}

/// The arguments that add kexts to the OpenCore image of a VM on `graphics`, with `drivers` for its
/// Wi-Fi card: on reims-vgpu's own device, each of the guest's kexts the VM is to have
/// ([`Kext::is_for`]; [`prebuilt::guest_kexts`], written to the data directory first), in the set's
/// order, which is the order OpenCore loads them in; none on another.
pub fn kext_args(graphics: Graphics, drivers: WifiDrivers) -> Result<Vec<String>> {
    if graphics != Graphics::ReimsVgpu {
        return Ok(Vec::new());
    }
    let bundles = prebuilt::guest_kexts()?;
    let all = prebuilt::set()?.iter().zip(bundles);
    let (set, bundles): (Vec<_>, Vec<_>) = all.filter(|(k, _)| k.is_for(drivers)).unzip();
    add_kexts(&set, &bundles)
}

/// `--add-kext PATH[,MIN[,MAX]]` for each of `set`, at `bundles`: its bundle's path, then the
/// Darwin versions it loads on, as reims-util takes them. A bound only of the newest is given
/// with the oldest, 0.0.0, before it.
fn add_kexts(set: &[&Kext], bundles: &[PathBuf]) -> Result<Vec<String>> {
    let mut args = Vec::new();
    for (k, b) in set.iter().zip(bundles) {
        let mut v = b
            .to_str()
            .filter(|p| !p.contains(','))
            .with_context(|| {
                format!(
                    "{} is not a path reims-util's --add-kext takes (UTF-8, with no ','): set \
                     XDG_DATA_HOME to a directory whose path is",
                    b.display()
                )
            })?
            .to_string();
        match (k.min_kernel, k.max_kernel) {
            (None, None) => {}
            (Some(min), None) => v.push_str(&format!(",{min}")),
            (min, Some(max)) => v.push_str(&format!(",{},{max}", min.unwrap_or("0.0.0"))),
        }
        args.extend(["--add-kext".to_string(), v]);
    }
    Ok(args)
}

/// Makes an OpenCore image at `image`, with `OVMF_CODE.fd` and `OVMF_VARS.fd` beside it, for a VM
/// whose network card is `mac`, which becomes its ROM, as a Mac's ROM is its first network
/// card's address, and which installs macOS `version` where it is known; `kexts` adds kexts
/// ([`kext_args`]), and `prev_lang` sets the installer's language where it is not empty
/// ([`lang_args`]).
pub fn opencore(
    image: &Path,
    mac: &str,
    version: Option<&str>,
    kexts: &[String],
    prev_lang: &str,
    progress: &mut dyn FnMut(&str),
) -> Result<()> {
    let args = opencore_args(mac, version, kexts, prev_lang);
    make_opencore(image, &args, progress)
}

/// The arguments that make a new Mac's image: [`opencore`]'s.
fn opencore_args(
    mac: &str,
    version: Option<&str>,
    kexts: &[String],
    prev_lang: &str,
) -> Vec<String> {
    let mut args = vec!["--rom".to_string(), mac.to_string()];
    if let Some(m) = version.and_then(model_for) {
        args.extend(["--model".to_string(), m.to_string()]);
    }
    lang_args(&mut args, prev_lang);
    args.extend(kexts.iter().cloned());
    args
}

/// Makes an OpenCore image at `image` presenting the Mac `id`, for a VM that has its OVMF: no
/// OVMF is written. `show_picker` shows OpenCore's boot picker at each start, which reims-util
/// hides by default; `kexts` adds kexts ([`kext_args`]), and `prev_lang` sets the installer's
/// language where it is not empty ([`lang_args`]).
pub fn opencore_as(
    image: &Path,
    id: &Identity,
    show_picker: bool,
    kexts: &[String],
    prev_lang: &str,
    progress: &mut dyn FnMut(&str),
) -> Result<()> {
    let mut args = identity_args(id, prev_lang);
    args.push("--no-ovmf".to_string());
    if show_picker {
        args.push("--show-picker".to_string());
    }
    args.extend(kexts.iter().cloned());
    make_opencore(image, &args, progress)
}

/// Makes an OpenCore image at `image` presenting the Mac `id`, with `OVMF_CODE.fd` and
/// `OVMF_VARS.fd` beside it, for a new VM whose disk's macOS ran on that Mac; `kexts` adds kexts
/// ([`kext_args`]), and `prev_lang` sets the installer's language where it is not empty
/// ([`lang_args`]).
pub fn opencore_presenting(
    image: &Path,
    id: &Identity,
    kexts: &[String],
    prev_lang: &str,
    progress: &mut dyn FnMut(&str),
) -> Result<()> {
    let mut args = identity_args(id, prev_lang);
    args.extend(kexts.iter().cloned());
    make_opencore(image, &args, progress)
}

/// The arguments that make reims-util's image present the Mac `id`, in the installer's language
/// `prev_lang` where it is set ([`lang_args`]).
fn identity_args(id: &Identity, prev_lang: &str) -> Vec<String> {
    let mut args: Vec<String> = [
        "--model", &id.model, "--serial", &id.serial, "--mlb", &id.mlb, "--uuid", &id.uuid,
        "--rom", &id.rom,
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    lang_args(&mut args, prev_lang);
    args
}

/// Adds reims-util's `--prev-lang` and its value to `args` where `prev_lang` holds one, as
/// NVRAM's prev-lang:kbd holds it (`en-US:0`, `zh-Hans:252`): the installer starts in that
/// language. Empty leaves it unset, so the installer asks which language to use.
fn lang_args(args: &mut Vec<String>, prev_lang: &str) {
    let lang = prev_lang.trim();
    if !lang.is_empty() {
        args.extend(["--prev-lang".to_string(), lang.to_string()]);
    }
}

fn make_opencore(image: &Path, args: &[String], progress: &mut dyn FnMut(&str)) -> Result<()> {
    let mut all: Vec<&OsStr> = vec!["opencore".as_ref(), "-o".as_ref(), image.as_os_str()];
    all.extend(args.iter().map(OsStr::new));
    reims_restore::sys::steps::step("reims-util opencore", image)?;
    let r = run(&all, progress)?;
    if let Ok(o) = serde_json::from_value::<OpencoreResult>(r) {
        progress(&format!(
            "OpenCore presents the VM as {}; its serial is {}",
            mac_named(&o.smbios.model),
            o.smbios.serial
        ));
    }
    Ok(())
}

/// The Mac model an OpenCore image presents for macOS `version` ("10.14", "26.6.2"), where it is
/// not reims-util's default: the iMac20,1 runs macOS 10.15.6 to 26, and the iMacPro1,1 10.13 to
/// 15.
pub fn model_for(version: &str) -> Option<&'static str> {
    let mut parts = version.trim().split('.');
    let minor = parts.nth(1).and_then(|m| m.parse::<u32>().ok());
    match (major(version), minor) {
        (10, Some(m)) if m < 15 => Some("iMacPro1,1"),
        _ => None,
    }
}

/// The macOS releases the Mac `model` runs, of those an OpenCore image reims-util makes presents
/// ([`model_for`]): the iMac20,1 runs macOS 10.15.6 to 26, and the iMacPro1,1 10.13 to 15. None
/// for another model, which reims-ctl knows no releases of.
pub fn model_runs(model: &str) -> Option<&'static str> {
    match model {
        "iMac20,1" => Some("macOS 10.15.6 to 26"),
        "iMacPro1,1" => Some("macOS 10.13 to 15"),
        _ => None,
    }
}

/// The SMBIOS Memory Error Correction of the Mac `model`'s RAM, of those an OpenCore image
/// reims-util makes presents ([`model_for`]), which System Information shows as the memory's
/// "ECC": 3, none, for the iMac20,1, whose DDR4 has no ECC, and 6, multi-bit ECC, for the
/// iMacPro1,1, whose DDR4 has ECC. None for another model, whose RAM reims-ctl does not know.
pub fn model_memory_error_correction(model: &str) -> Option<u8> {
    match model {
        "iMac20,1" => Some(0x03),
        "iMacPro1,1" => Some(0x06),
        _ => None,
    }
}

/// The memory slots of the Mac `model`, of those an OpenCore image reims-util makes presents
/// ([`model_for`]), which System Information lists: the iMac20,1's four, for SO-DIMMs. None for
/// another model, whose slots reims-ctl does not know.
pub fn model_memory_slots(model: &str) -> Option<u16> {
    match model {
        "iMac20,1" => Some(4),
        _ => None,
    }
}

/// The Mac `model` as reims-ctl names it, where it says which Mac a VM's image presents: with the
/// macOS releases it runs ([`model_runs`]), which the VM's must be, as a kept image's Mac was
/// chosen for another macOS.
pub fn mac_named(model: &str) -> String {
    let a = if model.starts_with(['a', 'e', 'i', 'o', 'u', 'A', 'E', 'I', 'O', 'U']) {
        "an"
    } else {
        "a"
    };
    match model_runs(model) {
        Some(runs) => format!("{a} {model}, which runs {runs}"),
        None => format!("{a} {model}, whose macOS releases reims-ctl does not know"),
    }
}

pub(crate) fn major(version: &str) -> u32 {
    version
        .trim()
        .split('.')
        .next()
        .and_then(|m| m.parse().ok())
        .unwrap_or(0)
}

#[derive(Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
enum Event {
    Step { message: String },
    Progress { done: u64, total: Option<u64> },
    Note { message: String },
    Done { result: serde_json::Value },
    Error { message: String },
}

/// Runs reims-util with `--json` and `args`, passing its steps and notes to `progress`, and its
/// progress as [`DownloadLine`] tells it, at most once a second but for the first and the last;
/// returns its result. Where the computer has no network at all ([`crate::os::no_network`]), its
/// first failed request ends it ([`Offline`]), with [`NoNetwork`].
fn run(args: &[&OsStr], progress: &mut dyn FnMut(&str)) -> Result<serde_json::Value> {
    #[cfg(test)]
    if let Some(offline) = tests::OFFLINE_HERE.get() {
        return run_on(args, progress, &|| offline);
    }
    run_on(args, progress, &crate::os::no_network)
}

/// The error of a run that needed a download on a computer with no network, naming the step it was
/// for.
#[derive(Debug)]
pub struct NoNetwork(String);

impl std::fmt::Display for NoNetwork {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: this computer has no network connection", self.0)
    }
}

impl std::error::Error for NoNetwork {}

/// [`run`], with `no_network` telling whether the computer has none.
#[expect(
    clippy::disallowed_methods,
    reason = "a download, whose own requests have limits"
)]
fn run_on(
    args: &[&OsStr],
    progress: &mut dyn FnMut(&str),
    no_network: &dyn Fn() -> bool,
) -> Result<serde_json::Value> {
    let bin = binary()?;
    // A stale reims-util is said once a process, at the first run.
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if let Some(note) = stale(&bin)
        && !SAID.swap(true, std::sync::atomic::Ordering::Relaxed)
    {
        progress(&note);
    }
    let mut cmd = Command::new(&bin);
    cmd.arg("--json")
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    end_with_parent(&mut cmd);
    cache_where_reims_ctl_does(&mut cmd);
    let mut child = cmd
        .spawn()
        .with_context(|| format!("run {}", bin.display()))?;
    let stderr = child.stderr.take();
    let err_thread = std::thread::spawn(move || {
        let mut s = String::new();
        if let Some(mut e) = stderr {
            let _ = e.read_to_string(&mut s);
        }
        s
    });
    let mut step = String::new();
    let mut shown = DownloadLine::default();
    let mut offline = Offline::default();
    let mut result = None;
    let stdout = child.stdout.take().context("reims-util's output")?;
    for line in BufReader::new(stdout).lines() {
        let Ok(event) = serde_json::from_str::<Event>(&line?) else {
            continue;
        };
        match event {
            Event::Step { message } => {
                step = lower_first(&message);
                shown = DownloadLine::default();
                offline.step();
                progress(&step);
            }
            Event::Note { message } => {
                if offline.gives_up(&message, no_network) {
                    // What it has of the file stays, and the next run goes on from there.
                    crate::ask::end_within(&mut child, std::time::Duration::ZERO);
                    let what = if step.is_empty() { "reims-util" } else { &step };
                    return Err(NoNetwork(what.to_string()).into());
                }
                progress(&message)
            }
            Event::Progress { done, total } => {
                offline.progress(done);
                if let Some(line) = shown.line(&step, done, total) {
                    progress(&line);
                }
            }
            Event::Done { result: r } => result = Some(Ok(r)),
            Event::Error { message } => result = Some(Err(message)),
        }
    }
    let status = child.wait()?;
    let err = err_thread.join().unwrap_or_default();
    match result {
        Some(Ok(r)) if status.success() => Ok(r),
        Some(Err(m)) => bail!("{m}"),
        _ => bail!("reims-util failed ({status}): {}", err.trim()),
    }
}

/// Whether a run of reims-util goes on trying with no network. It tries a failed request ten times
/// more, for three and a half minutes where each fails at once, which suits a server that is down
/// or a connection that comes back; a start that only wanted a new OpenCore image would stand as
/// long on a computer that is offline, at each start until it is online again. So with no network at
/// all, the first failure is the last, with no wait, unless bytes have arrived in this run: a long
/// download then waits for its network as before.
#[derive(Default)]
struct Offline {
    /// Where this step's download began, which is not 0 for one that goes on from an earlier run.
    began: Option<u64>,
    arrived: bool,
}

impl Offline {
    fn step(&mut self) {
        self.began = None;
    }

    fn progress(&mut self, done: u64) {
        self.arrived |= done > *self.began.get_or_insert(done);
    }

    /// Whether `note` is the failure to stop at. reims-util notes each one it tries again after
    /// as `<why>: trying again in 2 s`.
    fn gives_up(&self, note: &str, no_network: &dyn Fn() -> bool) -> bool {
        note.contains(": trying again in ") && !self.arrived && no_network()
    }
}

/// "Downloading OpenCore 1.0.8" as reims-ctl's steps read: "downloading OpenCore 1.0.8". A step
/// that starts with a name, "OVMF …", stays as it is.
fn lower_first(s: &str) -> String {
    let mut c = s.chars();
    match (c.next(), c.next()) {
        (Some(a), Some(b)) if a.is_uppercase() && b.is_lowercase() => {
            a.to_lowercase().chain(s[a.len_utf8()..].chars()).collect()
        }
        _ => s.to_string(),
    }
}

/// On Linux, has the child `cmd` starts end when the reims-ctl thread that started it does, which
/// waits for it, so with reims-ctl, however reims-ctl ends: reims-util's download stops where it
/// is when the interface quits, and the next one continues it; qemu-img's copy of a disk
/// ([`crate::create::convert_told`]) stops when reims-ctl is killed, so no qemu-img left running
/// holds the disk's lock. Elsewhere nothing: macOS has no parent-death signal, and on Windows
/// a child outlives reims-ctl.
pub(crate) fn end_with_parent(cmd: &mut Command) {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::process::CommandExt;
        let parent = std::process::id() as libc::pid_t;
        // SAFETY: prctl, getppid and _exit are async-signal-safe, as pre_exec requires.
        unsafe {
            cmd.pre_exec(move || {
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                // The parent ended before the signal was asked for.
                if libc::getppid() != parent {
                    libc::_exit(1);
                }
                Ok(())
            });
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = cmd;
}

/// On Windows, gives reims-util the cache root reims-ctl's own cache is in, in the user's profile
/// ([`crate::paths::cache_dir`]): reims-util keeps its downloads under `XDG_CACHE_HOME`, else
/// under `HOME`'s `.cache`, and stops with "HOME is not set" where neither is, as in a
/// PowerShell window; an MSYS2 or Git shell's `HOME` is not the profile.
fn cache_where_reims_ctl_does(cmd: &mut Command) {
    #[cfg(windows)]
    if let Some(root) = crate::paths::cache_dir().parent() {
        cmd.env("XDG_CACHE_HOME", root);
    }
    #[cfg(not(windows))]
    let _ = cmd;
}

/// The installers directory's lock, held while it lives: two VMs made from the same macOS at
/// once share one download, rather than both writing its file. The lock goes with reims-ctl, and
/// reims-util does not inherit it; on Linux reims-util ends with reims-ctl ([`end_with_parent`]),
/// and elsewhere one may still write the file after a reims-ctl that was killed.
struct Lock {
    _file: std::fs::File,
}

#[expect(clippy::disallowed_methods, reason = "told, and a download takes long")]
fn lock(dir: &Path, progress: &mut dyn FnMut(&str)) -> Result<Lock> {
    let path = dir.join(".lock");
    let f = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&path)
        .with_context(|| format!("open {}", path.display()))?;
    if f.try_lock().is_err() {
        progress("waiting for another download of a macOS installer to end");
        if let Err(e) = f.lock() {
            bail!("lock {}: {e}", path.display());
        }
    }
    Ok(Lock { _file: f })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// On Linux a child started with [`end_with_parent`] ends when the thread that started it
    /// does, as it does when reims-ctl is killed: a qemu-img copying a disk then stops rather
    /// than hold the disk's lock.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_child_ends_with_the_thread_that_started_it() {
        use std::os::unix::process::ExitStatusExt;
        use std::time::{Duration, Instant};
        let mut child = std::thread::spawn(|| {
            let mut cmd = Command::new("sleep");
            cmd.arg("60");
            end_with_parent(&mut cmd);
            cmd.spawn().unwrap()
        })
        .join()
        .unwrap();
        let end = Instant::now() + Duration::from_secs(10);
        let status = loop {
            if let Some(s) = child.try_wait().unwrap() {
                break Some(s);
            }
            if Instant::now() >= end {
                break None;
            }
            std::thread::sleep(Duration::from_millis(50));
        };
        if status.is_none() {
            let _ = child.kill();
            let _ = child.wait();
        }
        assert_eq!(status.and_then(|s| s.signal()), Some(libc::SIGTERM));
    }

    /// On Windows reims-util caches where reims-ctl does, in the user's profile, whatever `HOME`
    /// a shell set or left unset; elsewhere its environment is the user's.
    #[test]
    fn reims_util_caches_where_reims_ctl_does() {
        let mut cmd = Command::new("reims-util");
        cache_where_reims_ctl_does(&mut cmd);
        let set: Vec<_> = cmd
            .get_envs()
            .filter(|(k, _)| *k == "XDG_CACHE_HOME")
            .map(|(_, v)| v.map(PathBuf::from))
            .collect();
        if cfg!(windows) {
            let root = crate::paths::cache_dir().parent().unwrap().to_path_buf();
            assert_eq!(set, [Some(root)]);
        } else {
            assert!(set.is_empty(), "{set:?}");
        }
    }

    /// cargo's record of what it installed, beside `bin/`, gives the commit of a reims-util
    /// installed from its repository; one at another commit than [`REV`] is stale, and one from
    /// a path, or with no record, is not judged.
    #[test]
    fn a_reims_util_from_another_commit_is_stale() {
        let env = crate::testenv::Env::new("util-stale");
        let root = env.root.join("cargo");
        std::fs::create_dir_all(root.join("bin")).unwrap();
        let bin = root.join("bin/reims-util");
        std::fs::write(&bin, "").unwrap();
        let record = |source: &str| {
            let key = format!("reims-util 0.1.0 ({source})");
            let json = serde_json::json!({"installs": {
                "reims-ctl 0.1.0 (path+file:///src/reims-ctl)": {"bins": ["reims-ctl"]},
                key: {"bins": ["reims-util"]},
            }});
            std::fs::write(root.join(".crates2.json"), json.to_string()).unwrap();
        };
        assert_eq!(installed_commit(&bin), None);
        assert_eq!(stale(&bin), None);
        let old = "fe9bfe1a622ae1be8d254effa74b5354bd098e43";
        record(&format!("git+{REPO}?rev={old}#{old}"));
        assert_eq!(installed_commit(&bin).as_deref(), Some(old));
        let note = stale(&bin).expect("stale");
        assert!(
            note.contains("fe9bfe1") && note.contains(&REV[..7]),
            "{note}"
        );
        record(&format!("git+{REPO}?rev={REV}#{REV}"));
        assert_eq!(stale(&bin), None);
        record("path+file:///src/reims-util");
        assert_eq!(installed_commit(&bin), None);
        assert_eq!(stale(&bin), None);
    }

    /// A failed renewal's warning ends in `reims-ctl update-opencore NAME`; where the reims-util
    /// reims-ctl runs is stale, it names first what installs the one reims-ctl pins, since
    /// update-opencore runs the same reims-util.
    #[test]
    fn a_failed_renewal_names_a_stale_reims_util_s_fix_first() {
        assert_eq!(before_update_opencore(None), "");
        let note = "/u/bin/reims-util is reims-util's commit 7867384, not 0c13352, the one this \
                    reims-ctl runs: run scripts/install-ctl.sh in your reims-vgpu checkout, which \
                    installs it";
        let first = before_update_opencore(Some(note));
        assert!(first.starts_with(note), "{first}");
        assert!(first.ends_with("; then "), "{first}");
    }

    #[test]
    fn old_macos_gets_a_model_that_runs_it() {
        assert_eq!(model_for("10.13"), Some("iMacPro1,1"));
        assert_eq!(model_for("10.14"), Some("iMacPro1,1"));
        assert_eq!(model_for("10.15"), None);
        assert_eq!(model_for("26"), None);
        assert_eq!(model_for("26.6.2"), None);
        assert_eq!(model_for(""), None);
    }

    /// The iMac20,1's RAM has no ECC and the iMacPro1,1's has; another model's is unknown.
    #[test]
    fn a_macs_memory_has_ecc_as_its_ram_does() {
        assert_eq!(model_memory_error_correction("iMac20,1"), Some(3));
        assert_eq!(model_memory_error_correction("iMacPro1,1"), Some(6));
        assert_eq!(model_memory_error_correction("MacPro7,1"), None);
    }

    /// The iMac20,1 has four SO-DIMM slots; another model's slots are unknown.
    #[test]
    fn a_macs_memory_has_the_slots_the_mac_has() {
        assert_eq!(model_memory_slots("iMac20,1"), Some(4));
        assert_eq!(model_memory_slots("iMacPro1,1"), None);
        assert_eq!(model_memory_slots("MacPro7,1"), None);
    }

    /// Each model an image reims-util makes presents is named with the macOS releases it runs,
    /// those model_for's choice rests on, and another model as one whose releases are unknown.
    #[test]
    fn a_mac_is_named_with_the_macos_it_runs() {
        assert_eq!(
            mac_named("iMac20,1"),
            "an iMac20,1, which runs macOS 10.15.6 to 26"
        );
        assert_eq!(
            mac_named("iMacPro1,1"),
            "an iMacPro1,1, which runs macOS 10.13 to 15"
        );
        assert_eq!(
            mac_named("MacPro7,1"),
            "a MacPro7,1, whose macOS releases reims-ctl does not know"
        );
    }

    #[test]
    fn versions_read_reims_utils_list() {
        let list: Vec<Version> = serde_json::from_str(
            r#"[{"name":"macOS Tahoe 26","slug":"tahoe","board_id":"Mac-CFF7D910A743CAAF"},
                {"name":"macOS High Sierra 10.13","slug":"high-sierra","board_id":"Mac-7BA5B2D9E42DDD94"}]"#,
        )
        .unwrap();
        assert_eq!(list[0].slug, "tahoe");
        assert_eq!(list[0].number(), "26");
        assert_eq!(list[0].short_name(), "Tahoe");
        assert_eq!(list[1].number(), "10.13");
        assert_eq!(list[1].short_name(), "High Sierra");
    }

    /// reims-ctl downloads macOS 11 and later: of reims-util's list, which runs from 26 down to
    /// 10.13, it keeps 11 and later, newest first, and refuses the rest by their number.
    #[test]
    fn only_macos_11_and_later_is_downloaded() {
        let v = |name: &str, slug: &str| Version {
            name: name.into(),
            slug: slug.into(),
        };
        let list = vec![
            v("macOS Tahoe 26", "tahoe"),
            v("macOS Big Sur 11", "big-sur"),
            v("macOS Catalina 10.15", "catalina"),
            v("macOS High Sierra 10.13", "high-sierra"),
        ];
        let kept: Vec<_> = downloadable(list).into_iter().map(|v| v.slug).collect();
        assert_eq!(kept, ["tahoe", "big-sur"]);
        for (version, downloaded) in [
            ("26", true),
            ("26.6.2", true),
            ("11", true),
            ("11.7.11", true),
            ("10.15", false),
            ("10.15.7", false),
            ("10.13", false),
        ] {
            assert_eq!(downloads(version), downloaded, "{version}");
        }
        assert_eq!(
            not_downloaded("10.15"),
            "reims-ctl downloads macOS 11 and later, not macOS 10.15"
        );
    }

    /// Each kext of the set is added in its order, by its bundle's path and its bounds; a path
    /// reims-util would read past is refused.
    #[test]
    fn kexts_are_added_in_the_sets_order_with_their_bounds() {
        static SET: &[Kext] = &[
            Kext {
                bundle: "A.kext",
                executable: None,
                min_kernel: Some("25.4.0"),
                max_kernel: Some("25.99.99"),
                files: &[],
            },
            Kext {
                bundle: "B.kext",
                executable: None,
                min_kernel: None,
                max_kernel: Some("25.99.99"),
                files: &[],
            },
            Kext {
                bundle: "C.kext",
                executable: None,
                min_kernel: Some("25.4.0"),
                max_kernel: None,
                files: &[],
            },
            Kext {
                bundle: "D.kext",
                executable: None,
                min_kernel: None,
                max_kernel: None,
                files: &[],
            },
        ];
        let at: Vec<PathBuf> = ["A", "B", "C", "D"]
            .iter()
            .map(|n| PathBuf::from(format!("/d/kexts-1/{n}.kext")))
            .collect();
        assert_eq!(
            add_kexts(&SET.iter().collect::<Vec<_>>(), &at).unwrap(),
            [
                "--add-kext",
                "/d/kexts-1/A.kext,25.4.0,25.99.99",
                "--add-kext",
                "/d/kexts-1/B.kext,0.0.0,25.99.99",
                "--add-kext",
                "/d/kexts-1/C.kext,25.4.0",
                "--add-kext",
                "/d/kexts-1/D.kext",
            ]
        );
        let comma = vec![PathBuf::from("/d,e/A.kext")];
        assert!(add_kexts(&[&SET[0]], &comma).is_err());
        assert!(
            [WifiDrivers::None, WifiDrivers::WithAwdl]
                .into_iter()
                .all(|d| kext_args(Graphics::VmwareSvga, d).unwrap().is_empty())
        );
    }

    #[test]
    fn steps_read_as_reims_ctls() {
        assert_eq!(
            lower_first("Downloading OpenCore 1.0.8"),
            "downloading OpenCore 1.0.8"
        );
        assert_eq!(lower_first("OVMF's code"), "OVMF's code");
        assert_eq!(size(6_200_000), "7 MB");
        assert_eq!(size(1_100_000_000), "1.1 GB");
    }

    /// The installer's language reaches reims-util as `--prev-lang` where one is set; where none
    /// is, the argument is not passed, and the installer asks which language to use.
    #[test]
    fn the_installers_language_is_passed_where_set() {
        let id = Identity {
            model: "iMac20,1".into(),
            serial: "C02D40VEPN5T".into(),
            mlb: "C02029100GU0000JA".into(),
            uuid: "4A2B8C1D-0E3F-4A5B-8C6D-7E8F9A0B1C2D".into(),
            rom: "525400010203".into(),
        };
        assert_eq!(
            identity_args(&id, "zh-Hans:252"),
            [
                "--model",
                "iMac20,1",
                "--serial",
                "C02D40VEPN5T",
                "--mlb",
                "C02029100GU0000JA",
                "--uuid",
                "4A2B8C1D-0E3F-4A5B-8C6D-7E8F9A0B1C2D",
                "--rom",
                "525400010203",
                "--prev-lang",
                "zh-Hans:252",
            ]
        );
        assert_eq!(identity_args(&id, "").len(), 10);
        assert!(!identity_args(&id, " ").iter().any(|a| a == "--prev-lang"));
        assert_eq!(
            opencore_args("52:54:00:12:34:56", None, &[], "en-US:0"),
            ["--rom", "52:54:00:12:34:56", "--prev-lang", "en-US:0"]
        );
        let none = opencore_args("52:54:00:12:34:56", Some("26"), &[], "");
        assert!(!none.contains(&"--prev-lang".to_string()), "{none:?}");
    }

    /// A made image passes the language to reims-util where one is set, and passes none where
    /// none is.
    #[test]
    fn a_made_image_passes_the_installers_language() {
        let env = crate::testenv::Env::new("util-prev-lang");
        let log = env.root.join("args");
        let bin = crate::testenv::program(
            &env.root.join("reims-util"),
            &format!(
                "#!/bin/sh\nprintf '%s\\n' \"$@\" > {}\necho '{{\"event\":\"done\",\"result\":{{}}}}'\n",
                crate::testenv::sh(&log)
            ),
        );
        env.set("REIMS_CTL_UTIL", &bin);
        let image = env.root.join("opencore.qcow2");
        opencore(
            &image,
            "52:54:00:12:34:56",
            None,
            &[],
            "en-US:0",
            &mut |_| {},
        )
        .unwrap();
        let said = std::fs::read_to_string(&log).unwrap();
        assert_eq!(
            said.lines().collect::<Vec<_>>(),
            [
                "--json",
                "opencore",
                "-o",
                image.to_str().unwrap(),
                "--rom",
                "52:54:00:12:34:56",
                "--prev-lang",
                "en-US:0",
            ]
        );
        opencore(&image, "52:54:00:12:34:56", None, &[], "", &mut |_| {}).unwrap();
        let said = std::fs::read_to_string(&log).unwrap();
        assert!(!said.lines().any(|a| a == "--prev-lang"), "{said}");
    }

    /// A stand-in for reims-util that prints `lines` and exits with `code`.
    fn fake(dir: &Path, lines: &str, code: i32) -> PathBuf {
        crate::testenv::program(
            &dir.join("reims-util"),
            &format!("#!/bin/sh\ncat <<'EOF'\n{lines}\nEOF\necho oops >&2\nexit {code}\n"),
        )
    }

    #[test]
    fn run_passes_steps_and_percents_a_second_apart_and_returns_the_result() {
        let d = std::env::temp_dir().join(format!("reims-ctl-util-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let lines = r#"{"event":"step","message":"Downloading the macOS Tahoe 26 recovery image"}
{"event":"progress","done":0,"total":2000000000}
{"event":"progress","done":10000000,"total":2000000000}
{"event":"progress","done":20000000,"total":2000000000}
{"event":"progress","done":40000000,"total":2000000000}
{"event":"progress","done":2000000000,"total":2000000000}
{"event":"step","message":"Downloading OpenCore 1.0.8"}
{"event":"progress","done":0,"total":null}
{"event":"progress","done":11000000,"total":11000000}
{"event":"note","message":"Wrote it"}
not json
{"event":"done","result":{"title":"macOS Tahoe 26","image":"/x.dmg"}}"#;
        let bin = fake(&d, lines, 0);
        let env = crate::testenv::Env::new("util-run");
        env.set("REIMS_CTL_UTIL", &bin);
        let mut seen = Vec::new();
        let r = run(&["online-installer".as_ref()], &mut |s| {
            seen.push(s.to_string())
        })
        .unwrap();
        assert_eq!(r["image"], "/x.dmg");
        assert_eq!(
            seen,
            [
                "downloading the macOS Tahoe 26 recovery image",
                "downloading the macOS Tahoe 26 recovery image: 0% of 2.0 GB",
                "downloading the macOS Tahoe 26 recovery image: 100% of 2.0 GB",
                "downloading OpenCore 1.0.8",
                "downloading OpenCore 1.0.8: 100% of 11 MB",
                "Wrote it",
            ]
        );
        // Its error event is the error; without one, its stderr.
        fake(
            &d,
            r#"{"event":"error","message":"no online installer for \"x\""}"#,
            1,
        );
        let e = run(&[], &mut |_| {}).unwrap_err();
        assert_eq!(format!("{e:#}"), "no online installer for \"x\"");
        fake(&d, "", 1);
        let e = format!("{:#}", run(&[], &mut |_| {}).unwrap_err());
        assert!(e.ends_with(": oops"), "{e}");
        drop(env);
        std::fs::remove_dir_all(&d).unwrap();
    }

    thread_local! {
        /// Whether [`run`] finds the computer without a network on this thread.
        pub(crate) static OFFLINE_HERE: std::cell::Cell<Option<bool>> =
            const { std::cell::Cell::new(None) };
    }

    /// With no network, a run of reims-util ends at its first failure, waiting for nothing, and
    /// says why, and reims-util with it. With a network, or once bytes have arrived, it tries on.
    #[test]
    fn a_download_with_no_network_gives_up_at_its_first_failure() {
        let env = crate::testenv::Env::new("util-offline");
        let failed = "io: Network is unreachable (os error 101): trying again in";
        let script = |events: &str, then: &str| {
            crate::testenv::program(
                &env.root.join("reims-util"),
                &format!("#!/bin/sh\ncat <<'EOF'\n{events}\nEOF\n{then}\n"),
            )
        };
        let step = r#"{"event":"step","message":"Downloading OpenCore 1.0.8"}"#;
        let note = |s: u32| format!(r#"{{"event":"note","message":"{failed} {s} s"}}"#);
        let at = |done: u64| format!(r#"{{"event":"progress","done":{done},"total":100}}"#);
        let done = r#"{"event":"done","result":{}}"#;
        let ran = |offline: bool| {
            let mut seen = Vec::new();
            let r = run_on(&[], &mut |s| seen.push(s.to_string()), &|| offline);
            let r = r.map(|_| ()).map_err(|e| format!("{e:#}"));
            (r, seen.iter().filter(|s| s.contains(failed)).count())
        };

        // One that goes on from an earlier run's 40 bytes: none arrived in this one.
        let began = [step.to_string(), at(40), note(2)].join("\n");
        let bin = script(&began, "exec sleep 120");
        env.set("REIMS_CTL_UTIL", &bin);
        let started = std::time::Instant::now();
        let why = "downloading OpenCore 1.0.8: this computer has no network connection";
        assert_eq!(ran(true), (Err(why.to_string()), 0));
        assert!(started.elapsed() < std::time::Duration::from_secs(60));

        script(&format!("{began}\n{done}"), "");
        assert_eq!(ran(false), (Ok(()), 1));
        let arrived = [step, &at(40), &at(60), &note(2), &note(4), done].join("\n");
        script(&arrived, "");
        assert_eq!(ran(true), (Ok(()), 2));
    }
}
