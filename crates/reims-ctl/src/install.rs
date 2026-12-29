//! What scripts/install-ctl.sh installed: the QEMU builds live in the data directory's
//! `qemu/<build>`, each a whole install prefix (QEMU finds its data files relative to its
//! binary), with `qemu/current` linking the newest, and `install.toml` beside them names the
//! repository the install built from, its commit and the QEMU build. An update installs a new
//! build beside the others and moves the link, so a running VM's binary is never written.
//!
//! The record is where the install's files are: an install into another data directory (an
//! `XDG_DATA_HOME` of its own, as a scratch install has) records itself there, and leaves the
//! user's record as it was. A reims-ctl before 2026-11-18 kept the record in the config
//! directory, which such an install overwrote while its QEMU went elsewhere. A record there is
//! still read where the data directory has none, and an install's record replaces it where it
//! named a QEMU build of the same data directory ([`Install::save`]).
//!
//! `REIMS_CTL_QEMU` names a QEMU binary to use instead (a build tree's, such as `make qemu`'s
//! `build/qemu/qemu-system-x86_64`); `qemu-img` is taken from beside it. A reims-ctl unpacked from
//! a release archive (`.github/workflows/release.yml`), whose `bin/` is beside the archive's
//! `qemu/`, runs that QEMU ([`packed_qemu`]); an install's reims-ctl, in cargo's bin, has none
//! beside it. An update of such an archive puts the new QEMU there as `qemu-<version>/`, beside the
//! one that running VMs run on, and each reims-ctl runs its own version's first (release.rs).
//!
//! An operating system's package that installs that tree, as Reims OS's does, adds
//! `packaged.toml` to its root, naming the command that updates the system's packages: such a
//! reims-ctl builds no update of its own, and `update` names that command ([`packaged`]), or runs
//! the system's program that follows the releases, where the file names one.

use crate::ask::ask;
use crate::host::Profile;
use crate::paths;
use crate::update::Source;
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

/// The script that installs reims-ctl and its QEMU, by its path in the checkout, for the messages
/// that send the user there: on Windows scripts\install.ps1, which runs scripts/install-ctl.sh in
/// MSYS2's CLANG64 shell.
pub const INSTALL_SCRIPT: &str = if cfg!(windows) {
    r"scripts\install.ps1"
} else {
    "scripts/install-ctl.sh"
};

/// What a message tells the user to do where something the install sets up is missing, as a program
/// beside reims-ctl, in the way this reims-ctl was installed. Not `reims-ctl update`, which does
/// nothing where the install is already the latest.
pub fn run_install_again() -> String {
    install_again(&source())
}

/// [`run_install_again`] where `tool`, which a build from a checkout did without, kept a part out
/// of this reims-ctl. A release's build has it, so only a checkout's user is told to install it.
pub fn install_again_with(tool: &str) -> String {
    let source = source();
    let again = install_again(&source);
    match source {
        Source::Checkout => format!("install {tool}, then {again}"),
        _ => again,
    }
}

/// How this reims-ctl was installed; from a checkout where that can't be read.
pub fn source() -> Source {
    Source::here().unwrap_or(Source::Checkout)
}

/// What mends an install of `source`.
pub(crate) fn install_again(source: &Source) -> String {
    match source {
        Source::Checkout => format!("run {INSTALL_SCRIPT} in your reims-vgpu checkout"),
        Source::Archive(tree) => format!(
            "replace {} with a new copy of its archive ({})",
            paths::tilde(&tree.root),
            crate::release::RELEASES
        ),
        Source::System(..) | Source::Package(_) => {
            "reinstall this system's reims-vgpu package".into()
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Install {
    /// The reims-vgpu checkout the install built from, which `update` pulls.
    pub repo: PathBuf,
    /// Its commit at the install.
    #[serde(default)]
    pub commit: String,
    /// The QEMU build installed (a directory under the data directory's `qemu`).
    #[serde(default)]
    pub qemu: PathBuf,
    #[serde(default)]
    pub installed_at: String,
    /// The bash that runs the install script on Windows, MSYS2's (`os::install_script`); empty
    /// elsewhere, where `bash` is on PATH.
    #[serde(default, skip_serializing_if = "is_empty")]
    pub shell: PathBuf,
}

fn is_empty(p: &Path) -> bool {
    p.as_os_str().is_empty()
}

impl Install {
    /// The data directory's record, else, where it has none, an earlier reims-ctl's in the config
    /// directory; `None` where neither is there. An error where one is there that this build
    /// can't read, or can't read as the record: taken for none, the data directory's would give
    /// the config directory's, an earlier install's, in its place, or no install at all.
    pub fn load() -> Result<Option<Install>> {
        for file in [paths::install_file(), paths::config_install_file()] {
            match std::fs::read_to_string(&file) {
                Ok(text) => {
                    let read = toml::from_str(&text).map(Some);
                    return read.with_context(|| format!("parse {}", file.display()));
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(e).with_context(|| format!("read {}", file.display())),
            }
        }
        Ok(None)
    }

    /// Writes the record into the data directory, over its file as it is, keeping what another
    /// build of reims-ctl wrote there in its place and form ([`crate::record::text_over`]), and
    /// refused, with the file left as it is, where this build can't read it or keep what it holds
    /// ([`crate::record::Refused`]). The text goes into a file beside it, renamed over it, so a
    /// write cut short leaves the record whole. Then it removes an earlier reims-ctl's record in
    /// the config directory where that one named a QEMU build of this data directory: the same
    /// install's, which this replaces. One of another data directory's install stays.
    pub fn save(&self) -> Result<()> {
        let file = paths::install_file();
        std::fs::create_dir_all(file.parent().unwrap())?;
        crate::record::save(self, &file, &[])?;
        let old = paths::config_install_file();
        if let Ok(text) = std::fs::read_to_string(&old)
            && let Ok(i) = toml::from_str::<Install>(&text)
            && i.qemu.starts_with(paths::qemu_root())
        {
            let _ = std::fs::remove_file(&old);
        }
        Ok(())
    }

    /// Saves the record of an install whose last steps `then` runs (the arm64 VMs' firmware's
    /// download, reims-util's install), naming its commit only once they are done: first without
    /// it, so that where a step fails `update` finds no installed commit to call current
    /// (`update::current`) and runs the install script again, which retries the step, where a
    /// record naming the commit would have it answer "up to date" over the reims-util the failed
    /// step left. Then with it.
    pub fn save_around(mut self, then: impl FnOnce() -> Result<()>) -> Result<()> {
        let commit = std::mem::take(&mut self.commit);
        self.save()?;
        then()?;
        self.commit = commit;
        self.save()
    }
}

/// How many QEMU builds [`take_qemu`] keeps, the newest.
const BUILDS_KEPT: usize = 3;

/// Has reims-ctl run the QEMU build at `qemu`, just installed among the others: `current` beside
/// it is made to lead there, and the older builds go but the [`BUILDS_KEPT`] newest and those a
/// process runs. One it runs already, as an install that kept its QEMU names, changes nothing.
///
/// The install does this once its reims-ctl is in place, whose macOS drivers and option ROM match
/// this QEMU: a VM started while that one compiled, for minutes, or after its build failed, runs
/// the QEMU of the reims-ctl that starts it.
pub fn take_qemu(qemu: &Path) -> Result<()> {
    let (Some(root), Some(build)) = (qemu.parent(), qemu.file_name()) else {
        bail!("{} is no QEMU build", qemu.display());
    };
    let current = root.join("current");
    if paths::real(&current) == paths::real(qemu) {
        return Ok(());
    }
    crate::os::link_dir(qemu, &current)
        .with_context(|| format!("link {} to {}", paths::tilde(&current), paths::tilde(qemu)))?;
    // Each is named for when it was built, so the names sort by age.
    let mut builds: Vec<_> = (std::fs::read_dir(root)?.flatten())
        .map(|e| e.file_name())
        .filter(|n| n.as_encoded_bytes().first().is_some_and(u8::is_ascii_digit))
        .collect();
    builds.sort();
    builds.reverse();
    for old in builds.iter().skip(BUILDS_KEPT).filter(|n| *n != build) {
        let old = root.join(old);
        if !crate::release::archive::in_use(&old) {
            // One that stays is asked of again at the next install.
            let _ = std::fs::remove_dir_all(old);
        }
    }
    Ok(())
}

/// The QEMU binary for `profile`: `REIMS_CTL_QEMU`'s, else the release archive's this reims-ctl
/// was unpacked from ([`packed_qemu`]), else the install's.
pub fn qemu_binary(profile: Profile) -> Result<PathBuf> {
    if let Some(p) = std::env::var_os("REIMS_CTL_QEMU") {
        return Ok(paths::native(PathBuf::from(p)));
    }
    if let Some(p) = packed_qemu_here(profile) {
        return Ok(p);
    }
    let bin = paths::qemu_root()
        .join("current")
        .join("bin")
        .join(profile.qemu_binary());
    if !bin.exists() {
        bail!(
            "QEMU is not installed ({} is missing): {}, or set REIMS_CTL_QEMU to a qemu-system \
             binary",
            bin.display(),
            run_install_again()
        );
    }
    Ok(bin)
}

/// `binary` in the release archive the reims-ctl at `exe` was unpacked from: in `qemu-<version>/bin`
/// of this reims-ctl's version, where an update put it, else in `qemu/bin`, beside the archive's
/// `bin/reims-ctl`, where it is there.
pub fn packed_qemu(exe: &Path, binary: &str) -> Option<PathBuf> {
    let root = exe.parent()?.parent()?;
    let own = crate::release::archive::qemu_name(crate::release::VERSION);
    ([own.as_str(), "qemu"].iter())
        .map(|d| root.join(d).join("bin").join(binary))
        .find(|p| p.is_file())
}

/// [`packed_qemu`] of the running reims-ctl, for `profile`.
fn packed_qemu_here(profile: Profile) -> Option<PathBuf> {
    packed_qemu(&this_exe()?, profile.qemu_binary())
}

/// The running reims-ctl's file, as it is: macOS names a link it was run by, which is not beside
/// what the file is.
pub fn this_exe() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    #[cfg(unix)]
    let exe = exe.canonicalize().unwrap_or(exe);
    Some(exe)
}

/// The file an operating system's package adds at the root of the tree it installs, the release
/// archive's (`bin/reims-ctl` beside `qemu/`), where that system's updates replace reims-ctl and
/// its QEMU.
pub const PACKAGED_FILE: &str = "packaged.toml";

/// What [`PACKAGED_FILE`] holds, and nothing else, which it refuses.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Packaged {
    /// The command that updates the system's packages, reims-ctl's among them, as a person runs
    /// it: `sudo pacman -Syu`.
    pub update: String,
    /// The system's program that has its packages follow reims-vgpu's releases, where it has one
    /// (release/system.rs): `update` runs it.
    #[serde(default)]
    pub channels: Option<PathBuf>,
}

impl Packaged {
    /// What `update` says in place of an update.
    pub fn note(&self) -> String {
        format!(
            "reims-ctl and its QEMU are packages of this system: run {} to update them",
            self.update
        )
    }
}

/// The [`PACKAGED_FILE`] of the tree the reims-ctl at `exe` runs from, beside its `bin/`; None
/// where there is none. An error where it is there and can't be read as one: an update of the
/// reims-ctl's own would then replace a system's package.
pub fn packaged(exe: &Path) -> Result<Option<Packaged>> {
    let Some(root) = exe.parent().and_then(Path::parent) else {
        return Ok(None);
    };
    let file = root.join(PACKAGED_FILE);
    match std::fs::read_to_string(&file) {
        Ok(text) => toml::from_str(&text)
            .map(Some)
            .with_context(|| format!("parse {}", file.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e).with_context(|| format!("read {}", file.display())),
    }
}

/// The QEMU binary for `profile`, or where it would be, for printing a command.
pub fn qemu_binary_or_default(profile: Profile) -> PathBuf {
    qemu_binary(profile).unwrap_or_else(|_| {
        paths::qemu_root()
            .join("current")
            .join("bin")
            .join(profile.qemu_binary())
    })
}

/// `qemu-img`, beside the QEMU binary.
pub fn qemu_img(profile: Profile) -> Result<PathBuf> {
    let bin = qemu_binary(profile)?;
    let img = bin.with_file_name(if cfg!(windows) {
        "qemu-img.exe"
    } else {
        "qemu-img"
    });
    if !img.exists() {
        bail!("{} is missing: {}", img.display(), run_install_again());
    }
    Ok(img)
}

/// What `qemu ARGS` printed on its standard output and whether it ended well; None where QEMU does
/// not run, or does not answer ([`ask`]). A process asks each QEMU a question once: an answer is
/// kept by the binary's path and modification time, which an update, or a build over it, changes,
/// and by `args`.
fn asked(qemu: &Path, args: &[&str]) -> Option<(bool, String)> {
    type Question = (PathBuf, Option<std::time::SystemTime>, Vec<String>);
    type Answers = HashMap<Question, Option<(bool, String)>>;
    static ASKED: OnceLock<Mutex<Answers>> = OnceLock::new();
    let answers = ASKED.get_or_init(Default::default);
    let built = std::fs::metadata(qemu).and_then(|m| m.modified()).ok();
    let args: Vec<String> = args.iter().map(|a| a.to_string()).collect();
    let question = (qemu.to_path_buf(), built, args);
    if let Some(answer) = answers.lock().unwrap().get(&question) {
        return answer.clone();
    }
    let answer = ask(std::process::Command::new(qemu).args(&question.2));
    let answer = answer.ok().map(|o| {
        let text = String::from_utf8_lossy(&o.stdout).into_owned();
        (o.status.success(), text)
    });
    answers.lock().unwrap().insert(question, answer.clone());
    answer
}

/// The audio backends `qemu` was built with (`-audiodev help`).
pub fn audio_backends(qemu: &Path) -> Vec<String> {
    backends(qemu, "-audiodev")
}

/// The display backends `qemu` was built with (`-display help`).
pub fn display_backends(qemu: &Path) -> Vec<String> {
    backends(qemu, "-display")
}

/// What `qemu <option> help` lists, a name to a line.
fn backends(qemu: &Path, option: &str) -> Vec<String> {
    let (_, text) = asked(qemu, &[option, "help"]).unwrap_or_default();
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.contains(' ') && !l.ends_with(':'))
        .map(String::from)
        .collect()
}

/// Whether `qemu` was built with the device `name` (`-device NAME,help` lists its properties,
/// and fails for a device it does not have); None where it does not run, as where a library it
/// loads isn't there.
pub fn has_device(qemu: &Path, name: &str) -> Option<bool> {
    let (has, _) = asked(qemu, &["-device", &format!("{name},help")])?;
    (has || asked(qemu, &["--version"])?.0).then_some(has)
}

/// Whether `qemu` has the device `typename` with the property `name`; None where QEMU does not run
/// or has no such device.
pub fn device_has_property(qemu: &Path, typename: &str, name: &str) -> Option<bool> {
    help_lists(qemu, "-device", typename, name)
}

/// Whether `qemu`'s device `typename` names `word` in what `-device TYPE,help` says of its property
/// `name`, as its Wi-Fi card names the radios it takes; None where QEMU does not run.
pub fn device_property_says(qemu: &Path, typename: &str, name: &str, word: &str) -> Option<bool> {
    let (_, text) = asked(qemu, &["-device", &format!("{typename},help")])?;
    Some(property_says(&text, name, word))
}

/// Whether `-device TYPE,help`'s output names `word` on the line of the property `name`, whose
/// description QEMU prints after its type.
fn property_says(out: &str, name: &str, word: &str) -> bool {
    let line = out.lines().find(|l| lists_property(l, name));
    line.is_some_and(|l| l.contains(word))
}

/// Whether `qemu`'s x86-64 CPUs have the property `name`, which `-device qemu64-x86_64-cpu,help`
/// lists (every x86-64 CPU model has the same properties); None where QEMU does not run. A QEMU
/// ends at its start on a `-cpu` property it does not know.
pub fn cpu_has_property(qemu: &Path, name: &str) -> Option<bool> {
    help_lists(qemu, "-device", "qemu64-x86_64-cpu", name)
}

/// Whether `qemu`'s object type `typename` has the property `name`, which `-object TYPE,help`
/// lists: `whpx-accel`'s are the WHPX accelerator's, which `-accel whpx,NAME=VALUE` sets; None where
/// QEMU does not run or has no such type. A QEMU ends at its start on an accelerator property it
/// does not know.
///
/// A process asks once per type ([`asked`]), so a VM's start pays one more start of QEMU.
/// Measured on the Windows host (an i7-8700B, 2026-12-07): `-object whpx-accel,help` took 140 ms
/// (median of 15), and `reims-ctl command` 756 ms with `whpx-accel`'s probe against 625 ms without
/// it (medians of 11, debug builds), 131 ms more.
pub fn object_has_property(qemu: &Path, typename: &str, name: &str) -> Option<bool> {
    help_lists(qemu, "-object", typename, name)
}

/// Whether `qemu OPTION TYPE,help` lists the property `name` ([`lists_property`]): the
/// properties QEMU's `-device` and `-object` print for a type. None where QEMU does not run or ends
/// with an error.
fn help_lists(qemu: &Path, option: &str, typename: &str, name: &str) -> Option<bool> {
    let (ok, text) = asked(qemu, &[option, &format!("{typename},help")])?;
    ok.then(|| lists_property(&text, name))
}

/// Whether `-device TYPE,help` or `-object TYPE,help`'s output lists the property `name`, on a line
/// `  name=<type>`.
fn lists_property(out: &str, name: &str) -> bool {
    out.lines().any(|l| {
        l.trim_start()
            .strip_prefix(name)
            .is_some_and(|r| r.starts_with("=<"))
    })
}

/// All the `-smbios` options a start asks about ([`smbios_takes`]), as one QEMU takes them.
const SMBIOS: &[&str] = &[
    "type=17,slots=4,form_factor=13,memory_type=26",
    "type=16,error_correction=3",
];

/// Whether `qemu` takes `-smbios type=17`'s `memory_type`, the memory devices' SMBIOS Memory
/// Type, which reims-vgpu's QEMU has since vendor/qemu's `0c91b471` ([`smbios_takes`]).
pub fn smbios_takes_memory_type(qemu: &Path) -> bool {
    smbios_takes(qemu, &["type=17,memory_type=26"])
}

/// Whether `qemu` takes `-smbios type=16`'s `error_correction`, the memory array's SMBIOS Memory
/// Error Correction, which reims-vgpu's QEMU has since vendor/qemu's `d72b4ac3`
/// ([`smbios_takes`]).
pub fn smbios_takes_error_correction(qemu: &Path) -> bool {
    smbios_takes(qemu, &["type=16,error_correction=3"])
}

/// Whether `qemu` takes `-smbios type=17`'s `slots` and `form_factor`, the memory array's empty
/// slots and its devices' SMBIOS Form Factor, which reims-vgpu's QEMU has since vendor/qemu's
/// `445170b5` ([`smbios_takes`]).
pub fn smbios_takes_memory_slots(qemu: &Path) -> bool {
    smbios_takes(qemu, &["type=17,slots=4,form_factor=13"])
}

/// Whether `qemu` takes `-smbios` with each of `options`. One run asks about all a start needs
/// ([`SMBIOS`]), which every QEMU the installer builds takes; only where it refuses one is QEMU run
/// for these alone.
fn smbios_takes(qemu: &Path, options: &[&str]) -> bool {
    smbios_answers(qemu, SMBIOS) || smbios_answers(qemu, options)
}

/// Whether a run of `qemu` with `-smbios` for each of `options` ends well. A QEMU without one,
/// upstream's or one built from an older tree (`REIMS_CTL_QEMU` names any), ends at its start on
/// the option. QEMU takes its options in order, so it checks `-smbios` and exits with an error
/// before `-version` prints and exits with 0. False where QEMU does not run.
fn smbios_answers(qemu: &Path, options: &[&str]) -> bool {
    let mut args: Vec<&str> = options.iter().flat_map(|o| ["-smbios", o]).collect();
    args.push("-version");
    asked(qemu, &args).is_some_and(|(ok, _)| ok)
}

/// The audio backends that reach a host's sound server or device, in the order a VM that names
/// none takes them ([`default_audio_backend`]).
pub const HOST_SOUND: [&str; 3] = ["pipewire", "pa", "alsa"];

/// The audio backend to use where the VM names none, decided at each start from what answers on
/// `host` then ([`sound_answers`]), among `available`, the backends this QEMU was built with
/// ([`audio_backends`]): PipeWire, then PulseAudio, then ALSA ([`HOST_SOUND`]), then DirectSound
/// (Windows', which waits for a device where Windows has none: `crate::qemu::input_apart`), then
/// CoreAudio (macOS's, which only a Mac's QEMU has), then SDL; else `none`, on which the guest's
/// sound devices play and record silence. Where QEMU could not be asked (not installed yet), among
/// the backends the installer's QEMU has on this host's OS.
///
/// A choice by what QEMU was built with alone killed the start of a QEMU with PulseAudio's on a
/// host where no sound server runs: its `pa` exits at its start ("could not stat pidfile").
/// Decided at each start, never stored at create, a VM made on a desktop still starts over ssh,
/// and one made on a host with no sound gets it once a server runs there.
pub fn default_audio_backend(available: &[String], host: &crate::os::SoundHost) -> String {
    let usual: &[&str] = if cfg!(windows) {
        &["dsound"]
    } else if cfg!(target_os = "macos") {
        &["coreaudio"]
    } else {
        &HOST_SOUND
    };
    let built = |w: &str| {
        if available.is_empty() {
            usual.contains(&w)
        } else {
            available.iter().any(|a| a == w)
        }
    };
    ["pipewire", "pa", "alsa", "dsound", "coreaudio", "sdl"]
        .into_iter()
        .find(|&w| built(w) && sound_answers(w, host))
        .unwrap_or("none")
        .into()
}

/// Whether `backend` reaches the host's sound on `host` now, as QEMU's audio backends find it at
/// the audiodev's realize, where QEMU exits on a failure (vendor/qemu's audio/*.c, **read** from
/// its code):
/// - `pipewire` connects to `pipewire-0` in `XDG_RUNTIME_DIR` ("Failed to connect to PipeWire
///   instance" where that fails). It answers where that connect succeeds: a socket left by a
///   server that ended refuses it.
/// - `pa` stats `pulse/pid` there ("could not stat pidfile"), then connects to the server's
///   `pulse/native` ("could not connect to PulseAudio server"). It answers where that connect
///   succeeds and then `pulse/pid` is there: the connect comes first, so that a server systemd
///   holds the socket of is started before its pid file is looked for.
/// - `alsa` opens no device there: each voice opens ALSA's `default` as it opens, the HDA
///   codec's at QEMU's start, and a voice whose open fails is lost alone, QEMU running on. A
///   guest whose output voice is lost so gets its output buffers back from virtio-snd only when
///   it stops the stream (vendor/qemu's hw/audio/virtio-snd.c, `virtio_snd_pcm_flush`); what its
///   audio does meanwhile is not measured. So it answers only where the host has a playback
///   device this user may open (`SoundHost::may_open`), a `pcmC<card>D<device>p` node in
///   `/dev/snd`: not in an ssh or service session of a user with no `audio` group, which the
///   seat's ACL leaves out.
/// - `sdl` reaches the host's sound through one of those three, and answers where one does.
/// - Every other (`dsound`, `coreaudio`, `none`) answers. CoreAudio's opens the Mac's output
///   device as the guest's sound starts, on a queue of its own. Where the Mac has none it drops the
///   sound at its rate, so that the guest gets its buffers back, and takes one that comes later.
///
/// A server that ends between this and QEMU's own connect gives QEMU's error, as a backend the VM
/// names does.
pub fn sound_answers(backend: &str, host: &crate::os::SoundHost) -> bool {
    let at = |name: &str| host.runtime_dir.as_ref().map(|d| d.join(name));
    let answers = |name: &str| at(name).is_some_and(|p| connects(&p));
    match backend {
        "pipewire" => answers("pipewire-0"),
        "pa" => answers("pulse/native") && at("pulse/pid").is_some_and(|p| p.exists()),
        "alsa" => alsa_playback(&host.alsa_dir, host.may_open),
        "sdl" => HOST_SOUND.iter().any(|b| sound_answers(b, host)),
        _ => true,
    }
}

/// Whether a server answers on the Unix socket at `path`: a connect to it succeeds, and is closed
/// at once. A socket that systemd holds for a server it starts on demand takes it, and starts the
/// server. A server that stands still, with as many clients waiting as its socket has room for,
/// does not answer: on Linux a connect would wait for it without end.
fn connects(path: &Path) -> bool {
    crate::os::connect_within(path, std::time::Duration::from_secs(2)).is_ok()
}

/// Whether `dir`, ALSA's device nodes, holds a playback device, a `pcmC<card>D<device>p` node,
/// that `may_open` says this user may open. The nodes are listed, never opened: an open would
/// take the device.
fn alsa_playback(dir: &Path, may_open: fn(&Path) -> bool) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|e| {
        let name = e.file_name();
        let name = name.to_string_lossy();
        name.starts_with("pcmC") && name.ends_with('p') && may_open(&e.path())
    })
}

/// What the program at `p` prints of its version; an error with what it says where it fails.
pub fn says_version(p: &Path) -> Result<String> {
    let name = p.file_name().unwrap_or_default().to_string_lossy();
    let out = ask(std::process::Command::new(p).arg("--version"))
        .with_context(|| format!("run {name}"))?;
    if !out.status.success() {
        let why = String::from_utf8_lossy(&out.stderr);
        bail!("{name}: {}: {}", out.status, why.trim());
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// `qemu --version`'s first line; an error with what it says where it fails, or, where that is for
/// a library it loads, with the way on alone ([`library_note`]), which names it.
pub fn qemu_version(qemu: &Path) -> Result<String> {
    let said = says_version(qemu).map_err(|why| {
        let why = format!("{why:#}");
        match library_note(qemu, &why) {
            Some(note) => anyhow::anyhow!(note),
            None => anyhow::anyhow!(why),
        }
    })?;
    Ok(said.lines().next().unwrap_or_default().to_string())
}

/// The library that `said`, a program's last words, says isn't there: Linux's dynamic loader names
/// it so, and macOS's.
fn missing_library(said: &str) -> Option<&str> {
    let after = |words: &str| Some(said.split_once(words)?.1.trim_start());
    if let Some(rest) = after("error while loading shared libraries:") {
        return rest.split([':', '\n']).next();
    }
    after("Library not loaded:")?.split_whitespace().next()
}

/// The way on where `said`, `qemu`'s last words, says that a library it loads isn't there or lacks
/// something QEMU takes from it: for a release archive's, whose programs load the system's
/// libraries, the packages to install, or what a system older than the archive needs; and the
/// update that builds a QEMU for the libraries here where it was built here.
pub fn library_note(qemu: &Path, said: &str) -> Option<String> {
    let named = missing_library(said);
    let lacking = lacking_symbol(qemu, said);
    let short_of = named.or(lacking)?;
    // `qemu/bin` and an update's `qemu-<version>/bin` lie in the archive's root.
    let list = qemu.ancestors().nth(3).map(|r| r.join("THIRD-PARTY.txt"));
    let Some(list) = list.and_then(|l| std::fs::read_to_string(l).ok()) else {
        return Some(
            "A library that reims-vgpu's QEMU loads is gone or changed, as after an update of this \
             system. Run reims-ctl update to get a QEMU that runs here"
                .into(),
        );
    };
    if let Some(note) = older_note(&list, crate::os::glibc()) {
        return Some(note);
    }
    let Some(named) = named else {
        return Some(format!(
            "A library of this system's is older than the one this archive's QEMU was built with, and \
             lacks {short_of}. Update this system. If that doesn't help, {FROM_SOURCE}"
        ));
    };
    let mut libraries = libraries_not_found(qemu);
    if !libraries.iter().any(|l| l == named) {
        libraries.insert(0, named.to_string());
    }
    Some(packages_note("QEMU", &libraries, &list, &os_release()))
}

/// Homebrew's directory on an Apple silicon Mac.
pub(crate) const HOMEBREW: &str = "/opt/homebrew";

/// Where Homebrew comes from.
pub(crate) const HOMEBREW_PAGE: &str = "https://brew.sh";

/// The command that installs `packages` with Homebrew, whose directory is `homebrew`.
#[cfg(any(target_os = "macos", all(test, unix)))]
fn brew_install(packages: &[&str], homebrew: &Path) -> String {
    let command = format!("brew install {}", packages.join(" "));
    if homebrew.join("bin/brew").exists() {
        format!("run {command}")
    } else {
        format!("install Homebrew ({HOMEBREW_PAGE}), then run {command}")
    }
}

/// How to install the Vulkan driver and loader that a Mac's VMs run on.
#[cfg(any(target_os = "macos", all(test, unix)))]
pub fn mac_vulkan_install() -> String {
    brew_install(&["mesa", "vulkan-loader"], Path::new(HOMEBREW))
}

/// The way on where no archive's QEMU runs.
const FROM_SOURCE: &str = "build reims-vgpu here from its source: git clone \
                           https://github.com/steelbrain/reims-vgpu, then run \
                           scripts/install-ctl.sh in that folder";

/// What a system whose glibc, `here`, is older than a release archive takes is told: its other
/// libraries are older too, and its packages have other names than the archive's `list`, its
/// THIRD-PARTY.txt, which says the glibc ("- glibc 2.39 or later"). None where it is new enough, or
/// where either is not known.
fn older_note(list: &str, here: Option<(u32, u32)>) -> Option<String> {
    let needs = |l: &str| {
        let (needs, _) = l.trim().strip_prefix("- glibc ")?.split_once(' ')?;
        version(needs)
    };
    let needs = list.lines().find_map(needs)?;
    let here = here.filter(|&h| h < needs)?;
    Some(format!(
        "This system is too old for this archive, which needs glibc {}.{} or later: it has {}.{}. \
         Upgrade it, or {FROM_SOURCE}",
        needs.0, needs.1, here.0, here.1
    ))
}

/// The first two numbers of `text`, a version.
pub fn version(text: &str) -> Option<(u32, u32)> {
    let mut parts = text.trim().split('.');
    Some((parts.next()?.parse().ok()?, parts.next()?.parse().ok()?))
}

/// What `said`, `qemu`'s last words, says that a library here lacks: Linux's dynamic loader names a
/// symbol so, or a version of a library's symbols. Of QEMU itself alone: a driver or a module that
/// it loads as it runs can say the same of another program's, and QEMU go on.
fn lacking_symbol<'a>(qemu: &Path, said: &'a str) -> Option<&'a str> {
    let program = qemu.file_name()?.to_str()?;
    said.lines().find_map(|l| {
        if let Some((_, rest)) = l.split_once(": symbol lookup error: ") {
            let (object, symbol) = rest.split_once(": undefined symbol: ")?;
            let symbol = symbol.split([',', ' ']).next()?;
            return object.ends_with(program).then_some(symbol);
        }
        let (_, rest) = l.split_once(": version `")?;
        let (version, by) = rest.split_once("' not found (required by ")?;
        let by = by.trim_end_matches(')');
        by.ends_with(program).then_some(version)
    })
}

/// This system's /etc/os-release, which names its distribution; empty where it has none.
fn os_release() -> String {
    std::fs::read_to_string("/etc/os-release").unwrap_or_default()
}

/// Whether the distribution `os_release` names, an /etc/os-release, is one of `names` or like one.
fn distribution_of(os_release: &str, names: &[&str]) -> bool {
    let field = |name| crate::runtime::os_release_field(os_release, name).unwrap_or_default();
    let ids = format!("{} {}", field("ID"), field("ID_LIKE"));
    ids.split_whitespace().any(|i| names.contains(&i))
}

/// How to install a GPU's own Vulkan driver, in brackets after a space: the commands of this
/// system's distribution; empty where reims-ctl knows none, and in a test, which must not hang on
/// the machine's.
pub fn vulkan_driver_note() -> String {
    if cfg!(test) {
        return String::new();
    }
    vulkan_packages(&os_release()).unwrap_or_default()
}

/// [`vulkan_driver_note`] on the distribution `os_release` names, by its package list of
/// 2026-12-24. Each command installs the Vulkan loader too. NVIDIA's driver is the user's to
/// choose: the distributions have it under names that change with its release, or not at all.
pub fn vulkan_packages(os_release: &str) -> Option<String> {
    let of = |names: &[&str]| distribution_of(os_release, names);
    let each = |install: &str, amd: &str, intel: &str| {
        format!(" (AMD: {install} {amd}; Intel: {install} {intel}; NVIDIA: NVIDIA's own driver)")
    };
    let both = |install: &str| {
        format!(" (AMD and Intel: {install} mesa-vulkan-drivers; NVIDIA: NVIDIA's own driver)")
    };
    if of(&["fedora", "rhel"]) {
        Some(both("sudo dnf install vulkan-loader"))
    } else if of(&["suse", "opensuse"]) {
        let install = "sudo zypper install libvulkan1";
        Some(each(install, "libvulkan_radeon", "libvulkan_intel"))
    } else if of(&["debian", "ubuntu"]) {
        Some(both("sudo apt install"))
    } else if of(&["arch"]) {
        let install = "sudo pacman -S --needed vulkan-icd-loader";
        Some(each(install, "vulkan-radeon", "vulkan-intel"))
    } else {
        None
    }
}

/// Every library `program` loads that Linux's dynamic loader does not find, where the loader's own
/// error names the first alone: what `ldd` asks it.
fn libraries_not_found(program: &Path) -> Vec<String> {
    if !cfg!(target_os = "linux") {
        return Vec::new();
    }
    let out = ask(std::process::Command::new(program).env("LD_TRACE_LOADED_OBJECTS", "1"));
    let said = out.map(|o| String::from_utf8_lossy(&o.stdout).into_owned());
    not_found(&said.unwrap_or_default())
}

/// The libraries a trace of the loader's (`ldd`) lists as not found.
fn not_found(trace: &str) -> Vec<String> {
    let name = |l: &str| Some(l.trim().strip_suffix("=> not found")?.trim().to_string());
    trace.lines().filter_map(name).collect()
}

/// Arch Linux's packages of the libraries a release archive's programs load, reims-ctl's window's
/// ([`WINDOW_LIBRARIES`]) among them, by its package lists of 2026-12-24.
const ARCH_PACKAGES: [(&str, &[&str]); 20] = [
    ("dtc", &["libfdt.so.1"]),
    ("libslirp", &["libslirp.so.0"]),
    ("spice", &["libspice-server.so.1"]),
    ("libpng", &["libpng16.so.16"]),
    ("pixman", &["libpixman-1.so.0"]),
    ("libepoxy", &["libepoxy.so.0"]),
    ("mesa", &["libgbm.so.1"]),
    ("gtk3", &["libgtk-3.so.0", "libgdk-3.so.0"]),
    ("cairo", &["libcairo.so.2"]),
    ("gdk-pixbuf2", &["libgdk_pixbuf-2.0.so.0"]),
    ("libx11", &["libX11.so.6", "libX11-xcb.so.1"]),
    ("alsa-lib", &["libasound.so.2"]),
    ("libpulse", &["libpulse.so.0"]),
    ("libpipewire", &["libpipewire-0.3.so.0"]),
    ("wayland", &["libwayland-client.so.0"]),
    ("libxkbcommon", &["libxkbcommon.so.0"]),
    ("libxkbcommon-x11", &["libxkbcommon-x11.so.0"]),
    ("libxcb", &["libxcb.so.1"]),
    ("libxcursor", &["libXcursor.so.1"]),
    ("libxi", &["libXi.so.6"]),
];

/// The libraries reims-ctl's window opens as it runs, on Wayland and on X11. Its program names none
/// of them, so it starts without one and then ends: on an X11 desktop that lacks libxkbcommon-x11,
/// as a minimal Ubuntu 24.04 does, no window came and nothing said why. With each its package of
/// Debian and Ubuntu, in the form of a release archive's THIRD-PARTY.txt ([`packages_note`]).
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
const WINDOW_LIBRARIES: [&str; 2] = [
    "- libwayland-client.so.0 [libwayland-client0]\n- libxkbcommon.so.0 [libxkbcommon0]\n",
    "- libX11.so.6 [libx11-6]\n- libX11-xcb.so.1 [libx11-xcb1]\n- libxcb.so.1 [libxcb1]\n\
     - libXcursor.so.1 [libxcursor1]\n- libXi.so.6 [libxi6]\n- libxkbcommon.so.0 [libxkbcommon0]\n\
     - libxkbcommon-x11.so.0 [libxkbcommon-x11-0]\n",
];

/// Why reims-ctl's window can't open on this desktop, and what installs the libraries it lacks;
/// None where it has them all, or there is no desktop. As the window does (winit), it takes
/// Wayland where the session has it, and X11 else.
#[cfg(target_os = "linux")]
pub fn window_note() -> Option<String> {
    let set = |name: &str| std::env::var_os(name).is_some_and(|v| !v.is_empty());
    let list = if set("WAYLAND_DISPLAY") || set("WAYLAND_SOCKET") {
        WINDOW_LIBRARIES[0]
    } else if set("DISPLAY") {
        WINDOW_LIBRARIES[1]
    } else {
        return None;
    };
    window_lacks(list, crate::os::loads, &os_release())
}

/// `window_note` of the libraries of `list`, by whether each `loads`, on the distribution
/// `os_release` names.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn window_lacks(list: &str, loads: fn(&str) -> bool, os_release: &str) -> Option<String> {
    let names = list
        .lines()
        .filter_map(|l| l.strip_prefix("- ")?.split(' ').next());
    let lacks: Vec<String> = names.filter(|l| !loads(l)).map(String::from).collect();
    (!lacks.is_empty()).then(|| packages_note("reims-ctl's window", &lacks, list, os_release))
}

/// How to install `libraries`, which `needs_them`, a release archive's QEMU or window, loads and
/// this system lacks: by `list`, the archive's THIRD-PARTY.txt, which names Debian's package of
/// each, on the distribution `os_release` names, an /etc/os-release.
pub fn packages_note(
    needs_them: &str,
    libraries: &[String],
    list: &str,
    os_release: &str,
) -> String {
    let (what, it, the_package) = match libraries.len() {
        1 => ("a library", "it", "the package that has it"),
        _ => ("libraries", "them", "the packages that have them"),
    };
    let of = |names: &[&str]| distribution_of(os_release, names);
    // A library's package in what `package` gives, each once; None where one has none.
    let named = |package: &dyn Fn(&str) -> Option<String>| {
        let mut all = Vec::new();
        for p in libraries.iter().map(|l| package(l)) {
            let p = p?;
            if !all.contains(&p) {
                all.push(p);
            }
        }
        Some(all.join(" "))
    };
    let provided = || named(&|l| Some(format!("'{l}()(64bit)'"))).unwrap_or_default();
    let debian = |l: &str| {
        let line = |t: &str| Some(t.trim().strip_prefix(&format!("- {l} ["))?.to_string());
        let package = list.lines().find_map(line)?;
        Some(package.strip_suffix(']')?.to_string())
    };
    let how = if of(&["fedora", "rhel"]) {
        Some(format!(": sudo dnf install {}", provided()))
    } else if of(&["suse", "opensuse"]) {
        Some(format!(": sudo zypper install {}", provided()))
    } else if of(&["debian", "ubuntu"]) {
        named(&debian).map(|p| format!(": sudo apt install {p}"))
    } else if of(&["arch"]) {
        let arch = |l: &str| {
            let (package, _) = ARCH_PACKAGES.iter().find(|(_, has)| has.contains(&l))?;
            Some(package.to_string())
        };
        Some(match named(&arch) {
            Some(p) => format!(": sudo pacman -S --needed {p}"),
            None => {
                let all = libraries.join(" ");
                format!(", which pacman -F {all} names after sudo pacman -Fy")
            }
        })
    } else {
        None
    };
    let how = how.unwrap_or_default();
    format!(
        "{needs_them} needs {what} this system doesn't have, {}. To get {it}, install \
         {the_package}{how}",
        libraries.join(", ")
    )
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::testenv::{bash, between, repo_file, script_function};

    /// An archive's QEMU that lacks libraries names the packages that have them, as the system it is
    /// on installs one: each distribution the archives run on, and macOS.
    #[test]
    fn a_missing_library_names_what_installs_it() {
        let linux = ["libepoxy.so.0", "libgtk-3.so.0", "libgdk-3.so.0"].map(String::from);
        let list = "  - libepoxy.so.0 [libepoxy0]\n  - libgdk-3.so.0 [libgtk-3-0t64]\n  \
                    - libgtk-3.so.0 [libgtk-3-0t64]\n";
        let install = |libraries: &[String], os_release: &str| {
            let said = packages_note("QEMU", libraries, list, os_release);
            said.split_once("install the package")
                .unwrap()
                .1
                .to_string()
        };
        for (os_release, how) in [
            (
                "NAME=\"Fedora Linux\"\nID=fedora\n",
                ": sudo dnf install 'libepoxy.so.0()(64bit)'",
            ),
            (
                "ID=\"opensuse-tumbleweed\"\nID_LIKE=\"opensuse suse\"\n",
                ": sudo zypper install 'libepoxy.so.0()(64bit)'",
            ),
            (
                "ID=cachyos\nID_LIKE=arch\n",
                ": sudo pacman -S --needed libepoxy",
            ),
            (
                "ID=ubuntu\nID_LIKE=debian\n",
                ": sudo apt install libepoxy0",
            ),
            ("ID=other\n", ""),
        ] {
            assert_eq!(
                install(&linux[..1], os_release),
                format!(" that has it{how}")
            );
        }
        assert_eq!(
            packages_note("QEMU", &linux, list, "ID=debian\n"),
            "QEMU needs libraries this system doesn't have, libepoxy.so.0, libgtk-3.so.0, \
             libgdk-3.so.0. To get them, install the packages that have them: sudo apt install \
             libepoxy0 libgtk-3-0t64"
        );
        // Arch Linux's packages, one that has two of them named once; and where reims-ctl knows no
        // package of a library's, the command that finds each.
        let arch = |libraries: &[&str]| {
            let libraries: Vec<String> = libraries.iter().map(|l| l.to_string()).collect();
            install(&libraries, "ID=arch\n")
        };
        assert_eq!(
            arch(&["libfdt.so.1", "libgtk-3.so.0", "libgdk-3.so.0"]),
            "s that have them: sudo pacman -S --needed dtc gtk3"
        );
        assert_eq!(
            arch(&["libfdt.so.1", "libnew.so.1"]),
            "s that have them, which pacman -F libfdt.so.1 libnew.so.1 names after sudo pacman -Fy"
        );
    }

    /// Where a desktop lacks a library that reims-ctl's window opens as it runs, what the window
    /// needs and the package that has it are named, on each distribution the archives run on; with
    /// all of them, nothing is.
    #[test]
    fn a_library_the_window_lacks_names_what_installs_it() {
        let [wayland, x11] = WINDOW_LIBRARIES;
        for list in [wayland, x11] {
            assert_eq!(window_lacks(list, |_| true, "ID=ubuntu\n"), None);
        }
        let without_one = |l: &str| l != "libxkbcommon-x11.so.0";
        for (os_release, how) in [
            ("ID=ubuntu\n", "sudo apt install libxkbcommon-x11-0"),
            (
                "ID=fedora\n",
                "sudo dnf install 'libxkbcommon-x11.so.0()(64bit)'",
            ),
            ("ID=arch\n", "sudo pacman -S --needed libxkbcommon-x11"),
        ] {
            assert_eq!(
                window_lacks(x11, without_one, os_release).unwrap(),
                format!(
                    "reims-ctl's window needs a library this system doesn't have, \
                     libxkbcommon-x11.so.0. To get it, install the package that has it: {how}"
                )
            );
            assert_eq!(window_lacks(wayland, without_one, os_release), None);
        }
        // Each has its package on Debian and on Arch Linux.
        for (list, debian, arch) in [
            (
                wayland,
                "libwayland-client0 libxkbcommon0",
                "wayland libxkbcommon",
            ),
            (
                x11,
                "libx11-6 libx11-xcb1 libxcb1 libxcursor1 libxi6 libxkbcommon0 libxkbcommon-x11-0",
                "libx11 libxcb libxcursor libxi libxkbcommon libxkbcommon-x11",
            ),
        ] {
            let none = |os_release: &str| window_lacks(list, |_| false, os_release).unwrap();
            assert!(none("ID=debian\n").ends_with(&format!(": sudo apt install {debian}")));
            assert!(none("ID=arch\n").ends_with(&format!(": sudo pacman -S --needed {arch}")));
        }
    }

    /// The command that installs packages of Homebrew's, and where Homebrew itself comes from on a
    /// Mac without it.
    #[cfg(unix)]
    #[test]
    fn homebrew_is_named_where_a_mac_lacks_it() {
        let env = crate::testenv::Env::new("homebrew");
        let brew = env.root.join("homebrew");
        let how = || brew_install(&["mesa", "vulkan-loader"], &brew);
        let command = "run brew install mesa vulkan-loader";
        assert_eq!(
            how(),
            format!("install Homebrew (https://brew.sh), then {command}")
        );
        std::fs::create_dir_all(brew.join("bin")).unwrap();
        std::fs::write(brew.join("bin/brew"), "").unwrap();
        assert_eq!(how(), command);
    }

    /// Where no GPU's Vulkan driver is found, the message gives the packages by the distribution, and
    /// nothing of one it doesn't know.
    #[test]
    fn a_missing_vulkan_driver_names_the_distributions_packages() {
        for (os_release, how) in [
            (
                "ID=ubuntu\nID_LIKE=debian\n",
                " (AMD and Intel: sudo apt install mesa-vulkan-drivers; NVIDIA: NVIDIA's own driver)",
            ),
            (
                "ID=fedora\n",
                " (AMD and Intel: sudo dnf install vulkan-loader mesa-vulkan-drivers; NVIDIA: \
                 NVIDIA's own driver)",
            ),
            (
                "ID=arch\n",
                " (AMD: sudo pacman -S --needed vulkan-icd-loader vulkan-radeon; Intel: sudo pacman \
                 -S --needed vulkan-icd-loader vulkan-intel; NVIDIA: NVIDIA's own driver)",
            ),
            (
                "ID=\"opensuse-leap\"\nID_LIKE=\"suse opensuse\"\n",
                " (AMD: sudo zypper install libvulkan1 libvulkan_radeon; Intel: sudo zypper install \
                 libvulkan1 libvulkan_intel; NVIDIA: NVIDIA's own driver)",
            ),
        ] {
            assert_eq!(vulkan_packages(os_release).as_deref(), Some(how));
        }
        assert_eq!(vulkan_packages("ID=other\n"), None);
    }

    /// An archive's QEMU on a system older than the archive takes names no package, as that
    /// system's have other names and are as old: it says to upgrade or to build from source.
    #[test]
    fn an_archive_on_a_system_too_old_for_it_says_so() {
        let list =
            "  - libfdt.so.1 [libfdt1]\n- glibc 2.39 or later, Ubuntu 24.04's. The programs\n";
        let said = older_note(list, Some((2, 36))).unwrap();
        assert!(
            said.contains("needs glibc 2.39 or later: it has 2.36.")
                && said.ends_with("then run scripts/install-ctl.sh in that folder"),
            "{said}"
        );
        for (list, here) in [
            (list, Some((2, 39))),
            (list, Some((2, 41))),
            (list, None),
            ("", Some((2, 36))),
        ] {
            assert_eq!(older_note(list, here), None, "{here:?}");
        }
    }

    /// Where a library is there but lacks what QEMU takes from it, the loader names a symbol or a
    /// version of the library's symbols: an archive's QEMU says so, and one built here names the
    /// update. What a driver that QEMU loads lacks is no reason of QEMU's.
    #[test]
    fn a_library_that_lacks_what_qemu_takes_is_told_of() {
        let env = crate::testenv::Env::new("lacking-symbol");
        let qemu = env.root.join("qemu/bin/qemu-system-x86_64");
        let q = qemu.display();
        let symbol = format!("{q}: symbol lookup error: {q}: undefined symbol: g_new_function");
        let version = format!(
            "qemu-system-x86_64: exit status: 1: {q}: /lib64/libncursesw.so.6: version \
             `NCURSESW6_5.3' not found (required by {q})"
        );
        for said in [&symbol, &version] {
            let note = library_note(&qemu, said).unwrap();
            assert!(note.contains("Run reims-ctl update"), "{note}");
        }
        std::fs::write(env.root.join("THIRD-PARTY.txt"), "").unwrap();
        for (said, lacks) in [(&symbol, "g_new_function"), (&version, "NCURSESW6_5.3")] {
            let note = library_note(&qemu, said).unwrap();
            assert!(note.contains(&format!("lacks {lacks}. Update")), "{note}");
        }
        for said in [
            format!("{q}: symbol lookup error: /usr/lib/libdriver.so: undefined symbol: f"),
            "ERROR: /lib/libc.so.6: version `GLIBC_2.44' not found (required by /usr/lib/x.so)"
                .to_string(),
        ] {
            assert_eq!(library_note(&qemu, &said), None, "{said}");
        }
    }

    /// A QEMU that can't start is asked nothing of its devices: one that lacks a library was said
    /// to have no usb-host, which another download of the archive would bring.
    #[test]
    fn a_qemu_that_cannot_start_is_not_said_to_lack_a_device() {
        let env = crate::testenv::Env::new("has-device");
        let qemu = |name: &str, script: &str| crate::testenv::program(&env.root.join(name), script);
        let dead = qemu("dead", "#!/bin/sh\nexit 127\n");
        assert_eq!(has_device(&dead, "usb-host"), None);
        let without = qemu("without", "#!/bin/sh\n[ \"$1\" = --version ]\n");
        assert_eq!(has_device(&without, "usb-host"), Some(false));
        let with = qemu("with", "#!/bin/sh\nexit 0\n");
        assert_eq!(has_device(&with, "usb-host"), Some(true));
    }

    /// The loader's trace gives every library that isn't there, where its error names one.
    #[test]
    fn a_loader_s_trace_lists_each_library_not_found() {
        let trace = "\tlinux-vdso.so.1 (0x00007ffd)\n\tlibepoxy.so.0 => not found\n\tlibc.so.6 => \
                     /usr/lib/libc.so.6 (0x00007f)\n\tlibfdt.so.1 => not found\n";
        assert_eq!(not_found(trace), ["libepoxy.so.0", "libfdt.so.1"]);
        let said = "qemu-img: error while loading shared libraries: libz.so.1: cannot open shared";
        assert_eq!(missing_library(said), Some("libz.so.1"));
        assert_eq!(missing_library("qemu-img: no such option"), None);
    }

    /// A reims-ctl unpacked from a release archive finds the archive's QEMU, `qemu/bin` beside its
    /// `bin`.
    #[test]
    fn an_unpacked_archive_s_qemu_is_found() {
        let env = crate::testenv::Env::new("packed-qemu");
        let root = env.root.join("reims-vgpu-2026-12-05.c5bc54c-linux-x86_64");
        let exe = root.join("bin").join("reims-ctl");
        let qemu = root.join("qemu").join("bin");
        std::fs::create_dir_all(exe.parent().unwrap()).unwrap();
        std::fs::create_dir_all(&qemu).unwrap();
        std::fs::write(&exe, "").unwrap();
        for binary in ["qemu-system-x86_64", "qemu-system-aarch64.exe"] {
            assert_eq!(packed_qemu(&exe, binary), None, "{binary} is not there yet");
            std::fs::write(qemu.join(binary), "").unwrap();
            assert_eq!(packed_qemu(&exe, binary), Some(qemu.join(binary)));
        }
        // One an update put there for this version comes first, and another version's never.
        for (version, runs) in [
            ("2026-01-01.0000000", false),
            (crate::release::VERSION, true),
        ] {
            let bin = root.join(format!("qemu-{version}")).join("bin");
            std::fs::create_dir_all(&bin).unwrap();
            std::fs::write(bin.join("qemu-system-x86_64"), "").unwrap();
            let found = packed_qemu(&exe, "qemu-system-x86_64").unwrap();
            assert_eq!(found.starts_with(&bin), runs, "{}", found.display());
        }
    }

    /// An install's reims-ctl, in cargo's bin, finds no archive's QEMU: its QEMU is the data
    /// directory's `qemu/current`, which is no `qemu/bin` beside cargo's bin.
    #[test]
    fn an_install_s_reims_ctl_finds_no_packed_qemu() {
        let env = crate::testenv::Env::new("installed-qemu");
        let exe = env.root.join(".cargo").join("bin").join("reims-ctl");
        let current = env
            .root
            .join("data")
            .join("qemu")
            .join("current")
            .join("bin");
        std::fs::create_dir_all(exe.parent().unwrap()).unwrap();
        std::fs::create_dir_all(&current).unwrap();
        std::fs::write(&exe, "").unwrap();
        std::fs::write(current.join("qemu-system-x86_64"), "").unwrap();
        assert_eq!(packed_qemu(&exe, "qemu-system-x86_64"), None);
        // Nor does a binary at the file system's root, which has no directory above its own.
        assert_eq!(
            packed_qemu(Path::new("/reims-ctl"), "qemu-system-x86_64"),
            None
        );
        // The tests' own binary, in cargo's target directory, has none beside it either.
        let me = std::env::current_exe().unwrap();
        assert_eq!(
            packed_qemu(&me, "qemu-system-x86_64"),
            None,
            "{}",
            me.display()
        );
    }

    /// A system's package of the archive's tree says so in packaged.toml at its root, which a
    /// reims-ctl in its `bin` reads; an install's reims-ctl, in cargo's bin, and one with no
    /// such file have none; and a file there that is not one, or holds more than the update
    /// command, is an error, not taken for none.
    #[test]
    fn a_system_s_package_is_found_beside_its_tree() {
        let env = crate::testenv::Env::new("packaged");
        let root = env.root.join("opt").join("reims-vgpu");
        let exe = root.join("bin").join("reims-ctl");
        std::fs::create_dir_all(exe.parent().unwrap()).unwrap();
        std::fs::write(&exe, "").unwrap();
        assert_eq!(packaged(&exe).unwrap(), None);
        std::fs::write(
            root.join(PACKAGED_FILE),
            "# Reims OS's reims-vgpu package\nupdate = \"sudo pacman -Syu\"\n",
        )
        .unwrap();
        let p = packaged(&exe).unwrap().expect("the package's file");
        assert_eq!(p.update, "sudo pacman -Syu");
        assert!(
            p.note().contains("run sudo pacman -Syu to update them"),
            "{}",
            p.note()
        );
        for not_one in ["update = 1\n", "update = \"x\"\nqemu = \"/usr/bin/qemu\"\n"] {
            std::fs::write(root.join(PACKAGED_FILE), not_one).unwrap();
            let e = packaged(&exe).unwrap_err();
            assert!(format!("{e:#}").contains(PACKAGED_FILE), "{e:#}");
        }
        let cargo = env.root.join(".cargo").join("bin").join("reims-ctl");
        assert_eq!(packaged(&cargo).unwrap(), None);
        assert_eq!(packaged(Path::new("/reims-ctl")).unwrap(), None);
        let me = std::env::current_exe().unwrap();
        assert_eq!(packaged(&me).unwrap(), None, "{}", me.display());
    }

    /// What mends an install is what made it: the script in a checkout alone, a new copy of an
    /// archive's folder, a package's reinstall.
    #[test]
    fn a_broken_install_s_user_is_sent_to_what_installed_it() {
        let [archive, system, package] = prebuilt_sources();
        let Source::Archive(tree) = &archive else {
            unreachable!()
        };
        let replace = format!(
            "replace {} with a new copy of its archive \
             (https://github.com/steelbrain/reims-vgpu/releases)",
            tree.root.display()
        );
        let script = format!("run {INSTALL_SCRIPT} in your reims-vgpu checkout");
        assert_eq!(install_again(&Source::Checkout), script);
        assert_eq!(install_again(&archive), replace);
        for source in [archive, system, package] {
            let said = install_again(&source);
            assert!(!said.contains("checkout"), "{said}");
            assert!(!said.contains("install-ctl.sh"), "{said}");
        }
    }

    /// One of each way a reims-ctl is installed that built nothing: an archive, a package that
    /// follows the releases, and one its system's updates alone replace.
    pub(crate) fn prebuilt_sources() -> [Source; 3] {
        let package = Packaged {
            update: "sudo pacman -Syu".into(),
            channels: None,
        };
        let archive = Source::Archive(crate::release::archive::Tree {
            // As this host writes a path, which is how a user is shown it.
            root: paths::native("/opt/reims-vgpu".into()),
            version: crate::release::VERSION.into(),
            platform: "linux-x86_64".into(),
            committed: None,
        });
        let system = Source::System(package.clone(), "/usr/lib/x/channel".into());
        [archive, system, Source::Package(package)]
    }

    /// What the test of [`take_qemu`] runs as a QEMU: this test binary, copied into a build, idling here.
    #[test]
    fn idle_as_a_qemu() {
        if std::env::var_os("REIMS_CTL_TEST_IDLE").is_some() {
            std::thread::sleep(std::time::Duration::from_secs(60));
        }
    }

    /// A CPU property is found by its whole name in `-device qemu64-x86_64-cpu,help`'s lines, as
    /// QEMU's object_property_help writes them, and not by a name it starts or ends.
    #[test]
    fn a_cpu_property_is_listed_by_its_whole_name() {
        let out = "qemu64-x86_64-cpu options:\n  \
                   avx512f=<bool>\n  \
                   x-avx512-xstate=<bool>  - on/off (default: false)\n  \
                   xsave=<bool>\n";
        assert!(lists_property(out, "x-avx512-xstate"));
        assert!(lists_property(out, "avx512f"));
        assert!(!lists_property(out, "avx512"));
        assert!(!lists_property(out, "avx512-xstate"));
        assert!(!lists_property(out, "x-avx512"));
        let none = "There are no options for qemu64-x86_64-cpu.\n";
        assert!(!lists_property(none, "x-avx512-xstate"));
    }

    /// An accelerator's property is found by its whole name in `-object whpx-accel,help`'s lines,
    /// which QEMU writes as it writes a device's, and not by a name it starts or ends. The lines
    /// are reims-vgpu's QEMU's on a Windows host, as it printed them.
    #[test]
    fn an_accelerator_property_is_listed_by_its_whole_name() {
        let out = "whpx-accel options:\n  \
                   hyperv=<OnOffAuto>     - Configure Hyper-V enlightenments\n  \
                   ignore-unknown-msr=<OnOffAuto> - Configure unknown MSR behavior\n  \
                   intercept-msr-gp=<OnOffAuto> - Intercept #GP to log erroring MSR accesses.\n  \
                   kernel-irqchip=<on|off|split> - Configure WHPX in-kernel irqchip\n  \
                   nested-virt=<OnOffAuto> - Enable nested virtualization in WHPX partition\n  \
                   ssd=<OnOffAuto>        - Separate security domain\n";
        assert!(lists_property(out, "nested-virt"));
        assert!(lists_property(out, "ssd"));
        assert!(!lists_property(out, "nested"));
        assert!(!lists_property(out, "virt"));
        assert!(!lists_property(out, "ssd-off"));
    }

    /// The radios a Wi-Fi card takes are the words of its `radio` property's description. A card
    /// from before that says none, and another property's line does not count.
    #[test]
    fn a_property_says_what_it_takes() {
        let help = |radio: &str| {
            format!(
                "reims-wlan options:\n  mac=<str>              - not native-wifi\n  \
                 radio=<str>{radio}\n  wired=<str>\n"
            )
        };
        let windows = help("            - native-wifi");
        assert!(property_says(&windows, "radio", "native-wifi"));
        assert!(!property_says(&windows, "radio", "network-manager"));
        for older in ["", "            - network-manager"] {
            assert!(!property_says(&help(older), "radio", "native-wifi"));
        }
        assert!(!property_says("", "radio", "native-wifi"));
    }

    /// A QEMU that does not run, or that refuses the probe's options, has neither a CPU property
    /// nor an accelerator's: this test binary stands for one that refuses them, as libtest ends on
    /// an option it does not know.
    #[test]
    fn a_qemu_that_refuses_the_probe_has_no_property() {
        let missing = std::env::temp_dir().join("reims-ctl-no-such-qemu-object");
        let refuses = std::env::current_exe().unwrap();
        for qemu in [&missing, &refuses] {
            assert_eq!(object_has_property(qemu, "whpx-accel", "nested-virt"), None);
            assert_eq!(cpu_has_property(qemu, "x-avx512-xstate"), None);
        }
    }

    /// A QEMU that does not run, or that refuses the probe's options, takes neither `memory_type`
    /// nor `error_correction`: this test binary stands for one that refuses them, as libtest ends
    /// on an option it does not know.
    #[test]
    fn a_qemu_that_refuses_the_probe_takes_no_memory_type() {
        let missing = std::env::temp_dir().join("reims-ctl-no-such-qemu");
        assert!(!smbios_takes_memory_type(&missing));
        assert!(!smbios_takes_error_correction(&missing));
        let refuses = std::env::current_exe().unwrap();
        assert!(!smbios_takes_memory_type(&refuses));
        assert!(!smbios_takes_error_correction(&refuses));
        assert!(!smbios_takes_memory_slots(&missing));
        assert!(!smbios_takes_memory_slots(&refuses));
    }

    /// A QEMU that takes the probe's options takes `memory_type`: a stand-in that ends with 0
    /// only when it is asked for `type=17,memory_type=26`, as reims-vgpu's QEMU does. It refuses
    /// `type=16,error_correction=3`, as a QEMU built between the two options does, and is said
    /// not to take that one.
    #[test]
    fn a_qemu_that_takes_the_probe_takes_the_memory_type() {
        let d = std::env::temp_dir().join(format!("reims-ctl-smbios-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let takes = crate::testenv::program(
            &d.join("qemu"),
            "#!/bin/sh\ncase \" $* \" in *\" -smbios type=17,memory_type=26 \"*) exit 0 ;; esac\nexit 1\n",
        );
        let answers = (
            smbios_takes_memory_type(&takes),
            smbios_takes_error_correction(&takes),
        );
        let _ = std::fs::remove_dir_all(&d);
        assert_eq!(answers, (true, false), "(memory_type, error_correction)");
    }

    /// What a QEMU was built with is asked again where another build took its place.
    #[cfg(unix)]
    #[test]
    fn a_qemu_built_anew_is_asked_again() {
        let env = crate::testenv::Env::new("probe-again");
        let at = env.root.join("qemu");
        let builds = |sound: &str, at_secs: u64| {
            let script = format!("#!/bin/sh\necho {sound}\n");
            let qemu = crate::testenv::program(&at, &script);
            // Two writes can fall in one tick of the file system's clock. Opened to read alone: a
            // child another test forks would hold it, and no file open to write runs.
            let f = std::fs::File::open(&qemu).unwrap();
            f.set_modified(std::time::UNIX_EPOCH + std::time::Duration::from_secs(at_secs))
                .unwrap();
            drop(f);
            qemu
        };
        let qemu = builds("alsa", 1_000_000_000);
        assert_eq!(audio_backends(&qemu), ["alsa"]);
        let qemu = builds("pipewire", 1_000_000_010);
        assert_eq!(audio_backends(&qemu), ["pipewire"]);
    }

    /// A QEMU that takes every option, as the installer's does, is run once for all three answers.
    #[test]
    fn one_run_answers_every_smbios_question() {
        let env = crate::testenv::Env::new("smbios-once");
        let runs = env.root.join("runs");
        let script = format!("#!/bin/sh\necho \"$*\" >> {}\n", crate::testenv::sh(&runs));
        let qemu = crate::testenv::program(&env.root.join("qemu"), &script);
        assert!(smbios_takes_memory_type(&qemu));
        assert!(smbios_takes_error_correction(&qemu));
        assert!(smbios_takes_memory_slots(&qemu));
        let runs = std::fs::read_to_string(runs).unwrap();
        assert_eq!(
            runs.trim(),
            "-smbios type=17,slots=4,form_factor=13,memory_type=26 -smbios \
             type=16,error_correction=3 -version"
        );
    }

    /// A QEMU that takes `type=16,error_correction=3` takes the memory array's error correction:
    /// a stand-in that ends with 0 only when asked for it.
    #[test]
    fn a_qemu_that_takes_the_probe_takes_the_error_correction() {
        let d = std::env::temp_dir().join(format!("reims-ctl-smbios16-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let takes = crate::testenv::program(
            &d.join("qemu"),
            "#!/bin/sh\ncase \" $* \" in *\" -smbios type=16,error_correction=3 \"*) exit 0 ;; esac\nexit 1\n",
        );
        let answer = smbios_takes_error_correction(&takes);
        let _ = std::fs::remove_dir_all(&d);
        assert!(answer, "a QEMU that takes error_correction is said not to");
    }

    /// A QEMU that takes `type=17,slots=4,form_factor=13` takes the memory array's slots: a
    /// stand-in that ends with 0 only when asked for them. It refuses `memory_type`, as no QEMU
    /// does, and is said not to take that one: each option is asked of QEMU on its own.
    #[test]
    fn a_qemu_that_takes_the_probe_takes_the_memory_slots() {
        let d = std::env::temp_dir().join(format!("reims-ctl-smbios17-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let takes = crate::testenv::program(
            &d.join("qemu"),
            "#!/bin/sh\ncase \" $* \" in *\" -smbios type=17,slots=4,form_factor=13 \"*) exit 0 ;; esac\nexit 1\n",
        );
        let answers = (
            smbios_takes_memory_slots(&takes),
            smbios_takes_memory_type(&takes),
        );
        let _ = std::fs::remove_dir_all(&d);
        assert_eq!(answers, (true, false), "(slots, memory_type)");
    }

    /// The installer says, before it builds, that VMs won't start on a Linux older than the one
    /// they need, and nothing on that one or a newer one.
    #[test]
    fn the_installer_says_that_vms_need_a_newer_kernel() {
        let dir = std::env::var_os("CARGO_MANIFEST_DIR")
            .expect("CARGO_MANIFEST_DIR: run the tests with cargo");
        let script = Path::new(&dir).join("../../scripts/install-ctl.sh");
        let text = std::fs::read_to_string(&script).unwrap();
        assert!(text.contains("kernel_note=\"$(old_kernel_note \"$(uname -r)\")\""));
        let function = script_function(&text, "old_kernel_note");
        let note = |release: &str| {
            let out = bash()
                .arg("-c")
                .arg(format!(
                    "set -euo pipefail\n{function}old_kernel_note \"$1\""
                ))
                .arg("note")
                .arg(release)
                .output()
                .unwrap();
            assert!(out.status.success(), "{release}");
            String::from_utf8(out.stdout).unwrap()
        };
        let (major, minor) = crate::runtime::MIN_LINUX;
        let need = format!("need Linux {major}.{minor} or later");
        for (release, shown) in [("7.1.9-arch1-1", "7.1"), ("6.17.0-8-generic", "6.17")] {
            let said = note(release);
            assert!(said.contains(&format!("it runs Linux {shown},")), "{said}");
            assert!(said.contains(&need), "{said}");
        }
        for release in ["7.2.0-1-default", "7.10.3", "8.0.1", "odd"] {
            assert_eq!(note(release), "", "{release}");
        }
    }

    /// On Windows and Arch the installer asks one pacman for all its packages, and takes as missing
    /// those pacman names, or all of them where it fails and names none: with a stand-in whose
    /// lines are pacman's.
    #[test]
    fn the_installer_asks_one_pacman_for_every_package() {
        let script = include_str!("../../../scripts/install-ctl.sh");
        let function = script_function(script, "not_installed");
        let missing = |pacman: &str| {
            let out = bash()
                .arg("-c")
                .arg(format!(
                    "set -euo pipefail\npacman() {{\n  echo \"asked $*\" >&3\n{pacman}\n}}\n{function}\
                     exec 3>&1\nwhile read -r p; do echo \"missing $p\"; done \\\n  \
                     < <(not_installed git zlib gone lost)"
                ))
                .output()
                .unwrap();
            assert!(out.status.success(), "{out:?}");
            let said = String::from_utf8(out.stdout).unwrap();
            let (asked, missing): (Vec<_>, Vec<_>) =
                (said.lines().map(str::to_string)).partition(|l| l.starts_with("asked "));
            assert_eq!(asked, ["asked -Qq git zlib gone lost"]);
            missing
        };
        assert!(missing("  printf '%s\\n' git zlib-ng-compat gone lost").is_empty());
        let two = "  printf '%s\\n' git zlib-ng-compat\n  \
                   echo \"error: package 'gone' was not found\" >&2\n  \
                   echo \"error: package 'lost' was not found\" >&2\n  \
                   echo \"warning: 'lost' is a file, you might want to use -p/--file.\" >&2\n  return 1";
        assert_eq!(missing(two), ["missing gone", "missing lost"]);
        let none = "  echo \"error: failed to initialize alpm library\" >&2\n  return 1";
        let all = [
            "missing git",
            "missing zlib",
            "missing gone",
            "missing lost",
        ];
        assert_eq!(missing(none), all);
    }

    /// A bare environment, a container's or a service's, does not end an install: with neither USER
    /// nor HOME the installer takes both from the system, and it reads no variable of the
    /// environment that may be missing without a word for that.
    #[test]
    fn the_installer_needs_no_user_or_home_in_the_environment() {
        let script = include_str!("../../../scripts/install-ctl.sh");
        let start = script.find("user=${USER:-").unwrap();
        let end = start + script[start..].find("export HOME\n").unwrap() + "export HOME\n".len();
        let out = bash()
            .arg("-c")
            .arg(format!(
                "set -euo pipefail\n{}printf '%s\\n' \"$user\" \"$HOME\"",
                &script[start..end]
            ))
            .env_remove("USER")
            .env_remove("HOME")
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
        let said = String::from_utf8(out.stdout).unwrap();
        assert!(
            said.lines().filter(|l| !l.is_empty()).count() == 2,
            "{said}"
        );

        // Each name in capitals after a $ that has no fallback there (${NAME:-...}) is one the
        // script sets, or one of these: bash sets PATH, PWD and its own BASH..., and Windows the last.
        let set = ["PATH", "PWD", "USERPROFILE"];
        for line in script.lines().filter(|l| !l.trim_start().starts_with('#')) {
            for (at, _) in line.match_indices('$') {
                let rest = line[at + 1..].trim_start_matches('{');
                let end = rest
                    .find(|c: char| !(c.is_ascii_uppercase() || c == '_' || c.is_ascii_digit()));
                let (name, after) = rest.split_at(end.unwrap_or(rest.len()));
                if !name.starts_with(|c: char| c.is_ascii_uppercase())
                    || after.starts_with(|c: char| c.is_ascii_lowercase())
                    || line[..at].ends_with('\\')
                    || [":-", ":+", "-", "+"]
                        .iter()
                        .any(|f| line[at + 1..].starts_with('{') && after.starts_with(f))
                {
                    continue;
                }
                let sets = |l: &str| {
                    l.split([' ', ';', '(']).any(|w| {
                        w.strip_prefix(name)
                            .is_some_and(|w| w.starts_with('=') || w.starts_with("+="))
                    })
                };
                let known =
                    set.contains(&name) || name.starts_with("BASH") || script.lines().any(sets);
                // The two that a [[ -z ${NAME:-} ]] before them on their line looked at.
                let asked = line.contains(&format!("-z ${{{name}:-}}"));
                assert!(
                    known || asked,
                    "{name} may be missing in the environment: {line}"
                );
            }
        }
    }

    /// Where the installer can't add the user to /dev/udmabuf's group, it says what won't work and
    /// goes on: usermod fails, or the group is none for such devices or has no name here, as in a
    /// container that is given the host's device, and usermod is not asked. Its lines, with stand-ins
    /// and a device that is not there to open. The USB rule that sudo can't write ends no install
    /// either, nor does a PowerShell that can't say whether Windows' hypervisor is on.
    #[test]
    fn an_install_goes_on_where_it_cannot_set_up_the_host() {
        let script = include_str!("../../../scripts/install-ctl.sh");
        let part = |from: &str, to: &str| {
            let start = script.find(from).unwrap();
            let end = start + script[start..].find(to).unwrap() + to.len();
            script[start..end].replace("/dev/udmabuf", "/nonexistent/udmabuf")
        };
        let run = |lines: &str, group: &str, sudo: &str| {
            let out = bash()
                .arg("-c")
                .arg(format!(
                    "set -euo pipefail\nuser=someone why=reason without='no USB' question=q\n\
                     usb_rule_header=h usb_rule=r usb_hold_rule=o usb_rule_file=/nonexistent/rule\n\
                     say() {{ echo \"say $*\"; }}\nwarn() {{ echo \"warn $*\"; }}\nask() {{ :; }}\n\
                     stat() {{ if [[ $2 == %G ]]; then echo {group}; else echo 961; fi; }}\n\
                     sudo() {{ echo \"sudo $*\" >&2; {sudo}; }}\n{lines}\necho went on"
                ))
                .output()
                .unwrap();
            assert!(out.status.success(), "{out:?}");
            let said = String::from_utf8(out.stdout).unwrap();
            assert!(said.ends_with("went on\n"), "{said}");
            (said, String::from_utf8(out.stderr).unwrap())
        };
        let udmabuf = part("    device_groups=", "\n    fi\n");

        let (said, sudo) = run(&udmabuf, "kvm", "true");
        assert_eq!(sudo, "sudo usermod -aG kvm someone\n");
        assert!(said.contains("say Added you to kvm"), "{said}");

        let (said, sudo) = run(&udmabuf, "kvm", "return 6");
        assert_eq!(sudo, "sudo usermod -aG kvm someone\n");
        assert!(
            said.contains("warn usermod did not add you to the kvm group"),
            "{said}"
        );
        assert!(!said.contains("Added you"), "{said}");

        for group in ["UNKNOWN", "kmem", "disk", "wheel", "root"] {
            let (said, sudo) = run(&udmabuf, group, "true");
            assert_eq!(sudo, "", "{group}");
            assert!(said.contains("GROUP=\"kvm\""), "{said}");
            let named = format!("its group here, {group} (number 961), is not one to join");
            assert_eq!(said.contains(&named), group != "root", "{said}");
        }

        let whp = part("  whp=\"$(powershell", "then restart Windows\"\n");
        let whp = format!("powershell() {{ return 1; }}\n{whp}");
        let (said, _) = run(&whp, "kvm", "true");
        assert!(
            said.contains("warn the Windows Hypervisor Platform is off, or"),
            "{said}"
        );

        let rule = part("    if ask \"$question\"; then\n", "\n    fi\n");
        let (said, _) = run(&rule, "kvm", "return 1");
        assert!(
            said.contains("warn /nonexistent/rule was not written: no USB"),
            "{said}"
        );
    }

    /// What .github/release.sh and Reims OS's package say of the installers and of reims-ctl is what
    /// those say: a release's build stops, or Reims OS keeps an old line, where one side alone
    /// changes. The one command the install runs with sudo is run here by the installer's own lines
    /// and told to release.sh's own check.
    #[test]
    fn the_release_knows_the_installers_words() {
        let env = crate::testenv::Env::new("release-words");
        let release = repo_file(".github/release.sh");
        let user_install = script_function(&release, "user_install");
        let with = |words: &str| -> Vec<String> {
            let lines = release.lines().filter(|l| l.contains(words));
            lines.map(str::to_owned).collect()
        };
        let run = |script: String| {
            let out = (bash().arg("-c"))
                .arg(format!("set -euo pipefail\n{script}"))
                .env("LOG", env.root.join("log"))
                .env("ROOT", crate::testenv::repo())
                .output()
                .unwrap();
            assert!(out.status.success(), "{script}: {out:?}");
            String::from_utf8(out.stdout).unwrap()
        };

        let installer = repo_file("scripts/install-ctl.sh");
        run(format!(
            "die() {{ echo \"$*\"; exit 1; }}\nsay() {{ :; }}\nask() {{ :; }}\n\
             sudo() {{ echo \"$*\"; }}\nlog=$LOG\nmissing=(git ninja-build)\n{}{} >\"$log\"\n{}{}",
            script_function(&installer, "offer_missing"),
            between(&installer, "    offer_missing \"sudo apt-get\"", "\n    ;;"),
            script_function(&release, "sudo_only"),
            between(&user_install, "  sudo_only ", "\n"),
        ));
        let log = std::fs::read_to_string(env.root.join("log")).unwrap();
        assert_eq!(log.lines().count(), 1, "{log}");

        let revisions = with("util_rev=$(sed ");
        assert!(!revisions.is_empty());
        for line in revisions {
            let read = run(format!("{line}\necho \"$util_rev\""));
            assert_eq!(read.trim(), crate::reims_util::REV, "{line}");
        }

        let ps1 = repo_file("scripts/install.ps1");
        let says = |words: &str| ps1.contains(words);
        let wants = with("want='");
        let wants: Vec<_> = wants.iter().filter_map(|l| l.split('\'').nth(1)).collect();
        let [can, would] = wants[..] else {
            panic!("{wants:?}")
        };
        assert!(says(&format!("Say \"{can} ")), "{can}");
        let step = would.strip_prefix("would ").expect(would);
        assert!(says("Say \"would $what\"") && says(&format!("Step \"{step}, ")));

        let line = format!("'{}' \\\n", crate::runtime::MIN_TTL_TMPFILES);
        assert!(repo_file("os/pkg/reims-vgpu/PKGBUILD").contains(&line));
    }

    /// The installer says how the distributions whose releases have no such kernel give one, in
    /// reims-ctl's words, and nothing on another.
    #[test]
    fn the_installer_names_a_distributions_newer_kernel() {
        let dir = std::env::var_os("CARGO_MANIFEST_DIR")
            .expect("CARGO_MANIFEST_DIR: run the tests with cargo");
        let script = Path::new(&dir).join("../../scripts/install-ctl.sh");
        let text = std::fs::read_to_string(&script).unwrap();
        let function = script_function(&text, "newer_kernel");
        let env = crate::testenv::Env::new("newer-kernel");
        let file = env.root.join("os-release");
        for (os_release, named) in [
            (
                "PRETTY_NAME=\"Debian GNU/Linux 13 (trixie)\"\nVERSION_ID=\"13\"\nID=debian\n",
                Some("-t trixie-backports linux-image-"),
            ),
            (
                "NAME=\"Ubuntu\"\nVERSION_ID=\"26.04\"\nID=ubuntu\nID_LIKE=debian\n",
                Some("from 26.10 on"),
            ),
            (
                "ID=linuxmint\nID_LIKE=\"ubuntu debian\"\nVERSION_ID=\"23\"\n",
                None,
            ),
            ("NAME=\"Arch Linux\"\nID=arch\n", None),
            ("ID=fedora\nVERSION_ID=44\n", None),
            ("", None),
        ] {
            std::fs::write(&file, os_release).unwrap();
            let ours = crate::runtime::newer_kernel(os_release);
            assert_eq!(ours.is_some(), named.is_some(), "{os_release}");
            if let (Some(way), Some(named)) = (&ours, named) {
                assert!(way.contains(named), "{way}");
            }
            let out = bash()
                .arg("-c")
                .arg(format!("set -euo pipefail\n{function}newer_kernel \"$1\""))
                .arg("way")
                .arg(&file)
                .output()
                .unwrap();
            assert!(out.status.success(), "{os_release}");
            let said = String::from_utf8(out.stdout).unwrap();
            assert_eq!(said.trim_end(), ours.unwrap_or_default(), "{os_release}");
        }
    }

    /// The installer's rule for vm.max_map_count is reims-ctl's, for a new VM of each kind of host:
    /// an x86-64 one, and arm64 ones of 4, 16 (Asahi's) and 64 KiB pages. Both ask for the same
    /// value, and neither asks where the limit has room.
    #[test]
    fn the_installers_max_map_count_is_reims_ctls_on_every_page_size() {
        use crate::runtime::{map_count_note, max_map_count};
        let script = include_str!("../../../scripts/install-ctl.sh");
        let function = script_function(script, "map_count_note");
        let note = |maps: u64, memory_mib: u64, arch: &str, page: u64| {
            let [maps, kib, page] = [maps, memory_mib * 1024, page].map(|n| n.to_string());
            let out = bash()
                .arg("-c")
                .arg(format!(
                    "set -euo pipefail\n{function}map_count_note \"$@\""
                ))
                .args(["note", &maps, &kib, arch, &page])
                .output()
                .unwrap();
            assert!(out.status.success(), "{out:?}");
            String::from_utf8(out.stdout).unwrap()
        };
        let (x86, arm64) = (Profile::Q35X86_64, Profile::VmappleArm64);
        for (arch, guest, page) in [
            ("x86_64", x86, 4096),
            ("aarch64", arm64, 4096),
            ("aarch64", arm64, 16_384),
            ("aarch64", arm64, 65_536),
        ] {
            // A host of 8, 16 and 64 GiB, whose new VM gets 4, 8 and 16.
            for (host_mib, vm_mib) in [(8192, 4096), (16_384, 8192), (65_536, 16_384)] {
                let on = format!("{arch}, {page}-byte pages, {vm_mib} MiB");
                let (want, raise) = max_map_count(vm_mib, guest, page);
                assert_eq!(note(want, host_mib, arch, page), "", "{on}");
                assert!(map_count_note(want, vm_mib, guest, page).is_none());
                for maps in [65_530, want - 1] {
                    let said = note(maps, host_mib, arch, page);
                    let ours = map_count_note(maps, vm_mib, guest, page);
                    assert_eq!(said.is_empty(), ours.is_none(), "{on}: {said}");
                    let Some(ours) = ours else { continue };
                    let raised = format!("sudo sysctl -w vm.max_map_count={raise},");
                    let past = |note: &str| {
                        let (_, rest) = note.split_once("past about ").unwrap();
                        rest.split(' ').next().unwrap().to_owned()
                    };
                    assert!(said.contains(&raised), "{on}: {said}");
                    assert!(ours.contains(&raised), "{on}: {ours}");
                    assert_eq!(past(&said), past(&ours), "{on}");
                }
            }
        }
    }

    /// On Windows the installer has Python write UTF-8 before it builds QEMU, whose configure
    /// prints the build's path: in Windows' code page it stops at a letter the page lacks, as a
    /// user's folder can have.
    #[test]
    fn the_installer_builds_on_windows_with_python_in_utf_8() {
        let dir = std::env::var_os("CARGO_MANIFEST_DIR")
            .expect("CARGO_MANIFEST_DIR: run the tests with cargo");
        let script = Path::new(&dir).join("../../scripts/install-ctl.sh");
        let text = std::fs::read_to_string(&script).unwrap();
        let at = |s: &str| text.find(s).unwrap_or_else(|| panic!("no {s}"));
        let set = at("\n  export PYTHONUTF8=1\nfi\n");
        assert!(set < at("\"${CONFIGURE[@]}\")") && set < at("\n  ninja -C \"$BUILD\" ||"));
        let windows = text[..set]
            .rfind("\nif [[ $WINDOWS == 1 ]]; then\n")
            .unwrap();
        assert!(
            !text[windows + 1..set].contains("\nfi\n"),
            "for Windows alone"
        );
    }

    /// The installer builds QEMU in an empty directory where the QEMU built there before no longer
    /// runs, and keeps the directory of one that runs, and one with no QEMU in it.
    #[cfg(unix)]
    #[test]
    fn the_installer_drops_a_build_whose_qemu_no_longer_runs() {
        let dir = std::env::var_os("CARGO_MANIFEST_DIR")
            .expect("CARGO_MANIFEST_DIR: run the tests with cargo");
        let script = Path::new(&dir).join("../../scripts/install-ctl.sh");
        let text = std::fs::read_to_string(&script).unwrap();
        assert!(text.contains("\n  drop_dead_build \"$BUILD\"\n"));
        let function = script_function(&text, "drop_dead_build");
        let env = crate::testenv::Env::new("dead-build");
        let build = env.root.join("qemu-build");
        let kept = || {
            let run = format!("set -euo pipefail\n{function}drop_dead_build \"$1\"");
            let out = bash().args(["-c", &run, "drop"]).arg(&build).status();
            assert!(out.unwrap().success());
            build.is_dir()
        };
        std::fs::create_dir_all(&build).unwrap();
        assert!(kept());
        let qemu = build.join("qemu-system-x86_64");
        crate::testenv::program(&qemu, "#!/bin/sh\n[ \"$1\" = --version ]\n");
        assert!(kept());
        crate::testenv::program(&qemu, "#!/bin/sh\nexit 127\n");
        assert!(!kept());
    }

    /// An install's QEMU build is the one `current` leads to, and of the older ones the three
    /// newest stay, and one a QEMU runs from, started as reims-ctl starts it, through `current`,
    /// which then led there; that one goes at the next install after its QEMU ended. The
    /// directory's name holds a space and letters outside ASCII, as a user's folder can, and a
    /// character cmd reads.
    #[test]
    fn an_install_takes_its_qemu_and_drops_old_builds_nothing_runs() {
        let env = crate::testenv::Env::new("take-qemu");
        let root = env.root.join("José & Łukasz").join("qemu");
        let bin = format!("bin/qemu-system-test{}", std::env::consts::EXE_SUFFIX);
        let build = |day: u32| root.join(format!("2026010{day}-000000-abc"));
        let make = |day: u32| {
            std::fs::create_dir_all(build(day).join("bin")).unwrap();
            std::fs::copy(std::env::current_exe().unwrap(), build(day).join(&bin)).unwrap();
            build(day)
        };
        let left = || -> Vec<u32> { (1..=6).filter(|d| build(*d).is_dir()).collect() };
        let current = || paths::real(&root.join("current"));

        make(2);
        take_qemu(&make(1)).unwrap();
        assert_eq!(current(), paths::real(&build(1)));
        let spawn = || {
            std::process::Command::new(root.join("current").join(&bin))
                .args(["--exact", "install::tests::idle_as_a_qemu"])
                .env("REIMS_CTL_TEST_IDLE", "1")
                .stdout(std::process::Stdio::null())
                .spawn()
        };
        // The copy is busy for as long as a process another test forked before its copy closed
        // holds it open, until that process execs: Linux refuses to exec it then (ETXTBSY).
        let mut tries = 0;
        let mut running = loop {
            match spawn() {
                Err(e) if e.kind() == std::io::ErrorKind::ExecutableFileBusy && tries < 200 => {
                    tries += 1;
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                r => break r.unwrap(),
            }
        };
        (3..=4).for_each(|day| drop(make(day)));
        let taken = take_qemu(&make(5));
        let (led, stayed) = (current(), left());
        let _ = running.kill();
        let _ = running.wait();
        taken.unwrap();
        assert_eq!(led, paths::real(&build(5)));
        assert_eq!(stayed, [1, 3, 4, 5]);
        // The build it runs already changes nothing, and a new one does.
        take_qemu(&build(5)).unwrap();
        assert_eq!(left(), [1, 3, 4, 5]);
        take_qemu(&make(6)).unwrap();
        assert_eq!(left(), [4, 5, 6]);
    }

    /// QEMU's configure gets the library's pkg-config directory first and the shell's own
    /// PKG_CONFIG_PATH after it (pull request 186): where pkg-config finds the host's libraries
    /// only through that variable (NixOS in a nix-shell), a configure handed the library's
    /// directory alone found no glib-2.0 and stopped. With none in the shell, the library's
    /// directory alone, with no empty entry. The script's configure line is the one after its
    /// "Configuring QEMU" message, run here with a configure that prints what it was handed.
    #[test]
    fn qemus_configure_keeps_the_shells_pkg_config_path_after_the_librarys() {
        let manifest = std::env::var_os("CARGO_MANIFEST_DIR")
            .expect("CARGO_MANIFEST_DIR: run the tests with cargo");
        let text =
            std::fs::read_to_string(Path::new(&manifest).join("../../scripts/install-ctl.sh"))
                .unwrap();
        let at = text
            .find("say \"Configuring QEMU\"\n")
            .expect("the script's configure step");
        let line = text[at..].lines().nth(1).expect("the configure line");
        assert!(line.contains("\"${CONFIGURE[@]}\""), "{line}");
        let configure = |shell: Option<&str>| {
            let mut bash = bash();
            bash.arg("-c")
                .arg(format!(
                    "set -euo pipefail\nBUILD=.\nPC=/dist/lib/pkgconfig\n\
                     CONFIGURE=(printenv PKG_CONFIG_PATH)\n{line}\n"
                ))
                .env("MSYSTEM", "CLANG64")
                .env("CHERE_INVOKING", "1");
            match shell {
                Some(path) => bash.env("PKG_CONFIG_PATH", path),
                None => bash.env_remove("PKG_CONFIG_PATH"),
            };
            let out = bash.output().unwrap();
            assert!(
                out.status.success(),
                "{}",
                String::from_utf8_lossy(&out.stderr)
            );
            String::from_utf8(out.stdout).unwrap()
        };
        assert_eq!(
            configure(Some("/nix/store/glib/lib/pkgconfig")),
            "/dist/lib/pkgconfig:/nix/store/glib/lib/pkgconfig\n"
        );
        assert_eq!(configure(None), "/dist/lib/pkgconfig\n");
    }

    /// On Windows every C and C++ part of an install builds with CLANG64's clang and llvm-ar,
    /// whatever compiler the environment names (bd239b6dd): a user's CC named Visual Studio's
    /// cl.exe, and SDL3's CMake build took it and stopped. The exports of the script's Windows
    /// toolchain block (the one that sets RUSTUP_TOOLCHAIN) run here over an environment that
    /// names cl.exe.
    #[test]
    fn a_windows_install_builds_c_with_clang_whatever_cc_names() {
        let manifest = std::env::var_os("CARGO_MANIFEST_DIR")
            .expect("CARGO_MANIFEST_DIR: run the tests with cargo");
        let text =
            std::fs::read_to_string(Path::new(&manifest).join("../../scripts/install-ctl.sh"))
                .unwrap();
        let start = text
            .find("if [[ $WINDOWS == 1 ]]; then\n  CHANNEL=")
            .expect("the script's Windows toolchain block");
        let end = start + text[start..].find("\nfi\n").expect("the block's end");
        // Its exports but RUSTUP_TOOLCHAIN's, each with the lines it goes on to.
        let mut exports = String::new();
        let mut going = false;
        for l in text[start..end].lines() {
            let export = l.trim_start().starts_with("export ") && !l.contains("RUSTUP_TOOLCHAIN");
            if going || export {
                exports.push_str(l);
                exports.push('\n');
                going = l.ends_with('\\');
            }
        }
        // Each variable, then its form for the Windows target, which cc-rs and the cmake crate take
        // first.
        let want: Vec<(String, &str)> = [
            ("CC", "clang"),
            ("CXX", "clang++"),
            ("AR", "llvm-ar"),
            ("CMAKE_GENERATOR", "MSYS Makefiles"),
        ]
        .into_iter()
        .flat_map(|(n, v)| {
            [
                (n.to_owned(), v),
                (format!("{n}_x86_64_pc_windows_gnullvm"), v),
            ]
        })
        .collect();
        let names: Vec<&str> = want.iter().map(|(n, _)| n.as_str()).collect();
        let print = format!(
            "for n in {}; do printf '%s=%s\\n' \"$n\" \"${{!n-}}\"; done\n",
            names.join(" ")
        );
        let mut bash = bash();
        bash.arg("-c")
            .arg(format!("set -euo pipefail\n{exports}{print}"))
            .env("MSYSTEM", "CLANG64")
            .env("CHERE_INVOKING", "1");
        for (n, _) in &want {
            bash.env(
                n,
                if n.starts_with("AR") {
                    "lib.exe"
                } else {
                    "cl.exe"
                },
            );
        }
        let out = bash.output().unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let said: String = want.iter().map(|(n, v)| format!("{n}={v}\n")).collect();
        assert_eq!(String::from_utf8(out.stdout).unwrap(), said);
    }

    /// The installer replaces nothing until both programs are built, the window after reims-ctl, and
    /// has the QEMU it built taken last, by the reims-ctl it installed: a build that stops leaves the
    /// install as it was, with the QEMU that matches it, and an open window that finds its file
    /// replaced starts again on the new reims-ctl.
    #[cfg(unix)]
    #[test]
    fn the_installer_replaces_nothing_until_all_is_built_and_links_its_qemu_last() {
        let dir = std::env::var_os("CARGO_MANIFEST_DIR")
            .expect("CARGO_MANIFEST_DIR: run the tests with cargo");
        let text =
            std::fs::read_to_string(Path::new(&dir).join("../../scripts/install-ctl.sh")).unwrap();
        let start = text.find("\nsay \"Installing reims-ctl and").unwrap();
        let end = text.find("\n# check_note BIN").unwrap();
        let installs = &text[start..end];
        let functions: String = ["set_aside", "put_back", "replacing"]
            .iter()
            .map(|f| script_function(&text, f))
            .collect();
        // Runs the installer's step over an earlier install, with a cargo that stops at `stops`:
        // what was built, installed and run, in order, and the programs left.
        let run = |stops: &str| {
            let env = crate::testenv::Env::new("install-order");
            let d = &env.root;
            std::fs::create_dir_all(d.join("bin")).unwrap();
            for program in ["reims-ctl", "reims-ctl-gui"] {
                let old = format!(
                    "#!/bin/sh\necho \"old {program} $1\" >>{0}/log\n",
                    crate::testenv::sh(d)
                );
                crate::testenv::program(&d.join("bin").join(program), &old);
            }
            let cargo = format!(
                r#"#!/bin/sh
for last; do :; done
did="$1 $(basename "${{last%/Cargo.toml}}")"
echo "$did" >>{0}/log
[ "$did" != '{stops}' ] || exit 101
[ "$1" = install ] || exit 0
program=$(basename "$last")
printf '#!/bin/sh\necho "new %s $1 $5" >>"%s"\n' "$program" {0}/log >{0}/bin/"$program"
chmod +x {0}/bin/"$program"
"#,
                crate::testenv::sh(d)
            );
            std::fs::create_dir_all(d.join("path")).unwrap();
            crate::testenv::program(&d.join("path/cargo"), &cargo);
            let body = format!(
                "set -euo pipefail\nPATH={0}/path:$PATH CARGO_INSTALL_ROOT={0} ROOT={0}\n\
                 CACHE={0} BUILDS={0} DATA={0} QEMU_DIR={0}/qemu/new COMMIT=c\n\
                 WINDOWS=0 EXE=\nsay() {{ :; }}\nshown() {{ echo \"$1\"; }}\ndie() {{ exit 1; }}\n\
                 letters_fit() {{ :; }}\n{functions}{installs}",
                crate::testenv::sh(d)
            );
            let out = bash().args(["-c", &body]).output().unwrap();
            let log = std::fs::read_to_string(d.join("log")).unwrap();
            let kept = std::fs::read_to_string(d.join("bin/reims-ctl"))
                .unwrap()
                .contains("old reims-ctl");
            let log: Vec<String> = log.lines().map(str::to_string).collect();
            (out.status.success(), log, kept)
        };
        let qemu = |log: &[String]| {
            log.iter()
                .filter(|l| l.contains("__record-install"))
                .count()
        };

        let (done, log, _) = run("");
        assert!(done, "{log:?}");
        assert_eq!(log.len(), 4, "{log:?}");
        assert_eq!(
            log[..3],
            [
                "build reims-ctl-gui",
                "install reims-ctl",
                "install reims-ctl-gui"
            ]
        );
        assert!(
            log[3].starts_with("new reims-ctl __record-install") && log[3].ends_with("/qemu/new"),
            "{log:?}"
        );
        for stops in ["build reims-ctl-gui", "install reims-ctl"] {
            let (done, log, kept) = run(stops);
            assert!(!done && kept, "{stops}: {log:?}");
            assert_eq!(qemu(&log), 0, "{stops}: {log:?}");
        }
    }

    /// Runs `body` in bash with the installer's `set_aside` and `put_back` defined, in `dir`;
    /// returns its standard output.
    fn with_set_aside(dir: &Path, body: &str) -> String {
        let manifest = std::env::var_os("CARGO_MANIFEST_DIR")
            .expect("CARGO_MANIFEST_DIR: run the tests with cargo");
        let text =
            std::fs::read_to_string(Path::new(&manifest).join("../../scripts/install-ctl.sh"))
                .unwrap();
        let functions: String = ["set_aside", "put_back"]
            .iter()
            .map(|f| script_function(&text, f))
            .collect();
        let out = bash()
            .arg("-c")
            .arg(format!("set -euo pipefail\n{functions}{body}"))
            .current_dir(dir)
            // On Windows, MSYS2's bash, as the installer runs in.
            .env("MSYSTEM", "CLANG64")
            .env("CHERE_INVOKING", "1")
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout).unwrap()
    }

    /// The installer's set-aside of a program it is about to install over: the program renamed
    /// to the first free `NAME.old-N` and a copy of it left at its path; after the install, the
    /// original put back where the install failed and left the copy or nothing, and kept aside
    /// where it wrote a new program; nothing for a program not installed yet.
    #[test]
    fn the_installer_sets_a_program_aside_and_puts_it_back_where_the_install_wrote_none() {
        let d = std::env::temp_dir().join(format!("reims-ctl-aside-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let read = |n: &str| std::fs::read_to_string(d.join(n)).ok();
        std::fs::write(d.join("prog.exe"), "one").unwrap();

        // An install that failed and left the copy: the original goes back.
        assert_eq!(with_set_aside(&d, "set_aside prog.exe"), "prog.exe.old-0");
        assert_eq!(read("prog.exe").as_deref(), Some("one"));
        assert_eq!(read("prog.exe.old-0").as_deref(), Some("one"));
        with_set_aside(&d, "put_back prog.exe prog.exe.old-0");
        assert_eq!(read("prog.exe").as_deref(), Some("one"));
        assert_eq!(read("prog.exe.old-0"), None);

        // An install that wrote a new program: the original stays aside, for a start to remove.
        let aside = with_set_aside(
            &d,
            "a=$(set_aside prog.exe); echo two >prog.exe; \
             put_back prog.exe \"$a\"; printf %s \"$a\"",
        );
        assert_eq!(aside, "prog.exe.old-0");
        assert_eq!(read("prog.exe").as_deref(), Some("two\n"));
        assert_eq!(read("prog.exe.old-0").as_deref(), Some("one"));

        // An install that removed the program and failed: the original goes back, under the next
        // free name while the last is still aside.
        let aside = with_set_aside(
            &d,
            "a=$(set_aside prog.exe); rm prog.exe; \
             put_back prog.exe \"$a\"; printf %s \"$a\"",
        );
        assert_eq!(aside, "prog.exe.old-1");
        assert_eq!(read("prog.exe").as_deref(), Some("two\n"));
        assert_eq!(read("prog.exe.old-1"), None);
        assert_eq!(read("prog.exe.old-0").as_deref(), Some("one"));

        // A program not installed yet: nothing set aside.
        assert_eq!(with_set_aside(&d, "set_aside none.exe"), "");
        assert!(!d.join("none.exe").exists());
        let _ = std::fs::remove_dir_all(&d);
    }

    /// install.ps1 started in an MSYS2 or Git Bash shell gives the installer's bash PWD in
    /// Windows' form (P:/reims-vgpu), which bash keeps: the installer finds its checkout as it
    /// does without one, and does not refuse it for a colon.
    #[cfg(windows)]
    #[test]
    fn the_installer_finds_its_checkout_where_pwd_has_windows_form() {
        let manifest = std::env::var_os("CARGO_MANIFEST_DIR")
            .expect("CARGO_MANIFEST_DIR: run the tests with cargo");
        let text =
            std::fs::read_to_string(Path::new(&manifest).join("../../scripts/install-ctl.sh"))
                .unwrap();
        let start = text.find("\nset -euo pipefail\n").expect("its options") + 1;
        let root = start + text[start..].find("\nROOT=").expect("its checkout") + 1;
        let end = root + text[root..].find('\n').expect("the line's end") + 1;
        let d = std::env::temp_dir().join(format!("reims-ctl-pwd-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("scripts")).unwrap();
        std::fs::write(
            d.join("scripts/root.sh"),
            format!("{}printf %s \"$ROOT\"\n", &text[start..end]),
        )
        .unwrap();
        let root = |pwd: Option<String>| {
            let mut bash = bash();
            bash.args(["-lc", "bash scripts/root.sh"])
                .current_dir(&d)
                .env("MSYSTEM", "CLANG64")
                .env("CHERE_INVOKING", "1");
            match pwd {
                Some(pwd) => bash.env("PWD", pwd),
                None => bash.env_remove("PWD"),
            };
            let out = bash.output().unwrap();
            assert!(
                out.status.success(),
                "{}",
                String::from_utf8_lossy(&out.stderr)
            );
            String::from_utf8(out.stdout).unwrap()
        };
        let want = root(None);
        assert!(want.starts_with('/') && !want.contains(':'), "{want}");
        let windows = d.to_str().unwrap();
        assert_eq!(root(Some(windows.to_owned())), want);
        assert_eq!(root(Some(windows.replace('\\', "/"))), want);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Windows refuses to replace a running program's file on NTFS, as cargo install renames its
    /// new build over it ("Access is denied"; a ReFS Dev Drive allows it), and lets the
    /// installer's set-aside rename it: the install then replaces the copy, the running program
    /// keeps running the file set aside, and a start removes that file once the program has
    /// ended.
    #[cfg(windows)]
    #[test]
    fn a_running_program_set_aside_on_windows_is_replaced_and_removed_once_it_ends() {
        let d = std::env::temp_dir().join(format!("reims-ctl-aside-win-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let prog = d.join("reims-ctl.exe");
        std::fs::copy(std::env::current_exe().unwrap(), &prog).unwrap();
        let mut running = std::process::Command::new(&prog)
            .args(["--exact", "install::tests::idle_as_a_qemu"])
            .env("REIMS_CTL_TEST_IDLE", "1")
            .stdout(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let aside = with_set_aside(&d, "set_aside reims-ctl.exe");
        // cargo install's rename of its new build over the program.
        let new = d.join("reims-ctl.exe.new");
        std::fs::write(&new, "new").unwrap();
        let replaced = std::fs::rename(&new, &prog);
        with_set_aside(&d, &format!("put_back reims-ctl.exe {aside}"));
        let kept = std::fs::read(&prog).ok();
        // The file set aside is the one the program runs: on NTFS, the same rename over it is
        // refused.
        let control = d.join("control.exe");
        std::fs::write(&control, "control").unwrap();
        let refused = std::fs::rename(&control, d.join(&aside));
        crate::update::remove_set_aside(&d);
        let still_running = running.try_wait().unwrap().is_none();
        let _ = running.kill();
        let _ = running.wait();
        // Windows lets go of an ended program's file a moment after the process ends.
        let start = std::time::Instant::now();
        while d.join(&aside).exists() && start.elapsed() < std::time::Duration::from_secs(10) {
            crate::update::remove_set_aside(&d);
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        let aside_after = d.join(&aside).exists();
        let _ = std::fs::remove_dir_all(&d);
        if let Err(e) = &refused {
            assert_eq!(e.kind(), std::io::ErrorKind::PermissionDenied, "{e}");
        }
        assert_eq!(aside, "reims-ctl.exe.old-0");
        replaced.unwrap();
        assert_eq!(kept.as_deref(), Some(&b"new"[..]));
        assert!(still_running, "the set-aside ended the running program");
        assert!(!aside_after);
    }

    /// The installer's --skip-qemu keeps the installed QEMU: with none installed it ends at
    /// once, before it builds or installs anything, saying what to do. On a host reims-ctl has
    /// no VMs for (an Intel Mac) it ends before that, saying where it runs them.
    #[test]
    fn the_installer_skips_qemu_only_where_one_is_installed() {
        let dir = std::env::var_os("CARGO_MANIFEST_DIR")
            .expect("CARGO_MANIFEST_DIR: run the tests with cargo");
        let script = Path::new(&dir).join("../../scripts/install-ctl.sh");
        let root = std::env::temp_dir().join(format!("reims-ctl-skip-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let out = bash()
            .arg(&script)
            .arg("--skip-qemu")
            .env("XDG_DATA_HOME", root.join("data"))
            .env("XDG_CACHE_HOME", root.join("cache"))
            // On Windows the script runs in MSYS2's CLANG64 shell, which builds QEMU there.
            .env("MSYSTEM", "CLANG64")
            .stdin(std::process::Stdio::null())
            .output()
            .unwrap();
        let _ = std::fs::remove_dir_all(&root);
        let err = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "{err}");
        if cfg!(any(
            all(any(target_os = "linux", windows), target_arch = "x86_64"),
            all(
                any(target_os = "linux", target_os = "macos"),
                target_arch = "aarch64"
            )
        )) {
            assert!(
                err.contains("--skip-qemu keeps the installed QEMU, and none is installed")
                    && err.contains("run this without --skip-qemu, which builds it"),
                "{err}"
            );
        } else {
            assert!(err.contains(crate::host::UNSUPPORTED), "{err}");
        }
    }

    /// What the installer says of the QEMU build --skip-qemu keeps: nothing where it was built
    /// from what this checkout builds it from, which a change to reims-ctl alone leaves as it
    /// was; else that QEMU or the library changed since its commit, or that the checkout lacks
    /// that commit.
    #[test]
    fn the_installer_says_when_the_qemu_it_keeps_is_not_this_checkouts() {
        let dir = std::env::var_os("CARGO_MANIFEST_DIR")
            .expect("CARGO_MANIFEST_DIR: run the tests with cargo");
        let text =
            std::fs::read_to_string(Path::new(&dir).join("../../scripts/install-ctl.sh")).unwrap();
        let function = script_function(&text, "kept_qemu");
        let repo = std::env::temp_dir().join(format!("reims-ctl-kept-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&repo);
        let git = |args: &[&str]| {
            let out = crate::update::git_command(&repo)
                .args([
                    "-c",
                    "user.name=t",
                    "-c",
                    "user.email=t@t",
                    "-c",
                    "commit.gpgsign=false",
                ])
                .args(args)
                .output()
                .unwrap();
            assert!(out.status.success(), "{args:?}: {out:?}");
            String::from_utf8_lossy(&out.stdout).trim().to_string()
        };
        let commit = |file: &str| {
            let path = repo.join(file);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            let text = std::fs::read_to_string(&path).unwrap_or_default();
            std::fs::write(&path, text + "x\n").unwrap();
            git(&["add", file]);
            git(&["commit", "-q", "-m", file]);
            git(&["rev-parse", "--short", "HEAD"])
        };
        std::fs::create_dir_all(&repo).unwrap();
        git(&["init", "-q"]);
        commit("vendor/qemu/configure");
        let built = commit("crates/reims-vgpu/src/lib.rs");
        commit("crates/reims-ctl/src/main.rs");
        commit("docs/qemu.md");
        let kept = |build: &str| {
            let mut bash = bash();
            for v in crate::update::GIT_REPOSITORY_ENV {
                bash.env_remove(v);
            }
            let out = bash
                .arg("-c")
                .arg(format!("set -euo pipefail\n{function}kept_qemu \"$1\""))
                .arg("kept")
                .arg(format!("/data/reims-ctl/qemu/{build}"))
                .env("ROOT", &repo)
                .output()
                .unwrap();
            assert!(out.status.success(), "{out:?}");
            String::from_utf8(out.stdout).unwrap()
        };
        let this = kept(&format!("20261107-120000-{built}"));
        let unknown = kept("20261107-120000-0000000");
        commit("crates/reims-vgpu/src/lib.rs");
        let changed = kept(&format!("20261107-120000-{built}"));
        let _ = std::fs::remove_dir_all(&repo);
        assert_eq!(this, "");
        assert_eq!(
            unknown,
            "the installed QEMU was built at 0000000, which this checkout does not have: run this \
             without --skip-qemu to build this checkout's\n"
        );
        assert_eq!(
            changed,
            format!(
                "the installed QEMU was built at {built}, and QEMU or the library it links changed \
                 since: run this without --skip-qemu to build this checkout's\n"
            )
        );
    }

    /// What the installer says where vendor/qemu has another commit checked out than the one the
    /// checkout's commit names (its `qemu_moved`), as a git pull by hand leaves it: both commits,
    /// and how to check out the named one, from which QEMU builds otherwise; nothing where they
    /// are one.
    #[test]
    fn the_installer_says_when_vendor_qemu_is_not_the_checkouts_commit() {
        let dir = std::env::var_os("CARGO_MANIFEST_DIR")
            .expect("CARGO_MANIFEST_DIR: run the tests with cargo");
        let text =
            std::fs::read_to_string(Path::new(&dir).join("../../scripts/install-ctl.sh")).unwrap();
        let function = script_function(&text, "qemu_moved");
        let d = crate::testenv::git_dir().join(format!("reims-ctl-moved-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let (qemu, repo) = (d.join("qemu"), d.join("repo"));
        for r in [&qemu, &repo] {
            std::fs::create_dir_all(r).unwrap();
            scratch_git(r, &["init", "-q"]);
        }
        let named = scratch_commit(&qemu, "configure", "one");
        let other = scratch_commit(&qemu, "configure", "two");
        // The checkout names the first commit, which its vendor/qemu has checked out.
        let q = qemu.to_str().unwrap();
        scratch_git(&repo, &["submodule", "add", "-q", q, "vendor/qemu"]);
        scratch_git(&repo.join("vendor/qemu"), &["checkout", "-q", &named]);
        scratch_git(&repo, &["add", "vendor/qemu"]);
        scratch_git(&repo, &["commit", "-q", "-m", "qemu"]);
        let moved = || {
            let mut bash = bash();
            for v in crate::update::GIT_REPOSITORY_ENV {
                bash.env_remove(v);
            }
            let out = bash
                .arg("-c")
                .arg(format!("set -euo pipefail\n{function}qemu_moved"))
                .env("ROOT", &repo)
                .output()
                .unwrap();
            assert!(out.status.success(), "{out:?}");
            String::from_utf8(out.stdout).unwrap()
        };
        let same = moved();
        scratch_git(&repo.join("vendor/qemu"), &["checkout", "-q", &other]);
        let after = moved();
        let _ = std::fs::remove_dir_all(&d);
        assert_eq!(same, "");
        let (n, o) = (&named[..10], &other[..10]);
        assert_eq!(
            after,
            format!(
                "vendor/qemu has {o} checked out, and this checkout names {n}: QEMU builds from \
                 {o} (git submodule update vendor/qemu checks out {n})\n"
            )
        );
    }

    /// On every host the installer refuses a checkout whose path QEMU's build refuses before it
    /// installs or builds anything.
    #[test]
    fn the_installer_refuses_a_checkout_in_a_folder_with_a_space_first() {
        let dir = std::env::var_os("CARGO_MANIFEST_DIR")
            .expect("CARGO_MANIFEST_DIR: run the tests with cargo");
        let text =
            std::fs::read_to_string(Path::new(&dir).join("../../scripts/install-ctl.sh")).unwrap();
        let check = "if [[ $SKIP_QEMU == 0 ]]; then\n  refused=\"$(checkout_refused)\"\n";
        assert!(text.find(check).unwrap() < text.find("--- dependencies\n").unwrap());
        let functions =
            ["shown", "letters_fit", "checkout_refused"].map(|n| script_function(&text, n));
        let refused = |root: &str| {
            let out = bash()
                .arg("-c")
                .arg(format!(
                    "set -euo pipefail\n{}checkout_refused",
                    functions.concat()
                ))
                .env("ROOT", root)
                .env("WINDOWS", "0")
                .output()
                .unwrap();
            assert!(out.status.success(), "{out:?}");
            String::from_utf8(out.stdout).unwrap()
        };
        assert_eq!(refused("/home/u/reims-vgpu"), "");
        for root in ["/home/u/my code/reims-vgpu", "/home/u/a:b/reims-vgpu"] {
            let said = refused(root);
            assert!(
                said.starts_with(&format!(
                    "the checkout's path, {root}, has a space or a colon"
                )),
                "{said}"
            );
            assert!(
                said.contains("into a folder without spaces or colons"),
                "{said}"
            );
        }
    }

    /// On Windows the installer builds nothing in a folder with a letter that Windows' code page
    /// lacks, as a user's folder can have: some programs of QEMU's build read their arguments in
    /// that page. It refuses such a checkout, and QEMU, reims-ctl and reims-util then build in the
    /// checkout, not in the cache. A letter the page has, and every path off Windows, is taken.
    #[test]
    fn the_installer_builds_in_no_folder_with_a_letter_the_code_page_lacks() {
        let dir = std::env::var_os("CARGO_MANIFEST_DIR")
            .expect("CARGO_MANIFEST_DIR: run the tests with cargo");
        let text =
            std::fs::read_to_string(Path::new(&dir).join("../../scripts/install-ctl.sh")).unwrap();
        let functions =
            ["shown", "letters_fit", "checkout_refused"].map(|n| script_function(&text, n));
        let builds = text.find("\nBUILDS=\"$CACHE\"\n").unwrap();
        let builds = &text[builds
            ..text
                .find("\nif [[ $SKIP_QEMU == 0 ]]; then\n  say")
                .unwrap()];
        // PowerShell's answer for the code page 1252.
        let page = "powershell.exe() { [[ $FOLDER != *Ł* && $FOLDER != *太* ]]; }";
        let run = |windows: &str, user: &str| {
            let out = bash()
                .arg("-c")
                .arg(format!(
                    "set -euo pipefail\ncygpath() {{ echo \"${{!#}}\"; }}\n{page}\n{}\
                     refused=$(checkout_refused)\necho \"${{refused:+refused}}\"\n{builds}\n\
                     echo \"$BUILDS|$QEMU_BUILDS\"",
                    functions.concat()
                ))
                .env("ROOT", format!("/c/Users/{user}/reims-vgpu"))
                .env("CACHE", format!("/c/Users/{user}/.cache"))
                .env("TARGET", "/c/reims-vgpu/target")
                .env("WINDOWS", windows)
                .output()
                .unwrap();
            assert!(out.status.success(), "{out:?}");
            String::from_utf8(out.stdout).unwrap()
        };
        let cache = |user: &str| format!("/c/Users/{user}/.cache");
        let target = "/c/reims-vgpu/target";
        for (windows, user) in [("1", "Jose"), ("1", "José"), ("0", "José-Łukasz")] {
            let c = cache(user);
            assert_eq!(run(windows, user), format!("\n{c}|{c}\n"));
        }
        for user in ["José-Łukasz", "太郎"] {
            assert_eq!(run("1", user), format!("refused\n{target}|{target}\n"));
        }
        // A space moves QEMU's build alone, as before.
        let user = "First Last";
        assert_eq!(
            run("1", user),
            format!("refused\n{}|{target}\n", cache(user))
        );
        let used = text
            .matches("CARGO_TARGET_DIR=\"$BUILDS/ctl-target\" cargo install")
            .count();
        assert_eq!(used, 1, "reims-ctl");
        assert!(text.contains("|| export CARGO_TARGET_DIR=\"$(cygpath -w \"$BUILDS\")\"\n"));
    }

    /// On Windows the installer builds nothing with an apostrophe in a path of its build, which
    /// rustc does not escape in the file it gives the linker its arguments in: it names the first
    /// such folder before it installs anything, as install.ps1 does. Off Windows it takes them all.
    #[test]
    fn the_installer_refuses_a_folder_with_an_apostrophe_first_on_windows() {
        let dir = std::env::var_os("CARGO_MANIFEST_DIR")
            .expect("CARGO_MANIFEST_DIR: run the tests with cargo");
        let read = |f: &str| {
            std::fs::read_to_string(Path::new(&dir).join("../../scripts").join(f)).unwrap()
        };
        let (sh, ps1) = (read("install-ctl.sh"), read("install.ps1"));
        let check = "\nrefused=\"$(apostrophe_refused)\"\n[[ -z $refused ]] || die \"$refused\"\n";
        assert!(sh.find(check).unwrap() < sh.find("--- dependencies\n").unwrap());
        let check = "\n$refused = Get-ApostropheFolder ";
        assert!(ps1.find(check).unwrap() < ps1.find("\n# 1. MSYS2 and Git").unwrap());
        let why = " has an apostrophe in its path, and Rust can't build there on Windows: ";
        let advice = |text: &str| {
            let said = &text[text.find(why).expect(why)..];
            said[..said.find('"').unwrap()].to_string()
        };
        assert_eq!(advice(&sh), advice(&ps1));
        let function = script_function(&sh, "apostrophe_refused");
        let run = |windows: &str, home: &str, moved: &[(&str, &str)]| {
            let mut c = bash();
            for v in ["RUSTUP_HOME", "CARGO_HOME", "CARGO_TARGET_DIR"] {
                c.env_remove(v);
            }
            let out = c
                .arg("-c")
                .arg(format!(
                    "set -euo pipefail\nshown() {{ printf '%s' \"$1\"; }}\n{function}\
                     apostrophe_refused"
                ))
                .env("USER_HOME", home)
                .env("CACHE", "/c/cache/reims-ctl")
                .env("ROOT", "/c/reims-vgpu")
                .env("WINDOWS", windows)
                .envs(moved.iter().copied())
                .output()
                .unwrap();
            assert!(out.status.success(), "{out:?}");
            String::from_utf8(out.stdout).unwrap()
        };
        let (plain, odd) = ("/c/Users/José Brien", "/c/Users/O'Brien");
        let away = [("RUSTUP_HOME", "/c/rustup"), ("CARGO_HOME", "/c/cargo")];
        assert_eq!(run("1", plain, &[]), "");
        assert_eq!(run("0", odd, &[]), "");
        assert_eq!(run("1", odd, &away), "");
        let named = |dir: &str| format!("{dir}{}\n", advice(&sh));
        assert_eq!(run("1", odd, &[]), named("/c/Users/O'Brien/.rustup"));
        assert_eq!(run("1", odd, &away[..1]), named("/c/Users/O'Brien/.cargo"));
        for v in ["CACHE", "CARGO_TARGET_DIR", "ROOT"] {
            assert_eq!(run("1", plain, &[(v, "/d/it's")]), named("/d/it's"), "{v}");
        }
    }

    /// Where install.ps1 clones: a folder the build takes, one with no space, no apostrophe and no
    /// letter that Windows' code page lacks; and one at the drive's root, where Windows lets every user write,
    /// is made the user's alone, a folder that is there too.
    #[cfg(windows)]
    #[test]
    fn install_ps1_clones_where_the_build_can_read_and_no_other_user_can_write() {
        let dir = std::env::var_os("CARGO_MANIFEST_DIR")
            .expect("CARGO_MANIFEST_DIR: run the tests with cargo");
        let ps1 =
            std::fs::read_to_string(Path::new(&dir).join("../../scripts/install.ps1")).unwrap();
        let folder = std::env::temp_dir().join(format!("reims-ctl-ps1-own-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        let functions = ["Die", "Test-BuildPath", "Protect-Folder"].map(|n| ps_function(&ps1, n));
        // U+1F600 is in no code page but UTF-8's, and ASCII is in each.
        let out = powershell()
            .arg("-Command")
            .arg(format!(
                "$ErrorActionPreference = 'Stop'; {}\
                 $page = [int](Get-ItemProperty \
                 'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\Nls\\CodePage').ACP; \
                 foreach ($n in 'First', 'First Last', 'O''Brien', [char]::ConvertFromUtf32(0x1F600)) \
                 {{ Test-BuildPath \"C:\\Users\\$n\\reims-vgpu\" }}; $page -eq 65001; \
                 foreach ($i in 1, 2) {{ Protect-Folder $env:T_FOLDER; \
                 $acl = Get-Acl -LiteralPath $env:T_FOLDER; $acl.AreAccessRulesProtected; \
                 @($acl.Access).Count }}",
                functions.concat()
            ))
            .env("T_FOLDER", &folder)
            .output()
            .unwrap();
        let _ = std::fs::remove_dir_all(&folder);
        assert!(out.status.success(), "{out:?}");
        let said = String::from_utf8(out.stdout).unwrap();
        let said: Vec<_> = said.split_whitespace().collect();
        assert_eq!(said[..3], ["True", "False", "False"]);
        assert_eq!(said[3], said[4], "only UTF-8 has the fourth's letter");
        assert_eq!(said[5..], ["True", "3", "True", "3"]);
    }

    /// A fetch of vendor/qemu stopped while git wrote its files, as by Ctrl-C, leaves some of them
    /// and no index: the installer sees that, though `configure` is there, and its next fetch
    /// writes every file, where git without --force refuses to write over the ones that are.
    #[test]
    fn the_installer_finishes_an_interrupted_fetch_of_vendor_qemu() {
        let dir = std::env::var_os("CARGO_MANIFEST_DIR")
            .expect("CARGO_MANIFEST_DIR: run the tests with cargo");
        let text =
            std::fs::read_to_string(Path::new(&dir).join("../../scripts/install-ctl.sh")).unwrap();
        assert!(text.contains("vendor/qemu/configure\" ]] || qemu_half_fetched; then"));
        let functions = ["qemu_half_fetched", "fetch_qemu"].map(|n| script_function(&text, n));
        let d = crate::testenv::git_dir().join(format!("reims-ctl-half-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let (qemu, repo) = (d.join("qemu"), d.join("repo"));
        for r in [&qemu, &repo] {
            std::fs::create_dir_all(r).unwrap();
            scratch_git(r, &["init", "-q"]);
        }
        scratch_commit(&qemu, "configure", "one");
        let named = scratch_commit(&qemu, "meson.build", "two");
        let later = scratch_commit(&qemu, "configure", "three");
        let q = qemu.to_str().unwrap();
        scratch_git(&repo, &["submodule", "add", "-q", q, "vendor/qemu"]);
        let source = repo.join("vendor/qemu");
        scratch_git(&source, &["checkout", "-q", &named]);
        scratch_git(&repo, &["add", "vendor/qemu"]);
        scratch_git(&repo, &["commit", "-q", "-m", "qemu"]);
        let bash = |script: &str| {
            let mut bash = bash();
            for v in crate::update::GIT_REPOSITORY_ENV {
                bash.env_remove(v);
            }
            let [half, fetch] = &functions;
            bash.arg("-c")
                .arg(format!(
                    "set -euo pipefail\ndie() {{ echo \"$*\" >&2; exit 1; }}\n{half}{fetch}{script}"
                ))
                .env("ROOT", &repo)
                .env("GIT_ALLOW_PROTOCOL", "file")
                .output()
                .unwrap()
        };
        let half = || bash("qemu_half_fetched").status.success();
        let whole = half();
        // As git is stopped in a first fetch: on the remote's own commit, with no index yet.
        scratch_git(&source, &["checkout", "-q", &later]);
        std::fs::remove_file(repo.join(".git/modules/vendor/qemu/index")).unwrap();
        std::fs::remove_file(source.join("meson.build")).unwrap();
        let stopped = half();
        let fetched = bash("fetch_qemu");
        let after = half();
        let files = ["configure", "meson.build"].map(|f| std::fs::read_to_string(source.join(f)));
        let _ = std::fs::remove_dir_all(&d);
        assert_eq!((whole, stopped, after), (false, true, false));
        assert!(fetched.status.success(), "{fetched:?}");
        assert_eq!(files.map(|f| f.unwrap().trim().to_string()), ["one", "two"]);
    }

    /// The PowerShell install.ps1 runs in: on Windows, Windows PowerShell, by its path, which a
    /// new PowerShell window runs `irm ... | iex` in; elsewhere PowerShell 7, pwsh, from PATH,
    /// for the tests ignored there. git in it works on the repository each test names alone.
    fn powershell() -> std::process::Command {
        #[cfg(windows)]
        let program = {
            let root = std::env::var_os("SystemRoot").unwrap_or_else(|| r"C:\Windows".into());
            Path::new(&root).join(r"System32\WindowsPowerShell\v1.0\powershell.exe")
        };
        #[cfg(not(windows))]
        let program = PathBuf::from("pwsh");
        let mut c = std::process::Command::new(program);
        c.args([
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
        ]);
        for v in crate::update::GIT_REPOSITORY_ENV {
            c.env_remove(v);
        }
        c.stdin(std::process::Stdio::null());
        c
    }

    /// The PowerShell function `name` of scripts/install.ps1, as the script defines it: its one
    /// line, or its lines to the first `}` that starts a line.
    fn ps_function(script: &str, name: &str) -> String {
        let start = script.find(&format!("\nfunction {name}(")).expect(name) + 1;
        let line = script[start..].find('\n').expect(name) + 1;
        let len = if script[start..start + line].trim_end().ends_with('}') {
            line
        } else {
            script[start..].find("\n}\n").expect(name) + 3
        };
        script[start..start + len].to_string()
    }

    /// install.ps1's run of install-ctl.sh (`Invoke-InstallCtl`) starts it in the checkout with
    /// its options, where the checkout's folder holds letters outside ASCII, one of them in few
    /// code pages, a space and an apostrophe, as a user's folder can. Here the script is a
    /// stand-in that writes a file where it runs.
    #[test]
    #[cfg_attr(
        not(windows),
        ignore = "runs install.ps1's PowerShell, which Windows has: elsewhere run it with \
                  --ignored where pwsh is on PATH"
    )]
    fn install_ps1_runs_the_installer_in_a_folder_with_letters_outside_ascii() {
        let dir = std::env::var_os("CARGO_MANIFEST_DIR")
            .expect("CARGO_MANIFEST_DIR: run the tests with cargo");
        let ps1 =
            std::fs::read_to_string(Path::new(&dir).join("../../scripts/install.ps1")).unwrap();
        assert!(
            ps1.is_ascii(),
            "Windows PowerShell reads a file with no mark in the code page"
        );
        let root = std::env::temp_dir().join(format!("reims-ctl-ps1-run-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let checkout = root.join("José O'Łukasz");
        std::fs::create_dir_all(checkout.join("scripts")).unwrap();
        crate::testenv::program(
            &checkout.join("scripts/install-ctl.sh"),
            "#!/bin/sh\nprintf '%s\\n' \"$@\" > ran\n",
        );
        let out = powershell()
            .arg("-Command")
            .arg(format!(
                "{}Invoke-InstallCtl $env:T_BASH $env:T_CHECKOUT ' --yes --update'; \
                 exit $LASTEXITCODE",
                ps_function(&ps1, "Invoke-InstallCtl")
            ))
            .env("T_BASH", bash().get_program())
            .env("T_CHECKOUT", &checkout)
            .env("MSYSTEM", "CLANG64")
            .output()
            .unwrap();
        let ran = std::fs::read_to_string(checkout.join("ran"));
        let _ = std::fs::remove_dir_all(&root);
        assert!(out.status.success(), "{out:?}");
        assert_eq!(ran.unwrap(), "--yes\n--update\n");
    }

    /// git in `dir`, as a test makes a repository there, its output trimmed.
    fn scratch_git(dir: &Path, args: &[&str]) -> String {
        let out = crate::update::git_command(dir)
            .args(["-c", "user.name=t", "-c", "user.email=t@t"])
            .args([
                "-c",
                "commit.gpgsign=false",
                "-c",
                "protocol.file.allow=always",
            ])
            .args(args)
            .output()
            .unwrap();
        assert!(out.status.success(), "{args:?}: {out:?}");
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    }

    /// Commits `text` as `file` in `dir`, giving the commit.
    fn scratch_commit(dir: &Path, file: &str, text: &str) -> String {
        let path = dir.join(file);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
        scratch_git(dir, &["add", file]);
        scratch_git(dir, &["commit", "-q", "-m", file]);
        scratch_git(dir, &["rev-parse", "HEAD"])
    }

    /// In `d`: `origin`, a repository whose master holds scripts/install-ctl.sh, this tree's
    /// scripts/install.ps1, a Cargo.lock, a file and vendor/qemu, a submodule of `qemu` in `d`
    /// at the first of its two commits; and `clone`, a clone of that master with vendor/qemu
    /// checked out, as install.ps1 and install-ctl.sh leave one. Gives the two and qemu's two
    /// commits.
    fn scratch_clone(d: &Path) -> (PathBuf, PathBuf, String, String) {
        let dir = std::env::var_os("CARGO_MANIFEST_DIR")
            .expect("CARGO_MANIFEST_DIR: run the tests with cargo");
        let ps1 =
            std::fs::read_to_string(Path::new(&dir).join("../../scripts/install.ps1")).unwrap();
        let _ = std::fs::remove_dir_all(d);
        let (qemu, origin, clone) = (d.join("qemu"), d.join("origin"), d.join("clone"));
        for r in [&qemu, &origin] {
            std::fs::create_dir_all(r).unwrap();
            scratch_git(r, &["init", "-q", "-b", "master"]);
        }
        let named = scratch_commit(&qemu, "configure", "one");
        let other = scratch_commit(&qemu, "configure", "two");
        scratch_commit(&origin, "scripts/install-ctl.sh", "#!/bin/bash\n");
        scratch_commit(&origin, "scripts/install.ps1", &ps1);
        scratch_commit(&origin, "Cargo.lock", "committed\n");
        let q = qemu.to_str().unwrap();
        scratch_git(&origin, &["submodule", "add", "-q", q, "vendor/qemu"]);
        scratch_git(&origin.join("vendor/qemu"), &["checkout", "-q", &named]);
        scratch_git(&origin, &["add", "vendor/qemu"]);
        scratch_commit(&origin, "file", "one");
        let (o, c) = (origin.to_str().unwrap(), clone.to_str().unwrap());
        scratch_git(d, &["clone", "-q", "-b", "master", o, c]);
        scratch_git(
            &clone,
            &["submodule", "update", "-q", "--init", "vendor/qemu"],
        );
        (origin, clone, named, other)
    }

    /// install.ps1 run from no checkout (`irm ... | iex`) brings a clone an earlier run made up
    /// to date (its `Test-CloneUpdate`) where the clone has the channel's branch checked out
    /// with no changes of its own and the remote's branch has its commit: it says the commits
    /// it moves from and to, or that the clone is up to date, and has install-ctl.sh run with
    /// --update, which moves it. The build's Cargo.lock and vendor/qemu at another commit or
    /// with untracked files are no changes. Anywhere else it says why in one line and builds
    /// the clone as it is: another branch or none, changes (vendor/qemu's tracked files too),
    /// no remote branch, a remote it cannot fetch, commits the remote lacks. It moves nothing
    /// itself, and a dry run moves no ref.
    #[test]
    #[cfg_attr(
        not(windows),
        ignore = "runs install.ps1's PowerShell, which Windows has: elsewhere run it with \
                  --ignored where pwsh is on PATH"
    )]
    fn the_one_line_installer_updates_a_clean_clone_and_says_why_it_does_not() {
        let dir = std::env::var_os("CARGO_MANIFEST_DIR")
            .expect("CARGO_MANIFEST_DIR: run the tests with cargo");
        let text =
            std::fs::read_to_string(Path::new(&dir).join("../../scripts/install.ps1")).unwrap();
        let d = crate::testenv::git_dir().join(format!("reims-ctl-ps1-{}", std::process::id()));
        let (origin, clone, named, other) = scratch_clone(&d);
        let driver = d.join("run.ps1");
        std::fs::write(
            &driver,
            format!(
                "param([string]$dir, [string]$branch, [string]$mode)\n\
                 $ErrorActionPreference = \"Stop\"\n{}{}\
                 $r = Test-CloneUpdate $dir $branch ($mode -eq \"dry\")\n\
                 Write-Host \"returned $r\"\n",
                ps_function(&text, "Say"),
                ps_function(&text, "Test-CloneUpdate")
            ),
        )
        .unwrap();
        let c = clone.to_str().unwrap().to_string();
        // What the function returned, and the one line it said.
        let run = |branch: &str, mode: &str| {
            let out = powershell()
                .arg("-File")
                .arg(&driver)
                .args([c.as_str(), branch, mode])
                .output()
                .unwrap();
            let text = String::from_utf8_lossy(&out.stdout).into_owned();
            assert!(
                out.status.success(),
                "{text}{}",
                String::from_utf8_lossy(&out.stderr)
            );
            let said: Vec<&str> = text
                .lines()
                .filter_map(|l| l.strip_prefix("==> "))
                .collect();
            assert_eq!(said.len(), 1, "{text}");
            let update = text.lines().any(|l| l == "returned True");
            assert!(
                update || text.lines().any(|l| l == "returned False"),
                "{text}"
            );
            (update, said[0].to_string())
        };
        let at = |r: &str| scratch_git(&clone, &["rev-parse", r]);
        let first = at("HEAD");
        let f = &first[..10];
        let up_to_date = (
            true,
            format!("{c} is up to date: master is at {f}, as origin's is"),
        );
        assert_eq!(run("master", "wet"), up_to_date);
        // The build's Cargo.lock, and vendor/qemu at another commit with a file git does not
        // track, which the update's fetch moves past.
        std::fs::write(clone.join("Cargo.lock"), "built\n").unwrap();
        scratch_git(&clone.join("vendor/qemu"), &["checkout", "-q", &other]);
        std::fs::write(clone.join("vendor/qemu/build.log"), "x").unwrap();
        assert_eq!(run("master", "wet"), up_to_date);

        // A commit on the remote: a dry run reads it and moves no ref; a run fetches it, and
        // leaves the move to install-ctl.sh --update.
        let second = scratch_commit(&origin, "file", "two");
        let s = &second[..10];
        assert_eq!(
            run("master", "dry"),
            (
                true,
                format!(
                    "{c}'s master is at {f}, and origin's at {s}: the install would bring it to \
                     {s} where that is a fast-forward"
                )
            )
        );
        assert_eq!(at("origin/master"), first);
        assert_eq!(
            run("master", "wet"),
            (
                true,
                format!("Bringing {c} up to date: master moves from {f} to {s}")
            )
        );
        assert_eq!(
            (at("HEAD"), at("origin/master")),
            (first.clone(), second.clone())
        );

        // Changes of the user's: a tracked file, an untracked one, vendor/qemu's tracked files.
        let changes = (
            false,
            format!("{c} has changes of its own, which git status lists: building it as it is"),
        );
        std::fs::write(clone.join("file"), "mine").unwrap();
        assert_eq!(run("master", "wet"), changes);
        scratch_git(&clone, &["checkout", "-q", "--", "file"]);
        std::fs::write(clone.join("notes"), "mine").unwrap();
        assert_eq!(run("master", "wet"), changes);
        std::fs::remove_file(clone.join("notes")).unwrap();
        std::fs::write(clone.join("vendor/qemu/configure"), "mine").unwrap();
        assert_eq!(run("master", "wet"), changes);
        scratch_git(
            &clone.join("vendor/qemu"),
            &["checkout", "-q", "--", "configure"],
        );
        scratch_git(&clone.join("vendor/qemu"), &["checkout", "-q", &named]);

        // Another branch, the other channel's, and none.
        scratch_git(&clone, &["switch", "-q", "-c", "other"]);
        assert_eq!(
            run("master", "wet"),
            (
                false,
                format!(
                    "{c} is on other, not master: building it as it is (reims-ctl update \
                     --channel stable switches it to master)"
                )
            )
        );
        scratch_git(&clone, &["switch", "-q", "master"]);
        assert_eq!(
            run("development", "wet"),
            (
                false,
                format!(
                    "{c} is on master, not development: building it as it is (reims-ctl update \
                     --channel development switches it to development)"
                )
            )
        );
        scratch_git(&clone, &["switch", "-q", "--detach"]);
        assert_eq!(
            run("master", "wet"),
            (
                false,
                format!(
                    "{c} is on no branch, not master: building it as it is (reims-ctl update \
                     --channel stable switches it to master)"
                )
            )
        );
        scratch_git(&clone, &["switch", "-q", "master"]);

        // No remote branch, and a remote that cannot be fetched (no network).
        scratch_git(&clone, &["branch", "--unset-upstream"]);
        assert_eq!(
            run("master", "wet"),
            (
                false,
                format!("{c}'s master tracks no remote branch: building it as it is")
            )
        );
        scratch_git(&clone, &["branch", "--set-upstream-to=origin/master"]);
        let gone = d.join("gone");
        scratch_git(
            &clone,
            &["remote", "set-url", "origin", gone.to_str().unwrap()],
        );
        let unfetched = (
            false,
            "Could not fetch master from origin: building it as it is".to_string(),
        );
        assert_eq!(run("master", "wet"), unfetched);
        assert_eq!(run("master", "dry"), unfetched);
        scratch_git(
            &clone,
            &["remote", "set-url", "origin", origin.to_str().unwrap()],
        );

        // A commit of the clone's own, which the remote lacks.
        scratch_commit(&clone, "file", "mine");
        assert_eq!(
            run("master", "wet"),
            (
                false,
                format!("{c}'s master has commits origin's lacks: building it as it is")
            )
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    /// install.ps1 takes MSYS2 and Git from winget's own source, and where that fails says what
    /// the user can do: winget is on its way to a Windows signed in to for the first time, and an
    /// MSYS2 in another folder is one winget doesn't install again.
    #[test]
    fn the_windows_installer_names_a_way_on_where_winget_fails() {
        let ps1 = repo_file("scripts/install.ps1");
        let installs: Vec<&str> = ps1
            .lines()
            .filter(|l| l.trim_start().starts_with("winget install"))
            .collect();
        assert_eq!(installs.len(), 1, "{installs:?}");
        assert!(installs[0].contains(" --source winget "), "{installs:?}");
        for said in [
            "Add-AppxPackage -RegisterByFamilyName -MainPackage \
             Microsoft.DesktopAppInstaller_8wekyb3d8bbwe",
            "If MSYS2 is installed already, in another folder than $Msys2, give that folder with \
             -Msys2",
        ] {
            assert!(ps1.contains(said), "install.ps1 doesn't say: {said}");
        }
    }

    /// install.ps1's dry run: run from no checkout, as `irm ... | iex` runs it (here a script
    /// block of its text, which takes its parameters), it says it would run install-ctl.sh with
    /// --update in a clone the remote is ahead of, and moves no ref; run from that clone's own
    /// copy, it says it builds the clone as it is, and would run install-ctl.sh without it.
    #[test]
    #[cfg_attr(
        not(windows),
        ignore = "runs install.ps1, which reads Windows' registry"
    )]
    fn the_installers_dry_run_updates_only_a_clone_it_does_not_run_from() {
        let d = crate::testenv::git_dir().join(format!("reims-ctl-ps1-dry-{}", std::process::id()));
        let (origin, clone, _, _) = scratch_clone(&d);
        let first = scratch_git(&clone, &["rev-parse", "HEAD"]);
        let second = scratch_commit(&origin, "file", "two");
        let (c, msys2) = (clone.to_str().unwrap(), d.join("msys64"));
        let ps1 = clone.join("scripts").join("install.ps1");
        // The host's checks of the hypervisor platform skipped, and an MSYS2 that is missing,
        // which the dry run says it would install. pwsh has no PROCESSOR_ARCHITECTURE.
        let dry = |cmd: &mut std::process::Command| {
            let out = cmd
                .env("REIMS_INSTALL_SKIP_HOST_CHECKS", "1")
                .env("PROCESSOR_ARCHITECTURE", "AMD64")
                // Not in a home with an apostrophe, where the script builds nothing, and says so.
                .env("XDG_CACHE_HOME", d.join("cache"))
                .output()
                .unwrap();
            let text = String::from_utf8_lossy(&out.stdout).into_owned();
            assert!(
                out.status.success(),
                "{text}{}",
                String::from_utf8_lossy(&out.stderr)
            );
            text
        };
        // As PowerShell has an apostrophe in a word in single quotes.
        let word = |p: &Path| p.to_string_lossy().replace('\'', "''");
        let command = format!(
            "& ([scriptblock]::Create([IO.File]::ReadAllText('{}'))) -DryRun -Checkout '{}' \
             -Msys2 '{}'",
            word(&ps1),
            word(&clone),
            word(&msys2)
        );
        let mut one_line = powershell();
        one_line.arg("-Command").arg(command);
        let one_line = dry(&mut one_line);
        let (f, s) = (&first[..10], &second[..10]);
        let ahead = format!(
            "==> {c}'s master is at {f}, and origin's at {s}: the install would bring it to {s} \
             where that is a fast-forward"
        );
        let update = format!(
            "==> would run scripts/install-ctl.sh --update in MSYS2's CLANG64 shell, in {c}"
        );
        assert!(one_line.lines().any(|l| l == ahead), "{one_line}");
        assert!(one_line.lines().any(|l| l == update), "{one_line}");
        let winget = "==> would install MSYS2: winget install --id MSYS2.MSYS2 -e --source winget";
        assert!(one_line.lines().any(|l| l == winget), "{one_line}");
        assert_eq!(
            scratch_git(&clone, &["rev-parse", "HEAD", "origin/master"]),
            format!("{first}\n{first}")
        );
        let mut own = powershell();
        own.arg("-File")
            .arg(&ps1)
            .args(["-DryRun", "-Msys2"])
            .arg(&msys2);
        let own = dry(&mut own);
        for said in [
            "; run from a checkout, this builds it as it is",
            "==> would run scripts/install-ctl.sh in MSYS2's CLANG64 shell, in ",
        ] {
            assert!(own.contains(said), "{own}");
        }
        assert!(
            !own.contains("--update") && !own.contains("origin's"),
            "{own}"
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    /// What the installer says last (its `check_note`): how to check the host with the
    /// reims-ctl it installed and, where the user's shell won't run that one as reims-ctl, what
    /// puts the directory it installed into first on PATH, naming that directory. Cargo's home's
    /// bin is put first by rustup's env file there (`$HOME/.cargo/env`, or CARGO_HOME's);
    /// CARGO_INSTALL_ROOT's bin by nothing of rustup's, where the installer named the default
    /// env file all the same. Where the shell runs it first, nothing. On Windows, a new window
    /// has no CARGO_INSTALL_ROOT's bin on its PATH, so the check runs reims-ctl by its full path.
    #[test]
    fn the_installers_path_advice_names_the_directory_it_installed_into() {
        let dir = std::env::var_os("CARGO_MANIFEST_DIR")
            .expect("CARGO_MANIFEST_DIR: run the tests with cargo");
        let text =
            std::fs::read_to_string(Path::new(&dir).join("../../scripts/install-ctl.sh")).unwrap();
        let functions: String = ["shown", "typed", "check_note"]
            .iter()
            .map(|f| script_function(&text, f))
            .collect();
        // check_note for `bin` in a shell whose PATH was `start`, with `env` and the script's
        // WINDOWS; what it writes to its standard output and error. Its cygpath writes /c/x/y as
        // Windows writes it, C:\x\y.
        let note = |windows: bool, env: &[(&str, &str)], bin: &str, start: &str| {
            // The script goes to bash on its standard input, not as a `-c` argument: on Windows
            // an argument passes through the command line's quoting, which MSYS2's bash reads
            // back otherwise for the quotes in the installer's text.
            let script = format!(
                "set -euo pipefail\nwarn() {{ printf 'warning: %s\\n' \"$*\" >&2; }}\n\
                 cygpath() {{ local p=\"${{2#/c}}\"; printf 'C:%s' \"${{p//\\//\\\\}}\"; }}\n\
                 {functions}WINDOWS={} START_PATH=\"$1\"\ncheck_note \"$2\"\n",
                u8::from(windows)
            );
            let mut bash = bash();
            bash.arg("-s")
                .arg(start)
                .arg(bin)
                .stdin(std::process::Stdio::piped())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped())
                .env("HOME", "/home/u")
                .env_remove("CARGO_HOME")
                .env_remove("CARGO_INSTALL_ROOT")
                // On Windows, MSYS2's bash, as the installer runs in.
                .env("MSYSTEM", "CLANG64")
                .env("CHERE_INVOKING", "1");
            for (k, v) in env {
                bash.env(k, v);
            }
            let mut child = bash.spawn().unwrap();
            std::io::Write::write_all(&mut child.stdin.take().unwrap(), script.as_bytes()).unwrap();
            let out = child.wait_with_output().unwrap();
            let err = String::from_utf8(out.stderr).unwrap();
            assert!(out.status.success(), "{err}");
            (String::from_utf8(out.stdout).unwrap(), err)
        };
        let checked = |bin: &str| format!("Check this host:\n  {bin} doctor\n");
        let start = "/usr/bin:/bin";

        let bin = "/opt/ctl/bin/reims-ctl";
        assert_eq!(
            note(false, &[("CARGO_INSTALL_ROOT", "/opt/ctl")], bin, start),
            (
                checked(bin) + "\n",
                "warning: /opt/ctl/bin, CARGO_INSTALL_ROOT's bin, is not first on your PATH, and \
                 a new terminal won't put it there: add it in your shell's profile, as with: \
                 export PATH=\"/opt/ctl/bin:$PATH\"\n"
                    .to_string()
            )
        );
        let bin = "/home/u/.cargo/bin/reims-ctl";
        assert_eq!(
            note(false, &[], bin, start),
            (
                checked(bin) + "\n",
                "warning: /home/u/.cargo/bin is not first on your PATH: open a new terminal, or \
                 run: . \"$HOME/.cargo/env\"\n"
                    .to_string()
            )
        );
        let bin = "/opt/cargo/bin/reims-ctl";
        assert_eq!(
            note(false, &[("CARGO_HOME", "/opt/cargo")], bin, start),
            (
                checked(bin) + "\n",
                "warning: /opt/cargo/bin is not first on your PATH: open a new terminal, or run: \
                 . \"/opt/cargo/env\"\n"
                    .to_string()
            )
        );
        #[cfg(unix)]
        {
            let root = std::env::temp_dir().join(format!("reims-ctl-path-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&root);
            let root = root.join("Łuk's");
            std::fs::create_dir_all(root.join("bin")).unwrap();
            let ctl = crate::testenv::program(&root.join("bin/reims-ctl"), "#!/bin/sh\n");
            let (root_s, ctl_s) = (root.to_str().unwrap(), ctl.to_str().unwrap());
            let first = format!("{root_s}/bin:{start}");
            let said = note(false, &[("CARGO_INSTALL_ROOT", root_s)], ctl_s, &first);
            let _ = std::fs::remove_dir_all(root.parent().unwrap());
            // Quoted, as its letters are not all a shell's.
            let typed = format!("'{}'", ctl_s.replace('\'', r"'\''"));
            assert_eq!(said, (checked(&typed), String::new()));
        }

        let window = "Check this host, in a new PowerShell or Windows Terminal window:\n";
        assert_eq!(
            note(
                true,
                &[("CARGO_INSTALL_ROOT", "C:\\ctl")],
                "/c/ctl/bin/reims-ctl.exe",
                start
            ),
            (
                format!("{window}  & 'C:\\ctl\\bin\\reims-ctl.exe' doctor\n\n"),
                "warning: C:\\ctl\\bin, CARGO_INSTALL_ROOT's bin, is on no PATH rustup set: add \
                 it to your PATH (Windows' \"Edit environment variables for your account\") to \
                 run reims-ctl by its name\n"
                    .to_string()
            )
        );
        assert_eq!(
            note(true, &[], "/c/Users/u/.cargo/bin/reims-ctl.exe", start),
            (format!("{window}  reims-ctl doctor\n"), String::new())
        );
    }

    /// The installer's pacman on Windows (`pacman_tries`): an install that fails is run again,
    /// after 5 seconds, up to three tries in all, each failed try saying so on a line of its own
    /// after pacman's; the third try's failure stops the script with pacman's exit status. Here
    /// a stand-in pacman, first on PATH, fails its first runs with exit 7, and `sleep` says
    /// what it was asked to wait instead of waiting.
    #[test]
    fn the_installers_pacman_tries_three_times_and_stops_on_the_third_failure() {
        let dir = std::env::var_os("CARGO_MANIFEST_DIR")
            .expect("CARGO_MANIFEST_DIR: run the tests with cargo");
        let text =
            std::fs::read_to_string(Path::new(&dir).join("../../scripts/install-ctl.sh")).unwrap();
        let function = script_function(&text, "pacman_tries");
        // The install of git where pacman fails its first `fails` runs: the exit code, standard
        // output and standard error. The stand-in writes each run's arguments to `runs`, which
        // the script prints as it exits; it refuses to start with any other pacman first on PATH.
        let install = |fails: u32| {
            let script = r#"set -euo pipefail
red= off=
warn() { printf 'warning: %s\n' "$*" >&2; }
sleep() { echo "sleep $*"; }
d=$(mktemp -d)
: > "$d/runs"
trap 'sed "s/^/pacman ran: /" "$d/runs"; rm -rf "$d"' EXIT
cat > "$d/pacman" <<EOF
#!/bin/sh
echo "\$*" >> "$d/runs"
[ \$((\$(wc -l < "$d/runs"))) -gt FAILS ] && exit 0
echo "error: failed to commit transaction (unexpected error)" >&2
exit 7
EOF
chmod +x "$d/pacman"
PATH="$d:$PATH"
[ "$(command -v pacman)" = "$d/pacman" ] ||
  { echo "the stand-in pacman is not first on PATH" >&2; exit 99; }
FUNCTION
pacman_tries -S --needed --noconfirm git
echo installed
"#
            .replace("FAILS", &fails.to_string())
            .replace("FUNCTION\n", &function);
            let mut bash = bash();
            bash.arg("-s")
                .stdin(std::process::Stdio::piped())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped())
                // On Windows, MSYS2's bash, as the installer runs in.
                .env("MSYSTEM", "CLANG64")
                .env("CHERE_INVOKING", "1");
            let mut child = bash.spawn().unwrap();
            std::io::Write::write_all(&mut child.stdin.take().unwrap(), script.as_bytes()).unwrap();
            let out = child.wait_with_output().unwrap();
            (
                out.status.code(),
                String::from_utf8(out.stdout).unwrap(),
                String::from_utf8(out.stderr).unwrap(),
            )
        };
        let ran = |n: usize| "pacman ran: -S --needed --noconfirm git\n".repeat(n);
        let pacmans = "error: failed to commit transaction (unexpected error)\n";
        let again = |n: u32| {
            let w = format!("pacman failed (try {n} of 3, exit 7): trying again in 5 seconds");
            format!("{pacmans}warning: {w}\n")
        };
        assert_eq!(
            install(0),
            (Some(0), format!("installed\n{}", ran(1)), String::new())
        );
        assert_eq!(
            install(2),
            (
                Some(0),
                format!("sleep 5\nsleep 5\ninstalled\n{}", ran(3)),
                again(1) + &again(2)
            )
        );
        assert_eq!(
            install(3),
            (
                Some(7),
                format!("sleep 5\nsleep 5\n{}", ran(3)),
                again(1)
                    + &again(2)
                    + pacmans
                    + "error: pacman failed (try 3 of 3, exit 7): stopping\n"
            )
        );
    }

    /// An install's record names its commit only once its last steps are done: a step that
    /// fails, as reims-util's cargo install can, leaves the record without it, which `update`
    /// takes for no current install and so runs the install script again, where a record naming
    /// it had `update` answer "up to date" over the reims-util the failed step left.
    #[test]
    fn an_install_names_its_commit_only_once_its_last_steps_are_done() {
        let env = crate::testenv::Env::new("install-record-steps");
        let record = |commit: &str| Install {
            repo: env.root.join("repo"),
            commit: commit.into(),
            qemu: paths::qemu_root().join(format!("20261205-000000-{commit}")),
            installed_at: String::new(),
            shell: PathBuf::new(),
        };
        record("aaaaaaa").save().unwrap();
        let failed = record("bbbbbbb").save_around(|| bail!("cargo install failed"));
        assert!(failed.is_err());
        let left = Install::load().unwrap().unwrap();
        assert_eq!(left.commit, "");
        assert_eq!(left.qemu, record("bbbbbbb").qemu);
        record("bbbbbbb").save_around(|| Ok(())).unwrap();
        assert_eq!(Install::load().unwrap().unwrap().commit, "bbbbbbb");
    }

    /// The install's record is in the data directory, beside the QEMU builds it names: an
    /// install into a scratch data directory records itself there, and the user's record stays
    /// as it was, an earlier reims-ctl's in the config directory too, which the user's own
    /// reims-ctl still reads; the user's next install moves that one to the data directory.
    #[test]
    fn an_install_is_recorded_beside_its_qemu_builds() {
        let env = crate::testenv::Env::new("install-record");
        let record = |commit: &str| Install {
            repo: env.root.join("repo"),
            commit: commit.into(),
            qemu: paths::qemu_root().join(format!("20261118-000000-{commit}")),
            installed_at: String::new(),
            shell: PathBuf::new(),
        };
        let own = env.root.join("data");
        let old = paths::config_install_file();
        std::fs::create_dir_all(old.parent().unwrap()).unwrap();
        std::fs::write(&old, toml::to_string_pretty(&record("aaaaaaa")).unwrap()).unwrap();
        let old_text = std::fs::read(&old).unwrap();
        assert_eq!(Install::load().unwrap().unwrap().commit, "aaaaaaa");

        let scratch = env.root.join("scratch");
        env.set("REIMS_CTL_DATA_DIR", &scratch);
        record("bbbbbbb").save().unwrap();
        assert!(scratch.join("install.toml").is_file());
        assert_eq!(Install::load().unwrap().unwrap().commit, "bbbbbbb");
        assert_eq!(std::fs::read(&old).unwrap(), old_text);

        env.set("REIMS_CTL_DATA_DIR", &own);
        assert_eq!(Install::load().unwrap().unwrap().commit, "aaaaaaa");
        record("ccccccc").save().unwrap();
        assert!(!old.exists());
        assert!(own.join("install.toml").is_file());
        assert_eq!(Install::load().unwrap().unwrap().commit, "ccccccc");
        env.set("REIMS_CTL_DATA_DIR", &scratch);
        assert_eq!(Install::load().unwrap().unwrap().commit, "bbbbbbb");
    }

    /// The install's record is on the disk before the save's rename gives it its name.
    #[test]
    fn the_install_s_record_is_synced_before_it_is_renamed() {
        let _env = crate::testenv::Env::new("synced-install-record");
        let record = Install::default();
        let save = || record.save();
        crate::record::assert_synced_before_renamed(&paths::install_file(), &save);
    }

    /// The install's save over a record this build can't read, as one that isn't UTF-8 or that its
    /// mode keeps from the user, is refused, naming the file, and leaves the file byte for byte.
    #[test]
    fn the_install_s_save_over_a_record_this_build_cannot_read_leaves_it() {
        let env = crate::testenv::Env::new("unreadable-install-record");
        let record = Install {
            repo: env.root.join("repo"),
            commit: "aaaaaaa".into(),
            qemu: paths::qemu_root().join("20261118-000000-aaaaaaa"),
            installed_at: String::new(),
            shell: PathBuf::new(),
        };
        crate::record::assert_unreadable_refused(&paths::install_file(), &|| record.save());
    }

    /// An install's record this build can't read, one that isn't UTF-8 or that isn't the record,
    /// is not taken for none: its load is an error naming the file, not an earlier reims-ctl's
    /// record in the config directory nor no install, and the file is left byte for byte.
    #[test]
    fn an_install_record_this_build_cannot_read_is_not_taken_for_none() {
        let env = crate::testenv::Env::new("unreadable-install-load");
        let record = Install {
            repo: env.root.join("repo"),
            commit: "aaaaaaa".into(),
            qemu: paths::qemu_root().join("20261118-000000-aaaaaaa"),
            installed_at: String::new(),
            shell: PathBuf::new(),
        };
        let old = paths::config_install_file();
        std::fs::create_dir_all(old.parent().unwrap()).unwrap();
        std::fs::write(&old, toml::to_string_pretty(&record).unwrap()).unwrap();
        let file = paths::install_file();
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        let held: [&[u8]; 2] = [b"commit = \"\xff\"\n", b"commit = 7\n"];
        for held in held {
            std::fs::write(&file, held).unwrap();
            let e = format!("{:#}", Install::load().unwrap_err());
            assert!(e.contains(&file.display().to_string()), "{e}");
            assert_eq!(std::fs::read(&file).unwrap(), held);
        }
        std::fs::remove_file(&file).unwrap();
        assert_eq!(Install::load().unwrap(), Some(record));
    }

    /// The install's record keeps what a newer reims-ctl wrote into it: a key of its own and a
    /// table of its own stay as written, byte for byte, as an install records another commit,
    /// whose line is all that changes.
    #[test]
    fn the_install_record_keeps_what_a_newer_build_wrote() {
        let env = crate::testenv::Env::new("newer-install-record");
        let record = Install {
            repo: env.root.join("repo"),
            commit: "aaaaaaa".into(),
            qemu: paths::qemu_root().join("20261118-000000-aaaaaaa"),
            installed_at: "2026-12-03 10:00:00 -0800".into(),
            shell: PathBuf::new(),
        };
        record.save().unwrap();
        let file = paths::install_file();
        let ours = std::fs::read_to_string(&file).unwrap();
        let line = "commit = \"aaaaaaa\"\n";
        let newer = ours.replacen(line, &format!("{line}channel = \"development\"\n"), 1)
            + "\n[library]\nmetal2vulkan = \"0123abc\"\n";
        assert!(newer.contains("channel = "), "{newer}");
        std::fs::write(&file, &newer).unwrap();
        let mut i = Install::load().unwrap().unwrap();
        assert_eq!(i, record);
        i.commit = "bbbbbbb".into();
        i.save().unwrap();
        assert_eq!(
            std::fs::read_to_string(&file).unwrap(),
            newer.replacen(line, "commit = \"bbbbbbb\"\n", 1)
        );
    }

    /// Backend names, as `audio_backends` lists them.
    fn names(s: &[&str]) -> Vec<String> {
        s.iter().map(|x| x.to_string()).collect()
    }

    /// A host's sound in `dir`, which holds no sound server's socket and no ALSA device: its
    /// runtime directory, `run` (with PulseAudio's `run/pulse`), and its ALSA devices, `snd`,
    /// each of which the user may open.
    fn sound_host(dir: &Path) -> crate::os::SoundHost {
        let host = crate::os::SoundHost {
            runtime_dir: Some(dir.join("run")),
            alsa_dir: dir.join("snd"),
            may_open: |_| true,
        };
        std::fs::create_dir_all(dir.join("run").join("pulse")).unwrap();
        std::fs::create_dir_all(&host.alsa_dir).unwrap();
        host
    }

    /// A QEMU built with PulseAudio's and ALSA's backends, on a host where no sound server runs
    /// and that has no ALSA device, gets `none`: its `pa` exits at QEMU's start there ("could
    /// not stat pidfile"), which a VM that names no backend met where the backend was chosen by
    /// what QEMU was built with alone. So does one with PipeWire's too, and one on a host whose
    /// runtime directory is not set.
    #[test]
    fn a_qemu_with_pulse_on_a_host_with_no_sound_gets_none() {
        let dir = crate::testenv::SocketDir::new("snd-none");
        let host = sound_host(&dir.0);
        let pulse = names(&["none", "alsa", "pa"]);
        assert_eq!(default_audio_backend(&pulse, &host), "none");
        let all = names(&["none", "alsa", "pa", "pipewire"]);
        assert_eq!(default_audio_backend(&all, &host), "none");
        let unset = crate::os::SoundHost {
            runtime_dir: None,
            ..host
        };
        assert_eq!(default_audio_backend(&all, &unset), "none");
    }

    /// ALSA answers only where the user may open a listed playback node: a QEMU with ALSA's and
    /// PulseAudio's backends, on a host with no sound server whose playback nodes the user can't
    /// open (an ssh or service session of a user with no `audio` group, which the seat's ACL
    /// leaves out), gets `none`, and the start says so; where it may open one of them, `alsa`.
    #[test]
    fn alsa_answers_only_with_a_playback_node_the_user_may_open() {
        let dir = crate::testenv::SocketDir::new("snd-alsa");
        let host = sound_host(&dir.0);
        for node in ["pcmC0D3p", "pcmC1D0p"] {
            std::fs::write(host.alsa_dir.join(node), "").unwrap();
        }
        let built = names(&["none", "alsa", "pa"]);
        let shut = crate::os::SoundHost {
            may_open: |_| false,
            ..host.clone()
        };
        let chosen = default_audio_backend(&built, &shut);
        assert_eq!(chosen, "none");
        assert!(crate::qemu::silent_note(&chosen, &built).is_some());
        let one = crate::os::SoundHost {
            may_open: |p| p.ends_with("pcmC1D0p"),
            ..host.clone()
        };
        assert_eq!(default_audio_backend(&built, &one), "alsa");
        assert_eq!(default_audio_backend(&built, &host), "alsa");
    }

    /// Leaves at `path` the socket of a server that ended: a socket file on which nothing
    /// listens. A datagram socket's, so that a child another test forks meanwhile, holding a copy
    /// of it until its exec, still takes no stream's connect, as a listener's copy would.
    #[cfg(unix)]
    fn left_behind(path: &Path) {
        drop(std::os::unix::net::UnixDatagram::bind(path).unwrap());
        assert!(path.exists());
    }

    /// A sound server that stands still, its socket's room for clients taken, is passed over: the
    /// start of a VM goes on with the next. On Linux a connect to it waits for room.
    #[cfg(unix)]
    #[test]
    fn a_sound_server_that_stands_still_holds_no_start() {
        use std::os::fd::AsRawFd;
        let dir = crate::testenv::SocketDir::new("snd-still");
        let host = sound_host(&dir.0);
        let sock = host.runtime_dir.clone().unwrap().join("pipewire-0");
        let server = crate::os::UnixListener::bind(&sock).unwrap();
        // SAFETY: the socket is open.
        assert_eq!(unsafe { libc::listen(server.as_raw_fd(), 1) }, 0);
        // Each that is taken takes room until the server accepts it, which it never does.
        let wait = std::time::Duration::from_millis(200);
        let mut taken = Vec::new();
        while let Ok(client) = crate::os::connect_within(&sock, wait) {
            taken.push(client);
            assert!(taken.len() < 1000, "room without end");
        }
        std::fs::write(host.alsa_dir.join("pcmC0D3p"), "").unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let all = names(&["none", "alsa", "pipewire"]);
        std::thread::spawn(move || tx.send(default_audio_backend(&all, &host)));
        let picked = rx.recv_timeout(std::time::Duration::from_secs(30));
        assert_eq!(picked.expect("it still waits after 30 s"), "alsa");
    }

    /// The default backend is the first this QEMU has whose server or device answers: PipeWire's
    /// socket, then PulseAudio's with its pid file, then an ALSA playback device. A socket whose
    /// server ended is passed over, as is PulseAudio's without its pid file, and ALSA's capture
    /// and control nodes are no playback device. Where QEMU could not be asked, the installer's
    /// QEMU's backends are taken.
    #[cfg(unix)]
    #[test]
    fn audio_backend_is_the_first_that_answers() {
        use crate::os::UnixListener;
        let dir = crate::testenv::SocketDir::new("snd");
        let host = sound_host(&dir.0);
        let run = host.runtime_dir.clone().unwrap();
        let native = run.join("pulse").join("native");
        let pick = |built: &[&str]| default_audio_backend(&names(built), &host);
        let all = ["none", "alsa", "pa", "pipewire"];
        for node in ["controlC0", "pcmC0D0c"] {
            std::fs::write(host.alsa_dir.join(node), "").unwrap();
        }
        assert_eq!(pick(&all), "none");
        std::fs::write(host.alsa_dir.join("pcmC0D3p"), "").unwrap();
        assert_eq!(pick(&all), "alsa");

        let pulse = UnixListener::bind(&native).unwrap();
        assert_eq!(pick(&all), "alsa", "no pulse/pid");
        std::fs::write(run.join("pulse").join("pid"), "1\n").unwrap();
        assert_eq!(pick(&all), "pa");

        left_behind(&run.join("pipewire-0"));
        assert_eq!(pick(&all), "pa");
        // PulseAudio's server ends, its socket and pid file left behind.
        drop(pulse);
        std::fs::remove_file(&native).unwrap();
        left_behind(&native);
        assert_eq!(pick(&all), "alsa");

        std::fs::remove_file(run.join("pipewire-0")).unwrap();
        let _pipewire = UnixListener::bind(run.join("pipewire-0")).unwrap();
        assert_eq!(pick(&all), "pipewire");
        assert_eq!(pick(&["none", "alsa", "pa"]), "alsa");
        assert_eq!(pick(&["none", "sdl"]), "sdl");
        assert_eq!(pick(&["none", "dbus"]), "none");
        assert_eq!(pick(&["none", "coreaudio", "dbus", "wav"]), "coreaudio");
        let installer = match std::env::consts::OS {
            "windows" => "dsound",
            "macos" => "coreaudio",
            _ => "pipewire",
        };
        assert_eq!(pick(&[]), installer);
    }
}
