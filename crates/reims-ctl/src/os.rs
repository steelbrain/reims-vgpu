//! What reims-ctl does through the host's OS where macOS and Linux (`unix`) and Windows
//! (`windows`) differ: file modes and positioned reads, the local time, the user's private
//! directories, child processes, and the terminal. Each module gives the same items, which the
//! rest of reims-ctl calls as `crate::os::...`.

#[cfg(unix)]
mod unix;
#[cfg(unix)]
pub use unix::*;

#[cfg(windows)]
mod windows;
#[cfg(windows)]
pub use windows::*;

/// A connection to the Unix socket at `path`. macOS refuses one past the queue of who listens there
/// at once, so nothing waits as on Linux, whose own takes a timeout; Windows' is not measured.
#[cfg(not(target_os = "linux"))]
pub fn connect_within(
    path: &std::path::Path,
    _timeout: std::time::Duration,
) -> std::io::Result<UnixStream> {
    UnixStream::connect(path)
}

/// What setting a socket's timeout answered, `set`, but where the other end has closed already: macOS
/// then sets none, and says EINVAL. That is no error of the socket's, whose reads give what is left
/// and then the end, and whose writes fail at once: none of them waits for a timeout.
pub fn unless_closed(set: std::io::Result<()>) -> std::io::Result<()> {
    #[cfg(target_os = "macos")]
    if set
        .as_ref()
        .is_err_and(|e| e.raw_os_error() == Some(libc::EINVAL))
    {
        return Ok(());
    }
    set
}

/// Writes `line` to stdout, where that still goes somewhere: a line for a terminal that closed is
/// lost, where `println!` would end the process.
pub fn say(line: &str) {
    use std::io::Write;
    let _ = writeln!(std::io::stdout(), "{line}");
}

/// [`say`], to stderr, where `eprintln!` would end the process.
pub fn warn(line: &str) {
    use std::io::Write;
    let _ = writeln!(std::io::stderr(), "{line}");
}

/// Leaves ratatui's screen for the plain terminal, as `ratatui::restore` does, whose word on a
/// terminal that closed would end the process.
pub fn restore_terminal() {
    if let Err(e) = ratatui::try_restore() {
        warn(&format!("Failed to restore terminal: {e}"));
    }
}

/// The flag [`first_interrupt_while`] gave, while its guard lives.
static FIRST_INTERRUPT: std::sync::atomic::AtomicPtr<std::sync::atomic::AtomicBool> =
    std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());

/// While the guard lives, a Ctrl-C that finds `flag` not set sets it, and does nothing else: it
/// gives up one step of what runs. The next one, SIGTERM and the terminal's close do what they do
/// without the guard, which [`at_interrupt_while`] says.
#[must_use]
pub fn first_interrupt_while(flag: &'static std::sync::atomic::AtomicBool) -> FirstInterrupt {
    let flag = std::ptr::from_ref(flag).cast_mut();
    FIRST_INTERRUPT.store(flag, std::sync::atomic::Ordering::SeqCst);
    FirstInterrupt(())
}

/// What [`first_interrupt_while`] gives, which ends it as it drops.
pub struct FirstInterrupt(());

impl Drop for FirstInterrupt {
    fn drop(&mut self) {
        FIRST_INTERRUPT.store(std::ptr::null_mut(), std::sync::atomic::Ordering::SeqCst);
    }
}

/// Takes a Ctrl-C where it is the first one [`first_interrupt_while`] waits for; whether it did.
/// It only loads and swaps atomics, as a signal handler may.
pub fn take_first_interrupt() -> bool {
    use std::sync::atomic::Ordering;
    // SAFETY: a null pointer, or the &'static flag first_interrupt_while stored.
    let flag = unsafe { FIRST_INTERRUPT.load(Ordering::SeqCst).as_ref() };
    flag.is_some_and(|f| !f.swap(true, Ordering::SeqCst))
}

/// How long a rename of a file just written is tried again on Windows ([`rename_held`]).
pub const HELD_FILE: std::time::Duration = std::time::Duration::from_secs(2);

/// How long a move of a folder just written is tried again on Windows ([`rename_held`]), as
/// scripts/install-ctl.sh does with an install's QEMU: the move was refused just after the folder
/// was written, and the same move went through minutes later (measured on Windows 11).
pub const HELD_FOLDER: std::time::Duration = std::time::Duration::from_secs(60);

/// Renames `from` to `to`. Windows refuses to rename a file another program holds open, and a
/// folder that holds one, and a virus scanner opens files just after they are written; and it
/// refuses a rename onto a file that another reims-ctl is replacing at the time. There a rename
/// refused so is tried again until `bound` has passed, and gives the last refusal then. It
/// refuses a move onto a folder that is there in the same words, which no wait changes: that
/// refusal comes at once.
pub fn rename_held(
    from: &std::path::Path,
    to: &std::path::Path,
    bound: std::time::Duration,
) -> std::io::Result<()> {
    let bound = if cfg!(windows) {
        bound
    } else {
        Default::default()
    };
    let start = std::time::Instant::now();
    while_held(
        || std::fs::rename(from, to),
        || start.elapsed() < bound && !to.is_dir(),
        std::thread::sleep,
    )
}

/// Runs `rename` until it gives anything but Windows' refusal of a file held open, or `again`
/// says not to try once more. Between two tries it calls `pause`, first with 2 ms, then with twice
/// the time before, up to 50 ms. Two savers of one file meet for a moment only, but meet again at
/// many of their tries: with 250 ms between them [`HELD_FILE`] held nine tries, and a save was
/// refused at all nine (seen on Windows Server 2025).
fn while_held(
    mut rename: impl FnMut() -> std::io::Result<()>,
    again: impl Fn() -> bool,
    mut pause: impl FnMut(std::time::Duration),
) -> std::io::Result<()> {
    // ERROR_ACCESS_DENIED, a folder's refusal, and ERROR_SHARING_VIOLATION, a file's.
    let held = |e: &std::io::Error| matches!(e.raw_os_error(), Some(5 | 32));
    let mut next = std::time::Duration::from_millis(2);
    loop {
        match rename() {
            Err(e) if held(&e) && again() => {
                pause(next);
                next = (next * 2).min(std::time::Duration::from_millis(50));
            }
            done => return done,
        }
    }
}

/// Locks `file` for this process alone, waiting up to `limit` for another that holds it: whether it
/// did.
pub fn lock_within(file: &std::fs::File, limit: std::time::Duration) -> bool {
    use std::fs::TryLockError;
    let mut taken = false;
    crate::work::until(limit, || {
        let tried = file.try_lock();
        taken = tried.is_ok();
        !matches!(tried, Err(TryLockError::WouldBlock))
    });
    taken
}

/// Whether the host has a sound output device and a recording device (`sound_devices`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SoundDevices {
    pub output: bool,
    pub input: bool,
}

/// Where a start looks for the host's sound servers and devices, to choose the audio backend of a
/// VM that names none (`crate::install::default_audio_backend`).
#[derive(Clone, Debug)]
pub struct SoundHost {
    /// `XDG_RUNTIME_DIR`, which holds PipeWire's socket, `pipewire-0`, and PulseAudio's,
    /// `pulse/native`, beside its `pulse/pid`; none where it is not set.
    pub runtime_dir: Option<std::path::PathBuf>,
    /// ALSA's device nodes, `/dev/snd`.
    pub alsa_dir: std::path::PathBuf,
    /// Whether this user may open an ALSA device node to read and write it: on Linux,
    /// `access(2)`'s answer by the node's mode, owner, group and ACL, the node not opened
    /// ([`may_read_write`]). macOS and Windows have no `/dev/snd`, so no node is listed there and
    /// this is never asked.
    pub may_open: fn(&std::path::Path) -> bool,
}

impl SoundHost {
    /// This host's, as a QEMU started now from this process finds them.
    pub fn current() -> SoundHost {
        SoundHost {
            runtime_dir: std::env::var_os("XDG_RUNTIME_DIR")
                .filter(|v| !v.is_empty())
                .map(Into::into),
            alsa_dir: "/dev/snd".into(),
            may_open: may_read_write,
        }
    }
}

/// A host sound device a VM's microphone or speaker can be pinned to
/// ([`crate::vm::AudioStream::Device`]): the technical `name` QEMU's audiodev takes (`out.name`/
/// `in.name` for pipewire and pa, `out.dev`/`in.dev` for alsa), and the `description` a person
/// recognises it by, which the TUI and `audio-devices` show.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PinnableDevice {
    /// The audiodev name to pin to.
    pub name: String,
    /// The human-readable description the host's sound tools give it; empty where they give none.
    pub description: String,
}

impl PinnableDevice {
    /// The description a person recognises it by, or the technical name where there is none.
    pub fn label(&self) -> &str {
        if self.description.is_empty() {
            &self.name
        } else {
            &self.description
        }
    }
}

/// The host sound devices a VM's microphone and speaker can be pinned to, found by the host's own
/// sound tools: `pactl` for pipewire and PulseAudio, `aplay`/`arecord` for ALSA. `outputs` are the
/// speaker devices and `inputs` the microphone devices. `missing_tool` names the tool that would
/// list them where it is not installed (`pactl` on a pipewire/PulseAudio host that lacks
/// pipewire-pulse), so a caller can say that rather than "none found".
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct PinnableDevices {
    /// The speaker devices.
    pub outputs: Vec<PinnableDevice>,
    /// The microphone devices.
    pub inputs: Vec<PinnableDevice>,
    /// The sound tool that lists them, where they could not be listed: it is not installed, or it
    /// is present but did not run (a pipewire/PulseAudio host without pipewire-pulse). Distinct
    /// from `None` with empty lists, which is a host that ran the tool and genuinely has none.
    pub missing_tool: Option<&'static str>,
}

/// The devices [`PinnableDevices`] of the host that a VM on `backend` can pin to. Empty on a
/// backend that can't pin ([`crate::qemu::backend_pins`]): macOS (coreaudio) and Windows (dsound)
/// always use the system default.
pub fn pinnable_devices(backend: &str) -> PinnableDevices {
    match backend {
        "pipewire" | "pa" => pactl_devices(),
        "alsa" => PinnableDevices {
            outputs: alsa_devices("aplay"),
            inputs: alsa_devices("arecord"),
            missing_tool: None,
        },
        _ => PinnableDevices::default(),
    }
}

/// The stdout of `command`, run bounded like any other question ([`crate::ask::ask`]). `Ok(text)`
/// where it ran and exited 0; `Err(missing)` otherwise, with `missing` true only where the program
/// is not installed, so the caller can tell that from a tool that ran and found nothing.
fn tool_output(command: &mut std::process::Command) -> std::result::Result<String, bool> {
    match crate::ask::ask(command) {
        Ok(o) if o.status.success() => Ok(String::from_utf8_lossy(&o.stdout).into_owned()),
        Ok(_) => Err(false),
        Err(e) => Err(e.kind() == std::io::ErrorKind::NotFound),
    }
}

/// A sound tool (`pactl`, `aplay`, `arecord`) to ask, in a fixed locale. Their field names are
/// translated — on a German desktop `pactl list sinks` writes `Beschreibung:` for `Description:`,
/// which the parser, keyed on the English names, would miss — so the locale is forced to `C.UTF-8`:
/// it gives the English field names while keeping each device's own description in UTF-8 (accents,
/// CJK); where `C.UTF-8` is not built, glibc falls back to the C locale, still with English names.
fn sound_tool(program: &str) -> std::process::Command {
    let mut command = std::process::Command::new(program);
    command.env("LC_ALL", "C.UTF-8");
    command
}

/// The sinks and sources `pactl list sinks`/`pactl list sources` describe, monitor sources left
/// out (a playback device's loopback, not a real microphone). Where `pactl` is not installed, the
/// result names it so a pipewire/PulseAudio host without pipewire-pulse is not mistaken for one
/// with no devices.
fn pactl_devices() -> PinnableDevices {
    pactl_from(
        tool_output(sound_tool("pactl").args(["list", "sinks"])),
        tool_output(sound_tool("pactl").args(["list", "sources"])),
    )
}

/// The [`PinnableDevices`] from `pactl list sinks` and `pactl list sources` output (each the
/// [`tool_output`] result). pactl missing, OR present but not running (a pipewire/PulseAudio host
/// without pipewire-pulse: `pactl list` exits non-zero), both mean the host's devices could not be
/// listed -- which a caller keeps apart from a host that genuinely has none (both `Ok`, empty), and
/// treats the same as a missing tool: a pin is trusted as given, not dropped as "no such device".
fn pactl_from(
    sinks: std::result::Result<String, bool>,
    sources: std::result::Result<String, bool>,
) -> PinnableDevices {
    let outputs = sinks.as_deref().map(parse_pactl_list).unwrap_or_default();
    let mut inputs = sources.as_deref().map(parse_pactl_list).unwrap_or_default();
    inputs.retain(|d| !d.name.ends_with(".monitor"));
    PinnableDevices {
        outputs,
        inputs,
        missing_tool: (sinks.is_err() || sources.is_err()).then_some("pactl"),
    }
}

/// The devices of `pactl list sinks`/`pactl list sources`: each block opens with an unindented
/// `Sink #N`/`Source #N` header and carries indented `Name:` and `Description:` fields.
fn parse_pactl_list(text: &str) -> Vec<PinnableDevice> {
    let mut devices = Vec::new();
    let mut name: Option<String> = None;
    let mut description = String::new();
    for line in text.lines() {
        if !line.is_empty() && !line.starts_with(char::is_whitespace) {
            if let Some(name) = name.take() {
                devices.push(PinnableDevice {
                    name,
                    description: std::mem::take(&mut description),
                });
            }
            description.clear();
            continue;
        }
        let trimmed = line.trim();
        if let Some(v) = trimmed.strip_prefix("Name:") {
            name = Some(v.trim().to_string());
        } else if let Some(v) = trimmed.strip_prefix("Description:") {
            description = v.trim().to_string();
        }
    }
    if let Some(name) = name {
        devices.push(PinnableDevice { name, description });
    }
    devices
}

/// The devices `aplay -L`/`arecord -L` lists. A PCM name is a line with no leading space; the
/// indented lines that follow are its description, of which the first is kept.
fn alsa_devices(tool: &str) -> Vec<PinnableDevice> {
    parse_alsa_pcms(&tool_output(sound_tool(tool).arg("-L")).unwrap_or_default())
}

/// The devices of `aplay -L`/`arecord -L` output.
fn parse_alsa_pcms(text: &str) -> Vec<PinnableDevice> {
    let mut devices: Vec<PinnableDevice> = Vec::new();
    for line in text.lines() {
        if line.is_empty() {
            continue;
        }
        if line.starts_with(char::is_whitespace) {
            if let Some(last) = devices.last_mut()
                && last.description.is_empty()
            {
                last.description = line.trim().to_string();
            }
        } else {
            devices.push(PinnableDevice {
                name: line.to_string(),
                description: String::new(),
            });
        }
    }
    devices
}

#[cfg(test)]
mod sound_device_tests {
    use super::{PinnableDevice, pactl_from, parse_alsa_pcms, parse_pactl_list, sound_tool};

    #[test]
    fn a_sound_tool_is_asked_in_a_fixed_locale() {
        // Forced so the English `Name:`/`Description:` field names the parser keys on come out
        // whatever the host's language; the parser finds nothing in a translated dump, which the
        // forced locale keeps it from ever seeing.
        let command = sound_tool("pactl");
        let locale = command
            .get_envs()
            .find(|(k, _)| *k == std::ffi::OsStr::new("LC_ALL"))
            .and_then(|(_, v)| v);
        assert_eq!(locale, Some(std::ffi::OsStr::new("C.UTF-8")));

        // A German dump (what an un-forced locale would give) parses to no devices.
        let german = "Sink #42\n\tStatus: SUSPENDED\n\tBeschreibung: Eingebaute Audiogeräte\n";
        assert!(parse_pactl_list(german).is_empty());
    }

    fn device(name: &str, description: &str) -> PinnableDevice {
        PinnableDevice {
            name: name.to_string(),
            description: description.to_string(),
        }
    }

    #[test]
    fn pactl_list_pairs_each_name_with_its_description() {
        // `pactl list sinks`/`sources` opens each block with an unindented header and carries
        // indented `Name:` and `Description:` fields.
        let text = "Source #42\n\
                    \tState: SUSPENDED\n\
                    \tName: alsa_input.pci-0000_00_1f.3.analog-stereo\n\
                    \tDescription: Built-in Audio Analog Stereo\n\
                    \tDriver: PipeWire\n\
                    Source #43\n\
                    \tName: alsa_output.pci-0000_00_1f.3.analog-stereo.monitor\n\
                    \tDescription: Monitor of Built-in Audio\n";
        assert_eq!(
            parse_pactl_list(text),
            [
                device(
                    "alsa_input.pci-0000_00_1f.3.analog-stereo",
                    "Built-in Audio Analog Stereo"
                ),
                device(
                    "alsa_output.pci-0000_00_1f.3.analog-stereo.monitor",
                    "Monitor of Built-in Audio"
                ),
            ]
        );
        assert!(parse_pactl_list("").is_empty());
    }

    #[test]
    fn a_pactl_device_without_a_description_falls_back_to_its_name() {
        let text = "Sink #1\n\tName: bare_sink\n";
        let devices = parse_pactl_list(text);
        assert_eq!(devices, [device("bare_sink", "")]);
        assert_eq!(devices[0].label(), "bare_sink");
    }

    #[test]
    fn pactl_that_could_not_list_is_kept_apart_from_a_host_with_no_devices() {
        let sink = "Sink #1\n\tName: spk\n\tDescription: Speaker\n";
        let src = "Source #1\n\tName: mic\n\tDescription: Mic\n";
        // Both ran and found none: a host that genuinely has no pinnable devices, not a failure.
        let none = pactl_from(Ok(String::new()), Ok(String::new()));
        assert!(none.outputs.is_empty() && none.inputs.is_empty());
        assert_eq!(none.missing_tool, None);
        // Both could not be run (missing, or present but exiting non-zero): could not be listed.
        assert_eq!(
            pactl_from(Err(true), Err(false)).missing_tool,
            Some("pactl")
        );
        // Only sources failed: still "could not be listed", though the sinks parsed.
        let half = pactl_from(Ok(sink.into()), Err(false));
        assert_eq!(half.missing_tool, Some("pactl"));
        assert_eq!(half.outputs.len(), 1);
        assert!(half.inputs.is_empty());
        // Both ran: the devices, no missing_tool.
        let ok = pactl_from(Ok(sink.into()), Ok(src.into()));
        assert_eq!(ok.missing_tool, None);
        assert_eq!(ok.outputs.len(), 1);
        assert_eq!(ok.inputs.len(), 1);
    }

    #[test]
    fn alsa_names_are_the_unindented_lines_with_their_first_indented_description() {
        // A second indented line (ALSA gives several) does not overwrite the first description.
        let text = "default\n    Default Audio Device\nhw:CARD=PCH,DEV=0\n    HDA Intel PCH, ALC256 Analog\n    Direct hardware device without any conversions\n";
        assert_eq!(
            parse_alsa_pcms(text),
            [
                device("default", "Default Audio Device"),
                device("hw:CARD=PCH,DEV=0", "HDA Intel PCH, ALC256 Analog"),
            ]
        );
    }
}

/// A way to end a process (`ENDS`).
pub struct End {
    /// Sends it to the process.
    pub send: fn(&Held),
    /// What a stop says once the process has ended.
    pub said: &'static str,
    /// Whether QEMU takes it as QMP's `quit`, and so ends as after one, in up to `QUIT_WAIT`:
    /// SIGTERM, whose handler sets the request `quit` sets (`qemu_system_killed` in QEMU's
    /// system/runstate.c, `qmp_quit` in its monitor/qmp-cmds.c), and which after a `quit` asks
    /// nothing more. **Read** from QEMU's code.
    pub quits: bool,
}

/// How long QEMU's teardown of the reims-graphics device at its quit waits for the reads of the
/// device's displays under way: 5 s, `REIMS_GRAPHICS_PCI_READ_END_MS`
/// (vendor/qemu/hw/display/reims-graphics-pci.c, `reims_graphics_pci_read_ended`). **Read** from
/// QEMU's code, which waits so on every host.
pub const DISPLAY_READS_END: std::time::Duration = std::time::Duration::from_secs(5);

/// How long the library's release of its last graphics device, which that teardown runs after
/// the reads, waits for the device's threads, objects and GPU work: 5 s (reims_vgpu.h,
/// `rvg_graphics_device_release`; the library's `LET_GO_BOUND`). **Read** from the library's
/// code, which waits so on every host.
pub const DEVICE_RELEASE: std::time::Duration = std::time::Duration::from_secs(5);

/// The longest flush of the guest's disk measured, which QEMU runs once the device's teardown has
/// returned (`vm_shutdown` flushes after the VM's state change handlers): a flush writing back
/// about 1 GB the guest had just written took 1.01 s, and a guest flush waits behind btrfs's
/// transaction commit, which took up to 2.5 s, so 3.51 s. **Measured** on Linux 7.3.3 hosts with
/// `/home` on btrfs, 2026-11-11 and 12 (docs/qemu.md, "Linux hosts: the guest's disk"). Not
/// measured on macOS or Windows hosts, whose waits take Linux's figure.
pub const DISK_FLUSH_MEASURED: std::time::Duration = std::time::Duration::from_millis(3_510);

/// How long the library's quiesce at the end of QEMU's cleanup may take: 5 s,
/// `REIMS_GRAPHICS_PCI_QUIESCE_MS` (vendor/qemu/hw/display/reims-graphics-pci.c,
/// `reims_graphics_pci_quiesce`, which calls reims_vgpu.h's `rvg_quiesce_for_exit`). **Read**
/// from QEMU's code, which waits so on every host.
pub const LIBRARY_QUIESCE: std::time::Duration = std::time::Duration::from_secs(5);

/// The longest QEMU's exit after QMP's `quit` may take, `rest` the longest whole exit measured on
/// the host's OS (`QEMU_EXIT_MEASURED`). Its waits, in order: the reims-graphics device's
/// teardown as the VM stops ([`DISPLAY_READS_END`], then [`DEVICE_RELEASE`]), the flush of the
/// guest's disk ([`DISK_FLUSH_MEASURED`]), the library's quiesce at the end of QEMU's cleanup
/// ([`LIBRARY_QUIESCE`]), and the rest of the exit.
pub const fn qemu_exit_bound(rest: std::time::Duration) -> std::time::Duration {
    DISPLAY_READS_END
        .saturating_add(DEVICE_RELEASE)
        .saturating_add(DISK_FLUSH_MEASURED)
        .saturating_add(LIBRARY_QUIESCE)
        .saturating_add(rest)
}

/// Whether `wait`, how long a stop waits for QEMU to end after QMP's `quit` before it ends it
/// (`QUIT_WAIT`, then `ENDS`), covers QEMU's exit ([`qemu_exit_bound`]) with `rest`.
pub const fn covers_qemu_exit(wait: std::time::Duration, rest: std::time::Duration) -> bool {
    wait.as_nanos() >= qemu_exit_bound(rest).as_nanos()
}

/// A file a process holds open (`open_file`): what tells it from another, its device and inode
/// as `file_id` gives them for a path, and its path as the OS names it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenFile {
    pub id: (u64, u64),
    pub path: std::path::PathBuf,
}

/// A local date and time, by the host's clock and time zone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LocalTime {
    pub year: i32,
    /// 1 to 12.
    pub month: u32,
    /// 1 to 31.
    pub day: u32,
    pub hour: u32,
    pub minute: u32,
    pub second: u32,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::time::Duration;

    /// A rename Windows refuses while another program holds the file goes through once it lets
    /// go; one held past the bound gives the refusal, and any other error comes at once. The
    /// pauses start short and none is over 50 ms, so a save among others' gets many tries.
    #[test]
    fn a_rename_is_tried_again_while_the_file_is_held() {
        let tries = Cell::new(0);
        let pauses = RefCell::new(Vec::new());
        let run = |refused: i32, times: u32, bound: u32| {
            tries.set(0);
            pauses.borrow_mut().clear();
            let rename = || {
                tries.set(tries.get() + 1);
                if tries.get() > times {
                    return Ok(());
                }
                Err(std::io::Error::from_raw_os_error(refused))
            };
            let pause = |p: Duration| pauses.borrow_mut().push(p.as_millis());
            let done = while_held(rename, || tries.get() < bound, pause);
            (done.map_err(|e| e.raw_os_error().unwrap()), tries.get())
        };
        assert_eq!(run(5, 3, 10), (Ok(()), 4));
        assert_eq!(run(32, 3, 10), (Ok(()), 4));
        assert_eq!(run(32, 99, 10), (Err(32), 10));
        assert_eq!(*pauses.borrow(), [2, 4, 8, 16, 32, 50, 50, 50, 50]);
        assert_eq!(run(2, 1, 10), (Err(2), 1));
    }

    /// Windows moves a folder just written while a program still holds a file in it, once the
    /// program lets go within the bound.
    #[cfg(windows)]
    #[test]
    fn a_folder_with_a_file_held_open_is_moved_once_it_is_let_go() {
        use std::os::windows::fs::OpenOptionsExt;
        let d = std::env::temp_dir().join(format!("reims-ctl-held-folder-{}", std::process::id()));
        let (new, place) = (d.join("new"), d.join("place"));
        std::fs::create_dir_all(&new).unwrap();
        std::fs::write(new.join("f"), "f").unwrap();
        // FILE_SHARE_READ alone, as a scanner may open it.
        let held = (std::fs::OpenOptions::new().read(true).share_mode(1))
            .open(new.join("f"))
            .unwrap();
        let refused = rename_held(&new, &place, Duration::ZERO).unwrap_err();
        assert!(matches!(refused.raw_os_error(), Some(5 | 32)), "{refused}");
        let lets_go = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_secs(1));
            drop(held);
        });
        rename_held(&new, &place, HELD_FOLDER).unwrap();
        lets_go.join().unwrap();
        assert!(place.join("f").is_file() && !new.exists());
        // Onto a folder that is there, no wait helps, and none is made.
        std::fs::create_dir_all(&new).unwrap();
        let start = std::time::Instant::now();
        rename_held(&new, &place, HELD_FOLDER).unwrap_err();
        assert!(start.elapsed() < HELD_FOLDER / 2);
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// What reims-ctl writes goes to its place through [`rename_held`]: a plain rename gives up on
    /// Windows at the first program that holds the file, as a virus scanner does just after a
    /// write. The plain ones left are those whose failure loses nothing (a log's rotation, a move
    /// back or aside that is tried once), a suspend's, which only Linux has, and a link's on Linux
    /// and macOS, whose rename no program that holds a file stops.
    #[test]
    fn what_was_just_written_is_renamed_with_the_wait_for_who_holds_it() {
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut plain = std::collections::BTreeMap::new();
        let mut dirs = vec![src.clone()];
        while let Some(d) = dirs.pop() {
            for e in std::fs::read_dir(&d).unwrap() {
                let p = e.unwrap().path();
                if p.is_dir() {
                    dirs.push(p);
                    continue;
                }
                let name = p.strip_prefix(&src).unwrap().to_string_lossy().into_owned();
                let name = name.replace('\\', "/");
                // The tests' own, in a module at a file's end or a file of their own, and this one.
                if !name.ends_with(".rs") || name.ends_with("tests.rs") || name == "os.rs" {
                    continue;
                }
                let text = std::fs::read_to_string(&p).unwrap().replace('\r', "");
                let starts = [
                    "\n#[cfg(test)]\nmod tests {",
                    "\n#[cfg(test)]\npub(crate) mod tests {",
                ];
                let end = starts.iter().filter_map(|t| text.find(t)).min();
                let code = &text[..end.unwrap_or(text.len())];
                let n = code
                    .lines()
                    .filter(|l| l.contains("fs::rename(") && !l.trim_start().starts_with("//"))
                    .count();
                if n > 0 {
                    plain.insert(name, n);
                }
            }
        }
        let left = [
            ("create.rs", 1),
            ("os/unix.rs", 1),
            ("release/archive.rs", 2),
            ("runtime.rs", 3),
            ("suspend.rs", 4),
        ];
        let left = std::collections::BTreeMap::from(left.map(|(f, n)| (f.to_string(), n)));
        assert_eq!(plain, left, "rename what was just written with rename_held");
    }
}
