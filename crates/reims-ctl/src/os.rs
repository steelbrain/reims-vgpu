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

/// Writes `line` to stdout, where that still goes somewhere: a line for a terminal that closed is
/// lost, where `println!` would end the process.
pub fn say(line: &str) {
    use std::io::Write;
    let _ = writeln!(std::io::stdout(), "{line}");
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

/// A way to end a process, by its pid (`ENDS`).
pub struct End {
    /// Sends it to the process.
    pub send: fn(i32),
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
