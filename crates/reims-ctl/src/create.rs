//! Making a VM: its directory, disks, firmware and `vm.toml`, then its registry entry.
//!
//! An x86-64 VM (`q35-x86_64`) boots OpenCore from an OpenCore image of its own, with its own OVMF
//! code and variables: made for it by reims-util, holding the guest's kexts for reims-vgpu's own
//! device where the VM is on it ([`reims_util::kext_args`]), and presenting the Mac an existing
//! disk's macOS ran on where the image it booted from is beside it ([`disks_mac`]), or copies of an
//! image given and the OVMF beside it ([`firmware_beside`]). Its disk is a new one or an existing
//! one, copied (a reflink where the file system can make one, else a full copy, which says so
//! first: copy.rs) or used in place. A new disk needs an installer: one reims-util downloads from
//! Apple (reims_util.rs), before the VM's directory is made, so a download stopped part way leaves
//! no VM half made, or one given. An installer is used in place, except a DMG, which qemu-img
//! converts to a raw image in the VM's directory, saying how far it is ([`installer_media`]). A
//! VM's settings name its graphics: reims-vgpu's own device unless the create chose another, and
//! its system disk's controller: NVMe ([`DiskController`]).
//!
//! An arm64 VM (`vmapple-arm64`) is macOS restored from an IPSW onto a new raw disk
//! (restore.rs), with the auxiliary storage and ECID the restore leaves beside it, on reims-vgpu's
//! own device. Its IPSW is found, and downloaded where it isn't here (ipsw.rs), before its
//! directory is made; the restore checks the space it writes before it writes anything. An IPSW
//! makes an arm64 VM on any host that runs one, so on Linux on x86-64, whose default is an x86-64
//! VM, `--ipsw` picks it. Or it is another app's VM, as UTM's, that Apple's Virtualization framework
//! runs, whose disk, auxiliary storage and machine identifier are copied (import.rs): a folder given
//! as the disk picks that.
//!
//! A VM's directory on a FAT file system, which holds no file of 4 GiB or more, is refused for a
//! disk that can grow past that, before any download or write, and so is a download that FAT
//! can't hold into an installers directory on one ([`check_fits`]), and a qcow2 disk on one
//! that grows past it, used in place, at a create and at each start ([`check_image_fits`]).
//! exFAT holds any.
//!
//! A disk QEMU reads as neither qcow2 nor raw, a VDI, VMDK or VHD among them, is converted to
//! qcow2 in the VM's directory at a create, copied or given to use in place alike, the original
//! only read ([`foreign_disk`], [`convert_disk`]); one whose conversion would not keep the same
//! disk (encrypted, or holding snapshots) is refused. A start refuses such a disk, with how to
//! convert it ([`check_disk_format`]).
//!
//! A disk to copy that lies over a backing file, which holds what the disk itself doesn't, is
//! copied with all the images under it into one qcow2 disk, so the new VM needs none of them. It
//! is refused where one of them can't be opened. An encrypted qcow2 disk, which no VM can open, is
//! refused.

use crate::ask::{LIMIT, LONG, ask, ask_within};
use crate::copy;
use crate::gpu;
use crate::host::{Host, Profile};
use crate::import::Parts;
use crate::install;
use crate::ipsw;
use crate::opencore::{self, Identity};
use crate::paths::{self, file_name};
use crate::prebuilt::WifiDrivers;
use crate::reims_util::{self, Download};
use crate::restore::{self, Restorer};
use crate::vm::*;
use anyhow::{Context, Result, bail};
use reims_restore::sys::steps;
use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImportMode {
    /// A copy in the VM's directory: a reflink (btrfs, XFS) or clone (APFS) where the image and
    /// the directory are on one file system that makes them, else a full copy, which says so
    /// first where it is long ([`copy`]).
    Copy,
    /// The image itself.
    InPlace,
}

impl ImportMode {
    pub fn parse(s: &str) -> Result<ImportMode> {
        Ok(match s {
            "copy" | "clone" => ImportMode::Copy,
            "in-place" | "inplace" | "link" => ImportMode::InPlace,
            _ => bail!("import mode is copy or in-place, not {s:?}"),
        })
    }
}

#[derive(Clone, Debug)]
pub enum DiskSource {
    New { size_mib: u64 },
    Existing { path: PathBuf, mode: ImportMode },
}

#[derive(Clone, Debug)]
pub struct Spec {
    pub name: String,
    pub dir: Option<PathBuf>,
    pub profile: Option<Profile>,
    pub cpus: Option<u32>,
    /// The threads of each core, of an x86-64 VM's ([`cpu_layout`]).
    pub threads_per_core: Option<u32>,
    pub memory_mib: Option<u64>,
    pub disk: Option<DiskSource>,
    /// The graphics device; none for the default, reims-vgpu's own.
    pub graphics: Option<Graphics>,
    pub display: Display,
    pub gpu: Gpu,
    pub logs: bool,
    pub audio: bool,
    /// Its network card: on unless said off (an offline installer installs best without one). Off,
    /// an arm64 VM keeps its card, on no backend (`qemu::nic`).
    pub network: bool,
    /// The card on the host's own network ([`crate::bridge`]), not behind the host.
    pub bridged: bool,
    /// The host's Wi-Fi and Bluetooth ([`crate::wireless`]): off unless said on.
    pub wireless: bool,
    pub ssh_port: Option<u16>,
    /// The host ports forwarded into the guest over user networking ([`Forward`]).
    pub forwards: Vec<Forward>,
    pub mac: Option<String>,
    // q35
    /// macOS to download from Apple, for the installer.
    pub macos: Option<Download>,
    pub opencore: Option<PathBuf>,
    pub installer: Option<PathBuf>,
    /// The macOS installer's language, as NVRAM's prev-lang:kbd holds it (`en-US:0`); empty
    /// leaves it unset, so the installer asks.
    pub prev_lang: String,
    // vmapple
    /// The IPSW an arm64 VM's macOS is restored from: its path, or a release downloaded from
    /// Apple, `latest` (the newest supported macOS), a version or a build (ipsw.rs).
    pub ipsw: Option<String>,
}

impl Spec {
    pub fn new(name: &str) -> Spec {
        Spec {
            name: name.into(),
            dir: None,
            profile: None,
            cpus: None,
            threads_per_core: None,
            memory_mib: None,
            disk: None,
            graphics: None,
            display: Display::default(),
            gpu: Gpu::default(),
            logs: false,
            audio: true,
            network: true,
            bridged: false,
            wireless: false,
            ssh_port: None,
            forwards: Vec::new(),
            mac: None,
            macos: None,
            opencore: None,
            installer: None,
            prev_lang: String::new(),
            ipsw: None,
        }
    }
}

/// A host that a test or a picture has in the place of its own: its cores, the logical CPUs a
/// process may run on, and its RAM in MiB.
type Another = (HostCores, u32, u64);

#[cfg(any(test, feature = "samples"))]
thread_local! {
    static ANOTHER: std::cell::Cell<Option<Another>> = const { std::cell::Cell::new(None) };
}

/// Has this thread take its host for one of `cores`, which run `logical` threads together, and
/// `memory_mib` of RAM: what a test or a picture shows is then the same on every host.
#[cfg(any(test, feature = "samples"))]
pub fn on_a_host_of(cores: HostCores, logical: u32, memory_mib: u64) {
    ANOTHER.set(Some((cores, logical, memory_mib)));
}

/// `on_a_host_of`'s host, where one is given.
fn another_host() -> Option<Another> {
    #[cfg(any(test, feature = "samples"))]
    return ANOTHER.get();
    #[cfg(not(any(test, feature = "samples")))]
    None
}

/// The host's cores by their kinds, where they are known.
pub fn host_cores() -> Option<HostCores> {
    match another_host() {
        Some((cores, ..)) => Some(cores),
        None => crate::os::host_cores(),
    }
}

/// The logical CPUs this process may run on: on Linux those of its affinity mask, fewer where its
/// cgroup's CPU quota allows fewer, and on a Mac the online CPUs (std's `available_parallelism`);
/// on Windows the CPUs of the process's affinity mask ([`crate::os::affinity_cpus`]), which std
/// does not read there.
pub fn host_cpus() -> u32 {
    if let Some((_, logical, _)) = another_host() {
        return logical;
    }
    crate::os::affinity_cpus()
        .or_else(|| {
            std::thread::available_parallelism()
                .ok()
                .map(|n| n.get() as u32)
        })
        .unwrap_or(4)
}

/// What a host has for a VM's vCPUs: the logical CPUs that this process may run on
/// ([`host_cpus`]), and how many vCPUs the VM gets at most where what runs it takes fewer than those
/// ([`crate::engine::threads`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Threads {
    pub present: u32,
    pub most: Option<u32>,
}

impl From<u32> for Threads {
    fn from(present: u32) -> Threads {
        Threads {
            present,
            most: None,
        }
    }
}

impl Threads {
    /// What this host has for a VM of `profile`, as far as this process knows what would run it.
    fn here(profile: Profile) -> Threads {
        let host = Host::current();
        let runs = crate::engine::known(profile, host);
        crate::engine::threads(host, runs.own(), host_cpus())
    }

    /// Why a VM gets no more, a clause.
    fn why(self) -> String {
        let threads = count_of(self.present, "thread");
        match self.most {
            None => format!("this host gives reims-ctl {threads}"),
            Some(most) => format!(
                "on Windows an arm64 VM takes at most {most} for now where the host has {threads}"
            ),
        }
    }
}

/// The vCPUs a VM that asks for `asked` gets on a host that has `threads` for it: what it asks for,
/// and at most those. Its settings keep `asked`, so a host with as many CPUs gives it all of them
/// again.
pub fn vm_cpus(asked: u32, threads: impl Into<Threads>) -> u32 {
    let threads = threads.into();
    asked.min(threads.most.unwrap_or(threads.present).max(1))
}

/// An x86-64 VM's vCPUs as its guest sees them: `cores` of one socket, each of `threads`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuLayout {
    pub cores: u32,
    pub threads: u32,
}

impl CpuLayout {
    pub fn cpus(self) -> u32 {
        self.cores * self.threads
    }
}

/// The layout of the `cpus` vCPUs a VM gets ([`vm_cpus`]) whose settings give each core `asked`
/// threads, or nothing, on a host whose process may run on `logical` CPUs and whose `cores` are
/// known, or not. Where they give nothing, an even count above the cores of a host that runs two
/// threads on each is half as many cores of two threads, as the host's own are, and any other is a
/// core for each vCPU. So is an odd count of a VM that asks for two, which only a host with fewer
/// CPUs than it asks for gives it.
pub fn cpu_layout(
    cpus: u32,
    asked: Option<u32>,
    logical: u32,
    cores: Option<HostCores>,
) -> CpuLayout {
    let two = match asked {
        Some(n) => n == 2,
        None => (cores.and_then(|c| c.with_two_threads(logical)))
            .is_some_and(|n| cpus > n && cpus <= 2 * n),
    };
    match two && cpus.is_multiple_of(2) {
        true => CpuLayout {
            cores: cpus / 2,
            threads: 2,
        },
        false => CpuLayout {
            cores: cpus,
            threads: 1,
        },
    }
}

/// The layout this host gives a VM of `cpus` whose settings give each core `asked` threads.
fn layout_here(cpus: u32, asked: Option<u32>) -> CpuLayout {
    cpu_layout(cpus, asked, host_cpus(), host_cores())
}

/// The layout a form shows of the VM of `c`, and its changes start from: what its next start gives
/// it on a host with as many CPUs as it asks for. An arm64 VM's cores have a thread each.
pub fn layout_of(c: &VmConfig) -> CpuLayout {
    match c.profile {
        Profile::Q35X86_64 => layout_here(c.cpus, c.threads_per_core),
        Profile::VmappleArm64 => CpuLayout {
            cores: c.cpus,
            threads: 1,
        },
    }
}

/// Gives `c` the layout `new`, which a form was filled in with: nothing changes where it is the
/// one it has. The threads are saved where they are changed, or where the count alone would be laid
/// out in another way.
pub fn lay_out(c: &mut VmConfig, new: CpuLayout) -> Result<()> {
    let was = layout_of(c);
    if new == was {
        return Ok(());
    }
    c.cpus = new
        .cores
        .checked_mul(new.threads)
        .context("too many CPUs")?;
    if new.threads != was.threads || layout_of(c) != new {
        c.threads_per_core = Some(new.threads);
    }
    Ok(())
}

/// `n` of what `one` names one of.
fn count_of(n: u32, one: &str) -> String {
    match n {
        1 => format!("1 {one}"),
        n => format!("{n} {one}s"),
    }
}

/// What a start says, after "the VM", where a VM asks for more vCPUs than the threads, by the name
/// people know logical CPUs by, that the host gives this process ([`vm_cpus`]); None where it gets
/// what it asks for.
pub fn cpus_note(asked: u32, threads: impl Into<Threads>) -> Option<String> {
    let threads = threads.into();
    let gets = vm_cpus(asked, threads);
    if gets == asked {
        return None;
    }
    Some(format!(
        "asks for {asked} vCPUs; {}, so it gets {gets}",
        threads.why()
    ))
}

/// [`cpus_note`] as a sentence of a QEMU command's comment (`reims-ctl command`, a report's
/// launch.sh), after a newline; empty where the VM gets what it asks for.
pub fn cpus_comment(asked: u32, threads: impl Into<Threads>) -> String {
    cpus_note(asked, threads)
        .map(|n| format!("\nThe VM {n}."))
        .unwrap_or_default()
}

/// The vCPUs `show` and the interface's details give the VM of `c` on a host that has `threads` for
/// it: the count it asks for, how they are laid out where its cores have two threads, and what it
/// gets where that is fewer.
pub fn cpus_line(c: &VmConfig, threads: impl Into<Threads>) -> String {
    let threads = threads.into();
    let (asked, gets) = (c.cpus, vm_cpus(c.cpus, threads));
    if gets != asked {
        return format!("{asked} ({}: the VM gets {gets})", threads.why());
    }
    match layout_of(c) {
        CpuLayout { cores, threads: 2 } => {
            format!("{asked} ({}, 2 threads each)", count_of(cores, "core"))
        }
        _ => asked.to_string(),
    }
}

/// The host's RAM in MiB.
pub fn host_memory_mib() -> u64 {
    (another_host().map(|(.., memory)| memory))
        .or_else(crate::os::memory_mib)
        .unwrap_or(16 * 1024)
}

/// The vCPUs of a new VM of `profile`, where its create names none ([`cpus_for`], of
/// [`crate::os::host_cores`]):
/// - on a CPU whose cores are of one kind, one for each core, of at most 8, and where each core
///   runs two threads and this process may run on them all, one for each thread, so 16 of 8 cores;
///   at least 2; an arm64 VM, whose code is translated there, and any VM on a Windows host get one
///   for each core;
/// - on an x86-64 host that lists efficiency cores beside others (a hybrid Intel CPU), its
///   performance cores and half its efficiency cores, at least 2 and at most 16; an arm64 VM, whose
///   code is translated there, one for each performance core, but 6 where there are fewer of those, and
///   never more than an x86-64 VM ([`emulated_cores_for`]);
/// - on any other host, half its logical CPUs, at least 2 and at most 8: a Mac, an arm64 Linux
///   host, and one whose cores cannot be read.
///
/// One for each core was measured with 4 and with 6 cores, one thread of each, of a Ryzen 9 7940HS
/// under its Radeon 780M, macOS 26.7.2, three boots at each count, the host's compositor on the
/// same cores: the guest did 1.96 and 1.90 times the work on all its CPUs that it did at half the
/// count, the same on one, and a page scrolled at 60 a second as before, alone or beside that
/// work. A CPU of 8 cores without SMT is extrapolated.
///
/// One for each thread was measured on the 8 cores of a Ryzen 7 7840HS under its Radeon 780M, macOS
/// 26.7.2, two boots at each count (docs/qemu.md, "x86-64 macOS guests: the default vCPU count"):
/// at 16 the guest did 1.16 to 1.37 times the work on all its CPUs that it did at 8, 0.99 on one,
/// and a scroll, a movie and a WebGL scene beside that work showed no later. Every other count of
/// cores with two threads is extrapolated. A hybrid Intel CPU's second threads are unmeasured and
/// not counted, and no vCPU was tied to a thread of the host.
///
/// On Windows the same was measured on the 6 cores of a Core i7-8700B under its UHD Graphics 630,
/// two boots at each count (docs/qemu.md): at 12 the guest did 1.25 to 1.33 times the work of 6 on
/// all its CPUs, but a scroll beside that work showed 46 and 52 frames a second, where 6 showed 55
/// and 58, with 126 and 93 of them late, where 6 had 42 and 14. So a VM gets one for each core there.
///
/// The hybrid count was measured on a Core Ultra 9 275HX (8 performance and 16 efficiency cores,
/// no SMT) under an RTX 5080 Laptop GPU, macOS 26.7.2, two cold boots at each count (docs/qemu.md,
/// "x86-64 macOS guests: the default vCPU count"): Geekbench 7.1.0's multi-core workloads ran 1.14
/// times as fast in wall time at 16 vCPUs as at 8, and 1.10 times at 12, the single-core ones the
/// same, and Unigine Heaven's present intervals no worse at 16. Text Processing (0.985) and Photo
/// Editor (0.963 to 0.980) ran slower at 16, where a third of the vCPUs' time fell on efficiency
/// cores; 12 missed only by 1 ms of Heaven's p99 interval, the log's resolution. The half weight
/// comes from that one host's shape: another hybrid shape's count is extrapolated (6 performance
/// and 8 efficiency cores give 10, 2 and 8 give 6), and so is Windows, as that host ran Linux; a
/// host of one kind above 8 cores counts 8 of them, unmeasured.
pub fn default_layout(profile: Profile) -> CpuLayout {
    let (logical, cores) = (host_cpus(), host_cores());
    match profile {
        Profile::Q35X86_64 => cpus_for(logical, cores, on_windows()),
        Profile::VmappleArm64 => CpuLayout {
            cores: vm_cpus(emulated_cores_for(logical, cores), Threads::here(profile)),
            threads: 1,
        },
    }
}

/// Whether the host is a Windows one; what [`another_host`] stands for is not.
fn on_windows() -> bool {
    cfg!(windows) && another_host().is_none()
}

/// [`default_layout`] of an x86-64 VM for a host, a Windows one or not, whose process may run on
/// `logical` CPUs and whose `cores` are known, or not.
fn cpus_for(logical: u32, cores: Option<HostCores>, windows: bool) -> CpuLayout {
    let two = cores.and_then(|c| c.with_two_threads(logical));
    match two.filter(|_| !windows) {
        Some(n) => CpuLayout {
            cores: n.min(8),
            threads: 2,
        },
        None => CpuLayout {
            cores: cores_for(logical, cores),
            threads: 1,
        },
    }
}

/// The cores of a new VM whose cores have a thread each. The host's count for no more than
/// `logical`.
fn cores_for(logical: u32, cores: Option<HostCores>) -> u32 {
    match cores {
        Some(HostCores {
            performance: n,
            efficiency: 0,
        })
        | Some(HostCores {
            performance: 0,
            efficiency: n,
        }) => n.min(logical).clamp(2, 8),
        Some(c) => {
            let n = c.performance + c.efficiency / 2;
            n.min(logical).clamp(2, 16)
        }
        None => (logical / 2).clamp(2, 8),
    }
}

/// The cores of a new arm64 VM. On a host with two kinds of cores, which only an x86-64 one is known
/// to have ([`host_cores`]), so that the VM is emulated, they are as many as its performance cores,
/// but 6 where those are fewer, and never more than [`cores_for`]'s; on any other host, that count.
///
/// Fewer vCPUs than an x86-64 VM gets keep the windows smoother, and cost work that is spread over
/// all of them. Measured with an arm64 macOS 27.3 on one laptop CPU of 6 performance and 8
/// efficiency cores, one or two starts at each count (docs/qemu.md, "x86-64 macOS guests: the
/// default vCPU count"). The VM's CPUs were emulated by
/// [Rootstock](https://github.com/steelbrain/rootstock), an ARM translator in beta, under QEMU: a
/// window dragged for 12 s showed 7.5 gaps over 25 ms between its frames with 6 vCPUs, 31 with 10
/// and 27.5 with 14 (medians), and 280 short programs side by side took 3.15 s with 6 and 2.44 s
/// with 10. A VM that runs on QEMU's TCG has the same count, which was not measured there: it is
/// extrapolated, as every other shape's is. The 6 below which it does not go is a
/// choice, not measured.
fn emulated_cores_for(logical: u32, cores: Option<HostCores>) -> u32 {
    let most = cores_for(logical, cores);
    match cores {
        Some(c) if c.performance > 0 && c.efficiency > 0 => c.performance.max(6).min(most),
        _ => most,
    }
}

/// The vCPUs of a new VM of `profile` that asks for `cpus` of them and for `threads` a core, or for
/// neither, and the threads its settings then name: those it asks for, and its default's where the
/// count alone would be laid out in another way, as 16 on a host of 16 cores.
fn cpus_of(profile: Profile, cpus: Option<u32>, threads: Option<u32>) -> (u32, Option<u32>) {
    let default = default_layout(profile);
    match (cpus, threads) {
        (Some(cpus), threads) => (cpus, threads),
        (None, Some(threads)) => (default.cores * threads, Some(threads)),
        (None, None) => {
            let same =
                profile == Profile::VmappleArm64 || layout_here(default.cpus(), None) == default;
            (default.cpus(), (!same).then_some(default.threads))
        }
    }
}

/// What a create of an x86-64 VM whose form was filled in with `new` names: its vCPUs, and the
/// threads of each core where they are not the default's or the count alone would be laid out in
/// another way.
pub fn asked_of(profile: Profile, new: CpuLayout) -> Result<(u32, Option<u32>)> {
    let cpus = new
        .cores
        .checked_mul(new.threads)
        .context("too many CPUs")?;
    let named = profile == Profile::Q35X86_64
        && (new.threads != default_layout(profile).threads || layout_here(cpus, None) != new);
    Ok((cpus, named.then_some(new.threads)))
}

/// What a form says of the cores of a VM of `profile`: the host's, and its threads named as such,
/// and the count to give a VM ([`default_layout`]).
pub fn cores_help(profile: Profile) -> String {
    cores_help_for(default_layout(profile).cores, host_cpus(), shown_cores())
}

/// What the cores of a VM of `profile` are of, beside their number in a form: the host's, or its
/// threads where its cores aren't known, and no more than such a VM can have.
pub fn cores_unit(profile: Profile) -> String {
    let most = vm_cpus(
        profile.cpus_max(),
        Threads {
            present: u32::MAX,
            ..Threads::here(profile)
        },
    );
    match shown_cores() {
        Some(c) => format!("up to {}", (c.performance + c.efficiency).min(most)),
        None if host_cpus() > most => format!("up to {most}"),
        None => format!("up to {}", count_of(host_cpus(), "thread")),
    }
}

/// The count past which the cores of a VM of `profile` are more in a form than the host has, or than
/// such a VM gets there, and what the form says then; None where the cores aren't known, or run one
/// thread each, as a VM gets no more than those anyway ([`vm_cpus`]).
pub fn cores_over(profile: Profile) -> Option<(u32, String)> {
    cores_over_of(Threads::here(profile), shown_cores())
}

/// [`cores_over`] of a host that has `threads` for the VM and `cores`, where those are known.
fn cores_over_of(threads: Threads, cores: Option<HostCores>) -> Option<(u32, String)> {
    let shared = cores.and_then(|c| cores_over_for(threads.present, c));
    let Some(most) = threads.most else {
        return shared;
    };
    let said = format!("On Windows an arm64 VM gets at most {most} for now.");
    Some(match shared {
        Some((n, shared)) if n < most => (n, format!("{shared} {said}")),
        _ => (most, said),
    })
}

/// What a form says of the threads of an x86-64 VM's cores: what two are, and which to pick.
pub fn threads_help() -> String {
    threads_help_for(host_cpus(), host_cores(), on_windows())
}

/// [`threads_help`] of a host, a Windows one or not, of `logical` CPUs and `cores`.
fn threads_help_for(logical: u32, cores: Option<HostCores>, windows: bool) -> String {
    let n = cpus_for(logical, cores, windows).threads;
    let why = match cores {
        _ if n == 2 => format!("This host's cores run two threads each: we recommend {n}."),
        Some(c) if c.with_two_threads(logical).is_some() => format!(
            "On Windows, macOS then does more work at once, but its display shows more late frames \
             while it is that busy: we recommend {n}."
        ),
        Some(c) if c.performance > 0 && c.efficiency > 0 => {
            format!("This host has two kinds of cores, on which 2 is untested: we recommend {n}.")
        }
        Some(c) if logical <= c.performance + c.efficiency => {
            format!("This host's cores have one thread each to give: we recommend {n}.")
        }
        _ => format!("We recommend {n} on this host."),
    };
    format!("With 2, macOS gets two CPUs on each core, as on a Mac with Hyper-Threading. {why}")
}

/// What a form says beside the threads of a VM of `layout`: the CPUs macOS then has.
pub fn cpus_said(layout: CpuLayout) -> String {
    format!("{} in macOS", count_of(layout.cpus(), "CPU"))
}

/// What a form notes of `layout` where it has more CPUs than this host has for a VM.
pub fn cpus_short(layout: CpuLayout) -> Option<String> {
    let present = host_cpus();
    let gets = vm_cpus(layout.cpus(), present);
    (gets < layout.cpus()).then(|| {
        format!(
            "This host has {}: macOS gets {}.",
            count_of(present, "thread"),
            count_of(gets, "CPU")
        )
    })
}

/// The host's cores as a form names them.
#[cfg(not(target_os = "macos"))]
fn shown_cores() -> Option<HostCores> {
    host_cores()
}

/// The Mac's cores as a form names them: together, as its chips' kinds have names of their own.
#[cfg(target_os = "macos")]
fn shown_cores() -> Option<HostCores> {
    if another_host().is_some() {
        return host_cores();
    }
    crate::os::physical_cores().map(|performance| HostCores {
        performance,
        efficiency: 0,
    })
}

/// [`cores_help`] of a host of `logical` CPUs and `cores`, where those are known, for which `count`
/// is recommended.
fn cores_help_for(count: u32, logical: u32, cores: Option<HostCores>) -> String {
    let has = match cores {
        None => format!("runs {}", count_of(logical, "thread")),
        Some(c) => {
            let n = c.performance + c.efficiency;
            let kinds = match c {
                HostCores { efficiency: 0, .. } | HostCores { performance: 0, .. } => String::new(),
                c => format!(
                    ", {} performance and {} efficiency",
                    c.performance, c.efficiency
                ),
            };
            let threads = match logical.cmp(&n) {
                Ordering::Greater => format!(" ({logical} threads)"),
                Ordering::Equal => String::new(),
                // By this process's affinity mask, or its cgroup.
                Ordering::Less => format!(", and reims-ctl may use {logical} of its threads"),
            };
            format!("has {}{kinds}{threads}", count_of(n, "core"))
        }
    };
    format!("This host {has}: we recommend {count}.")
}

/// [`cores_over`] of a host of `logical` CPUs and `cores`.
fn cores_over_for(logical: u32, cores: HostCores) -> Option<(u32, String)> {
    let n = cores.performance + cores.efficiency;
    let said = format!("That is more than this host's {n} cores, which the VM's CPUs then share.");
    (logical > n).then_some((n, said))
}

/// The host's physical cores by kind, each core once however many threads it runs. A CPU of one
/// kind has performance cores alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostCores {
    pub performance: u32,
    pub efficiency: u32,
}

impl HostCores {
    /// How many cores there are where they are of one kind and each runs two threads, all of them
    /// among the `logical` CPUs this process may run on; None on any other host, a hybrid CPU's
    /// among them, whose performance cores alone may run two.
    fn with_two_threads(self, logical: u32) -> Option<u32> {
        let one_kind = self.performance == 0 || self.efficiency == 0;
        let n = self.performance + self.efficiency;
        (one_kind && n > 0 && logical >= 2 * n).then_some(n)
    }

    /// The cores Linux's sysfs states ([`HostCores::of_sysfs`]), `read` giving a file's text.
    #[cfg(any(target_os = "linux", test))]
    pub fn of_files(read: impl Fn(&str) -> Option<String>) -> Option<HostCores> {
        let online = read("/sys/devices/system/cpu/online")?;
        // Linux lists Arrow Lake-H's low-power efficiency cores apart from its others.
        let atom = ["cpu_atom", "cpu_lowpower"]
            .map(|pmu| read(&format!("/sys/devices/{pmu}/cpus")).unwrap_or_default())
            .join(",");
        HostCores::of_sysfs(&online, Some(&atom), |cpu| {
            let dir = format!("/sys/devices/system/cpu/cpu{cpu}/topology");
            Some((
                read(&format!("{dir}/physical_package_id"))?,
                read(&format!("{dir}/core_id"))?,
            ))
        })
    }

    /// The cores Linux's sysfs states, from its text: `online`, the online CPUs'
    /// list (`/sys/devices/system/cpu/online`); `atom`, the efficiency cores' CPUs
    /// (the lists of the hybrid PMUs `cpu_atom` and `cpu_lowpower`, `/sys/devices/cpu_atom/cpus`,
    /// which only a hybrid Intel CPU has); and `topology`, each online CPU's
    /// `physical_package_id` and `core_id` (its
    /// `/sys/devices/system/cpu/cpuN/topology/` files). A core is one (package, core) pair, so
    /// a performance core's two threads count once; a core is an efficiency one where its CPUs
    /// are in `atom`, and none is where `atom` is absent or empty (not a hybrid CPU). None where
    /// any text does not parse or a CPU's topology is missing, where `atom` names a CPU that is not
    /// online, or where one core is listed as both kinds. Linux's alone, and the tests'.
    #[cfg(any(target_os = "linux", test))]
    pub fn of_sysfs(
        online: &str,
        atom: Option<&str>,
        topology: impl Fn(u32) -> Option<(String, String)>,
    ) -> Option<HostCores> {
        let online = cpu_list(online)?;
        let atom = cpu_list(atom.unwrap_or_default())?;
        if atom.iter().any(|c| !online.contains(c)) {
            return None;
        }
        let mut performance = std::collections::BTreeSet::new();
        let mut efficiency = std::collections::BTreeSet::new();
        for &cpu in &online {
            let (package, core) = topology(cpu)?;
            let core = (
                package.trim().parse::<u32>().ok()?,
                core.trim().parse::<u32>().ok()?,
            );
            if atom.contains(&cpu) {
                efficiency.insert(core);
            } else {
                performance.insert(core);
            }
        }
        if performance.intersection(&efficiency).next().is_some() {
            return None;
        }
        Some(HostCores {
            performance: performance.len() as u32,
            efficiency: efficiency.len() as u32,
        })
    }

    /// The cores in the records Windows' `GetLogicalProcessorInformationEx` writes of them: each a
    /// 32-bit relationship, its own size in 32 bits, a byte of flags and the core's efficiency
    /// class, which is higher for a faster core. The highest class's are the performance cores, and
    /// the others' the efficiency ones, as a hybrid Intel CPU's low-power ones are on Linux. None
    /// where the bytes hold no whole record. Windows' alone, and the tests'.
    #[cfg(any(windows, test))]
    pub fn of_records(mut records: &[u8]) -> Option<HostCores> {
        let mut classes = Vec::new();
        while !records.is_empty() {
            let size = u32::from_ne_bytes(records.get(4..8)?.try_into().ok()?);
            let record = records.get(..size as usize)?;
            classes.push(*record.get(9)?);
            records = &records[record.len()..];
        }
        let fastest = *classes.iter().max()?;
        let performance = classes.iter().filter(|c| **c == fastest).count() as u32;
        Some(HostCores {
            performance,
            efficiency: classes.len() as u32 - performance,
        })
    }
}

/// The CPUs a sysfs CPU list names ("0-7,16-23"), in order; None where it does not parse.
#[cfg(any(target_os = "linux", test))]
fn cpu_list(text: &str) -> Option<Vec<u32>> {
    let mut cpus = Vec::new();
    for part in text.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        match part.split_once('-') {
            Some((a, b)) => {
                let (a, b) = (a.parse::<u32>().ok()?, b.parse::<u32>().ok()?);
                if a > b {
                    return None;
                }
                cpus.extend(a..=b);
            }
            None => cpus.push(part.parse().ok()?),
        }
    }
    Some(cpus)
}

/// The RAM a new VM of `profile` gets, which the accelerator `engine` of QEMU's own runs, or none:
/// half the host's, or half of what is left beside what that accelerator takes.
pub fn default_memory_mib(profile: Profile, engine: Option<&str>) -> u64 {
    let own = engine.map_or(0, |e| {
        crate::engine::beside_ram_mib(profile, Host::current(), Some(e))
    });
    default_memory_of(host_memory_mib(), own)
}

/// [`default_memory_mib`] on a host of `host_mib`, `own_mib` of which the accelerator takes.
fn default_memory_of(host_mib: u64, own_mib: u64) -> u64 {
    ((host_mib.saturating_sub(own_mib) / 2) / 1024 * 1024).clamp(4096, 16384)
}

/// What is to be left of a computer's memory beside a VM's RAM, below which a VM given more than a
/// new one gets is said to leave too little ([`memory_left`]). It is for the computer's other
/// programs and for what the VM takes beyond its RAM, up to 2.5 GiB of it for the graphics
/// (measured, docs/known-issues.md). On a computer sold with 32 GB, a VM of 16 GiB left some 15:
/// it swapped, and the VM's CPUs stood still for up to 1.1 s at a time (a user's report). A Mac is
/// no different: macOS in the VM soon touches nearly all its RAM, and none of it comes back while
/// the VM runs.
const LEAVE_MIB: u64 = 16 << 10;

/// What `memory_mib` for a VM leaves of a computer's `host_mib`, where that is too little, with
/// `beside_mib` more taken by what runs it ([`crate::engine::beside_ram_mib`]). What a new VM gets by
/// itself, `new_mib`, never is, whatever the computer has.
fn memory_left_of(memory_mib: u64, new_mib: u64, host_mib: u64, beside_mib: u64) -> Option<u64> {
    let left = host_mib.saturating_sub(memory_mib);
    let leave = LEAVE_MIB + beside_mib;
    (memory_mib > new_mib && left < leave).then_some(left)
}

/// What `memory_mib` for a VM of `profile` leaves for all else on this computer, "15 GB", where that
/// is too little ([`memory_left_of`]). It goes by the memory that is installed, not by what is free
/// now, which a start looks at ([`crate::runtime::short_host_note`]).
fn memory_left(memory_mib: u64, profile: Profile) -> Option<String> {
    let host = Host::current();
    let runs = crate::engine::known(profile, host);
    let beside = crate::engine::beside_ram_mib(profile, host, runs.own());
    let new = default_memory_mib(profile, runs.own());
    let left = memory_left_of(memory_mib, new, host_memory_mib(), beside)?;
    Some(match left / 1024 {
        0 => "nothing".into(),
        gb => format!("{gb} GB"),
    })
}

/// What a form notes of a VM's memory that leaves this computer too little ([`memory_left`]).
pub fn memory_short(memory_mib: u64, profile: Profile) -> Option<String> {
    let left = memory_left(memory_mib, profile)?;
    Some(format!("That leaves {left} for everything else."))
}

/// What a create, a `set` and a start say of it, in a line: with what to do.
pub fn memory_note(memory_mib: u64, profile: Profile) -> Option<String> {
    let left = memory_left(memory_mib, profile)?;
    Some(format!(
        "{} for this VM leaves {left} for everything else on this computer. If it gets slow, \
         give the VM less.",
        crate::vm::format_mib(memory_mib)
    ))
}

pub fn default_dir(name: &str) -> PathBuf {
    paths::default_vms_dir().join(name)
}

/// The names whose [`default_dir`] a create refuses, as it holds something: a VM's files that a
/// delete kept, or the person's own. Not one that an interrupted create left, which the next
/// removes, or puts on the list where the VM in it is made ([`finish_left`]).
pub fn held_names() -> Vec<String> {
    let Ok(dirs) = steps::read_dir(paths::default_vms_dir()) else {
        return Vec::new();
    };
    dirs.flatten()
        .filter(|d| {
            steps::read_dir(d.path()).is_ok_and(|mut held| held.next().is_some())
                && !steps::exists(d.path().join(CREATING))
        })
        .filter_map(|d| d.file_name().into_string().ok())
        .collect()
}

/// What the create form's empty storage directory shows in place of the VM's name: its
/// placeholder is the default, `<default vms dir>/<name>` (tui.rs, `place_fields`).
pub const NAME_PLACEHOLDER: &str = "<name>";

/// Refuses a storage directory that still says [`NAME_PLACEHOLDER`]: the placeholder typed in as
/// it shows, where a name for the VM's folder was meant, which would make a folder named `<name>`.
pub fn check_dir(dir: &Path) -> Result<()> {
    if dir.to_string_lossy().contains(NAME_PLACEHOLDER) {
        bail!(
            "the storage directory still says {NAME_PLACEHOLDER}: replace {NAME_PLACEHOLDER} \
             with a name for the folder, or leave it empty for the default"
        );
    }
    Ok(())
}

/// Makes the VM, calling `progress` with each step, and registers it.
pub fn create(spec: Spec, host: Host, progress: &mut dyn FnMut(&str)) -> Result<Vm> {
    create_with(
        spec,
        host,
        progress,
        &restore::Pipeline,
        restore::cancel_flag(),
    )
}

/// [`create`] for a command: Ctrl-C and SIGTERM stop an x86-64 VM's create while it copies or
/// converts its disk or its installer, which removes what it made ([`restore::stop_at_interrupt`]).
/// Before that, as during a download, which the next one continues, they end the command.
pub fn create_at_terminal(spec: Spec, host: Host, progress: &mut dyn FnMut(&str)) -> Result<Vm> {
    let cancel = restore::cancel_flag();
    create_until(spec, host, progress, &restore::Pipeline, cancel, true)
}

/// [`create`], restoring an arm64 VM's macOS with `restorer`, which stops when `cancel` is set.
pub fn create_with(
    spec: Spec,
    host: Host,
    progress: &mut dyn FnMut(&str),
    restorer: &dyn Restorer,
    cancel: &std::sync::atomic::AtomicBool,
) -> Result<Vm> {
    create_until(spec, host, progress, restorer, cancel, false)
}

/// [`create_with`], or, `at_terminal`, [`create_at_terminal`].
fn create_until(
    spec: Spec,
    host: Host,
    progress: &mut dyn FnMut(&str),
    restorer: &dyn Restorer,
    cancel: &std::sync::atomic::AtomicBool,
    at_terminal: bool,
) -> Result<Vm> {
    // A reims-ctl updated since it started would make the VM with its own build's kexts, after
    // a download that can take long: refused before it.
    crate::update::refuse_replaced()?;
    check_name(&spec.name)?;
    if let Some(dir) = &spec.dir {
        check_dir(dir)?;
    }
    let graphics = spec.graphics.unwrap_or_default();
    spec.display.check_on(graphics)?;
    Registry::load()?.check_free(&spec.name)?;
    Registry::changeable()?;
    let profile = match spec.profile {
        Some(p) => p,
        None if spec.ipsw.is_some() || another_apps(&spec).is_some() => Profile::VmappleArm64,
        None => host.default_profile().context(crate::host::UNSUPPORTED)?,
    };
    if !Profile::supported_on(host).contains(&profile) {
        bail!("{}", crate::host::UNSUPPORTED);
    }
    // Before the download, the restore and the disk's copy: the VM's save, which refuses them too,
    // is after all three.
    let config = base_config(&spec, profile, PathBuf::new(), ImageFormat::Raw);
    config.check_cpus()?;
    config.check_settings()?;
    let asked = asked_for(&spec, profile);
    if spec.macos.is_some() || spec.installer.is_some() {
        crate::vm::check_installer_memory(config.memory_mib)?;
    }
    if config.network.is_bridged() {
        crate::bridge::for_host(host)?;
    }
    if spec.wireless {
        crate::wireless::check(profile, graphics, spec.network, host)?;
    }
    if let Some(n) = old_kernel_note(&spec.name, host, graphics, crate::runtime::host_kernel()) {
        progress(&n);
    }
    // So is a QEMU that can't start, as a release archive's on a system that lacks a library of its.
    if let Ok(qemu) = install::qemu_binary(profile)
        && let Err(why) = install::qemu_version(&qemu)
    {
        progress(&format!("{} won't start here yet: {why:#}", spec.name));
    }
    // And a host with no GPU a VM can run on.
    if graphics == Graphics::ReimsVgpu
        && let Some(devices) = gpu::checked(&install::qemu_binary_or_default(profile))
        && let Some(n) = gpu::no_gpu_note(&spec.name, &devices, gpu::why_none)
    {
        progress(&n);
    }
    // Before the download too; the VM is made all the same.
    let whpx = || profile.whpx_problem(host, crate::os::whpx_present);
    if let Some(why) = (profile.kvm_problem(host)).or_else(|| whpx().map(str::to_owned)) {
        progress(&format!("{} won't start here yet: {why}", spec.name));
    }
    if profile == Profile::VmappleArm64 {
        // Before the IPSW's download and its restore, as no update of the host mends its CPU.
        if let Some(why) = crate::host::arm64_cpu_problem(host) {
            bail!("{why}");
        }
        return create_vmapple(spec, &asked, progress, restorer, cancel);
    }
    if spec.ipsw.is_some() {
        bail!("an IPSW makes an arm64 VM, not an x86-64 one");
    }
    // The image reims-util makes holds them.
    if graphics == Graphics::ReimsVgpu && spec.opencore.is_none() {
        crate::prebuilt::set()?;
    }
    let dir = spec.dir.clone().unwrap_or_else(|| default_dir(&spec.name));
    // Checked here, before a download, and again as the directory is taken, after it (claim).
    if let Some(vm) = finish_left(&spec.name, &asked, &dir, progress)? {
        return Ok(vm);
    }
    check_free(&dir)?;
    // What was given is checked before the slow steps: a download, a disk's copy.
    let mut foreign = None;
    if let Some(DiskSource::Existing { path, mode }) = &spec.disk {
        check_disk_file(path)?;
        foreign = foreign_disk(path, *mode, profile)?;
    }
    check_disk_fits(&spec, &dir, foreign.as_ref())?;
    if let (Some(f), Some(DiskSource::Existing { path, .. })) = (&foreign, &spec.disk) {
        check_room(f, path, &dir)?;
    }
    // Asked before a download, and again as the disk is copied, after it.
    drop(hold_source(&spec, &mut |_| {})?);
    // Asked before the copy: where the list of VMs can't tell, the create stops here.
    let copy_of = copy_of_a_vm(&spec)?;
    let mut spec = spec;
    // The macOS version, where an installer was downloaded for it.
    let mut macos = None;
    if spec.macos.is_some() && spec.installer.is_some() {
        bail!("give macOS to download or an installer, not both");
    }
    if let Some(i) = &spec.installer {
        check_installer(i)?;
    }
    match &spec.opencore {
        Some(oc) => {
            own_firmware(oc)?;
            check_opencore_format(oc, profile)?;
        }
        // reims-util makes one, after the disk's copy.
        None => {
            reims_util::binary()?;
        }
    }
    if spec.macos.is_none()
        && spec.installer.is_none()
        && matches!(spec.disk, Some(DiskSource::New { .. }))
    {
        bail!(
            "a new disk needs macOS installed on it: give the macOS to download \
             (--macos tahoe), or an installer"
        );
    }
    if matches!(spec.disk, Some(DiskSource::New { .. })) {
        let offline = spec.macos.as_ref().is_some_and(|d| d.offline);
        let downloads = offline.then(paths::installers_dir);
        if let Some(n) = room_note(
            &dir,
            downloads.as_deref(),
            &room,
            &restore::same_file_system,
        ) {
            progress(&n);
        }
    }
    // The download, the disk's copy and the making of the image run by themselves.
    let _awake = crate::awake::hold();
    if let Some(d) = spec.macos.take() {
        if d.offline {
            check_fits(
                &paths::installers_dir(),
                OFFLINE_INSTALLER,
                "an offline installer is 13 to 20 GB",
                DOWNLOAD_ELSEWHERE,
            )?;
        }
        // A macOS below 11, which reims-ctl does not download, and one whose x86-64 guests the
        // host's CPU cannot run, are refused before the download where the asked version names
        // it, by reims-util's whole list, and after it where only the download does (a build).
        if let Some(v) = asked_version(&d.version, &reims_util::listed) {
            refuse_unrunnable(&v)?;
        }
        let i = reims_util::installer(&d, progress)?;
        refuse_unrunnable(&i.version)?;
        spec.installer = Some(i.image);
        macos = Some(i.version);
    }
    // Until the VM is on the list, where its installer is seen to be its own
    // ([`crate::downloads::delete`]).
    let _in_use = (spec.installer.as_deref()).and_then(crate::os::mark_in_use);
    // A disk's conversion or copy, and a DMG installer's conversion, stop at Ctrl-C and as the
    // interface quits, which waits while what the create made is removed.
    let copies = matches!(
        spec.disk,
        Some(DiskSource::Existing {
            mode: ImportMode::Copy,
            ..
        })
    );
    let disk = match &foreign {
        Some(f) if !f.over => Some("disk's conversion"),
        Some(_) => Some("disk's copy"),
        None => copies.then_some("disk's copy"),
    };
    // One that can't be read is refused as it is converted, after the directory is found free.
    let dmg = (spec.installer.as_ref()).is_some_and(|i| is_dmg(i).unwrap_or(false));
    let stops = disk.is_some() || dmg;
    let _until_made = (at_terminal && stops).then(restore::stop_at_interrupt);
    let _busy = stops.then(|| restore::RUNNING.one());
    let taken = claim(&dir, progress)?;
    let made = Made {
        macos: macos.as_deref(),
        copy_of: copy_of.as_deref(),
        foreign: foreign.as_ref(),
        drivers: crate::wireless::drivers_of(profile, graphics, spec.network, spec.wireless, host),
        cancel,
        doing: std::cell::Cell::new(disk.unwrap_or(INSTALLER_CONVERSION)),
    };
    let result = hold_source(&spec, progress)
        .and_then(|_held| make_q35(&spec, graphics, &dir, &made, progress));
    let result = result.map_err(|e| {
        // Stopped, it is no failure to report.
        if stops && cancel.load(std::sync::atomic::Ordering::SeqCst) {
            anyhow::anyhow!(
                "the {} was stopped, and {} was not made",
                made.doing.get(),
                spec.name
            )
        } else {
            e
        }
    });
    let made = result.map(|vm| (vm, macos));
    finish(&spec.name, &asked, &dir, taken, made, progress)
}

/// Refuses macOS `version` where reims-ctl doesn't download it, or where the host's CPU can't run
/// its x86-64 guests.
fn refuse_unrunnable(version: &str) -> Result<()> {
    if !reims_util::downloads(version) {
        bail!("{}", reims_util::not_downloaded(version));
    }
    if let Some(why) = crate::host::without_avx2(reims_util::major(version)) {
        bail!("{why}");
    }
    Ok(())
}

/// What a create says first, before a download that can be 25 GB, where the host's `kernel` runs
/// no VM on reims-vgpu's GPU, which `name`'s start then refuses ([`crate::runtime::MIN_LINUX`]).
/// The VM is made all the same: it starts once the kernel is newer.
pub fn old_kernel_note(
    name: &str,
    host: Host,
    graphics: Graphics,
    kernel: Option<(u32, u32)>,
) -> Option<String> {
    let v = kernel.filter(|&v| v < crate::runtime::MIN_LINUX)?;
    if host.os != crate::host::Os::Linux || graphics != Graphics::ReimsVgpu {
        return None;
    }
    let min = crate::runtime::MIN_LINUX;
    Some(format!(
        "this host runs Linux {}.{}, and VMs on reims-vgpu's GPU need Linux {}.{} or later: {name} \
         won't start here until you install a newer kernel{}",
        v.0,
        v.1,
        min.0,
        min.1,
        crate::runtime::newer_kernel_here()
    ))
}

/// About what a new VM's disk takes once macOS is installed and set up, in bytes: ones measured hold 42
/// GB (macOS 11.7.11), 50 GB (15.8.2) and 57 GB (26.7.2).
const INSTALLED: u64 = 55_000_000_000;

/// The most an offline installer's download takes ([`OFFLINE_INSTALLER`]).
const OFFLINE_INSTALLER_MOST: u64 = 20_000_000_000;

/// What a create of a new disk says before its download where there is little room for macOS, by
/// `free`, a directory's free space: in `dir`, the VM's, and in `downloads`, where an offline
/// installer goes, on one file system or two, as `same` tells. The VM is made all the same: a VM
/// whose disk finds no room pauses, and goes on once there is some.
fn room_note(
    dir: &Path,
    downloads: Option<&Path>,
    free: &dyn Fn(&Path) -> Option<u64>,
    same: &dyn Fn(&Path, &Path) -> bool,
) -> Option<String> {
    let size = reims_util::size;
    let short = |at: &Path, need: u64| free(at).filter(|&f| f < need);
    let beside = downloads.filter(|d| same(d, dir));
    let (what, need) = match beside {
        Some(_) => (
            "macOS and its offline installer take",
            INSTALLED + OFFLINE_INSTALLER_MOST,
        ),
        None => ("an installed macOS takes", INSTALLED),
    };
    if let Some(f) = short(dir, need) {
        return Some(format!(
            "{what} about {}, and {} has {} free: the VM pauses when that is full. Free some \
             space, or put the VM on another disk (--dir)",
            size(need),
            paths::tilde(dir),
            size(f)
        ));
    }
    let at = downloads.filter(|_| beside.is_none())?;
    short(at, OFFLINE_INSTALLER_MOST).map(|f| {
        format!(
            "an offline installer takes up to {}, and {} has {} free: free some space",
            size(OFFLINE_INSTALLER_MOST),
            paths::tilde(at),
            size(f)
        )
    })
}

/// The free space where `dir` is or will be, None where the host does not tell; in a test, none
/// told, so what it reads does not hang on the machine's.
fn room(dir: &Path) -> Option<u64> {
    if cfg!(test) {
        return None;
    }
    reims_restore::pipeline::free_space(dir).ok()
}

/// Saves and registers the VM made in `dir`, of the macOS beside it where that is known, or, where
/// making it failed, removes what was made: `dir` itself where the create made it, else everything
/// in it. The marker goes last, while the claim still holds it, so no other create takes the
/// directory for a leftover meanwhile, and a create that is stopped here is finished by the next
/// ([`finish_left`]): the marker holds what this one was `asked` for.
fn finish(
    name: &str,
    asked: &str,
    dir: &Path,
    taken: Claim,
    made: Result<(Vm, Option<String>)>,
    progress: &mut dyn FnMut(&str),
) -> Result<Vm> {
    // Its settings make a VM of what is in the directory: without them all of it goes too, a disk of
    // up to 26 GB among it, which nothing would name.
    let saved = made.and_then(|(vm, macos)| {
        taken.say(asked, macos.as_deref())?;
        vm.save()?;
        Ok(vm)
    });
    let vm = match saved {
        Ok(vm) => vm,
        Err(e) => {
            // Where something stays, as on Windows what another program holds, the marker stays
            // beside it, by which the next create takes it for a leftover.
            if empty(dir, Some(CREATING.as_ref())).is_ok() {
                let _ = steps::remove_file(dir.join(CREATING));
            }
            let made = taken.made;
            drop(taken);
            if made {
                let _ = steps::remove_dir(dir);
            }
            return Err(e);
        }
    };
    list(name, dir, taken, progress)?;
    progress("done");
    Ok(vm)
}

/// Puts the VM made in `dir` on the list as `name`, then removes its marker.
fn list(name: &str, dir: &Path, taken: Claim, progress: &mut dyn FnMut(&str)) -> Result<()> {
    // Read again: VMs may have come and gone while this one was made, over a download.
    Registry::change_once_free(progress, |reg| reg.add(name, dir)).with_context(|| {
        format!(
            "{name} is made, in {}, but the list of VMs couldn't be written, so no command knows \
             it yet: once that is mended, the same create again puts it on the list, and makes \
             nothing anew",
            paths::tilde(dir)
        )
    })?;
    // A marker left beside the VM takes nothing from it: a directory on the list is never taken for
    // a leftover ([`leftover`]).
    let marker = dir.join(CREATING);
    if let Err(e) = steps::remove_file(&marker)
        && e.kind() != std::io::ErrorKind::NotFound
    {
        progress(&format!(
            "{} was left in the VM's directory ({e}): the VM is made, and the file can be \
             removed",
            paths::tilde(&marker)
        ));
    }
    drop(taken);
    Ok(())
}

/// What a create says that found the VM it was asked for made already, by one that was stopped
/// before it put it on the list ([`finish_left`]).
pub const FINISHED: &str = "an earlier create had made it, and was stopped before it put it on the \
                            list of VMs: it is on the list now, and nothing was made anew";

/// What `spec` asks for, for a VM of `profile`, as its marker holds it: two creates that ask for the
/// same VM say the same, in one line.
fn asked_for(spec: &Spec, profile: Profile) -> String {
    let spec = Spec {
        profile: Some(profile),
        ..spec.clone()
    };
    format!("{spec:?}")
}

/// Puts the VM `name` on the list that a create made in `dir` and was stopped before it listed, by a
/// kill or a full disk, which no command would do, and returns it. None where `dir` holds no such
/// VM. An error where a file of the VM's is missing, with the list as it was; and where that create
/// was asked for another VM than this one, `asked`: the VM found is on the list then, but a script
/// that goes on would take it for the one it asked for.
fn finish_left(
    name: &str,
    asked: &str,
    dir: &Path,
    progress: &mut dyn FnMut(&str),
) -> Result<Option<Vm>> {
    if !steps::is_file(dir.join(CONFIG_FILE)) {
        return Ok(None);
    }
    let Some(marker) = left_by_interrupted(dir) else {
        return Ok(None);
    };
    let Ok(vm) = Vm::load(dir) else {
        return Ok(None);
    };
    if vm.name() != name || listed_as(dir)?.is_some() {
        return Ok(None);
    }
    let made = || {
        format!(
            "{name} was made in {} by a create that was stopped before it put it on the list of VMs",
            paths::tilde(dir)
        )
    };
    // Its start makes these where they are gone and its macOS needs them, and not every VM has them.
    let made_at_a_start = [vm.aux_trimmed(), vm.ambrosia_config()];
    if let Some(gone) = vm
        .files()
        .iter()
        .find(|f| !made_at_a_start.contains(f) && !steps::is_file(f))
    {
        bail!(
            "{}, and its {} is not there, so it can't be used: delete that folder, and create \
             {name} again",
            made(),
            paths::tilde(gone)
        );
    }
    let taken = Claim {
        made: false,
        marker,
    };
    let (asked_then, macos) = taken.says()?;
    let found = described(&vm, &macos);
    let said = made();
    list(name, dir, taken, progress)?;
    if asked_then == asked {
        progress(FINISHED);
        return Ok(Some(vm));
    }
    bail!(
        "{said}. It is on the list now: {found}. That create was asked for something other than this \
         one is, and nothing was made anew: reims-ctl delete {name} deletes the VM that is there, \
         and a create after it makes the one you ask for"
    )
}

/// `vm`, of the release `macos` where that is known, in a few words.
fn described(vm: &Vm, macos: &str) -> String {
    let c = &vm.config;
    let kind = match c.profile {
        Profile::VmappleArm64 => "an arm64 VM",
        Profile::Q35X86_64 => "an x86-64 VM",
    };
    let of = match macos {
        "" => String::new(),
        macos => format!(" of macOS {macos}"),
    };
    let disk = c.disk_format.guest_bytes(&vm.disk());
    let disk = disk.map_or(String::new(), |b| format!(" with a disk of {}", gib(b)));
    let memory = gib(c.memory_mib << 20);
    format!("{kind}{of}{disk}, {} CPUs and {memory} of memory", c.cpus)
}

/// Makes an arm64 VM: macOS restored from the spec's IPSW onto a new raw disk.
fn create_vmapple(
    spec: Spec,
    asked: &str,
    progress: &mut dyn FnMut(&str),
    restorer: &dyn Restorer,
    cancel: &std::sync::atomic::AtomicBool,
) -> Result<Vm> {
    // Held until the directory of a failed restore is gone, which the interface waits for as it
    // quits.
    let _busy = restore::RUNNING.one();
    if let Some(DiskSource::Existing { path, mode }) = spec.disk.clone() {
        if spec.ipsw.is_some() {
            bail!(
                "an arm64 VM is made from an IPSW or as a copy of another app's VM: give --ipsw or \
                 --disk, not both"
            );
        }
        return copy_vmapple(spec, asked, &path, mode, progress, cancel);
    }
    let Some(want) = spec.ipsw.clone() else {
        bail!(
            "an arm64 VM is made from an IPSW: give one with --ipsw, or a macOS to download, such \
             as --ipsw latest or --ipsw 15.6.1"
        );
    };
    let size_mib = match &spec.disk {
        Some(DiskSource::New { size_mib }) => *size_mib,
        _ => DEFAULT_DISK_MIB,
    };
    if spec.macos.is_some() || spec.installer.is_some() || spec.opencore.is_some() {
        bail!(
            "an arm64 VM's macOS comes from its IPSW: a download, an installer and OpenCore are \
             for x86-64 VMs"
        );
    }
    refuse_graphics(&spec)?;
    let dir = spec.dir.clone().unwrap_or_else(|| default_dir(&spec.name));
    if let Some(vm) = finish_left(&spec.name, asked, &dir, progress)? {
        return Ok(vm);
    }
    check_free(&dir)?;
    let disk = size_mib << 20;
    // Before the IPSW's download, which would be for nothing.
    reims_restore::pipeline::check_disk(disk)?;
    check_fits(
        &dir,
        disk,
        &format!("the VM's disk is {}", gib(disk)),
        PUT_ELSEWHERE,
    )?;
    // The IPSW, downloaded first where it isn't here: a download that stops leaves its part
    // for the next, and no VM.
    // The space a restore writes is checked by the restore, before it writes anything.
    // The download and the restore run by themselves.
    let _awake = crate::awake::hold();
    let found = restorer.ipsws().find(&want, progress);
    let ipsw = match found.map_err(crate::downloads::with_clock)? {
        ipsw::Found::Here(p) => p,
        ipsw::Found::Download { entry, total, have } => {
            let what = format!("macOS {} ({})", entry.version, entry.build);
            check_fits(
                &ipsw::dir(),
                total,
                &format!("the IPSW of {what} is {}", gib(total)),
                DOWNLOAD_ELSEWHERE,
            )?;
            let or = restore::ON_ANOTHER_DISK;
            restore::check_download_space(&what, total, have, &ipsw::dir(), &dir, or)?;
            restorer
                .ipsws()
                .download(&entry, progress, cancel)
                .map_err(|e| {
                    if cancel.load(std::sync::atomic::Ordering::SeqCst) {
                        anyhow::anyhow!(
                            "the download was stopped, and {} was not made: the next create of \
                             {what} continues the download",
                            spec.name
                        )
                    } else {
                        crate::downloads::with_clock(e)
                    }
                })?
        }
    };
    let taken = claim(&dir, progress)?;
    let result =
        make_vmapple(&spec, &ipsw, size_mib, &dir, progress, restorer, cancel).map_err(|e| {
            let kept = keep_restore_log(&dir, &spec.name);
            // Stopped (Ctrl-C, or the interface quitting), it is no failure to report.
            if cancel.load(std::sync::atomic::Ordering::SeqCst) {
                return anyhow::anyhow!("the restore was stopped, and {} was not made", spec.name);
            }
            let said = format!("{e:#}");
            let ours =
                (crate::downloads::dirs().iter()).any(|d| ipsw.parent() == Some(d.as_path()));
            // The next create would take the same file.
            let again = if ours && said.contains("damaged") {
                format!(
                    "\nDelete the damaged download with reims-ctl downloads delete {}, and create \
                     the VM again: that downloads it anew",
                    ipsw.file_name().unwrap_or_default().to_string_lossy()
                )
            } else {
                String::new()
            };
            match kept {
                // The error names the log where the restore wrote it, in the directory that
                // goes: it names it where it is kept.
                Some(kept) => anyhow::anyhow!(
                    "{}\nThe restore's log is kept in {}{again}",
                    said.replace(&dir.display().to_string(), &paths::tilde(&kept)),
                    paths::tilde(&kept.join(restore::LOG))
                ),
                None if again.is_empty() => e,
                None => anyhow::anyhow!("{said}{again}"),
            }
        });
    finish(&spec.name, asked, &dir, taken, result, progress)
}

/// Refuses another graphics device than an arm64 VM's one.
fn refuse_graphics(spec: &Spec) -> Result<()> {
    if spec.graphics.is_some_and(|g| g != Graphics::ReimsVgpu) {
        bail!("an arm64 VM runs on reims-vgpu's own device, with no choice of graphics");
    }
    Ok(())
}

/// The folder given as the spec's disk, as another app's VM is ([`Parts`]).
fn another_apps(spec: &Spec) -> Option<&Path> {
    match &spec.disk {
        Some(DiskSource::Existing { path, .. }) if steps::is_dir(path) => Some(path),
        _ => None,
    }
}

/// What a create says of a macOS taken over from another app, as macOS there may update itself.
/// Whether it can here is not known, as it can't in a VM a restore made
/// ([`crate::first_boot::NO_UPDATES`]).
pub const UPDATE_THERE: &str = "turn off automatic updates in this macOS (System Settings, General, \
                                Software Update): we have not tried updating it in this VM. For a \
                                newer macOS, update the VM in the app it came from, and make a new \
                                VM of it";

/// What a create says where the disk doesn't tell the network address its macOS had.
const NEW_ADDRESS: &str =
    "the VM gets a new network address, as its disk doesn't say which one it had";

/// Makes an arm64 VM of another app's VM at `path` ([`Parts`]): its disk and its auxiliary storage
/// copied, with the ECID it has.
fn copy_vmapple(
    mut spec: Spec,
    asked: &str,
    path: &Path,
    mode: ImportMode,
    progress: &mut dyn FnMut(&str),
    cancel: &std::sync::atomic::AtomicBool,
) -> Result<Vm> {
    if !steps::exists(path) {
        bail!("{} does not exist", path.display());
    }
    if !steps::is_dir(path) {
        bail!(
            "an arm64 VM is not made from a disk alone, as macOS starts only with the files that \
             belong to it: give the folder of the whole VM, such as Mac.utm"
        );
    }
    if mode == ImportMode::InPlace {
        bail!("another app's VM is copied, not used in place: leave out --disk-mode");
    }
    if spec.macos.is_some() || spec.installer.is_some() || spec.opencore.is_some() {
        bail!("the VM has its macOS: a download, an installer and OpenCore are for x86-64 VMs");
    }
    refuse_graphics(&spec)?;
    let dir = spec.dir.clone().unwrap_or_else(|| default_dir(&spec.name));
    if let Some(vm) = finish_left(&spec.name, asked, &dir, progress)? {
        return Ok(vm);
    }
    check_free(&dir)?;
    let of = || format!("can't make a VM of {}", paths::tilde(path));
    let theirs = Parts::of(path)?;
    let found = theirs.check().with_context(of)?;
    let size = theirs.disk_len()?;
    check_fits(
        &dir,
        size,
        &format!("the VM's disk is {}", gib(size)),
        PUT_ELSEWHERE,
    )?;
    if let Some(note) = &found.note {
        progress(note);
    }
    if !theirs.others.is_empty() {
        progress(&format!(
            "only the disk with macOS is copied, not {}",
            theirs.others.join(", ")
        ));
    }
    spec.mac = spec.mac.or(found.mac);
    if spec.mac.is_none() {
        progress(NEW_ADDRESS);
    }
    let _awake = crate::awake::hold();
    let taken = claim(&dir, progress)?;
    let made = copy_parts(&spec, &theirs, &dir, progress, cancel).map_err(|e| {
        // Stopped, it is no failure to report.
        if cancel.load(std::sync::atomic::Ordering::SeqCst) {
            anyhow::anyhow!(
                "the disk's copy was stopped, and {} was not made",
                spec.name
            )
        } else {
            e.context(of())
        }
    });
    let vm = finish(&spec.name, asked, &dir, taken, made, progress)?;
    progress(UPDATE_THERE);
    Ok(vm)
}

/// The VM in `dir` of copies of `theirs`, which are checked again: the other app may have started
/// its VM since they were looked at.
fn copy_parts(
    spec: &Spec,
    theirs: &Parts,
    dir: &Path,
    progress: &mut dyn FnMut(&str),
    cancel: &std::sync::atomic::AtomicBool,
) -> Result<(Vm, Option<String>)> {
    let ours = theirs.in_vm(dir);
    progress(&format!("copying {}", file_name(&theirs.disk)));
    theirs.copy_disk(&ours.disk, progress, cancel)?;
    copy::file(&theirs.aux, &ours.aux, progress)?;
    for f in [&ours.disk, &ours.aux] {
        crate::os::make_writable(f)?;
    }
    let found = ours.check()?;
    // An upgrade reads it, as a restore leaves it.
    let identifier = dir.join(reims_restore::pipeline::MACHINE_IDENTIFIER);
    crate::record::replace(&identifier, &ours.identifier)?;
    let mut c = base_config(
        spec,
        Profile::VmappleArm64,
        VMAPPLE_DISK.into(),
        ImageFormat::Raw,
    );
    c.vmapple = Some(Vmapple {
        aux: VMAPPLE_AUX.into(),
        ecid: reims_restore::import::ecid(&ours.identifier)?,
        serial: Some(crate::vm::random_serial()),
        sip_off: false,
    });
    let macos = format!("{} ({})", found.version, found.build);
    progress(&format!("the VM has macOS {macos}"));
    let vm = Vm {
        dir: dir.to_path_buf(),
        config: c,
    };
    Ok((vm, Some(macos)))
}

/// Moves the log of the failed restore in `dir`, which goes, into the restore logs' directory
/// for `name` ([`restore::logs_dir`]), replacing an earlier failure's; that directory, if the
/// log was there.
#[expect(
    clippy::disallowed_methods,
    reason = "a log, which no power cut's loss is told of"
)]
fn keep_restore_log(dir: &Path, name: &str) -> Option<PathBuf> {
    let log = dir.join(restore::LOG);
    if !steps::is_file(&log) {
        return None;
    }
    let to = restore::logs_dir().join(name);
    let _ = steps::remove_dir_all(&to);
    steps::create_dir_all(&to).ok()?;
    let dest = to.join(restore::LOG);
    if std::fs::rename(&log, &dest).is_err() {
        steps::copy(&log, &dest).ok()?;
    }
    Some(to)
}

/// A new disk's size where none is given, as the CLI's default.
pub const DEFAULT_DISK_MIB: u64 = 128 * 1024;

/// The files a restore leaves in an arm64 VM's directory.
pub const VMAPPLE_DISK: &str = "disk.img";
pub const VMAPPLE_AUX: &str = "aux.img";

fn make_vmapple(
    spec: &Spec,
    ipsw: &Path,
    size_mib: u64,
    dir: &Path,
    progress: &mut dyn FnMut(&str),
    restorer: &dyn Restorer,
    cancel: &std::sync::atomic::AtomicBool,
) -> Result<(Vm, Option<String>)> {
    let request = restore::Request {
        ipsw,
        dir,
        disk_size: size_mib << 20,
    };
    let restored = restorer.restore(&request, progress, cancel)?;
    for f in [VMAPPLE_DISK, VMAPPLE_AUX] {
        if !steps::is_file(dir.join(f)) {
            bail!("the restore left no {f} in {}", dir.display());
        }
    }
    let mut c = base_config(
        spec,
        Profile::VmappleArm64,
        VMAPPLE_DISK.into(),
        ImageFormat::Raw,
    );
    c.vmapple = Some(Vmapple {
        aux: VMAPPLE_AUX.into(),
        ecid: restored.ecid,
        serial: Some(crate::vm::random_serial()),
        sip_off: false,
    });
    let macos = format!("{} ({})", restored.version, restored.build);
    progress(&format!("restored macOS {macos}"));
    let vm = Vm {
        dir: dir.to_path_buf(),
        config: c,
    };
    Ok((vm, Some(macos)))
}

/// Marks a directory a VM is being made in, until its vm.toml is written. The create holds a
/// lock on it while it runs ([`Claim`]), so a marker no create holds is what an interrupted
/// create left: one ended by Ctrl-C, the interface's quit or a kill, before its [`finish`].
const CREATING: &str = ".reims-ctl-creating";

/// A directory taken for a VM being made ([`claim`]).
#[derive(Debug)]
struct Claim {
    /// Whether the claim made the directory, which a failed create then removes whole.
    made: bool,
    /// The marker, locked while the claim lives: the OS lets go of the lock as the process
    /// ends, however it ends (flock on Unix, LockFileEx on Windows, on a descriptor or handle no
    /// child keeps past its exec). On Unix a child forked meanwhile by another thread holds the
    /// lock on until it execs, which [`left_by_interrupted`] waits out.
    marker: std::fs::File,
}

impl Claim {
    /// Has the marker say what the create was `asked` for ([`asked_for`]), and the release of the
    /// `macos` it made.
    fn say(&self, asked: &str, macos: Option<&str>) -> Result<()> {
        use std::io::{Seek, Write};
        let mut marker = &self.marker;
        let text = format!("{asked}\n{}\n", macos.unwrap_or_default());
        steps::step("write", CREATING)
            .and_then(|()| marker.rewind())
            .and_then(|()| marker.write_all(text.as_bytes()))
            .and_then(|()| reims_restore::sys::synced(marker))
            .with_context(|| format!("write {CREATING} in the VM's directory"))
    }

    /// What [`Claim::say`] wrote: empty where a create was stopped before it.
    fn says(&self) -> Result<(String, String)> {
        use std::io::Seek;
        let (mut marker, mut text) = (&self.marker, String::new());
        steps::step("read", CREATING)
            .and_then(|()| marker.rewind())
            .and_then(|()| marker.read_to_string(&mut text))
            .with_context(|| format!("read {CREATING} in the VM's directory"))?;
        let mut lines = text.lines().map(str::to_owned);
        Ok((
            lines.next().unwrap_or_default(),
            lines.next().unwrap_or_default(),
        ))
    }
}

/// The marker of what an interrupted create left in `dir`, locked: `None` where `dir` holds no
/// marker, or a running create holds it still after
/// [`LOCK_LET_GO`](reims_restore::download::LOCK_LET_GO), the time a child forked by the process
/// of a create that ended holds its lock on (so a running create's directory is refused that
/// much later), or the marker cannot be opened (on Windows, one that a finished create removed
/// while its handle stays open), or the filesystem takes no lock.
fn left_by_interrupted(dir: &Path) -> Option<std::fs::File> {
    left_and_locked(dir, reims_restore::download::try_lock_let_go)
}

/// [`left_by_interrupted`], whose marker `lock` locks, as
/// [`reims_restore::download::try_lock_let_go`] does.
fn left_and_locked(
    dir: &Path,
    mut lock: impl FnMut(&std::fs::File) -> std::io::Result<bool>,
) -> Option<std::fs::File> {
    let marker = steps::open_rw(dir.join(CREATING)).ok()?;
    let taken = lock(&marker);
    matches!(taken, Ok(true)).then_some(marker)
}

/// The marker of what an interrupted create left in `dir` ([`left_by_interrupted`]), where all
/// that `dir` holds is that create's; `Err` where it holds a VM too ([`vm_in`]), which is never
/// taken for a leftover: a create that finished but whose marker's removal failed leaves one, as
/// does a VM put in the directory afterwards.
fn leftover(dir: &Path) -> Result<Option<std::fs::File>> {
    let Some(marker) = left_by_interrupted(dir) else {
        return Ok(None);
    };
    if let Some(vm) = vm_in(dir) {
        bail!(
            "{} is not empty: {vm}, beside {}, which a create that ended left; choose a new or \
             empty directory",
            dir.display(),
            dir.join(CREATING).display()
        );
    }
    Ok(Some(marker))
}

/// Says the VM `dir` holds, where it holds one: its vm.toml is there, or the registry names it.
/// Where the registry can't be read, it may name it, and `dir` is taken to hold one, said with
/// the read's error; a registry that doesn't exist (a host's first create) names none.
fn vm_in(dir: &Path) -> Option<String> {
    if steps::symlink_metadata(dir.join(CONFIG_FILE)).is_ok() {
        return Some(format!("it holds a VM, its {CONFIG_FILE}"));
    }
    match listed_as(dir) {
        Ok(name) => name.map(|name| format!("it holds the VM {name}")),
        Err(e) => Some(format!(
            "it may hold a VM: the list of VMs can't be read ({e:#})"
        )),
    }
}

/// The name of the VM whose directory `dir` is, on the list of VMs.
fn listed_as(dir: &Path) -> Result<Option<String>> {
    let reg = Registry::load()?;
    let real = steps::canonicalize(dir).ok();
    let same = |e: &Entry| {
        let theirs = steps::canonicalize(&e.dir).ok();
        e.dir == dir || (real.is_some() && theirs == real)
    };
    Ok(reg.vms.into_iter().find(same).map(|e| e.name))
}

/// Refuses `dir` for a new VM where it holds anything but what an interrupted create left,
/// which [`claim`] removes.
fn check_free(dir: &Path) -> Result<()> {
    if !steps::exists(dir) || steps::read_dir(dir)?.next().is_none() || leftover(dir)?.is_some() {
        return Ok(());
    }
    Err(not_empty(dir))
}

/// The largest file a FAT file system holds: 4 GiB less a byte, as its directory entries give a
/// file's length in 32 bits. exFAT's is 16 EiB.
pub const FAT_LARGEST: u64 = u32::MAX as u64;

/// The least an offline installer's download takes, as the create form says ("13 to 20 GB",
/// tui.rs): past what FAT holds in one file.
const OFFLINE_INSTALLER: u64 = 13_000_000_000;

/// What a refusal of a VM's directory, on a file system that can't hold one of its files, says
/// to do.
const PUT_ELSEWHERE: &str = "put the VM on another file system (--dir)";

/// What a refusal of a download into the installers directory, on a file system that can't hold
/// it, says to do.
pub const DOWNLOAD_ELSEWHERE: &str = "move it to another file system for the download";

/// The largest file the file system the host names `fs` holds, where that is FAT's
/// ([`FAT_LARGEST`]): Linux's vfat, msdos and fat, macOS's msdos, Windows' FAT and FAT32. None for
/// any other, exFAT among them.
fn largest_file(fs: &str) -> Option<u64> {
    ["vfat", "msdos", "fat", "fat32"]
        .iter()
        .any(|f| fs.eq_ignore_ascii_case(f))
        .then_some(FAT_LARGEST)
}

/// Why `dir`, on the file system the host names `fs`, can't hold a file of `size` bytes, saying
/// `what` that file is, its size included, and then `then`, what to do. None where it can.
fn too_large(fs: &str, dir: &Path, size: u64, what: &str, then: &str) -> Option<String> {
    let largest = largest_file(fs)?;
    (size > largest).then(|| {
        format!(
            "{} is on a FAT file system ({fs}), which holds no file of 4 GB or more, and {what}: \
             {then}",
            paths::tilde(dir)
        )
    })
}

/// Refuses a file of `size` bytes in `dir` where its file system can't hold one that large
/// ([`too_large`]), before a download or a copy starts. A write past a FAT file's largest fails;
/// QEMU stops a VM only where a write finds the disk full, and gives the guest any other write's
/// failure ([`crate::runtime::DiskFull`]), so a VM whose disk grew past it would see its writes
/// fail, and macOS's installer fail part way. Where the host names no file system for `dir` or
/// the nearest directory above it that exists, `dir` is taken to hold it.
pub fn check_fits(dir: &Path, size: u64, what: &str, then: &str) -> Result<()> {
    match file_system(dir).and_then(|fs| too_large(&fs, dir, size, what, then)) {
        Some(why) => bail!("{why}"),
        None => Ok(()),
    }
}

/// The file system `dir` is on, or the nearest directory above it that exists, as the host names
/// it ([`copy::file_system_of`]); in a test, as the test gives it where it gives one.
fn file_system(dir: &Path) -> Option<String> {
    #[cfg(test)]
    if let Some(fs) = tests::given_file_system(dir) {
        return Some(fs);
    }
    copy::file_system_of(dir.ancestors().find(|p| steps::exists(p))?)
}

/// Refuses `dir` for a VM whose disk can grow past what its file system holds in a file
/// ([`check_fits`]): a new disk, which grows to its size, or a copy of one, which grows to its
/// guest's size where that is more than its length, as a qcow2 image's is. A disk used in place
/// stays where it is, and is refused where its own directory can't hold it
/// ([`check_image_fits`]). A disk of another format than qcow2 or raw is converted to qcow2 in
/// the VM's directory, copied or not, and grows to its guest's size, `foreign`'s.
fn check_disk_fits(spec: &Spec, dir: &Path, foreign: Option<&Foreign>) -> Result<()> {
    if let (Some(DiskSource::Existing { path, .. }), Some(f)) = (&spec.disk, foreign) {
        let Some(size) = f.virtual_size else {
            return Ok(());
        };
        return check_fits(
            dir,
            size,
            &format!(
                "the qcow2 copy of {} grows to {}",
                file_name(path),
                gib(size)
            ),
            PUT_ELSEWHERE,
        );
    }
    match &spec.disk {
        Some(DiskSource::New { size_mib }) => {
            let size = *size_mib << 20;
            if size > crate::new_disk::LARGEST {
                bail!(
                    "a {} disk is too large: the largest QEMU opens is {}",
                    gib(size),
                    gib(crate::new_disk::LARGEST)
                );
            }
            check_fits(
                dir,
                size,
                &format!("the VM's disk grows to {}", gib(size)),
                PUT_ELSEWHERE,
            )
        }
        Some(DiskSource::Existing {
            path,
            mode: ImportMode::Copy,
        }) => {
            let len = steps::metadata(path)
                .with_context(|| format!("read {}", path.display()))?
                .len();
            let format = ImageFormat::detect(path)?;
            let size = format.guest_bytes(path)?.max(len);
            let grows = if format == ImageFormat::Qcow2 {
                "grows to"
            } else {
                "is"
            };
            check_fits(
                dir,
                size,
                &format!("the copy of {} {grows} {}", file_name(path), gib(size)),
                PUT_ELSEWHERE,
            )
        }
        Some(DiskSource::Existing {
            path,
            mode: ImportMode::InPlace,
        }) => check_image_fits(path, ImageFormat::detect(path)?),
        None => Ok(()),
    }
}

/// Refuses the disk image at `path`, of `format`, used where it is, where its directory's file
/// system can't hold it at its guest's size ([`check_fits`]): a qcow2 image, which QEMU grows
/// as the guest writes. A raw image is as long as its guest's disk already. A create checks a
/// disk used in place, and a start every VM's disk, which may have been moved since; an image
/// whose header doesn't read is QEMU's to refuse.
pub fn check_image_fits(path: &Path, format: ImageFormat) -> Result<()> {
    if format != ImageFormat::Qcow2 {
        return Ok(());
    }
    let (Some(dir), Ok(m), Ok(guest)) = (
        path.parent(),
        steps::metadata(path),
        format.guest_bytes(path),
    ) else {
        return Ok(());
    };
    let size = guest.max(m.len());
    check_fits(
        dir,
        size,
        &format!("the disk {} grows to {}", file_name(path), gib(size)),
        "move it to another file system",
    )
}

/// What a start of a VM whose disk is neither qcow2 nor raw says to do with the converted copy
/// ([`check_disk_format`]).
pub const MAKE_A_VM_OF_THE_COPY: &str =
    "make a VM of the copy (reims-ctl create <name> --disk <new>.qcow2)";

/// Refuses the disk image at `path` where QEMU's probe, `qemu-img info`'s, reads it as neither
/// qcow2 nor raw: a VDI, VMDK, VHD, VHDX or UDIF DMG among them. QEMU is given a VM's disk as
/// the [`ImageFormat`] its settings name, which [`ImageFormat::detect`] reads as qcow2 by its
/// magic and as raw otherwise, so the guest would see such an image's own bytes as its disk,
/// with no partitions it knows, and an installer told to erase it would overwrite the image.
/// Says how to convert it to qcow2, then `then`. A start checks every VM's disk, which a VM
/// made by an older reims-ctl or edited by hand can hold: converting it there would change which
/// file the VM runs on unasked. A create converts such a disk ([`foreign_disk`]). Where qemu-img
/// isn't there or doesn't open the image, the disk goes on as `detect` reads it. `profile` names
/// the QEMU whose qemu-img reads it.
pub fn check_disk_format(path: &Path, profile: Profile, then: &str) -> Result<()> {
    let Ok(img) = install::qemu_img(profile) else {
        return Ok(());
    };
    let Some(Probe { format, .. }) = probe(&img, path)? else {
        return Ok(());
    };
    if format == "qcow2" || format == "raw" {
        return Ok(());
    }
    bail!(
        "{} is a {format} image: a VM's disk is qcow2 or raw, and the guest would see this \
         file's bytes as its disk, not the disk in it, and could overwrite it. Convert it, {}, \
         and {then}",
        paths::tilde(path),
        convert_by_hand(&img, path)
    )
}

/// Refuses the OpenCore image at `path`, given to a create, where QEMU's probe reads it as neither
/// qcow2 nor raw: VMware's disk among them, whose `.vmdk` can be a few lines of text that name
/// the image in a file beside it. The VM would get those bytes as its OpenCore disk, and start
/// into nothing. Says how to convert it. Where qemu-img isn't there or doesn't open it, the
/// create goes on, as it does with a disk ([`check_disk_format`]).
fn check_opencore_format(path: &Path, profile: Profile) -> Result<()> {
    if !steps::is_file(path) || ImageFormat::detect(path)? == ImageFormat::Qcow2 {
        return Ok(());
    }
    let Ok(img) = install::qemu_img(profile) else {
        return Ok(());
    };
    match probe(&img, path)? {
        Some(p) if p.format != "raw" => bail!(
            "the OpenCore image {} is a {} image, and a VM takes a qcow2 or raw one. Convert it, \
             {}, and give the copy, with OVMF_CODE.fd and OVMF_VARS.fd beside it",
            paths::tilde(path),
            p.format,
            convert_by_hand(&img, path)
        ),
        _ => Ok(()),
    }
}

/// The command that converts the image at `path` to qcow2 with the qemu-img at `img`, as a person
/// types it.
fn convert_by_hand(img: &Path, path: &Path) -> String {
    format!(
        "`{} convert -O qcow2 {} <new>.qcow2`",
        crate::qemu::quote(&img.to_string_lossy()),
        crate::qemu::quote(&path.to_string_lossy())
    )
}

/// What QEMU's probe, `qemu-img info`, reads of an image, shared with a QEMU that may hold it
/// open.
struct Probe {
    /// Its format, by qemu-img's name: "qcow2", "raw", "vmdk".
    format: String,
    /// Its guest's disk's size.
    virtual_size: Option<u64>,
    /// Whether its data is encrypted.
    encrypted: bool,
    /// The backing file it reads beneath its own data, as it names it.
    backing: Option<String>,
    /// How many snapshots it holds.
    snapshots: usize,
}

/// What QEMU's probe reads of the image at `path` ([`Probe`]): none where qemu-img doesn't open
/// it, and an error where it doesn't answer. qemu-img opens no backing file of it
/// (BDRV_O_NO_BACKING).
fn probe(img: &Path, path: &Path) -> Result<Option<Probe>> {
    let info = qemu_img_json(img, &["info", "--output=json", "-U"], path)?;
    Ok(info.and_then(|info| Probe::of(&info)))
}

impl Probe {
    /// What `info`, `qemu-img info`'s JSON, says of the image.
    fn of(info: &serde_json::Value) -> Option<Probe> {
        let text = |k: &str| info.get(k).and_then(|v| v.as_str());
        Some(Probe {
            format: text("format")?.to_owned(),
            virtual_size: info.get("virtual-size").and_then(|v| v.as_u64()),
            encrypted: info.get("encrypted").and_then(|v| v.as_bool()) == Some(true),
            backing: text("backing-filename").map(str::to_owned),
            snapshots: info
                .get("snapshots")
                .and_then(|v| v.as_array())
                .map_or(0, Vec::len),
        })
    }
}

/// Runs the qemu-img at `img` with `args` then `path`, made absolute so that a name starting with
/// `-` is no option.
fn ask_img(img: &Path, args: &[&str], path: &Path) -> std::io::Result<std::process::Output> {
    let path = std::path::absolute(path)?;
    let limit = if args[0] == "info" { LIMIT } else { LONG };
    ask_within(Command::new(img).args(args).arg(path), limit)
}

/// What qemu-img at `img` answers in JSON to `args` then `path`: none where it fails, and an error
/// where it doesn't answer ([`ask_within`]), as a disk it can't tell of is not one it refused.
fn qemu_img_json(img: &Path, args: &[&str], path: &Path) -> Result<Option<serde_json::Value>> {
    match ask_img(img, args, path) {
        Err(e) if e.kind() == std::io::ErrorKind::TimedOut => {
            Err(e).with_context(|| format!("read {}", paths::tilde(path)))
        }
        Ok(o) if o.status.success() => Ok(serde_json::from_slice(&o.stdout).ok()),
        _ => Ok(None),
    }
}

/// A disk image a create writes anew as a qcow2 disk in the VM's directory: one QEMU's probe reads
/// as neither qcow2 nor raw, or one to copy over a backing file ([`foreign_disk`]).
pub struct Foreign {
    /// Its format, by qemu-img's name.
    pub format: String,
    /// Its guest's disk's size, which the qcow2 copy grows to.
    pub virtual_size: Option<u64>,
    /// The bytes the qcow2 copy takes at first, as `qemu-img measure` reads them.
    pub needed: Option<u64>,
    /// Whether it lies over a backing file, which is copied with it into one disk.
    pub over: bool,
    /// Whether it is a qcow2 image holding snapshots, which the copy doesn't have.
    pub snapshots: bool,
    /// The qemu-img that read it, which converts it.
    img: PathBuf,
}

/// The disk image at `path` where QEMU's probe reads it as neither qcow2 nor raw
/// ([`check_disk_format`]), which a create converts ([`convert_disk`]): none where qemu-img
/// isn't there or doesn't open it, where it goes on as [`ImageFormat::detect`] reads it, or
/// where it is raw, or qcow2 that is used in place or lies over no backing file. A qcow2 one to
/// copy over a backing file is here too, as a copy of its file alone would still need the images
/// under it. Refuses an encrypted one, whose key reims-ctl doesn't take, one whose backing file
/// can't be opened, and one of another format holding snapshots, which its conversion would drop,
/// saying why. `profile` names the QEMU whose qemu-img reads it.
pub fn foreign_disk(path: &Path, mode: ImportMode, profile: Profile) -> Result<Option<Foreign>> {
    let Ok(img) = install::qemu_img(profile) else {
        return Ok(None);
    };
    let Some(p) = probe(&img, path)? else {
        return Ok(None);
    };
    let what = format!("{} is a {} image", paths::tilde(path), p.format);
    if p.format == "raw" {
        return Ok(None);
    }
    let qcow2 = p.format == "qcow2";
    if p.encrypted {
        bail!(
            "{what}, encrypted, which reims-ctl {}: it takes no image's key. Give a decrypted copy \
             of it",
            if qcow2 {
                "can't open"
            } else {
                "doesn't convert"
            }
        );
    }
    let over = p.backing.is_some();
    if qcow2 && !(over && mode == ImportMode::Copy) {
        return Ok(None);
    }
    if let Some(b) = &p.backing
        && let Err(e) = images_under(&img, path)
    {
        bail!(
            "{} holds only part of a disk: the rest is in {b}, or in an image under that, and \
             can't be read ({e}). Put it back where it was, then create the VM again",
            paths::tilde(path)
        );
    }
    if p.snapshots > 0 && !qcow2 {
        bail!(
            "{what} holding {} snapshot{}, which reims-ctl doesn't convert: the conversion keeps \
             the disk as it is now and drops them. To use one state, convert it yourself, \
             {} (with -l <snapshot> for a snapshot's), and give the copy",
            p.snapshots,
            if p.snapshots == 1 { "" } else { "s" },
            convert_by_hand(&img, path)
        );
    }
    let needed = qemu_img_json(
        &img,
        &["measure", "--output=json", "-U", "-O", "qcow2"],
        path,
    )?
    .and_then(|m| m.get("required")?.as_u64());
    Ok(Some(Foreign {
        format: p.format,
        virtual_size: p.virtual_size,
        needed,
        over,
        snapshots: p.snapshots > 0,
        img,
    }))
}

/// Whether the qemu-img at `img` opens each image under the one at `path`, its backing file and
/// that one's; what it says where it doesn't.
fn images_under(img: &Path, path: &Path) -> std::result::Result<(), String> {
    let args = ["info", "--backing-chain", "--output=json", "-U"];
    match ask_img(img, &args, path) {
        Ok(o) if o.status.success() => Ok(()),
        Ok(o) => {
            let said = String::from_utf8_lossy(&o.stderr);
            Err(said.trim().trim_start_matches("qemu-img: ").to_owned())
        }
        Err(e) => Err(e.to_string()),
    }
}

/// Refuses to convert `path`, `f`, into `dir` where the file system there has less room than
/// its qcow2 copy takes at first, before anything is downloaded, copied or made.
fn check_room(f: &Foreign, path: &Path, dir: &Path) -> Result<()> {
    let Some(need) = f.needed else {
        return Ok(());
    };
    let free = reims_restore::pipeline::free_space(dir)?;
    if need > free {
        bail!(
            "not enough space to convert {}: its qcow2 copy takes {}, and {} has {} free",
            file_name(path),
            reims_util::size(need),
            paths::tilde(dir),
            reims_util::size(free)
        );
    }
    Ok(())
}

/// Converts the disk image `src` to qcow2 in `dir`, as `<stem>.qcow2`, named relative to it:
/// `f`, a format a VM doesn't run on ([`foreign_disk`]). The original is only read. It says how
/// much it writes first, then how far it is ([`convert_told`]), and writes beside the copy and
/// renames it over; where the conversion fails or `cancel` is set (Ctrl-C, or the interface
/// quitting), qemu-img is stopped and what it wrote removed.
fn convert_disk(
    src: &Path,
    f: &Foreign,
    dir: &Path,
    stem: &str,
    progress: &mut dyn FnMut(&str),
    cancel: &std::sync::atomic::AtomicBool,
) -> Result<(PathBuf, ImageFormat)> {
    let name = format!("{stem}.qcow2");
    let dst = std::path::absolute(dir.join(&name))?;
    let part = dst.with_file_name(format!("{name}.part"));
    let src = std::path::absolute(src)?;
    let (shown, needed) = (file_name(&src), f.needed.map(reims_util::size));
    let write = (needed.as_ref())
        .map(|n| format!(": {n} to write"))
        .unwrap_or_default();
    let doing = if f.over {
        progress(&format!(
            "{shown} holds only part of its disk, and the images under it hold the rest: copying \
             them all into one disk in the VM's directory{write}. The originals stay as they are, \
             and the VM doesn't need them{}",
            if f.snapshots {
                "; the snapshots in it aren't copied"
            } else {
                ""
            }
        ));
        format!("copying {shown} and the images under it")
    } else {
        progress(&format!(
            "converting {shown}, a {} image, to qcow2 in the VM's directory{write}",
            f.format
        ));
        format!("converting {shown} to qcow2")
    };
    let of = needed.map(|n| format!(" of {n}")).unwrap_or_default();
    // Read as the format the probe named, as a VM would have.
    let args = ["convert", "-p", "-f", f.format.as_str(), "-O", "qcow2"];
    let go = || !cancel.load(std::sync::atomic::Ordering::SeqCst);
    if let Err(e) = convert_told(&f.img, &args, &src, &part, &doing, &of, progress, &go) {
        let _ = steps::remove_file(&part);
        return Err(e);
    }
    if let Err(e) = crate::os::rename_held(&part, &dst, crate::os::HELD_FILE) {
        let _ = steps::remove_file(&part);
        return Err(e).with_context(|| format!("rename {}", part.display()));
    }
    Ok((PathBuf::from(name), ImageFormat::Qcow2))
}

/// `bytes` in GiB, as reims-ctl takes a disk's size: "64 GiB", "4.5 GiB".
fn gib(bytes: u64) -> String {
    let g = bytes as f64 / (1u64 << 30) as f64;
    if g.fract() == 0.0 {
        format!("{g} GB")
    } else {
        format!("{g:.1} GB")
    }
}

/// Removes everything in `dir` but the entry named `keep`: each entry it can, then the first
/// error, if any.
pub fn empty(dir: &Path, keep: Option<&std::ffi::OsStr>) -> std::io::Result<()> {
    let mut first = Ok(());
    for e in steps::read_dir(dir)? {
        let removed = e.and_then(|e| {
            if keep == Some(e.file_name().as_os_str()) {
                return Ok(());
            }
            if e.file_type()?.is_dir() {
                steps::remove_dir_all(e.path())
            } else {
                steps::remove_file(e.path())
            }
        });
        if first.is_ok() {
            first = removed;
        }
    }
    first
}

fn not_empty(dir: &Path) -> anyhow::Error {
    anyhow::anyhow!(
        "{} is not empty: choose a new or empty directory",
        dir.display()
    )
}

/// Makes `dir` for a VM, where it isn't there, for the user alone (0700), as it holds the VM's
/// disk: a Mac's accounts can read each other's home directories. So is reims-ctl's own directory
/// of VMs; any other on the way to `dir` takes the user's umask, and one that is there already
/// keeps its mode. Whether `dir` was made.
fn make_dir(dir: &Path) -> std::io::Result<bool> {
    let made = |d: &Path| match crate::os::create_private_dir(d) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && steps::is_dir(d) => Ok(false),
        Err(e) => Err(e),
    };
    let vms = paths::default_vms_dir();
    if dir.starts_with(&vms) {
        steps::create_dir_all(paths::data_dir())?;
        made(&vms)?;
    }
    if let Some(parent) = dir.parent() {
        steps::create_dir_all(parent)?;
    }
    made(dir)
}

/// Takes `dir` for a VM being made: makes it, or takes it as it is where it is empty, and marks
/// it, so that another create into it finds it taken, though its own check came before this
/// one's download. A directory an interrupted create left is emptied and taken: everything in
/// it is that create's, as a claim takes only a new or empty directory, but where it holds a VM
/// ([`leftover`]). Its downloads are not in it but in the installers' directory, where the next
/// create's download carries on.
fn claim(dir: &Path, progress: &mut dyn FnMut(&str)) -> Result<Claim> {
    let made = make_dir(dir).with_context(|| format!("create {}", dir.display()))?;
    let claimed = claim_made(dir, made, progress);
    if made && claimed.is_err() {
        // Nothing is in it, or another create's marker, by which it stays.
        let _ = steps::remove_dir(dir);
    }
    claimed
}

/// [`claim`], of a directory that is there, whether that `made` it.
fn claim_made(dir: &Path, made: bool, progress: &mut dyn FnMut(&str)) -> Result<Claim> {
    if steps::read_dir(dir)?.next().is_some() {
        let Some(marker) = leftover(dir)? else {
            return Err(not_empty(dir));
        };
        progress(&format!(
            "removing what an interrupted create left in {}",
            paths::tilde(dir)
        ));
        let what = format!(
            "remove what an interrupted create left in {}",
            dir.display()
        );
        empty(dir, Some(CREATING.as_ref())).context(what)?;
        return Ok(Claim {
            made: false,
            marker,
        });
    }
    // Of two creates that both found it empty, the second finds the first's mark, or, where it
    // took the mark for a leftover before the first locked it, the first finds it locked.
    let marker = steps::create_new(dir.join(CREATING)).map_err(|e| match e.kind() {
        std::io::ErrorKind::AlreadyExists => not_empty(dir),
        _ => anyhow::Error::from(e).context(format!("write in {}", dir.display())),
    })?;
    // A filesystem that takes no lock leaves the marker unlocked, and a later create finds the
    // directory taken.
    if let Err(std::fs::TryLockError::WouldBlock) = marker.try_lock() {
        return Err(not_empty(dir));
    }
    Ok(Claim { made, marker })
}

/// The version of the macOS `asked` names, as `--macos` takes it, without a download: a number
/// ("26") or a release ("26.6.2") by itself, a name or `latest` by reims-util's list of
/// `versions`, newest first, as that macOS's number ("26"). A name is taken in the forms
/// reims-util takes: its slug or its name, in any case, with or without spaces, hyphens and
/// "macOS" before it ("high-sierra", "High Sierra", "highsierra", "macOS High Sierra"). None for
/// a build ("25G83"), which only its download names, or where the list cannot be read.
fn asked_version(
    asked: &str,
    versions: &dyn Fn() -> Result<Vec<reims_util::Version>>,
) -> Option<String> {
    let a = asked.trim().to_ascii_lowercase();
    let a = a.strip_prefix("macos").unwrap_or(&a).trim();
    let first = a.split('.').next().unwrap_or_default();
    if !first.is_empty() && first.bytes().all(|b| b.is_ascii_digit()) {
        return Some(a.to_string());
    }
    let list = versions().ok()?;
    let squash = |s: &str| s.to_ascii_lowercase().replace([' ', '-'], "");
    let v = if a == "latest" {
        list.first()
    } else {
        list.iter()
            .find(|v| squash(&v.slug) == squash(a) || squash(v.short_name()) == squash(a))
    }?;
    Some(v.number().to_string())
}

fn base_config(spec: &Spec, profile: Profile, disk: PathBuf, disk_format: ImageFormat) -> VmConfig {
    // Asked first, as its CPUs and its memory by default are what this leaves them.
    let engine = crate::engine::installed(profile, Host::current()).name;
    let (cpus, threads_per_core) = cpus_of(profile, spec.cpus, spec.threads_per_core);
    // Its graphics saved by name: an image made for the one it is on may not suit another.
    VmConfig {
        name: spec.name.clone(),
        profile,
        cpus,
        threads_per_core,
        memory_mib: (spec.memory_mib)
            .unwrap_or_else(|| default_memory_mib(profile, engine.as_deref())),
        disk,
        disk_format,
        stop_timeout_secs: 90,
        extra_args: vec![],
        wireless: spec.wireless,
        webcam: Default::default(),
        graphics: Some(spec.graphics.unwrap_or_default()),
        display: spec.display.clone(),
        gpu: spec.gpu.clone(),
        audio: Audio {
            enabled: spec.audio,
            ..Audio::default()
        },
        network: Network {
            enabled: spec.network,
            bridged: spec.bridged,
            mac: spec.mac.clone().unwrap_or_else(random_mac),
            ssh_port: spec.ssh_port.and_then(ssh_port),
            forwards: spec.forwards.clone(),
        },
        logs: Logs {
            enabled: spec.logs,
            ..Logs::default()
        },
        q35: None,
        vmapple: None,
        extra_env: BTreeMap::new(),
        usb: vec![],
        host_disks: vec![],
    }
}

/// What a create that gives macOS on an existing disk a new OpenCore image presenting a Mac of
/// its own says, where it keeps no Mac of the disk's ([`disks_mac`]): the image presents a new
/// serial number, MLB and UUID, so the disk's macOS boots on a Mac it has not run on, and runs
/// Setup Assistant once at that boot. While Setup Assistant is open, macOS shuts down at neither
/// the keys nor the power button [`crate::runtime::stop`] sends, so a stop then ends in a
/// power-off at its timeout.
/// Measured with a macOS 26.7.2 (25G332) disk on a Radeon 780M host, 2026-11-07: on a new image,
/// Setup Assistant (`-MiniBuddyYes`) ran from about 10 s after boot, and the guest ignored the
/// keys and the button for 180 s, and System Events' `shut down` for 120 s, while `sudo shutdown
/// -h now` over SSH, which no stop can send without the guest's password, powered it off in 6 s;
/// on the image it booted from before (`--opencore`), Setup Assistant did not run, and the keys
/// shut it down within 20 s. On reims-vgpu's own device a stop also asks the guest's drivers,
/// which shut Setup Assistant down from the second boot on them: the first writes the launchd
/// job that does it (docs/graphics-kext/design.md, "The stop request"), so only a stop in that
/// boot powers off. On VMware SVGA no driver of ours runs. None where the disk is new, or an
/// image is given.
fn new_mac_note(spec: &Spec) -> Option<&'static str> {
    if !matches!(spec.disk, Some(DiskSource::Existing { .. })) || spec.opencore.is_some() {
        return None;
    }
    Some(
        if spec.graphics.unwrap_or_default() == Graphics::ReimsVgpu {
            "macOS on this disk will boot on a new Mac (a new serial number and UUID), so it opens \
         Setup Assistant once. From the second boot on reims-vgpu's drivers, a stop with a \
         timeout shuts Setup Assistant down; the first boot on them sets that up, and a stop in \
         that boot powers the VM off at its timeout, so finish Setup Assistant in the VM's window \
         then. --opencore with the image the disk booted from keeps its Mac"
        } else {
            "macOS on this disk will boot on a new Mac (a new serial number and UUID), so it opens \
         Setup Assistant once: finish it in the VM's window, since until then it does not shut \
         down when asked. --opencore with the image the disk booted from keeps its Mac"
        },
    )
}

/// The OpenCore image beside an existing disk, as a VM's directory holds them, reims-ctl's or one
/// reims-util made an image into: `opencore.qcow2`, else `opencore.img`, in the disk's directory.
fn image_beside(disk: &Path) -> Option<PathBuf> {
    let dir = disk.parent()?;
    ["opencore.qcow2", "opencore.img"]
        .into_iter()
        .map(|n| dir.join(n))
        .find(|p| steps::is_file(p))
}

/// The Mac macOS on an existing disk ran on, where the create is given no image: the image beside
/// the disk ([`image_beside`]), the Mac it presents and the installer's language it sets, empty
/// where it sets none. The VM's image is made to present that Mac in that language, as a renewal of
/// the image does, so the disk's macOS boots on the Mac it knows and opens no Setup Assistant,
/// which would hold up its shutdowns ([`new_mac_note`]). None for a copy of the disk of a VM
/// reims-ctl has, `copy_of` ([`copy_of_a_vm`]): that copy runs beside the VM, so it is a Mac of its
/// own, as two VMs running as one Mac would be one Mac to Apple's services, which know a Mac by its
/// serial number, MLB and ROM. A VM given that disk in place runs the VM's own macOS, never beside
/// it (runtime.rs refuses a start on a disk another VM runs on), so it keeps the Mac. `progress`
/// hears why an image beside the disk is not taken.
fn disks_mac(
    spec: &Spec,
    copy_of: Option<&str>,
    progress: &mut dyn FnMut(&str),
) -> Option<(PathBuf, Identity, String)> {
    let Some(DiskSource::Existing { path, .. }) = &spec.disk else {
        return None;
    };
    if spec.opencore.is_some() {
        return None;
    }
    let image = image_beside(path)?;
    if let Some(vm) = copy_of {
        progress(&format!(
            "this is a copy of {vm}'s disk, so it runs beside {vm} as a Mac of its own"
        ));
        return None;
    }
    let read = ImageFormat::detect(&image)
        .and_then(|f| opencore::Config::read(&image, f))
        .and_then(|c| Ok((c.identity()?, c.prev_lang().unwrap_or_default())));
    match read {
        Ok((id, prev_lang)) => Some((image, id, prev_lang)),
        Err(e) => {
            progress(&format!(
                "could not read the Mac {} presents: {e:#}",
                paths::tilde(&image)
            ));
            None
        }
    }
}

/// The VM of those reims-ctl has whose disk the spec's copied disk is, where the image beside the
/// disk would otherwise present its Mac ([`disks_mac`]); none for any other disk.
fn copy_of_a_vm(spec: &Spec) -> Result<Option<String>> {
    match &spec.disk {
        Some(DiskSource::Existing {
            path,
            mode: ImportMode::Copy,
        }) if spec.opencore.is_none() && image_beside(path).is_some() => vm_with_disk(path),
        _ => Ok(None),
    }
}

/// Holds the VM whose disk the spec's copied disk is ([`crate::hold`]), so that it does not start
/// while its disk is copied; none for any other disk. Refused while a VM runs on the disk: QEMU
/// holds a part of the image's tables, and the guest of its files, in memory, and a full copy
/// takes minutes over what they write meanwhile, so the copy would be of no one moment. Refused
/// too where a restore of a snapshot of the VM was cut off, which may have left the disk half
/// restored. A suspended VM's disk is whole, as after a power cut: `progress` is told so. A disk
/// another program's QEMU has open is refused by QEMU's own lock on it ([`refuse_locked`]).
fn hold_source(spec: &Spec, progress: &mut dyn FnMut(&str)) -> Result<Option<crate::hold::Hold>> {
    let Some(DiskSource::Existing {
        path,
        mode: ImportMode::Copy,
    }) = &spec.disk
    else {
        return Ok(None);
    };
    let disk = steps::canonicalize(path).with_context(|| format!("read {}", path.display()))?;
    let whether = format!("a VM runs on {}", paths::tilde(&disk));
    let on_it = |vm: &Vm| steps::canonicalize(vm.disk()).is_ok_and(|theirs| theirs == disk);
    let running = || {
        crate::runtime::other_using(None, &whether, |vm| {
            on_it(vm) && crate::runtime::running(vm)
        })
    };
    let refuse = |runs: Option<String>| match runs {
        Some(name) => Err(anyhow::anyhow!(
            "{name} is running on {}, and a copy of a disk in use can be corrupt: stop {name} \
             first",
            paths::tilde(&disk)
        )),
        None => Ok(()),
    };
    refuse(running()?)?;
    let Some(name) = vm_with_disk(path)? else {
        refuse_locked(&disk)?;
        return Ok(None);
    };
    let vm = Registry::load()?.open(&name)?;
    let held = crate::hold::with_disk(&vm, "copying its disk")?;
    // One started since it was looked at, before it was held.
    refuse(running()?)?;
    refuse_locked(&disk)?;
    crate::snapshot::refuse_cut_off(&vm)?;
    if crate::suspend::saved(&vm) {
        progress(&format!(
            "{name} is suspended: the copy of its disk starts as after a power cut, without what \
             was unsaved in {name}'s open apps"
        ));
    }
    Ok(Some(held))
}

/// Refuses to copy `disk` where a QEMU that reims-ctl did not start, as virt-manager's, has it open
/// to write ([`crate::os::qemu_writes`]).
fn refuse_locked(disk: &Path) -> Result<()> {
    if crate::os::qemu_writes(disk) {
        bail!(
            "{} is open in another program, such as a VM of virt-manager's, and a copy of a disk \
             in use can be corrupt: shut that VM down first",
            paths::tilde(disk)
        );
    }
    Ok(())
}

/// The VM of those reims-ctl has whose disk `disk` is, by name: an error where that can't be
/// told ([`crate::runtime::other_using`]).
fn vm_with_disk(disk: &Path) -> Result<Option<String>> {
    let disk = steps::canonicalize(disk).with_context(|| format!("read {}", disk.display()))?;
    let whether = format!("{} is a VM's disk", paths::tilde(&disk));
    crate::runtime::other_using(None, &whether, |vm| {
        steps::canonicalize(vm.path(&vm.config.disk)).is_ok_and(|theirs| theirs == disk)
    })
}

/// The network card address a Mac's ROM is (12 hex digits), as a Mac's ROM is its first network
/// card's address: none for a multicast address, which no card has.
fn mac_of_rom(rom: &str) -> Option<String> {
    let b = (0..6)
        .map(|i| u8::from_str_radix(rom.get(i * 2..i * 2 + 2)?, 16).ok())
        .collect::<Option<Vec<u8>>>()?;
    (rom.len() == 12 && (b[0] & 1) == 0).then(|| {
        b.iter()
            .map(|x| format!("{x:02x}"))
            .collect::<Vec<_>>()
            .join(":")
    })
}

/// What [`make_q35`] is given beside the spec: the macOS version, where an installer was
/// downloaded for it; the VM whose disk the spec's copied disk is ([`copy_of_a_vm`]); a disk of
/// another format than qcow2 or raw, which is converted ([`foreign_disk`]); the drivers of its
/// Wi-Fi card; the flag that stops a conversion or a copy; and which of them a stop says it
/// stopped.
struct Made<'a> {
    macos: Option<&'a str>,
    copy_of: Option<&'a str>,
    foreign: Option<&'a Foreign>,
    drivers: WifiDrivers,
    cancel: &'a std::sync::atomic::AtomicBool,
    doing: std::cell::Cell<&'static str>,
}

/// A DMG installer's conversion, as [`Made::doing`] names it.
const INSTALLER_CONVERSION: &str = "installer's conversion";

/// Makes an x86-64 VM on `graphics`, which its settings save by name.
fn make_q35(
    spec: &Spec,
    graphics: Graphics,
    dir: &Path,
    made: &Made,
    progress: &mut dyn FnMut(&str),
) -> Result<Vm> {
    let macos = made.macos;
    // The disk.
    let (disk, disk_format) = match spec.disk.clone() {
        Some(DiskSource::New { size_mib }) => {
            // With no QEMU here the VM would not start.
            install::qemu_img(Profile::Q35X86_64)?;
            progress("creating the disk");
            crate::new_disk::make(&dir.join("disk.qcow2"), size_mib << 20)?;
            (PathBuf::from("disk.qcow2"), ImageFormat::Qcow2)
        }
        Some(DiskSource::Existing { path, mode }) => match made.foreign {
            Some(f) => {
                if mode == ImportMode::InPlace {
                    progress(&format!(
                        "{} is a {} image, which no VM runs on in place: it is converted into \
                         the VM's directory, the original stays as it is, and the VM runs on \
                         the copy",
                        file_name(&path),
                        f.format
                    ));
                }
                convert_disk(&path, f, dir, "disk", progress, made.cancel)?
            }
            None => import_disk(&path, mode, dir, "disk", progress, made.cancel)?,
        },
        None => bail!("give the VM a disk: a new one's size, or an existing image"),
    };

    // OpenCore and OVMF: made for the VM, or copies of what was given. A made image presents the
    // Mac an existing disk's macOS ran on where the image it booted from is beside it, else a Mac
    // of its own. A Mac's ROM is its first network card's address: a new Mac's ROM is the VM's
    // card's, and a VM presenting the disk's Mac takes that Mac's ROM for its card, unless a MAC
    // was given.
    let kept = disks_mac(spec, made.copy_of, progress);
    let mac = spec
        .mac
        .clone()
        .or_else(|| kept.as_ref().and_then(|(_, id, _)| mac_of_rom(&id.rom)))
        .unwrap_or_else(random_mac);
    let (oc_name, oc_format) = match &spec.opencore {
        None => {
            let kexts = reims_util::kext_args(graphics, made.drivers)?;
            let image = dir.join("opencore.qcow2");
            match &kept {
                Some((beside, id, beside_lang)) => {
                    progress(&format!(
                        "presenting the Mac {} presents, the one macOS on this disk ran on: {}",
                        paths::tilde(beside),
                        reims_util::mac_named(&id.model)
                    ));
                    // A renewal of the disk's image keeps its installer language; an image made
                    // from the disk does too, unless --prev-lang names another.
                    let prev_lang = if spec.prev_lang.is_empty() {
                        beside_lang.clone()
                    } else {
                        spec.prev_lang.clone()
                    };
                    reims_util::opencore_presenting(&image, id, &kexts, &prev_lang, progress)?;
                }
                None => {
                    reims_util::opencore(&image, &mac, macos, &kexts, &spec.prev_lang, progress)?;
                    if let Some(note) = new_mac_note(spec) {
                        progress(note);
                    }
                }
            }
            (PathBuf::from("opencore.qcow2"), ImageFormat::Qcow2)
        }
        Some(src) => {
            progress("copying the OpenCore image");
            let format = ImageFormat::detect(src)?;
            let name = format!("opencore.{}", format.ext());
            copy::file(src, &dir.join(&name), progress)?;
            // The Mac it presents was chosen for the macOS it was made for, which may not be
            // the disk's.
            match opencore::Config::read(&dir.join(&name), format).and_then(|c| c.identity()) {
                Ok(id) => progress(&format!(
                    "the OpenCore image given presents {}",
                    reims_util::mac_named(&id.model)
                )),
                Err(e) => progress(&format!(
                    "could not read the Mac the OpenCore image given presents: {e:#}"
                )),
            }
            (PathBuf::from(name), format)
        }
    };
    // An image given brings its OVMF beside it, as a made one's is written beside it.
    if let Some(src) = &spec.opencore {
        let (code, vars) = own_firmware(src)?;
        progress("copying the firmware");
        copy::file(&code, &dir.join("OVMF_CODE.fd"), progress)?;
        copy::file(&vars, &dir.join("OVMF_VARS.fd"), progress)?;
    }
    // A read-only source's copy is read-only too; the variables are written.
    let _ = crate::os::make_writable(&dir.join("OVMF_VARS.fd"));

    let installer = match spec.installer.clone() {
        Some(i) => {
            made.doing.set(INSTALLER_CONVERSION);
            Some(installer_media_until(&i, dir, progress, made.cancel)?)
        }
        None => None,
    };
    let mut c = base_config(spec, Profile::Q35X86_64, disk, disk_format);
    c.graphics = Some(graphics);
    c.network.mac = mac;
    c.q35 = Some(Q35 {
        opencore: oc_name,
        opencore_format: oc_format,
        opencore_kept: None,
        firmware_code: "OVMF_CODE.fd".into(),
        firmware_vars: "OVMF_VARS.fd".into(),
        installer,
        cpu_model: default_cpu_model(),
        cpu_flags: default_cpu_flags(),
        disk_controller: Some(DiskController::Nvme),
        disk_port: 3,
    });
    Ok(Vm {
        dir: dir.to_path_buf(),
        config: c,
    })
}

fn import_disk(
    src: &Path,
    mode: ImportMode,
    dir: &Path,
    stem: &str,
    progress: &mut dyn FnMut(&str),
    cancel: &std::sync::atomic::AtomicBool,
) -> Result<(PathBuf, ImageFormat)> {
    check_disk_file(src)?;
    let src = steps::canonicalize(src)?;
    let format = ImageFormat::detect(&src)?;
    Ok(match mode {
        ImportMode::InPlace => (src, format),
        ImportMode::Copy => {
            progress(&format!("copying {}", file_name(&src)));
            let name = format!("{stem}.{}", format.ext());
            copy::image(&src, &dir.join(&name), progress, cancel)?;
            let _ = crate::os::make_writable(&dir.join(&name));
            // The snapshots reims-ctl kept inside the disk are its VM's: their records stay with
            // it, and the copy has no use for them.
            if format == ImageFormat::Qcow2 {
                match crate::snapshot::drop_carried(&dir.join(&name), Profile::Q35X86_64) {
                    Ok(0) => {}
                    Ok(n) => progress(&format!(
                        "left out the {n} snapshot{} its VM keeps inside {}: they stay that VM's",
                        if n == 1 { "" } else { "s" },
                        file_name(&src)
                    )),
                    Err(e) => progress(&format!(
                        "could not leave out the snapshots its VM keeps inside {}, which take \
                         space in the copy: {e:#}",
                        file_name(&src)
                    )),
                }
            }
            (PathBuf::from(name), format)
        }
    })
}

/// Refuses a disk to give a VM that is no file: a folder, as another program's VM is, a device, or
/// nothing.
fn check_disk_file(path: &Path) -> Result<()> {
    if steps::is_dir(path) {
        bail!(
            "the disk {} is a folder: give the disk image in it",
            path.display()
        );
    }
    if !steps::exists(path) {
        bail!("the disk {} does not exist", path.display());
    }
    if !steps::is_file(path) {
        bail!("the disk {} is no file: give a disk image", path.display());
    }
    Ok(())
}

/// Refuses an installer to give a VM that no Mac starts from, which the VM would show nothing of:
/// a folder, as an app is; a package or a zip archive, by its first bytes; and a qcow2 image,
/// which QEMU reads as the raw image an installer is.
pub fn check_installer(path: &Path) -> Result<()> {
    let p = path.display();
    if !steps::exists(path) {
        bail!("the installer {p} does not exist");
    }
    let mut magic = Vec::new();
    let folder = steps::is_dir(path);
    if !folder {
        steps::open(path)
            .and_then(|f| f.take(4).read_to_end(&mut magic))
            .with_context(|| format!("open {p}"))?;
    }
    let what = match magic.as_slice() {
        b"QFI\xfb" => {
            let img = install::qemu_img(Profile::Q35X86_64).unwrap_or_else(|_| "qemu-img".into());
            let [img, from] = [&img, path].map(|p| crate::qemu::quote(&p.to_string_lossy()));
            bail!(
                "the installer {p} is a qcow2 image, and a VM reads its installer as a raw one: \
                 `{img} convert -O raw {from} installer.img` makes a raw copy to give instead"
            );
        }
        b"xar!" => "a package",
        b"PK\x03\x04" => "a zip archive",
        _ if !folder => return Ok(()),
        _ if path.extension().is_some_and(|e| e == "app") => "an app",
        _ => "a folder",
    };
    bail!(
        "the installer {p} is {what}, and a VM's is a disk image, such as BaseSystem.dmg: \
         reims-ctl create NAME --macos tahoe downloads one"
    );
}

/// The VM's raw copy of an installer DMG, in its directory.
pub const INSTALLER_COPY: &str = "installer.img";

/// Whether `p` is a DMG QEMU reads only through its dmg driver: a UDIF image, which ends in a
/// 512-byte trailer starting `koly`. A read/write DMG (UDRW) has none: it is a raw image.
pub fn is_dmg(p: &Path) -> Result<bool> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = steps::open(p).with_context(|| format!("open {}", p.display()))?;
    let len = f.metadata()?.len();
    if len < 512 {
        return Ok(false);
    }
    f.seek(SeekFrom::Start(len - 512))?;
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic)?;
    Ok(magic == *b"koly")
}

/// The installer a VM in `dir` attaches for `src`: `src` itself, used in place, or, for a DMG
/// (a recovery image, BaseSystem.dmg, which is what reims-util's online installer is), a raw
/// copy qemu-img writes into `dir`, named relative to it. QEMU could read the DMG itself, but
/// decompresses a whole chunk for each read outside the last one: 4 KiB reads 1 MiB apart took
/// 2.5 ms each from a 2.5 GiB recovery image against 0.05 ms from its raw copy, which took 10 s
/// to make (measured on a Ryzen 7 7840HS).
///
/// The installed QEMU reads zlib DMGs (Apple's recovery images, as osrecovery.apple.com serves
/// them, are); bzip2 and LZFSE ones only where it was built with their libraries, and LZMA and
/// ADC ones never.
///
/// The conversion writes the whole raw image, which no reflink can make from a DMG, so it says so
/// first with the image's size, then how far it is, as a long full copy does ([`copy`]). A raw
/// image `dir`'s file system can't hold, on FAT, is refused before it is written ([`check_fits`]).
/// It stops at Ctrl-C where its caller has it ([`restore::stop_at_interrupt`]) and as the interface
/// quits, and removes the part it wrote.
pub fn installer_media(src: &Path, dir: &Path, progress: &mut dyn FnMut(&str)) -> Result<PathBuf> {
    let _busy = restore::RUNNING.one();
    installer_media_until(src, dir, progress, restore::cancel_flag())
}

/// [`installer_media`], stopped when `cancel` is set.
fn installer_media_until(
    src: &Path,
    dir: &Path,
    progress: &mut dyn FnMut(&str),
    cancel: &std::sync::atomic::AtomicBool,
) -> Result<PathBuf> {
    if !is_dmg(src)? {
        return Ok(src.to_path_buf());
    }
    // Written beside the copy and renamed over it: a running VM may have it open. On Windows its
    // QEMU holds it so that nothing replaces it, and the rename would fail only after the
    // conversion, which writes gigabytes for minutes.
    let img = dir.join(INSTALLER_COPY);
    if crate::os::held_against_delete(&img) {
        bail!(
            "{} is open in another process, the VM's QEMU while it runs, so a new copy cannot \
             replace it: stop the VM first",
            paths::tilde(&img)
        );
    }
    let part = installer_part(dir);
    let _awake = crate::awake::hold();
    let converted = convert_dmg(src, &part, progress, cancel);
    if let Err(e) = converted {
        let _ = steps::remove_file(&part);
        let e = format!("{e:#}");
        // qemu-img's warning names the compression: "dmg-lzfse module is missing", "chunks
        // of unknown type".
        if e.contains("module is missing") || e.contains("unknown type") {
            bail!(
                "{e}\n{} is compressed in a way this QEMU does not read: on a Mac, `hdiutil \
                 convert {} -format UDZO -o <new>.dmg` makes a zlib copy, which it does",
                file_name(src),
                crate::qemu::quote(&src.to_string_lossy())
            );
        }
        bail!("{e}");
    }
    // The rename can still fail, on Windows where the VM started during the conversion: the
    // part is removed then.
    if let Err(e) = crate::os::rename_held(&part, &img, crate::os::HELD_FILE) {
        let _ = steps::remove_file(&part);
        return Err(e).with_context(|| format!("rename {}", part.display()));
    }
    Ok(PathBuf::from(INSTALLER_COPY))
}

/// What an installer DMG's conversion writes, in the VM's directory `dir`, until it is whole.
fn installer_part(dir: &Path) -> PathBuf {
    dir.join(format!("{INSTALLER_COPY}.part"))
}

/// Removes the part that a conversion ended by a kill or a power cut left in the VM's directory
/// `dir`, up to 20 GB that nothing else would remove but the next DMG's conversion. One written
/// within the last day stays: another reims-ctl may be writing it, and takes minutes.
pub fn tidy_installer_part(dir: &Path) {
    let part = installer_part(dir);
    let written = steps::metadata(&part).and_then(|m| m.modified());
    let old = |t: std::time::SystemTime| t.elapsed().is_ok_and(|e| e.as_secs() > 24 * 60 * 60);
    if written.is_ok_and(old) {
        let _ = steps::remove_file(&part);
    }
}

/// Converts the DMG `src` to the raw image `dst` with qemu-img, telling `progress` the raw
/// image's size and why it is written in full, then how far it is: each whole percent, at most
/// once a second but for the first and the last.
fn convert_dmg(
    src: &Path,
    dst: &Path,
    progress: &mut dyn FnMut(&str),
    cancel: &std::sync::atomic::AtomicBool,
) -> Result<()> {
    let img = install::qemu_img(Profile::Q35X86_64)?;
    let name = file_name(src);
    let total = raw_size(&img, src);
    if let (Some(t), Some(dir)) = (total, dst.parent()) {
        check_fits(
            dir,
            t,
            &format!("the raw copy of {name} is {}", gib(t)),
            "convert it to a raw image on another file system, which the VM uses in place",
        )?;
    }
    let of = total
        .map(|t| format!(" of {}", reims_util::size(t)))
        .unwrap_or_default();
    progress(&format!(
        "converting {name} to a raw image{}, written in full: no reflink makes one from a DMG",
        total
            .map(|t| format!(", {}", reims_util::size(t)))
            .unwrap_or_default()
    ));
    let args = ["convert", "-p", "-f", "dmg", "-O", "raw"];
    let doing = format!("converting {name} to a raw image");
    let go = || !cancel.load(std::sync::atomic::Ordering::SeqCst);
    convert_told(&img, &args, src, dst, &doing, &of, progress, &go)
}

/// Runs the qemu-img at `img` with `args`, then `src` and `dst`, a `convert -p`, telling
/// `progress` how far it is, "`doing`: N%`of`", each whole percent, at most once a second but
/// for the first and the last. Once `go` says no, it stops qemu-img and fails. qemu-img ends
/// with its image still in the host's memory, so the image is written to its disk before this says
/// it is there: a person can delete the original at once.
#[allow(clippy::too_many_arguments)]
#[expect(
    clippy::disallowed_methods,
    reason = "a disk's conversion, which `go` ends"
)]
pub(crate) fn convert_told(
    img: &Path,
    args: &[&str],
    src: &Path,
    dst: &Path,
    doing: &str,
    of: &str,
    progress: &mut dyn FnMut(&str),
    go: &dyn Fn() -> bool,
) -> Result<()> {
    use std::sync::mpsc::RecvTimeoutError;
    steps::step("qemu-img convert", src)?;
    let mut cmd = Command::new(img);
    cmd.args(args)
        .arg(src)
        .arg(dst)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    // On Linux qemu-img ends with reims-ctl, however reims-ctl ends: one left running would go on
    // writing a copy no start takes, holding its source's lock.
    crate::reims_util::end_with_parent(&mut cmd);
    let mut child = cmd
        .spawn()
        .with_context(|| format!("run {}", img.display()))?;
    let stderr = child.stderr.take();
    let err_thread = std::thread::spawn(move || {
        let mut s = String::new();
        if let Some(mut e) = stderr {
            let _ = e.read_to_string(&mut s);
        }
        s
    });
    // Read on a thread of its own, so that `go` is asked while qemu-img prints nothing.
    let mut out = child.stdout.take().context("qemu-img's output")?;
    let (tx, rx) = std::sync::mpsc::channel();
    let out_thread = std::thread::spawn(move || {
        let (mut buf, mut line) = ([0u8; 256], Vec::new());
        loop {
            let n = match out.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => n,
            };
            for &b in &buf[..n] {
                if b != b'\r' && b != b'\n' {
                    line.push(b);
                    continue;
                }
                if let Some(pct) = convert_percent(&String::from_utf8_lossy(&line))
                    && tx.send(pct).is_err()
                {
                    return;
                }
                line.clear();
            }
        }
    });
    let mut shown = crate::work::Paced::default();
    let mut stopped = false;
    loop {
        if !go() {
            let _ = child.kill();
            stopped = true;
            break;
        }
        let pct = match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(pct) => pct,
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => break,
        };
        if shown.due(pct, pct == 100) {
            progress(&format!("{doing}: {pct}%{of}"));
        }
    }
    drop(rx);
    let status = child.wait()?;
    let _ = out_thread.join();
    let err = err_thread.join().unwrap_or_default();
    if stopped {
        bail!("qemu-img was stopped");
    }
    if !status.success() {
        bail!("qemu-img failed: {}", err.trim());
    }
    steps::open_to_write(dst)
        .and_then(|f| reims_restore::sys::synced(&f))
        .with_context(|| format!("sync {}", dst.display()))
}

/// The whole percent in a line of `qemu-img convert -p`'s progress, `    (12.50/100%)`.
fn convert_percent(line: &str) -> Option<u64> {
    let (done, rest) = line.trim().strip_prefix('(')?.split_once('/')?;
    if rest != "100%)" {
        return None;
    }
    let done: f64 = done.parse().ok()?;
    Some(done.clamp(0.0, 100.0) as u64)
}

/// The size of the raw image of the DMG `src`, as qemu-img reads it, or None where it reads none.
fn raw_size(img: &Path, src: &Path) -> Option<u64> {
    let info = ["info", "--output=json", "-f", "dmg"];
    let out = ask(Command::new(img).args(info).arg(src)).ok()?;
    if !out.status.success() {
        return None;
    }
    let info: serde_json::Value = serde_json::from_slice(&out.stdout).ok()?;
    info.get("virtual-size")?.as_u64()
}

/// OVMF's code and variables beside an OpenCore image of the user's, as reims-util writes them
/// beside the images it makes and a VM's directory holds them.
pub fn firmware_beside(opencore: &Path) -> Option<(PathBuf, PathBuf)> {
    let dir = opencore.parent()?;
    let (code, vars) = (dir.join("OVMF_CODE.fd"), dir.join("OVMF_VARS.fd"));
    (steps::is_file(&code) && steps::is_file(&vars)).then_some((code, vars))
}

/// The OVMF beside `opencore`, an OpenCore image of the user's, or why there is none.
fn own_firmware(opencore: &Path) -> Result<(PathBuf, PathBuf)> {
    if !steps::is_file(opencore) {
        bail!("the OpenCore image {} does not exist", opencore.display());
    }
    firmware_beside(opencore).with_context(|| {
        format!(
            "no OVMF_CODE.fd and OVMF_VARS.fd beside {}: copy the OVMF code and variables it \
             boots with beside it under those names, or give no OpenCore image to have one made \
             for the VM",
            opencore.display()
        )
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use reims_restore::sys::steps::Turns;
    #[cfg(unix)]
    use std::time::Instant;

    /// A sysfs topology for [`HostCores::of_sysfs`]: each online CPU's package and core id,
    /// as their files hold them (with the newline).
    fn topology(cores: Vec<u32>) -> impl Fn(u32) -> Option<(String, String)> {
        move |cpu| {
            let core = cores.get(cpu as usize)?;
            Some(("0\n".to_string(), format!("{core}\n")))
        }
    }

    /// msi's Core Ultra 9 275HX: 8 performance cores (CPUs 0-7) and 16 efficiency cores
    /// (CPUs 8-23), no SMT, the shape the default was measured on: 8 + 16 / 2 = 16.
    #[test]
    fn default_cpus_of_8_performance_and_16_efficiency_cores_is_16() {
        let cores = (0..24)
            .map(|c| if c < 8 { c * 4 } else { 32 + c })
            .collect();
        let hybrid = HostCores::of_sysfs("0-23\n", Some("8-23\n"), topology(cores));
        let want = HostCores {
            performance: 8,
            efficiency: 16,
        };
        assert_eq!(hybrid, Some(want));
        assert_eq!(cpus_for(24, hybrid, false).cpus(), 16);
    }

    /// 6 performance cores of two threads each (CPUs 0-11, siblings sharing a core id) and 8
    /// efficiency cores (CPUs 12-19), an i9-13900H's shape: each core counts once, 6 + 8 / 2 =
    /// 10. And 2 performance cores of two threads and 8 efficiency cores give 2 + 4 = 6.
    #[test]
    fn default_cpus_of_hybrid_shapes_counts_each_core_once() {
        let cores = (0..20)
            .map(|c| if c < 12 { c / 2 * 4 } else { 24 + c })
            .collect();
        let hybrid = HostCores::of_sysfs("0-19", Some("12-19"), topology(cores));
        let want = HostCores {
            performance: 6,
            efficiency: 8,
        };
        assert_eq!(hybrid, Some(want));
        assert_eq!(cpus_for(20, hybrid, false).cpus(), 10);
        let cores = (0..12).map(|c| if c < 4 { c / 2 } else { 8 + c }).collect();
        let hybrid = HostCores::of_sysfs("0-11", Some("4-11"), topology(cores));
        assert_eq!(cpus_for(12, hybrid, false).cpus(), 6);
    }

    /// A Core Ultra 9 285H's shape: 6 performance cores (CPUs 0-5), 8 efficiency cores (CPUs 6-13)
    /// and 2 low-power efficiency cores (CPUs 14-15), no SMT. Linux lists the last apart from the
    /// others, and they are efficiency cores all the same: 6 + 10 / 2 = 11.
    #[test]
    fn low_power_cores_are_efficiency_ones() {
        let read = |path: &str| {
            let text = match path {
                "/sys/devices/system/cpu/online" => "0-15",
                "/sys/devices/cpu_core/cpus" => "0-5",
                "/sys/devices/cpu_atom/cpus" => "6-13",
                "/sys/devices/cpu_lowpower/cpus" => "14-15",
                _ if path.ends_with("/physical_package_id") => "0",
                _ => {
                    let cpu = path.strip_prefix("/sys/devices/system/cpu/cpu")?;
                    cpu.strip_suffix("/topology/core_id")?
                }
            };
            Some(format!("{text}\n"))
        };
        let hybrid = HostCores::of_files(read);
        let want = HostCores {
            performance: 6,
            efficiency: 10,
        };
        assert_eq!(hybrid, Some(want));
        assert_eq!(cpus_for(16, hybrid, false).cpus(), 11);
    }

    /// A CPU of one kind has no cpu_atom list, or an empty one, and gets a vCPU for each core: 4 and
    /// 6 cores without SMT all of them, an 8-core SMT one (CPUs n and n + 8 one core) 8 where this
    /// process may run on fewer than all its threads, and one of 16 cores 8 too. A process that may
    /// run on fewer CPUs than there are cores counts those. Cores that all are efficiency ones are of
    /// one kind.
    #[test]
    fn default_cpus_of_one_kind_of_core_is_one_for_each_up_to_8() {
        let read = |online, atom, cores| HostCores::of_sysfs(online, atom, topology(cores));
        let one_kind = |performance| {
            Some(HostCores {
                performance,
                efficiency: 0,
            })
        };
        let four = read("0-3\n", None, (0..4).collect());
        assert_eq!(four, one_kind(4));
        assert_eq!(cpus_for(4, four, false).cpus(), 4);
        assert_eq!(cpus_for(3, four, false).cpus(), 3);
        let six = read("0-5", Some("\n"), (0..6).collect());
        assert_eq!(cpus_for(6, six, false).cpus(), 6);
        let smt = read("0-15", None, (0..16).map(|c| c % 8).collect());
        assert_eq!(smt, one_kind(8));
        assert_eq!(cpus_for(8, smt, false).cpus(), 8);
        assert_eq!(cpus_for(12, smt, false).cpus(), 8);
        let sixteen = read("0-31", None, (0..32).map(|c| c % 16).collect());
        assert_eq!(cpus_for(16, sixteen, false).cpus(), 8);
        let small = read("0-3", Some("0-3"), (0..4).collect());
        assert_eq!(cpus_for(4, small, false).cpus(), 4);
        assert_eq!(cpus_for(1, one_kind(1), false).cpus(), 2);
    }

    /// A CPU whose cores are of one kind and run two threads each gives a vCPU for each thread of at
    /// most 8 cores, where this process may run on them all: 12 of 6 cores, 16 of 8 and of 16. A
    /// hybrid CPU's count stays the one of its cores, whatever its performance cores run, and so does
    /// a Windows host's.
    #[test]
    fn default_cpus_of_cores_of_two_threads_is_one_for_each_thread() {
        let cores = |performance, efficiency| {
            Some(HostCores {
                performance,
                efficiency,
            })
        };
        let of = |logical, cores| {
            let l = cpus_for(logical, cores, false);
            (l.cores, l.threads)
        };
        let counts = [1, 2, 4, 6, 8, 12, 16].map(|n| (n, of(2 * n, cores(n, 0))));
        let want = [
            (1, (1, 2)),
            (2, (2, 2)),
            (4, (4, 2)),
            (6, (6, 2)),
            (8, (8, 2)),
            (12, (8, 2)),
            (16, (8, 2)),
        ];
        assert_eq!(counts, want);
        let windows = cpus_for(16, cores(8, 0), true);
        assert_eq!((windows.cores, windows.threads), (8, 1));
        assert_eq!(of(8, cores(0, 4)), (4, 2));
        assert_eq!(of(20, cores(6, 8)), (10, 1));
        assert_eq!(of(12, cores(8, 0)), (8, 1));
    }

    /// A VM's vCPUs are laid out as cores of two threads only where they are more than the cores of
    /// a host that runs two on each and gives this process all of them, and an even count; and as
    /// a core each everywhere else, a count no more than the host's cores among them.
    #[test]
    fn vcpus_past_the_cores_of_an_smt_host_are_two_threads_of_a_core() {
        let of = |cpus, logical, performance, efficiency| {
            let cores = HostCores {
                performance,
                efficiency,
            };
            let l = cpu_layout(cpus, None, logical, Some(cores));
            (l.cores, l.threads)
        };
        assert_eq!(of(16, 16, 8, 0), (8, 2));
        assert_eq!(of(12, 12, 6, 0), (6, 2));
        assert_eq!(of(16, 24, 12, 0), (8, 2));
        assert_eq!(of(10, 16, 8, 0), (5, 2));
        for (cpus, logical, performance, efficiency) in [
            (8, 16, 8, 0),
            (2, 16, 8, 0),
            (11, 16, 8, 0),
            (16, 32, 16, 0),
            (12, 12, 8, 0),
            (8, 8, 8, 0),
            (20, 20, 6, 8),
        ] {
            let got = of(cpus, logical, performance, efficiency);
            assert_eq!(got, (cpus, 1), "{cpus} on {logical}");
        }
        let unknown = cpu_layout(16, None, 16, None);
        assert_eq!((unknown.cores, unknown.threads), (16, 1));
    }

    fn one_kind_of(performance: u32) -> HostCores {
        HostCores {
            performance,
            efficiency: 0,
        }
    }

    fn laid(cores: u32, threads: u32) -> CpuLayout {
        CpuLayout { cores, threads }
    }

    /// The threads a VM's settings name are its cores' on every host, those of one thread a core
    /// and of two kinds of cores among them; but an odd count, which a host with fewer CPUs than
    /// the VM asks for can give it, is a core each.
    #[test]
    fn the_threads_that_settings_name_are_the_cores_on_every_host() {
        let hybrid = HostCores {
            performance: 6,
            efficiency: 8,
        };
        for (logical, cores) in [
            (16, Some(one_kind_of(8))),
            (8, Some(one_kind_of(8))),
            (20, Some(hybrid)),
            (16, None),
        ] {
            assert_eq!(cpu_layout(8, Some(1), logical, cores), laid(8, 1));
            assert_eq!(cpu_layout(16, Some(1), logical, cores), laid(16, 1));
            assert_eq!(cpu_layout(8, Some(2), logical, cores), laid(4, 2));
            assert_eq!(cpu_layout(16, Some(2), logical, cores), laid(8, 2));
            assert_eq!(cpu_layout(7, Some(2), logical, cores), laid(7, 1));
        }
    }

    /// A new VM that names neither its vCPUs nor their threads gets its default on every host, and
    /// names the threads only where the count would be laid out in another way: 8 cores of two
    /// threads on a host of 16. An arm64 VM's cores have one each, and one that names the threads
    /// alone has the default's cores.
    #[test]
    fn a_new_vm_gets_the_default_s_layout() {
        use Profile::{Q35X86_64 as X86, VmappleArm64 as Arm};
        on_a_host_of(one_kind_of(8), 16, 65536);
        assert_eq!(cpus_of(X86, None, None), (16, None));
        assert_eq!(cpus_of(X86, None, Some(1)), (8, Some(1)));
        assert_eq!(cpus_of(X86, Some(12), None), (12, None));
        assert_eq!(cpus_of(Arm, None, None), (8, None));
        assert_eq!(default_layout(Arm), laid(8, 1));
        assert_eq!(asked_of(X86, laid(8, 2)).unwrap(), (16, None));
        assert_eq!(asked_of(X86, laid(4, 2)).unwrap(), (8, Some(2)));
        assert_eq!(asked_of(X86, laid(8, 1)).unwrap(), (8, Some(1)));
        assert_eq!(asked_of(Arm, laid(8, 1)).unwrap(), (8, None));
        on_a_host_of(one_kind_of(16), 32, 65536);
        assert_eq!(cpus_of(X86, None, None), (16, Some(2)));
        assert_eq!(asked_of(X86, laid(8, 2)).unwrap(), (16, Some(2)));
        on_a_host_of(one_kind_of(8), 8, 65536);
        assert_eq!(cpus_of(X86, None, None), (8, None));
        assert_eq!(cpus_of(X86, None, Some(2)), (16, Some(2)));
        assert_eq!(asked_of(X86, laid(8, 1)).unwrap(), (8, None));
    }

    /// On a host with two kinds of cores a new arm64 VM, which is emulated there, gets as many vCPUs
    /// as there are performance cores, but 6 where those are fewer, and never more than an x86-64 VM,
    /// whose count stays the performance cores and half the others; nor more than this process may
    /// run on. A count someone names is kept. With cores of one kind, or unknown, it has a vCPU for
    /// each core of an x86-64 VM's.
    #[test]
    fn a_new_emulated_vm_gets_the_performance_cores() {
        use Profile::{Q35X86_64 as X86, VmappleArm64 as Arm};
        // Performance and efficiency cores, the CPUs to run on, an x86-64 VM's vCPUs, an arm64's.
        for (performance, efficiency, logical, x86, arm) in [
            (6, 8, 20, 10, 6),
            (8, 16, 24, 16, 8),
            (2, 8, 12, 6, 6),
            (4, 8, 16, 8, 6),
            (6, 10, 16, 11, 6),
            (2, 4, 8, 4, 4),
            (1, 4, 5, 3, 3),
            (18, 8, 26, 16, 16),
            (8, 16, 4, 4, 4),
            (0, 8, 8, 8, 8),
            (6, 0, 6, 6, 6),
        ] {
            let cores = HostCores {
                performance,
                efficiency,
            };
            on_a_host_of(cores, logical, 65536);
            let got = (cpus_of(X86, None, None), cpus_of(Arm, None, None));
            assert_eq!(got, ((x86, None), (arm, None)), "{cores:?} on {logical}");
            assert_eq!(cpus_of(Arm, Some(10), None), (10, None));
            let said = cores_help(Arm);
            assert!(said.ends_with(&format!("we recommend {arm}.")), "{said}");
        }
        assert_eq!(emulated_cores_for(16, Some(one_kind_of(8))), 8);
        assert_eq!(emulated_cores_for(16, None), 8);
        assert_eq!(emulated_cores_for(8, None), 4);
    }

    /// A form's layout changes a VM's settings only where it is another than the one they give it:
    /// its threads twice as many keep the cores and double the vCPUs, and back. They are named
    /// where they were changed, or where the new count alone would be laid out in another way.
    #[test]
    fn a_new_layout_keeps_what_was_not_changed() {
        on_a_host_of(one_kind_of(8), 16, 65536);
        let after = |cpus, threads, new| {
            let mut c = crate::vm::tests::x86_64_config();
            (c.cpus, c.threads_per_core) = (cpus, threads);
            lay_out(&mut c, new).unwrap();
            assert_eq!(layout_of(&c), new);
            (c.cpus, c.threads_per_core)
        };
        assert_eq!(after(8, None, laid(8, 1)), (8, None));
        assert_eq!(after(16, None, laid(8, 2)), (16, None));
        assert_eq!(after(8, None, laid(8, 2)), (16, Some(2)));
        assert_eq!(after(16, Some(2), laid(8, 1)), (8, Some(1)));
        assert_eq!(after(8, None, laid(6, 1)), (6, None));
        assert_eq!(after(16, None, laid(6, 2)), (12, None));
        assert_eq!(after(16, None, laid(4, 2)), (8, Some(2)));
        assert_eq!(after(8, None, laid(12, 1)), (12, Some(1)));
    }

    /// What a form says of the threads: which to pick on this host and why, the CPUs that macOS
    /// then has, and where the host has fewer.
    #[test]
    fn a_form_says_what_a_core_s_threads_come_to() {
        let hybrid = HostCores {
            performance: 6,
            efficiency: 8,
        };
        let windows = threads_help_for(16, Some(one_kind_of(8)), true);
        assert!(windows.ends_with("busy: we recommend 1."), "{windows}");
        for (logical, cores, said) in [
            (
                16,
                Some(one_kind_of(8)),
                "This host's cores run two threads each: we recommend 2.",
            ),
            (
                8,
                Some(one_kind_of(8)),
                "This host's cores have one thread each to give: we recommend 1.",
            ),
            (
                20,
                Some(hybrid),
                "This host has two kinds of cores, on which 2 is untested: we recommend 1.",
            ),
            (8, None, "We recommend 1 on this host."),
        ] {
            let help = threads_help_for(logical, cores, false);
            assert!(help.ends_with(said), "{help}");
        }
        on_a_host_of(one_kind_of(8), 8, 65536);
        assert_eq!(cpus_said(laid(8, 2)), "16 CPUs in macOS");
        assert_eq!(cpus_said(laid(1, 1)), "1 CPU in macOS");
        assert_eq!(cpus_short(laid(4, 2)), None);
        let short = "This host has 8 threads: macOS gets 8 CPUs.";
        assert_eq!(cpus_short(laid(8, 2)).as_deref(), Some(short));
    }

    /// The forms name cores as cores and threads as threads: 8 cores of 16 threads are not 16. More
    /// than the cores is noted, where the threads would let a VM have them.
    #[test]
    fn a_form_names_the_host_s_cores_and_not_its_threads_as_cores() {
        let cores = |performance, efficiency| HostCores {
            performance,
            efficiency,
        };
        for (logical, cores, said, over) in [
            (
                16,
                cores(8, 0),
                "This host has 8 cores (16 threads): we recommend 8.",
                Some(8),
            ),
            (
                20,
                cores(6, 8),
                "This host has 14 cores, 6 performance and 8 efficiency (20 threads): we \
                 recommend 10.",
                Some(14),
            ),
            (
                24,
                cores(8, 16),
                "This host has 24 cores, 8 performance and 16 efficiency: we recommend 16.",
                None,
            ),
            // The same one, of which a container has 4 CPUs.
            (
                4,
                cores(8, 16),
                "This host has 24 cores, 8 performance and 16 efficiency, and reims-ctl may use 4 \
                 of its threads: we recommend 4.",
                None,
            ),
            // A Mac of 12 and 4.
            (
                16,
                cores(16, 0),
                "This host has 16 cores: we recommend 8.",
                None,
            ),
        ] {
            let count = cpus_for(logical, Some(cores), false).cores;
            assert_eq!(cores_help_for(count, logical, Some(cores)), said);
            assert_eq!(cores_over_for(logical, cores).map(|o| o.0), over, "{said}");
        }
        assert_eq!(
            cores_help_for(cpus_for(8, None, false).cores, 8, None),
            "This host runs 8 threads: we recommend 4."
        );
        on_a_host_of(cores(6, 8), 20, 65536);
        let units = |on: HostCores| {
            on_a_host_of(on, 64, 65536);
            [Profile::Q35X86_64, Profile::VmappleArm64].map(cores_unit)
        };
        assert_eq!(units(cores(24, 0)), ["up to 24", "up to 16"]);
        assert_eq!(units(cores(6, 8)), ["up to 14", "up to 14"]);
        on_a_host_of(cores(6, 8), 20, 65536);
        let said = cores_help(Profile::Q35X86_64);
        assert!(said.ends_with("we recommend 10."), "{said}");
    }

    /// What a new VM gets is never too much, whatever the computer has. More than that is where it
    /// leaves under 16 GiB, 17 beside a VM that QEMU emulates and 20 beside one of Rootstock's.
    #[test]
    fn a_vms_memory_leaves_the_computer_enough_or_a_note_says_what() {
        let gib = |n: u64| n << 10;
        for n in 4..=512 {
            let host = gib(n) - 700;
            for (own, beside) in [(0, 0), (0, 1024), (4096, 4096)] {
                let new = default_memory_of(host, own);
                assert_eq!(memory_left_of(new, new, host, beside), None);
            }
        }
        // The computer's memory as its system counts it, the VM's, and what is said to be left.
        for (host, vm, left) in [
            (gib(8), 4, None),
            (gib(8), 6, Some(2)),
            (gib(16), 8, None),
            (gib(16), 10, Some(6)),
            (gib(16), 16, Some(0)),
            (gib(16), 32, Some(0)),
            // Linux on 32 GB, some of which the firmware keeps: a user's VM of 16 GB made it swap.
            (31_950, 15, None),
            (31_950, 16, Some(15)),
            // A Mac's 32 GB are all counted.
            (gib(32), 16, None),
            (gib(32), 18, Some(14)),
            (gib(64), 48, None),
            (gib(64), 50, Some(14)),
            (gib(128), 96, None),
            (gib(128), 120, Some(8)),
        ] {
            let new = default_memory_of(host, 0);
            let said = memory_left_of(gib(vm), new, host, 0).map(|m| m / 1024);
            assert_eq!(said, left, "{vm} GB of {host} MiB");
        }
        let beside = |vm| memory_left_of(gib(vm), gib(16), gib(64), 1024);
        assert_eq!(beside(48), Some(gib(16)));
        assert_eq!(beside(47), None);
        // With an accelerator that takes 4 GiB, the VM gets half of the rest.
        let own = [8, 16, 32, 64].map(|n| default_memory_of(gib(n), 4096) >> 10);
        assert_eq!(own, [4, 6, 14, 16]);
    }

    /// The line a create, a `set` and a start say, and the form's few words.
    #[test]
    fn memory_that_leaves_too_little_is_told_in_a_line() {
        let eight = HostCores {
            performance: 8,
            efficiency: 0,
        };
        on_a_host_of(eight, 16, 31_950);
        let told = |gb: u64| memory_note(gb << 10, Profile::Q35X86_64);
        assert_eq!(told(15), None);
        assert_eq!(
            told(16).as_deref(),
            Some(
                "16 GB for this VM leaves 15 GB for everything else on this computer. If it gets \
                 slow, give the VM less."
            )
        );
        assert!(told(32).is_some_and(|n| n.starts_with("32 GB for this VM leaves nothing for ")));
        assert_eq!(
            memory_short(16 << 10, Profile::Q35X86_64).as_deref(),
            Some("That leaves 15 GB for everything else.")
        );
    }

    /// Cores that are not known give half the logical CPUs, at least 2 and at most 8.
    #[test]
    fn default_cpus_of_unknown_cores_is_half_the_logical_cpus() {
        let counts = [2, 4, 6, 12, 16, 32].map(|logical| cpus_for(logical, None, false).cpus());
        assert_eq!(counts, [2, 2, 3, 6, 8, 8]);
    }

    /// Windows' records of a CPU's cores: six of one class are six cores, whatever each record's
    /// size, and of two or three classes the highest's are the performance ones; no record, a
    /// record cut short and one of no size are none.
    #[test]
    fn windows_records_count_the_cores_of_each_class() {
        let record = |class: u8, size: u32| {
            let mut record = vec![0u8; size as usize];
            record[4..8].copy_from_slice(&size.to_ne_bytes());
            record[9] = class;
            record
        };
        let six: Vec<u8> = (0..6).flat_map(|n| record(0, 48 + 16 * (n % 2))).collect();
        let cores = HostCores::of_records(&six);
        assert_eq!(cores.map(|c| (c.performance, c.efficiency)), Some((6, 0)));
        assert_eq!(cpus_for(6, cores, false).cpus(), 6);
        let of = |classes: &[(u8, u32)]| {
            let each = classes.iter().flat_map(|&(c, n)| (0..n).map(move |_| c));
            let records: Vec<u8> = each.flat_map(|class| record(class, 48)).collect();
            HostCores::of_records(&records).map(|c| (c.performance, c.efficiency))
        };
        assert_eq!(of(&[(1, 6), (0, 8)]), Some((6, 8)));
        assert_eq!(of(&[(0, 8), (2, 6), (1, 2)]), Some((6, 10)));
        assert_eq!(HostCores::of_records(&[]), None);
        assert_eq!(HostCores::of_records(&six[..six.len() - 1]), None);
        assert_eq!(HostCores::of_records(&[0; 48]), None);
    }

    /// A VM asking for more vCPUs than the host's process may run on gets the host's count, and
    /// the start, `show` and the command's comment say so; one asking for as many or fewer gets
    /// what it asks for, and none of them says more.
    #[test]
    fn a_vm_gets_its_vcpus_up_to_the_hosts_cpus() {
        on_a_host_of(one_kind_of(8), 16, 65536);
        let line = |cpus, present| {
            let c = VmConfig {
                cpus,
                ..crate::vm::tests::x86_64_config()
            };
            cpus_line(&c, present)
        };
        assert_eq!(vm_cpus(16, 8), 8);
        assert_eq!(
            cpus_note(16, 8).as_deref(),
            Some("asks for 16 vCPUs; this host gives reims-ctl 8 threads, so it gets 8")
        );
        assert_eq!(
            cpus_comment(16, 8),
            "\nThe VM asks for 16 vCPUs; this host gives reims-ctl 8 threads, so it gets 8."
        );
        assert_eq!(
            line(16, 8),
            "16 (this host gives reims-ctl 8 threads: the VM gets 8)"
        );
        for asked in [8, 4] {
            assert_eq!(vm_cpus(asked, 8), asked);
            assert_eq!(cpus_note(asked, 8), None);
            assert_eq!(cpus_comment(asked, 8), "");
            assert_eq!(line(asked, 8), asked.to_string());
        }
        assert_eq!(line(16, 16), "16 (8 cores, 2 threads each)");
    }

    /// Where what runs a VM takes fewer vCPUs than the host has threads, a start, `show` and a form
    /// say how many, and that it is not the host's count that bounds them.
    #[test]
    fn a_vm_that_takes_fewer_vcpus_than_the_threads_is_told() {
        let threads = Threads {
            present: 12,
            most: Some(8),
        };
        let mut c = crate::vm::tests::x86_64_config();
        (c.cpus, c.profile) = (12, Profile::VmappleArm64);
        assert_eq!(vm_cpus(12, threads), 8);
        assert_eq!(
            cpus_note(12, threads).as_deref(),
            Some(
                "asks for 12 vCPUs; on Windows an arm64 VM takes at most 8 for now where the host \
                 has 12 threads, so it gets 8"
            )
        );
        assert_eq!(
            cpus_line(&c, threads),
            "12 (on Windows an arm64 VM takes at most 8 for now where the host has 12 threads: the \
             VM gets 8)"
        );
        assert_eq!(cpus_note(8, threads), None);
        let over = |threads, cores| cores_over_of(threads, Some(one_kind_of(cores))).unwrap();
        let said = "On Windows an arm64 VM gets at most 8 for now.";
        let shares = "That is more than this host's 6 cores, which the VM's CPUs then share.";
        assert_eq!(over(threads, 6), (6, format!("{shares} {said}")));
        assert_eq!(over(threads, 12), (8, said.into()));
        assert_eq!(over(12.into(), 6), (6, shares.into()));
    }

    /// The default count's floor of 2 is above a host of one CPU, which gives its VM one.
    #[test]
    fn a_default_vm_on_a_host_of_one_cpu_gets_one() {
        assert_eq!(vm_cpus(cpus_for(1, None, false).cpus(), 1), 1);
        assert_eq!(
            cpus_note(cpus_for(1, None, false).cpus(), 1).as_deref(),
            Some("asks for 2 vCPUs; this host gives reims-ctl 1 thread, so it gets 1")
        );
    }

    /// A topology that cannot be read takes today's rule: a CPU whose files are missing, a core
    /// id that is not a number, a list that does not parse, an efficiency list naming a CPU that
    /// is not online, and one core listed as both kinds.
    #[test]
    fn default_cpus_of_an_unreadable_topology_is_todays_rule() {
        let msi = || {
            (0..24)
                .map(|c| if c < 8 { c * 4 } else { 32 + c })
                .collect::<Vec<u32>>()
        };
        let short = HostCores::of_sysfs("0-23", Some("8-23"), topology(msi()[..20].to_vec()));
        assert_eq!(short, None);
        let garbled = HostCores::of_sysfs("0-23", Some("8-23"), |cpu| {
            Some((
                "0".into(),
                if cpu == 3 {
                    "x".into()
                } else {
                    cpu.to_string()
                },
            ))
        });
        assert_eq!(garbled, None);
        assert_eq!(
            HostCores::of_sysfs("0-a", Some("8-23"), topology(msi())),
            None
        );
        assert_eq!(
            HostCores::of_sysfs("23-0", Some("8-23"), topology(msi())),
            None
        );
        assert_eq!(
            HostCores::of_sysfs("0-23", Some("8-31"), topology(msi())),
            None
        );
        let shared = (0..24).map(|c| c % 8).collect();
        assert_eq!(
            HostCores::of_sysfs("0-23", Some("8-23"), topology(shared)),
            None
        );
        assert_eq!(cpus_for(24, None, false).cpus(), 8);
    }

    /// The hybrid count's bounds: at least 2 (1 + 1 / 2 = 1), at most 16 (16 + 16 / 2 = 24).
    #[test]
    fn default_cpus_of_hybrid_cores_is_between_2_and_16() {
        let small = HostCores {
            performance: 1,
            efficiency: 1,
        };
        assert_eq!(cpus_for(2, Some(small), false).cpus(), 2);
        let large = HostCores {
            performance: 16,
            efficiency: 16,
        };
        assert_eq!(cpus_for(48, Some(large), false).cpus(), 16);
    }

    /// A sysfs CPU list: ranges and single CPUs, comma-separated, with the file's newline.
    #[test]
    fn cpu_list_reads_ranges_and_single_cpus() {
        assert_eq!(cpu_list("0-2,5,8-9\n"), Some(vec![0, 1, 2, 5, 8, 9]));
        assert_eq!(cpu_list(""), Some(vec![]));
        assert_eq!(cpu_list("1-x"), None);
    }

    /// The macOS `--macos` asks for is known before its download by its number, its release, its
    /// name in any form reims-util takes or `latest`, the newest of reims-util's list; a build is
    /// not, nor a name where the list can't be read. A create refuses macOS below 11, and macOS
    /// 13 and later on a CPU without AVX2 (crate::host::without_avx2), before its download by it.
    #[test]
    fn the_asked_macos_is_known_before_its_download_but_a_build_s() {
        let v = |name: &str, slug: &str| reims_util::Version {
            name: name.into(),
            slug: slug.into(),
        };
        let list = || -> Result<Vec<reims_util::Version>> {
            Ok(vec![
                v("macOS Tahoe 26", "tahoe"),
                v("macOS Sequoia 15", "sequoia"),
                v("macOS Big Sur 11", "big-sur"),
                v("macOS High Sierra 10.13", "high-sierra"),
            ])
        };
        let asked = |a: &str| asked_version(a, &list);
        assert_eq!(asked("26").as_deref(), Some("26"));
        assert_eq!(asked("26.6.2").as_deref(), Some("26.6.2"));
        assert_eq!(asked("15.7.4").as_deref(), Some("15.7.4"));
        assert_eq!(asked("macOS 10.15").as_deref(), Some("10.15"));
        assert_eq!(asked("tahoe").as_deref(), Some("26"));
        assert_eq!(asked("Sequoia").as_deref(), Some("15"));
        for name in ["big-sur", "Big Sur", "bigsur", "macOS Big Sur"] {
            assert_eq!(asked(name).as_deref(), Some("11"), "{name}");
        }
        for name in [
            "high-sierra",
            "High Sierra",
            "HIGHSIERRA",
            "macOS High Sierra",
        ] {
            assert_eq!(asked(name).as_deref(), Some("10.13"), "{name}");
        }
        assert_eq!(asked("latest").as_deref(), Some("26"));
        assert_eq!(asked("25G83"), None);
        assert_eq!(asked("cheetah"), None);
        assert_eq!(asked_version("tahoe", &|| bail!("no reims-util")), None);
    }

    /// A create refuses macOS below 11, which reims-ctl does not download, before any download
    /// where `--macos` names it, by number, release or a name reims-util's whole list gives
    /// one, and after the download where only that names it (a build): reims-util downloads
    /// nothing in the first case, and no VM is made in either.
    #[test]
    fn a_create_refuses_to_download_macos_below_11() {
        use crate::host::{Arch, Os};
        let env = crate::testenv::Env::new("create-below-11");
        let downloaded = env.root.join("downloaded");
        let list = r#"{"event":"done","result":[{"name":"macOS Tahoe 26","slug":"tahoe"},{"name":"macOS Big Sur 11","slug":"big-sur"},{"name":"macOS Catalina 10.15","slug":"catalina"},{"name":"macOS High Sierra 10.13","slug":"high-sierra"}]}"#;
        // A build's offline installer, which turns out to be macOS 10.15.7's.
        let done =
            r#"{"event":"done","result":{"installer":{"version":"10.15.7"},"image":"/x.img"}}"#;
        let script = format!(
            "#!/bin/sh\nif [ \"$2 $3\" = 'online-installer list' ]; then echo '{list}'; exit; fi\n\
             touch {}\necho '{done}'\n",
            crate::testenv::sh(&downloaded)
        );
        let util = crate::testenv::program(&env.root.join("reims-util"), &script);
        env.set("REIMS_CTL_UTIL", &util);
        let dir = env.root.join("vms/t");
        let host = Host {
            os: Os::Linux,
            arch: Arch::X86_64,
        };
        let refused = |version: &str, offline: bool| {
            let spec = Spec {
                dir: Some(dir.clone()),
                profile: Some(Profile::Q35X86_64),
                disk: Some(DiskSource::New { size_mib: 1024 }),
                macos: Some(Download {
                    version: version.into(),
                    offline,
                }),
                ..Spec::new("t")
            };
            let e = format!("{:#}", create(spec, host, &mut |_| {}).unwrap_err());
            assert!(!dir.exists(), "{version}: {e}");
            assert!(Registry::load().unwrap().find("t").is_none(), "{version}");
            e
        };
        let not = |v: &str| format!("reims-ctl downloads macOS 11 and later, not macOS {v}");
        for (asked, v) in [
            ("10.15", "10.15"),
            ("10.15.7", "10.15.7"),
            ("10", "10"),
            ("catalina", "10.15"),
            ("High Sierra", "10.13"),
            ("macOS High Sierra", "10.13"),
        ] {
            assert_eq!(refused(asked, false), not(v), "{asked}");
            assert_eq!(refused(asked, true), not(v), "{asked} offline");
            assert!(!downloaded.exists(), "{asked}: reims-util downloaded");
        }
        // A build is downloaded first, and refused once its download names macOS 10.15.7.
        assert_eq!(refused("19H15", true), not("10.15.7"));
        assert!(downloaded.exists());
    }

    thread_local! {
        /// The file systems a test gives directories ([`on_file_system`]).
        static FILE_SYSTEMS: std::cell::RefCell<Vec<(PathBuf, String)>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }

    /// The file system the test running on this thread gave `dir`, or a directory above it.
    pub(super) fn given_file_system(dir: &Path) -> Option<String> {
        FILE_SYSTEMS.with(|g| {
            (g.borrow().iter())
                .find(|(d, _)| dir.starts_with(d))
                .map(|(_, fs)| fs.clone())
        })
    }

    /// Has each directory of `dirs`, and every one below it, on the file system the host names
    /// as given, for [`file_system`], until the guard returned drops.
    pub(crate) fn on_file_system(dirs: &[(&Path, &str)]) -> GivenFileSystems {
        let given = dirs.iter().map(|(d, fs)| (d.to_path_buf(), fs.to_string()));
        FILE_SYSTEMS.with(|g| *g.borrow_mut() = given.collect());
        GivenFileSystems
    }

    /// Ends what [`on_file_system`] gave as it drops.
    pub(crate) struct GivenFileSystems;

    impl Drop for GivenFileSystems {
        fn drop(&mut self) {
            FILE_SYSTEMS.with(|g| g.borrow_mut().clear());
        }
    }

    /// A FAT file system, as each host names one, holds no file of 4 GiB or more, and says so
    /// with what the file is and what to do; exFAT, and every other file system, holds any.
    #[test]
    fn only_fat_holds_no_file_of_4_gib() {
        let dir = Path::new("/media/u/STICK/vms/t");
        let what = "the VM's disk grows to 128 GB";
        for fs in ["vfat", "msdos", "fat", "FAT", "FAT32"] {
            assert_eq!(too_large(fs, dir, FAT_LARGEST, what, PUT_ELSEWHERE), None);
            assert_eq!(
                too_large(fs, dir, FAT_LARGEST + 1, what, PUT_ELSEWHERE),
                Some(format!(
                    "{} is on a FAT file system ({fs}), which holds no file of 4 GB or more, and \
                     the VM's disk grows to 128 GB: put the VM on another file system (--dir)",
                    paths::tilde(dir)
                ))
            );
        }
        for fs in [
            "exfat", "exFAT", "ntfs", "NTFS", "fuseblk", "apfs", "btrfs", "ext4",
        ] {
            assert_eq!(
                too_large(fs, dir, u64::MAX, what, PUT_ELSEWHERE),
                None,
                "{fs}"
            );
        }
        assert_eq!(gib(4 << 30), "4 GB");
        assert_eq!(gib(9 << 29), "4.5 GB");
    }

    /// Stopped, as by Ctrl-C, the conversion of a DMG installer leaves none of the gigabytes it
    /// wrote in the VM's directory.
    #[cfg(unix)]
    #[test]
    fn a_stopped_conversion_of_a_dmg_leaves_nothing() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let env = crate::testenv::Env::new("installer-stopped");
        let bin = env.root.join("bin");
        std::fs::create_dir_all(&bin).unwrap();
        // Writes a part of the image, `convert -p -f dmg -O raw SRC DST`'s last argument, and is
        // then at it for a while.
        let script = "#!/bin/sh\ncase \"$1\" in\ninfo) echo '{\"virtual-size\": 4096}' ;;\n\
                      *) echo part > \"$8\"; exec sleep 5 ;;\nesac\n";
        crate::testenv::program(&bin.join("qemu-img"), script);
        env.set("REIMS_CTL_QEMU", bin.join("qemu-system-x86_64"));
        let dmg = env.root.join("Install.dmg");
        let mut udif = vec![0u8; 4096];
        udif[4096 - 512..4096 - 508].copy_from_slice(b"koly");
        std::fs::write(&dmg, &udif).unwrap();
        let dir = env.root.join("vms/t");
        std::fs::create_dir_all(&dir).unwrap();
        let (cancel, part) = (AtomicBool::new(false), dir.join("installer.img.part"));
        let e = std::thread::scope(|s| {
            s.spawn(|| {
                let end = Instant::now() + Duration::from_secs(4);
                while !part.exists() && Instant::now() < end {
                    std::thread::sleep(Duration::from_millis(20));
                }
                cancel.store(true, Ordering::SeqCst);
            });
            installer_media_until(&dmg, &dir, &mut |_| {}, &cancel).unwrap_err()
        });
        assert!(format!("{e:#}").contains("was stopped"), "{e:#}");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
    }

    /// The part of a DMG's conversion that a kill cut off goes a day later, at the VM's next
    /// start; one written just now stays, as another reims-ctl may be writing it.
    #[test]
    fn an_old_part_of_an_installer_goes_and_a_new_one_stays() {
        let env = crate::testenv::Env::new("installer-part");
        let part = installer_part(&env.root);
        tidy_installer_part(&env.root);
        std::fs::write(&part, "x").unwrap();
        tidy_installer_part(&env.root);
        assert!(part.exists());
        let days = Duration::from_secs(2 * 24 * 60 * 60);
        let file = std::fs::File::options().write(true).open(&part).unwrap();
        file.set_modified(std::time::SystemTime::now() - days)
            .unwrap();
        drop(file);
        tidy_installer_part(&env.root);
        assert!(!part.exists());
    }

    /// A DMG installer's raw copy that the VM's directory, on FAT, can't hold is refused before
    /// qemu-img writes it.
    #[cfg(unix)]
    #[test]
    fn a_dmg_s_raw_copy_past_what_fat_holds_is_refused_before_it_is_written() {
        let env = crate::testenv::Env::new("installer-fat");
        let bin = env.root.join("bin");
        std::fs::create_dir_all(&bin).unwrap();
        let wrote = env.root.join("wrote");
        let script = format!(
            "#!/bin/sh\ncase \"$1\" in\ninfo) echo '{{\"virtual-size\": {}}}' ;;\n\
             *) touch {} ;;\nesac\n",
            8u64 << 30,
            crate::testenv::sh(&wrote)
        );
        crate::testenv::program(&bin.join("qemu-img"), &script);
        env.set("REIMS_CTL_QEMU", bin.join("qemu-system-x86_64"));
        let dmg = env.root.join("Install.dmg");
        let mut udif = vec![0u8; 4096];
        udif[4096 - 512..4096 - 508].copy_from_slice(b"koly");
        std::fs::write(&dmg, &udif).unwrap();
        let dir = env.root.join("vms/t");
        std::fs::create_dir_all(&dir).unwrap();
        let _given = on_file_system(&[(&dir, "FAT32")]);
        let e = installer_media(&dmg, &dir, &mut |_| {}).unwrap_err();
        assert_eq!(
            format!("{e:#}"),
            format!(
                "{} is on a FAT file system (FAT32), which holds no file of 4 GB or more, and the \
                 raw copy of Install.dmg is 8 GB: convert it to a raw image on another file \
                 system, which the VM uses in place",
                paths::tilde(&dir)
            )
        );
        assert!(!wrote.exists());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
    }

    /// An x86-64 create refuses a VM's directory on FAT, which holds no file of 4 GiB or more,
    /// for a disk that can grow past that, a new one or a copy of a qcow2 image, and an offline
    /// installer's download into an installers directory on FAT, before anything runs or is
    /// made: reims-util has not run, and the VM's directory is not there. A disk of less fits,
    /// and on exFAT any does.
    #[test]
    fn an_x86_create_refuses_what_fat_can_t_hold_before_anything_runs() {
        use crate::host::{Arch, Os};
        let env = crate::testenv::Env::new("create-fat");
        let ran = env.root.join("ran");
        let script = format!("#!/bin/sh\ntouch {}\nexit 1\n", crate::testenv::sh(&ran));
        let util = crate::testenv::program(&env.root.join("reims-util"), &script);
        env.set("REIMS_CTL_UTIL", &util);
        let (stick, dir) = (env.root.join("stick"), env.root.join("stick/t"));
        let installers = paths::installers_dir();
        let host = Host {
            os: Os::Linux,
            arch: Arch::X86_64,
        };
        let new = |size_mib, offline| Spec {
            dir: Some(dir.clone()),
            profile: Some(Profile::Q35X86_64),
            disk: Some(DiskSource::New { size_mib }),
            macos: Some(Download {
                version: "tahoe".into(),
                offline,
            }),
            ..Spec::new("t")
        };
        let refused = |spec: Spec| {
            let e = format!("{:#}", create(spec, host, &mut |_| {}).unwrap_err());
            assert!(!ran.exists(), "{e}");
            assert!(!dir.exists(), "{e}");
            e
        };
        let fat = |at: &Path, fs: &str, what: &str, then: &str| {
            format!(
                "{} is on a FAT file system ({fs}), which holds no file of 4 GB or more, and \
                 {what}: {then}",
                paths::tilde(at)
            )
        };
        let given = on_file_system(&[(&stick, "vfat")]);
        assert_eq!(
            refused(new(4 << 10, false)),
            fat(&dir, "vfat", "the VM's disk grows to 4 GB", PUT_ELSEWHERE)
        );
        // A copy of a qcow2 image grows to its guest's size.
        let image = env.root.join("big.qcow2");
        let mut header = vec![0u8; 32];
        header[..4].copy_from_slice(b"QFI\xfb");
        header[24..].copy_from_slice(&(8u64 << 30).to_be_bytes());
        std::fs::write(&image, header).unwrap();
        let copy = Spec {
            dir: Some(dir.clone()),
            profile: Some(Profile::Q35X86_64),
            disk: Some(DiskSource::Existing {
                path: image.clone(),
                mode: ImportMode::Copy,
            }),
            ..Spec::new("t")
        };
        assert_eq!(
            refused(copy),
            fat(
                &dir,
                "vfat",
                "the copy of big.qcow2 grows to 8 GB",
                PUT_ELSEWHERE
            )
        );
        // The same image used in place, on FAT.
        std::fs::create_dir_all(&stick).unwrap();
        let held = stick.join("held.qcow2");
        std::fs::copy(&image, &held).unwrap();
        let in_place = Spec {
            dir: Some(dir.clone()),
            profile: Some(Profile::Q35X86_64),
            disk: Some(DiskSource::Existing {
                path: held,
                mode: ImportMode::InPlace,
            }),
            ..Spec::new("t")
        };
        assert_eq!(
            refused(in_place),
            fat(
                &stick,
                "vfat",
                "the disk held.qcow2 grows to 8 GB",
                "move it to another file system"
            )
        );
        // Less than 4 GiB fits: reims-util runs, for the download.
        assert!(create(new((4 << 10) - 1, false), host, &mut |_| {}).is_err());
        assert!(ran.exists());
        std::fs::remove_file(&ran).unwrap();
        drop(given);
        let given = on_file_system(&[(&installers, "msdos")]);
        assert_eq!(
            refused(new(1 << 10, true)),
            fat(
                &installers,
                "msdos",
                "an offline installer is 13 to 20 GB",
                DOWNLOAD_ELSEWHERE
            )
        );
        // An online installer, about 1 GB, is downloaded there.
        assert!(create(new(1 << 10, false), host, &mut |_| {}).is_err());
        assert!(ran.exists());
        std::fs::remove_file(&ran).unwrap();
        drop(given);
        let _given = on_file_system(&[(&stick, "exfat"), (&installers, "exfat")]);
        assert!(create(new(128 << 10, true), host, &mut |_| {}).is_err());
        assert!(ran.exists());
    }

    /// A start refuses a VM whose qcow2 disk is on FAT, used in place or moved there, where it
    /// grows past what FAT holds in a file; one that grows to less goes on to the start's next
    /// check.
    #[test]
    fn a_start_refuses_a_qcow2_disk_on_fat_that_grows_past_it() {
        use crate::host::{Arch, Os};
        let env = crate::testenv::Env::new("start-fat");
        let dir = env.root.join("stick/t");
        std::fs::create_dir_all(&dir).unwrap();
        let qcow2 = |guest: u64| {
            let mut header = vec![0u8; 32];
            header[..4].copy_from_slice(b"QFI\xfb");
            header[24..].copy_from_slice(&guest.to_be_bytes());
            std::fs::write(dir.join("disk.qcow2"), header).unwrap();
        };
        let vm = Vm {
            dir: dir.clone(),
            config: crate::vm::tests::x86_64_config(),
        };
        let host = Host {
            os: Os::Linux,
            arch: Arch::X86_64,
        };
        let _given = on_file_system(&[(&env.root.join("stick"), "msdos")]);
        qcow2(8 << 30);
        let e = format!("{:#}", crate::runtime::preflight(&vm, host).unwrap_err());
        assert_eq!(
            e,
            format!(
                "{} is on a FAT file system (msdos), which holds no file of 4 GB or more, and the \
                 disk disk.qcow2 grows to 8 GB: move it to another file system",
                paths::tilde(&dir)
            )
        );
        qcow2((4 << 30) - (1 << 20));
        let e = format!("{:#}", crate::runtime::preflight(&vm, host).unwrap_err());
        assert!(e.starts_with("the OpenCore image"), "{e}");
    }

    /// A stand-in for QEMU's qemu-img, beside the QEMU it names ([`fake_qemu_img`]).
    #[cfg(unix)]
    struct FakeImg {
        img: PathBuf,
        /// What `info` answers; where it isn't there, `info` fails.
        info: PathBuf,
        /// The bytes `measure` answers a qcow2 copy takes; where it isn't there, `measure` fails.
        measure: PathBuf,
        /// Where it is there, `convert` says 0% and waits a minute.
        hold: PathBuf,
        /// Where it is there, an `info --backing-chain` fails, saying what it holds.
        missing: PathBuf,
        /// Each call's arguments, a line each, added to.
        asked: PathBuf,
    }

    /// Puts a stand-in qemu-img beside the QEMU reims-ctl runs ([`FakeImg`]). Its `convert`
    /// writes a qcow2 image's magic to its last argument, and says 0%, 50% and 100% as
    /// `qemu-img convert -p` does.
    #[cfg(unix)]
    fn fake_qemu_img(env: &crate::testenv::Env) -> FakeImg {
        let bin = env.root.join("bin");
        std::fs::create_dir_all(&bin).unwrap();
        let q = FakeImg {
            img: bin.join("qemu-img"),
            info: env.root.join("info"),
            measure: env.root.join("measure"),
            hold: env.root.join("hold"),
            missing: env.root.join("missing"),
            asked: env.root.join("asked"),
        };
        let script = r#"#!/bin/sh
printf '%s\n' "$@" >> ASKED
case "$1" in
info)
  if [ "$2" = --backing-chain ] && [ -f MISSING ]; then cat MISSING >&2; exit 1; fi
  [ -f INFO ] && cat INFO ;;
measure) [ -f MEASURE ] && printf '{"required": %s}\n' "$(cat MEASURE)" ;;
convert)
  eval "dst=\${$#}"
  printf 'QFI\373' > "$dst"
  printf '    (0.00/100%%)\r'
  [ -f HOLD ] && exec sleep 60
  printf '    (50.00/100%%)\r    (100.00/100%%)\r\n' ;;
*) exit 1 ;;
esac
"#
        .replace("ASKED", &crate::testenv::sh(&q.asked))
        .replace("INFO", &crate::testenv::sh(&q.info))
        .replace("MEASURE", &crate::testenv::sh(&q.measure))
        .replace("HOLD", &crate::testenv::sh(&q.hold))
        .replace("MISSING", &crate::testenv::sh(&q.missing));
        crate::testenv::program(&q.img, &script);
        env.set("REIMS_CTL_QEMU", bin.join("qemu-system-x86_64"));
        q
    }

    /// What `qemu-img info` says of an image of `format` whose guest's disk is 1 GiB.
    #[cfg(unix)]
    fn info(format: &str) -> String {
        format!(r#"{{"format": "{format}", "virtual-size": 1073741824}}"#)
    }

    /// The calls of the stand-in qemu-img since its `asked` was last removed, a line an argument.
    #[cfg(unix)]
    fn asked(q: &FakeImg) -> Vec<String> {
        let asked = std::fs::read_to_string(&q.asked).unwrap_or_default();
        asked.lines().map(str::to_owned).collect()
    }

    /// An OpenCore image to give a create, with the OVMF beside it, so that it runs no
    /// reims-util.
    fn given_opencore(env: &crate::testenv::Env) -> PathBuf {
        use crate::opencore::tests::{image, plist, qcow2};
        let given = env.root.join("given");
        std::fs::create_dir_all(&given).unwrap();
        let oc = given.join("oc.qcow2");
        std::fs::write(&oc, qcow2(&image(plist("").as_bytes()))).unwrap();
        std::fs::write(given.join("OVMF_CODE.fd"), b"code").unwrap();
        std::fs::write(given.join("OVMF_VARS.fd"), b"vars").unwrap();
        oc
    }

    /// What a disk QEMU reads as neither qcow2 nor raw is refused with at a start, then `then`.
    #[cfg(unix)]
    fn foreign(disk: &Path, format: &str, img: &Path, then: &str) -> String {
        format!(
            "{} is a {format} image: a VM's disk is qcow2 or raw, and the guest would see this \
             file's bytes as its disk, not the disk in it, and could overwrite it. Convert it, \
             `{} convert -O qcow2 {} <new>.qcow2`, and {then}",
            paths::tilde(disk),
            crate::qemu::quote(&img.to_string_lossy()),
            crate::qemu::quote(&disk.to_string_lossy())
        )
    }

    /// A Linux host on x86-64.
    fn linux_x86_64() -> Host {
        use crate::host::{Arch, Os};
        Host {
            os: Os::Linux,
            arch: Arch::X86_64,
        }
    }

    /// The spec of an x86-64 VM `name`, in `dir`, of the existing `disk` used by `mode`.
    fn existing(name: &str, dir: &Path, disk: &Path, mode: ImportMode) -> Spec {
        Spec {
            dir: Some(dir.to_path_buf()),
            profile: Some(Profile::Q35X86_64),
            disk: Some(DiskSource::Existing {
                path: disk.to_path_buf(),
                mode,
            }),
            ..Spec::new(name)
        }
    }

    /// A create converts a disk QEMU's probe reads as neither qcow2 nor raw to qcow2 in the VM's
    /// directory, read as the format the probe named, whether it is to be copied or used in
    /// place, and the VM runs on the converted copy: QEMU would give the guest the image's own
    /// bytes as its disk. It says how much the copy takes, then how far it is; used in place, it
    /// says first that the original stays as it is. The original is only read.
    #[cfg(unix)]
    #[test]
    fn a_create_converts_a_disk_qemu_reads_as_neither_qcow2_nor_raw() {
        let env = crate::testenv::Env::new("create-convert");
        let q = fake_qemu_img(&env);
        let disk = env.root.join("old.vdi");
        let bytes = b"<<< Oracle VM VirtualBox Disk Image >>>\n";
        std::fs::write(&disk, bytes).unwrap();
        std::fs::write(&q.info, info("vdi")).unwrap();
        std::fs::write(&q.measure, "3000000").unwrap();
        let oc = given_opencore(&env);
        let path = disk.display().to_string();
        for (name, mode) in [("c", ImportMode::Copy), ("p", ImportMode::InPlace)] {
            let _ = std::fs::remove_file(&q.asked);
            let dir = env.root.join("vms").join(name);
            let spec = Spec {
                opencore: Some(oc.clone()),
                ..existing(name, &dir, &disk, mode)
            };
            let mut said = Vec::new();
            let vm = create(spec, linux_x86_64(), &mut |s| said.push(s.to_string())).unwrap();
            assert_eq!(vm.config.disk, PathBuf::from("disk.qcow2"), "{mode:?}");
            assert_eq!(vm.config.disk_format, ImageFormat::Qcow2, "{mode:?}");
            assert_eq!(std::fs::read(dir.join("disk.qcow2")).unwrap(), b"QFI\xfb");
            assert!(!dir.join("disk.qcow2.part").exists(), "{mode:?}");
            assert_eq!(std::fs::read(&disk).unwrap(), bytes, "{mode:?}");
            let part = dir.join("disk.qcow2.part").display().to_string();
            let (path, part) = (path.as_str(), part.as_str());
            let calls: [&[&str]; 3] = [
                &["info", "--output=json", "-U", path],
                &["measure", "--output=json", "-U", "-O", "qcow2", path],
                &["convert", "-p", "-f", "vdi", "-O", "qcow2", path, part],
            ];
            assert_eq!(asked(&q), calls.concat(), "{mode:?}");
            let mut want = vec![
                "converting old.vdi, a vdi image, to qcow2 in the VM's directory: 3 MB to write",
            ];
            if mode == ImportMode::InPlace {
                want.insert(
                    0,
                    "old.vdi is a vdi image, which no VM runs on in place: it is converted into \
                     the VM's directory, the original stays as it is, and the VM runs on the copy",
                );
            }
            let lines: Vec<&str> = said
                .iter()
                .map(String::as_str)
                .filter(|s| s.contains("old.vdi"))
                .collect();
            let (first, told) = lines.split_at(want.len().min(lines.len()));
            assert_eq!(first, want, "{mode:?}");
            // Each whole percent at most once a second, but for the first and the last.
            let doing = "converting old.vdi to qcow2: ";
            assert_eq!(
                told.first(),
                Some(&"converting old.vdi to qcow2: 0% of 3 MB")
            );
            assert_eq!(
                told.last(),
                Some(&"converting old.vdi to qcow2: 100% of 3 MB")
            );
            assert!(told.iter().all(|l| l.starts_with(doing)), "{told:?}");
        }
    }

    /// A converted disk is written to the host's disk before it is the VM's: where it can't be,
    /// here as its file takes no writer, the conversion fails and leaves nothing.
    #[cfg(unix)]
    #[test]
    fn a_converted_disk_is_synced_before_it_is_the_vms() {
        use reims_restore::sys::syncs::{Holds, Synced, watch};
        let env = crate::testenv::Env::new("create-sync");
        let q = fake_qemu_img(&env);
        let src = env.root.join("old.vdi");
        std::fs::write(&src, b"vdi").unwrap();
        let script = std::fs::read_to_string(&q.img).unwrap();
        let shut = script.replace(
            "*) exit 1 ;;\nesac\n",
            "*) exit 1 ;;\nesac\nchmod 0400 \"$dst\"\n",
        );
        assert_ne!(script, shut);
        let f = Foreign {
            img: q.img.clone(),
            format: "vdi".into(),
            virtual_size: None,
            needed: None,
            over: false,
            snapshots: false,
        };
        let go = std::sync::atomic::AtomicBool::new(false);
        let convert = || convert_disk(&src, &f, &env.root, "disk", &mut |_| {}, &go);
        // Whole on the disk under the name it is written by, before it takes its own.
        let (made, synced) = watch(convert);
        made.unwrap();
        let part = Synced {
            path: std::fs::canonicalize(&env.root)
                .unwrap()
                .join("disk.qcow2.part"),
            holds: Holds::Bytes(std::fs::read(env.root.join("disk.qcow2")).unwrap()),
        };
        assert!(synced.contains(&part), "{synced:?}");
        std::fs::remove_file(env.root.join("disk.qcow2")).unwrap();
        std::fs::remove_file(&q.img).unwrap();
        crate::testenv::program(&q.img, &shut);
        let e = format!("{:#}", convert().unwrap_err());
        assert!(e.starts_with("sync "), "{e}");
        assert!(!env.root.join("disk.qcow2").exists());
        assert!(!env.root.join("disk.qcow2.part").exists());
    }

    /// A create goes on without a conversion where QEMU's probe reads the disk as qcow2 or raw,
    /// and where qemu-img doesn't open it, as its magic reads: here to reims-util, which makes
    /// the OpenCore image after the disk's copy.
    #[cfg(unix)]
    #[test]
    fn a_qcow2_raw_or_unopened_disk_is_not_converted() {
        let env = crate::testenv::Env::new("create-no-convert");
        let q = fake_qemu_img(&env);
        let ran = env.root.join("ran");
        let script = format!("#!/bin/sh\ntouch {}\nexit 1\n", crate::testenv::sh(&ran));
        let util = crate::testenv::program(&env.root.join("reims-util"), &script);
        env.set("REIMS_CTL_UTIL", &util);
        let disk = env.root.join("disk.img");
        std::fs::write(&disk, b"a disk").unwrap();
        let dir = env.root.join("vms/t");
        let path = disk.display().to_string();
        for format in ["qcow2", "raw", "unopened"] {
            if format == "unopened" {
                std::fs::remove_file(&q.info).unwrap();
            } else {
                std::fs::write(&q.info, info(format)).unwrap();
            }
            for mode in [ImportMode::Copy, ImportMode::InPlace] {
                let _ = std::fs::remove_file(&q.asked);
                let spec = existing("t", &dir, &disk, mode);
                let e = create(spec, linux_x86_64(), &mut |_| {}).unwrap_err();
                assert!(ran.exists(), "{format}, {mode:?}: {e:#}");
                std::fs::remove_file(&ran).unwrap();
                assert_eq!(asked(&q), ["info", "--output=json", "-U", path.as_str()]);
            }
        }
    }

    /// A create refuses a disk QEMU's probe reads as neither qcow2 nor raw whose conversion
    /// would not be the same disk, saying why, before anything runs or is made: one encrypted,
    /// whose key reims-ctl doesn't take, one over a backing file that can't be opened, and one
    /// holding snapshots, which it would drop. It refuses one whose qcow2 copy takes more than
    /// the VM's file system has free, as `qemu-img measure` reads it.
    #[cfg(unix)]
    #[test]
    fn a_disk_whose_conversion_would_not_be_the_same_disk_is_refused() {
        let env = crate::testenv::Env::new("create-convert-refused");
        let q = fake_qemu_img(&env);
        let disk = env.root.join("old.vmdk");
        std::fs::write(&disk, b"KDMV").unwrap();
        let dir = env.root.join("vms/t");
        let oc = given_opencore(&env);
        let create_from = |mode| {
            let _ = std::fs::remove_file(&q.asked);
            let spec = Spec {
                opencore: Some(oc.clone()),
                ..existing("t", &dir, &disk, mode)
            };
            let e = format!(
                "{:#}",
                create(spec, linux_x86_64(), &mut |_| {}).unwrap_err()
            );
            assert!(!dir.exists(), "{e}");
            let asked = asked(&q);
            assert!(!asked.iter().any(|a| a == "convert"), "{e}: {asked:?}");
            e
        };
        let what = format!("{} is a vmdk image", paths::tilde(&disk));
        let yourself = format!(
            "`{} convert -O qcow2 {} <new>.qcow2`",
            crate::qemu::quote(&q.img.to_string_lossy()),
            crate::qemu::quote(&disk.to_string_lossy())
        );
        let cases = [
            (
                r#""encrypted": true"#,
                format!(
                    "{what}, encrypted, which reims-ctl doesn't convert: it takes no image's \
                     key. Give a decrypted copy of it"
                ),
            ),
            (
                r#""backing-filename": "base.vmdk""#,
                format!(
                    "{} holds only part of a disk: the rest is in base.vmdk, or in an image under \
                     that, and can't be read (Could not open 'base.vmdk': No such file or \
                     directory). Put it back where it was, then create the VM again",
                    paths::tilde(&disk)
                ),
            ),
            (
                r#""snapshots": [{"id": "1", "name": "a"}, {"id": "2", "name": "b"}]"#,
                format!(
                    "{what} holding 2 snapshots, which reims-ctl doesn't convert: the \
                     conversion keeps the disk as it is now and drops them. To use one state, \
                     convert it yourself, {yourself} (with -l <snapshot> for a snapshot's), and \
                     give the copy"
                ),
            ),
        ];
        std::fs::write(&q.measure, "3000000").unwrap();
        let gone = "qemu-img: Could not open 'base.vmdk': No such file or directory\n";
        std::fs::write(&q.missing, gone).unwrap();
        for (field, want) in cases {
            let said = format!(r#"{{"format": "vmdk", "virtual-size": 1073741824, {field}}}"#);
            std::fs::write(&q.info, said).unwrap();
            for mode in [ImportMode::Copy, ImportMode::InPlace] {
                assert_eq!(create_from(mode), want, "{mode:?}");
            }
        }
        // More than any file system has free.
        std::fs::write(&q.info, info("vmdk")).unwrap();
        std::fs::write(&q.measure, (1u64 << 62).to_string()).unwrap();
        let room = format!(
            "not enough space to convert old.vmdk: its qcow2 copy takes {}, and {} has ",
            reims_util::size(1 << 62),
            paths::tilde(&dir)
        );
        for mode in [ImportMode::Copy, ImportMode::InPlace] {
            let e = create_from(mode);
            assert!(
                e.starts_with(&room) && e.ends_with(" free"),
                "{mode:?}: {e}"
            );
        }
    }

    /// A qcow2 disk to copy over a backing file is copied with the images under it into one disk,
    /// said first, as a copy of its file alone would still need them; it is refused where one of
    /// them can't be opened. Used in place, it is the VM's disk as it is. An encrypted one, which
    /// no VM can open, is refused either way.
    #[cfg(unix)]
    #[test]
    fn a_copied_qcow2_disk_over_a_backing_file_takes_the_images_under_it() {
        let env = crate::testenv::Env::new("create-backing");
        let q = fake_qemu_img(&env);
        let disk = env.root.join("top.qcow2");
        std::fs::write(&disk, b"QFI\xfb").unwrap();
        std::fs::write(&q.measure, "3000000").unwrap();
        let says = |field: &str| {
            let said = format!(r#"{{"format": "qcow2", "virtual-size": 1073741824, {field}}}"#);
            std::fs::write(&q.info, said).unwrap();
        };
        says(r#""backing-filename": "base.qcow2""#);
        let dir = env.root.join("vms/t");
        let spec = Spec {
            opencore: Some(given_opencore(&env)),
            ..existing("t", &dir, &disk, ImportMode::Copy)
        };
        let mut said = Vec::new();
        let vm = create(spec, linux_x86_64(), &mut |s| said.push(s.to_string())).unwrap();
        assert_eq!(vm.config.disk, PathBuf::from("disk.qcow2"));
        let (path, part) = (
            disk.display().to_string(),
            dir.join("disk.qcow2.part").display().to_string(),
        );
        let (path, part) = (path.as_str(), part.as_str());
        let calls: [&[&str]; 4] = [
            &["info", "--output=json", "-U", path],
            &["info", "--backing-chain", "--output=json", "-U", path],
            &["measure", "--output=json", "-U", "-O", "qcow2", path],
            &["convert", "-p", "-f", "qcow2", "-O", "qcow2", path, part],
        ];
        assert_eq!(asked(&q), calls.concat());
        let first = "top.qcow2 holds only part of its disk, and the images under it hold the rest: \
                     copying them all into one disk in the VM's directory: 3 MB to write. The \
                     originals stay as they are, and the VM doesn't need them";
        assert!(said.iter().any(|s| s == first), "{said:?}");

        let disk_of = |mode| foreign_disk(&disk, mode, Profile::Q35X86_64);
        assert!(disk_of(ImportMode::InPlace).unwrap().is_none());
        std::fs::write(&q.missing, "qemu-img: no base.qcow2\n").unwrap();
        let Err(e) = disk_of(ImportMode::Copy) else {
            panic!("a disk whose backing file is missing was taken");
        };
        assert!(
            e.to_string().contains("can't be read (no base.qcow2)"),
            "{e}"
        );
        says(r#""encrypted": true"#);
        for mode in [ImportMode::Copy, ImportMode::InPlace] {
            let Err(e) = disk_of(mode) else {
                panic!("an encrypted qcow2 disk was taken, {mode:?}");
            };
            assert!(e.to_string().contains("Give a decrypted copy"), "{e}");
        }
    }

    /// The one disk made of a disk and the image under it, which it names by a relative path,
    /// reads as the two did once both are gone, and names no image under it.
    #[test]
    fn a_disk_copied_with_the_image_under_it_reads_without_it() {
        let env = crate::testenv::Env::new("create-flatten");
        let Some(img) = crate::testenv::qemu_img_for(&env, "a_disk_copied_with_the_image_under_it")
        else {
            return;
        };
        let old = env.root.join("old");
        std::fs::create_dir_all(&old).unwrap();
        let (raw, base, top) = (
            old.join("raw"),
            old.join("base.qcow2"),
            old.join("top.qcow2"),
        );
        let bytes: Vec<u8> = (0..1u32 << 20).map(|i| (i / 4096 + 1) as u8).collect();
        std::fs::write(&raw, &bytes).unwrap();
        let run = |args: &[&std::ffi::OsStr]| crate::testenv::run_qemu_img(&img, args);
        run(&[
            "convert".as_ref(),
            "-O".as_ref(),
            "qcow2".as_ref(),
            raw.as_ref(),
            base.as_ref(),
        ]);
        let over = [
            "create",
            "-q",
            "-f",
            "qcow2",
            "-F",
            "qcow2",
            "-b",
            "base.qcow2",
        ];
        let mut args: Vec<&std::ffi::OsStr> = over.iter().map(|a| a.as_ref()).collect();
        args.push(top.as_os_str());
        run(&args);
        let f = foreign_disk(&top, ImportMode::Copy, Profile::Q35X86_64)
            .unwrap()
            .expect("a disk over a backing file");
        let dir = env.root.join("vm");
        std::fs::create_dir_all(&dir).unwrap();
        let cancel = std::sync::atomic::AtomicBool::new(false);
        convert_disk(&top, &f, &dir, "disk", &mut |_| {}, &cancel).unwrap();
        std::fs::remove_dir_all(&old).unwrap();
        let (disk, read) = (dir.join("disk.qcow2"), dir.join("read"));
        run(&[
            "convert".as_ref(),
            "-O".as_ref(),
            "raw".as_ref(),
            disk.as_ref(),
            read.as_ref(),
        ]);
        assert!(std::fs::read(&read).unwrap() == bytes);
        let made = probe(&img, &disk).unwrap().unwrap();
        assert!(made.backing.is_none() && made.format == "qcow2");
    }

    /// A create on a Linux too old for a VM on reims-vgpu's GPU says so, whatever the VM; on
    /// another device, a newer kernel or another host it says nothing.
    #[test]
    fn a_create_on_an_old_kernel_says_the_vm_won_t_start() {
        use crate::host::{Arch, Os};
        let host = |os| Host {
            os,
            arch: Arch::X86_64,
        };
        let note = |os, graphics, v| old_kernel_note("mac", host(os), graphics, v);
        assert_eq!(
            note(Os::Linux, Graphics::ReimsVgpu, Some((7, 1))).as_deref(),
            Some(
                "this host runs Linux 7.1, and VMs on reims-vgpu's GPU need Linux 7.2 or later: \
                 mac won't start here until you install a newer kernel"
            )
        );
        for (os, graphics, v) in [
            (Os::Linux, Graphics::ReimsVgpu, Some((7, 2))),
            (Os::Linux, Graphics::ReimsVgpu, None),
            (Os::Linux, Graphics::VmwareSvga, Some((6, 18))),
            (Os::Windows, Graphics::ReimsVgpu, Some((6, 18))),
        ] {
            assert_eq!(note(os, graphics, v), None, "{os:?}, {graphics:?}, {v:?}");
        }
    }

    /// A create on a Linux host whose /dev/kvm doesn't open says so first, with what mends it,
    /// before anything is asked for or made, and a start is refused with the same words; the VM
    /// is made all the same.
    #[test]
    fn a_create_says_that_kvm_does_not_open_before_the_download() {
        use crate::host::tests::with_no_kvm;
        use std::io::ErrorKind;
        let env = crate::testenv::Env::new("create-no-kvm");
        env.set("REIMS_CTL_UTIL", env.root.join("none").join("reims-util"));
        let created = |why, host| {
            let mut said = Vec::new();
            let mut spec = Spec::new("mac");
            spec.profile = Some(Profile::Q35X86_64);
            spec.disk = Some(DiskSource::New { size_mib: 1024 });
            // The create ends here, at an installer that is not there.
            spec.installer = Some(env.root.join("none.dmg"));
            let progress = &mut |s: &str| said.push(s.to_string());
            let r = with_no_kvm(why, || create(spec, host, progress));
            assert!(format!("{:#}", r.unwrap_err()).contains("none.dmg does not exist"));
            said.retain(|s| s.contains("won't start here yet"));
            said
        };
        let linux = linux_x86_64();
        for (why, mend, not) in [
            (ErrorKind::PermissionDenied, "kvm group", "virtualization"),
            (ErrorKind::NotFound, "turn on virtualization", "kvm group"),
        ] {
            let said = created(why, linux);
            let begins = "mac won't start here yet: /dev/kvm cannot be opened (";
            assert!(
                said.len() == 1 && said[0].starts_with(begins),
                "{why}: {said:?}"
            );
            assert!(said[0].contains(mend) && !said[0].contains(not), "{said:?}");
            let start = with_no_kvm(why, || Profile::Q35X86_64.kvm_problem(linux)).unwrap();
            assert!(said[0].ends_with(&start), "{start}: {said:?}");
        }
        let arm64_on_tcg = Profile::VmappleArm64;
        let none = with_no_kvm(ErrorKind::NotFound, || arm64_on_tcg.kvm_problem(linux));
        assert_eq!(none, None);
    }

    /// A create with a QEMU that can't start says so before anything is asked for or made, with what
    /// mends it, as doctor does; the VM is made all the same.
    #[test]
    fn a_create_says_that_qemu_can_t_start_before_the_download() {
        let env = crate::testenv::Env::new("create-dead-qemu");
        env.set("REIMS_CTL_UTIL", env.root.join("none").join("reims-util"));
        let bin = env.root.join("qemu/bin");
        std::fs::create_dir_all(&bin).unwrap();
        let script = "#!/bin/sh\necho \"$0: error while loading shared libraries: libfdt.so.1: \
                      cannot open shared object file\" >&2\nexit 127\n";
        let at = bin.join(Profile::Q35X86_64.qemu_binary());
        env.set("REIMS_CTL_QEMU", crate::testenv::program(&at, script));
        let mut said = Vec::new();
        let mut spec = Spec::new("mac");
        spec.profile = Some(Profile::Q35X86_64);
        spec.disk = Some(DiskSource::New { size_mib: 1024 });
        spec.installer = Some(env.root.join("none.dmg"));
        let r = create(spec, linux_x86_64(), &mut |s: &str| {
            said.push(s.to_string())
        });
        assert!(format!("{:#}", r.unwrap_err()).contains("none.dmg does not exist"));
        let way = "mac won't start here yet: A library that reims-vgpu's QEMU loads is gone";
        assert!(said.iter().any(|s| s.starts_with(way)), "{said:?}");
    }

    /// A create of a new disk says where there is little room for macOS, and, on the same file
    /// system or another, for an offline installer's download.
    #[test]
    fn a_create_with_little_room_says_so_before_the_download() {
        let (dir, down) = (Path::new("/vms/mac"), Path::new("/down"));
        let note = |downloads: Option<&Path>, at_vm: u64, at_down: u64, one: bool| {
            let free = |p: &Path| Some(if p == dir { at_vm } else { at_down } * 1_000_000_000);
            room_note(dir, downloads, &free, &|_, _| one)
        };
        // As the note shows them: on Windows, with its separators.
        let (vm, installers) = (paths::tilde(dir), paths::tilde(down));
        assert_eq!(note(None, 55, 0, true), None);
        assert_eq!(
            note(None, 22, 0, true).unwrap(),
            format!(
                "an installed macOS takes about 55.0 GB, and {vm} has 22.0 GB free: the VM pauses \
                 when that is full. Free some space, or put the VM on another disk (--dir)"
            )
        );
        assert_eq!(note(Some(down), 75, 75, true), None);
        let one = note(Some(down), 60, 60, true).unwrap();
        let start =
            format!("macOS and its offline installer take about 75.0 GB, and {vm} has 60.0 GB");
        assert!(one.starts_with(&start), "{one}");
        assert_eq!(note(Some(down), 60, 20, false), None);
        assert_eq!(
            note(Some(down), 60, 9, false).unwrap(),
            format!(
                "an offline installer takes up to 20.0 GB, and {installers} has 9.0 GB free: free \
                 some space"
            )
        );
        // A host that does not tell is no reason to warn.
        assert_eq!(room_note(dir, Some(down), &|_| None, &|_, _| true), None);
    }

    /// A disk's conversion stops where the create's cancel is set, as at Ctrl-C or as the
    /// interface quits: qemu-img is stopped, the create removes what it made, the converted
    /// copy's part among it, and says the VM was not made. The original is only read.
    #[cfg(unix)]
    #[test]
    fn a_disk_s_conversion_stops_at_cancel_and_leaves_nothing() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let env = crate::testenv::Env::new("create-convert-cancel");
        let q = fake_qemu_img(&env);
        let disk = env.root.join("old.vdi");
        std::fs::write(&disk, b"a VDI").unwrap();
        std::fs::write(&q.info, info("vdi")).unwrap();
        std::fs::write(&q.hold, b"").unwrap();
        let dir = env.root.join("vms/t");
        let spec = Spec {
            opencore: Some(given_opencore(&env)),
            ..existing("t", &dir, &disk, ImportMode::Copy)
        };
        let cancel = AtomicBool::new(false);
        let started = Instant::now();
        let e = create_with(
            spec,
            linux_x86_64(),
            &mut |s| {
                if s.starts_with("converting old.vdi to qcow2: 0%") {
                    cancel.store(true, Ordering::SeqCst);
                }
            },
            &restore::Pipeline,
            &cancel,
        )
        .unwrap_err();
        assert_eq!(
            format!("{e:#}"),
            "the disk's conversion was stopped, and t was not made"
        );
        // The stand-in waits a minute where it isn't stopped.
        assert!(started.elapsed() < Duration::from_secs(30));
        assert!(!dir.exists());
        assert!(Registry::load().unwrap().find("t").is_none());
        assert_eq!(restore::RUNNING.now(), 0);
        assert_eq!(std::fs::read(&disk).unwrap(), b"a VDI");
    }

    /// A DMG installer's conversion, as of the one `--macos` downloads, stops where the create's
    /// cancel is set too, and the create leaves nothing.
    #[cfg(unix)]
    #[test]
    fn a_create_s_installer_conversion_stops_at_cancel_and_leaves_nothing() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let env = crate::testenv::Env::new("create-installer-cancel");
        let q = fake_qemu_img(&env);
        std::fs::write(&q.info, info("qcow2")).unwrap();
        let dmg = env.root.join("Install.dmg");
        let mut udif = vec![0u8; 4096];
        udif[4096 - 512..4096 - 508].copy_from_slice(b"koly");
        std::fs::write(&dmg, &udif).unwrap();
        // A qcow2 disk is used in place, so that the installer's is the only conversion.
        let disk = env.root.join("disk.qcow2");
        std::fs::write(&disk, b"QFI\xfb").unwrap();
        let dir = env.root.join("vms/t");
        let spec = Spec {
            opencore: Some(given_opencore(&env)),
            installer: Some(dmg.clone()),
            ..existing("t", &dir, &disk, ImportMode::InPlace)
        };
        let cancel = AtomicBool::new(false);
        let mut busy = 0;
        let e = create_with(
            spec,
            linux_x86_64(),
            &mut |s| {
                if s.starts_with("converting Install.dmg") {
                    busy = restore::RUNNING.now();
                    cancel.store(true, Ordering::SeqCst);
                }
            },
            &restore::Pipeline,
            &cancel,
        )
        .unwrap_err();
        assert_eq!(
            format!("{e:#}"),
            "the installer's conversion was stopped, and t was not made"
        );
        assert_eq!(busy, 1, "the interface waits for it as it quits");
        assert_eq!(restore::RUNNING.now(), 0);
        assert!(!dir.exists());
        assert!(Registry::load().unwrap().find("t").is_none());
        assert!(dmg.exists());
    }

    /// At a terminal, SIGTERM and Ctrl-C end a create while it downloads macOS, which leaves
    /// nothing of the VM, and then stop its installer's conversion, which removes what it made.
    #[cfg(unix)]
    #[test]
    fn a_create_at_a_terminal_takes_ctrl_c_once_its_download_is_done() {
        use std::sync::atomic::Ordering;
        let env = crate::testenv::Env::new("create-terminal");
        let q = fake_qemu_img(&env);
        std::fs::write(&q.info, info("qcow2")).unwrap();
        let dmg = env.root.join("BaseSystem.dmg");
        let mut udif = vec![0u8; 4096];
        udif[4096 - 512..4096 - 508].copy_from_slice(b"koly");
        std::fs::write(&dmg, &udif).unwrap();
        let util = env.root.join("reims-util");
        let done = serde_json::json!({ "event": "done", "result": {
            "title": "macOS Big Sur 11", "image": dmg } });
        let step = r#"{"event":"step","message":"Downloading macOS"}"#;
        // The image's path is in it, whatever letters that has.
        let done = crate::testenv::sh_text(&done.to_string());
        let script = format!("#!/bin/sh\necho '{step}'\nprintf '%s\\n' {done}\n");
        crate::testenv::program(&util, &script);
        env.set("REIMS_CTL_UTIL", &util);
        let disk = env.root.join("disk.qcow2");
        std::fs::write(&disk, b"QFI\xfb").unwrap();
        let dir = env.root.join("vms/t");
        let spec = Spec {
            opencore: Some(given_opencore(&env)),
            macos: Some(reims_util::Download {
                version: "11".into(),
                offline: false,
            }),
            ..existing("t", &dir, &disk, ImportMode::InPlace)
        };
        let handled = || {
            // SAFETY: a null action only reads the signal's, into a structure of its own.
            unsafe {
                let mut now: libc::sigaction = std::mem::zeroed();
                assert_eq!(
                    libc::sigaction(libc::SIGTERM, std::ptr::null(), &mut now),
                    0
                );
                ![libc::SIG_DFL, libc::SIG_IGN].contains(&now.sa_sigaction)
            }
        };
        let (mut downloading, mut converting) = (None, None);
        let e = create_at_terminal(spec, linux_x86_64(), &mut |s| {
            if s == "downloading macOS" {
                downloading = Some(handled());
            } else if s.starts_with("converting BaseSystem.dmg") && converting.is_none() {
                converting = Some(handled());
                assert_eq!(converting, Some(true));
                // SAFETY: the handler just seen takes it.
                unsafe { libc::raise(libc::SIGTERM) };
            }
        });
        restore::cancel_flag().store(false, Ordering::SeqCst);
        assert_eq!(
            format!("{:#}", e.unwrap_err()),
            "the installer's conversion was stopped, and t was not made"
        );
        assert_eq!((downloading, converting), (Some(false), Some(true)));
        assert!(!handled());
        assert!(!dir.exists());
    }

    /// A create refuses an OpenCore image QEMU's probe reads as neither qcow2 nor raw, such as
    /// VMware's descriptor of one, before anything is made, saying how to convert it; it takes a
    /// raw one.
    #[cfg(unix)]
    #[test]
    fn an_opencore_image_of_another_format_is_refused_by_its_format() {
        let env = crate::testenv::Env::new("create-opencore-format");
        let q = fake_qemu_img(&env);
        let oc = given_opencore(&env).with_file_name("OpenCore.vmdk");
        std::fs::write(&oc, b"# Disk DescriptorFile\nversion=1\n").unwrap();
        let installer = env.root.join("installer.img");
        std::fs::write(&installer, vec![0u8; 4096]).unwrap();
        let dir = env.root.join("vms/t");
        std::fs::write(&q.info, info("vmdk")).unwrap();
        let spec = Spec {
            dir: Some(dir.clone()),
            profile: Some(Profile::Q35X86_64),
            disk: Some(DiskSource::New { size_mib: 65536 }),
            installer: Some(installer),
            opencore: Some(oc.clone()),
            ..Spec::new("t")
        };
        let e = format!(
            "{:#}",
            create(spec, linux_x86_64(), &mut |_| {}).unwrap_err()
        );
        let begins = format!(
            "the OpenCore image {} is a vmdk image, and a VM takes a qcow2 or raw one. Convert it, \
             `{} convert -O qcow2 ",
            paths::tilde(&oc),
            crate::qemu::quote(&q.img.to_string_lossy())
        );
        assert!(e.starts_with(&begins), "{e}");
        assert!(!dir.exists());
        std::fs::write(&q.info, info("raw")).unwrap();
        check_opencore_format(&oc, Profile::Q35X86_64).unwrap();
    }

    /// A start refuses a VM whose disk QEMU's probe reads as neither qcow2 nor raw, as a VM made
    /// before a create checked that, or edited by hand, can have, saying how to convert it; a
    /// qcow2 one goes on to the start's next check.
    #[cfg(unix)]
    #[test]
    fn a_start_refuses_a_disk_qemu_reads_as_neither_qcow2_nor_raw() {
        let env = crate::testenv::Env::new("start-format");
        let q = fake_qemu_img(&env);
        let dir = env.root.join("vms/t");
        std::fs::create_dir_all(&dir).unwrap();
        let disk = dir.join("disk.qcow2");
        std::fs::write(&disk, b"KDMV").unwrap();
        let vm = Vm {
            dir: dir.clone(),
            config: crate::vm::tests::x86_64_config(),
        };
        let host = linux_x86_64();
        std::fs::write(&q.info, info("vmdk")).unwrap();
        let e = format!("{:#}", crate::runtime::preflight(&vm, host).unwrap_err());
        assert_eq!(e, foreign(&disk, "vmdk", &q.img, MAKE_A_VM_OF_THE_COPY));
        std::fs::write(&q.info, info("qcow2")).unwrap();
        let e = format!("{:#}", crate::runtime::preflight(&vm, host).unwrap_err());
        assert!(e.starts_with("the OpenCore image"), "{e}");
    }

    /// Whether a disk given to copy is a VM's, whose copy is then a Mac of its own, is refused
    /// where the list of VMs can't be read, naming its error, as the guards over a VM's files
    /// are: it may name that VM. A list that isn't there names none.
    #[test]
    fn whether_a_disk_is_a_vm_s_is_refused_where_the_list_of_vms_can_t_be_read() {
        let env = crate::testenv::Env::new("disk-of-unread-list");
        let disk = env.root.join("disk.qcow2");
        std::fs::write(&disk, b"a disk").unwrap();
        let list = paths::registry_file();
        std::fs::create_dir_all(list.parent().unwrap()).unwrap();
        std::fs::write(&list, b"[[vm]\n").unwrap();
        let e = format!("{:#}", vm_with_disk(&disk).unwrap_err());
        let said = format!(
            "can't tell whether {} is a VM's disk: the list of VMs can't be read (parse {}",
            paths::tilde(&std::fs::canonicalize(&disk).unwrap()),
            list.display()
        );
        assert!(e.starts_with(&said), "{e}");
        std::fs::remove_file(&list).unwrap();
        assert_eq!(vm_with_disk(&disk).unwrap(), None);
    }

    /// A MAC QEMU would refuse stops a create before it makes anything.
    /// A storage directory that still says `<name>`, the form's placeholder typed in, stops a
    /// create at once with what to do; one that names a folder is not refused for it.
    #[test]
    fn a_storage_directory_that_still_says_name_is_refused() {
        let env = crate::testenv::Env::new("create-placeholder");
        let mut spec = Spec::new("t");
        spec.dir = Some(env.root.join("vms").join("<name>"));
        let e = create(spec, Host::current(), &mut |_| {}).unwrap_err();
        assert_eq!(
            format!("{e:#}"),
            "the storage directory still says <name>: replace <name> with a name for the \
             folder, or leave it empty for the default"
        );
        assert!(!env.root.join("vms").exists());
        assert!(check_dir(&env.root.join("vms").join("mac")).is_ok());
        assert!(check_dir(&env.root.join("<name>").join("mac")).is_err());
    }

    #[test]
    fn a_mac_qemu_refuses_stops_a_create_at_once() {
        let env = crate::testenv::Env::new("create-mac");
        let mut spec = Spec::new("t");
        spec.dir = Some(env.root.join("t"));
        spec.mac = Some("52:54:00:12:34:56,romfile=/x".into());
        let e = create(spec, Host::current(), &mut |_| {}).unwrap_err();
        assert!(format!("{e:#}").starts_with("a MAC is six pairs"), "{e:#}");
        assert!(!env.root.join("t").exists());
    }

    /// VMware SVGA has one display: a create given more stops at once, with the reason.
    #[test]
    fn a_create_of_several_displays_on_vmware_svga_stops_at_once() {
        let env = crate::testenv::Env::new("create-displays");
        let mut spec = Spec::new("t");
        spec.dir = Some(env.root.join("t"));
        spec.graphics = Some(Graphics::VmwareSvga);
        spec.display.count = 2;
        let e = create(spec, Host::current(), &mut |_| {}).unwrap_err();
        assert!(
            format!("{e:#}").starts_with("VMware SVGA has one display"),
            "{e:#}"
        );
        assert!(!env.root.join("t").exists());
    }

    /// `create --ssh-port 0`, and 0 in the interface's field, mean no forward, as `set
    /// --ssh-port 0` does; QEMU's hostfwd on port 0 would forward a port nobody is told.
    #[test]
    fn a_new_vms_ssh_port_of_0_is_no_forward() {
        let mut spec = Spec::new("t");
        let config = |spec: &Spec| {
            base_config(
                spec,
                Profile::Q35X86_64,
                "disk.qcow2".into(),
                ImageFormat::Qcow2,
            )
        };
        spec.ssh_port = Some(0);
        assert_eq!(config(&spec).network.ssh_port, None);
        spec.ssh_port = Some(2222);
        assert_eq!(config(&spec).network.ssh_port, Some(2222));
    }

    /// The forwards `create --forward` was given are the new VM's, and a VM made
    /// without any has none.
    #[test]
    fn a_new_vms_forwards_are_the_ones_given() {
        let mut spec = Spec::new("t");
        let config = |spec: &Spec| {
            base_config(
                spec,
                Profile::Q35X86_64,
                "disk.qcow2".into(),
                ImageFormat::Qcow2,
            )
        };
        assert!(config(&spec).network.forwards.is_empty());
        spec.forwards = vec![
            Forward::parse("tcp:0.0.0.0:1445-:445").unwrap(),
            Forward::parse("udp:127.0.0.1:5353-:5353").unwrap(),
        ];
        assert_eq!(config(&spec).network.forwards, spec.forwards);
    }

    /// `qemu-img convert -p` prints its progress as `    (12.50/100%)`, each over the last.
    #[test]
    fn a_conversions_progress_is_read_as_whole_percents() {
        assert_eq!(convert_percent("    (0.00/100%)"), Some(0));
        assert_eq!(convert_percent("    (12.50/100%)"), Some(12));
        assert_eq!(convert_percent("    (100.00/100%)"), Some(100));
        assert_eq!(convert_percent(""), None);
        assert_eq!(convert_percent("qemu-img: warning"), None);
        assert_eq!(convert_percent("(5.00/50%)"), None);
    }

    #[test]
    fn a_dmg_is_known_by_its_udif_trailer() {
        let d = std::env::temp_dir().join(format!("reims-ctl-dmg-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let mut udif = vec![0u8; 4096];
        udif[4096 - 512..4096 - 508].copy_from_slice(b"koly");
        std::fs::write(d.join("udzo.dmg"), &udif).unwrap();
        // A read/write DMG is a raw image, which ends in the backup GPT header.
        let mut raw = vec![0u8; 4096];
        raw[4096 - 512..4096 - 504].copy_from_slice(b"EFI PART");
        std::fs::write(d.join("udrw.dmg"), &raw).unwrap();
        std::fs::write(d.join("short.dmg"), b"koly").unwrap();
        assert!(is_dmg(&d.join("udzo.dmg")).unwrap());
        assert!(!is_dmg(&d.join("udrw.dmg")).unwrap());
        assert!(!is_dmg(&d.join("short.dmg")).unwrap());
        // One that is not is used in place, without qemu-img.
        assert_eq!(
            installer_media(&d.join("udrw.dmg"), &d, &mut |_| {}).unwrap(),
            d.join("udrw.dmg")
        );
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// What people have in place of an installer's disk image is refused by what it is, with what
    /// to give instead: the app, a folder, a package, an archive and a qcow2 image. A create does
    /// so before its download or the making of anything, and calls a folder given as a disk one.
    #[test]
    fn an_installer_that_is_no_disk_image_is_refused_by_what_it_is() {
        let env = crate::testenv::Env::new("create-installer");
        env.set("REIMS_CTL_UTIL", env.root.join("none").join("reims-util"));
        let file = |name: &str, bytes: &[u8]| {
            let p = env.root.join(name);
            std::fs::write(&p, bytes).unwrap();
            p
        };
        let folder = |name: &str| {
            let p = env.root.join(name);
            std::fs::create_dir(&p).unwrap();
            p
        };
        let made = env.root.join("vms/t");
        let created = |disk, installer| {
            let mut spec = Spec::new("t");
            spec.profile = Some(Profile::Q35X86_64);
            spec.dir = Some(made.clone());
            spec.disk = Some(disk);
            spec.installer = installer;
            let e = create(spec, linux_x86_64(), &mut |_| {}).unwrap_err();
            assert!(!made.exists());
            e.to_string()
        };
        for (path, what) in [
            (folder("Install macOS Tahoe.app"), "an app"),
            (folder("Tahoe"), "a folder"),
            (file("InstallAssistant.pkg", b"xar!\0\x1c"), "a package"),
            (file("macOS.zip", b"PK\x03\x04\x14"), "a zip archive"),
            (file("tahoe.qcow2", b"QFI\xfb\0\0\0\x03"), "a qcow2 image"),
        ] {
            let e = created(DiskSource::New { size_mib: 1024 }, Some(path.clone()));
            let begins = format!("the installer {} is {what}, and a VM", path.display());
            assert!(e.starts_with(&begins), "{e}");
            let way = match what {
                "a qcow2 image" => " convert -O raw ",
                _ => "--macos tahoe downloads one",
            };
            assert!(e.contains(way), "{e}");
        }
        for (name, bytes) in [("raw.img", vec![0u8; 4096]), ("short.img", vec![1u8])] {
            check_installer(&file(name, &bytes)).unwrap();
        }
        let bundle = folder("mac.utm");
        let disk = DiskSource::Existing {
            path: bundle.clone(),
            mode: ImportMode::Copy,
        };
        assert_eq!(
            created(disk, None),
            format!(
                "the disk {} is a folder: give the disk image in it",
                bundle.display()
            )
        );
        #[cfg(unix)]
        {
            let device = DiskSource::Existing {
                path: "/dev/null".into(),
                mode: ImportMode::Copy,
            };
            let says = "the disk /dev/null is no file: give a disk image";
            assert_eq!(created(device, None), says);
        }
    }

    #[test]
    fn a_disk_given_a_new_opencore_image_is_told_of_setup_assistant() {
        let spec = |disk, opencore: Option<&str>| Spec {
            disk,
            opencore: opencore.map(PathBuf::from),
            ..Spec::new("mac")
        };
        let existing = || {
            Some(DiskSource::Existing {
                path: "/vms/mac/disk.qcow2".into(),
                mode: ImportMode::Copy,
            })
        };
        let note = new_mac_note(&spec(existing(), None)).expect("a note");
        assert!(
            note.contains("Setup Assistant") && note.contains("--opencore"),
            "{note}"
        );
        // On reims-vgpu's device the drivers' stop request ends Setup Assistant from the second
        // boot on them; on VMware SVGA nothing of ours runs, so it never does.
        assert!(note.contains("From the second boot"), "{note}");
        let svga = Spec {
            graphics: Some(Graphics::VmwareSvga),
            ..spec(existing(), None)
        };
        let note = new_mac_note(&svga).expect("a note");
        assert!(
            note.contains("does not shut down when asked") && !note.contains("second boot"),
            "{note}"
        );
        assert_eq!(
            new_mac_note(&spec(existing(), Some("/vms/mac/opencore.qcow2"))),
            None
        );
        let new = Some(DiskSource::New { size_mib: 131_072 });
        assert_eq!(new_mac_note(&spec(new, None)), None);
    }

    /// A create given an existing disk and no image makes the VM an image presenting the Mac the
    /// image beside the disk presents, the one its macOS ran on, with OVMF beside it, and gives the
    /// VM's network card that Mac's ROM: macOS on the disk sees no new Mac, so it opens no Setup
    /// Assistant, which ignores a stop's keys and power button (`new_mac_note`). Where no image is
    /// beside the disk, the image presents a Mac of its own, with the VM's card as its ROM, and the
    /// create says what that does. A MAC given is the VM's either way. A copy of the disk of a VM
    /// reims-ctl has runs beside that VM, so it is a Mac of its own; given in place, that disk
    /// keeps its Mac.
    #[test]
    fn a_disk_keeps_the_mac_of_the_image_beside_it() {
        use crate::host::{Arch, Os};
        use crate::opencore::tests::{image, plist, qcow2};
        let env = crate::testenv::Env::new("create-disks-mac");
        let args = env.root.join("args");
        let made = env.root.join("made.qcow2");
        std::fs::write(&made, qcow2(&image(plist("").as_bytes()))).unwrap();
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
        let host = Host {
            os: Os::Linux,
            arch: Arch::X86_64,
        };
        // A VM's directory as another VM left it: its disk, and the image it booted from.
        let old = env.root.join("old");
        std::fs::create_dir_all(&old).unwrap();
        std::fs::write(old.join("disk.qcow2"), b"a disk").unwrap();
        std::fs::write(
            old.join("opencore.qcow2"),
            qcow2(&image(plist("").as_bytes())),
        )
        .unwrap();
        let alone = env.root.join("alone");
        std::fs::create_dir_all(&alone).unwrap();
        std::fs::write(alone.join("disk.img"), b"a disk").unwrap();
        let create_in = |name: &str, disk: PathBuf, mode: ImportMode, mac: Option<&str>| {
            let mut spec = Spec::new(name);
            spec.dir = Some(env.root.join("vms").join(name));
            spec.disk = Some(DiskSource::Existing { path: disk, mode });
            spec.mac = mac.map(String::from);
            let mut said = Vec::new();
            let vm = create(spec, host, &mut |s| said.push(s.to_string())).unwrap();
            let given = std::fs::read_to_string(&args).unwrap();
            let given: Vec<String> = given.lines().map(String::from).collect();
            (vm, given, said.join("\n"))
        };
        let create_from = |name: &str, disk: PathBuf, mac: Option<&str>| {
            create_in(name, disk, ImportMode::Copy, mac)
        };
        let value = |given: &[String], flag: &str| {
            given
                .windows(2)
                .find(|w| w[0] == flag)
                .map(|w| w[1].clone())
        };

        let (vm, given, said) = create_from("kept", old.join("disk.qcow2"), None);
        assert_eq!(value(&given, "--model").as_deref(), Some("iMac20,1"));
        assert_eq!(value(&given, "--serial").as_deref(), Some("C02D40VEPN5T"));
        assert_eq!(value(&given, "--mlb").as_deref(), Some("C02029100GU0000JA"));
        assert_eq!(
            value(&given, "--uuid").as_deref(),
            Some("4A2B8C1D-0E3F-4A5B-8C6D-7E8F9A0B1C2D")
        );
        assert_eq!(value(&given, "--rom").as_deref(), Some("525400010203"));
        assert!(!given.iter().any(|a| a == "--no-ovmf"), "{given:?}");
        assert_eq!(vm.config.network.mac, "52:54:00:01:02:03");
        assert!(!said.contains("Setup Assistant"), "{said}");
        // The Mac kept is named, with the macOS releases it runs, which the disk's must be.
        assert!(
            said.contains("an iMac20,1, which runs macOS 10.15.6 to 26"),
            "{said}"
        );
        let q = vm.config.q35.as_ref().unwrap();
        assert_eq!(q.opencore, Path::new("opencore.qcow2"));
        assert!(vm.dir.join("opencore.qcow2").is_file());
        // The image beside the disk is read, not used or changed.
        assert_eq!(
            std::fs::read(old.join("opencore.qcow2")).unwrap(),
            qcow2(&image(plist("").as_bytes()))
        );

        let (vm, given, _) =
            create_from("given", old.join("disk.qcow2"), Some("52:54:00:aa:bb:cc"));
        assert_eq!(value(&given, "--serial").as_deref(), Some("C02D40VEPN5T"));
        assert_eq!(value(&given, "--rom").as_deref(), Some("525400010203"));
        assert_eq!(vm.config.network.mac, "52:54:00:aa:bb:cc");

        let (vm, given, said) = create_from("new", alone.join("disk.img"), None);
        assert_eq!(value(&given, "--serial"), None);
        assert_eq!(value(&given, "--rom"), Some(vm.config.network.mac.clone()));
        assert!(said.contains("Setup Assistant"), "{said}");

        // kept's disk, beside the image made for it, which presents the disk's Mac.
        let kepts = env.root.join("vms/kept/disk.img");
        let (_, given, said) = create_from("clone", kepts.clone(), None);
        assert_eq!(value(&given, "--serial"), None);
        assert!(
            said.contains("copy of kept's disk") && said.contains("Setup Assistant"),
            "{said}"
        );
        let (_, given, said) = create_in("same", kepts, ImportMode::InPlace, None);
        assert_eq!(value(&given, "--serial").as_deref(), Some("C02D40VEPN5T"));
        assert!(!said.contains("Setup Assistant"), "{said}");
    }

    /// A create puts an x86-64 VM's system disk on NVMe, and its settings name it: settings that
    /// name no controller are those of a VM made before NVMe was the default, whose disk a start
    /// moves from SATA (`Q35::moves_to_nvme`).
    #[test]
    fn a_created_x86_64_vm_has_its_disk_on_nvme() {
        use crate::host::{Arch, Os};
        use crate::opencore::tests::{image, plist, qcow2};
        let env = crate::testenv::Env::new("create-nvme");
        let made = env.root.join("made.qcow2");
        std::fs::write(&made, qcow2(&image(plist("").as_bytes()))).unwrap();
        let script = format!(
            "#!/bin/sh\nwhile [ \"$1\" != -o ]; do shift; done\ncp {made} \"$2\"\n\
             echo '{{\"event\":\"done\",\"result\":{{}}}}'\n",
            made = crate::testenv::sh(&made),
        );
        let util = crate::testenv::program(&env.root.join("reims-util"), &script);
        env.set("REIMS_CTL_UTIL", &util);
        std::fs::write(env.root.join("disk.img"), b"a disk").unwrap();
        let mut spec = Spec::new("mac");
        spec.dir = Some(env.root.join("vms/mac"));
        spec.disk = Some(DiskSource::Existing {
            path: env.root.join("disk.img"),
            mode: ImportMode::Copy,
        });
        let host = Host {
            os: Os::Linux,
            arch: Arch::X86_64,
        };
        let vm = create(spec, host, &mut |_| {}).unwrap();
        assert_eq!(
            vm.config.q35.as_ref().unwrap().disk_controller,
            Some(DiskController::Nvme)
        );
        let saved = std::fs::read_to_string(vm.dir.join(crate::vm::CONFIG_FILE)).unwrap();
        assert!(saved.contains("disk_controller = \"nvme\"\n"), "{saved}");
    }

    /// A VM made while another reims-ctl changes the list of VMs waits for that one and goes on the
    /// list as it is then: the VM the other put there meanwhile stays on it
    #[test]
    fn a_create_keeps_a_vm_put_on_the_list_as_it_ends() {
        use crate::host::{Arch, Os};
        use crate::opencore::tests::{image, plist, qcow2};
        let env = crate::testenv::Env::new("create-beside-create");
        let made = env.root.join("made.qcow2");
        std::fs::write(&made, qcow2(&image(plist("").as_bytes()))).unwrap();
        let script = format!(
            "#!/bin/sh\nwhile [ \"$1\" != -o ]; do shift; done\ncp {made} \"$2\"\n\
             echo '{{\"event\":\"done\",\"result\":{{}}}}'\n",
            made = crate::testenv::sh(&made),
        );
        let util = crate::testenv::program(&env.root.join("reims-util"), &script);
        env.set("REIMS_CTL_UTIL", &util);
        std::fs::write(env.root.join("disk.img"), b"a disk").unwrap();
        let mut spec = Spec::new("mac");
        spec.dir = Some(env.root.join("vms/mac"));
        spec.disk = Some(DiskSource::Existing {
            path: env.root.join("disk.img"),
            mode: ImportMode::Copy,
        });
        let host = Host {
            os: Os::Linux,
            arch: Arch::X86_64,
        };
        let mut other = Some(crate::vm::tests::changing_by_another());
        create(spec, host, &mut |said| {
            if said.starts_with("waiting to put the VM on the list") {
                let mut theirs = Registry::load().unwrap();
                theirs.add("theirs", &env.root.join("theirs")).unwrap();
                theirs.save().unwrap();
                drop(other.take());
            }
        })
        .unwrap();
        let list = Registry::load().unwrap().vms;
        let names: Vec<&str> = list.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(names, ["mac", "theirs"]);
    }

    /// A create given an OpenCore image copies it, and names the Mac it presents with the macOS
    /// releases that Mac runs, which the disk's must be: the image, not the disk's macOS, chose
    /// it.
    #[test]
    fn a_given_image_is_named_with_the_macos_its_mac_runs() {
        use crate::host::{Arch, Os};
        use crate::opencore::tests::{image, plist, qcow2};
        let env = crate::testenv::Env::new("create-given-image");
        let given = env.root.join("given");
        std::fs::create_dir_all(&given).unwrap();
        let oc = given.join("oc.qcow2");
        std::fs::write(&oc, qcow2(&image(plist("").as_bytes()))).unwrap();
        std::fs::write(given.join("OVMF_CODE.fd"), b"code").unwrap();
        std::fs::write(given.join("OVMF_VARS.fd"), b"vars").unwrap();
        std::fs::write(env.root.join("disk.img"), b"a disk").unwrap();
        let mut spec = Spec::new("t");
        spec.dir = Some(env.root.join("vms").join("t"));
        spec.disk = Some(DiskSource::Existing {
            path: env.root.join("disk.img"),
            mode: ImportMode::Copy,
        });
        spec.opencore = Some(oc);
        let host = Host {
            os: Os::Linux,
            arch: Arch::X86_64,
        };
        let mut said = Vec::new();
        create(spec, host, &mut |s| said.push(s.to_string())).unwrap();
        let said = said.join("\n");
        assert!(
            said.contains("an iMac20,1, which runs macOS 10.15.6 to 26"),
            "{said}"
        );
    }

    /// A create does not copy the disk of a VM that runs, nor of one another command holds, nor of
    /// one whose restore was cut off, and makes nothing then; stopped, the VM is held while its
    /// disk is copied, and is free after. Of a suspended one, it says what its disk holds.
    #[test]
    fn a_disk_in_use_is_not_copied() {
        let env = crate::testenv::Env::new("create-in-use");
        let dir = env.root.join("mac");
        std::fs::create_dir_all(dir.join("logs")).unwrap();
        let mut config = crate::vm::tests::x86_64_config();
        config.name = "mac".into();
        let mac = Vm { dir, config };
        std::fs::write(mac.disk(), b"a disk").unwrap();
        mac.save().unwrap();
        let mut reg = Registry::load().unwrap();
        reg.add("mac", &mac.dir).unwrap();
        reg.save().unwrap();
        let made = env.root.join("vms").join("t");
        let spec = || Spec {
            dir: Some(made.clone()),
            disk: Some(DiskSource::Existing {
                path: mac.disk(),
                mode: ImportMode::Copy,
            }),
            opencore: Some(env.root.join("none.qcow2")),
            ..Spec::new("t")
        };
        let linux = Host {
            os: crate::host::Os::Linux,
            arch: crate::host::Arch::X86_64,
        };
        std::fs::create_dir_all(mac.pidfile().parent().unwrap()).unwrap();
        let mut qemu = crate::runtime::test_qemu(&mac.pidfile());
        let e = create(spec(), linux, &mut |_| {}).unwrap_err().to_string();
        let _ = qemu.kill();
        let _ = qemu.wait();
        assert!(
            e.starts_with("mac is running on ") && e.ends_with(": stop mac first"),
            "{e}"
        );
        assert!(!made.exists());
        let other = crate::hold::tests::by_another(&mac, "starting it");
        let e = create(spec(), linux, &mut |_| {}).unwrap_err().to_string();
        assert!(e.starts_with("mac is busy: another reims-ctl"), "{e}");
        drop(other);
        let snapshots = mac.dir.join(crate::snapshot::DIR);
        std::fs::create_dir_all(&snapshots).unwrap();
        let journal = snapshots.join(".restoring");
        std::fs::write(
            &journal,
            "id = \"a\"\nname = \"before\"\nstep = \"apply\"\n",
        )
        .unwrap();
        let e = create(spec(), linux, &mut |_| {}).unwrap_err().to_string();
        assert!(
            e.starts_with("mac: a restore of \"before\" was cut off"),
            "{e}"
        );
        assert!(!made.exists());
        std::fs::remove_file(&journal).unwrap();
        let mut said = Vec::new();
        let held = hold_source(&spec(), &mut |s| said.push(s.to_string())).unwrap();
        assert!(held.is_some());
        assert!(said.is_empty(), "{said:?}");
        std::thread::scope(|s| {
            let e = s.spawn(|| crate::hold::of(&mac, "starting it").map(drop));
            let e = e.join().unwrap().unwrap_err().to_string();
            assert!(e.contains("this reims-ctl is copying its disk"), "{e}");
        });
        // A disk of no VM's, and one used in place, hold none.
        std::fs::write(env.root.join("own.img"), b"a disk").unwrap();
        for (path, mode) in [
            (env.root.join("own.img"), ImportMode::Copy),
            (mac.disk(), ImportMode::InPlace),
        ] {
            let mut spec = spec();
            spec.disk = Some(DiskSource::Existing { path, mode });
            assert!(hold_source(&spec, &mut |_| {}).unwrap().is_none());
        }
        drop(held);
        crate::suspend::suspended_on(&mac.dir, &[]);
        drop(hold_source(&spec(), &mut |s| said.push(s.to_string())).unwrap());
        assert_eq!(said.len(), 1, "{said:?}");
        assert!(said[0].starts_with("mac is suspended: "), "{said:?}");
    }

    /// A disk another program's QEMU has open to write is not copied, a raw one as well as a qcow2:
    /// the create says so before it makes anything, and goes on once that VM is shut down. The lock
    /// held here is the one QEMU takes to write, a read lock on the file's byte 101 that belongs to
    /// the open file (block/file-posix.c, RAW_LOCK_PERM_BASE and BLK_PERM_WRITE). A lock on the byte
    /// before, which a QEMU that only reads the disk takes too, refuses nothing. The lock is
    /// taken off, not left to the file's close: a child that another test's thread forked meanwhile
    /// has the open file too, until it runs its program, and would hold the lock on until then.
    #[cfg(unix)]
    #[test]
    fn a_disk_open_in_another_programs_qemu_is_not_copied() {
        use std::os::fd::AsRawFd;
        let env = crate::testenv::Env::new("create-locked");
        let made = env.root.join("vms/t");
        for (name, magic) in [("theirs.img", b"\0\0\0\0"), ("theirs.qcow2", b"QFI\xfb")] {
            let disk = env.root.join(name);
            std::fs::write(&disk, [&magic[..], &[0u8; 4092]].concat()).unwrap();
            let spec = || Spec {
                profile: Some(Profile::Q35X86_64),
                dir: Some(made.clone()),
                disk: Some(DiskSource::Existing {
                    path: disk.clone(),
                    mode: ImportMode::Copy,
                }),
                ..Spec::new("t")
            };
            let free = || hold_source(&spec(), &mut |_| {}).unwrap().is_none();
            assert!(free(), "{name}");
            let theirs = std::fs::File::open(&disk).unwrap();
            let set = |kind, byte| {
                // SAFETY: a flock of zeroes is one, and its fields are set below.
                let mut lock: libc::flock = unsafe { std::mem::zeroed() };
                lock.l_type = kind;
                lock.l_whence = libc::SEEK_SET as _;
                (lock.l_start, lock.l_len) = (byte, 1);
                // SAFETY: an open file's descriptor and a flock that outlives the call.
                let took = unsafe { libc::fcntl(theirs.as_raw_fd(), libc::F_OFD_SETLK, &lock) };
                assert_eq!(took, 0, "{}", std::io::Error::last_os_error());
            };
            set(libc::F_RDLCK as _, 100);
            assert!(free(), "{name}: only read");
            set(libc::F_RDLCK as _, 101);
            let e = create(spec(), linux_x86_64(), &mut |_| {}).unwrap_err();
            let e = e.to_string();
            let says = format!("{name} is open in another program");
            assert!(e.contains(&says), "{e}");
            assert!(!made.exists());
            // As in a child not at its exec yet: the same open file.
            let child = theirs.try_clone().unwrap();
            set(libc::F_UNLCK as _, 101);
            drop(theirs);
            assert!(free(), "{name}: let go of");
            drop(child);
        }
    }

    #[test]
    fn a_roms_network_card_is_its_six_bytes_unless_multicast() {
        assert_eq!(
            mac_of_rom("525400010203").as_deref(),
            Some("52:54:00:01:02:03")
        );
        assert_eq!(
            mac_of_rom("A4B1C2D3E4F5").as_deref(),
            Some("a4:b1:c2:d3:e4:f5")
        );
        assert_eq!(mac_of_rom("015400010203"), None);
        assert_eq!(mac_of_rom("5254000102"), None);
        assert_eq!(mac_of_rom("52540001020304"), None);
        assert_eq!(mac_of_rom("52540001020G"), None);
    }

    #[test]
    fn firmware_comes_from_beside_the_opencore_image() {
        let d = std::env::temp_dir().join(format!("reims-ctl-ovmf-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let oc = d.join("OpenCore.qcow2");
        std::fs::write(d.join("OVMF_CODE.fd"), b"").unwrap();
        assert_eq!(firmware_beside(&oc), None);
        std::fs::write(d.join("OVMF_VARS.fd"), b"").unwrap();
        assert_eq!(
            firmware_beside(&oc),
            Some((d.join("OVMF_CODE.fd"), d.join("OVMF_VARS.fd")))
        );
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// A create whose directory another create filled during its download (the interface
    /// makes VMs side by side) leaves that VM's files be.
    #[test]
    fn a_create_finds_its_directory_taken_during_its_download() {
        use crate::host::{Arch, Os};
        let env = crate::testenv::Env::new("create-taken");
        let dir = env.root.join("vms/b");
        // reims-util's download, during which another create makes its VM there.
        let util = env.root.join("reims-util");
        let done = r#"{"event":"done","result":{"title":"macOS Tahoe 26","image":"/x.dmg"}}"#;
        let script = format!(
            "#!/bin/sh\nmkdir -p {d} && echo theirs > {d}/disk.qcow2\necho '{done}'\n",
            d = crate::testenv::sh(&dir)
        );
        let util = crate::testenv::program(&util, &script);
        env.set("REIMS_CTL_UTIL", &util);
        let mut spec = Spec::new("a");
        spec.dir = Some(dir.clone());
        spec.profile = Some(Profile::Q35X86_64);
        spec.disk = Some(DiskSource::New { size_mib: 1024 });
        spec.macos = Some(Download {
            version: "tahoe".into(),
            offline: false,
        });
        let host = Host {
            os: Os::Linux,
            arch: Arch::X86_64,
        };
        let r = create(spec, host, &mut |_| {});
        assert_eq!(
            std::fs::read_to_string(dir.join("disk.qcow2"))
                .ok()
                .as_deref(),
            Some("theirs\n")
        );
        let e = format!("{:#}", r.unwrap_err());
        assert!(e.contains("is not empty"), "{e}");
        assert!(Registry::load().unwrap().find("a").is_none());
    }

    /// The directory a create makes for a VM is the user's alone, and so is reims-ctl's own
    /// directory of VMs; one on the way to a directory the user names isn't, and one that is there
    /// already keeps its mode.
    #[cfg(unix)]
    #[test]
    fn a_new_vms_directory_is_the_users_alone() {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        let env = crate::testenv::Env::new("claim-mode");
        let mode = |d: &Path| std::fs::metadata(d).unwrap().mode() & 0o777;
        let own = paths::default_vms_dir();
        drop(claim(&own.join("mac"), &mut |_| {}).unwrap());
        assert_eq!((mode(&own), mode(&own.join("mac"))), (0o700, 0o700));
        // What the umask leaves of a directory made with no mode of its own.
        let plain = env.root.join("plain");
        std::fs::create_dir(&plain).unwrap();
        let given = env.root.join("drive").join("mac");
        drop(claim(&given, &mut |_| {}).unwrap());
        assert_eq!(mode(&given), 0o700);
        assert_eq!(mode(&env.root.join("drive")), mode(&plain));
        std::fs::set_permissions(&plain, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(!claim(&plain, &mut |_| {}).unwrap().made);
        assert_eq!(mode(&plain), 0o755);
    }

    /// Of two creates into one directory, the one that takes it second finds it taken while the
    /// first runs, and leaves its files be; once the first has ended before its finish, what it
    /// left is emptied and taken. A directory holding files and no marker is never taken.
    #[test]
    fn a_directory_is_claimed_once() {
        // A claim reads the registry: the test's own, not the user's.
        let env = crate::testenv::Env::new("claim");
        let d = env.root.clone();
        let _ = std::fs::remove_dir_all(&d);
        let first = claim(&d, &mut |_| {}).unwrap();
        assert!(first.made);
        std::fs::write(d.join("disk.qcow2"), b"made").unwrap();
        assert!(check_free(&d).is_err());
        let e = format!("{:#}", claim(&d, &mut |_| {}).unwrap_err());
        assert!(e.contains("is not empty"), "{e}");
        assert_eq!(std::fs::read(d.join("disk.qcow2")).unwrap(), b"made");
        // The first create is interrupted: its claim ends with no finish. No list of VMs exists
        // yet, as on a host's first create: it names no VM, and the leftover is taken.
        drop(first);
        assert!(!paths::registry_file().exists());
        assert!(check_free(&d).is_ok());
        let mut said = Vec::new();
        let second = claim(&d, &mut |p| said.push(p.to_string())).unwrap();
        assert!(!second.made);
        assert!(!d.join("disk.qcow2").exists());
        assert!(d.join(CREATING).exists());
        let removing = "removing what an interrupted create left in";
        assert!(said.iter().any(|p| p.starts_with(removing)), "{said:?}");
        drop(second);
        std::fs::remove_file(d.join(CREATING)).unwrap();
        std::fs::write(d.join("theirs"), b"").unwrap();
        assert!(check_free(&d).is_err());
        assert!(claim(&d, &mut |_| {}).is_err());
        assert!(d.join("theirs").exists());
        std::fs::remove_file(d.join("theirs")).unwrap();
        assert!(!claim(&d, &mut |_| {}).unwrap().made);
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// A directory that holds a VM is never taken for what an interrupted create left, whatever
    /// marker a create left beside it: one that finished but failed to remove its marker, or a
    /// VM put there afterwards. A create into it is refused, naming the marker, and the VM's
    /// files stay as they were.
    #[test]
    fn a_made_vm_beside_a_left_marker_is_never_taken() {
        let env = crate::testenv::Env::new("claim-vm");
        let d = env.root.join("vm");
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join(CREATING), b"").unwrap();
        std::fs::write(d.join(CONFIG_FILE), b"name = \"made\"\n").unwrap();
        let disk: Vec<u8> = (0..=255).cycle().take(1 << 16).collect();
        std::fs::write(d.join("disk.qcow2"), &disk).unwrap();
        let refused = |e: anyhow::Error| {
            let e = format!("{e:#}");
            assert!(
                e.contains("it holds a VM, its vm.toml") && e.contains(CREATING),
                "{e}"
            );
        };
        refused(check_free(&d).unwrap_err());
        refused(claim(&d, &mut |_| {}).unwrap_err());
        assert_eq!(std::fs::read(d.join("disk.qcow2")).unwrap(), disk);
        assert!(d.join(CONFIG_FILE).exists() && d.join(CREATING).exists());
    }

    /// As [`a_made_vm_beside_a_left_marker_is_never_taken`], for a directory the registry names
    /// with no vm.toml in it.
    #[test]
    fn a_directory_the_registry_names_is_never_taken() {
        let env = crate::testenv::Env::new("claim-registered");
        let d = env.root.join("vm");
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join(CREATING), b"").unwrap();
        std::fs::write(d.join("disk.qcow2"), b"made").unwrap();
        let mut reg = Registry::load().unwrap();
        reg.add("made", &d).unwrap();
        reg.save().unwrap();
        assert!(check_free(&d).is_err());
        let e = format!("{:#}", claim(&d, &mut |_| {}).unwrap_err());
        assert!(e.contains("it holds the VM made"), "{e}");
        assert_eq!(std::fs::read(d.join("disk.qcow2")).unwrap(), b"made");
    }

    /// As [`a_made_vm_beside_a_left_marker_is_never_taken`], where the list of VMs can't be read
    /// to say whether it names the directory: refused, naming the read's error.
    #[test]
    fn a_leftover_is_not_taken_where_the_list_of_vms_can_t_be_read() {
        let env = crate::testenv::Env::new("claim-unread");
        let d = env.root.join("vm");
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join(CREATING), b"").unwrap();
        std::fs::write(d.join("disk.qcow2"), b"made").unwrap();
        let list = paths::registry_file();
        std::fs::create_dir_all(list.parent().unwrap()).unwrap();
        std::fs::write(&list, b"[[vm]\n").unwrap();
        let e = format!("{:#}", check_free(&d).unwrap_err());
        assert!(e.contains("the list of VMs can't be read"), "{e}");
        assert!(e.contains(&format!("parse {}", list.display())), "{e}");
        assert!(claim(&d, &mut |_| {}).is_err());
        assert_eq!(std::fs::read(d.join("disk.qcow2")).unwrap(), b"made");
    }

    /// A claim's lock outlives the claim while a child forked meanwhile holds the marker open,
    /// until the child execs (flock's lock is the open file's, which the fork shares): the next
    /// create waits for it, and takes what the ended create left. A clone of the marker's
    /// descriptor, let go while the marker's lock is waited for, stands in for the child.
    #[test]
    fn a_lock_a_forked_child_holds_on_is_waited_out() {
        let _env = crate::testenv::Env::new("claim-held");
        let d = std::env::temp_dir().join(format!("reims-ctl-held-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let first = claim(&d, &mut |_| {}).unwrap();
        std::fs::write(d.join("disk.qcow2"), b"made").unwrap();
        let mut child = Some(first.marker.try_clone().unwrap());
        drop(first);
        let left = left_and_locked(&d, |marker| {
            let mut execs = || drop(child.take());
            reims_restore::download::try_lock_pausing(marker, &mut execs)
        });
        assert!(left.is_some());
        assert!(child.is_none(), "the child held it on");
        drop(left);
        assert!(check_free(&d).is_ok());
        let second = claim(&d, &mut |_| {}).unwrap();
        assert!(!d.join("disk.qcow2").exists());
        drop(second);
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// A create ended after it took its directory (Ctrl-C, the interface's quit) leaves it
    /// marked. The next create of the VM is not refused for it: it carries on the download,
    /// whose part is in the installers' directory, and removes what the first one left.
    #[test]
    fn an_interrupted_create_s_leftover_costs_the_next_neither_its_name_nor_its_download() {
        use crate::host::{Arch, Os};
        let env = crate::testenv::Env::new("create-leftover");
        let dir = default_dir("t");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(CREATING), b"").unwrap();
        std::fs::write(dir.join("disk.qcow2"), b"left").unwrap();
        std::fs::write(dir.join("installer.img.part"), b"left").unwrap();
        // The part of its download, where reims-util keeps it, and reims-util's download, which
        // carries on from it.
        let installers = paths::installers_dir();
        std::fs::create_dir_all(&installers).unwrap();
        let part = installers.join("InstallAssistant.pkg.part");
        std::fs::write(&part, b"half").unwrap();
        let carried = env.root.join("carried");
        let done = r#"{"event":"done","result":{"title":"macOS Tahoe 26","image":"/x.dmg"}}"#;
        let script = format!(
            "#!/bin/sh\ntest -f {part} && touch {carried}\necho '{done}'\n",
            part = crate::testenv::sh(&part),
            carried = crate::testenv::sh(&carried)
        );
        let util = crate::testenv::program(&env.root.join("reims-util"), &script);
        env.set("REIMS_CTL_UTIL", &util);
        // No QEMU, so the create fails at its disk, after it took the directory.
        let qemu = env.root.join("none").join("qemu-system-x86_64");
        env.set("REIMS_CTL_QEMU", &qemu);
        let mut spec = Spec::new("t");
        spec.profile = Some(Profile::Q35X86_64);
        spec.disk = Some(DiskSource::New { size_mib: 1024 });
        spec.macos = Some(Download {
            version: "tahoe".into(),
            offline: false,
        });
        let host = Host {
            os: Os::Linux,
            arch: Arch::X86_64,
        };
        let mut said = Vec::new();
        let r = create(spec, host, &mut |p| said.push(p.to_string()));
        let e = format!("{:#}", r.unwrap_err());
        assert!(e.contains("is missing"), "{e}");
        assert!(carried.exists(), "{said:?}");
        assert_eq!(std::fs::read(&part).unwrap(), b"half");
        let removing = "removing what an interrupted create left in";
        assert!(said.iter().any(|p| p.starts_with(removing)), "{said:?}");
        assert!(std::fs::read_dir(&dir).unwrap().next().is_none());
        assert!(Registry::load().unwrap().find("t").is_none());
    }

    /// The installer a create downloaded isn't deleted while the create makes the VM, which boots
    /// from it where it is: until its settings are written, no VM names it. After the create, a
    /// failed one here, it is deleted.
    #[test]
    fn a_new_vms_installer_is_kept_while_the_vm_is_made() {
        use crate::host::{Arch, Os};
        let env = crate::testenv::Env::new("create-installer-kept");
        let installers = paths::installers_dir();
        std::fs::create_dir_all(&installers).unwrap();
        let name = "macOS-Tahoe-26.6.2-25G83-offline-installer.img";
        let image = installers.join(name);
        std::fs::write(&image, b"installer").unwrap();
        let done = serde_json::json!({ "event": "done", "result": {
            "installer": { "version": "26.6.2" }, "image": image } });
        let done = crate::testenv::sh_text(&done.to_string());
        // It makes no OpenCore image, so the create fails there, after the download and its disk.
        let script = format!(
            "#!/bin/sh\ncase \"$*\" in *opencore.qcow2*) exit 1;; esac\nprintf '%s\\n' {done}\n"
        );
        let util = crate::testenv::program(&env.root.join("reims-util"), &script);
        env.set("REIMS_CTL_UTIL", &util);
        let bin = env.root.join("bin");
        std::fs::create_dir_all(&bin).unwrap();
        for img in ["qemu-img", "qemu-img.exe"] {
            std::fs::write(bin.join(img), b"").unwrap();
        }
        env.set("REIMS_CTL_QEMU", bin.join("qemu-system-x86_64"));
        let mut spec = Spec::new("t");
        spec.profile = Some(Profile::Q35X86_64);
        spec.disk = Some(DiskSource::New { size_mib: 1024 });
        spec.macos = Some(Download {
            version: "26.6.2".into(),
            offline: true,
        });
        let host = Host {
            os: Os::Linux,
            arch: Arch::X86_64,
        };
        let mut tried = None;
        let r = create(spec, host, &mut |p| {
            if p == "creating the disk" {
                tried = Some(crate::downloads::delete(name).map_err(|e| e.to_string()));
            }
        });
        r.unwrap_err();
        let refused = tried.expect("a create that got to its disk").unwrap_err();
        assert!(refused.contains("in use"), "{refused}");
        assert!(image.exists());
        crate::downloads::delete(name).unwrap();
        assert!(!image.exists());
    }

    /// A create stops before it takes a directory, downloads or says anything where the list of VMs
    /// can't be changed, since the VM would be on no list at its end.
    #[test]
    fn a_create_stops_first_where_the_list_of_vms_cannot_be_changed() {
        use crate::host::{Arch, Os};
        let env = crate::testenv::Env::new("create-no-lock");
        // No reims-util, so that a create that goes on all the same downloads nothing.
        env.set("REIMS_CTL_UTIL", env.root.join("none").join("reims-util"));
        std::fs::create_dir_all(paths::registry_file().with_extension("lock")).unwrap();
        let host = Host {
            os: Os::Linux,
            arch: Arch::X86_64,
        };
        let mut spec = Spec::new("t");
        spec.macos = Some(Download {
            version: "tahoe".into(),
            offline: false,
        });
        let mut said = Vec::new();
        let r = create(spec, host, &mut |p| said.push(p.to_string()));
        let e = format!("{:#}", r.unwrap_err());
        let why = "the list of VMs can't be changed: opening its lock, ";
        assert!(e.starts_with(why) && e.contains("rmdir "), "{e}");
        assert!(said.is_empty(), "{said:?}");
        assert!(!default_dir("t").exists());
    }

    /// What a test's restore does: write files into the VM's directory, then succeed with an
    /// ECID past TOML's integers, fail, or wait for its cancel.
    enum Fake {
        Succeeds,
        Fails,
        /// Its IPSW is damaged.
        Damaged,
        WaitsForCancel,
        /// Its download waits for the cancel.
        StopsDownloading,
        /// Its IPSW is 15 GiB, which it neither downloads nor restores.
        Large,
    }

    /// An IPSW path is taken as it is; `latest` is a download, of an IPSW of 1 MiB, or of
    /// 15 GiB for [`Fake::Large`].
    impl crate::ipsw::Source for Fake {
        fn find(&self, want: &str, _: &mut dyn FnMut(&str)) -> Result<crate::ipsw::Found> {
            if crate::ipsw::is_path(want) {
                return crate::ipsw::here(want);
            }
            assert_eq!(want, "latest");
            Ok(crate::ipsw::Found::Download {
                entry: reims_restore::catalog::Entry {
                    version: "27.2.1".into(),
                    build: "26B131".into(),
                    url: "https://updates.cdn-apple.com/x/UniversalMac_27.2.1_26B131_Restore.ipsw"
                        .into(),
                    sha1: None,
                    size: None,
                },
                total: if let Fake::Large = self {
                    15 << 30
                } else {
                    1 << 20
                },
                have: 0,
            })
        }

        fn download(
            &self,
            e: &reims_restore::catalog::Entry,
            progress: &mut dyn FnMut(&str),
            cancel: &std::sync::atomic::AtomicBool,
        ) -> Result<PathBuf> {
            assert!(!matches!(self, Fake::Large), "a 15 GB IPSW downloaded");
            progress("Downloading macOS 27.2.1 (26B131): 0%");
            if let Fake::StopsDownloading = self {
                while !cancel.load(std::sync::atomic::Ordering::SeqCst) {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                bail!("the download was stopped");
            }
            let path = crate::ipsw::dir().join(e.file_name());
            std::fs::create_dir_all(crate::ipsw::dir()).unwrap();
            let ipsw = std::fs::File::create(&path).unwrap();
            reims_restore::sys::set_len(&ipsw, 1 << 20).unwrap();
            progress("Downloading macOS 27.2.1 (26B131): 100%");
            Ok(path)
        }
    }

    impl Restorer for Fake {
        fn ipsws(&self) -> &dyn crate::ipsw::Source {
            self
        }

        fn restore(
            &self,
            r: &restore::Request,
            progress: &mut dyn FnMut(&str),
            cancel: &std::sync::atomic::AtomicBool,
        ) -> Result<restore::Restored> {
            progress("Restoring");
            assert!(r.dir.is_dir());
            assert_eq!(r.disk_size, 64 << 30);
            std::fs::write(r.dir.join("disk.img.part"), b"partial").unwrap();
            std::fs::write(r.dir.join("aux.img"), b"aux").unwrap();
            std::fs::write(r.dir.join("config.cpio"), b"patches").unwrap();
            match self {
                Fake::Succeeds => {
                    std::fs::rename(r.dir.join("disk.img.part"), r.dir.join("disk.img")).unwrap();
                    Ok(restore::Restored {
                        ecid: 0xc208_f7ea_febd_c581,
                        version: "27.2.1".into(),
                        build: "26B131".into(),
                    })
                }
                Fake::Fails => {
                    let log = r.dir.join(restore::LOG);
                    std::fs::write(&log, b"what the restore did").unwrap();
                    Err(
                        anyhow::anyhow!("Apple's TSS doesn't sign this build for VirtualMac2,1")
                            .context(format!("the restore failed: its log is {}", log.display())),
                    )
                }
                Fake::Damaged => bail!("Firmware/a.im4p's CRC-32 is 00000001: the IPSW is damaged"),
                Fake::Large => panic!("a 15 GB IPSW restored"),
                Fake::WaitsForCancel | Fake::StopsDownloading => {
                    while !cancel.load(std::sync::atomic::Ordering::SeqCst) {
                        std::thread::sleep(std::time::Duration::from_millis(5));
                    }
                    bail!("the restore was stopped")
                }
            }
        }
    }

    fn arm64() -> Host {
        Host {
            os: crate::host::Os::Linux,
            arch: crate::host::Arch::Aarch64,
        }
    }

    /// An arm64 spec, with an IPSW that exists.
    fn arm64_spec(env: &crate::testenv::Env) -> Spec {
        let ipsw = env.root.join("UniversalMac_27.2.1_26B131_Restore.ipsw");
        let file = std::fs::File::create(&ipsw).unwrap();
        reims_restore::sys::set_len(&file, 1 << 20).unwrap();
        Spec {
            dir: Some(env.root.join("vms/t")),
            ipsw: Some(ipsw.display().to_string()),
            disk: Some(DiskSource::New { size_mib: 64 << 10 }),
            ..Spec::new("t")
        }
    }

    /// An arm64 create refuses a VM's directory on FAT, which holds no file of 4 GiB or more,
    /// for its disk, and an IPSW's download into an installers directory on FAT, before the IPSW
    /// is downloaded or restored: neither said a step, and the VM's directory is not there.
    #[test]
    fn an_arm64_create_refuses_what_fat_can_t_hold_before_its_download() {
        let env = crate::testenv::Env::new("create-arm64-fat");
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let spec = Spec {
            ipsw: Some("latest".into()),
            ..arm64_spec(&env)
        };
        let dir = env.root.join("vms/t");
        let installers = crate::ipsw::dir();
        let mut steps = Vec::new();
        let given = on_file_system(&[(&env.root.join("vms"), "msdos")]);
        let e = create_with(
            spec.clone(),
            arm64(),
            &mut |p| steps.push(p.to_string()),
            &Fake::Large,
            &cancel,
        )
        .unwrap_err();
        assert_eq!(
            format!("{e:#}"),
            format!(
                "{} is on a FAT file system (msdos), which holds no file of 4 GB or more, and the \
                 VM's disk is 64 GB: put the VM on another file system (--dir)",
                paths::tilde(&dir)
            )
        );
        drop(given);
        let _given = on_file_system(&[(&installers, "vfat")]);
        let e = create_with(
            spec,
            arm64(),
            &mut |p| steps.push(p.to_string()),
            &Fake::Large,
            &cancel,
        )
        .unwrap_err();
        assert_eq!(
            format!("{e:#}"),
            format!(
                "{} is on a FAT file system (vfat), which holds no file of 4 GB or more, and the \
                 IPSW of macOS 27.2.1 (26B131) is 15 GB: move it to another file system for the \
                 download",
                paths::tilde(&installers)
            )
        );
        assert_eq!(steps, Vec::<String>::new());
        assert!(!dir.exists());
    }

    /// An arm64 create refuses a disk smaller or larger than its restore makes, naming the least or
    /// the largest, before the IPSW is downloaded or restored: it said no step, and the VM's
    /// directory is not there.
    #[test]
    fn an_arm64_create_refuses_a_disk_of_a_wrong_size_before_its_download() {
        let env = crate::testenv::Env::new("create-arm64-size");
        let cancel = std::sync::atomic::AtomicBool::new(false);
        for (size_mib, refused) in [
            (
                30 << 10,
                "a 30 GB disk is too small for macOS: give it at least 32 GB",
            ),
            (4 << 20, "a 4096 GB disk is too large: the largest disk"),
        ] {
            let spec = Spec {
                ipsw: Some("latest".into()),
                disk: Some(DiskSource::New { size_mib }),
                ..arm64_spec(&env)
            };
            let mut steps = Vec::new();
            let e = create_with(
                spec,
                arm64(),
                &mut |p| steps.push(p.to_string()),
                &Fake::Large,
                &cancel,
            )
            .unwrap_err();
            assert!(format!("{e:#}").contains(refused), "{e:#}");
            assert_eq!(steps, Vec::<String>::new());
            assert!(!env.root.join("vms/t").exists());
        }
    }

    /// A create refuses a new disk larger than QEMU opens, and not the largest it does.
    #[test]
    fn a_create_refuses_a_disk_larger_than_qemu_opens() {
        let env = crate::testenv::Env::new("create-size");
        let asked = |size_mib| {
            let spec = Spec {
                disk: Some(DiskSource::New { size_mib }),
                ..arm64_spec(&env)
            };
            let fits = check_disk_fits(&spec, &env.root.join("vms/t"), None);
            fits.map_err(|e| e.to_string()).is_err_and(|e| {
                e.ends_with(" disk is too large: the largest QEMU opens is 2097152 GB")
            })
        };
        assert!(!asked(2 << 30));
        assert!(asked((2 << 30) + 1) && asked(900_000 << 20));
    }

    /// A create with less memory than the macOS installer starts with is refused before the
    /// installer's download, whether reims-ctl downloads it or is given it.
    #[test]
    fn a_create_refuses_too_little_memory_for_the_installer_before_its_download() {
        use crate::host::{Arch, Os};
        let env = crate::testenv::Env::new("create-installer-memory");
        let host = Host {
            os: Os::Linux,
            arch: Arch::X86_64,
        };
        let download = Download {
            version: "tahoe".into(),
            offline: false,
        };
        let given = env.root.join("BaseSystem.img");
        for (macos, installer) in [(Some(download), None), (None, Some(given))] {
            let spec = Spec {
                dir: Some(env.root.join("vms/t")),
                profile: Some(Profile::Q35X86_64),
                disk: Some(DiskSource::New { size_mib: 64 << 10 }),
                memory_mib: Some(2560),
                macos,
                installer,
                ..Spec::new("t")
            };
            let mut steps = Vec::new();
            let e = create(spec, host, &mut |p| steps.push(p.to_string())).unwrap_err();
            assert_eq!(
                format!("{e:#}"),
                "a VM with a macOS installer needs at least 3 GB of memory, not 2560 MB, as macOS \
                 26's doesn't start with less"
            );
            assert_eq!(steps, Vec::<String>::new());
            assert!(!env.root.join("vms/t").exists());
        }
    }

    /// Settings no VM can be saved with are refused before the IPSW's download and its restore,
    /// after which the save would refuse them.
    #[test]
    fn a_create_refuses_wrong_settings_before_its_download() {
        let env = crate::testenv::Env::new("create-settings");
        let cancel = std::sync::atomic::AtomicBool::new(false);
        type Wrong<'a> = (&'a dyn Fn(&mut Spec), &'a str);
        let wrong: [Wrong; 4] = [
            (&|s| s.cpus = Some(0), "cpus must be 1 to 256, not 0"),
            (
                &|s| s.cpus = Some(17),
                "an arm64 VM takes at most 16 CPUs, not 17",
            ),
            (
                &|s| s.memory_mib = Some(1024),
                "memory must be at least 2 GB, not 1024 MB",
            ),
            (
                &|s| {
                    s.ssh_port = Some(2222);
                    s.forwards = vec![crate::vm::Forward::parse("tcp:127.0.0.1:2222-:22").unwrap()];
                },
                "host port tcp:2222 is forwarded twice, as the SSH port and as a forward",
            ),
        ];
        for (set, refused) in wrong {
            let mut spec = Spec {
                ipsw: Some("latest".into()),
                ..arm64_spec(&env)
            };
            set(&mut spec);
            let mut steps = Vec::new();
            let e = create_with(
                spec,
                arm64(),
                &mut |p| steps.push(p.to_string()),
                &Fake::Large,
                &cancel,
            )
            .unwrap_err();
            assert!(format!("{e:#}").contains(refused), "{e:#}");
            assert_eq!(steps, Vec::<String>::new());
            assert!(!env.root.join("vms/t").exists());
        }
    }

    /// The create names no step to run by hand after the restore: the VM's first start runs its
    /// first boot, which makes macOS's Data volume, and finishes it.
    #[test]
    fn an_arm64_create_names_no_step_by_hand() {
        let env = crate::testenv::Env::new("create-arm64-eacs");
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let mut steps = Vec::new();
        create_with(
            arm64_spec(&env),
            arm64(),
            &mut |p| steps.push(p.to_string()),
            &Fake::Succeeds,
            &cancel,
        )
        .unwrap();
        assert!(
            steps.contains(&"restored macOS 27.2.1 (26B131)".to_string()),
            "{steps:?}"
        );
        assert!(
            !steps
                .iter()
                .any(|s| s.contains("first boot") || s.contains("reims-restore")),
            "{steps:?}"
        );
        assert!(Registry::load().unwrap().open("t").is_ok());
    }

    #[test]
    fn an_arm64_vm_is_its_restored_disk_aux_and_ecid() {
        let env = crate::testenv::Env::new("create-arm64");
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let mut steps = Vec::new();
        let vm = create_with(
            arm64_spec(&env),
            arm64(),
            &mut |p| steps.push(p.to_string()),
            &Fake::Succeeds,
            &cancel,
        )
        .unwrap();
        assert_eq!(steps.first().map(String::as_str), Some("Restoring"));
        assert!(
            steps.contains(&"restored macOS 27.2.1 (26B131)".to_string()),
            "{steps:?}"
        );
        let dir = env.root.join("vms/t");
        assert!(!dir.join(CREATING).exists());
        let text = std::fs::read_to_string(dir.join(CONFIG_FILE)).unwrap();
        assert!(text.contains("profile = \"vmapple-arm64\""), "{text}");
        assert!(text.contains("disk = \"disk.img\""), "{text}");
        assert!(text.contains("disk_format = \"raw\""), "{text}");
        assert!(
            text.contains("[vmapple]\naux = \"aux.img\"\necid = \"0xc208f7eafebdc581\""),
            "{text}"
        );
        let saved = Registry::load().unwrap().open("t").unwrap();
        assert_eq!(saved.config, vm.config);
        assert_eq!(
            saved.config.vmapple.as_ref().unwrap().ecid,
            0xc208_f7ea_febd_c581
        );
        // Its serial number is its own, not QEMU's, which every VM without one shares.
        let serial = saved.config.vmapple.as_ref().unwrap().serial.as_deref();
        assert!(serial.unwrap().starts_with("REIMS"), "{serial:?}");
        assert_eq!(saved.config.graphics, Some(Graphics::ReimsVgpu));
        // It starts: on a Mac, whose start needs no /dev/kvm, the restore's files are what it
        // needs.
        let mac = Host {
            os: crate::host::Os::Mac,
            arch: crate::host::Arch::Aarch64,
        };
        crate::runtime::preflight(&saved, mac).unwrap();
    }

    /// The spec of a VM made of UTM's `dir`.
    fn utm_spec(env: &crate::testenv::Env, dir: &Path) -> Spec {
        Spec {
            dir: Some(env.root.join("vms/t")),
            disk: Some(DiskSource::Existing {
                path: dir.to_path_buf(),
                mode: ImportMode::Copy,
            }),
            ..Spec::new("t")
        }
    }

    /// The copy of a VM of UTM's has its disk's holes also where the host's file system makes no
    /// clones, as NTFS and ext4 make none.
    #[test]
    fn a_vm_of_utms_copied_in_full_keeps_its_holes() {
        let env = crate::testenv::Env::new("create-arm64-utm-holes");
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let dir = env.root.join("Mac.utm");
        crate::import::testkit::utm(&dir, &reims_restore::import::testkit::Made::default());
        let progress = &mut |_: &str| {};
        let make = || {
            create_with(
                utm_spec(&env, &dir),
                arm64(),
                progress,
                &Fake::Large,
                &cancel,
            )
        };
        let vm = copy::all_in_full(make).unwrap();
        crate::import::testkit::has_holes(&vm.dir.join(VMAPPLE_DISK));
    }

    /// UTM's VM, given as the disk, makes an arm64 VM of its own on any host that runs one: with
    /// UTM's ECID, the network address macOS knows, and copies of its disk and auxiliary storage that can be
    /// written though the originals can't. Those are as they were, times and all, and no step says
    /// the ECID.
    #[test]
    fn a_vm_of_utms_is_copied_and_left_as_it_was() {
        use reims_restore::import::testkit::{ECID, Made};
        let env = crate::testenv::Env::new("create-arm64-utm");
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let dir = env.root.join("Mac.utm");
        crate::import::testkit::utm(&dir, &Made::default());
        let data = dir.join("Data");
        let files = [
            data.join(crate::import::testkit::DISK),
            data.join("AuxiliaryStorage"),
            dir.join("config.plist"),
        ];
        let set_readonly = |f: &Path, readonly| {
            let mut mode = std::fs::metadata(f).unwrap().permissions();
            mode.set_readonly(readonly);
            std::fs::set_permissions(f, mode).unwrap();
        };
        let state = || {
            files.each_ref().map(|f| {
                let m = std::fs::metadata(f).unwrap();
                (m.len(), m.modified().unwrap(), m.permissions().readonly())
            })
        };
        let listed = || {
            let names = [&dir, &data].map(|d| {
                let mut names: Vec<_> = (std::fs::read_dir(d).unwrap())
                    .map(|f| f.unwrap().file_name())
                    .collect();
                names.sort();
                names
            });
            names.concat()
        };
        for f in &files {
            set_readonly(f, true);
        }
        let (before, names) = (state(), listed());
        let small = files[1..].iter().map(|f| std::fs::read(f).unwrap());
        let small: Vec<Vec<u8>> = small.collect();
        let linux = |arch| Host {
            os: crate::host::Os::Linux,
            arch,
        };
        for host in [arm64(), linux(crate::host::Arch::X86_64)] {
            let mut steps = Vec::new();
            let progress = &mut |s: &str| steps.push(s.to_string());
            let spec = utm_spec(&env, &dir);
            create_with(spec, host, progress, &Fake::Large, &cancel).unwrap();
            let vm = Registry::load().unwrap().open("t").unwrap();
            assert_eq!(vm.config.profile, Profile::VmappleArm64);
            let apple = vm.config.vmapple.as_ref().unwrap();
            assert_eq!(apple.ecid, ECID);
            assert!(apple.serial.as_deref().unwrap().starts_with("REIMS"));
            assert_eq!(vm.config.network.mac, "5a:94:ef:0a:0b:0c");
            assert_eq!(vm.config.graphics, Some(Graphics::ReimsVgpu));
            let has = |s: &str| steps.iter().any(|step| step == s);
            assert!(has("the VM has macOS 26.6.2 (25G83)"), "{steps:?}");
            assert!(has(UPDATE_THERE) && !has(NEW_ADDRESS), "{steps:?}");
            let said = steps.join("\n").to_lowercase();
            for ecid in [format!("{ECID:x}"), ECID.to_string()] {
                assert!(!said.contains(&ecid), "{steps:?}");
            }
            crate::import::testkit::has_holes(&vm.dir.join(VMAPPLE_DISK));
            // Its parts are its own, which it writes, and macOS starts from them.
            let ours = crate::import::Parts::of(&vm.dir).unwrap_err();
            assert!(format!("{ours:#}").contains("already"), "{ours:#}");
            for f in [VMAPPLE_DISK, VMAPPLE_AUX] {
                let mut options = std::fs::OpenOptions::new();
                options.write(true).open(vm.dir.join(f)).unwrap();
            }
            assert_eq!(std::fs::read(vm.dir.join(VMAPPLE_AUX)).unwrap(), small[0]);
            let identifier = vm.dir.join(reims_restore::pipeline::MACHINE_IDENTIFIER);
            let identifier = std::fs::read(identifier).unwrap();
            assert_eq!(reims_restore::import::ecid(&identifier).unwrap(), ECID);
            let disk = std::fs::File::open(vm.dir.join(VMAPPLE_DISK)).unwrap();
            assert!(!reims_restore::own_patches::needed(std::sync::Arc::new(disk)).unwrap());
            assert_eq!((state(), listed()), (before, names.clone()));
            for (f, was) in files[1..].iter().zip(&small) {
                assert!(std::fs::read(f).unwrap() == *was, "{}", f.display());
            }
            crate::cli::delete_vm("t", false).unwrap();
        }
        for f in &files {
            set_readonly(f, false);
        }
    }

    /// A copied VM whose disk tells no network address gets one of reims-ctl's, and the create says
    /// so; one whose address was given gets that, and nothing is said of it.
    #[test]
    fn a_vm_of_utms_without_a_known_address_gets_a_new_one() {
        use reims_restore::import::testkit::Made;
        let env = crate::testenv::Env::new("create-arm64-utm-mac");
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let dir = env.root.join("Mac.utm");
        let made = Made {
            mac: None,
            ..Made::default()
        };
        crate::import::testkit::utm(&dir, &made);
        for given in [None, Some("52:54:00:01:02:03")] {
            let mut spec = utm_spec(&env, &dir);
            spec.mac = given.map(String::from);
            let mut steps = Vec::new();
            let progress = &mut |s: &str| steps.push(s.to_string());
            let vm = create_with(spec, arm64(), progress, &Fake::Large, &cancel).unwrap();
            let mac = vm.config.network.mac;
            assert_eq!(given.is_none(), steps.iter().any(|s| s == NEW_ADDRESS));
            assert!(mac.starts_with("52:54:00:"), "{mac}");
            assert!(given.is_none_or(|g| g == mac), "{mac}");
            crate::cli::delete_vm("t", false).unwrap();
        }
    }

    /// A VM of UTM's whose disk is an ASIF image gets a raw disk that reads the same, and takes no
    /// more room than its data.
    #[test]
    fn a_vm_of_utms_in_asif_gets_a_raw_disk() {
        use reims_restore::import::testkit::Made;
        use reims_restore::source::ReadAt as _;
        let env = crate::testenv::Env::new("create-arm64-utm-asif");
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let dir = env.root.join("Mac.utm");
        crate::import::testkit::utm(&dir, &Made::default());
        crate::import::testkit::make_sparse(&dir);
        let mut steps = Vec::new();
        let progress = &mut |s: &str| steps.push(s.to_string());
        let spec = utm_spec(&env, &dir);
        let vm = create_with(spec, arm64(), progress, &Fake::Large, &cancel).unwrap();
        let done = format!("copying {}: 100% of ", crate::import::testkit::DISK);
        assert!(steps.iter().any(|s| s.starts_with(&done)), "{steps:?}");
        let image = dir.join("Data").join(crate::import::testkit::DISK);
        let theirs = std::fs::File::open(image).unwrap();
        let theirs = reims_restore::asif::Asif::open(theirs).unwrap();
        let ours = std::fs::File::open(vm.dir.join(VMAPPLE_DISK)).unwrap();
        assert_eq!(theirs.len(), ours.metadata().unwrap().len());
        let ranges = theirs.ranges().unwrap();
        crate::import::testkit::has_holes(&vm.dir.join(VMAPPLE_DISK));
        for (from, to) in ranges {
            let (mut a, mut b) = (vec![0; (to - from) as usize], vec![1; (to - from) as usize]);
            theirs.read_exact_at(from, &mut a).unwrap();
            ours.read_exact_at(from, &mut b).unwrap();
            assert!(a == b, "the bytes from {from} to {to}");
        }
    }

    /// What can't be made of another app's VM is refused before a file of the new one is written.
    #[test]
    fn a_vm_of_utms_that_cant_be_taken_leaves_nothing() {
        use reims_restore::import::testkit::{Made, encrypt};
        let env = crate::testenv::Env::new("create-arm64-utm-refused");
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let dir = env.root.join("Mac.utm");
        crate::import::testkit::utm(&dir, &Made::default());
        let disk = dir.join("Data").join(crate::import::testkit::DISK);
        let refused = |set: &dyn Fn(&mut Spec), says: &str| {
            let mut spec = utm_spec(&env, &dir);
            set(&mut spec);
            let mut steps = Vec::new();
            let progress = &mut |s: &str| steps.push(s.to_string());
            let e = create_with(spec, arm64(), progress, &Fake::Large, &cancel).unwrap_err();
            assert!(format!("{e:#}").contains(says), "{e:#}");
            assert_eq!(steps, Vec::<String>::new());
            assert!(!env.root.join("vms/t").exists());
        };
        let given = |path: &Path, mode| {
            let path = path.to_path_buf();
            Some(DiskSource::Existing { path, mode })
        };
        refused(
            &|s| s.disk = given(&dir, ImportMode::InPlace),
            "leave out --disk-mode",
        );
        refused(
            &|s| {
                s.profile = Some(Profile::VmappleArm64);
                s.disk = given(&disk, ImportMode::Copy);
            },
            "give the folder of the whole VM, such as Mac.utm",
        );
        refused(
            &|s| {
                s.profile = Some(Profile::VmappleArm64);
                s.disk = given(&dir.join("none"), ImportMode::Copy);
            },
            "does not exist",
        );
        refused(
            &|s| s.installer = Some(disk.clone()),
            "the VM has its macOS",
        );
        refused(
            &|s| s.graphics = Some(Graphics::VmwareSvga),
            "no choice of graphics",
        );
        encrypt(&disk);
        refused(&|_| {}, "FileVault");
    }

    /// Another app's VM that starts between the look at it and its disk's copy is found out in the
    /// copy, which goes.
    #[test]
    fn a_vm_of_utms_that_starts_while_it_is_copied_is_refused() {
        use reims_restore::import::testkit::{Made, run};
        let env = crate::testenv::Env::new("create-arm64-utm-starts");
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let dir = env.root.join("Mac.utm");
        crate::import::testkit::utm(&dir, &Made::default());
        let disk = dir.join("Data").join(crate::import::testkit::DISK);
        let progress = &mut |s: &str| {
            if s.starts_with("copying ") && s.ends_with(crate::import::testkit::DISK) {
                run(&disk);
            }
        };
        let spec = utm_spec(&env, &dir);
        let e = create_with(spec, arm64(), progress, &Fake::Large, &cancel).unwrap_err();
        let e = format!("{e:#}");
        assert!(e.contains("is running, or was not shut down"), "{e}");
        assert!(!env.root.join("vms/t").exists());
        assert!(Registry::load().unwrap().open("t").is_err());
    }

    /// An arm64 Linux host whose CPU has no pointer authentication is refused before anything is
    /// downloaded or restored, and no VM is left; one that has it makes the VM.
    #[test]
    fn an_arm64_create_refuses_a_cpu_without_pointer_authentication() {
        use crate::host::tests::{ARMV8_2, ARMV9, with_arm64_features};
        let env = crate::testenv::Env::new("create-arm64-cpu");
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let made = |features: &str| {
            let mut said = Vec::new();
            let made = with_arm64_features(features, || {
                let progress = &mut |s: &str| said.push(s.to_string());
                create_with(
                    arm64_spec(&env),
                    arm64(),
                    progress,
                    &Fake::Succeeds,
                    &cancel,
                )
            });
            (made, said)
        };
        let (without, said) = made(ARMV8_2);
        let e = format!("{:#}", without.unwrap_err());
        assert!(e.contains("pointer authentication"), "{e}");
        assert_eq!(said, Vec::<String>::new());
        assert!(!env.root.join("vms/t").exists());
        made(ARMV9).0.unwrap();
    }

    /// On Linux and Windows on x86-64, whose default is an x86-64 VM, an IPSW makes an arm64 one,
    /// which runs there on TCG.
    #[test]
    fn an_ipsw_makes_an_arm64_vm_on_x86_64_linux_and_windows() {
        let env = crate::testenv::Env::new("create-arm64-x86");
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let linux = Host {
            os: crate::host::Os::Linux,
            arch: crate::host::Arch::X86_64,
        };
        let vm = create_with(
            arm64_spec(&env),
            linux,
            &mut |_| {},
            &Fake::Succeeds,
            &cancel,
        )
        .unwrap();
        assert_eq!(vm.config.profile, Profile::VmappleArm64);
        let windows = Host {
            os: crate::host::Os::Windows,
            arch: crate::host::Arch::X86_64,
        };
        let mut spec = arm64_spec(&env);
        spec.name = "w".into();
        spec.dir = Some(env.root.join("vms/w"));
        let vm = create_with(spec, windows, &mut |_| {}, &Fake::Succeeds, &cancel).unwrap();
        assert_eq!(vm.config.profile, Profile::VmappleArm64);
    }

    /// A restore that finds its IPSW damaged says how to download it again where reims-ctl
    /// downloaded it, as the next create takes the same file; one the user gave is the user's.
    #[test]
    fn a_damaged_download_is_named_with_the_way_to_a_new_one() {
        let env = crate::testenv::Env::new("create-arm64-damaged");
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let mut spec = arm64_spec(&env);
        let e = create_with(spec.clone(), arm64(), &mut |_| {}, &Fake::Damaged, &cancel);
        let damaged = "Firmware/a.im4p's CRC-32 is 00000001: the IPSW is damaged";
        assert_eq!(format!("{:#}", e.unwrap_err()), damaged);
        spec.ipsw = Some("latest".into());
        let e = create_with(spec, arm64(), &mut |_| {}, &Fake::Damaged, &cancel);
        assert_eq!(
            format!("{:#}", e.unwrap_err()),
            format!(
                "{damaged}\nDelete the damaged download with reims-ctl downloads delete \
                 UniversalMac_27.2.1_26B131_Restore.ipsw, and create the VM again: that downloads \
                 it anew"
            )
        );
    }

    /// A failed or stopped restore leaves no VM: its directory goes, with what the restore wrote,
    /// and the registry doesn't list it.
    #[test]
    fn a_failed_or_stopped_restore_leaves_nothing() {
        let env = crate::testenv::Env::new("create-arm64-fail");
        let dir = env.root.join("vms/t");
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let e = create_with(
            arm64_spec(&env),
            arm64(),
            &mut |_| {},
            &Fake::Fails,
            &cancel,
        )
        .unwrap_err();
        // It names the log where it is kept, not in the directory that went.
        let kept = paths::tilde(&restore::logs_dir().join("t").join(restore::LOG));
        assert_eq!(
            format!("{e:#}"),
            format!(
                "the restore failed: its log is {kept}: Apple's TSS doesn't sign this build for \
                 VirtualMac2,1\nThe restore's log is kept in {kept}"
            )
        );
        assert!(!dir.exists());
        assert!(Registry::load().unwrap().find("t").is_none());
        assert_eq!(restore::RUNNING.now(), 0);
        // Its log is kept out of the VM's directory.
        let kept = env.root.join("cache/reims-ctl/restore/logs/t/restore.log");
        assert_eq!(std::fs::read(&kept).unwrap(), b"what the restore did");

        let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop = {
            let cancel = cancel.clone();
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(50));
                cancel.store(true, std::sync::atomic::Ordering::SeqCst);
            })
        };
        let e = create_with(
            arm64_spec(&env),
            arm64(),
            &mut |_| {},
            &Fake::WaitsForCancel,
            &cancel,
        )
        .unwrap_err();
        stop.join().unwrap();
        assert_eq!(
            format!("{e:#}"),
            "the restore was stopped, and t was not made"
        );
        assert!(!dir.exists());
        assert!(Registry::load().unwrap().find("t").is_none());

        // An empty directory given for it stays, emptied.
        std::fs::create_dir_all(&dir).unwrap();
        create_with(
            arm64_spec(&env),
            arm64(),
            &mut |_| {},
            &Fake::Fails,
            &cancel,
        )
        .unwrap_err();
        assert!(dir.is_dir());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
    }

    /// `latest` downloads the current IPSW into the installers directory first, then restores
    /// it; a stopped download makes no VM.
    #[test]
    fn latest_is_downloaded_then_restored() {
        let env = crate::testenv::Env::new("create-arm64-latest");
        let dir = env.root.join("vms/t");
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let mut steps = Vec::new();
        create_with(
            Spec {
                ipsw: Some("latest".into()),
                ..arm64_spec(&env)
            },
            arm64(),
            &mut |p| steps.push(p.to_string()),
            &Fake::Succeeds,
            &cancel,
        )
        .unwrap();
        let i = |s: &str| steps.iter().position(|p| p == s).unwrap();
        assert!(
            i("Downloading macOS 27.2.1 (26B131): 100%") < i("Restoring"),
            "{steps:?}"
        );
        assert!(
            crate::ipsw::dir()
                .join("UniversalMac_27.2.1_26B131_Restore.ipsw")
                .is_file()
        );
        assert!(dir.join("vm.toml").is_file());

        let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop = {
            let cancel = cancel.clone();
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(50));
                cancel.store(true, std::sync::atomic::Ordering::SeqCst);
            })
        };
        let e = create_with(
            Spec {
                name: "u".into(),
                dir: Some(env.root.join("vms/u")),
                ipsw: Some("latest".into()),
                ..arm64_spec(&env)
            },
            arm64(),
            &mut |_| {},
            &Fake::StopsDownloading,
            &cancel,
        )
        .unwrap_err();
        stop.join().unwrap();
        assert_eq!(
            format!("{e:#}"),
            "the download was stopped, and u was not made: the next create of macOS 27.2.1 \
             (26B131) continues the download"
        );
        assert!(!env.root.join("vms/u").exists());
        assert!(Registry::load().unwrap().find("u").is_none());
        assert_eq!(restore::RUNNING.now(), 0);
    }

    /// What an arm64 create needs is checked before its directory is made.
    #[test]
    fn an_arm64_create_checks_its_ipsw_and_options_first() {
        let env = crate::testenv::Env::new("create-arm64-checks");
        let dir = env.root.join("vms/t");
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let fails = |spec: Spec| {
            let e = create_with(spec, arm64(), &mut |_| {}, &Fake::Succeeds, &cancel).unwrap_err();
            assert!(!dir.exists(), "{e:#}");
            format!("{e:#}")
        };
        let e = fails(Spec {
            ipsw: None,
            ..arm64_spec(&env)
        });
        assert!(e.contains("give one with --ipsw"), "{e}");
        let e = fails(Spec {
            ipsw: Some(env.root.join("missing.ipsw").display().to_string()),
            ..arm64_spec(&env)
        });
        assert!(e.contains("missing.ipsw does not exist"), "{e}");
        let e = fails(Spec {
            installer: Some(env.root.join("BaseSystem.img")),
            ..arm64_spec(&env)
        });
        assert!(e.contains("for x86-64 VMs"), "{e}");
        let e = fails(Spec {
            disk: Some(DiskSource::Existing {
                path: env.root.join("disk.img"),
                mode: ImportMode::Copy,
            }),
            ..arm64_spec(&env)
        });
        assert!(e.contains("give --ipsw or --disk, not both"), "{e}");
        // An IPSW makes no x86-64 VM, and an Intel Mac runs no arm64 one.
        let x86 = Host {
            os: crate::host::Os::Linux,
            arch: crate::host::Arch::X86_64,
        };
        let q35 = Spec {
            profile: Some(Profile::Q35X86_64),
            ..arm64_spec(&env)
        };
        let e = create_with(q35, x86, &mut |_| {}, &Fake::Succeeds, &cancel)
            .unwrap_err()
            .to_string();
        assert!(e.starts_with("an IPSW makes an arm64 VM"), "{e}");
        let intel_mac = Host {
            os: crate::host::Os::Mac,
            arch: crate::host::Arch::X86_64,
        };
        let e = create_with(
            arm64_spec(&env),
            intel_mac,
            &mut |_| {},
            &Fake::Succeeds,
            &cancel,
        )
        .unwrap_err()
        .to_string();
        assert_eq!(e, crate::host::UNSUPPORTED);
        assert!(!dir.exists());
    }

    /// On Linux the qemu-img a copy runs ([`convert_told`]) ends when reims-ctl is killed
    /// (SIGKILL) while it copies: one left running would go on writing a copy no start takes,
    /// holding its source's lock, so that the next start's QEMU could not lock the disk. The test
    /// runs itself again as that reims-ctl, copying 32 MiB at the 1 MiB/s `-r` sets, kills it once
    /// its qemu-img runs, and gives that qemu-img 10 s to end.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_copy_s_qemu_img_ends_when_reims_ctl_is_killed() {
        const DIR: &str = "REIMS_CTL_TEST_KILLED_COPY_DIR";
        const IMG: &str = "REIMS_CTL_TEST_KILLED_COPY_IMG";
        if let (Some(dir), Some(img)) = (std::env::var_os(DIR), std::env::var_os(IMG)) {
            // The reims-ctl the test kills: it copies until then.
            let dir = PathBuf::from(dir);
            let args = ["convert", "-p", "-f", "raw", "-O", "qcow2", "-r", "1M"];
            let (src, dst) = (dir.join("src.raw"), dir.join("copy.qcow2"));
            let _ = convert_told(
                Path::new(&img),
                &args,
                &src,
                &dst,
                "copying",
                "",
                &mut |_| {},
                &|| true,
            );
            return;
        }
        // A process's command, and its fields from the state on (state, parent, ..., the start
        // time 19th), from /proc/PID/stat, whose command may hold spaces and parentheses.
        fn stat(pid: u32) -> Option<(String, Vec<String>)> {
            let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
            let (head, rest) = stat.rsplit_once(") ")?;
            let comm = head.split_once(" (")?.1.to_string();
            Some((comm, rest.split(' ').map(str::to_string).collect()))
        }
        let test = "a_copy_s_qemu_img_ends_when_reims_ctl_is_killed";
        let env = crate::testenv::Env::new("killed-copy");
        let Some(img) = crate::testenv::qemu_img_for(&env, test) else {
            return;
        };
        // Not zeros, which a copy skips: half a minute at 1 MiB/s.
        let bytes: Vec<u8> = (0..32u32 << 20).map(|i| (i % 251) as u8 | 1).collect();
        std::fs::write(env.root.join("src.raw"), bytes).unwrap();
        let name = format!("create::tests::{test}");
        let mut reims_ctl = Command::new(std::env::current_exe().unwrap())
            .args([name.as_str(), "--exact", "--test-threads=1"])
            .env(DIR, &env.root)
            .env(IMG, &img)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let me = reims_ctl.id().to_string();
        let deadline = Instant::now() + Duration::from_secs(10);
        let pid = 'found: loop {
            for entry in std::fs::read_dir("/proc").unwrap().flatten() {
                let pid: u32 = entry.file_name().to_string_lossy().parse().unwrap_or(0);
                let Some((comm, fields)) = stat(pid) else {
                    continue;
                };
                if comm == "qemu-img" && fields[1] == me {
                    break 'found pid;
                }
            }
            if let Some(status) = reims_ctl.try_wait().unwrap() {
                panic!("the copying reims-ctl ended first, {status}");
            }
            if Instant::now() >= deadline {
                let _ = reims_ctl.kill();
                panic!("its qemu-img did not start in 10 s");
            }
            std::thread::sleep(Duration::from_millis(20));
        };
        let started = stat(pid).expect("its qemu-img runs").1[19].clone();
        // SIGKILL, as a crash or `kill -9` ends reims-ctl.
        reims_ctl.kill().unwrap();
        reims_ctl.wait().unwrap();
        // It runs while its pid is still its own (the same start time) and it is no zombie.
        let runs = || match stat(pid) {
            Some((_, f)) => f[19] == started && f[0] != "Z" && f[0] != "X",
            None => false,
        };
        let deadline = Instant::now() + Duration::from_secs(10);
        while runs() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(50));
        }
        let ran_on = runs();
        if ran_on {
            // SAFETY: kill(2) on the pid of the qemu-img this test started.
            unsafe { libc::kill(pid as i32, libc::SIGKILL) };
        }
        assert!(!ran_on, "qemu-img {pid} ran on after reims-ctl was killed");
    }

    /// A create that a turn's step stops: what it makes a VM of, and what the VM then holds.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(crate) enum Making {
        /// A new disk, its installer used where it is, and an OpenCore image that reims-util makes.
        New,
        /// A copy of a disk, and of an OpenCore image with its firmware.
        Copied,
        /// A disk converted to qcow2, and an installer to a raw image.
        #[cfg(unix)]
        Converted,
        /// A restored arm64 macOS.
        Restored,
    }

    /// What `making` makes the VM `t` of, in `env`, and the host it is made on.
    pub(crate) fn spec_of(making: Making, env: &crate::testenv::Env) -> (Spec, Host) {
        use crate::opencore::tests::{image, plist, qcow2};
        if making == Making::Restored {
            return (arm64_spec(env), arm64());
        }
        let bin = env.root.join("bin");
        std::fs::create_dir_all(&bin).unwrap();
        env.set("REIMS_CTL_QEMU", bin.join("qemu-system-x86_64"));
        // One that doesn't run: a disk is then what its first bytes say.
        for img in ["qemu-img", "qemu-img.exe"] {
            std::fs::write(bin.join(img), b"").unwrap();
        }
        let disk = env.root.join("theirs.img");
        std::fs::write(&disk, b"their disk").unwrap();
        let mut spec = existing("t", &env.root.join("vms/t"), &disk, ImportMode::Copy);
        spec.opencore = Some(given_opencore(env));
        match making {
            Making::New => {
                let made = env.root.join("made.qcow2");
                std::fs::write(&made, qcow2(&image(plist("").as_bytes()))).unwrap();
                let script = format!(
                    "#!/bin/sh\nwhile [ \"$1\" != -o ]; do shift; done\n\
                     cp {made} \"$2\"\nd=$(dirname \"$2\")\n\
                     printf code > \"$d/OVMF_CODE.fd\"\nprintf vars > \"$d/OVMF_VARS.fd\"\n\
                     echo '{{\"event\":\"done\",\"result\":{{}}}}'\n",
                    made = crate::testenv::sh(&made),
                );
                let util = crate::testenv::program(&env.root.join("reims-util"), &script);
                env.set("REIMS_CTL_UTIL", &util);
                let installer = env.root.join("installer.img");
                std::fs::write(&installer, b"a raw installer").unwrap();
                spec.disk = Some(DiskSource::New { size_mib: 1 << 10 });
                spec.opencore = None;
                spec.installer = Some(installer);
            }
            Making::Copied => {}
            #[cfg(unix)]
            Making::Converted => {
                std::fs::remove_file(bin.join("qemu-img")).unwrap();
                let q = fake_qemu_img(env);
                std::fs::write(&q.info, info("vdi")).unwrap();
                let dmg = env.root.join("Install.dmg");
                let mut udif = vec![0u8; 4096];
                udif[4096 - 512..4096 - 508].copy_from_slice(b"koly");
                std::fs::write(&dmg, &udif).unwrap();
                spec.installer = Some(dmg);
            }
            Making::Restored => unreachable!(),
        }
        (spec, linux_x86_64())
    }

    /// A create says that it makes the disk once it does, and not where no QEMU is installed
    #[test]
    fn a_create_with_no_qemu_does_not_say_that_it_makes_the_disk() {
        for there in [true, false] {
            let env = crate::testenv::Env::new("create-no-qemu");
            let (spec, host) = spec_of(Making::New, &env);
            if !there {
                for img in ["qemu-img", "qemu-img.exe"] {
                    std::fs::remove_file(env.root.join("bin").join(img)).unwrap();
                }
            }
            let mut said = Vec::new();
            let say = &mut |s: &str| said.push(s.to_string());
            let made = create_with(spec, host, say, &Fake::Succeeds, &false.into());
            assert_eq!(made.is_ok(), there);
            assert_eq!(
                said.iter().any(|s| s == "creating the disk"),
                there,
                "{said:?}"
            );
        }
    }

    /// What is wrong with the VM `t`, which a create ended with in `dir`: None where it is on the
    /// list, and holds all that `making` makes and nothing else.
    fn wrong_with_t(making: Making, dir: &Path) -> Option<String> {
        let vm = match Registry::load().unwrap().open("t") {
            Ok(vm) => vm,
            Err(e) => return Some(format!("{e:#}")),
        };
        let mut there: Vec<String> = (std::fs::read_dir(dir).unwrap())
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|n| !n.starts_with(".reims-ctl-held-by") && n != crate::hold::LOCK)
            .collect();
        there.sort();
        let files: &[&str] = match making {
            Making::New => &[
                "OVMF_CODE.fd",
                "OVMF_VARS.fd",
                "disk.qcow2",
                "opencore.qcow2",
            ],
            Making::Copied => &["OVMF_CODE.fd", "OVMF_VARS.fd", "disk.img", "opencore.qcow2"],
            #[cfg(unix)]
            Making::Converted => &[
                "OVMF_CODE.fd",
                "OVMF_VARS.fd",
                "disk.qcow2",
                "installer.img",
                "opencore.qcow2",
            ],
            Making::Restored => &["aux.img", "config.cpio", "disk.img"],
        };
        let mut should: Vec<&str> = files.iter().copied().chain([CONFIG_FILE]).collect();
        should.sort_unstable();
        if there != should {
            return Some(format!("it holds {there:?}"));
        }
        let empty = |f: &&&str| std::fs::metadata(dir.join(f)).unwrap().len() == 0;
        if let Some(f) = files.iter().find(empty) {
            return Some(format!("its {f} is empty"));
        }
        if making == Making::Copied && std::fs::read(vm.disk()).unwrap() != b"their disk" {
            return Some("its disk is another".into());
        }
        let q = vm.config.q35.as_ref()?;
        let read = opencore::Config::read(&vm.path(&q.opencore), q.opencore_format);
        read.err().map(|e| format!("its OpenCore image: {e:#}"))
    }

    /// A create of which a step is refused either makes the VM whole, or says why not and leaves
    /// nothing of it: neither on the list nor on the disk, where up to 26 GB would be that nothing
    /// names. One that is cut off, as by a kill, may leave files, which the next create of the VM
    /// takes away. Either way that next create makes the VM, and what it is made of stays.
    fn a_create_refused_or_cut_off_at_any_step_makes_a_vm_or_leaves_none(turns: Turns) {
        let mut bad = Vec::new();
        for making in [
            Making::New,
            Making::Copied,
            #[cfg(unix)]
            Making::Converted,
            Making::Restored,
        ] {
            let cancel = std::sync::atomic::AtomicBool::new(false);
            let create = |env: &crate::testenv::Env| {
                let (spec, host) = spec_of(making, env);
                create_with(spec, host, &mut |_| {}, &Fake::Succeeds, &cancel)
            };
            let env = std::cell::RefCell::new(None);
            let run = |turn: &steps::Turn| {
                drop(env.take());
                let made = crate::testenv::Env::new("create-steps");
                let (spec, host) = spec_of(making, &made);
                let mut said = Vec::new();
                let answer = turn.run(|| {
                    let say = &mut |s: &str| said.push(s.to_string());
                    create_with(spec, host, say, &Fake::Succeeds, &cancel)
                });
                env.replace(Some(made));
                (answer.map(|_| ()).map_err(|e| format!("{e:#}")), said)
            };
            let look = |(answer, said): (Result<(), String>, Vec<String>), step: &str| {
                let at = format!("{making:?}, {step}: {answer:?}");
                let env = env.borrow();
                let env = env.as_ref().unwrap();
                let dir = env.root.join("vms/t");
                let listed = Registry::load().unwrap().find("t").is_some();
                let wrong = wrong_with_t(making, &dir);
                match &answer {
                    Ok(()) => {
                        if let Some(wrong) = &wrong
                            && !said
                                .iter()
                                .any(|s| s.contains("was left in the VM's directory"))
                        {
                            bad.push(format!("{at}: {wrong}"));
                        }
                        return;
                    }
                    Err(_) if turns.cut => {}
                    // A made VM stays, and what to do is said.
                    Err(e) if !listed && e.contains("the same create again") => {}
                    Err(_) if listed || dir.exists() => {
                        let left = std::fs::read_dir(&dir).map(|d| d.count());
                        bad.push(format!("{at}: listed: {listed}, left: {left:?}"));
                    }
                    Err(_) => {}
                }
                if wrong.is_some() {
                    let again = create(env).map(|_| ()).map_err(|e| format!("{e:#}"));
                    if let Some(wrong) = wrong_with_t(making, &dir) {
                        bad.push(format!("{at}: the next create: {again:?}: {wrong}"));
                    }
                }
                if std::fs::read(env.root.join("theirs.img")).is_ok_and(|b| b != b"their disk") {
                    bad.push(format!("{at}: their disk is another"));
                }
            };
            let steps = turns.take(run, look);
            assert!(steps.len() * turns.of > 8, "{making:?}: {steps:#?}");
        }
        assert!(bad.is_empty(), "{} findings: {bad:#?}", bad.len());
    }
    crate::testenv::share_turns!(
        a_create_refused_or_cut_off_at_any_step_makes_a_vm_or_leaves_none,
        "write .reims-ctl-creating"
    );

    /// A VM `t` that a create made of `making`, stopped before it was on the list.
    fn made_and_not_listed(making: Making, env: &crate::testenv::Env) -> (PathBuf, Spec, Host) {
        let (spec, host) = spec_of(making, env);
        create_with(
            spec.clone(),
            host,
            &mut |_| {},
            &Fake::Succeeds,
            &false.into(),
        )
        .unwrap();
        let macos = (making == Making::Restored).then_some("27.2.1 (26B131)");
        let dir = unlist(&spec, macos);
        (dir, spec, host)
    }

    /// Leaves the one VM there is, made of `spec` with the release `macos`, as its create does that
    /// is stopped before it puts it on the list, and returns its directory.
    pub(crate) fn unlist(spec: &Spec, macos: Option<&str>) -> PathBuf {
        let dir = Registry::load().unwrap().open(&spec.name).unwrap().dir;
        let taken = Claim {
            made: true,
            marker: std::fs::File::create(dir.join(CREATING)).unwrap(),
        };
        let profile = spec.profile.unwrap_or(Profile::VmappleArm64);
        taken.say(&asked_for(spec, profile), macos).unwrap();
        Registry::default().save().unwrap();
        dir
    }

    /// The create of a VM that an earlier one made, stopped before it put it on the list, puts it
    /// there and makes nothing anew. One that asks for something else puts it there too, but fails,
    /// naming what is there: a script that goes on would take it for the VM it asked for. Its files
    /// stay as they are either way.
    #[test]
    fn a_vm_a_stopped_create_made_is_put_on_the_list_by_the_next() {
        for making in [Making::Copied, Making::Restored] {
            for other in [false, true] {
                let env = crate::testenv::Env::new("create-finished");
                let (dir, mut spec, host) = made_and_not_listed(making, &env);
                let disk = Vm::load(&dir).unwrap().disk();
                std::fs::write(&disk, b"what macOS wrote since").unwrap();
                if other {
                    spec.memory_mib = Some(12 << 10);
                }
                let mut said = Vec::new();
                let say = &mut |s: &str| said.push(s.to_string());
                let made = create_with(spec, host, say, &Fake::Fails, &false.into());
                match made {
                    Ok(vm) => assert!(!other && vm.name() == "t"),
                    Err(e) => {
                        let e = format!("{e:#}");
                        let kind = match making {
                            Making::Restored => "an arm64 VM of macOS 27.2.1 (26B131)",
                            _ => "an x86-64 VM",
                        };
                        assert!(other, "{e}");
                        for part in [kind, "on the list now", "reims-ctl delete t deletes"] {
                            assert!(e.contains(part), "{part}: {e}");
                        }
                    }
                }
                assert_eq!(said.iter().any(|s| s == FINISHED), !other, "{said:?}");
                assert_eq!(wrong_with_its_files(&dir), None);
                assert_eq!(std::fs::read(&disk).unwrap(), b"what macOS wrote since");
            }
        }
    }

    /// Whether `t` is on the list and its marker is gone.
    fn wrong_with_its_files(dir: &Path) -> Option<String> {
        let listed = Registry::load().unwrap().open("t").map(|_| ());
        let marked = dir.join(CREATING).exists();
        (listed.is_err() || marked).then(|| format!("{listed:?}, marked: {marked}"))
    }

    /// An arm64 VM that a stopped create made is put on the list without a configuration of its own
    /// for the firmware: a copy of another app's VM never has one, and the start of a restored one
    /// makes it again
    #[test]
    fn an_arm64_vm_a_stopped_create_made_is_listed_without_its_configuration() {
        for copied in [true, false] {
            let env = crate::testenv::Env::new("create-finished-arm64");
            let (dir, spec, host) = if copied {
                let theirs = env.root.join("Mac.utm");
                crate::import::testkit::utm(
                    &theirs,
                    &reims_restore::import::testkit::Made::default(),
                );
                let spec = utm_spec(&env, &theirs);
                create_with(
                    spec.clone(),
                    arm64(),
                    &mut |_| {},
                    &Fake::Fails,
                    &false.into(),
                )
                .unwrap();
                (unlist(&spec, None), spec, arm64())
            } else {
                let made = made_and_not_listed(Making::Restored, &env);
                std::fs::remove_file(made.0.join("config.cpio")).unwrap();
                made
            };
            assert!(!dir.join("config.cpio").exists());
            create_with(spec, host, &mut |_| {}, &Fake::Fails, &false.into()).unwrap();
            assert_eq!(wrong_with_its_files(&dir), None);
        }
    }

    /// A VM that a stopped create made and one of whose files is gone since is not put on the list:
    /// the refusal names the file.
    #[test]
    fn a_vm_a_stopped_create_made_with_a_file_missing_is_not_listed() {
        for (making, file) in [
            (Making::Copied, "disk.img"),
            (Making::Copied, "OVMF_CODE.fd"),
            (Making::Restored, "aux.img"),
        ] {
            let env = crate::testenv::Env::new("create-unfinished");
            let (dir, spec, host) = made_and_not_listed(making, &env);
            std::fs::remove_file(dir.join(file)).unwrap();
            let made = create_with(spec, host, &mut |_| {}, &Fake::Succeeds, &false.into());
            let e = format!("{:#}", made.unwrap_err());
            assert!(e.contains(file) && e.contains("delete that folder"), "{e}");
            assert!(Registry::load().unwrap().find("t").is_none());
        }
    }
}
