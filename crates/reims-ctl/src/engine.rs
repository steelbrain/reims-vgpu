//! What runs a VM's CPU, and all that follows from it. The host's accelerator does
//! ([`Profile::accel`]), but for an arm64 VM on an x86-64 host. No other file asks whether that is
//! TCG: each asks here for what it needs to know, the arguments for QEMU ([`args`]), whether the CPU
//! is emulated ([`emulated`]), the memory it takes beside the guest's ([`beside_ram_mib`]), whether
//! such a VM can be suspended ([`suspends`]).
//!
//! KVM, HVF and WHPX run a guest on the host's own CPU, so they run no arm64 guest on an x86-64
//! host, whatever QEMU lists. There a VM's CPU is emulated by TCG, which is several times slower.
//! A QEMU can have an accelerator made for this pair, which QEMU itself has not. So on the hosts of
//! [`OWN_ON`] a start asks the QEMU it is about to run what accelerators it lists (`-accel help`).
//! One whose name is none of QEMU's own ([`QEMUS`]) is asked whether it can run the macOS on the
//! VM's disk here, which it answers without starting a VM ([`checked`]). It alone knows which CPUs it
//! can run on and with which macOS it was tried, so reims-ctl keeps no list of either.
//!
//! Where the disk doesn't say which macOS it holds, as one may not that a macOS was cut off on, the VM
//! runs on the accelerator all the same, where that can run on this computer: every arm64 macOS that
//! reims-ctl installs is one Rootstock runs, and TCG is far too slow to be taken by mistake. One
//! function answers so for a start and for all that is said of a VM ([`for_vm`]).
//!
//! Where it can, the VM runs with it alone, with TCG nowhere behind it, so what is said of the VM,
//! and the sound devices it gets, are of what runs it. Everywhere else the VM runs on TCG, as it
//! always did, and one line says why ([`note`]): the accelerator can't run it here, or was not tried
//! with it. There is no setting for it.
//!
//! Every other VM asks nothing, and where QEMU lists no such name, nothing is said.

use crate::ask;
use crate::create::Threads;
use crate::host::{Arch, Host, Os, Profile, ROOTSTOCK_MEMORY_MAX_MIB};
use crate::vm::Vm;
use anyhow::{Result, bail};
use std::collections::HashMap;
use std::io::{BufRead, Read};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::time::SystemTime;

/// QEMU's accelerators, none of which runs an arm64 guest on an x86-64 host but TCG, which
/// emulates it.
const QEMUS: [&str; 9] = [
    "hvf", "kvm", "mshv", "nitro", "nvmm", "qtest", "tcg", "whpx", "xen",
];

/// The hosts where an accelerator of the QEMU's own may run an arm64 VM in TCG's place: a row here
/// lets a host in, and without its row QEMU isn't asked there, whatever it lists. A Windows that is
/// too old is the accelerator's own to refuse: it looks for each call that it makes, and its words are
/// shown.
const OWN_ON: [(Os, Arch); 2] = [(Os::Linux, Arch::X86_64), (Os::Windows, Arch::X86_64)];

/// Those of them where a VM's translated code is kept for its next starts ([`store`]). Without its row
/// a host's starts each translate macOS anew.
const KEEPS_ON: [(Os, Arch); 2] = [(Os::Linux, Arch::X86_64), (Os::Windows, Arch::X86_64)];

/// What QEMU keeps of the code TCG translates for a VM, at most (its default `tb-size`).
const TRANSLATED_MIB: u64 = 1024;

/// The most memory an accelerator of the QEMU's own takes beside the guest's: Rootstock's, which has
/// taken half of it by the time the desktop shows and goes on as macOS runs new code (read from
/// Rootstock's own figures). On Windows it takes as much as Windows has as it starts, up to this.
const OWN_MIB: u64 = 4096;

/// The least it starts with on Windows, beside the guest's (QEMU's
/// `accel/rootstock/rootstock-windows.c`, `LOW_LEAST`).
pub const OWN_LEAST_MIB: u64 = 1024;

/// What Rootstock says on Windows as it ends a start for want of [`OWN_LEAST_MIB`].
pub const NO_MEMORY: &str = "of memory for the monitor beside the guest's";

/// The most vCPUs a VM on an accelerator of the QEMU's own gets on Windows: this share of the host's
/// threads, a numerator and a denominator, and never more than [`WINDOWS_CPUS_MAX`]. With one for each
/// of 12 threads, macOS 27.3 did not reach its desktop in four minutes there. Rootstock is to mend that:
/// the move of its pin to a release that has it takes both limits, and [`threads`], away.
const WINDOWS_CPUS_SHARE: (u32, u32) = (2, 3);

/// See [`WINDOWS_CPUS_SHARE`].
const WINDOWS_CPUS_MAX: u32 = 8;

/// What a QEMU has for arm64 VMs beside its emulation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Found {
    /// The accelerator that runs the VM; None where TCG does.
    pub name: Option<String>,
    /// What that says of this computer, a sentence.
    pub says: String,
    /// Those it lists that don't, each with why not, as a clause or sentence.
    pub refused: Vec<(String, String)>,
    /// Why nobody knows which macOS the VM has, a clause, where the accelerator runs it without.
    pub unread: Option<String>,
}

/// The answers this process has, by QEMU's binary and its modification time, which an update
/// changes, and by the macOS that was asked for.
static FOUND: Mutex<Option<HashMap<Question, Found>>> = Mutex::new(None);
type Question = (PathBuf, Option<SystemTime>, Option<String>);

/// What the next start of each VM asked for would run it on, by its directory ([`for_vm`]).
static NEXT: Mutex<Option<HashMap<PathBuf, Option<String>>>> = Mutex::new(None);

fn question(qemu: &Path, macos: Option<&str>) -> Question {
    let built = std::fs::metadata(qemu).and_then(|m| m.modified()).ok();
    (qemu.to_path_buf(), built, macos.map(String::from))
}

fn kept(qemu: &Path, macos: Option<&str>) -> Option<Found> {
    let found = FOUND.lock().unwrap_or_else(|e| e.into_inner());
    found.as_ref()?.get(&question(qemu, macos)).cloned()
}

/// The accelerator `name` as people know it.
pub fn called(name: &str) -> &str {
    match name {
        "rootstock" => "Rootstock",
        name => name,
    }
}

/// Whether the host's own CPU can't run `profile`'s VMs on `host`, as an arm64 one on an x86-64 host:
/// TCG does, or an accelerator of the QEMU's own.
pub fn foreign(profile: Profile, host: Host) -> bool {
    profile.accel(host) == "tcg"
}

/// Whether an accelerator of the QEMU's own may run `profile`'s VMs on `host` in TCG's place.
fn asks(profile: Profile, host: Host) -> bool {
    foreign(profile, host) && OWN_ON.contains(&(host.os, host.arch))
}

/// QEMU's arguments for the accelerator and the CPU of a VM of `profile` on `host`, run by the
/// accelerator `engine` of QEMU's own, which keeps what it translates in `store` ([`store`]), or by
/// none. An arm64 guest runs with the GIC in the kernel on
/// HVF, and on TCG a thread for each vCPU; these are the options Ambrosia's boot check runs it with
/// (firmware/ambrosia/check-boot.sh).
///
/// The CPU is the machine's own but under TCG: under HVF and KVM the host's, which signs pointers
/// itself, and an accelerator of QEMU's own brings the one it runs the guest on. An x86-64 host has
/// no pointer authentication, and working out each signature takes a tenth of the vCPUs' time, so
/// under TCG the VM's CPU signs with nothing: the guest runs as it does on an arm64 host, and a
/// forged pointer is not caught. On an arm64 host pointers are signed whatever runs the VM.
pub fn args(
    profile: Profile,
    host: Host,
    engine: Option<&str>,
    store: Option<&Path>,
) -> Vec<String> {
    if let Some(engine) = engine {
        let store = store.map_or(String::new(), |f| {
            format!(",store={}", crate::qemu::opt(&f.to_string_lossy()))
        });
        return vec!["-accel".into(), format!("{engine}{store}")];
    }
    let args = match (profile, profile.accel(host)) {
        (Profile::VmappleArm64, "hvf") => vec!["-accel", "hvf,kernel-irqchip=on"],
        (Profile::VmappleArm64, "tcg") => {
            vec!["-accel", "tcg,thread=multi", "-cpu", "max,pauth-null=on"]
        }
        (_, accel) => vec!["-accel", accel],
    };
    args.into_iter().map(String::from).collect()
}

/// The file in a VM's directory where an accelerator of the QEMU's own keeps the code it translates of
/// the guest's, for its next starts. It can hold tens of GB of what macOS is made of, so it goes with
/// the VM and nowhere else: no report, snapshot or copy names it. The accelerator makes it where it
/// is gone, and a start without it is only slower.
pub const STORE: &str = "translated-code";

/// [`STORE`] of `vm`, on a `host` of [`KEEPS_ON`] where the accelerator `engine` of `qemu` takes such a
/// file. On Linux it would keep one elsewhere without the option, which nobody deletes with the VM.
pub fn store(vm: &Vm, host: Host, engine: &str, qemu: &Path) -> Option<PathBuf> {
    let accel = format!("{engine}-accel");
    (KEEPS_ON.contains(&(host.os, host.arch))
        && crate::install::object_has_property(qemu, &accel, "store") == Some(true))
    .then(|| vm.dir.join(STORE))
}

/// The memory that what runs a VM of `profile` on `host` takes beside the guest's, at most, in MiB,
/// where that is the accelerator `engine` of QEMU's own or none: what is translated is kept in it.
pub fn beside_ram_mib(profile: Profile, host: Host, engine: Option<&str>) -> u64 {
    match engine {
        _ if !foreign(profile, host) => 0,
        Some(_) => OWN_MIB,
        None => TRANSLATED_MIB,
    }
}

/// What QEMU commits at most, in MiB, of what Windows can commit ([`crate::os::memory_room_mib`]), for a
/// VM of `profile` with `memory_mib` of RAM on a Windows `host` that runs it on the accelerator
/// `engine` of QEMU's own; None elsewhere. A VM of 6 GiB with macOS 27.3 committed 12.4 GiB
/// (measured), 4 of them Rootstock's.
pub fn commits_mib(
    memory_mib: u64,
    profile: Profile,
    host: Host,
    engine: Option<&str>,
) -> Option<u64> {
    (host.os == Os::Windows && foreign(profile, host) && engine.is_some())
        .then_some(2 * memory_mib + 1024)
}

/// What a `host` that gives this process `present` logical CPUs has for the vCPUs of a VM that the
/// accelerator `engine` of QEMU's own runs, or none: on Windows fewer than all
/// ([`WINDOWS_CPUS_SHARE`]).
pub fn threads(host: Host, engine: Option<&str>, present: u32) -> Threads {
    let (share, of) = WINDOWS_CPUS_SHARE;
    let most = (present * share / of).clamp(1, WINDOWS_CPUS_MAX);
    Threads {
        present,
        most: (host.os == Os::Windows && engine.is_some()).then_some(most),
    }
}

/// [`threads`] of this host for `vm`, by what runs it or would ([`of`]).
pub fn threads_for(vm: &Vm, host: Host) -> Threads {
    threads(host, of(vm, host).as_deref(), crate::create::host_cpus())
}

/// Refuses a start of `vm` with more memory than the accelerator of QEMU's own that would run it on
/// `host` takes ([`ROOTSTOCK_MEMORY_MAX_MIB`]), and says how to give it less, which a create and a
/// `set` say too. TCG takes more. A suspended VM comes back on what it was suspended on, with the
/// memory it had, which can't change until then, so nothing is said of it.
pub fn check_memory(vm: &Vm, host: Host) -> Result<()> {
    let (has, name) = (vm.config.memory_mib, vm.name());
    if has <= ROOTSTOCK_MEMORY_MAX_MIB
        || crate::suspend::saved(vm)
        || installed_for(vm, host).name.is_none()
    {
        return Ok(());
    }
    let most = ROOTSTOCK_MEMORY_MAX_MIB >> 10;
    bail!(
        "{name} has {} of memory, and arm64 VMs take at most {most} GB for now: lower Memory in its \
         settings, or run reims-ctl set {name} --memory {most}G",
        crate::vm::format_mib(has)
    )
}

/// What a form notes of the `memory_mib` of a VM of `profile` that does not start with it
/// ([`check_memory`]), as far as this process knows what runs it.
pub fn memory_over(memory_mib: u64, profile: Profile) -> Option<String> {
    let over = memory_mib > ROOTSTOCK_MEMORY_MAX_MIB;
    (over && known(profile, Host::current()).own().is_some()).then(|| {
        let most = ROOTSTOCK_MEMORY_MAX_MIB >> 10;
        format!("Arm64 VMs take at most {most} GB for now.")
    })
}

/// Whether what runs the CPU of a VM of `profile` on `host` can save it: KVM an x86-64 VM's, and an
/// arm64 one's what runs it on an x86-64 host.
pub fn suspends(profile: Profile, host: Host) -> bool {
    match profile {
        Profile::Q35X86_64 => profile.accel(host) == "kvm",
        Profile::VmappleArm64 => foreign(profile, host),
    }
}

/// What `qemu` has for a VM of `profile` on `host` that holds macOS `macos`, or for one of any macOS,
/// asked once by a process.
pub fn found(profile: Profile, host: Host, qemu: &Path, macos: Option<&str>) -> Found {
    if !asks(profile, host) {
        return Found::default();
    }
    if let Some(found) = kept(qemu, macos) {
        return found;
    }
    let found = ask(host, qemu, macos);
    let mut all = FOUND.lock().unwrap_or_else(|e| e.into_inner());
    all.get_or_insert_default()
        .insert(question(qemu, macos), found.clone());
    found
}

/// [`found`] of the QEMU a start of such a VM would run now, for any macOS.
pub fn installed(profile: Profile, host: Host) -> Found {
    match crate::install::qemu_binary(profile) {
        Ok(qemu) if asks(profile, host) => found(profile, host, &qemu, None),
        _ => Found::default(),
    }
}

/// What a start of `vm` on `host` by `qemu` would run it on now: what QEMU has for the macOS on its
/// disk, or for any where the disk doesn't say which that is.
pub fn for_vm(vm: &Vm, host: Host, qemu: &Path) -> Found {
    let profile = vm.config.profile;
    if !asks(profile, host) {
        return Found::default();
    }
    let mut now = found(profile, host, qemu, None);
    if let Some(name) = now.name.clone() {
        let why_not = match versions(vm) {
            Err(why) => {
                now.unread = Some(why);
                None
            }
            Ok(versions) => versions.iter().find_map(|v| {
                let refused = found(profile, host, qemu, Some(v)).refused;
                let refusal = refused.into_iter().find(|(of, _)| *of == name);
                refusal.map(|(_, why)| why)
            }),
        };
        if let Some(why) = why_not {
            now.name = None;
            now.refused.insert(0, (name, why));
        }
    }
    let mut next = NEXT.lock().unwrap_or_else(|e| e.into_inner());
    next.get_or_insert_default()
        .insert(vm.dir.clone(), now.name.clone());
    now
}

/// [`for_vm`] on the QEMU a start would run.
pub fn installed_for(vm: &Vm, host: Host) -> Found {
    match crate::install::qemu_binary(vm.config.profile) {
        Ok(qemu) => for_vm(vm, host, &qemu),
        Err(_) => Found::default(),
    }
}

/// Each version of macOS on `vm`'s disk, or why none is known, a clause.
fn versions(vm: &Vm) -> Result<Vec<String>, String> {
    match crate::macos::on_disk(&vm.disk(), vm.config.disk_format) {
        Ok(held) if held.is_empty() => Err("reims-ctl finds no macOS on its disk".into()),
        Ok(held) => Ok(held.into_iter().map(|m| m.version).collect()),
        Err(e) => Err(format!("reims-ctl can't tell which macOS it has: {e:#}")),
    }
}

/// What runs the VMs of a kind here, as far as this process knows without a wait: for what is drawn
/// often. That nobody asked the QEMU yet is an answer of its own, which can't be taken for TCG.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Known {
    /// The QEMU was not asked yet ([`installed`]), or there is none: nothing is to be said of it.
    Unasked,
    /// The host's accelerator ([`Profile::accel`]), TCG among them.
    Hosts,
    /// An accelerator of the QEMU's own, by its name.
    Own(String),
}

impl Known {
    /// What QEMU's answer says, where there is one.
    fn answered(found: Option<Found>) -> Known {
        match found.map(|found| found.name) {
            None => Known::Unasked,
            Some(None) => Known::Hosts,
            Some(Some(name)) => Known::Own(name),
        }
    }

    /// Whether it is known that the CPU of a VM of `profile` on `host` is emulated.
    pub fn emulates(&self, profile: Profile, host: Host) -> bool {
        *self == Known::Hosts && emulated(profile, host, None)
    }

    /// The accelerator of the QEMU's own that is known to run it.
    pub fn own(&self) -> Option<&str> {
        match self {
            Known::Own(name) => Some(name),
            Known::Unasked | Known::Hosts => None,
        }
    }

    /// What a VM of `profile` is on `host`, with what runs it where that is known.
    pub fn describe(&self, profile: Profile, host: Host) -> String {
        match self {
            Known::Unasked => "arm64 macOS guest (vmapple and Ambrosia)".into(),
            Known::Hosts => profile.describe_on(host, None),
            Known::Own(name) => profile.describe_on(host, Some(name)),
        }
    }
}

/// What [`installed`] found, where this process has asked by now.
pub fn known(profile: Profile, host: Host) -> Known {
    if !asks(profile, host) {
        return Known::Hosts;
    }
    let qemu = crate::install::qemu_binary(profile).ok();
    Known::answered(qemu.and_then(|q| kept(&q, None)))
}

/// [`known`] of a VM of `profile` with macOS `macos`, which the accelerator may not run.
pub fn known_with(profile: Profile, host: Host, macos: &str) -> Known {
    let runs = known(profile, host);
    if runs.own().is_none() {
        return runs;
    }
    let qemu = crate::install::qemu_binary(profile).ok();
    Known::answered(qemu.and_then(|q| kept(&q, Some(macos))))
}

/// Whether an accelerator of the installed QEMU's own could run the arm64 VMs of a Windows `host` in
/// TCG's place but for the Windows Hypervisor Platform, which it runs on and which is off or runs no
/// hypervisor: Rootstock's words say to turn the feature on. Those on a Windows that is too old don't.
#[cfg(any(windows, test))]
pub fn wants_hypervisor_platform(host: Host) -> bool {
    let refused = installed(Profile::VmappleArm64, host).refused;
    host.os == Os::Windows && refused.iter().any(|(_, why)| why.contains(PLATFORM))
}

/// The Windows Hypervisor Platform, as Rootstock's words on turning it on have it, before its name.
#[cfg(any(windows, test))]
const PLATFORM: &str = "Windows feature";

/// Whether an accelerator of the installed QEMU's own could run the arm64 VMs of a Linux `host` in
/// TCG's place but for KVM, which it runs on and which this user can't open: Rootstock's words name it.
pub fn wants_kvm(host: Host) -> bool {
    let refused = installed(Profile::VmappleArm64, host).refused;
    host.os == Os::Linux && refused.iter().any(|(_, why)| why.contains(KVM))
}

/// KVM's device, as Rootstock's words on it have it.
const KVM: &str = "/dev/kvm";

/// Whether the QEMU installed in `dir` can run arm64 VMs on Rootstock on `host` but for Rootstock's
/// own part, which an install lacks where its release could not be downloaded.
pub fn lacks_monitor(host: Host, dir: &Path) -> bool {
    let qemu = dir.join("bin").join(Profile::VmappleArm64.qemu_binary());
    let refused = found(Profile::VmappleArm64, host, &qemu, None).refused;
    refused.iter().any(|(_, why)| why.contains(NO_MONITOR))
}

/// Why TCG runs the VMs of a kind here where the QEMU lists an accelerator that could, a sentence:
/// what that said when it was asked, or that its monitor isn't there, as where its release could not
/// be downloaded, and what brings it.
pub fn why_slow(profile: Profile, host: Host) -> Option<String> {
    let found = asks(profile, host).then(|| crate::install::qemu_binary(profile).ok())??;
    let found = kept(&found, None)?;
    let (name, why) = found.refused.first().filter(|_| found.name.is_none())?;
    let name = called(name);
    if why.contains(NO_MONITOR) {
        let again = crate::install::run_install_again();
        return Some(format!("{name} isn't installed with this QEMU: {again}."));
    }
    let end = if why.ends_with('.') { "" } else { "." };
    Some(match why.starts_with(name) {
        true => format!("{why}{end}"),
        false => format!("{name} can't run it: {why}{end}"),
    })
}

/// What Rootstock says where the program that runs in the VM isn't beside its QEMU.
const NO_MONITOR: &str = "was not found";

/// The accelerator that runs `vm`, by its own command line where it runs, as another QEMU may be
/// installed since; else the one a start would run it on, as far as this process has asked by now.
pub fn of(vm: &Vm, host: Host) -> Option<String> {
    let profile = vm.config.profile;
    if !asks(profile, host) {
        return None;
    }
    if let Some(line) = crate::runtime::pid(vm).and_then(crate::os::cmdline) {
        return own(&accel_in(&line)?);
    }
    let next = NEXT.lock().unwrap_or_else(|e| e.into_inner());
    let next = next.as_ref().and_then(|n| n.get(&vm.dir).cloned());
    next.unwrap_or_else(|| known(profile, host).own().map(String::from))
}

/// Whether a VM of `profile` on `host`, run by the accelerator `engine` of QEMU's own or by none,
/// has its CPU emulated.
pub fn emulated(profile: Profile, host: Host, engine: Option<&str>) -> bool {
    engine.is_none() && foreign(profile, host)
}

/// Why `found` has TCG run what `runs` names, "it runs" or "arm64 VMs run", where QEMU lists an
/// accelerator that could: what doctor says of all, and a start, `show` and the interfaces of one VM
/// ([`note`]).
pub fn refused_note(found: &Found, runs: &str) -> Option<String> {
    let (name, why) = found.refused.first().filter(|_| found.name.is_none())?;
    Some(format!(
        "{runs} on TCG, QEMU's emulation, several times slower, and not on {}: {why}",
        called(name)
    ))
}

/// Why TCG runs `vm` where QEMU lists an accelerator that could, or that this runs it though nobody
/// knows which macOS it has. None for a VM that runs on that now, and for a suspended one, which
/// comes back on what it was suspended on.
pub fn note(vm: &Vm, host: Host) -> Option<String> {
    if !asks(vm.config.profile, host)
        || (crate::runtime::running(vm) && of(vm, host).is_some())
        || crate::suspend::saved(vm)
    {
        return None;
    }
    let found = installed_for(vm, host);
    refused_note(&found, "it runs").or_else(|| {
        let name = found.name.as_ref().filter(|_| found.unread.is_some())?;
        Some(format!(
            "reims-ctl can't read which macOS it has, so it runs on {}",
            called(name)
        ))
    })
}

/// What a start writes into its VM's QEMU log before the SHA-256 of the monitor it gives an
/// accelerator of the QEMU's own ([`monitor_line`]).
const MONITOR: &str = "reims-ctl: this start's monitor has the SHA-256 ";

/// The file of the monitor that the accelerator `name` of `qemu` runs in a VM: NAME.bin among the data
/// files of its build, which can lack it.
pub fn monitor_file(qemu: &Path, name: &str) -> Option<PathBuf> {
    let build = std::fs::canonicalize(qemu).ok()?;
    let share = build.parent()?.parent()?.join("share/qemu");
    Some(share.join(format!("{name}.bin")))
}

/// The SHA-256 of [`monitor_file`]. None where there is none.
fn monitor(qemu: &Path, name: &str) -> Option<String> {
    crate::release::sha256_of(&monitor_file(qemu, name)?).ok()
}

/// The line on the monitor in the head of the QEMU log of a start that runs `args` with `qemu`, as an
/// update can replace the file while the VM runs on; None where the VM has none.
pub fn monitor_line(qemu: &Path, args: &[String]) -> Option<String> {
    Some(format!("{MONITOR}{}", monitor(qemu, &of_args(args)?)?))
}

/// The SHA-256 a start wrote into the head of its QEMU log, `log` ([`monitor_line`]).
fn monitor_in(log: impl BufRead) -> Option<String> {
    let lines = log.lines().map_while(Result::ok);
    (lines.take_while(|l| l.trim() != "----"))
        .find_map(|l| l.strip_prefix(MONITOR).map(String::from))
}

/// The SHA-256 of the monitor that `vm`'s last start ran with, where its log names one.
fn last_monitor(vm: &Vm) -> Option<String> {
    let log = std::fs::File::open(vm.qemu_log()).ok()?;
    monitor_in(std::io::BufReader::new(log.take(1 << 20)))
}

/// What the user of `vm` is told while it runs on another monitor than the installed one, as after an
/// update, and what brings it to that: where it can be suspended, a suspend and a resume too
/// ([`crate::suspend`]), but not where it came back from one on the monitor it has.
pub fn old_monitor(vm: &Vm, host: Host) -> Option<String> {
    crate::runtime::pid(vm)?;
    let name = of(vm, host)?;
    let installed = crate::install::qemu_binary(vm.config.profile).ok()?;
    if last_monitor(vm)? == monitor(&installed, &name)? {
        return None;
    }
    let resumes =
        crate::suspend::offered(vm.config.profile, host) && !crate::suspend::came_back(vm);
    let way = match resumes {
        true => "Suspend and resume it, or shut it down and start it, to use the new one.",
        false => "Shut macOS down and start the VM again to use the new one.",
    };
    Some(format!(
        "{} still uses the older {} it was started with. {way}",
        vm.name(),
        called(&name)
    ))
}

/// What a report says of what runs `vm`, where the host's own CPU doesn't: which does now, what
/// became of the accelerators of its own that the installed QEMU lists, what the one it takes says of
/// this computer, and which monitor the VM's last start ran with and which is installed.
pub fn report(vm: &Vm, host: Host) -> Option<String> {
    let profile = vm.config.profile;
    if !foreign(profile, host) {
        return None;
    }
    let found = installed_for(vm, host);
    let name = of(vm, host);
    let mut said = runs_on(name.as_deref(), &found.refused);
    if !found.says.is_empty() {
        said += &format!("it says: {}\n", found.says);
    }
    if let Some(why) = &found.unread {
        said += &format!("{why}\n");
    }
    if asks(profile, host) {
        use crate::rootstock::{ABI, SHA256, URL};
        let ran = last_monitor(vm);
        let qemu = crate::install::qemu_binary(profile).ok();
        let names = (found.name.iter()).chain(found.refused.iter().map(|(name, _)| name));
        let now = qemu.and_then(|q| names.into_iter().find_map(|name| monitor(&q, name)));
        let sum = |of: Option<String>| of.unwrap_or("none".into());
        said += &format!(
            "the monitor its last start names, by SHA-256: {}\n",
            sum(ran)
        );
        said += &format!("the installed one: {}\n", sum(now));
        said += &format!("its installs name {URL} (sha256 {SHA256}, interface {ABI})\n");
    }
    Some(said)
}

/// What runs a VM, the accelerator `name` of the QEMU's own or TCG, and why each of the `refused`
/// doesn't. One that runs it has no such line: while macOS writes to its disk, the disk may not
/// say which macOS it holds, which is no word on the VM that runs.
fn runs_on(name: Option<&str>, refused: &[(String, String)]) -> String {
    let mut said = format!("runs on {}\n", name.unwrap_or("tcg"));
    for (of, why) in refused.iter().filter(|(of, _)| name != Some(of)) {
        said += &format!("not on {of}, which QEMU lists: {why}\n");
    }
    said
}

/// The accelerator of the QEMU's own that its command `args` names, if one is there.
pub fn of_args(args: &[String]) -> Option<String> {
    let at = args.iter().position(|a| a == "-accel")?;
    own(args.get(at + 1)?.split(',').next()?)
}

/// `name`, where it can be an accelerator that is none of QEMU's own.
fn own(name: &str) -> Option<String> {
    let word = |b: u8| b.is_ascii_alphanumeric() || b == b'-' || b == b'_';
    let is_name = !name.is_empty() && name.bytes().all(word);
    (is_name && !QEMUS.contains(&name)).then(|| name.to_string())
}

/// The accelerator a QEMU's command `line` names first, without its options. Its arguments are
/// apart by NULs, or on Windows by spaces, one that has a space in it in quotes.
fn accel_in(line: &[u8]) -> Option<String> {
    let line = String::from_utf8_lossy(line).replace('\0', " ");
    let (_, value) = line.split_once(" -accel ")?;
    let name = value.trim_start_matches('"').split([',', ' ']).next()?;
    Some(name.to_string())
}

fn ask(host: Host, qemu: &Path, macos: Option<&str>) -> Found {
    let mut found = Found::default();
    let mut help = Command::new(qemu);
    help.args(["-accel", "help"]);
    let Ok(listed) = ask::ask(&mut help) else {
        return found;
    };
    let listed = String::from_utf8_lossy(&listed.stdout).into_owned();
    for name in listed.lines().filter_map(|l| own(l.trim())) {
        match checked(qemu, &name, macos) {
            Ok(says) => {
                found.name = Some(name);
                found.says = says;
                break;
            }
            Err(said) => found.refused.push((name, with_kvms_fix(host, said))),
        }
    }
    found
}

/// `why`, an accelerator's word that it can't run on `host`, with what mends it where that is this
/// user's access to KVM, which Rootstock runs on: without it the VM runs on TCG, several times slower.
fn with_kvms_fix(host: Host, why: String) -> String {
    match crate::host::open_kvm() {
        Err(e) if host.os == Os::Linux && why.contains(KVM) => {
            format!("{why}; {}", crate::host::kvm_fix(host, &e))
        }
        _ => why,
    }
}

/// Whether `qemu`'s accelerator `name` can run macOS `macos` on this host, or any, or why not. It
/// says so itself where it is given `check`, in a sentence, and ends: with 0 where it can, 1 where it
/// can't, and 2 where nobody has tried this macOS on it, which is no different here. A CPU that
/// nobody has tried it tests first, for about a second, and says so in its sentence. One without
/// `check` ends with QEMU's refusal of the option, and so runs nothing.
fn checked(qemu: &Path, name: &str, macos: Option<&str>) -> Result<String, String> {
    let mut run = Command::new(qemu);
    run.args(["-machine", "none", "-nodefaults", "-display", "none"]);
    run.args(["-accel", &format!("{name},check={}", macos.unwrap_or("on"))]);
    let out = ask::ask(&mut run).map_err(|e| e.to_string())?;
    let sentence = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if out.status.success() {
        return Ok(sentence);
    }
    Err(match sentence.is_empty() {
        false => sentence,
        true => why(&String::from_utf8_lossy(&out.stderr), name)
            .unwrap_or_else(|| format!("it ended with {}", out.status)),
    })
}

/// What `line` of QEMU's says after the names it puts before an accelerator's words: the program's,
/// the option's with all of its value, and the accelerator's own; None for a line that names neither.
fn of_accelerator<'a>(line: &'a str, name: &str) -> Option<&'a str> {
    let own = format!("{name}: ");
    if let Some((_, value)) = line.split_once(&format!(": -accel {name}")) {
        let (_, words) = value.split_once(": ")?;
        return Some(words.strip_prefix(&own).unwrap_or(words));
    }
    line.split_once(&format!(": {own}")).map(|(_, words)| words)
}

/// Why QEMU did not start with the accelerator `name`, from what it `said` on its standard error:
/// its last line. That line says only that the accelerator failed where the accelerator itself said
/// why on the line before (QEMU's system/vl.c), which then comes first. Both without the program
/// and the option that QEMU puts before them.
fn why(said: &str, name: &str) -> Option<String> {
    let words = |l| of_accelerator(l, name).unwrap_or(l);
    let mut lines = (said.lines().rev().map(str::trim))
        .filter(|l| !l.is_empty())
        .map(words);
    let last = lines.next()?;
    let reason = lines
        .next()
        .filter(|_| last.starts_with("failed to initialize "));
    Some(reason.map_or_else(|| last.to_string(), |r| format!("{r}; {last}")))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::testenv::{Env, program};

    const LINUX: Host = Host {
        os: Os::Linux,
        arch: Arch::X86_64,
    };
    const WINDOWS: Host = Host {
        os: Os::Windows,
        arch: Arch::X86_64,
    };
    const ARM: Profile = Profile::VmappleArm64;

    /// A stand-in QEMU in `env`'s directory `at` that lists `names`, notes each question in `asked`,
    /// and answers whether an accelerator can run a macOS with the shell commands `check`, which have
    /// the accelerator's name in `$a` and the macOS in `$v`.
    fn stand_in(env: &Env, at: &str, names: &str, check: &str) -> PathBuf {
        let dir = env.root.join(at);
        std::fs::create_dir_all(&dir).unwrap();
        let script = format!(
            "#!/bin/sh\n\
             echo \"$*\" >> {asked}\n\
             [ \"$2\" = help ] && {{ printf 'Accelerators supported in QEMU binary:\\n{names}'; exit; }}\n\
             for a; do :; done\n\
             v=${{a#*,check=}}; a=${{a%%,*}}\n\
             {check}\n",
            asked = crate::testenv::sh(&dir.join("asked")),
        );
        program(&dir.join("qemu-system-aarch64"), &script)
    }

    /// The questions the stand-in at `at` was asked.
    fn asked(env: &Env, at: &str) -> Vec<String> {
        let asked = std::fs::read_to_string(env.root.join(at).join("asked")).unwrap_or_default();
        asked.lines().map(String::from).collect()
    }

    const CAN: &str = "echo \"$a can run macOS $v here\"";
    const NOT_15: &str = "case $v in 15*) echo \"nobody has tried macOS $v on $a\"; exit 2 ;; esac";

    fn arm64(env: &Env, at: &str, names: &str, check: &str) -> Found {
        found(ARM, LINUX, &stand_in(env, at, names, check), None)
    }

    /// An arm64 VM in `env`'s directory whose disk holds macOS `version`.
    fn vm_with(env: &Env, version: &str) -> Vm {
        let mut vm = crate::qemu::tests::arm64_vm();
        vm.dir = env.root.join(format!("vm-{version}"));
        std::fs::create_dir_all(vm.logs_dir()).unwrap();
        crate::macos::tests::macos_disk(&vm.disk(), version, "1A1");
        vm
    }

    /// Every x86-64 host runs an arm64 VM on TCG, and those of [`OWN_ON`] ask QEMU for another.
    #[test]
    fn a_host_that_was_let_in_asks() {
        let env = Env::new("engine-hosts");
        for (at, host) in [("linux", LINUX), ("windows", WINDOWS)] {
            let qemu = stand_in(&env, at, "swift\\n", CAN);
            let own = found(ARM, host, &qemu, None);
            assert_eq!(own.name.as_deref(), Some("swift"), "{at}");
            let none = stand_in(&env, &format!("{at}-tcg"), "tcg\\nwhpx\\n", CAN);
            assert_eq!(found(ARM, host, &none, None), Found::default(), "{at}");
        }
        for host in [LINUX, WINDOWS] {
            assert!(foreign(ARM, host) && emulated(ARM, host, None) && suspends(ARM, host));
            assert_eq!(beside_ram_mib(ARM, host, None), TRANSLATED_MIB);
            assert_eq!(beside_ram_mib(ARM, host, Some("swift")), 4096);
            assert_eq!(beside_ram_mib(Profile::Q35X86_64, host, None), 0);
        }
        assert_eq!(commits_mib(6144, ARM, WINDOWS, Some("swift")), Some(13312));
        assert_eq!(commits_mib(6144, ARM, WINDOWS, None), None);
        assert_eq!(commits_mib(6144, ARM, LINUX, Some("swift")), None);
        assert_eq!(commits_mib(6144, Profile::Q35X86_64, WINDOWS, None), None);
    }

    /// What QEMU is told to run a VM's CPU with, on each host.
    #[test]
    fn each_host_has_its_accelerator_and_cpu() {
        let on = |os, arch| Host { os, arch };
        let tcg = ["-accel", "tcg,thread=multi", "-cpu", "max,pauth-null=on"];
        for host in [LINUX, WINDOWS] {
            assert_eq!(args(ARM, host, None, None), tcg);
            assert_eq!(args(ARM, host, Some("swift"), None), ["-accel", "swift"]);
        }
        let mac = args(ARM, on(Os::Mac, Arch::Aarch64), None, None);
        assert_eq!(mac, ["-accel", "hvf,kernel-irqchip=on"]);
        let arm_linux = args(ARM, on(Os::Linux, Arch::Aarch64), None, None);
        assert_eq!(arm_linux, ["-accel", "kvm"]);
        assert_eq!(
            args(Profile::Q35X86_64, LINUX, None, None),
            ["-accel", "kvm"]
        );
        assert_eq!(
            args(Profile::Q35X86_64, WINDOWS, None, None),
            ["-accel", "whpx"]
        );
        // The file its translated code is kept in, whose path can have a comma.
        let own = args(ARM, LINUX, Some("swift"), Some(Path::new("/vms/a,b/x")));
        assert_eq!(of_args(&own).as_deref(), Some("swift"));
        assert_eq!(of_args(&args(ARM, LINUX, None, None)), None);
        assert_eq!(own, ["-accel", "swift,store=/vms/a,,b/x"]);
    }

    /// The accelerator's file is in the VM's directory, and is named only to one that has the option.
    #[test]
    fn what_is_translated_is_kept_with_the_vm() {
        let env = Env::new("engine-store");
        let vm = vm_with(&env, "27.3");
        let help = "#!/bin/sh\n[ \"$2\" = swift-accel,help ] || exit 1\necho '  check=<str>'\n";
        let older = program(&env.root.join("older"), help);
        let takes = program(
            &env.root.join("takes"),
            &format!("{help}echo '  store=<str>'\n"),
        );
        for host in [LINUX, WINDOWS] {
            assert_eq!(store(&vm, host, "swift", &older), None);
            assert_eq!(store(&vm, host, "swift", &takes), Some(vm.dir.join(STORE)));
        }
    }

    /// No other file of reims-ctl's asks whether TCG runs a VM, but the one that names each host's
    /// accelerator ([`Profile::accel`]): what follows from it is decided here, so that another host
    /// is let in here alone.
    #[test]
    fn what_follows_from_tcg_is_decided_here_alone() {
        fn sources(dir: &Path, found: &mut Vec<PathBuf>) {
            for e in std::fs::read_dir(dir).unwrap() {
                let p = e.unwrap().path();
                if p.is_dir() {
                    sources(&p, found);
                } else if p.extension().is_some_and(|x| x == "rs") {
                    found.push(p);
                }
            }
        }
        let mut files = Vec::new();
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        sources(&src, &mut files);
        assert!(files.len() > 50, "{}", files.len());
        let mut names = Vec::new();
        for f in files.iter().filter(|f| !f.ends_with("tests.rs")) {
            let text = std::fs::read_to_string(f).unwrap();
            let code = text.split("mod tests {").next().unwrap_or_default();
            let of = code.lines().filter(|l| l.contains("\"tcg\""));
            let f = f.strip_prefix(&src).unwrap().display().to_string();
            names.extend(of.map(|l| format!("{f}: {}", l.trim())));
        }
        names.retain(|n| !n.starts_with("engine.rs: "));
        assert_eq!(names, ["host.rs: (Profile::VmappleArm64, ..) => \"tcg\","]);
    }

    /// None of QEMU's own accelerators runs an arm64 VM on an x86-64 host, KVM neither, so none of
    /// them is asked there.
    #[test]
    fn qemus_own_accelerators_never_count() {
        let env = Env::new("engine-own");
        for (at, names) in [
            ("tcg", "tcg\\n"),
            ("three", "tcg\\nkvm\\nxen\\n"),
            ("kvm", "kvm\\n"),
            ("none", ""),
        ] {
            assert_eq!(arm64(&env, at, names, CAN), Found::default(), "{at}");
            assert_eq!(asked(&env, at).len(), 1, "{at}");
        }
    }

    /// An accelerator QEMU itself has not runs the VM once it says that it can here, and one that
    /// can't, that nobody tried here, or that can't say so leaves the VM on TCG, with its own words.
    /// Each QEMU is asked once.
    #[test]
    fn an_accelerator_counts_once_it_says_it_can() {
        let env = Env::new("engine-runs");
        let qemu = stand_in(&env, "runs", "tcg\\nswift\\n", CAN);
        for _ in 0..2 {
            let found = found(ARM, LINUX, &qemu, None);
            assert_eq!(found.name.as_deref(), Some("swift"));
            assert_eq!(found.says, "swift can run macOS on here");
            assert_eq!(refused_note(&found, "it runs"), None);
        }
        let check = "-machine none -nodefaults -display none -accel swift,check=on";
        assert_eq!(asked(&env, "runs"), ["-accel help", check]);

        let no_option = "echo \"qemu: -accel $a,check=$v: Property 'swift-accel.check' not \
                         found\" >&2; exit 1";
        for (at, check, why) in [
            (
                "cannot",
                "echo 'there is no /dev/kvm'; exit 1",
                "there is no /dev/kvm",
            ),
            (
                "untried",
                "echo 'nobody has tried this CPU'; exit 2",
                "nobody has tried this CPU",
            ),
            ("older", no_option, "Property 'swift-accel.check' not found"),
        ] {
            let found = arm64(&env, at, "swift\\ntcg\\n", check);
            assert_eq!(found.name, None, "{at}");
            assert_eq!(found.refused, [("swift".to_string(), why.to_string())]);
            assert_eq!(
                refused_note(&found, "arm64 VMs run").unwrap(),
                format!(
                    "arm64 VMs run on TCG, QEMU's emulation, several times slower, and not on swift: \
                     {why}"
                )
            );
        }

        // The first that can.
        let second = format!("[ $a = kite ] && exit 1\n{CAN}");
        let found = arm64(&env, "two", "kite\\nswift\\n", &second);
        assert_eq!(found.name.as_deref(), Some("swift"));
        assert_eq!(found.refused.len(), 1);
    }

    /// Each VM is asked for by the macOS on its disk: one that the accelerator was not tried with
    /// runs on TCG beside one that it runs.
    #[test]
    fn each_vm_is_asked_for_by_its_macos() {
        let env = Env::new("engine-macos");
        let qemu = stand_in(&env, "q", "swift\\n", &format!("{NOT_15}\n{CAN}"));
        env.set("REIMS_CTL_QEMU", &qemu);
        let (new, old) = (vm_with(&env, "27.3"), vm_with(&env, "15.6.1"));
        assert_eq!(for_vm(&new, LINUX, &qemu).name.as_deref(), Some("swift"));
        assert_eq!(note(&new, LINUX), None);
        assert_eq!(for_vm(&old, LINUX, &qemu).name, None);
        let why = note(&old, LINUX).unwrap();
        assert!(
            why.ends_with("not on swift: nobody has tried macOS 15.6.1 on swift"),
            "{why}"
        );
        // What is drawn without a wait tells the two apart too.
        assert_eq!(of(&new, LINUX).as_deref(), Some("swift"));
        assert_eq!(of(&old, LINUX), None);

        // A QEMU with no such accelerator says nothing of a VM, whatever is on its disk.
        let plain = stand_in(&env, "plain", "tcg\\n", CAN);
        assert_eq!(for_vm(&old, LINUX, &plain), Found::default());
        std::fs::write(old.disk(), "no disk").unwrap();
        assert_eq!(for_vm(&old, LINUX, &plain), Found::default());
    }

    /// A VM whose disk doesn't say which macOS it holds, as it can't be read or holds none that
    /// reims-ctl finds, runs on the accelerator wherever that runs, and not on TCG: a start, what is
    /// said of the VM and a report agree. It is on TCG where the accelerator can't run on this
    /// computer, and a suspended VM is told nothing, as it comes back on what it was suspended on.
    #[test]
    fn a_vm_whose_macos_is_unknown_runs_on_the_accelerator() {
        let env = Env::new("engine-unread");
        let qemu = stand_in(&env, "q", "swift\\n", &format!("{NOT_15}\n{CAN}"));
        let cannot = stand_in(&env, "cannot", "swift\\n", "echo 'no /dev/kvm'; exit 1");
        for (case, why) in [
            ("unread", "reims-ctl can't tell which macOS it has: "),
            ("empty", "reims-ctl finds no macOS on its disk"),
        ] {
            let mut vm = vm_with(&env, "15.6.1");
            vm.dir = env.root.join(case);
            std::fs::create_dir_all(vm.logs_dir()).unwrap();
            match case {
                "empty" => std::fs::write(vm.disk(), vec![0; 1 << 20]).unwrap(),
                _ => std::fs::create_dir_all(vm.disk()).unwrap(),
            }
            env.set("REIMS_CTL_QEMU", &qemu);
            let found = for_vm(&vm, LINUX, &qemu);
            assert_eq!(found.name.as_deref(), Some("swift"), "{case}");
            assert_eq!(found.refused, [], "{case}");
            let unread = found.unread.unwrap();
            assert!(unread.starts_with(why), "{case}: {unread}");
            assert_eq!(of(&vm, LINUX).as_deref(), Some("swift"), "{case}");
            let said = "reims-ctl can't read which macOS it has, so it runs on swift";
            assert_eq!(note(&vm, LINUX).as_deref(), Some(said), "{case}");
            let said = report(&vm, LINUX).unwrap();
            assert!(said.starts_with("runs on swift\n"), "{case}: {said}");
            assert!(said.contains(&format!("\n{unread}\n")), "{case}: {said}");

            env.set("REIMS_CTL_QEMU", &cannot);
            assert_eq!(for_vm(&vm, LINUX, &cannot).name, None, "{case}");
            let said = note(&vm, LINUX).unwrap();
            assert!(
                said.ends_with("not on swift: no /dev/kvm"),
                "{case}: {said}"
            );

            env.set("REIMS_CTL_QEMU", &qemu);
            std::fs::create_dir_all(vm.dir.join("suspended")).unwrap();
            assert_eq!(note(&vm, LINUX), None, "{case}");
        }
    }

    /// What is said of an accelerator that didn't start begins with its reason: QEMU 11.1's words
    /// for a KVM this user may not open.
    #[test]
    fn a_refusal_begins_with_its_reason() {
        let said = "qemu-system-x86_64: -accel kvm: Could not access KVM kernel module: \
                    Permission denied\n\
                    qemu-system-x86_64: -accel kvm: failed to initialize kvm: Permission denied\n";
        assert_eq!(
            why(said, "kvm").unwrap(),
            "Could not access KVM kernel module: Permission denied; failed to initialize kvm: \
             Permission denied"
        );
        let alone = "qemu-system-x86_64: -accel kvm: failed to initialize kvm: Invalid argument\n";
        assert_eq!(
            why(alone, "kvm").unwrap(),
            "failed to initialize kvm: Invalid argument"
        );
        // Any other last line is the reason, whatever came before it.
        let other = "warning: old\nqemu-system-x86_64: -accel kvm: invalid accelerator kvm\n\n";
        assert_eq!(why(other, "kvm").unwrap(), "invalid accelerator kvm");
        assert_eq!(why("\n", "kvm"), None);
    }

    /// A QEMU that can't be run, or fails, leaves the VM on TCG.
    #[test]
    fn a_qemu_that_does_not_answer_is_tcg() {
        let env = Env::new("engine-none");
        let none = env.root.join("none");
        let on = |qemu: &Path| found(ARM, LINUX, qemu, None);
        assert_eq!(on(&none), Found::default());
        let broken = program(&env.root.join("broken"), "#!/bin/sh\nexit 1\n");
        assert_eq!(on(&broken), Found::default());
    }

    /// Only an arm64 VM on an x86-64 host asks: any other starts as it did.
    #[test]
    fn no_other_vm_asks() {
        let env = Env::new("engine-others");
        let qemu = stand_in(&env, "q", "swift\\n", CAN);
        let on = |os, arch| Host { os, arch };
        for (profile, host) in [
            (Profile::Q35X86_64, LINUX),
            (Profile::Q35X86_64, WINDOWS),
            (ARM, on(Os::Linux, Arch::Aarch64)),
            (ARM, on(Os::Mac, Arch::Aarch64)),
        ] {
            assert_eq!(found(profile, host, &qemu, None), Found::default());
            assert!(!emulated(profile, host, None));
        }
        assert!(asked(&env, "q").is_empty());
    }

    /// What is said of a VM names its accelerator once QEMU was asked, and waits for no answer.
    #[test]
    fn a_vms_kind_names_its_accelerator() {
        let env = Env::new("engine-kind");
        let qemu = stand_in(&env, "q", "swift\\ntcg\\n", CAN);
        env.set("REIMS_CTL_QEMU", &qemu);
        let vm = vm_with(&env, "27.3");
        let of = |what: &str| {
            let said = crate::cli::describe(&vm, LINUX, None);
            said.into_iter().find(|(k, _)| k == what).unwrap().1
        };
        assert!(of("kind").contains("emulated by TCG"), "{}", of("kind"));
        assert!(asked(&env, "q").is_empty());
        assert_eq!(installed_for(&vm, LINUX).name.as_deref(), Some("swift"));
        assert!(of("kind").contains("Ambrosia, swift)"), "{}", of("kind"));
        assert!(!of("audio").contains("arm64"), "{}", of("audio"));
        let said = report(&vm, LINUX).unwrap();
        assert!(
            said.starts_with("runs on swift\nit says: swift can run macOS on here\n"),
            "{said}"
        );
        assert_eq!(asked(&env, "q").len(), 4);
    }

    /// A VM with more memory than Rootstock starts with is refused before QEMU, with what to do, and
    /// its form notes it. One with just that much starts, and so does one on TCG, which takes more,
    /// and a suspended one, whose memory can't change.
    #[test]
    fn more_memory_than_the_accelerator_takes_is_refused() {
        let env = Env::new("engine-memory");
        let qemu = stand_in(&env, "q", "swift\\ntcg\\n", NOT_15);
        env.set("REIMS_CTL_QEMU", &qemu);
        let mut vm = vm_with(&env, "27.3");
        let mut older = vm_with(&env, "15.6");
        let most = ROOTSTOCK_MEMORY_MAX_MIB;
        vm.config.memory_mib = most;
        assert!(check_memory(&vm, LINUX).is_ok());
        (vm.config.memory_mib, older.config.memory_mib) = (256 << 10, 256 << 10);
        let name = vm.name().to_owned();
        std::fs::write(vm.dir.join("aux.img"), "").unwrap();
        let starts = |vm: &Vm| crate::runtime::preflight(vm, LINUX);
        for refused in [starts(&vm), check_memory(&vm, WINDOWS)] {
            assert_eq!(
                refused.unwrap_err().to_string(),
                format!(
                    "{name} has 256 GB of memory, and arm64 VMs take at most 188 GB for now: lower \
                     Memory in its settings, or run reims-ctl set {name} --memory 188G"
                )
            );
        }
        assert!(check_memory(&older, LINUX).is_ok());
        assert_eq!(crate::vm::parse_size_mib("188G").unwrap(), most);
        if Host::current() == LINUX || Host::current() == WINDOWS {
            let said = "Arm64 VMs take at most 188 GB for now.";
            assert_eq!(memory_over(most + 1, ARM).as_deref(), Some(said));
            assert_eq!(memory_over(most, ARM), None);
            assert_eq!(memory_over(most + 1, Profile::Q35X86_64), None);
        }
        std::fs::create_dir(vm.dir.join("suspended")).unwrap();
        starts(&vm).unwrap();
    }

    /// On Windows a VM on the accelerator gets part of the host's threads as vCPUs, and a start says
    /// so; on TCG, and on Linux, one for each thread. The settings keep what the VM asks for.
    #[test]
    fn a_vm_on_the_accelerator_gets_fewer_vcpus_on_windows() {
        let own = Some("swift");
        for (present, most) in [(4, 2), (12, 8), (32, 8), (1, 1)] {
            assert_eq!(threads(WINDOWS, own, present).most, Some(most), "{present}");
            for (host, engine) in [(WINDOWS, None), (LINUX, own), (LINUX, None)] {
                assert_eq!(threads(host, engine, present), present.into());
            }
        }
        let env = Env::new("engine-cpus");
        let mut vm = vm_with(&env, "27.3");
        vm.config.cpus = 16;
        let smp = |host, engine: Option<&str>| {
            let ctx = crate::qemu::Ctx {
                host_cpus: 12,
                engine: engine.map(String::from),
                ..crate::qemu::tests::arm64_ctx(host)
            };
            let args = crate::qemu::invocation(&vm, &ctx).unwrap().args;
            args[args.iter().position(|a| a == "-smp").unwrap() + 1].clone()
        };
        assert_eq!(smp(WINDOWS, own), "8");
        assert_eq!(smp(WINDOWS, None), "12");
        assert_eq!(smp(LINUX, own), "12");
    }

    /// A report doesn't say of the accelerator that runs the VM that it can't, as where the disk was
    /// read while macOS wrote to it.
    #[test]
    fn what_runs_a_vm_is_not_said_to_be_refused() {
        let why = "reims-ctl can't tell which macOS it has".to_owned();
        let refused = [("swift".to_owned(), why.clone())];
        assert_eq!(runs_on(Some("swift"), &refused), "runs on swift\n");
        assert_eq!(
            runs_on(None, &refused),
            format!("runs on tcg\nnot on swift, which QEMU lists: {why}\n")
        );
    }

    /// A report names the monitor the VM's last start ran with, which an update replaces while the VM
    /// runs on, and the one that is installed now.
    #[test]
    fn a_report_names_the_monitor_a_vm_ran_with() {
        let env = Env::new("engine-monitor");
        let qemu = stand_in(&env, "bin", "swift\n", CAN);
        env.set("REIMS_CTL_QEMU", &qemu);
        let vm = vm_with(&env, "27.3");
        let says = |line: &str| {
            let said = report(&vm, LINUX).unwrap();
            assert!(said.lines().any(|l| l == line), "no {line:?} in {said}");
        };
        let own = args(ARM, LINUX, Some("swift"), None);
        assert_eq!(monitor_line(&qemu, &own), None);
        says("the monitor its last start names, by SHA-256: none");
        says("the installed one: none");

        let share = env.root.join("share/qemu");
        std::fs::create_dir_all(&share).unwrap();
        std::fs::write(share.join("swift.bin"), "abc").unwrap();
        // FIPS 180's own example.
        let abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        let line = monitor_line(&qemu, &own).unwrap();
        assert_eq!(line, format!("{MONITOR}{abc}"));
        assert_eq!(monitor_line(&qemu, &args(ARM, LINUX, None, None)), None);
        let log = format!("a start\n{line}\n#!/bin/sh\n----\n{MONITOR}of the guest's\n");
        std::fs::write(vm.qemu_log(), log).unwrap();
        std::fs::write(share.join("swift.bin"), "a newer one").unwrap();
        says(&format!(
            "the monitor its last start names, by SHA-256: {abc}"
        ));
        let newer = monitor(&qemu, "swift").unwrap();
        assert_ne!(newer, abc);
        says(&format!("the installed one: {newer}"));
    }

    /// A VM in `env` that runs on the monitor `holds`, which is installed: the VM, what stands for its
    /// QEMU, and the installed monitor's file.
    #[cfg(unix)]
    pub(crate) fn started_on(env: &Env, holds: &str) -> (Vm, std::process::Child, PathBuf) {
        let qemu = stand_in(env, "bin", "rootstock\\n", CAN);
        env.set("REIMS_CTL_QEMU", &qemu);
        let share = env.root.join("share/qemu");
        std::fs::create_dir_all(&share).unwrap();
        let installed = share.join("rootstock.bin");
        std::fs::write(&installed, holds).unwrap();
        let vm = vm_with(env, "27.3");
        let line = monitor_line(&qemu, &args(ARM, LINUX, Some("rootstock"), None)).unwrap();
        std::fs::write(vm.qemu_log(), format!("a start\n{line}\n----\n")).unwrap();
        let mut sh = Command::new("sh");
        sh.args(["-c", "echo $$ > \"$0\"; read _; :"]);
        sh.arg(vm.pidfile()).args(["-accel", "rootstock"]);
        let runs = crate::runtime::writes_its_pid(&mut sh, &vm.pidfile());
        (vm, runs, installed)
    }

    /// A VM that runs on another monitor than the installed one says so, with what brings it to that:
    /// not one that is off, runs on the installed one, or whose log names none
    #[cfg(unix)]
    #[test]
    fn a_vm_that_runs_on_an_older_monitor_says_so() {
        let env = Env::new("engine-old-monitor");
        let (vm, mut runs, installed) = started_on(&env, "one");
        assert_eq!(old_monitor(&vm, LINUX), None);
        std::fs::write(&installed, "another").unwrap();
        let first = format!(
            "{} still uses the older Rootstock it was started with. ",
            vm.name()
        );
        let told = |host, way: &str| {
            let said = old_monitor(&vm, host).unwrap();
            assert_eq!(said, format!("{first}{way}"));
        };
        let shut_down = "Shut macOS down and start the VM again to use the new one.";
        told(
            LINUX,
            "Suspend and resume it, or shut it down and start it, to use the new one.",
        );
        told(WINDOWS, shut_down);
        assert!(
            crate::runtime::problems(&vm, LINUX)
                .iter()
                .any(|p| p.starts_with(&first))
        );
        // It came back from a suspend on the one it has.
        let kept = vm.dir.join("suspended-qemu/build/bin");
        std::fs::create_dir_all(&kept).unwrap();
        std::fs::write(kept.join(ARM.qemu_binary()), "").unwrap();
        told(LINUX, shut_down);

        let log = std::fs::read(vm.qemu_log()).unwrap();
        std::fs::write(vm.qemu_log(), "a start\n----\n").unwrap();
        assert_eq!(old_monitor(&vm, LINUX), None);
        std::fs::write(vm.qemu_log(), log).unwrap();
        runs.kill().unwrap();
        runs.wait().unwrap();
        assert_eq!(old_monitor(&vm, LINUX), None);
    }

    /// What is drawn before the QEMU was asked takes no VM for an emulated one: only its answer, that
    /// it has nothing but TCG or that its accelerator can't run here, does.
    #[test]
    fn a_qemu_that_was_not_asked_yet_is_not_tcg() {
        let env = Env::new("engine-known");
        let host = "x86-64 macOS guest (q35 and OpenCore, KVM)";
        for (at, names, check, then) in [
            ("own", "swift\\n", CAN, Known::Own("swift".into())),
            ("tcg", "tcg\\n", CAN, Known::Hosts),
            ("cannot", "swift\\n", "echo no; exit 1", Known::Hosts),
        ] {
            env.set("REIMS_CTL_QEMU", stand_in(&env, at, names, check));
            let before = known(ARM, LINUX);
            assert_eq!(before, Known::Unasked, "{at}");
            assert_eq!(why_slow(ARM, LINUX), None);
            assert!(!before.emulates(ARM, LINUX));
            assert!(!before.describe(ARM, LINUX).contains("TCG"));
            assert!(asked(&env, at).is_empty(), "a drawing asks nothing");
            installed(ARM, LINUX);
            let after = known(ARM, LINUX);
            assert_eq!(after, then, "{at}");
            assert_eq!(after.emulates(ARM, LINUX), then == Known::Hosts);
            assert_eq!(
                after.describe(ARM, LINUX).contains("TCG"),
                then == Known::Hosts
            );
        }
        // Why it is slow: the accelerator's own word, or that it is not whole and what to do.
        let lost = "echo \"Rootstock can't run here: the monitor 'rootstock.bin' was not found\"";
        for (at, check, why) in [
            (
                "said",
                "echo \"Rootstock can't run here: no KVM\"",
                "Rootstock can't run here: no KVM.",
            ),
            ("lost", lost, "Rootstock isn't installed with this QEMU: "),
        ] {
            let check = format!("{check}; exit 1");
            env.set("REIMS_CTL_QEMU", stand_in(&env, at, "rootstock\\n", &check));
            installed(ARM, LINUX);
            let said = why_slow(ARM, LINUX).unwrap();
            assert!(said.starts_with(why), "{said}");
            assert!(!wants_hypervisor_platform(WINDOWS), "{at}");
        }
        // Windows runs no stand-in by the name that an installed QEMU has there.
        #[cfg(unix)]
        {
            let dir = |at: &str| {
                let bin = env.root.join(at).join("bin");
                std::fs::create_dir_all(&bin).unwrap();
                let qemu = env.root.join(at).join("qemu-system-aarch64");
                std::fs::rename(qemu, bin.join(ARM.qemu_binary())).unwrap();
                lacks_monitor(LINUX, &env.root.join(at))
            };
            assert_eq!(["lost", "said", "own"].map(dir), [true, false, false]);
        }
        // Where there is nothing to ask, the host's accelerator is known at once.
        assert_eq!(
            known(Profile::Q35X86_64, LINUX).describe(Profile::Q35X86_64, LINUX),
            host
        );
        let mac = Host {
            os: Os::Mac,
            arch: Arch::Aarch64,
        };
        assert_eq!(known(ARM, mac), Known::Hosts);
    }

    /// Rootstock's two words on a Windows without its hypervisor tell that the Windows Hypervisor
    /// Platform is what it lacks, and a QEMU that has only TCG lacks nothing.
    #[test]
    fn the_hypervisor_platform_is_missed_only_by_an_accelerator_that_needs_it() {
        let env = Env::new("engine-platform");
        let off = "echo \"Rootstock can't run here: Windows has no WinHvPlatform.dll: turn on the \
                   Windows feature 'Windows Hypervisor Platform', and restart the PC\"; exit 1";
        let idle = "echo \"Rootstock can't run here: this Windows runs no hypervisor: turn on the \
                    CPU's virtualization in the PC's BIOS, and the Windows feature 'Windows \
                    Hypervisor Platform'\"; exit 1";
        let old = "echo \"Rootstock can't run here: this Windows is too old: its Windows Hypervisor \
                   Platform has no WHvSuspendPartitionTime\"; exit 1";
        for (at, names, check, wants) in [
            ("off", "rootstock\\n", off, true),
            ("idle", "rootstock\\n", idle, true),
            ("old", "rootstock\\n", old, false),
            ("on", "rootstock\\n", CAN, false),
            ("tcg", "tcg\\nwhpx\\n", off, false),
        ] {
            env.set("REIMS_CTL_QEMU", stand_in(&env, at, names, check));
            assert_eq!(wants_hypervisor_platform(WINDOWS), wants, "{at}");
            assert!(!wants_hypervisor_platform(LINUX), "{at}");
        }
    }

    /// Someone who can't open /dev/kvm is told by a start, doctor and the interfaces that the VM is
    /// several times slower for that, with the command that mends it. A refusal of another kind has
    /// Rootstock's words alone.
    #[test]
    fn a_missing_kvm_is_told_with_what_mends_it() {
        use std::io::ErrorKind;
        let env = Env::new("engine-kvm");
        let vm = vm_with(&env, "27.3");
        let denied = "your user may not open /dev/kvm: mostly the group kvm may";
        let group = "add yourself to the kvm group (sudo usermod -aG kvm $USER) and log in again";
        for (at, says, why, fix) in [
            ("denied", denied, Some(ErrorKind::PermissionDenied), group),
            (
                "none",
                "/dev/kvm can't be opened",
                Some(ErrorKind::NotFound),
                "(sudo modprobe kvm_intel, or kvm_amd on an AMD CPU)",
            ),
            ("cpu", "this CPU has no AVX2", None, "this CPU has no AVX2"),
        ] {
            let says = format!("Rootstock can't run here: {says}");
            let check = format!("echo \"{says}\"; exit 1");
            env.set("REIMS_CTL_QEMU", stand_in(&env, at, "rootstock\\n", &check));
            let of = || {
                let note = note(&vm, LINUX).unwrap();
                (note, why_slow(ARM, LINUX).unwrap(), wants_kvm(LINUX))
            };
            let (note, slow, wants) = match why {
                Some(why) => crate::host::tests::with_no_kvm(why, of),
                None => of(),
            };
            assert!(
                note.starts_with("it runs on TCG, QEMU's emulation, several times slower"),
                "{note}"
            );
            assert!(note.contains(&says) && note.ends_with(fix), "{note}");
            assert!(slow.ends_with(&format!("{fix}.")), "{slow}");
            assert_eq!(wants, why.is_some(), "{at}");
            assert!(!wants_kvm(WINDOWS), "{at}");
        }
    }

    /// On a Windows PC Rootstock itself says whether it runs, whoever made the processor: where it can,
    /// its VMs are on it, and where Windows gives it no timer, a start, doctor and the create screen
    /// say so and the VMs are on TCG.
    #[test]
    fn rootstock_decides_on_a_windows_pc_whatever_its_processor() {
        let env = Env::new("engine-maker");
        let why = "Rootstock can't run here: Windows gives a virtual machine no TSC deadline timer on \
                   this PC, and no rate of its other timer";
        let no_timer = format!("echo \"{why}\"; exit 1");
        for (at, brand) in [
            ("intel", "Intel(R) Core(TM) i7-8700B CPU @ 3.20GHz"),
            ("amd", "AMD Ryzen 5 7600 6-Core Processor"),
        ] {
            crate::host::tests::with_cpu_brand(Some(brand), || {
                env.set("REIMS_CTL_QEMU", stand_in(&env, at, "rootstock\\n", CAN));
                let found = installed(ARM, WINDOWS);
                assert_eq!(found.name.as_deref(), Some("rootstock"), "{at}");
                assert_eq!(asked(&env, at).len(), 2, "{at}");
                assert_eq!(refused_note(&found, "arm64 VMs run"), None);
                assert_eq!(why_slow(ARM, WINDOWS), None, "{at}");

                let at = format!("{at}-no-timer");
                env.set(
                    "REIMS_CTL_QEMU",
                    stand_in(&env, &at, "rootstock\\n", &no_timer),
                );
                let found = installed(ARM, WINDOWS);
                assert_eq!(found.name, None, "{at}");
                let note = format!(
                    "arm64 VMs run on TCG, QEMU's emulation, several times slower, and not on \
                     Rootstock: {why}"
                );
                assert_eq!(refused_note(&found, "arm64 VMs run"), Some(note));
                assert_eq!(why_slow(ARM, WINDOWS), Some(format!("{why}.")), "{at}");
                assert!(!wants_hypervisor_platform(WINDOWS), "{at}");
            });
        }
    }

    /// The accelerator a running QEMU has, by its command line on each system.
    #[test]
    fn a_running_vms_accelerator_is_its_own() {
        let of = |line: &[u8]| accel_in(line).and_then(|n| own(&n));
        assert_eq!(of(b"/q/qemu\0-accel\0tcg,thread=multi\0-cpu\0max\0"), None);
        assert_eq!(of(b"/q/qemu\0-accel\0swift\0-m\x004G\0").unwrap(), "swift");
        assert_eq!(
            of(b"\"C:\\q\\qemu.exe\" -accel swift,a=b -m 4G").unwrap(),
            "swift"
        );
        // Windows quotes an argument with a space in it, as the folder of a VM can have.
        let quoted = br#""C:\q\qemu.exe" -accel "swift,store=C:\Users\A B\x" -m 4G"#;
        assert_eq!(of(quoted).unwrap(), "swift");
        assert_eq!(of(b"/q/qemu\0-m\x004G\0"), None);
        for no in ["", "a b", "a,b", "a=b"] {
            assert_eq!(own(no), None, "{no}");
        }
    }
}
