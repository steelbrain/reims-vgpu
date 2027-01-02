//! Bug reports: a zip of a VM's logs, its settings, the exact QEMU command, what the host is
//! and vulkaninfo's whole report of it, in the downloads folder, for someone to attach to a
//! report. A running VM's library is asked first for its degradation counts as they are then,
//! twice, [`PACING_SPAN`] apart, before anything else of the report runs on the host
//! ([`ask_pacing`]), so its QEMU log in the zip ends with them, its build, and its pacing line over
//! those 10 s: what limits a slow app (docs/conventions.md, "The pacing line"). state.txt says
//! so only where those lines are in the log after the asks. A running VM whose QEMU reims-ctl start
//! did not start, as a script an older reims-ctl command wrote or a QEMU run by hand starts one,
//! has the log of an earlier start, and its library writes its lines to that QEMU's output:
//! state.txt and system.txt say so ([`mod@run`]). A stopped VM's state.txt says why it stopped, and
//! whether the counts its log holds are as of the run's end ([`stopped_state`]): a QEMU killed or
//! crashed wrote none at its end. system.txt's head names reims-ctl's build, the VM's library's (as
//! its QEMU log names it, or the running QEMU's program where reims-ctl start did not start it),
//! and the install's, and says so where they differ ([`builds`]); then come doctor's lines
//! ([`crate::cli::doctor_lines`]), and in its guest section the macOS version the VM's disk names
//! ([`guest_macos`]). On a Linux host, system.txt sets a running VM's QEMU command line against
//! what reims-ctl start would run now, flag by flag ([`command_section`]). On a Windows host,
//! display-resets.txt holds Windows' own record of display driver resets and GPU engine hangs
//! around the VM's last run, and of its own stops since ([`resets`]); on a Linux host, what its
//! kernel said of GPU faults then, as far as the user may read it ([`kernel`]), and system.txt what
//! it said of KVM, and whether KVM leaves the interrupts between a VM's processors to the host's
//! ([`facts`]). system.txt says too which firmware the VM boots, what kind of address the host's
//! name servers have, what the PCI devices are that the VM is given, and on a Linux host what it
//! has taken out of memory, how far its processors are in demand, what a running VM has in swap and
//! what file system the VM's disk is on; and on every host what battery it has, and where its way to
//! macOS's menu bar ended in the VM's last two starts ([`mod@battery`]). gpu-check.txt says whether the host's GPU and driver answer right, checked by the VM's own QEMU
//! ([`mod@gpu_check`]).
//! guest-panic.txt, where there is one, is the text of the last panic of its kernel that an x86-64
//! VM's macOS left in the firmware's variables ([`crate::firmware_vars::last_panic`]). wireless.txt says how the
//! VM's Wi-Fi, Bluetooth and AirDrop stand, and holds no name or address ([`mod@wireless`]). Every
//! file written into the zip
//! goes through [`private`] so known host and VM values (home directory, user name in paths, MAC,
//! OpenCore identity, USB and disk serials, and secret environment values) are replaced with
//! stand-ins, and system.txt leaves out the host name, user id and display serial numbers.

mod battery;
mod facts;
mod gpu_check;
mod kernel;
mod private;
mod resets;
mod run;
mod wireless;
pub use gpu_check::LIMIT as GPU_CHECK_LIMIT;
#[cfg(test)]
pub(crate) use wireless::TARGETS as WIRELESS_TARGETS;
pub(crate) use wireless::{driver_refused, on_iwd};

#[cfg(windows)]
pub(crate) use resets::days_from_civil;

use crate::first_boot;
use crate::gpu::GpuInfo;
use crate::host::{Host, Os};
use crate::runtime;
use crate::vm::Vm;
use anyhow::{Context, Result};
use reims_restore::sys::steps;
use serde_json::json;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

/// The last `lines` lines of the VM's log `file`, for someone else to read: with stand-ins for the
/// user's and the VM's own values, as a report has them.
pub fn shared_tail(vm: &Vm, file: &Path, lines: usize) -> String {
    let end = runtime::tail(file, lines);
    let shared = private::Private::for_vm(vm, &wireless::Host::this());
    let end = wireless::without_private(end.as_bytes());
    String::from_utf8_lossy(&shared.scrub_log(&end)).into_owned()
}

/// The most of one log a report takes: its end. The most of each of a tool's streams it takes:
/// their start.
const LOG_CAP: u64 = 64 << 20;

/// The most of the first start's log a report takes, of its start and of its end.
const FIRST_CAPS: [u64; 2] = [1 << 20, 3 << 20];

/// How long one run of vulkaninfo may take: a GPU driver that hangs can hold it forever, and
/// the report goes on without the rest of its output.
pub const VULKANINFO_LIMIT: Duration = Duration::from_secs(30);

/// How long an ask of Windows PowerShell may take ([`powershell`]): WMI, which answers it, can be
/// slow or hang, and the report goes on without it.
const POWERSHELL_LIMIT: Duration = Duration::from_secs(30);

/// What Windows PowerShell runs for system.txt's section on a Windows host's computer: Windows'
/// name, version and build, each CPU's name with its cores and threads, and the memory Windows
/// has; and last each connected network adapter's name servers, whose addresses never reach the
/// report ([`facts::take_name_servers`]). The names of the computer and its owner are not asked for.
const COMPUTER_QUERY: &str = "$ProgressPreference = 'SilentlyContinue'; \
    Get-CimInstance Win32_OperatingSystem | ForEach-Object { \
    '{0}  {1}' -f $_.Caption, $_.Version }; \
    Get-CimInstance Win32_Processor | ForEach-Object { \
    'cpu: {0}, {1} cores, {2} threads' -f $_.Name.Trim(), $_.NumberOfCores, \
    $_.NumberOfLogicalProcessors }; \
    Get-CimInstance Win32_OperatingSystem | ForEach-Object { \
    'memory: {0} KiB' -f $_.TotalVisibleMemorySize }; \
    Get-CimInstance Win32_NetworkAdapterConfiguration -Filter 'IPEnabled=TRUE' | \
    ForEach-Object { 'dns: ' + ($_.DNSServerSearchOrder -join ' ') }";

/// What Windows PowerShell runs for system.txt's display adapters: a line an adapter, its name,
/// its PnP device ID (`PCI\VEN_10DE&DEV_2204&...`, its vendor and device IDs among it) and its
/// driver package's version, as Windows' `Win32_VideoController` gives them. It names a GPU whose
/// Vulkan driver is broken or absent, which the section of Vulkan GPUs cannot: a manifest's probe
/// finds only what its driver answers. Progress records are off, here and in [`COMPUTER_QUERY`],
/// so none reaches stderr as CLIXML.
const ADAPTERS_QUERY: &str = "$ProgressPreference = 'SilentlyContinue'; \
    Get-CimInstance Win32_VideoController | ForEach-Object { \
    '{0}  [{1}]  driver {2}' -f $_.Name, $_.PNPDeviceID, $_.DriverVersion }";

/// How long the ask for a running VM's counts waits for QMP's greeting and its answer: QMP takes
/// one client at a time, so the ask waits while another holds it (reims-ctl's viewer holds it
/// for one exchange at a time, a frame or a batch of input).
const COUNTS_WAIT: Duration = Duration::from_secs(3);

/// The property of reims-graphics-pci whose set to true has the library write its degradation
/// counts into QEMU's log (vendor/qemu hw/display/reims-graphics-pci.c): the log's writer in the
/// library has the lines when QMP answers, and writes them then ([`log_with`]).
const COUNTS_PROPERTY: &str = "x-write-counts";

/// How far apart the report's two asks for the counts are: the span the library's pacing line
/// covers, which it writes at the second.
pub const PACING_SPAN: Duration = Duration::from_secs(10);

/// launch.sh's comment ([`bundle`]): the command is the one the VM's settings give, to which a
/// start's one-off `--extra-args` and `--env` add, and the start writes its own into its log.
const LAUNCH_COMMENT: &str = "the QEMU command reims-ctl start runs from the VM's settings.\n\
     The last start's own command, with any --extra-args and --env it was given, is at the head \
     of its QEMU log, logs/qemu.log.";

pub fn bundle(vm: &Vm, host: Host) -> Result<PathBuf> {
    // The report leaves the host's Wi-Fi card as it is.
    crate::airdrop::by_the_driver(|| bundle_with(vm, host, "vulkaninfo", &wireless::Host::this()))
}

/// [`bundle`], with the program it runs as `vulkaninfo`: a test names none there is, as the
/// host's opens its GPU; and with the files the host's radios are read from.
fn bundle_with(vm: &Vm, host: Host, vulkaninfo: &str, radios: &wireless::Host) -> Result<PathBuf> {
    let stamp = runtime::now_stamp("%Y%m%d-%H%M%S");
    let out = crate::paths::downloads_dir().join(format!("reims-ctl-{}-{stamp}.zip", vm.name()));
    let mut zip = Zip::new(private::Private::for_vm(vm, radios));
    let prefix = format!("reims-ctl-{}-{stamp}", vm.name());
    // First, before vulkaninfo loads the host's GPU, and so before the logs are read: the
    // counts, the build and the pacing line of the 10 s between the two asks.
    let running = runtime::pid(vm);
    let run = the_run(vm, PACING_SPAN, COUNTS_WAIT);
    let vulkaninfo = run_limited(&mut Command::new(vulkaninfo), VULKANINFO_LIMIT);
    let command = match &run.running {
        Some(qemu) if host.os == Os::Linux => Some(command_section(vm, host, qemu)),
        _ => None,
    };
    let system = system_info(
        host,
        &runtime::warnings(vm, host),
        &vulkaninfo.end,
        &run.head,
        &guest_macos(vm),
        command.as_deref(),
    );
    let mut commands = vec![vm.config.extra_args.join(" ")];
    commands.push(resets::ends(&vm.qemu_log()).0);
    let system = system
        + &facts_sections(&[
            ("accelerator", crate::engine::report(vm, host)),
            ("firmware", facts::firmware(vm)),
            (
                "processors",
                (host.os == Os::Linux).then(|| facts::processors(Path::new("/"), running)),
            ),
            (
                "the VM's memory",
                (running.filter(|_| host.os == Os::Linux))
                    .map(|pid| facts::swapped(Path::new("/"), pid)),
            ),
            (
                "the VM's disk",
                (host.os == Os::Linux)
                    .then(|| facts::disk(crate::copy::file_system_of(&vm.disk()).as_deref())),
            ),
            (
                "passed-through PCI devices",
                facts::passed_through(Path::new("/"), &commands).filter(|_| host.os == Os::Linux),
            ),
            ("battery", Some(battery::report(vm, host))),
        ]);
    let mut state = run.state;
    state.extend(aes_in_log(&runtime::run_log(&vm.qemu_log())));
    zip.add(&format!("{prefix}/system.txt"), system.as_bytes())?;
    zip.add(
        &format!("{prefix}/vulkaninfo.txt"),
        vulkaninfo.report("vulkaninfo").as_bytes(),
    )?;
    let check = gpu_check::report(vm, host);
    zip.add(&format!("{prefix}/gpu-check.txt"), check.as_bytes())?;
    if let Ok(t) = steps::read(vm.dir.join(crate::vm::CONFIG_FILE)) {
        zip.add(&format!("{prefix}/vm.toml"), &t)?;
    }
    if let Ok(inv) = runtime::invocation_for_print(vm, host, false) {
        // With the vCPUs the command gives a VM asking for more than this host has.
        let threads = crate::engine::threads_for(vm, host);
        let cpus = crate::create::cpus_comment(vm.config.cpus, threads);
        zip.add(
            &format!("{prefix}/launch.sh"),
            inv.shell_script(&format!("{LAUNCH_COMMENT}{cpus}"))
                .as_bytes(),
        )?;
    }
    if let Some(panic) = crate::firmware_vars::last_panic(vm) {
        state.push_str("macOS's kernel panicked: guest-panic.txt has what it said the last time\n");
        zip.add(&format!("{prefix}/guest-panic.txt"), panic.as_bytes())?;
    }
    zip.add(&format!("{prefix}/state.txt"), state.as_bytes())?;
    let radios = wireless::report(vm, host.os, radios, running);
    zip.add(&format!("{prefix}/wireless.txt"), radios.as_bytes())?;
    if host.os == Os::Windows {
        let record = resets::report(vm, running.is_some());
        zip.add(&format!("{prefix}/display-resets.txt"), record.as_bytes())?;
    }
    if host.os == Os::Linux {
        let record = kernel::report(&resets::around(vm, running.is_some()));
        zip.add(&format!("{prefix}/display-resets.txt"), record.as_bytes())?;
    }
    if running.is_some() {
        keep_console(vm, COUNTS_WAIT);
    }
    if let Ok(rd) = steps::read_dir(vm.logs_dir()) {
        let mut files: Vec<PathBuf> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_file())
            .collect();
        files.sort();
        for f in files {
            let name = f.file_name().unwrap().to_string_lossy();
            let read = if name.contains(".first.") {
                read_ends(&f, FIRST_CAPS)
            } else {
                read_tail(&f, LOG_CAP)
            };
            // One log that can't be read, as on Windows one another program holds, costs that log.
            let mut data = read
                .unwrap_or_else(|e| format!("reims-ctl can't read {name}: {e:#}\n").into_bytes());
            if name.starts_with("qemu") {
                data = wireless::without_private(&data);
            }
            zip.add(&format!("{prefix}/logs/{name}"), &data)?;
        }
    }
    // Last, and whole: a stop of the report meanwhile leaves no zip that can't be opened.
    crate::record::replace(&out, &zip.finish())
        .with_context(|| format!("write {}", out.display()))?;
    Ok(out)
}

/// Puts what the guest of the running `vm` wrote to its console into the VM's serial log, where a
/// VM with logs off has it in QEMU's memory alone ([`first_boot::console_since`]): the report takes it
/// from there, as the next one does, since QEMU gives it out once.
fn keep_console(vm: &Vm, wait: Duration) {
    let Some(said) = first_boot::console_since(vm, wait).filter(|s| !s.is_empty()) else {
        return;
    };
    let log = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(vm.serial_log());
    let _ = log.and_then(|mut f| f.write_all(said.as_bytes()));
}

/// What a report of `vm` holds that its user may not want to post, a sentence for after it is
/// written: the stand-ins ([`private`]) are for none of it.
pub fn still_private(vm: &Vm) -> String {
    let wrote = |e: std::fs::DirEntry| {
        let serial = e.file_name().to_string_lossy().starts_with("serial");
        serial && e.metadata().is_ok_and(|m| m.len() > 0)
    };
    let console = std::fs::read_dir(vm.logs_dir()).is_ok_and(|d| d.flatten().any(wrote));
    format!(
        "Look through it before you post it: it has the VM's name, what hardware this computer has{} \
         after a crash, what was in the CPU's registers",
        match console {
            true => ", what macOS wrote to its console and,",
            false => " and,",
        }
    )
}

/// What a report says of a VM's run ([`the_run`]): state.txt, and the head of system.txt's
/// reims-ctl section, which names the builds ([`builds`]); and what it knows of the running QEMU,
/// for a running VM.
struct Run {
    state: String,
    head: String,
    running: Option<run::Running>,
}

/// What a report says of `vm`'s run, made first, before anything else of the report runs on the
/// host. For a running VM, whether its guest stands still, and why ([`runtime::paused`]), and which
/// QEMU runs it ([`run::identify`]): where reims-ctl start did not start it, state.txt says so and
/// the head names the library build of that QEMU's program and the last start's apart; and its
/// library is asked for its counts twice, `span` apart, each ask waiting up to `wait`
/// ([`ask_pacing`]). For a stopped VM, why it stopped ([`not_running`]). The head names the library
/// build the VM's QEMU log names then, where it is the VM's.
fn the_run(vm: &Vm, span: Duration, wait: Duration) -> Run {
    let log = vm.qemu_log();
    let install = crate::install::Install::load().ok().flatten();
    let install = install.as_ref().map(|i| i.commit.as_str());
    let in_log = || {
        read_tail(&log, LOG_CAP)
            .ok()
            .and_then(|b| library_build(&String::from_utf8_lossy(&b)))
    };
    let Some(p) = runtime::pid(vm) else {
        let log = runtime::run_log(&log);
        let state = not_running(vm, &log);
        let head = builds(env!("REIMS_CTL_STAMP"), &Library::Log(in_log()), install);
        return Run {
            state,
            head,
            running: None,
        };
    };
    let running = run::identify(vm, p);
    let runs = match runtime::paused(vm, wait) {
        Ok(Some(why)) => format!("paused, pid {p}: {}", why.explain(vm)),
        _ => format!("running, pid {p}"),
    };
    let asked = ask_pacing(&vm.qmp_socket(), &log, span, wait);
    let (state, library) = match running.says() {
        None => (format!("{runs}\n{asked}\n"), Library::Log(in_log())),
        Some(says) => (
            format!("{runs}\n{says}\n{asked}\n"),
            Library::Running {
                commit: running.exe.as_deref().and_then(run::install_commit),
                exe: running.exe.clone(),
                last: in_log(),
                last_start: running.last_start.as_ref().map(|s| s.text.clone()),
            },
        ),
    };
    let head = builds(env!("REIMS_CTL_STAMP"), &library, install);
    Run {
        state,
        head,
        running: Some(running),
    }
}

/// system.txt's section on the running QEMU's command line, on Linux: its flags against those of
/// what reims-ctl start would run now ([`run::command_apart`]), as `start --headless` runs them
/// where the start of `running` was headless.
fn command_section(vm: &Vm, host: Host, running: &run::Running) -> String {
    let headless = running.not_last.is_none() && runtime::started_headless(vm);
    let now = runtime::invocation_for_print(vm, host, headless);
    let now = now.as_ref().map_err(|e| format!("{e:#}"));
    run::command_apart(crate::os::cmdline(running.pid).as_deref(), now)
}

/// How QEMU's warning goes, in the VM's QEMU log, where the guest's CPU asks for AES instructions
/// and the host gives KVM none for it: `host doesn't support requested feature:
/// CPUID[eax=01h].ECX.aes [bit 25]`.
const QEMU_NO_AES: &str = "host doesn't support requested feature: CPUID[eax=01h].ECX.aes";

/// state.txt's line where `log`, the VM's QEMU log, holds QEMU's warning that the host gave the
/// guest no AES instructions ([`QEMU_NO_AES`]); None where it holds none.
fn aes_in_log(log: &str) -> Option<String> {
    let warned = log.lines().any(|l| l.contains(QEMU_NO_AES));
    warned.then(|| {
        format!(
            "logs/qemu.log: QEMU gave the guest no AES instructions (AES-NI), as this host's CPU \
             gives VMs none (\"{QEMU_NO_AES}\"): the guest does its encryption in software\n"
        )
    })
}

/// How system.txt's guest line starts where no source names the guest's macOS ([`guest_macos`]).
const UNKNOWN_MACOS: &str = "guest macOS version: unknown";

/// system.txt's guest line: each macOS release `vm`'s disk holds, read from the
/// SystemVersion.plist an install keeps on the disk ([`crate::macos::on_disk`]), with where it comes from and how old it can be: it is as of the disk's last write, whose time
/// it names. [`UNKNOWN_MACOS`] where the disk names none, with why.
fn guest_macos(vm: &Vm) -> String {
    let disk = vm.disk();
    let found = match crate::macos::on_disk(&disk, vm.config.disk_format) {
        Ok(found) => found,
        Err(e) => return format!("{UNKNOWN_MACOS}: reims-ctl can't read its disk: {e:#}"),
    };
    if found.is_empty() {
        return format!("{UNKNOWN_MACOS}: reims-ctl finds no macOS on its disk");
    }
    let releases: Vec<String> = found.iter().map(crate::macos::Macos::describe).collect();
    let written = std::fs::metadata(&disk).and_then(|m| m.modified());
    let written = match written.ok().and_then(run::micros) {
        Some(t) => format!(", as of the disk's last write, {}", run::utc(t)),
        None => String::new(),
    };
    format!(
        "guest macOS version: {}, from the SystemVersion.plist on its disk{written}",
        releases.join(" and ")
    )
}

/// Asks the VM on QMP's `socket` to write its library's degradation counts into its QEMU log now
/// (reims-graphics-pci's [`COUNTS_PROPERTY`]), with its build and, at an ask 2 to 60 s after
/// another, its pacing line. A VM on VMware SVGA has no such property, and QMP says so. It waits
/// up to `wait` for QMP's greeting and each answer: [`COUNTS_WAIT`] for a report.
fn ask(socket: &Path, wait: Duration) -> Result<()> {
    let mut qmp = crate::qmp::Qmp::connect(socket, wait)?;
    qmp.set_display(COUNTS_PROPERTY, json!(true))
}

/// How the lines start that an ask has the library write, each of which proves its lines reached
/// the log: its build line, which every ask writes after the counts, and the counts line, which
/// it writes where they changed (docs/conventions.md, "The pacing line"). The library's writer
/// puts them on its QEMU's stderr as QMP answers, so they are in the log then or a moment later
/// where that is QEMU's stderr, and never where it is not, as for a QEMU reims-ctl start did not
/// start.
const ASK_LINES: [&str; 2] = ["reims-vgpu: build ", COUNTS_LINE];

/// How the library's pacing line starts, which an ask 2 to 60 s after another writes.
const PACING_LINE: &str = "reims-vgpu: pacing ";

/// How long the file at `log` is now; 0 where there is none.
fn log_len(log: &Path) -> u64 {
    steps::metadata(log).map_or(0, |m| m.len())
}

/// What the file at `log` holds from byte `at` on, at most [`LOG_CAP`] bytes; from its start
/// where it is shorter, as after a rotation.
fn log_since(log: &Path, at: u64) -> String {
    use std::io::{Read, Seek, SeekFrom};
    let Ok(mut f) = steps::open(log) else {
        return String::new();
    };
    let at = if log_len(log) < at { 0 } else { at };
    let mut b = Vec::new();
    if f.seek(SeekFrom::Start(at)).is_ok() {
        let _ = f.take(LOG_CAP).read_to_end(&mut b);
    }
    String::from_utf8_lossy(&b).into_owned()
}

/// How long an answered ask's lines may take to reach the log: a write to a busy disk can stand
/// for hundreds of milliseconds.
const LOG_WAIT: Duration = Duration::from_secs(1);

/// [`log_since`] `at`, once it holds a line of `lines`, or after [`LOG_WAIT`] without one.
fn log_with(log: &Path, at: u64, lines: &[&str]) -> String {
    let began = Instant::now();
    loop {
        let since = log_since(log, at);
        let there = lines.iter().any(|l| since.contains(l));
        if there || began.elapsed() >= LOG_WAIT {
            return since;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// state.txt's line that says whether an ask's lines reached the log, which holds `since` after
/// the ask began ([`ASK_LINES`]).
fn counts_said(since: &str) -> String {
    if ASK_LINES.iter().any(|l| since.contains(l)) {
        "degradation counts: the library wrote them into logs/qemu.log for this report, where it \
         had counted any"
            .to_string()
    } else {
        "degradation counts: asked for this report, but no line of the ask's is in \
         logs/qemu.log after it: the library writes them to its QEMU's output (stderr)"
            .to_string()
    }
}

/// [`ask`]s once: state.txt's line that says whether the library wrote its counts into the QEMU
/// log at `log`, as its lines there from byte `at` on tell ([`counts_said`]): `at` is where the
/// log ended before the first of the report's asks.
fn ask_counts(socket: &Path, log: &Path, at: u64, wait: Duration) -> String {
    match ask(socket, wait) {
        Ok(()) => counts_said(&log_with(log, at, &ASK_LINES[..1])),
        Err(e) => format!("degradation counts: not written for this report: {e:#}"),
    }
}

/// [`ask`]s twice, `apart` apart, so the library writes its pacing line over the span between
/// the two at the second: state.txt's lines that say whether the counts and the pacing line are
/// in the QEMU log at `log` after the asks ([`counts_said`], [`PACING_LINE`]). Where the first
/// ask fails, the second is not made.
fn ask_pacing(socket: &Path, log: &Path, apart: Duration, wait: Duration) -> String {
    let (first, at) = (Instant::now(), log_len(log));
    if let Err(e) = ask(socket, wait) {
        return format!("degradation counts: not written for this report: {e:#}");
    }
    std::thread::sleep(apart.saturating_sub(first.elapsed()));
    let second = log_len(log);
    let counts = ask_counts(socket, log, at, wait);
    let pacing = if counts.contains("not written") {
        "pacing: not written for this report".to_string()
    } else if log_with(log, second, &[PACING_LINE]).contains(PACING_LINE) {
        format!(
            "pacing: the library wrote its line over the {} s between two asks into \
             logs/qemu.log",
            apart.as_secs()
        )
    } else if counts.contains("the library wrote them") {
        "pacing: no pacing line in logs/qemu.log after the second ask: the VM's library build \
         writes none"
            .to_string()
    } else {
        "pacing: not in logs/qemu.log, as the counts are not".to_string()
    };
    format!("{counts}\n{pacing}")
}

/// state.txt's lines for `vm`, which is not running and whose QEMU log ends with `log`: that it is
/// suspended or its first boot is left, where it is, and how its last run ended ([`stopped_state`]).
/// A first boot ends at the guest's reset, which QEMU does not trace, so a log that tells no end is
/// no sign of a crash there. A suspend ends QEMU with a `quit`, which it does trace.
fn not_running(vm: &Vm, log: &str) -> String {
    let ended = runtime::ended(vm, log);
    let suspended = crate::suspend::saved(vm);
    let first = if suspended {
        "suspended".to_string()
    } else if crate::first_boot::left(vm) {
        format!(
            "stopped, its first boot unfinished: reims-ctl start {} finishes it{}",
            vm.name(),
            crate::first_boot::panic(vm).map_or(String::new(), |said| format!(
                "\nmacOS stopped with an error, which resets the VM: {said} (logs/serial.log)"
            ))
        )
    } else {
        return stopped_state(log, ended);
    };
    match ended {
        None => format!("{first}\n"),
        Some(end) if !suspended && end.end == runtime::End::Untold => format!(
            "{first}\nlogs/qemu.log tells no end, as the guest's reset, which ends that boot, \
             leaves none; if it did not get there: {}\n",
            end.why
        ),
        ended => format!("{first}\n{}", stopped_state(log, ended)),
    }
}

/// state.txt's lines for a VM that is not running, whose QEMU log ends with `log`: why it
/// stopped, `ended` ([`runtime::ended`]), and whether the library's degradation counts in the log are as
/// of the run's end, which they are where QEMU exited, as the library writes them at the
/// process's exit; where it was killed, crashed or a fatal error ended it, the log's last are
/// from earlier in the run, or there are none. Only "stopped" for a run whose end its log does
/// not tell (an earlier reims-ctl's start).
fn stopped_state(log: &str, ended: Option<runtime::Stopped>) -> String {
    let Some(s) = ended else {
        return "stopped\n".to_string();
    };
    let counted = runtime::last_run_has(log, COUNTS_LINE);
    let counts = match (s.exited(), counted) {
        (true, _) => {
            "degradation counts: as of the run's end: the library writes them into logs/qemu.log \
             as QEMU exits, where it had counted any"
        }
        (false, true) => {
            "degradation counts: not as of the run's end, which wrote none: logs/qemu.log's last \
             are from earlier in the run"
        }
        (false, false) => {
            "degradation counts: none in logs/qemu.log from this run, whose end wrote none"
        }
    };
    format!("stopped: {}\n{counts}\n", s.why)
}

/// What `sh` runs for system.txt's section on a Linux host's clock ([`clock`]): the source its
/// kernel keeps time by, of those it has, then the lines of its log, where the user may read it,
/// that may be about the CPUs' time counters.
const CLOCK_QUERY: &str = "cd /sys/devices/system/clocksource/clocksource0 && \
     echo \"clock source: $(cat current_clocksource), of $(cat available_clocksource)\"; \
     { dmesg || journalctl -k -b --no-pager -o cat; } 2>/dev/null | grep -iE 'tsc|clocksource'";

/// system.txt's section on a Linux host's clock, of what [`CLOCK_QUERY`] wrote: its first line,
/// and of the kernel's lines the last 20 that its clock code or KVM wrote of the time counters,
/// and no other's, whose lines can hold a command of the user's. macOS reads the same counters as
/// the time, and a kernel that found them unfit says so, and keeps time by another source.
fn clock(said: &str) -> String {
    let kernels = |line: &str| {
        let line = match line.strip_prefix('[').and_then(|l| l.split_once("] ")) {
            Some((time, rest)) if time.trim().parse::<f64>().is_ok() => rest.trim_start(),
            _ => line,
        };
        let begins = [
            "tsc: ",
            "TSC ",
            "clocksource: ",
            "[Firmware Bug]: TSC ",
            "kvm: SMP vm created on host with unstable TSC",
        ];
        // Each source's own line as the kernel takes it on tells its limits alone.
        let limits = line.contains(": mask: 0x");
        (begins.iter().any(|b| line.starts_with(b)) && !limits).then(|| line.to_owned())
    };
    let mut lines = said.lines();
    let source = lines.next().unwrap_or_default().to_owned();
    let mut log: Vec<String> = lines.filter_map(kernels).collect();
    let log = log.split_off(log.len().saturating_sub(20));
    [vec![source], log].concat().join("\n")
}

/// How the library's line of its degradation counts starts (docs/conventions.md).
const COUNTS_LINE: &str = "reims-vgpu: degradation counts: ";

/// The library's build as a VM's QEMU log names it ([`library_build`]): the commit it was built
/// from and the metal2vulkan commit it was built on.
#[derive(Debug, Clone, PartialEq, Eq)]
struct LibraryBuild {
    commit: String,
    pin: String,
    /// Whether a report's ask wrote it, rather than the device's start.
    asked: bool,
}

/// The library's build as a VM's QEMU log `log` names it last: from the line a report's ask writes
/// (`reims-vgpu: build <commit> on metal2vulkan <pin>`) or the one its device writes as it starts
/// (`reims-vgpu <commit> on metal2vulkan <pin>; …`), whichever is later.
fn library_build(log: &str) -> Option<LibraryBuild> {
    log.lines().rev().find_map(|line| {
        let (before, after) = line.split_once(" on metal2vulkan ")?;
        let (lead, commit) = before.rsplit_once(' ')?;
        let asked = lead.ends_with("reims-vgpu: build");
        if !asked && !lead.ends_with("reims-vgpu") {
            return None;
        }
        let pin = after.split([';', ' ']).next()?.trim();
        (!commit.is_empty() && !pin.is_empty()).then(|| LibraryBuild {
            commit: commit.to_string(),
            pin: pin.to_string(),
            asked,
        })
    })
}

/// The commit a build stamp names (`build_stamp.rs`), without its dirty mark; `None` for
/// `unknown`.
fn commit_of(stamp: &str) -> Option<&str> {
    let commit = stamp.trim();
    let commit = commit.strip_suffix("-dirty").unwrap_or(commit);
    (!commit.is_empty() && commit != "unknown").then_some(commit)
}

/// The library build system.txt's head names ([`builds`]).
#[derive(Debug, Clone, PartialEq, Eq)]
enum Library {
    /// As the VM's QEMU log names it last: the VM's, where it is stopped or its running QEMU is
    /// the last start's.
    Log(Option<LibraryBuild>),
    /// The running QEMU is not the last start's ([`run::identify`]): its own build, the commit
    /// its program's install directory names where the host tells the program (Linux) and the
    /// directory is one of scripts/install-ctl.sh's ([`run::install_commit`]); and the last
    /// start's, as the log names it, with the start's time as its line writes it.
    Running {
        exe: Option<PathBuf>,
        commit: Option<String>,
        last: Option<LibraryBuild>,
        last_start: Option<String>,
    },
}

/// The head of system.txt's reims-ctl section: reims-ctl's build `ctl` (its stamp, `-dirty`
/// where its checkout had local changes, `unknown` outside one), the VM's library's `library`
/// ([`Library`]), with the metal2vulkan commit it was built on where its QEMU log names it, and
/// the commit of the install record, `install`, where there is one. Where the commits of those
/// known differ (a short commit matching a long one it begins), a first line says so: a reims-ctl
/// or a QEMU from another build than the install's is itself the answer to many reports. A
/// running QEMU reims-ctl start did not start has its own build named, and the last start's,
/// from the log, apart: that build is not the VM's.
fn builds(ctl: &str, library: &Library, install: Option<&str>) -> String {
    let vms = match library {
        Library::Log(l) => l.as_ref().map(|l| l.commit.as_str()),
        Library::Running { commit, .. } => commit.as_deref(),
    };
    let mut known: Vec<(&str, &str)> = Vec::new();
    if let Some(c) = commit_of(ctl) {
        known.push(("reims-ctl", c));
    }
    if let Some(c) = vms.and_then(commit_of) {
        known.push(("the VM's library", c));
    }
    if let Some(c) = install.and_then(commit_of) {
        known.push(("the install record", c));
    }
    let same = |a: &str, b: &str| a.starts_with(b) || b.starts_with(a);
    let differ = known
        .iter()
        .any(|(_, a)| known.iter().any(|(_, b)| !same(a, b)));
    let mut s = String::new();
    if differ {
        let names: Vec<String> = known.iter().map(|(n, c)| format!("{n} {c}")).collect();
        s.push_str(&format!("builds differ: {}\n", names.join(", ")));
    }
    s.push_str(&format!("build {ctl}\n"));
    match library {
        Library::Log(Some(l)) => s.push_str(&format!(
            "library build {} on metal2vulkan {} ({})\n",
            l.commit,
            l.pin,
            if l.asked {
                "the running VM's, at this report's ask"
            } else {
                "the VM's last start, in logs/qemu.log"
            }
        )),
        Library::Log(None) => s.push_str("library build: not in logs/qemu.log\n"),
        Library::Running {
            exe,
            commit,
            last,
            last_start,
        } => {
            s.push_str(&match (commit, exe) {
                (Some(c), Some(exe)) => format!(
                    "library build {c} (the running QEMU's, as its program's directory names it: \
                     {})\n",
                    exe.display()
                ),
                (_, Some(exe)) => format!(
                    "library build: not named by the running QEMU's program, {}\n",
                    exe.display()
                ),
                (_, None) => "library build: the running QEMU's is not known: reims-ctl start \
                              did not start it, so logs/qemu.log does not name it\n"
                    .to_string(),
            });
            let of = last_start
                .as_ref()
                .map(|t| format!(" of {t}"))
                .unwrap_or_default();
            s.push_str(&match last {
                Some(l) => format!(
                    "the last start's library build {} on metal2vulkan {}, in logs/qemu.log{of}\n",
                    l.commit, l.pin
                ),
                None => format!("the last start's library build: not in logs/qemu.log{of}\n"),
            });
        }
    }
    s
}

pub(crate) fn read_tail(p: &Path, cap: u64) -> Result<Vec<u8>> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = steps::open(p)?;
    let len = f.metadata()?.len();
    if len > cap {
        f.seek(SeekFrom::Start(len - cap))?;
    }
    let mut b = Vec::new();
    f.read_to_end(&mut b)?;
    Ok(b)
}

/// The file at `p`, or its first and its last bytes, as many as `caps` says, where it is longer than
/// both, with a line between them that says how many are left out.
fn read_ends(p: &Path, caps: [u64; 2]) -> Result<Vec<u8>> {
    use std::io::Read as _;
    let [first, last] = caps;
    let len = steps::metadata(p)?.len();
    if len <= first + last {
        return read_tail(p, len);
    }
    let mut b = Vec::new();
    steps::open(p)?.take(first).read_to_end(&mut b)?;
    let out = len - first - last;
    b.extend_from_slice(format!("\n(a report leaves out {out} bytes here)\n").as_bytes());
    b.extend(read_tail(p, last)?);
    Ok(b)
}

/// The sections of system.txt that `sections` has a text for, each under its title.
fn facts_sections(sections: &[(&str, Option<String>)]) -> String {
    (sections.iter())
        .filter_map(|(title, body)| Some(format!("== {title}\n{}\n\n", body.as_ref()?)))
        .collect()
}

/// What the shell's `script` prints ([`run()`]).
fn sh(script: &str) -> String {
    run("sh", &["-c", script])
}

fn run(cmd: &str, args: &[&str]) -> String {
    match crate::ask::ask(Command::new(cmd).args(args)) {
        Ok(o) => {
            let mut s = String::from_utf8_lossy(&o.stdout).into_owned();
            if !o.status.success() {
                s.push_str(&String::from_utf8_lossy(&o.stderr));
            }
            s.trim_end().to_string()
        }
        Err(e) => format!("({cmd}: {e})"),
    }
}

/// A tool's run under a time limit ([`run_limited`]): what it wrote to each stream, and how it
/// ended.
pub struct Limited {
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    pub end: End,
}

/// How a run under a time limit ended.
#[derive(Debug)]
pub enum End {
    /// It exited, with this status.
    Exited(std::process::ExitStatus),
    /// It still ran at its limit, this long, and was killed.
    TimedOut(Duration),
    /// It did not start, or could not be waited for: `NotFound` from its start where the tool
    /// is not installed.
    Failed(std::io::Error),
}

impl End {
    /// One line that says how `tool`'s run ended.
    fn says(&self, tool: &str) -> String {
        match self {
            End::Exited(status) => format!("{tool} ended with {status}"),
            End::TimedOut(limit) => {
                format!(
                    "{tool} timed out after {} s and was stopped",
                    limit.as_secs()
                )
            }
            End::Failed(e) if e.kind() == std::io::ErrorKind::NotFound => {
                format!("{tool} is not installed on this host")
            }
            End::Failed(e) => format!("{tool} did not run: {e}"),
        }
    }
}

impl Limited {
    /// The run's file in a report, as `vulkaninfo.txt` holds vulkaninfo's: the line that says
    /// how it ended, then what it wrote to stdout and to stderr, each under its title, unless
    /// it failed with nothing written.
    fn report(&self, tool: &str) -> String {
        let mut s = format!("{}\n", self.end.says(tool));
        if matches!(self.end, End::Failed(_)) && self.stdout.is_empty() && self.stderr.is_empty() {
            return s;
        }
        for (title, out) in [("stdout", &self.stdout), ("stderr", &self.stderr)] {
            s.push_str(&format!("\n== {title}\n{}", String::from_utf8_lossy(out)));
        }
        s
    }
}

/// Runs `cmd`, with no input, for at most `limit`, keeping what it writes to stdout and to
/// stderr (the first [`LOG_CAP`] bytes of each). A run still going at its limit is killed, and
/// what it wrote until then is kept: a GPU driver that hangs can hold a tool forever, and the
/// report goes on without it. The killed process is waited for on a thread of its own, which
/// nothing joins, since a process stuck in a driver can outlive its kill; its streams' readers
/// get a second more, and those of a run that ended what is left of `limit`.
fn run_limited(cmd: &mut Command, limit: Duration) -> Limited {
    run_keeping(cmd, limit, LOG_CAP as usize)
}

/// [`run_limited`], keeping the first `most` bytes of each stream.
pub fn run_keeping(cmd: &mut Command, limit: Duration, most: usize) -> Limited {
    run_telling(cmd, &[], limit, most)
}

/// [`run_keeping`], with `input`, no more than a pipe holds, on its standard input: closed where it
/// is empty, else open until the program ends.
pub fn run_telling(cmd: &mut Command, input: &[u8], limit: Duration, most: usize) -> Limited {
    use std::process::Stdio;
    let child = cmd
        .stdin(match input {
            [] => Stdio::null(),
            _ => Stdio::piped(),
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn();
    let mut child = match child {
        Ok(c) => c,
        Err(e) => {
            return Limited {
                stdout: Vec::new(),
                stderr: Vec::new(),
                end: End::Failed(e),
            };
        }
    };
    if let Some(stdin) = &mut child.stdin {
        // A program that ended before it read its input says why itself.
        let _ = stdin.write_all(input);
    }
    let (done, drained) = mpsc::channel();
    let stdout = drain(child.stdout.take(), most, done.clone());
    let stderr = drain(child.stderr.take(), most, done);
    let deadline = Instant::now() + limit;
    // A tool ends soon after its streams, so it is looked at often only from then on.
    let mut open = 2;
    let end = loop {
        match child.try_wait() {
            Ok(Some(status)) => break End::Exited(status),
            Ok(None) if Instant::now() < deadline => {
                if open == 0 {
                    std::thread::sleep(Duration::from_millis(1));
                } else if drained.recv_timeout(Duration::from_millis(20)).is_ok() {
                    open -= 1;
                }
            }
            waited => {
                let _ = child.kill();
                crate::ask::reap(child);
                break match waited {
                    Err(e) => End::Failed(e),
                    _ => End::TimedOut(limit),
                };
            }
        }
    };
    // Its streams end with it, unless a process it started holds them open: their readers get
    // what is left of the limit, and a second at the least.
    let by = deadline.max(Instant::now() + Duration::from_secs(1));
    for _ in 0..open {
        if drained
            .recv_timeout(by.saturating_duration_since(Instant::now()))
            .is_err()
        {
            break;
        }
    }
    let take =
        |b: &Arc<Mutex<Vec<u8>>>| std::mem::take(&mut *b.lock().unwrap_or_else(|e| e.into_inner()));
    Limited {
        stdout: take(&stdout),
        stderr: take(&stderr),
        end,
    }
}

/// Reads `pipe` to its end on a thread of its own, into the buffer it returns, which keeps its
/// first `most` bytes, and then tells `done`.
fn drain(
    pipe: Option<impl std::io::Read + Send + 'static>,
    most: usize,
    done: mpsc::Sender<()>,
) -> Arc<Mutex<Vec<u8>>> {
    let buf = Arc::new(Mutex::new(Vec::new()));
    let Some(mut pipe) = pipe else {
        let _ = done.send(());
        return buf;
    };
    let kept = Arc::clone(&buf);
    std::thread::spawn(move || {
        let mut chunk = vec![0u8; 64 << 10];
        loop {
            match pipe.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => {
                    let mut b = kept.lock().unwrap_or_else(|e| e.into_inner());
                    let room = most.saturating_sub(b.len());
                    b.extend_from_slice(&chunk[..n.min(room)]);
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(_) => break,
            }
        }
        let _ = done.send(());
    });
    buf
}

/// system.txt's `vulkaninfo --summary`: the first 80 lines it writes, stdout then stderr, and
/// how it ended where it did not exit with success. It runs only where `whole`, the run of the
/// whole report, exited: where vulkaninfo is not installed, or that run timed out or failed,
/// the section says so instead, and holds the report up no longer.
fn vulkan_summary(whole: &End) -> String {
    match whole {
        End::Exited(_) => {}
        End::Failed(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return whole.says("vulkaninfo");
        }
        _ => return format!("not run: {} (vulkaninfo.txt)", whole.says("vulkaninfo")),
    }
    let mut cmd = Command::new("vulkaninfo");
    cmd.arg("--summary");
    first_lines(
        run_limited(&mut cmd, VULKANINFO_LIMIT),
        "vulkaninfo --summary",
    )
}

/// A tool's run as a section of system.txt: the first 80 lines it wrote, stdout then stderr,
/// and how it ended where it did not exit with success.
fn first_lines(run: Limited, tool: &str) -> String {
    let out = [run.stdout, run.stderr].concat();
    let mut s = String::from_utf8_lossy(&out)
        .lines()
        .take(80)
        .collect::<Vec<_>>()
        .join("\n");
    if !matches!(run.end, End::Exited(status) if status.success()) {
        if !s.is_empty() {
            s.push('\n');
        }
        s.push_str(&run.end.says(tool));
    }
    s
}

/// The Windows folder, where PowerShell and the live kernel dumps are. A test that asks nothing of
/// its host has one without either (`testenv::no_host_tools`).
fn windows_folder() -> PathBuf {
    #[cfg(all(test, windows))]
    if let Some(folder) = crate::testenv::windows_folder() {
        return folder;
    }
    std::env::var_os("SystemRoot").map_or_else(|| PathBuf::from(r"C:\Windows"), PathBuf::from)
}

/// What `query` writes, as a section of system.txt on a Windows host, from Windows PowerShell,
/// which every Windows has, under [`POWERSHELL_LIMIT`].
fn powershell(query: &str) -> String {
    let mut cmd =
        Command::new(windows_folder().join(r"System32\WindowsPowerShell\v1.0\powershell.exe"));
    cmd.args(["-NoProfile", "-NonInteractive", "-Command", query]);
    first_lines(run_limited(&mut cmd, POWERSHELL_LIMIT), "powershell")
}

/// system.txt's Vulkan GPUs, those of `gpus` ([`crate::gpu::list`]): each on a line, its label,
/// IDs and driver manifest, and below it its driver's version as Vulkan gives it, raw
/// (`driverVersion`, which each vendor encodes its own way), with the driver's own name and
/// version text where the driver says them (Vulkan 1.2); `none` where no probe found one.
fn vulkan_gpus(gpus: &[GpuInfo]) -> String {
    if gpus.is_empty() {
        return "none".into();
    }
    gpus.iter()
        .map(|g| {
            let mut s = format!(
                "{}  [{:04x}:{:04x}] {}\n    driverVersion {:#010x}",
                g.label(),
                g.vendor_id,
                g.device_id,
                g.driver_file.display(),
                g.driver_version
            );
            if !g.driver_name.is_empty() || !g.driver_info.is_empty() {
                s.push_str(&format!(
                    ", driverName {:?}, driverInfo {:?}",
                    g.driver_name, g.driver_info
                ));
            }
            s
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// What the host is, and `warnings`, the ones reims-ctl gives the VM as the report is made: what
/// its user was shown. `vulkaninfo` is how the run of vulkaninfo's whole report ended
/// ([`vulkan_summary`]); `head` the builds, which the reims-ctl section starts with: it names
/// them and says where they differ ([`builds`], [`the_run`]). `guest` is the guest's macOS
/// version ([`guest_macos`]); `command` the running QEMU's command line set against start's, on
/// Linux ([`command_section`]).
fn system_info(
    host: Host,
    warnings: &[String],
    vulkaninfo: &End,
    head: &str,
    guest: &str,
    command: Option<&str>,
) -> String {
    let (install, unread) = match crate::install::Install::load() {
        Ok(install) => (install, None),
        Err(e) => (None, Some(format!("{e:#}"))),
    };
    let gpus = crate::gpu::list();
    let mut s = String::new();
    let mut section = |title: &str, body: String| {
        s.push_str(&format!("== {title}\n{body}\n\n"));
    };
    section(
        "reims-ctl",
        format!("version {}\n{head}host {host}", env!("REIMS_CTL_VERSION")),
    );
    section("doctor", crate::cli::doctor_lines(host, &gpus));
    section("guest", guest.into());
    section("warnings", warnings_list(warnings));
    if let Some(why) = unread {
        section("install", why);
    }
    if let Some(i) = install {
        section(
            "install",
            format!(
                "repo {}\ncommit {}\nqemu {}\ninstalled {}",
                i.repo.display(),
                i.commit,
                i.qemu.display(),
                i.installed_at
            ),
        );
    }
    if let Some(command) = command {
        section("the running QEMU's command", command.into());
    }
    section("uname", run("uname", &["-srvm"]));
    if matches!(host.os, Os::Mac | Os::Linux) {
        section("name servers", facts::name_servers(Path::new("/")));
    }
    match host.os {
        Os::Mac => {
            section("sw_vers", run("sw_vers", &[]));
            section(
                "cpu",
                run(
                    "sysctl",
                    &[
                        "machdep.cpu.brand_string",
                        "hw.physicalcpu",
                        "hw.ncpu",
                        "hw.memsize",
                    ],
                ),
            );
            section(
                "displays",
                strip_display_serials(&run("system_profiler", &["SPDisplaysDataType"])),
            );
        }
        Os::Linux => {
            section(
                "os-release",
                std::fs::read_to_string("/etc/os-release").unwrap_or_default(),
            );
            section("cpu", facts::processor(Path::new("/")));
            let interrupts = facts::virtual_interrupts(Path::new("/"));
            section("kvm", interrupts + &kernel::kvm());
            section("memory", facts::memory(Path::new("/")));
            section(
                "pci display devices",
                sh("lspci -nnk 2>/dev/null | grep -A3 -iE 'vga|3d|display'"),
            );
            section("vulkan gpus", vulkan_gpus(&gpus));
            section("vulkaninfo --summary", vulkan_summary(vulkaninfo));
            section(
                "nvidia",
                sh(
                    "command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv",
                ),
            );
            let devices = sh(
                "cat /proc/sys/vm/max_map_count; ls -l /dev/kvm /dev/udmabuf; \
                     grep -H . /sys/module/udmabuf/parameters/*",
            );
            let groups = device_groups(&run("id", &["-Gn"]), &devices);
            let options =
                boot_options(&std::fs::read_to_string("/proc/cmdline").unwrap_or_default());
            section("kernel", format!("{devices}\n{groups}\n{options}"));
            section("clock", clock(&sh(CLOCK_QUERY)));
            section(
                "session",
                format!(
                    "XDG_SESSION_TYPE={}\nWAYLAND_DISPLAY={}\nDISPLAY={}",
                    std::env::var("XDG_SESSION_TYPE").unwrap_or_default(),
                    std::env::var("WAYLAND_DISPLAY").unwrap_or_default(),
                    std::env::var("DISPLAY").unwrap_or_default()
                ),
            );
        }
        Os::Windows => {
            let (computer, servers) = facts::take_name_servers(&powershell(COMPUTER_QUERY));
            section("computer", computer);
            section("name servers", servers);
            section("display adapters", powershell(ADAPTERS_QUERY));
            section("vulkan gpus", vulkan_gpus(&gpus));
        }
        Os::Other => {}
    }
    s
}

/// One line a warning, or `none`.
fn warnings_list(warnings: &[String]) -> String {
    if warnings.is_empty() {
        return "none".into();
    }
    warnings
        .iter()
        .map(|w| format!("- {w}"))
        .collect::<Vec<_>>()
        .join("\n")
}

/// The groups of `id -Gn`'s output `names` that matter for KVM, GPU and USB access (`kvm`,
/// `render`, `video`, `input`, and any that `devices`, `ls -l` of the device nodes, names as
/// their owner), never the user's name, private group or uid: `groups: kvm render`, or
/// `groups: none` where the user is in none of them.
fn device_groups(names: &str, devices: &str) -> String {
    let mut kept = Vec::new();
    for g in names.split_whitespace() {
        if (matches!(g, "kvm" | "render" | "video" | "input")
            || devices.split_whitespace().any(|d| d == g))
            && !kept.contains(&g)
        {
            kept.push(g);
        }
    }
    if kept.is_empty() {
        "groups: none".into()
    } else {
        format!("groups: {}", kept.join(" "))
    }
}

/// The kernel's command line `text` without what its disks and network are named: a volume group
/// often has the host's name, as `root=/dev/mapper/alices--laptop--vg-root` does.
fn boot_options(text: &str) -> String {
    text.split_whitespace()
        .map(|option| match option.split_once('=') {
            Some((key, _))
                if matches!(
                    key,
                    "root"
                        | "hostname"
                        | "initrd"
                        | "systemd.machine_id"
                        | "resume"
                        | "cryptdevice"
                        | "ip"
                        | "nfsroot"
                        | "systemd.hostname"
                ) || key.starts_with("rd.lvm.")
                    || key.starts_with("rd.luks.")
                    || key.starts_with("luks.") =>
            {
                format!("{key}=<hidden>")
            }
            _ => option.to_string(),
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// `system_profiler SPDisplaysDataType`'s output with every line whose key (the text before its
/// first `:`) contains `Serial Number` dropped, so a display's serial number stays out of the
/// report.
fn strip_display_serials(text: &str) -> String {
    text.lines()
        .filter(|line| {
            !line
                .split_once(':')
                .is_some_and(|(key, _)| key.to_ascii_lowercase().contains("serial number"))
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// A zip archive, made in memory: deflated entries, no ZIP64 (each entry is capped well below
/// 4 GiB). Every entry's contents pass through `private` before compression; entry names
/// stay unchanged.
struct Zip {
    bytes: Vec<u8>,
    central: Vec<u8>,
    count: u16,
    dos_time: u16,
    dos_date: u16,
    private: private::Private,
}

impl Zip {
    fn new(private: private::Private) -> Zip {
        let (dos_time, dos_date) = dos_now();
        Zip {
            bytes: Vec::new(),
            central: Vec::new(),
            count: 0,
            dos_time,
            dos_date,
            private,
        }
    }

    fn add(&mut self, name: &str, data: &[u8]) -> Result<()> {
        let is = |ends: &[&str]| ends.iter().any(|end| name.ends_with(end));
        // state.txt quotes the log of a start that failed, gpu-check.txt and guest-panic.txt have
        // a log, and display-resets.txt a system's. The settings and the commands made of
        // them hold what the user gave QEMU, another card's address or a network's.
        let data = if name.contains("/logs/")
            || is(&[
                "/state.txt",
                "/gpu-check.txt",
                "/display-resets.txt",
                "/guest-panic.txt",
            ]) {
            self.private.scrub_log(data)
        } else if is(&["/system.txt", "/vm.toml", "/launch.sh"]) {
            self.private.scrub_settings(data)
        } else {
            self.private.scrub(data)
        };
        let data: &[u8] = &data;
        let crc = crc32fast::hash(data);
        let mut enc =
            flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
        enc.write_all(data)?;
        let comp = enc.finish()?;
        let name_b = name.as_bytes();
        let offset = self.bytes.len() as u32;
        let h = &mut self.bytes;
        h.extend_from_slice(&0x04034b50u32.to_le_bytes());
        h.extend_from_slice(&20u16.to_le_bytes()); // version needed
        h.extend_from_slice(&0x0800u16.to_le_bytes()); // UTF-8 names
        h.extend_from_slice(&8u16.to_le_bytes()); // deflate
        h.extend_from_slice(&self.dos_time.to_le_bytes());
        h.extend_from_slice(&self.dos_date.to_le_bytes());
        h.extend_from_slice(&crc.to_le_bytes());
        h.extend_from_slice(&(comp.len() as u32).to_le_bytes());
        h.extend_from_slice(&(data.len() as u32).to_le_bytes());
        h.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
        h.extend_from_slice(&0u16.to_le_bytes());
        h.extend_from_slice(name_b);
        h.extend_from_slice(&comp);

        let c = &mut self.central;
        c.extend_from_slice(&0x02014b50u32.to_le_bytes());
        c.extend_from_slice(&0x031eu16.to_le_bytes()); // made by: Unix, 3.0
        c.extend_from_slice(&20u16.to_le_bytes());
        c.extend_from_slice(&0x0800u16.to_le_bytes());
        c.extend_from_slice(&8u16.to_le_bytes());
        c.extend_from_slice(&self.dos_time.to_le_bytes());
        c.extend_from_slice(&self.dos_date.to_le_bytes());
        c.extend_from_slice(&crc.to_le_bytes());
        c.extend_from_slice(&(comp.len() as u32).to_le_bytes());
        c.extend_from_slice(&(data.len() as u32).to_le_bytes());
        c.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
        c.extend_from_slice(&[0; 8]); // extra, comment, disk, internal attributes
        c.extend_from_slice(&((0o100644u32) << 16).to_le_bytes()); // external: a regular file
        c.extend_from_slice(&offset.to_le_bytes());
        c.extend_from_slice(name_b);

        self.count += 1;
        Ok(())
    }

    fn finish(mut self) -> Vec<u8> {
        let cd_offset = self.bytes.len() as u32;
        let e = &mut self.bytes;
        e.extend_from_slice(&self.central);
        e.extend_from_slice(&0x06054b50u32.to_le_bytes());
        e.extend_from_slice(&[0; 4]);
        e.extend_from_slice(&self.count.to_le_bytes());
        e.extend_from_slice(&self.count.to_le_bytes());
        e.extend_from_slice(&(self.central.len() as u32).to_le_bytes());
        e.extend_from_slice(&cd_offset.to_le_bytes());
        e.extend_from_slice(&0u16.to_le_bytes());
        self.bytes
    }
}

fn dos_now() -> (u16, u16) {
    let t = crate::os::local_now();
    let time = ((t.hour as u16) << 11) | ((t.minute as u16) << 5) | ((t.second as u16) / 2);
    let date = (((t.year - 1980).max(0) as u16) << 9) | ((t.month as u16) << 5) | t.day as u16;
    (time, date)
}

#[cfg(test)]
mod tests {
    use super::*;
    use reims_restore::sys::steps::Turns;

    /// How long the tests' asks wait for their fake QMP's greeting and answers: a report's own
    /// [`COUNTS_WAIT`], 3 s. The fake answers each step in under a millisecond (measured: 0.1 to
    /// 0.5 ms a step, and the pacing test whole, its 0.3 s between asks included, in 0.30 s), so
    /// 3 s is thousands of times what the steps take. A 60 s wait hid nothing: a Windows CI run's
    /// second pacing ask heard nothing for all 60 s.
    const ANSWERED: Duration = COUNTS_WAIT;

    /// A fake QMP server's record: each command it was asked but qmp_capabilities, whole, and
    /// its steps, each with its time in ms from the test's start.
    struct Fake {
        asked: Arc<Mutex<Vec<serde_json::Value>>>,
        steps: Arc<Mutex<Vec<(f64, String)>>>,
    }

    /// A QMP server at `sock` that greets, answers each command with `answer`, and records each
    /// command but qmp_capabilities, whole. It serves one connection at a time, as QEMU's
    /// monitor does, and notes each accept, write, read and connection's end, timed from `t0`.
    fn fake_qmp(sock: &Path, answer: &'static str, t0: Instant) -> Fake {
        fake_qmp_writing(sock, answer, t0, None)
    }

    /// [`fake_qmp`], which before each answer but qmp_capabilities's appends `writes`' text to
    /// its file, where it has one: as a QEMU's library writes its lines to its stderr, the VM's
    /// log, before QMP answers an ask.
    fn fake_qmp_writing(
        sock: &Path,
        answer: &'static str,
        t0: Instant,
        writes: Option<(PathBuf, &'static str)>,
    ) -> Fake {
        use crate::qmp::trace::outcome;
        use std::io::BufRead;
        let listener = crate::os::UnixListener::bind(sock).unwrap();
        let fake = Fake {
            asked: Arc::default(),
            steps: Arc::default(),
        };
        let (record, steps) = (fake.asked.clone(), fake.steps.clone());
        let note = move |what: String| {
            let at = t0.elapsed().as_secs_f64() * 1000.0;
            steps.lock().unwrap().push((at, what));
        };
        std::thread::spawn(move || {
            let mut incoming = listener.incoming();
            for n in 1.. {
                note(format!("waiting in accept for connection {n}"));
                let conn = incoming.next().expect("a listener's connections never end");
                note(format!(
                    "accept for connection {n} returned {}",
                    outcome(&conn)
                ));
                let mut conn = match conn {
                    Ok(conn) => conn,
                    Err(_) => return,
                };
                let wrote = conn.write_all(b"{\"QMP\": {}}\n");
                note(format!(
                    "connection {n}: greeting written: {}",
                    outcome(&wrote)
                ));
                let mut reader = std::io::BufReader::new(conn.try_clone().unwrap());
                loop {
                    let mut line = String::new();
                    let read = reader.read_line(&mut line);
                    match read {
                        Ok(0) => {
                            note(format!("connection {n} ended: its read returned 0 bytes"));
                            break;
                        }
                        Ok(_) => {}
                        Err(_) => {
                            let failed = outcome(&read);
                            note(format!("connection {n} ended: its read failed: {failed}"));
                            break;
                        }
                    }
                    let mut v: serde_json::Value = serde_json::from_str(&line).unwrap();
                    // The client's own count of its commands says nothing of what it asked.
                    v.as_object_mut().unwrap().remove("id");
                    note(format!("connection {n}: read {}", v["execute"]));
                    let reply = if v["execute"] == "qmp_capabilities" {
                        "{\"return\": {}}"
                    } else {
                        record.lock().unwrap().push(v);
                        if let Some((log, text)) = &writes {
                            let mut f = std::fs::OpenOptions::new()
                                .create(true)
                                .append(true)
                                .open(log)
                                .unwrap();
                            f.write_all(text.as_bytes()).unwrap();
                        }
                        answer
                    };
                    let wrote = conn.write_all(format!("{reply}\n").as_bytes());
                    note(format!(
                        "connection {n}: reply written: {}",
                        outcome(&wrote)
                    ));
                }
            }
        });
        fake
    }

    /// The fakes' and the client's steps on each named socket, merged in time order, one a line:
    /// what a test that waited on a fake prints where it fails.
    fn record(fakes: &[(&str, &Path, &Fake)]) -> String {
        let mut steps = Vec::new();
        for (name, sock, fake) in fakes {
            for (at, s) in crate::qmp::trace::take(sock) {
                steps.push((at, format!("{name} client: {s}")));
            }
            for (at, s) in fake.steps.lock().unwrap().iter() {
                steps.push((*at, format!("{name} fake: {s}")));
            }
        }
        steps.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut out = "the steps, in ms from the test's start:\n".to_string();
        for (at, s) in steps {
            out += &format!("{at:10.3} {s}\n");
        }
        out
    }

    /// A stopped VM's state.txt says why it stopped, and whether the degradation counts in its
    /// QEMU log are as of the run's end: they are where QEMU exited, as the library writes them
    /// at its exit; where QEMU was killed or crashed, the log's last are from earlier in the run,
    /// or there are none. A run whose end its log does not tell says "stopped" alone.
    #[test]
    fn a_stopped_vms_state_says_whether_its_counts_are_as_of_its_end() {
        let state = |log: &str| stopped_state(log, runtime::stopped(log));
        let run = |trace: &str, lines: &str| {
            format!(
                "reims-ctl 0.1.0 started t at 2026-12-02 11:00:00 -0800\n#!/bin/sh\n\
                 exec qemu-system-x86_64 \\\n  -name t{trace}\n----\n{lines}"
            )
        };
        let traced = " \\\n  -trace qemu_system_shutdown_request";
        let counts = "reims-vgpu: degradation counts: rt-refused-x 2\n";
        let shut = format!("{counts}qemu_system_shutdown_request reason=6\n{counts}");
        assert_eq!(
            state(&run(traced, &shut)),
            "stopped: its guest shut down\n\
             degradation counts: as of the run's end: the library writes them into \
             logs/qemu.log as QEMU exits, where it had counted any\n"
        );
        let killed = "stopped: QEMU ended without shutting it down, as it does when killed or when it \
             crashes\n";
        assert_eq!(
            state(&run(traced, counts)),
            format!(
                "{killed}degradation counts: not as of the run's end, which wrote none: \
                 logs/qemu.log's last are from earlier in the run\n"
            )
        );
        assert_eq!(
            state(&run(traced, "")),
            format!(
                "{killed}degradation counts: none in logs/qemu.log from this run, whose end \
                 wrote none\n"
            )
        );
        assert_eq!(state(&run("", counts)), "stopped\n");
        assert_eq!(state(""), "stopped\n");
    }

    /// The state.txt of a stopped VM whose first boot is left, or that is suspended, says so first.
    /// A log that tells no end is no crash for that boot, which ends so, but the report still names
    /// what else it can be, with the log's last fault; for a suspended VM, whose suspend ends QEMU
    /// with a `quit` the log tells, it is one, as where its start back crashed.
    #[test]
    fn a_state_says_a_first_boot_is_left_or_a_vm_suspended_and_hides_no_crash() {
        use reims_restore::pipeline::{EACS_AUX, EACS_ISC};
        let env = crate::testenv::Env::new("report-planned-end");
        let run = "reims-ctl 0.1.0 started t at 2026-12-06 22:00:21 +0000\n#!/bin/sh\n\
                   exec qemu-system-aarch64 \\\n  -name t \\\n  -trace \
                   qemu_system_shutdown_request\n----\n";
        let vm = vm_logging(&env, run);
        let state = |lines: &str| {
            std::fs::write(vm.qemu_log(), format!("{run}{lines}")).unwrap();
            the_run(&vm, Duration::ZERO, Duration::ZERO).state
        };
        let crash =
            "QEMU ended without shutting it down, as it does when killed or when it crashes";
        let panic = "reims-vgpu: panic: at x.rs:1\n";
        let fatal = format!("{}rt-device-lost\n", runtime::FATAL);
        let stopped = state("");
        assert!(
            stopped.starts_with(&format!("stopped: {crash}\n")),
            "{stopped}"
        );

        for f in [EACS_ISC, EACS_AUX] {
            std::fs::write(vm.dir.join(f), "x").unwrap();
        }
        let left = "stopped, its first boot unfinished: reims-ctl start t finishes it\n";
        let reset = "logs/qemu.log tells no end, as the guest's reset, which ends that boot, leaves \
                     none; if it did not get there: ";
        assert_eq!(state(""), format!("{left}{reset}{crash}\n"));
        assert_eq!(
            state(panic),
            format!("{left}{reset}{crash}; its log's last fault: {panic}")
        );
        let told = state(&fatal);
        assert!(told.starts_with(&format!("{left}stopped: ")), "{told}");
        assert!(told.contains("rt-device-lost"), "{told}");
        // The guest's kernel wrote its panic to the console before it reset the VM.
        std::fs::write(vm.serial_log(), "Darwin\npanic(cpu 0 caller 0x1): why\n").unwrap();
        let panicked = format!(
            "{left}macOS stopped with an error, which resets the VM: why (logs/serial.log)\n"
        );
        assert_eq!(state(""), format!("{panicked}{reset}{crash}\n"));

        for f in [EACS_ISC, EACS_AUX] {
            std::fs::remove_file(vm.dir.join(f)).unwrap();
        }
        crate::suspend::tests::leave_suspended(&vm);
        assert_eq!(state(""), format!("suspended\n{stopped}"));
        let quit = state("qemu_system_shutdown_request reason=2\n");
        assert!(
            quit.starts_with("suspended\nstopped: QEMU was told to quit"),
            "{quit}"
        );
        std::fs::remove_file(vm.qemu_log()).unwrap();
        let unlogged = the_run(&vm, Duration::ZERO, Duration::ZERO).state;
        assert_eq!(unlogged, "suspended\n");
    }

    /// The lines a QEMU's library writes to its stderr, the VM's log, at an ask: its counts,
    /// where they changed, and its build.
    const ASKED: &str = "2026-12-16T09:00:00.000000Z reims-vgpu: degradation counts: rt-refused-x \
                         2\n2026-12-16T09:00:00.000001Z reims-vgpu: build 41f0bba449cc on \
                         metal2vulkan 0b0ac58eb0f6\n";

    /// A running VM is asked to write its library's degradation counts with a qom-set of its
    /// display device's x-write-counts property, and state.txt's line says whether it did: where
    /// the ask's lines are in its log after it; that they are not, where QMP answered and the
    /// library wrote nothing there, as for a QEMU whose output goes elsewhere; and why not, for a
    /// refusal, as a VM on VMware SVGA answers, and a socket nothing listens on
    #[test]
    fn a_running_vm_is_asked_to_write_its_counts() {
        let env = crate::testenv::Env::new("report-counts");
        // As a VM's own (`vm::qmp_socket_in`): a temporary directory's path can be past a
        // socket's.
        let socket = |name: &str| {
            let runtime = crate::paths::runtime_dir();
            let short = crate::paths::short_runtime_dir();
            let name = format!("report-counts-{name}-{}", std::process::id());
            let s = crate::vm::qmp_socket_in(&env.root.join(&name), &runtime, &short);
            std::fs::create_dir_all(s.parent().unwrap()).unwrap();
            let _ = std::fs::remove_file(&s);
            s
        };
        let (written, refused, silent) = (socket("written"), socket("refused"), socket("silent"));
        let log = env.root.join("qemu.log");
        std::fs::write(&log, "a start's head\n").unwrap();
        let (t0, ok) = (Instant::now(), "{\"return\": {}}");
        let asked = fake_qmp_writing(&written, ok, t0, Some((log.clone(), ASKED))).asked;
        let no = "{\"error\": {\"class\": \"GenericError\", \
                  \"desc\": \"Property 'vmware-svga.x-write-counts' not found\"}}";
        let _ = fake_qmp(&refused, no, t0);
        let _ = fake_qmp(&silent, ok, t0);
        let wrote = ask_counts(&written, &log, log_len(&log), ANSWERED);
        // The log holds the first ask's lines now, before where the next ask reads from.
        let elsewhere = ask_counts(&silent, &log, log_len(&log), ANSWERED);
        let not = ask_counts(&refused, &log, log_len(&log), ANSWERED);
        let none = ask_counts(&socket("none"), &log, log_len(&log), ANSWERED);
        for s in [&written, &refused, &silent] {
            let _ = std::fs::remove_file(s);
        }
        let set = json!({
            "execute": "qom-set",
            "arguments": {
                "path": "/machine/peripheral/gfx",
                "property": "x-write-counts",
                "value": true,
            },
        });
        assert_eq!(*asked.lock().unwrap(), [set]);
        assert_eq!(
            wrote,
            "degradation counts: the library wrote them into logs/qemu.log for this report, where \
             it had counted any"
        );
        assert_eq!(
            elsewhere,
            "degradation counts: asked for this report, but no line of the ask's is in \
             logs/qemu.log after it: the library writes them to its QEMU's output (stderr)"
        );
        assert_eq!(
            not,
            "degradation counts: not written for this report: QMP qom-set: Property \
             'vmware-svga.x-write-counts' not found"
        );
        assert!(
            none.starts_with("degradation counts: not written for this report: connect to "),
            "{none}"
        );
    }

    /// The library's own thread writes an ask's lines, so they can reach the log a moment after QMP
    /// answered: the report waits for them, and does not say that they are not there.
    #[test]
    fn an_asks_lines_are_read_where_they_come_after_its_answer() {
        let env = crate::testenv::Env::new("report-late-lines");
        let dir = crate::testenv::SocketDir::new("report-late-qmp");
        let socket = dir.0.join("qmp");
        let log = env.root.join("qemu.log");
        std::fs::write(&log, "a start's head\n").unwrap();
        let asked = fake_qmp(&socket, "{\"return\": {}}", Instant::now()).asked;
        let theirs = log.clone();
        let writer = std::thread::spawn(move || {
            while asked.lock().unwrap().is_empty() {
                std::thread::sleep(Duration::from_millis(1));
            }
            std::thread::sleep(Duration::from_millis(200));
            let mut f = std::fs::OpenOptions::new()
                .append(true)
                .open(theirs)
                .unwrap();
            f.write_all(ASKED.as_bytes()).unwrap();
        });
        let said = ask_counts(&socket, &log, log_len(&log), ANSWERED);
        writer.join().unwrap();
        assert_eq!(
            said,
            "degradation counts: the library wrote them into logs/qemu.log for this report, where \
             it had counted any"
        );
    }

    /// A running VM is asked twice, the span apart, so its library writes its pacing line over
    /// the span at the second ask, which state.txt says where the line is in its log; a library
    /// that writes no pacing line, of an older build, is said to write none; a VM whose first ask
    /// fails is asked no more.
    #[test]
    fn a_running_vm_is_asked_twice_for_its_pacing() {
        let env = crate::testenv::Env::new("report-pacing");
        let socket = |name: &str| {
            let runtime = crate::paths::runtime_dir();
            let short = crate::paths::short_runtime_dir();
            let name = format!("report-pacing-{name}-{}", std::process::id());
            let s = crate::vm::qmp_socket_in(&env.root.join(&name), &runtime, &short);
            std::fs::create_dir_all(s.parent().unwrap()).unwrap();
            let _ = std::fs::remove_file(&s);
            s
        };
        let (written, refused, older) = (socket("written"), socket("refused"), socket("older"));
        let (log, older_log) = (env.root.join("qemu.log"), env.root.join("older.log"));
        // Where an ask fails, the failure prints both sides' steps on each socket.
        let t0 = Instant::now();
        crate::qmp::trace::follow(&written, t0);
        crate::qmp::trace::follow(&refused, t0);
        let paced = "2026-12-16T09:00:00.3Z reims-vgpu: pacing over 0.3 s: presents 60.0/s\n";
        let lines: &'static str = format!("{ASKED}{paced}").leak();
        let ok = "{\"return\": {}}";
        let asked = fake_qmp_writing(&written, ok, t0, Some((log.clone(), lines)));
        let no = "{\"error\": {\"class\": \"GenericError\", \
                  \"desc\": \"Property 'vmware-svga.x-write-counts' not found\"}}";
        let refusals = fake_qmp(&refused, no, t0);
        let _ = fake_qmp_writing(&older, ok, t0, Some((older_log.clone(), ASKED)));
        let apart = Duration::from_millis(300);
        let started = Instant::now();
        let wrote = ask_pacing(&written, &log, apart, ANSWERED);
        let first_took = started.elapsed();
        let unpaced = ask_pacing(&older, &older_log, apart, ANSWERED);
        let not = ask_pacing(&refused, &log, apart, ANSWERED);
        for s in [&written, &refused, &older] {
            let _ = std::fs::remove_file(s);
        }
        let steps = record(&[
            ("written", &written, &asked),
            ("refused", &refused, &refusals),
        ]);
        assert!(first_took >= apart, "{steps}");
        // What each ask said first: where one failed, its line says why.
        assert_eq!(
            wrote,
            "degradation counts: the library wrote them into logs/qemu.log for this report, where \
             it had counted any\npacing: the library wrote its line over the 0 s between two asks \
             into logs/qemu.log",
            "{steps}"
        );
        assert_eq!(
            unpaced,
            "degradation counts: the library wrote them into logs/qemu.log for this report, where \
             it had counted any\npacing: no pacing line in logs/qemu.log after the second ask: the \
             VM's library build writes none",
            "{steps}"
        );
        assert_eq!(
            not,
            "degradation counts: not written for this report: QMP qom-set: Property \
             'vmware-svga.x-write-counts' not found",
            "{steps}"
        );
        assert_eq!(asked.asked.lock().unwrap().len(), 2, "{steps}");
        assert_eq!(refusals.asked.lock().unwrap().len(), 1, "{steps}");
    }

    /// A VM in `env`'s directory, `vm`, on reims-vgpu's device, whose logs/qemu.log holds `log`.
    pub(super) fn vm_logging(env: &crate::testenv::Env, log: &str) -> Vm {
        let dir = env.root.join("vm");
        std::fs::create_dir_all(dir.join("logs")).unwrap();
        std::fs::write(
            dir.join(crate::vm::CONFIG_FILE),
            r#"
            name = "t"
            profile = "q35-x86_64"
            cpus = 2
            memory_mib = 4096
            disk = "disk.img"
            disk_format = "raw"
            [q35]
            opencore = "opencore.img"
            firmware_code = "OVMF_CODE.fd"
            firmware_vars = "OVMF_VARS.fd"
            "#,
        )
        .unwrap();
        let vm = Vm::load(&dir).unwrap();
        std::fs::write(vm.qemu_log(), log).unwrap();
        vm
    }

    /// A running QEMU that reims-ctl start did not start, as a script an older reims-ctl command
    /// wrote or a QEMU run by hand starts one: its pid file is newer than logs/qemu.log's last
    /// start, which names an older build, and its output goes elsewhere, so an ask's lines never
    /// reach the log. The report says it was not started by reims-ctl start, names the log's start
    /// and its build as the last start's, and does not say the library wrote its counts into the
    /// log.
    #[test]
    fn a_qemu_reims_ctl_start_did_not_start_is_said_to_be_so() {
        let env = crate::testenv::Env::new("report-not-started");
        let vm = vm_logging(
            &env,
            "reims-ctl 0.1.0 started t at 2026-12-06 22:00:21 +0000\n#!/bin/sh\n\
             exec qemu-system-x86_64 \\\n  -name t\n----\n\
             reims-vgpu WARN reims_vgpu_vulkan::rt_platform::device: reims-vgpu d6d41e8aaaaa on \
             metal2vulkan 0b0ac58eb0f6; rt's Shared memory: type 2, HOST_VISIBLE\n",
        );
        let mut qemu = crate::runtime::test_qemu(&vm.pidfile());
        let socket = vm.qmp_socket_made();
        std::fs::create_dir_all(socket.parent().unwrap()).unwrap();
        let _ = std::fs::remove_file(&socket);
        let _ = fake_qmp(&socket, "{\"return\": {}}", Instant::now());
        let run = the_run(&vm, Duration::from_millis(300), ANSWERED);
        let _ = qemu.kill();
        let _ = qemu.wait();
        let _ = std::fs::remove_file(&socket);
        let (state, head) = (&run.state, &run.head);
        let said = format!("state.txt:\n{state}\nhead:\n{head}");
        let pid = qemu.id();
        let starts = format!("running, pid {pid}\n");
        assert!(state.starts_with(&starts), "{said}");
        let this = format!("this QEMU, pid {pid}, started at ");
        assert!(state.contains(&this), "{said}");
        let not_started = "was not started by reims-ctl start; logs/qemu.log is the start of \
                           2026-12-06 22:00:21 +0000";
        assert!(state.contains(not_started), "{said}");
        let claim = "into logs/qemu.log for this report";
        assert!(!state.contains(claim), "{said}");
        let first = |s: &str| head.lines().any(|l| l.starts_with(s));
        assert!(!first("library build d6d41e8aaaaa"), "{said}");
        assert!(!head.contains("the VM's library d6d41e8aaaaa"), "{said}");
        let last = "the last start's library build d6d41e8aaaaa on metal2vulkan 0b0ac58eb0f6, in \
                    logs/qemu.log of 2026-12-06 22:00:21 +0000";
        assert!(head.contains(last), "{said}");
    }

    /// The state.txt of a running VM whose guest stands still says so and why, in the words of the
    /// VM's state.
    #[test]
    fn a_state_says_that_a_running_vm_is_paused() {
        let env = crate::testenv::Env::new("report-paused");
        let vm = vm_logging(&env, "exec qemu-system-x86_64 \\\n  -name t\n----\n");
        let mut qemu = crate::runtime::test_qemu(&vm.pidfile());
        let socket = vm.qmp_socket_made();
        std::fs::create_dir_all(socket.parent().unwrap()).unwrap();
        let _ = std::fs::remove_file(&socket);
        let paused = "{\"return\": {\"status\": \"paused\"}}";
        let _ = fake_qmp(&socket, paused, Instant::now());
        let state = the_run(&vm, Duration::ZERO, ANSWERED).state;
        let _ = qemu.kill();
        let _ = qemu.wait();
        let _ = std::fs::remove_file(&socket);
        let why = runtime::Paused::Asked.explain(&vm);
        let starts = format!("paused, pid {}: {why}\n", qemu.id());
        assert!(state.starts_with(&starts), "{state}");
    }

    /// The library's build is the last a QEMU log names: a report's ask's line, or the line its
    /// device writes as it starts, in the library's log format; none where the log names none.
    #[test]
    fn the_library_s_build_is_the_last_the_log_names() {
        let start = "reims-vgpu WARN reims_vgpu_vulkan::rt_platform::device: reims-vgpu \
                     3731afd9b1aa-dirty on metal2vulkan 0b0ac58eb0f6; rt's Shared memory: type 2, \
                     HOST_VISIBLE";
        let ask = "reims-vgpu: build 41f0bba449cc on metal2vulkan 0b0ac58eb0f6";
        let started = LibraryBuild {
            commit: "3731afd9b1aa-dirty".into(),
            pin: "0b0ac58eb0f6".into(),
            asked: false,
        };
        let at_ask = LibraryBuild {
            commit: "41f0bba449cc".into(),
            pin: "0b0ac58eb0f6".into(),
            asked: true,
        };
        assert_eq!(
            library_build(&format!("qemu\n{start}\nmore\n")),
            Some(started.clone())
        );
        assert_eq!(
            library_build(&format!("{start}\n{ask}\n")),
            Some(at_ask.clone())
        );
        assert_eq!(library_build(&format!("{ask}\n{start}\n")), Some(started));
        assert_eq!(
            library_build("qemu-system-x86_64: on metal2vulkan nothing\n"),
            None
        );
        assert_eq!(library_build(""), None);
    }

    /// A running arm64 VM's console, which QEMU keeps in its memory with the VM's logs off, is in its
    /// serial log from a report on; an x86-64 VM's QEMU isn't asked.
    #[test]
    fn a_console_in_qemus_memory_is_kept_for_a_report() {
        let dir = crate::testenv::SocketDir::new("report-console");
        let mut vm = crate::qemu::tests::arm64_vm();
        vm.dir = dir.0.clone();
        std::fs::create_dir_all(vm.logs_dir()).unwrap();
        // "panic(cpu 0)\n" in base64.
        let said = "{\"return\": \"cGFuaWMoY3B1IDApCg==\"}";
        let _ = std::fs::remove_file(vm.qmp_socket_made());
        let asked = fake_qmp(&vm.qmp_socket_made(), said, Instant::now()).asked;
        std::fs::write(vm.serial_log(), "earlier\n").unwrap();
        keep_console(&vm, ANSWERED);
        let log = std::fs::read_to_string(vm.serial_log()).unwrap();
        assert_eq!(log, "earlier\npanic(cpu 0)\n");
        assert_eq!(asked.lock().unwrap()[0]["execute"], "ringbuf-read");
        vm.config.profile = crate::host::Profile::Q35X86_64;
        keep_console(&vm, ANSWERED);
        assert_eq!(asked.lock().unwrap().len(), 1);
    }

    /// system.txt's head: reims-ctl's stamp, dirty or unknown as built, the library's build, and
    /// a first line where the commits known differ, a short commit matching a long one it begins.
    #[test]
    fn the_head_names_the_builds_and_says_where_they_differ() {
        let library = |commit: &str| LibraryBuild {
            commit: commit.into(),
            pin: "0b0ac58eb0f69ed3b37007fbdf3b135a46f90699".into(),
            asked: true,
        };
        let long = "41f0bba449c1e1f1b2e5d3c4a5b6c7d8e9f00112";
        // Stamped: one commit, long and short.
        assert_eq!(
            builds(long, &Library::Log(Some(library(long))), Some("41f0bba449")),
            format!(
                "build {long}\nlibrary build {long} on metal2vulkan \
                 0b0ac58eb0f69ed3b37007fbdf3b135a46f90699 (the running VM's, at this report's \
                 ask)\n"
            )
        );
        // Dirty: the same commit, so no line says they differ.
        let dirty = format!("{long}-dirty");
        let head = builds(
            &dirty,
            &Library::Log(Some(library(&dirty))),
            Some("41f0bba449"),
        );
        assert!(head.starts_with(&format!("build {dirty}\n")), "{head}");
        // Unknown: a build outside a checkout is compared with nothing.
        let head = builds("unknown", &Library::Log(None), Some("3731afd9b1"));
        assert_eq!(head, "build unknown\nlibrary build: not in logs/qemu.log\n");
        // Mismatch: the VM's library is another commit's.
        let head = builds(
            long,
            &Library::Log(Some(library("3731afd9b1aa"))),
            Some("41f0bba449"),
        );
        assert!(
            head.starts_with(&format!(
                "builds differ: reims-ctl {long}, the VM's library 3731afd9b1aa, the install \
                 record 41f0bba449\nbuild {long}\n"
            )),
            "{head}"
        );
        let head = builds(long, &Library::Log(None), Some("3731afd9b1"));
        assert!(head.starts_with("builds differ: reims-ctl"), "{head}");
    }

    /// Where reims-ctl start did not start the running QEMU, system.txt's head names that QEMU's
    /// library by its program's install directory, compares that with the other builds, and names
    /// the log's build and start apart, as the last start's; with no program or commit known, it
    /// says so.
    #[test]
    fn the_head_names_a_qemu_reims_ctl_start_did_not_start_apart_from_the_log() {
        let last = LibraryBuild {
            commit: "d6d41e8aaaaa".into(),
            pin: "0b0ac58eb0f6".into(),
            asked: false,
        };
        let exe = "/h/.local/share/reims-ctl/qemu/20261215-101010-abc1234/bin/qemu-system-x86_64";
        let running = |exe: Option<&str>, commit: Option<&str>| Library::Running {
            exe: exe.map(PathBuf::from),
            commit: commit.map(String::from),
            last: Some(last.clone()),
            last_start: Some("2026-12-06 22:00:21 +0000".into()),
        };
        assert_eq!(
            builds("abc1234", &running(Some(exe), Some("abc1234")), None),
            format!(
                "build abc1234\nlibrary build abc1234 (the running QEMU's, as its program's \
                 directory names it: {exe})\nthe last start's library build d6d41e8aaaaa on \
                 metal2vulkan 0b0ac58eb0f6, in logs/qemu.log of 2026-12-06 22:00:21 +0000\n"
            )
        );
        let head = builds("41f0bba449", &running(Some(exe), Some("abc1234")), None);
        assert!(
            head.starts_with(
                "builds differ: reims-ctl 41f0bba449, the VM's library abc1234\nbuild 41f0bba449\n"
            ),
            "{head}"
        );
        let elsewhere = running(Some("/usr/bin/qemu-system-x86_64"), None);
        assert_eq!(
            builds("unknown", &elsewhere, None),
            "build unknown\nlibrary build: not named by the running QEMU's program, \
             /usr/bin/qemu-system-x86_64\nthe last start's library build d6d41e8aaaaa on \
             metal2vulkan 0b0ac58eb0f6, in logs/qemu.log of 2026-12-06 22:00:21 +0000\n"
        );
        let unknown = Library::Running {
            exe: None,
            commit: None,
            last: None,
            last_start: None,
        };
        assert_eq!(
            builds("unknown", &unknown, None),
            "build unknown\nlibrary build: the running QEMU's is not known: reims-ctl start did \
             not start it, so logs/qemu.log does not name it\nthe last start's library build: not \
             in logs/qemu.log\n"
        );
    }

    /// system.txt's Vulkan GPUs: each GPU's label, IDs and manifest on a line, and below it its
    /// driver's version raw, with the driver's own name and text where it says them, as a
    /// Vulkan 1.2 driver does; `none` where no probe found a GPU.
    #[test]
    fn vulkan_gpus_name_each_gpu_and_its_driver() {
        let gpu = |name: &str, ids: (u32, u32), file: &str, version: u32| GpuInfo {
            name: name.into(),
            vendor_id: ids.0,
            device_id: ids.1,
            kind: "integrated".into(),
            driver_file: file.into(),
            shares_driver: false,
            shares_ids: false,
            driver_id: 0,
            past_manifest: false,
            driver_version: version,
            driver_name: String::new(),
            driver_info: String::new(),
            pci: None,
            twin: false,
        };
        let uhd = GpuInfo {
            driver_id: 5,
            driver_name: "Intel Corporation".into(),
            driver_info: "Intel driver".into(),
            ..gpu(
                "Intel(R) UHD Graphics 630",
                (0x8086, 0x3e9b),
                "C:/Windows/System32/DriverStore/FileRepository/iigd_dch.inf_amd64/igvk64.json",
                0x0019_484f,
            )
        };
        let older = gpu(
            "A Vulkan 1.1 GPU",
            (0x1af4, 0x50),
            "/icd/old.json",
            0x0040_2000,
        );
        assert_eq!(
            vulkan_gpus(&[uhd, older]),
            "Intel(R) UHD Graphics 630 (integrated, igvk64.json)  [8086:3e9b] \
             C:/Windows/System32/DriverStore/FileRepository/iigd_dch.inf_amd64/igvk64.json\n    \
             driverVersion 0x0019484f, driverName \"Intel Corporation\", \
             driverInfo \"Intel driver\"\n\
             A Vulkan 1.1 GPU (integrated, old.json)  [1af4:0050] /icd/old.json\n    \
             driverVersion 0x00402000"
        );
        assert_eq!(vulkan_gpus(&[]), "none");
    }

    #[test]
    fn warnings_list_one_a_line_or_none() {
        assert_eq!(warnings_list(&[]), "none");
        assert_eq!(warnings_list(&["one".into(), "two".into()]), "- one\n- two");
    }

    /// What the run tests run as a tool: this test binary, which, where `REIMS_CTL_TEST_TOOL` is
    /// `write`, writes more than a pipe holds to stdout and a line to stderr and exits with 3,
    /// and where it is `hang`, writes a line and sleeps past the limit the test gives it.
    #[test]
    fn a_tool() {
        let mut out = std::io::stdout();
        match std::env::var("REIMS_CTL_TEST_TOOL").as_deref() {
            Ok("write") => {
                for i in 0..20_000 {
                    writeln!(out, "line {i} of the tool's report").unwrap();
                }
                out.flush().unwrap();
                std::io::stderr().write_all(b"a warning\n").unwrap();
                std::process::exit(3);
            }
            Ok("hang") => {
                out.write_all(b"before the hang\n").unwrap();
                out.flush().unwrap();
                std::thread::sleep(Duration::from_secs(60));
            }
            _ => {}
        }
    }

    /// This test binary as a tool that does what `mode` names ([`a_tool`]).
    fn tool(mode: &str) -> Command {
        let mut c = Command::new(std::env::current_exe().unwrap());
        c.args(["--exact", "logs::tests::a_tool", "--nocapture"])
            .env("REIMS_CTL_TEST_TOOL", mode);
        c
    }

    /// A tool that exits is kept whole, past what a pipe holds, each of its streams under its
    /// title, below a first line that says how it exited.
    #[test]
    fn a_tool_that_exits_is_kept_whole_below_its_exit_status() {
        let run = run_limited(&mut tool("write"), Duration::from_secs(60));
        assert!(
            matches!(run.end, End::Exited(s) if s.code() == Some(3)),
            "{:?}",
            run.end
        );
        let report = run.report("vulkaninfo");
        let (first, rest) = report.split_once('\n').unwrap();
        assert!(
            first.starts_with("vulkaninfo ended with ") && first.ends_with('3'),
            "{first}"
        );
        let (stdout, stderr) = rest.split_once("\n== stderr\n").unwrap();
        assert!(stdout.starts_with("\n== stdout\n"), "{stdout:.300}");
        assert!(stdout.contains("line 0 of the tool's report\n"));
        assert!(stdout.ends_with("\nline 19999 of the tool's report\n"));
        assert!(stderr.contains("a warning\n"), "{stderr}");
    }

    /// A tool still running at its limit is stopped there, and its file keeps what it wrote
    /// until then, below a first line that says it timed out; system.txt's summary does not run
    /// it again.
    #[test]
    fn a_tool_past_its_limit_is_stopped_and_what_it_wrote_kept() {
        let started = Instant::now();
        let run = run_limited(&mut tool("hang"), Duration::from_secs(3));
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "{:?}",
            started.elapsed()
        );
        let report = run.report("vulkaninfo");
        assert!(
            report.starts_with("vulkaninfo timed out after 3 s and was stopped\n"),
            "{report}"
        );
        assert!(report.contains("before the hang\n"), "{report}");
        assert_eq!(
            vulkan_summary(&run.end),
            "not run: vulkaninfo timed out after 3 s and was stopped (vulkaninfo.txt)"
        );
    }

    /// A tool that is not installed is said to be, in one line, in its file and in system.txt's
    /// summary.
    #[test]
    fn a_tool_not_installed_says_so_in_one_line() {
        let run = run_limited(
            &mut Command::new("reims-ctl-test-no-such-tool"),
            Duration::from_secs(10),
        );
        assert_eq!(
            run.report("vulkaninfo"),
            "vulkaninfo is not installed on this host\n"
        );
        assert_eq!(
            vulkan_summary(&run.end),
            "vulkaninfo is not installed on this host"
        );
    }

    /// state.txt says so where the VM's QEMU log holds QEMU's warning that the host gave the guest
    /// no AES instructions, and says nothing of it where the log holds none.
    #[test]
    fn qemu_s_word_that_the_host_gave_no_aes_is_in_the_state() {
        let warned = "qemu-system-x86_64: warning: host doesn't support requested feature: \
                      CPUID[eax=01h].ECX.aes [bit 25]\n";
        let log = format!("reims-ctl 0.1.0 started t at now\n----\n{warned}qemu: up\n");
        assert_eq!(
            aes_in_log(&log).unwrap_or_default(),
            "logs/qemu.log: QEMU gave the guest no AES instructions (AES-NI), as this host's CPU \
             gives VMs none (\"host doesn't support requested feature: CPUID[eax=01h].ECX.aes\"): \
             the guest does its encryption in software\n"
        );
        let quiet = "reims-ctl 0.1.0 started t at now\n----\nqemu: up\n";
        assert_eq!(aes_in_log(quiet), None);
    }

    /// system.txt's guest line names the macOS release the VM's disk holds, read from its
    /// SystemVersion.plist, and the time of the disk's last write it is
    /// as of; a disk reims-ctl can't read, or one holding no macOS, gives "guest macOS version:
    /// unknown" and why.
    #[test]
    fn the_report_names_the_guest_s_macos_version_and_its_source() {
        let env = crate::testenv::Env::new("report-guest-macos");
        let vm = vm_logging(&env, "");
        let unread = guest_macos(&vm);
        let cant = "guest macOS version: unknown: reims-ctl can't read its disk";
        assert!(unread.starts_with(cant), "{unread}");
        let disk = vm.disk();
        crate::macos::tests::macos_disk(&disk, "26.7.2", "25G332");
        let at = std::time::SystemTime::UNIX_EPOCH + Duration::from_secs(1_796_594_421);
        let file = std::fs::File::options().write(true).open(&disk).unwrap();
        file.set_modified(at).unwrap();
        assert_eq!(
            guest_macos(&vm),
            "guest macOS version: 26.7.2 (25G332), from the SystemVersion.plist on its \
             disk, as of the disk's last write, 2026-12-06 22:00:21 +0000"
        );
        std::fs::write(&disk, vec![0u8; 1 << 16]).unwrap();
        let none = "guest macOS version: unknown: reims-ctl finds no macOS on its disk";
        assert_eq!(guest_macos(&vm), none);
    }

    #[test]
    fn zip_is_readable_by_unzip() {
        let dir = std::env::temp_dir().join(format!("reims-ctl-zip-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("t.zip");
        let mut z = Zip::new(private::Private::empty());
        z.add("a/one.txt", b"hello hello hello").unwrap();
        z.add("a/two.txt", &vec![b'x'; 100_000]).unwrap();
        std::fs::write(&p, z.finish()).unwrap();
        // In its folder, whose name may have letters that Windows gives unzip none of.
        let mut unzip = Command::new("unzip");
        if let Ok(o) = unzip.args(["-t", "t.zip"]).current_dir(&dir).output() {
            assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stdout));
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A report puts its zip in the downloads folder whole, once all it holds is gathered: a stop
    /// meanwhile, as Ctrl-C is in the seconds a running VM is watched for, leaves no zip that
    /// can't be opened. The folder is listed by the program the report runs as vulkaninfo.
    #[test]
    fn a_report_under_way_has_no_zip_in_the_downloads_folder() {
        let env = crate::testenv::Env::new("report-under-way");
        crate::testenv::no_host_tools(&env);
        let downloads = env.root.join("downloads");
        std::fs::create_dir_all(&downloads).unwrap();
        env.set("XDG_DOWNLOAD_DIR", &downloads);
        let vm = vm_logging(&env, "");
        let lists = crate::testenv::program(
            &env.root.join("lists-downloads"),
            "#!/bin/sh\necho \"downloads: [$(ls -A \"$XDG_DOWNLOAD_DIR\")]\"\n",
        );
        let none = wireless::Host::at(&env.root);
        let zip = bundle_with(&vm, Host::current(), lists.to_str().unwrap(), &none).unwrap();
        let entries = read_zip_entries(&zip);
        let (_, listed) = (entries.iter())
            .find(|(n, _)| n.ends_with("/vulkaninfo.txt"))
            .unwrap();
        let listed = String::from_utf8_lossy(listed);
        assert!(listed.contains("downloads: []"), "{listed}");
        // Nor does a test's report ask the Windows it runs on.
        if cfg!(windows) {
            let (_, system) = (entries.iter())
                .find(|(n, _)| n.ends_with("/system.txt"))
                .unwrap();
            let system = String::from_utf8_lossy(system);
            assert!(
                system.contains("powershell is not installed on this host"),
                "{system}"
            );
        }
        let left: Vec<_> = std::fs::read_dir(&downloads)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        assert_eq!(left, [zip]);
    }

    /// A report of which a step is refused, or that is cut off at it, leaves a whole zip under a
    /// report's name or none; and a log that can't be read costs the report that log alone, which
    /// it says.
    fn a_report_refused_or_cut_off_at_any_step_leaves_no_broken_zip(turns: Turns) {
        let mut bad = Vec::new();
        let env = std::cell::RefCell::new(None);
        let run = |turn: &steps::Turn| {
            drop(env.take());
            let made = crate::testenv::Env::new("report-steps");
            let downloads = made.root.join("downloads");
            std::fs::create_dir_all(&downloads).unwrap();
            made.set("XDG_DOWNLOAD_DIR", &downloads);
            let vm = vm_logging(&made, "what QEMU said\n");
            std::fs::write(vm.logs_dir().join("qemu.first.log"), "how it began\n").unwrap();
            let none = wireless::Host::at(&made.root);
            crate::testenv::no_host_tools(&made);
            env.replace(Some(made));
            let of = || bundle_with(&vm, Host::current(), "reims-ctl-no-vulkaninfo", &none);
            (crate::paths::downloads_dir(), turn.run(of))
        };
        let look = |(downloads, answer): (PathBuf, Result<PathBuf>), step: &str| {
            let zips: Vec<PathBuf> = (std::fs::read_dir(&downloads).unwrap())
                .map(|e| e.unwrap().path())
                .filter(|p| p.extension().is_some_and(|x| x == "zip"))
                .collect();
            // What ends a whole zip: the record of its files' list, of 22 bytes.
            let whole = |zip: &PathBuf| {
                let bytes = std::fs::read(zip).unwrap();
                bytes.len() > 22 && bytes[bytes.len() - 22..].starts_with(b"PK\x05\x06")
            };
            if !zips.iter().all(whole) || zips.len() != usize::from(answer.is_ok()) {
                bad.push(format!("{step}: {answer:?}, {zips:?}"));
            }
            let reads = ["open ", "metadata ", "read_dir "]
                .iter()
                .any(|s| step.starts_with(s));
            if reads && answer.is_err() {
                bad.push(format!("{step}: no report: {answer:?}"));
            }
            let left = std::fs::read_dir(&downloads).unwrap().count() - zips.len();
            if left > 0 && !turns.cut {
                bad.push(format!("{step}: {left} files left"));
            }
        };
        let steps = turns.take(run, look);
        assert!(steps.len() * turns.of > 6, "{steps:#?}");
        assert!(bad.is_empty(), "{} findings: {bad:#?}", bad.len());
    }
    crate::testenv::share_turns!(a_report_refused_or_cut_off_at_any_step_leaves_no_broken_zip);

    /// Only the four device-access groups appear in the Linux kernel section, never the user's
    /// name, private group or uid.
    #[test]
    fn a_first_start_s_long_log_keeps_its_two_ends() {
        let env = crate::testenv::Env::new("read-ends");
        let file = env.root.join("qemu.first.log");
        std::fs::write(&file, "the head, much, the tail").unwrap();
        let read = |caps| String::from_utf8(read_ends(&file, caps).unwrap()).unwrap();
        assert_eq!(read([8, 16]), "the head, much, the tail");
        assert_eq!(
            read([8, 8]),
            "the head\n(a report leaves out 8 bytes here)\nthe tail"
        );
    }

    #[test]
    fn device_groups_keeps_only_kvm_render_video_input() {
        assert_eq!(
            device_groups("alice wheel kvm render plugdev", ""),
            "groups: kvm render"
        );
        assert_eq!(
            device_groups("alice video input kvm render kvm", ""),
            "groups: video input kvm render"
        );
        assert_eq!(device_groups("alice wheel staff", ""), "groups: none");
        assert_eq!(device_groups("", ""), "groups: none");
        let devices = "crw-rw---- 1 root vmusers 10, 125 Dec 22 10:00 /dev/udmabuf";
        assert_eq!(
            device_groups("alice vmusers wheel", devices),
            "groups: vmusers"
        );
        assert_eq!(device_groups("root", devices), "groups: root");
    }

    /// The options that name the host's disks and network lose their values, and those that tell
    /// how the kernel drives the GPU and the IOMMU stay.
    #[test]
    fn boot_options_hides_what_the_disks_are_named() {
        assert_eq!(
            boot_options(
                "BOOT_IMAGE=/vmlinuz root=/dev/mapper/alices--laptop--vg-root ro \
                 rd.lvm.lv=alices-laptop/root resume=UUID=12 amd_iommu=on nvidia-drm.modeset=1 \
                 luks.name=12=alices-laptop hostname=alices-laptop systemd.machine_id=34 \
                 initrd=\\34\\6.9\\initrd\n"
            ),
            "BOOT_IMAGE=/vmlinuz root=<hidden> ro rd.lvm.lv=<hidden> resume=<hidden> \
             amd_iommu=on nvidia-drm.modeset=1 luks.name=<hidden> hostname=<hidden> \
             systemd.machine_id=<hidden> initrd=<hidden>"
        );
    }

    /// Lines of `system_profiler SPDisplaysDataType` whose key contains `Serial Number` are
    /// dropped while the rest of the display listing stays.
    #[test]
    fn strip_display_serials_drops_serial_number_lines() {
        let raw = "\
Graphics/Displays:
    Apple M3 Max:
      Displays:
        LG UltraFine:
          Resolution: 5120 x 2880
          Display Serial Number: 1234ABCD5678
          Serial Number: 9999XYZ
          Online: Yes";
        assert_eq!(
            strip_display_serials(raw),
            "\
Graphics/Displays:
    Apple M3 Max:
      Displays:
        LG UltraFine:
          Resolution: 5120 x 2880
          Online: Yes"
        );
    }

    /// Reads every entry of a zip archive written by [`Zip`], inflating deflated entries with
    /// `flate2` and checking each entry's length and CRC-32.
    pub(super) fn read_zip_entries(path: &Path) -> Vec<(String, Vec<u8>)> {
        use std::io::Read;
        let bytes = std::fs::read(path).unwrap();
        let u16_at = |at: usize| u16::from_le_bytes([bytes[at], bytes[at + 1]]);
        let u32_at = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        let mut out = Vec::new();
        let mut at = 0usize;
        while at + 4 <= bytes.len() && u32_at(at) == 0x0403_4b50 {
            let method = u16_at(at + 8);
            let crc = u32_at(at + 14);
            let comp_len = u32_at(at + 18) as usize;
            let uncomp_len = u32_at(at + 22) as usize;
            let name_len = u16_at(at + 26) as usize;
            let extra_len = u16_at(at + 28) as usize;
            let name_start = at + 30;
            let name_bytes = &bytes[name_start..name_start + name_len];
            let name = String::from_utf8(name_bytes.to_vec()).unwrap();
            let data_start = name_start + name_len + extra_len;
            let comp = &bytes[data_start..data_start + comp_len];
            let data = match method {
                0 => comp.to_vec(),
                8 => {
                    let mut dec = flate2::read::DeflateDecoder::new(comp);
                    let mut buf = Vec::with_capacity(uncomp_len);
                    dec.read_to_end(&mut buf).unwrap();
                    buf
                }
                other => panic!("unexpected zip compression method {other} for {name}"),
            };
            assert_eq!(data.len(), uncomp_len, "{name}");
            assert_eq!(crc32fast::hash(&data), crc, "{name}");
            out.push((name, data));
            at = data_start + comp_len;
        }
        assert!(at + 4 <= bytes.len() && u32_at(at) == 0x0201_4b50);
        out
    }

    fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
        !needle.is_empty() && haystack.windows(needle.len()).any(|w| w == needle)
    }

    fn contains_bytes_icase(haystack: &[u8], needle: &[u8]) -> bool {
        !needle.is_empty()
            && haystack
                .windows(needle.len())
                .any(|w| w.eq_ignore_ascii_case(needle))
    }

    /// system.txt's lines on a Linux host's clock are the source its kernel keeps time by and what
    /// the kernel's clock code and KVM said of the CPUs' time counters, as `dmesg` or the journal
    /// writes them, and none of another program's, whose command can name the user.
    #[test]
    fn a_hosts_clock_is_told_without_other_programs_lines() {
        let said = "clock source: hpet, of hpet acpi_pm \n\
            [    0.000000] tsc: Detected 1796.618 MHz processor\n\
            [    0.028310] clocksource: hpet: mask: 0xffffffff max_cycles: 0xffffffff\n\
            [   12.310000] tsc: Marking TSC unstable due to clocksource watchdog\n\
            [   12.310001] TSC found unstable after boot, most likely due to broken BIOS. \
            Use 'tsc=unstable'.\n\
            [   40.000000] ptrace attach of \"/home/ann/qemu -cpu host,+invtsc\"[1]\n\
            kvm: SMP vm created on host with unstable TSC; guest TSC will not be reliable\n";
        assert_eq!(
            clock(said),
            "clock source: hpet, of hpet acpi_pm \n\
             tsc: Detected 1796.618 MHz processor\n\
             tsc: Marking TSC unstable due to clocksource watchdog\n\
             TSC found unstable after boot, most likely due to broken BIOS. Use 'tsc=unstable'.\n\
             kvm: SMP vm created on host with unstable TSC; guest TSC will not be reliable"
        );
        assert_eq!(clock(""), "");
    }

    /// End-to-end check of [`bundle`]: every file added to the report zip has the host's home,
    /// user path component, VM MAC, USB serial, `/dev/disk/by-id/` link names, OpenCore identity
    /// and secret `extra_env` values replaced, while ordinary settings and non-UTF-8 bytes stay.
    #[test]
    fn a_report_zip_replaces_known_private_values() {
        let env = crate::testenv::Env::new("report-private");
        crate::testenv::no_host_tools(&env);
        let downloads = env.root.join("downloads");
        std::fs::create_dir_all(&downloads).unwrap();
        env.set("XDG_DOWNLOAD_DIR", &downloads);

        let dir = env.root.join("vm");
        std::fs::create_dir_all(dir.join("logs")).unwrap();
        // What the VM's accelerator translated of macOS stays with the VM.
        std::fs::write(dir.join(crate::engine::STORE), "TRANSLATED-CODE").unwrap();
        // Raw OpenCore image whose ROM is 525400AB12CD (base64 `UlQAqxLN`).
        let oc_plist = crate::opencore::tests::plist("")
            .replace("<data>UlQAAQID</data>", "<data>UlQAqxLN</data>");
        std::fs::write(
            dir.join("opencore.img"),
            crate::opencore::tests::image(oc_plist.as_bytes()),
        )
        .unwrap();

        let home = crate::paths::home();
        let home_extra = crate::testenv::toml_path(&home.join("secret.img"));
        // The name to look for: the home's last part, which is the user's but where it names no one.
        let user = home
            .file_name()
            .map_or("root".into(), |n| n.to_string_lossy().into_owned());
        let named = !private::NOT_USERS.contains(&user.as_str());

        let mac = "52:54:00:ab:cd:ef";
        let usb_serial = "00008110-001234567890001E";
        let disk1 = "nvme-Samsung_SSD_980_PRO_S69ENX0T123456";
        let disk2 = "ata-WDC_WD40EFZX-68AWUN0_WD-WX1234567890";
        let token = "ghp_reportSecretToken99";
        let toml = format!(
            r#"
            name = "t"
            profile = "q35-x86_64"
            cpus = 2
            memory_mib = 4096
            disk = "disk.img"
            disk_format = "raw"
            extra_args = ["-drive", "file={home_extra}"]
            [network]
            mac = "{mac}"
            [q35]
            opencore = "opencore.img"
            opencore_format = "raw"
            firmware_code = "OVMF_CODE.fd"
            firmware_vars = "OVMF_VARS.fd"
            [extra_env]
            API_TOKEN = "{token}"
            MESA_VK_DEVICE_SELECT = "10de:2204"
            [[usb]]
            id = "05ac:12a8"
            serial = "{usb_serial}"
            [[host_disk]]
            path = "/dev/disk/by-id/{disk1}"
            [[host_disk]]
            path = "/dev/loop7"
            [[host_disk]]
            path = "/dev/disk/by-id/{disk2}"
            "#
        );
        std::fs::write(dir.join(crate::vm::CONFIG_FILE), toml).unwrap();
        let vm = Vm::load(&dir).unwrap();
        // What a suspend keeps of the VM's USB devices is in no report.
        let last_serial = "4C530001230704115291";
        let last = format!(r#"{{"usb-0781-5583":"in;3-2;;={last_serial}"}}"#);
        std::fs::write(dir.join(crate::usb::LAST), last).unwrap();

        let mut log = Vec::new();
        writeln!(log, "home={}", home.join("vms/secret.img").display()).unwrap();
        writeln!(log, "mount=/run/media/{user}/disk").unwrap();
        writeln!(
            log,
            "mac=52:54:00:AB:CD:EF usb={usb_serial} \
             d1=/dev/disk/by-id/{disk1} d2=/dev/disk/by-id/{disk2} loop=/dev/loop7"
        )
        .unwrap();
        writeln!(
            log,
            "oc=C02D40VEPN5T C02029100GU0000JA \
             4a2b8c1d-0e3f-4a5b-8c6d-7e8f9a0b1c2d 525400ab12cd"
        )
        .unwrap();
        writeln!(log, "API_TOKEN={token} MESA_VK_DEVICE_SELECT=10de:2204").unwrap();
        log.extend_from_slice(b"raw=\xff\xfe\x80\n");
        std::fs::write(vm.qemu_log(), &log).unwrap();
        let panic = "panic(cpu 0): of our own\nSystem serial: C02D40VEPN5T\n";
        let vars = crate::firmware_vars::tests::with_panic(panic);
        std::fs::write(dir.join("OVMF_VARS.fd"), vars).unwrap();

        let none = wireless::Host::at(&env.root);
        let zip_path = bundle_with(&vm, Host::current(), "reims-ctl-no-vulkaninfo", &none).unwrap();
        assert_eq!(zip_path.parent(), Some(downloads.as_path()));
        let entries = read_zip_entries(&zip_path);
        assert!(entries.iter().any(|(n, _)| n.ends_with("/system.txt")));
        assert!(entries.iter().any(|(n, _)| n.ends_with("/vm.toml")));
        // What doctor says is in it, as a reporter would be asked for.
        let (_, system) = (entries.iter())
            .find(|(n, _)| n.ends_with("/system.txt"))
            .unwrap();
        assert!(contains_bytes(system, b"== doctor\nok   host: "));
        // The tools that ask the host's GPUs were the stand-ins.
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        for tool in if cfg!(target_os = "macos") {
            &["system_profiler"][..]
        } else {
            &["lspci", "nvidia-smi"]
        } {
            let line = crate::testenv::stand_in_line(tool);
            assert!(contains_bytes(system, line.as_bytes()), "{tool}");
        }
        // What stays in it is said after it is written, macOS's console where it wrote any.
        let private = still_private(&vm);
        assert!(!private.contains("console"), "{private}");
        std::fs::write(vm.serial_log(), "").unwrap();
        assert_eq!(still_private(&vm), private);
        std::fs::write(vm.serial_log(), "Darwin").unwrap();
        assert!(still_private(&vm).contains("wrote to its console"));
        // What a Linux host takes out of memory, how its processors are used, and what the VM's disk
        // is on.
        for section in [
            "kvm\n",
            "memory\ntransparent_hugepage: ",
            "processors\npressure: ",
            "the VM's disk\n",
        ] {
            let section = format!("\n== {section}");
            assert_eq!(
                contains_bytes(system, section.as_bytes()),
                Host::current().os == Os::Linux,
                "{section}"
            );
        }
        assert!(contains_bytes(system, b"\n== battery\nthis computer:\n"));
        // Where this host can run the VM, and so has a command for it.
        assert_eq!(
            entries.iter().any(|(n, _)| n.ends_with("/launch.sh")),
            runtime::invocation_for_print(&vm, Host::current(), false).is_ok()
        );
        assert!(entries.iter().any(|(n, _)| n.ends_with("/logs/qemu.log")));
        // The panic macOS left in the firmware's variables is a file of its own, and state.txt
        // names it.
        let text = |file: &str| {
            let (_, bytes) = (entries.iter()).find(|(n, _)| n.ends_with(file)).unwrap();
            String::from_utf8_lossy(bytes)
        };
        let panic = "panic(cpu 0): of our own\nSystem serial: <serial>\n";
        assert_eq!(text("/guest-panic.txt"), panic);
        assert!(text("/state.txt").contains("guest-panic.txt has what it said"));

        for (name, bytes) in &entries {
            assert!(!contains_bytes_icase(bytes, mac.as_bytes()), "{name}");
            assert!(!contains_bytes(bytes, usb_serial.as_bytes()), "{name}");
            assert!(!contains_bytes(bytes, last_serial.as_bytes()), "{name}");
            assert!(!contains_bytes(bytes, disk1.as_bytes()), "{name}");
            assert!(!contains_bytes(bytes, disk2.as_bytes()), "{name}");
            assert!(!contains_bytes(bytes, b"C02D40VEPN5T"), "{name}");
            assert!(!contains_bytes(bytes, b"C02029100GU0000JA"), "{name}");
            assert!(
                !contains_bytes_icase(bytes, b"4A2B8C1D-0E3F-4A5B-8C6D-7E8F9A0B1C2D"),
                "{name}"
            );
            assert!(!contains_bytes_icase(bytes, b"525400AB12CD"), "{name}");
            assert!(!contains_bytes(bytes, token.as_bytes()), "{name}");
            for sep in ["/", "\\"] {
                let part = format!("{sep}{user}{sep}");
                assert!(!named || !contains_bytes(bytes, part.as_bytes()), "{name}");
            }
        }

        let (_, qemu_log) = entries
            .iter()
            .find(|(n, _)| n.ends_with("/logs/qemu.log"))
            .unwrap();
        for expected in [
            &b"mac=<mac>"[..],
            b"usb=<serial>",
            b"d1=/dev/disk/by-id/<disk 1>",
            b"d2=/dev/disk/by-id/<disk 2>",
            b"loop=/dev/loop7",
            b"oc=<serial> <mlb> <uuid> <rom>",
            b"API_TOKEN=<hidden> MESA_VK_DEVICE_SELECT=10de:2204",
            b"raw=\xff\xfe\x80\n",
        ] {
            assert!(
                contains_bytes(qemu_log, expected),
                "missing {:?} in qemu.log",
                String::from_utf8_lossy(expected)
            );
        }
        assert!(home.parent().is_none() || contains_bytes(qemu_log, b"home=~"));
        assert!(!named || contains_bytes(qemu_log, b"mount=/run/media/<user>/disk"));
        let (_, vm_toml) = entries
            .iter()
            .find(|(n, _)| n.ends_with("/vm.toml"))
            .unwrap();
        for expected in [
            &b"mac = \"<mac>\""[..],
            b"API_TOKEN = <hidden>",
            b"MESA_VK_DEVICE_SELECT = \"10de:2204\"",
            b"serial = \"<serial>\"",
            b"path = \"/dev/disk/by-id/<disk 1>\"",
            b"path = \"/dev/loop7\"",
            b"path = \"/dev/disk/by-id/<disk 2>\"",
        ] {
            assert!(
                contains_bytes(vm_toml, expected),
                "missing {:?} in vm.toml",
                String::from_utf8_lossy(expected)
            );
        }
    }
}
