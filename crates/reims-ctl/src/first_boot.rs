//! An arm64 VM's first boot, which reims-ctl runs and finishes itself.
//!
//! A restore leaves the VM for one boot of its guest before it is ready
//! (crates/reims-restore/docs/design.md, "The Data volume, by EACS"). At that boot macOS makes its
//! Data volume by EACS, which deletes the LocalPolicy the VM boots with and NVRAM's policy nonces,
//! and resets the VM; booted again as it is, the VM stops in Ambrosia (`can't read the boot
//! objects`). reims-restore's finish ([`finish_eacs`]) puts back what EACS deleted, or, where the
//! boot failed or was cut short (`cut_short`), puts the VM back as the restore left it for one more first boot
//! where the restore kept a clone of its disk, and gives up where it kept none.
//! The restore's copies in the VM's directory, `isc.pre-eacs` and `aux.pre-eacs`, mark a VM whose
//! first boot is left ([`left`]); the finish removes them once the VM is ready.
//!
//! A start of such a VM finishes first ([`finish`], which [`runtime::start`] runs before QEMU
//! does, and which tells a boot still to run from one that ended). Its QEMU then ends at the
//! guest's reset (`-no-reboot`) and serves a second QMP socket ([`socket`]), on which the command
//! that started it waits ([`wait`]) for QEMU's SHUTDOWN event, whose reason is QAPI's
//! ShutdownCause (QEMU's qapi/run-state.json). A reset by the guest (`guest-reset`), or its panic
//! (`guest-panic`), ends the boot, and the waiter says which, with that reason, and starts the VM
//! again, which finishes it first; any other end, as a stop's power off (`host-qmp-quit`), a
//! signal or the window's close, ends the wait. Where the command ends first (Ctrl-C, a closed
//! terminal), nothing waits, and the VM's next start finishes what the boot did. A VM that resets
//! [`EARLY_MAX`] times in a row before EACS began is not started again.
//!
//! macOS's eraser, which runs EACS, can crash at such a boot, before it erased anything, and macOS
//! neither runs it again nor resets the VM: the screen keeps the logo and an empty bar for good.
//! It crashes on a volume its disk service has not named yet, a race it loses where QEMU emulates
//! the CPU (reims-restore's design.md has the measurements). There the waiter also reads the
//! console of the guest's kernel from a buffer in QEMU's memory ([`CONSOLE`]), and where the
//! kernel says the eraser crashed, it powers QEMU off and starts the first boot again, one of the
//! tries a boot whose EACS failed is given too, counted and said as those are.
//!
//! What the guest's kernel wrote to its console at a first boot is in the VM's serial log too
//! (crate::qemu), whatever its logs are set to. Where macOS stopped with an error there, a kernel
//! panic, which resets the VM, the log is what says so ([`panic()`]), to the user and in a report; it
//! goes once such a boot ends well ([`finish`]).
//!
//! [`finish_eacs`]: reims_restore::pipeline::finish_eacs

use crate::host::{Host, Profile};
use crate::paths;
use crate::qmp;
use crate::runtime::{self, StartExtras, Started};
use crate::vm::Vm;
use anyhow::{Result, anyhow, bail};
use base64::Engine;
use base64::prelude::BASE64_STANDARD;
use reims_restore::pipeline::{EACS_DISK, Finish, GiveUp, eraser_crashed};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::time::{Duration, Instant};

/// Whether `vm` is an arm64 VM whose first boot is left: the restore's copies of the iBoot
/// system container's partition and of the auxiliary storage are in its directory, as
/// reims-restore's finish looks for them, until the finish readies the VM.
pub fn left(vm: &Vm) -> bool {
    use reims_restore::pipeline::{EACS_AUX, EACS_ISC};
    [EACS_ISC, EACS_AUX]
        .iter()
        .all(|f| vm.dir.join(f).is_file())
}

/// The QMP socket a first boot's QEMU serves beside the VM's own, for [`wait`]: the VM's
/// ([`Vm::qmp_socket_made`]) with the extension `fb`, so its path is never longer.
pub fn socket(vm: &Vm) -> PathBuf {
    vm.qmp_socket_made().with_extension("fb")
}

/// Whether a QEMU of `vm` serves [`socket`]: one that a start of this reims-ctl ran for its
/// first boot, which ends at the guest's reset, unlike an older reims-ctl's.
pub fn waited_on(vm: &Vm) -> bool {
    std::fs::symlink_metadata(socket(vm)).is_ok()
}

/// Whether QEMU emulates `vm`'s first boot now with nothing waiting on it, as after the command or
/// the interface that started it ended: QEMU answers on [`socket`], which it does for one client
/// at a time. A start then waits on that boot itself, and reads what [`CONSOLE`] kept meanwhile.
pub fn unwaited(vm: &Vm, host: Host) -> bool {
    let free = || qmp::Qmp::connect(&socket(vm), Duration::from_secs(2)).is_ok();
    reads_console(vm, host) && left(vm) && free()
}

/// What a start says where the finish made the VM ready.
pub const FINISHED: &str =
    "macOS's first boot made its Data volume: the VM is finished, and starts again on its own";

/// Whether the wait on `vm`'s first boot on `host` also reads the guest's console, for the crash of
/// the module's comment: where the host's own CPU doesn't run the VM, as an arm64 one on an x86-64
/// host ([`crate::engine::foreign`]), whether QEMU emulates it there or has an accelerator
/// of its own for it ([`crate::engine`]).
pub fn reads_console(vm: &Vm, host: Host) -> bool {
    crate::engine::foreign(vm.config.profile, host)
}

/// What a start says once the VM is finished, as macOS is about to ask whether it may update
/// itself: macOS can't bring a VM restored from an IPSW to a newer one, and `reims-ctl upgrade`
/// does (docs/known-issues.md, "An Apple silicon VM can't update macOS from inside").
pub const NO_UPDATES: &str = "turn off automatic updates in this macOS (System Settings, General, \
                              Software Update): macOS can't update itself inside an Apple silicon \
                              VM. For a newer macOS, shut the VM down and run reims-ctl upgrade";

/// Whether something other than macOS's own reset ended the first boot of the stopped `vm` that ran
/// last, a stop, the window's close, a kill or a power cut among them, or a panic, whose reset is no
/// sign of a boot that did its work: by the QEMU log of that run, which each start begins anew after
/// the finish. QEMU writes the line of the guest's reset there itself ([`RESET_BY_GUEST`]), so a
/// boot is known to have ended well with no command left to wait on it. False where the log holds no
/// run, as where its file is gone: then what the disk says counts, and no VM stays unfinished for a
/// lost log.
fn cut_short(vm: &Vm) -> bool {
    let log = vm.qemu_log();
    // The library's lines as it exits come after the reset's.
    let end = crate::logs::read_tail(&log, 1 << 20).unwrap_or_default();
    let reset = String::from_utf8_lossy(&end).contains(RESET_BY_GUEST);
    let ran = runtime::run_log(&log).lines().any(|l| l.trim() == "----");
    ran && (!reset || panic(vm).is_some())
}

/// QEMU's line of a reset the guest asked for, in its log (vendor/qemu's `system/runstate.c`).
const RESET_BY_GUEST: &str = "VM reset asked for: guest-reset";

/// What macOS's kernel said as it stopped with an error, its panic, at the first boot of `vm` that
/// ended last: the first such line of the serial log, which holds that boot's console alone, without
/// the kernel's addresses before it and cut to [`PANIC_LEN`]. None where the log tells of none.
pub fn panic(vm: &Vm) -> Option<String> {
    let console = crate::logs::read_tail(&vm.serial_log(), CONSOLE_SIZE as u64).ok()?;
    let console = String::from_utf8_lossy(&console);
    let said = console
        .lines()
        .find_map(|l| l.split_once("panic(cpu ")?.1.split_once("): "))?
        .1;
    let said: String = said.chars().filter(|c| !c.is_control()).collect();
    let cut: String = said.chars().take(PANIC_LEN).collect();
    Some(match cut.len() < said.len() {
        true => format!("{}...", cut.trim_end()),
        false => cut.trim_end().into(),
    })
}

/// The most characters of a panic that [`panic()`] gives.
const PANIC_LEN: usize = 160;

/// What hears the finish's outcome before QEMU starts, with the start's `progress`: its error
/// ends the start there.
pub type Go<'a> = dyn FnMut(&Finish, &mut dyn FnMut(&str)) -> Result<()> + 'a;

/// Finishes `vm`'s first boot where it is left ([`left`]), before its QEMU starts:
/// reims-restore's finish, saying what it did where the boot ended; `go` then hears the outcome.
/// A give-up of the finish says how to restore the VM again.
pub fn finish(vm: &Vm, go: &mut Go, progress: &mut dyn FnMut(&str)) -> Result<()> {
    if !left(vm) {
        return Ok(());
    }
    let done = match reims_restore::pipeline::finish_eacs(&vm.dir, cut_short(vm)) {
        Ok(done) => done,
        Err(e) => return Err(unfinished(vm, e)),
    };
    match &done {
        Finish::Ready => {
            // The console of a boot that went well is no one's to read, and a report takes every
            // log.
            let _ = std::fs::remove_file(vm.serial_log());
            progress(FINISHED);
            progress(NO_UPDATES);
        }
        Finish::FirstBootLeft => {}
        Finish::BootAgain(why) => progress(why),
    }
    go(&done, progress)
}

/// `e`, an error of reims-restore's on `vm`'s first boot, with how to restore the VM again where it
/// gives up.
fn unfinished(vm: &Vm, e: anyhow::Error) -> anyhow::Error {
    let name = vm.name();
    if e.downcast_ref::<GiveUp>().is_some() {
        anyhow!("{e} (reims-ctl delete {name}, then reims-ctl create {name} --ipsw)")
    } else {
        e.context(format!("finish {name}'s first boot"))
    }
}

/// How many boots in a row may end with the guest's reset before EACS began (the finish found
/// the first boot still to run) before [`wait`] stops starting the VM again.
pub const EARLY_MAX: u32 = 3;

/// The chardev of an arm64 VM's serial port at an emulated first boot ([`reads_console`]), and at a
/// later start with the VM's logs off ([`console_since`]): a buffer of [`CONSOLE_SIZE`] bytes in
/// QEMU's memory, which keeps the newest, and which QMP's `ringbuf-read` reads from where the last
/// read ended ([`text`]).
pub const CONSOLE: &str = "console";

/// [`CONSOLE`]'s bytes, a power of two, as QEMU asks: more than the kernel writes between two
/// reads ([`CONSOLE_EVERY`]).
pub const CONSOLE_SIZE: usize = 1 << 20;

/// How often [`Qemu`] reads [`CONSOLE`].
const CONSOLE_EVERY: Duration = Duration::from_secs(2);

/// What [`Boots::end`] gives where the eraser crashed and QEMU was powered off for it, beside
/// QEMU's own reasons.
const CRASHED: &str = "eraser-crash";

/// What [`wait`] needs of the VM's QEMU, apart so its tests run without one.
pub trait Boots {
    /// Whether the CPU of `vm`, whose first boot runs, is emulated ([`crate::engine::emulated`]).
    fn emulated(&self, vm: &Vm) -> bool;
    /// Waits for the running first boot's end: QEMU's SHUTDOWN reason, [`CRASHED`], or `None`
    /// where QEMU ended without either.
    fn end(&mut self, vm: &Vm) -> Result<Option<String>>;
    /// Waits for the QEMU whose boot ended to exit.
    fn gone(&mut self, vm: &Vm) -> Result<()>;
    /// Starts the VM again ([`runtime::start_after`]), the finish's outcome told to `go`.
    fn start(&mut self, vm: &Vm, go: &mut Go, progress: &mut dyn FnMut(&str)) -> Result<Started>;
}

/// Waits on `vm`'s first boot, which a start just started with `headless` and `extras`, and
/// starts the VM again each time such a boot ends with the guest's reset, until a start runs it
/// finished: that start, or `None` where a boot ended otherwise. The first wait says, in one
/// line, what the boot does and that `reims-ctl start` finishes the VM where the wait ends
/// first; a later one, of which there can be many ([`EACS_MAX_TRIES`]), says the second alone. A
/// boot that the guest's reset or panic ended says so, with the reason QEMU gave, before the
/// finish.
///
/// [`EACS_MAX_TRIES`]: reims_restore::pipeline::EACS_MAX_TRIES
pub fn wait(
    vm: &Vm,
    host: Host,
    headless: bool,
    extras: &StartExtras,
    progress: &mut dyn FnMut(&str),
) -> Result<Option<Started>> {
    let mut qemu = Qemu {
        host,
        headless,
        extras,
    };
    wait_on(vm, &mut qemu, progress)
}

/// [`wait`], on `boots`.
pub fn wait_on(
    vm: &Vm,
    boots: &mut dyn Boots,
    progress: &mut dyn FnMut(&str),
) -> Result<Option<Started>> {
    let name = vm.name();
    let mut early = 0;
    progress(&waiting(vm, boots.emulated(vm)));
    loop {
        let end = match boots.end(vm) {
            Ok(end) => end,
            Err(e) => bail!(
                "{e:#}: its first boot can't be waited on; once it ends, reims-ctl start {name} \
                 finishes the VM"
            ),
        };
        match end.as_deref() {
            Some(CRASHED) => {}
            Some(reason @ ("guest-reset" | "guest-panic")) => progress(&ended_with(reason)),
            Some(reason) => {
                progress(&format!(
                    "its first boot ended before it finished ({}): reims-ctl start {name} \
                     finishes it",
                    ended_by(reason)
                ));
                return Ok(None);
            }
            None => bail!(
                "QEMU ended without shutting the VM down, as it does when it is killed or crashes \
                 (its log is {}): reims-ctl start {name} finishes the VM",
                paths::tilde(&vm.qemu_log())
            ),
        }
        boots.gone(vm)?;
        let crash = end.as_deref() == Some(CRASHED);
        let started = boots.start(
            vm,
            &mut |done, progress| {
                if !matches!(done, Finish::FirstBootLeft) {
                    early = 0;
                    return Ok(());
                }
                if crash {
                    early = 0;
                    progress(&eraser_crashed(&vm.dir).map_err(|e| unfinished(vm, e))?);
                    return Ok(());
                }
                early += 1;
                let panic = panic(vm);
                if early >= EARLY_MAX {
                    let stopped = match &panic {
                        Some(said) => format!("macOS stopped with an error, \"{said}\", and"),
                        None => "macOS".into(),
                    };
                    bail!(
                        "{stopped} reset {name} {EARLY_MAX} times in a row before it began making \
                         its Data volume, so {name} was not started again. {} has what macOS said \
                         last, and reims-ctl report {name} zips what a bug report needs. \
                         reims-ctl start {name} tries again; a VM restored again (reims-ctl delete \
                         {name}, then reims-ctl create {name} --ipsw) starts over",
                        paths::tilde(&vm.serial_log())
                    );
                }
                progress(&match panic {
                    Some(said) => format!(
                        "macOS stopped with an error, \"{said}\", before it began making its Data \
                         volume ({early} of {EARLY_MAX} such stops in a row): starting its first \
                         boot again"
                    ),
                    None => format!(
                        "it reset before macOS began making its Data volume ({early} of \
                         {EARLY_MAX} such resets in a row): starting its first boot again"
                    ),
                });
                Ok(())
            },
            progress,
        )?;
        if !started.first_boot {
            return Ok(Some(started));
        }
        progress(&started_again(name, started.pid));
    }
}

/// The one line said while `vm`'s first boot runs: what it does, that it is to be left alone until
/// macOS's setup appears, with what one that is cut off costs, which is a new restore where the file
/// system kept no clone of the restored disk; that the boot is slow where the VM's CPU is `emulated`,
/// and nowhere else; and that `reims-ctl start` finishes the VM where the wait ends first.
fn waiting(vm: &Vm, emulated: bool) -> String {
    let name = vm.name();
    let cut = match vm.dir.join(EACS_DISK).is_file() {
        true => "it starts over if it is cut off",
        false => "if it is cut off, macOS may have to be installed again",
    };
    let slow = match emulated {
        true => "; this computer has to emulate the VM's CPU, so that boot takes far longer",
        false => "",
    };
    format!(
        "its first boot runs: macOS makes its Data volume and then resets the VM on its own, \
         after which this command finishes the VM and starts it again{slow}. Leave the VM \
         running, and its window open, until macOS's setup appears: {cut}. If this command ends \
         first, reims-ctl start {name} finishes the VM"
    )
}

/// The one line said once a first boot of the VM `name` was started again, as process `pid`, and
/// is waited on.
fn started_again(name: &str, pid: i32) -> String {
    format!(
        "started again (pid {pid}). If this command ends first, reims-ctl start {name} finishes \
         the VM"
    )
}

/// What a wait says where the guest's reset or panic ended the first boot, by its SHUTDOWN
/// event's `reason`, before the finish.
fn ended_with(reason: &str) -> String {
    let by = reason.trim_start_matches("guest-");
    format!("its first boot ended with the guest's {by} ({reason}): finishing the VM")
}

/// What ended a first boot, by its SHUTDOWN event's `reason` other than the guest's reset or
/// panic.
fn ended_by(reason: &str) -> String {
    match reason {
        "host-qmp-quit" => "QEMU was told to quit, as reims-ctl stop's power off tells it".into(),
        "host-signal" => "QEMU ended on a signal".into(),
        "host-ui" => "its window was closed".into(),
        "guest-shutdown" => "its guest shut down".into(),
        "host-error" => "QEMU ended it on an error of the host's".into(),
        r => format!("QEMU shut it down: {r}"),
    }
}

/// How long [`Qemu`] waits for QEMU's QMP greeting on [`socket`].
const CONNECT_WAIT: Duration = Duration::from_secs(10);

/// How long [`Qemu`] waits for QEMU to exit after the guest reset the VM.
const GONE_WAIT: Duration = Duration::from_secs(60);

/// [`Boots`] on the VM's QEMU.
struct Qemu<'a> {
    host: Host,
    headless: bool,
    extras: &'a StartExtras,
}

impl Boots for Qemu<'_> {
    fn emulated(&self, vm: &Vm) -> bool {
        let engine = crate::engine::of(vm, self.host);
        crate::engine::emulated(vm.config.profile, self.host, engine.as_deref())
    }

    fn end(&mut self, vm: &Vm) -> Result<Option<String>> {
        let mut qmp = qmp::Qmp::connect(&socket(vm), CONNECT_WAIT)?;
        if reads_console(vm, self.host) {
            end_or_crash(&mut qmp, CONSOLE_EVERY)
        } else {
            qmp.shutdown_reason()
        }
    }

    fn gone(&mut self, vm: &Vm) -> Result<()> {
        let since = Instant::now();
        while runtime::pid(vm).is_some() {
            if since.elapsed() > GONE_WAIT {
                let name = vm.name();
                bail!(
                    "QEMU still runs {} s after the guest reset the VM: reims-ctl stop {name} \
                     --force powers it off, and reims-ctl start {name} then finishes the VM",
                    GONE_WAIT.as_secs()
                );
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        Ok(())
    }

    fn start(&mut self, vm: &Vm, go: &mut Go, progress: &mut dyn FnMut(&str)) -> Result<Started> {
        runtime::start_after(vm, self.host, self.headless, self.extras, go, progress)
    }
}

/// The end of the first boot of the QEMU `qmp` is connected to: its SHUTDOWN reason, or
/// [`CRASHED`] once its [`CONSOLE`], read at each `every`, tells of the eraser's crash, for which
/// this powers QEMU off. A QEMU with no such buffer gives its SHUTDOWN reason alone.
fn end_or_crash(qmp: &mut qmp::Qmp, every: Duration) -> Result<Option<String>> {
    let mut console = Console::default();
    loop {
        qmp.listen(every)?;
        if let Some(reason) = qmp.shut_down() {
            return Ok(Some(reason));
        }
        let read = read_console(qmp);
        if let Some(reason) = qmp.shut_down() {
            return Ok(Some(reason));
        }
        match read {
            Ok(piece) if console.crash(&piece) => {
                // A QEMU that ends before it answers was told all the same.
                let _ = qmp.execute("quit", None);
                return Ok(Some(CRASHED.into()));
            }
            Ok(_) => {}
            Err(e) if e.is::<qmp::Unanswered>() => {}
            Err(_) => return qmp.shutdown_reason(),
        }
    }
}

/// QMP's read of [`CONSOLE`]'s whole buffer.
fn read_console(qmp: &mut qmp::Qmp) -> Result<String> {
    let read = json!({ "device": CONSOLE, "size": CONSOLE_SIZE, "format": "base64" });
    Ok(text(&qmp.execute("ringbuf-read", Some(read))?))
}

/// What the running `vm`'s guest wrote to its console since the last read, where that goes to
/// [`CONSOLE`], from a QEMU that answers each question within `wait`; None where it doesn't, and at a
/// first boot, whose start reads it.
pub fn console_since(vm: &Vm, wait: Duration) -> Option<String> {
    if vm.config.profile != Profile::VmappleArm64 || left(vm) {
        return None;
    }
    let mut qmp = qmp::Qmp::connect(&vm.qmp_socket(), wait).ok()?;
    read_console(&mut qmp).ok()
}

/// What a read of the console in base64 holds, as text. QEMU's plain answer is a C string and ends
/// at the first zero byte, the rest of what was read lost; macOS writes such bytes there, "Progress
/// app is loading" ending in one, within seconds of the eraser's crash.
fn text(piece: &Value) -> String {
    let bytes = BASE64_STANDARD.decode(piece.as_str().unwrap_or_default());
    String::from_utf8_lossy(&bytes.unwrap_or_default()).into_owned()
}

/// The guest's console as [`end_or_crash`] reads it, a piece at a time.
#[derive(Default)]
struct Console {
    /// The line whose end has not come.
    line: String,
}

impl Console {
    /// Whether a line that `text` ends or begins says that the kernel denied the eraser a core
    /// dump, as it does when one of macOS's own programs crashes: it names the program by the
    /// first 16 characters of its name, in brackets.
    fn crash(&mut self, text: &str) -> bool {
        self.line.push_str(text);
        let crash = |l: &str| l.contains("core dump") && l.contains("(mobile_obliterat");
        let found = self.line.lines().any(crash);
        if let Some(end) = self.line.rfind('\n') {
            self.line.drain(..=end);
        }
        found
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::StartWindow;

    /// Boots that end as `ends` says, each start's finish as `finishes` says, in order.
    struct Fake {
        ends: Vec<Option<&'static str>>,
        finishes: Vec<Finish>,
        started: Vec<i32>,
    }

    impl Boots for Fake {
        fn emulated(&self, _: &Vm) -> bool {
            false
        }

        fn end(&mut self, _: &Vm) -> Result<Option<String>> {
            Ok(self.ends.remove(0).map(String::from))
        }

        fn gone(&mut self, _: &Vm) -> Result<()> {
            Ok(())
        }

        fn start(
            &mut self,
            _: &Vm,
            go: &mut Go,
            progress: &mut dyn FnMut(&str),
        ) -> Result<Started> {
            let done = self.finishes.remove(0);
            if let Finish::BootAgain(why) = &done {
                progress(why);
            }
            go(&done, progress)?;
            let pid = 100 + self.started.len() as i32;
            self.started.push(pid);
            Ok(Started {
                pid,
                launch_note: None,
                notes: Vec::new(),
                window: StartWindow::Headless,
                first_boot: !matches!(done, Finish::Ready),
            })
        }
    }

    fn vm() -> Vm {
        let config = "name = \"t\"\nprofile = \"vmapple-arm64\"\ncpus = 2\nmemory_mib = 4096\n\
                      disk = \"disk.img\"\ndisk_format = \"raw\"\n\n[vmapple]\naux = \"aux.img\"\n\
                      ecid = \"0x7\"\n";
        Vm {
            dir: PathBuf::from("/vms/t"),
            config: toml::from_str(config).unwrap(),
        }
    }

    /// The console of an arm64 VM's first boot is read on x86-64 Linux and Windows, and no VM's on
    /// any other host.
    #[test]
    fn an_arm64_vms_console_is_read_on_x86_64_alone() {
        use crate::host::{Arch, Os, Profile};
        let on = |vm: &Vm| {
            [
                (Os::Linux, Arch::X86_64),
                (Os::Windows, Arch::X86_64),
                (Os::Linux, Arch::Aarch64),
                (Os::Mac, Arch::Aarch64),
            ]
            .map(|(os, arch)| reads_console(vm, Host { os, arch }))
        };
        let mut vm = vm();
        assert_eq!(on(&vm), [true, true, false, false]);
        vm.config.profile = Profile::Q35X86_64;
        assert_eq!(on(&vm)[..2], [false, false]);
    }

    fn run(fake: &mut Fake) -> (Result<Option<Started>, String>, Vec<String>) {
        run_vm(&vm(), fake)
    }

    fn run_vm(vm: &Vm, fake: &mut Fake) -> (Result<Option<Started>, String>, Vec<String>) {
        let mut said = Vec::new();
        let r = wait_on(vm, fake, &mut |s| said.push(s.to_string()));
        (r.map_err(|e| format!("{e:#}")), said)
    }

    /// A first boot that resets the VM is started again, its finish first; once a finish readies
    /// the VM, the wait ends with that start. The last thing said before each wait names
    /// `reims-ctl start`, what the boot does is said once, and each boot's end
    /// by the guest is said with QEMU's reason before the finish.
    #[test]
    fn a_first_boot_that_resets_is_started_again_until_it_is_finished() {
        let again = "macOS's first boot was cut short: one more first boot (try 2 of 20)";
        let mut fake = Fake {
            ends: vec![Some("guest-reset"), Some("guest-panic")],
            finishes: vec![Finish::BootAgain(again.into()), Finish::Ready],
            started: Vec::new(),
        };
        let (r, said) = run(&mut fake);
        let started = r.unwrap().expect("a start of the finished VM");
        assert_eq!(started.pid, 101);
        assert!(!started.first_boot);
        assert_eq!(fake.started, [100, 101]);
        assert_eq!(
            said,
            [
                waiting(&vm(), false),
                ended_with("guest-reset"),
                again.into(),
                started_again("t", 100),
                ended_with("guest-panic")
            ]
        );
        for said in [waiting(&vm(), false), started_again("t", 100)] {
            assert!(
                said.ends_with("reims-ctl start t finishes the VM"),
                "{said}"
            );
        }
        assert_eq!(
            ended_with("guest-reset"),
            "its first boot ended with the guest's reset (guest-reset): finishing the VM"
        );
    }

    /// A first boot that ends otherwise than with the guest's reset or panic (a stop's power
    /// off, a signal, the window closed, the guest's shutdown) ends the wait, with no start, and
    /// says why and that `reims-ctl start` finishes the VM; QEMU that ended with no SHUTDOWN
    /// event is an error saying the same.
    #[test]
    fn a_first_boot_ended_by_the_host_ends_the_wait() {
        for (reason, why) in [
            (
                "host-qmp-quit",
                "QEMU was told to quit, as reims-ctl stop's power off tells it",
            ),
            ("host-signal", "QEMU ended on a signal"),
            ("host-ui", "its window was closed"),
            ("guest-shutdown", "its guest shut down"),
        ] {
            let mut fake = Fake {
                ends: vec![Some(reason)],
                finishes: Vec::new(),
                started: Vec::new(),
            };
            let (r, said) = run(&mut fake);
            assert!(r.unwrap().is_none(), "{reason}");
            assert_eq!(
                said,
                [
                    waiting(&vm(), false),
                    format!(
                        "its first boot ended before it finished ({why}): reims-ctl start t \
                         finishes it"
                    )
                ],
                "{reason}"
            );
            assert!(fake.started.is_empty());
        }
        let mut fake = Fake {
            ends: vec![None],
            finishes: Vec::new(),
            started: Vec::new(),
        };
        let (r, _) = run(&mut fake);
        let e = r.unwrap_err();
        assert!(
            e.starts_with("QEMU ended without shutting the VM down"),
            "{e}"
        );
        assert!(e.ends_with("reims-ctl start t finishes the VM"), "{e}");
    }

    /// Before a first boot runs its course the user reads to leave it alone until macOS's setup
    /// appears, and what cutting it off costs: only where the restore kept a clone of its disk does
    /// it start over.
    #[test]
    fn a_first_boot_says_to_leave_its_window_open() {
        let dir = crate::testenv::SocketDir::new("leave-open");
        let vm = Vm {
            dir: dir.0.clone(),
            ..vm()
        };
        let said = || waiting(&vm, false);
        let leave = "Leave the VM running, and its window open, until macOS's setup appears: ";
        let installed =
            format!("{leave}if it is cut off, macOS may have to be installed again. If");
        assert!(said().contains(&installed), "{}", said());
        std::fs::write(vm.dir.join(EACS_DISK), "").unwrap();
        let over = format!("{leave}it starts over if it is cut off. If");
        assert!(said().contains(&over), "{}", said());
    }

    /// A first boot is said to be slow where the VM's CPU is emulated, and nothing is said of
    /// emulation anywhere else: not on an arm64 host, nor where an accelerator of QEMU's own runs
    /// the VM. Each first boot said "where TCG emulates the VM's CPU" once, on every computer.
    #[test]
    fn a_first_boot_speaks_of_emulation_only_where_there_is_any() {
        use crate::host::{Arch, Os};
        let slow = |said: &str| said.contains("emulate") && said.contains("takes far longer");
        assert!(slow(&waiting(&vm(), true)));
        let fast = waiting(&vm(), false);
        assert!(
            !["TCG", "emulat", "longer"].iter().any(|w| fast.contains(w)),
            "{fast}"
        );
        for (os, arch, emulated) in [
            (Os::Mac, Arch::Aarch64, false),
            (Os::Linux, Arch::Aarch64, false),
            (Os::Linux, Arch::X86_64, true),
        ] {
            let host = Host { os, arch };
            let (headless, extras) = (true, &StartExtras::default());
            let qemu = Qemu {
                host,
                headless,
                extras,
            };
            assert_eq!(qemu.emulated(&vm()), emulated, "{host}");
        }
    }

    /// A first boot whose eraser crashed is started again, said and counted as one whose EACS
    /// failed (reims-restore's `eacs-tries`), and not as a reset before EACS began, which its disk
    /// looks like. After the last try the VM is not started, and the error says how to restore it.
    #[test]
    fn a_first_boot_whose_eraser_crashed_is_started_again() {
        use reims_restore::pipeline::{EACS_MAX_TRIES, EACS_TRIES};
        let dir = crate::testenv::SocketDir::new("crashed-first-boot");
        let vm = Vm {
            dir: dir.0.clone(),
            ..vm()
        };
        let run = |ends: Vec<Option<&'static str>>, finishes| {
            let mut fake = Fake {
                ends,
                finishes,
                started: Vec::new(),
            };
            let mut said = Vec::new();
            let r = wait_on(&vm, &mut fake, &mut |s| said.push(s.to_string()));
            (r.map_err(|e| format!("{e:#}")), said, fake.started.len())
        };
        let crash = Some(CRASHED);
        let (r, said, _) = run(
            vec![crash, crash, crash, Some("guest-reset")],
            [vec![Finish::FirstBootLeft; 3], vec![Finish::Ready]].concat(),
        );
        assert!(!r.unwrap().unwrap().first_boot);
        let again = |n: u32| {
            format!(
                "macOS did not finish setting up its disk, as happens by chance: starting it \
                 again (try {n} of {EACS_MAX_TRIES})"
            )
        };
        assert_eq!(
            said,
            [
                waiting(&vm, false),
                again(2),
                started_again("t", 100),
                again(3),
                started_again("t", 101),
                again(4),
                started_again("t", 102),
                ended_with("guest-reset"),
            ]
        );
        std::fs::write(dir.0.join(EACS_TRIES), format!("{}\n", EACS_MAX_TRIES - 1)).unwrap();
        let (r, _, started) = run(vec![crash], vec![Finish::FirstBootLeft]);
        let e = r.unwrap_err();
        assert!(e.contains("in 20 tries (the last crashed)"), "{e}");
        assert!(e.contains("then reims-ctl create t --ipsw"), "{e}");
        assert_eq!(started, 0);
    }

    /// A start waits on an emulated first boot that already runs where no other command does, and
    /// on no other VM: not one past its first boot, nor one whose CPU the host runs, nor one with
    /// no QEMU.
    #[test]
    fn a_start_waits_on_an_emulated_first_boot_that_nothing_waits_on() {
        use crate::host::{Arch, Os};
        use reims_restore::pipeline::{EACS_AUX, EACS_ISC};
        let dir = crate::testenv::SocketDir::new("unwaited");
        let vm = Vm {
            dir: dir.0.clone(),
            ..vm()
        };
        let on = |os, arch| Host { os, arch };
        let (linux, mac) = (on(Os::Linux, Arch::X86_64), on(Os::Mac, Arch::Aarch64));
        for f in [EACS_ISC, EACS_AUX] {
            std::fs::write(vm.dir.join(f), "").unwrap();
        }
        assert!(!unwaited(&vm, linux), "no QEMU runs");
        crate::testenv::one_client_qmp(&socket(&vm));
        assert!(unwaited(&vm, linux));
        assert!(!unwaited(&vm, mac));
        let waiter = qmp::Qmp::connect(&socket(&vm), Duration::from_secs(5)).unwrap();
        assert!(!unwaited(&vm, linux), "another command waits on it");
        drop(waiter);
        std::fs::remove_file(vm.dir.join(EACS_ISC)).unwrap();
        assert!(!unwaited(&vm, linux), "its first boot is finished");
    }

    /// The wait on an emulated first boot reads the guest's console from QEMU's buffer at every
    /// turn. Where the kernel says there that the eraser crashed, in two pieces or past a zero
    /// byte here, it powers QEMU off; another program's crash is none; and it gives QEMU's own reason where the guest
    /// resets, read while it waited for an answer, and where QEMU has no such buffer. [`Qemu`]
    /// waits so where the CPU is emulated.
    #[test]
    fn the_wait_on_an_emulated_first_boot_notices_its_erasers_crash() {
        use std::io::{BufRead, BufReader, Write};
        const QUIET: &str = "no core dump for (diskmanagementd) here\n";
        const CRASH: &str =
            "Progress app is loadingb\0&\r\nno core dump for 9 (mobile_obliterat)\n";
        // What each connection's QEMU answers to its reads of the console, in order.
        let consoles: [&[&str]; 5] = [
            &[
                QUIET,
                "made no core dump for pid 7 (mobile",
                "_obliterator)\n",
            ],
            &[QUIET, CRASH],
            &[QUIET, "RESET"],
            &["ERROR"],
            &[CRASH],
        ];
        let dir = crate::testenv::SocketDir::new("eraser-crash");
        let mut vm = vm();
        vm.dir = dir.0.clone();
        // On Windows outside the VM's directory.
        let sock = socket(&vm);
        std::fs::create_dir_all(sock.parent().unwrap()).unwrap();
        let _ = std::fs::remove_file(&sock);
        let listener = crate::os::UnixListener::bind(&sock).unwrap();
        let (told, quits) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let reset = "{\"event\": \"SHUTDOWN\", \"data\": {\"reason\": \"guest-reset\"}}\n";
            for (mut conn, texts) in listener.incoming().map_while(Result::ok).zip(consoles) {
                let mut texts = texts.iter();
                let _ = conn.write_all(b"{\"QMP\": {}}\n");
                let lines = BufReader::new(conn.try_clone().unwrap()).lines();
                for line in lines.map_while(Result::ok) {
                    let asked: serde_json::Value = serde_json::from_str(&line).unwrap();
                    let mut answer = json!({ "return": {}, "id": asked["id"] });
                    if asked["execute"] == "ringbuf-read" {
                        assert_eq!(asked["arguments"]["device"], CONSOLE);
                        match texts.next() {
                            Some(&"RESET") => {
                                let _ = conn.write_all(reset.as_bytes());
                            }
                            Some(&"ERROR") => {
                                answer = json!({ "error": { "desc": "no" }, "id": asked["id"] });
                            }
                            // As QEMU answers: whole in base64, else up to a zero byte.
                            text => {
                                let text = text.copied().unwrap_or_default();
                                answer["return"] = match asked["arguments"]["format"].as_str() {
                                    Some("base64") => json!(BASE64_STANDARD.encode(text)),
                                    _ => json!(text.split('\0').next()),
                                };
                            }
                        }
                    }
                    told.send(asked["execute"] == "quit").unwrap();
                    let _ = conn.write_all(format!("{answer}\n").as_bytes());
                    if answer.get("error").is_some() {
                        let _ = conn.write_all(reset.as_bytes());
                    }
                }
            }
        });
        let end = || {
            let mut q = qmp::Qmp::connect(&sock, Duration::from_secs(5)).unwrap();
            let end = end_or_crash(&mut q, Duration::from_millis(1)).unwrap();
            drop(q);
            (end, quits.try_iter().any(|quit| quit))
        };
        assert_eq!(end(), (Some(CRASHED.into()), true));
        assert_eq!(end(), (Some(CRASHED.into()), true), "past a zero byte");
        assert_eq!(end(), (Some("guest-reset".into()), false));
        assert_eq!(end(), (Some("guest-reset".into()), false));
        // On a thread: one that waits for QEMU's reason alone waits for good.
        let (ended, end) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let host = Host {
                os: crate::host::Os::Linux,
                arch: crate::host::Arch::X86_64,
            };
            let extras = &StartExtras::default();
            let mut qemu = Qemu {
                host,
                headless: true,
                extras,
            };
            ended.send(qemu.end(&vm).unwrap())
        });
        let end = end.recv_timeout(Duration::from_secs(60));
        assert_eq!(end, Ok(Some(CRASHED.into())));
        let _ = std::fs::remove_file(&sock);
    }

    /// The wait on an emulated first boot hears QEMU's reason the moment QEMU gives it, not at its
    /// next look at the console: QEMU ends soon after, and on Windows the reason is lost with a
    /// connection that nobody read.
    #[test]
    fn the_wait_on_an_emulated_first_boot_hears_qemus_reason_between_two_looks() {
        use std::io::{BufRead, BufReader, Write};
        const EVERY: Duration = Duration::from_secs(40);
        let dir = crate::testenv::SocketDir::new("reason-between");
        let sock = dir.0.join("qmp.sock");
        let listener = crate::os::UnixListener::bind(&sock).unwrap();
        std::thread::spawn(move || {
            let mut conn = listener.incoming().next().unwrap().unwrap();
            conn.write_all(b"{\"QMP\": {}}\n").unwrap();
            let mut asked = String::new();
            let mut lines = BufReader::new(conn.try_clone().unwrap());
            lines.read_line(&mut asked).unwrap();
            let asked: serde_json::Value = serde_json::from_str(&asked).unwrap();
            let answer = json!({ "return": {}, "id": asked["id"] });
            conn.write_all(format!("{answer}\n").as_bytes()).unwrap();
            // The client waits now; then QEMU resets and is gone a second later.
            std::thread::sleep(Duration::from_millis(200));
            let reset = b"{\"event\": \"SHUTDOWN\", \"data\": {\"reason\": \"guest-reset\"}}\n";
            conn.write_all(reset).unwrap();
            std::thread::sleep(Duration::from_secs(1));
        });
        let mut q = qmp::Qmp::connect(&sock, Duration::from_secs(5)).unwrap();
        let since = Instant::now();
        let end = end_or_crash(&mut q, EVERY).unwrap();
        assert_eq!(end.as_deref(), Some("guest-reset"));
        assert!(since.elapsed() < EVERY, "it came at the next look");
    }

    /// Boots that reset before EACS began are started again up to [`EARLY_MAX`] in a row, each
    /// saying so; the last is not started, and the wait ends with an error that says what to do.
    /// A boot that got further starts the count again.
    #[test]
    fn early_resets_stop_after_three_in_a_row() {
        let mut fake = Fake {
            ends: vec![Some("guest-reset"); 5],
            finishes: vec![
                Finish::FirstBootLeft,
                Finish::BootAgain("again".into()),
                Finish::FirstBootLeft,
                Finish::FirstBootLeft,
                Finish::FirstBootLeft,
            ],
            started: Vec::new(),
        };
        let (r, said) = run(&mut fake);
        let e = r.unwrap_err();
        assert!(
            e.starts_with(
                "macOS reset t 3 times in a row before it began making its Data volume, so t was \
                 not started again. "
            ),
            "{e}"
        );
        assert!(e.contains("reims-ctl start t tries again"), "{e}");
        assert_eq!(fake.started.len(), 4);
        let early: Vec<&String> = said
            .iter()
            .filter(|s| s.starts_with("it reset before"))
            .collect();
        assert_eq!(early.len(), 3, "{said:?}");
        assert!(early[0].contains("(1 of 3 such resets in a row)"));
        assert!(early[2].contains("(2 of 3 such resets in a row)"));
    }

    /// A first boot that macOS's kernel ended with a panic is said to be one, with the panic's own
    /// words out of the serial log, at each start again and as the wait gives up.
    #[test]
    fn a_first_boot_that_macos_stopped_with_an_error_says_so() {
        let dir = crate::testenv::SocketDir::new("panicked-first-boot");
        let vm = Vm {
            dir: dir.0.clone(),
            ..vm()
        };
        std::fs::create_dir_all(vm.logs_dir()).unwrap();
        assert_eq!(panic(&vm), None);
        std::fs::write(
            vm.serial_log(),
            b"Darwin Kernel Version 26\nno panic here\n",
        )
        .unwrap();
        assert_eq!(panic(&vm), None);
        let console = b"Darwin Kernel\npanic(cpu 1 caller 0xfffffe0008a1b2c4): zone \xff bound \
                        @zalloc.c:12\0\r\nDebugger message: panic\npanic(cpu 0 caller 0x1): two\n";
        std::fs::write(vm.serial_log(), console).unwrap();
        let said = "zone \u{fffd} bound @zalloc.c:12";
        assert_eq!(panic(&vm).as_deref(), Some(said));
        let mut fake = Fake {
            ends: vec![Some("guest-reset"); 3],
            finishes: vec![Finish::FirstBootLeft; 3],
            started: Vec::new(),
        };
        let (r, told) = run_vm(&vm, &mut fake);
        let e = r.unwrap_err();
        assert!(
            e.starts_with(&format!(
                "macOS stopped with an error, \"{said}\", and reset t 3 times in a row"
            )),
            "{e}"
        );
        assert!(e.contains("serial.log has what macOS said last"), "{e}");
        assert!(e.contains("reims-ctl report t zips"), "{e}");
        let again: Vec<&String> = (told.iter())
            .filter(|s| s.starts_with(&format!("macOS stopped with an error, \"{said}\", before")))
            .collect();
        assert_eq!(again.len(), 2, "{told:?}");
        let long = format!("panic(cpu 0 caller 0x1): {}\n", "é".repeat(PANIC_LEN + 1));
        std::fs::write(vm.serial_log(), long).unwrap();
        assert_eq!(panic(&vm), Some(format!("{}...", "é".repeat(PANIC_LEN))));
    }
}
