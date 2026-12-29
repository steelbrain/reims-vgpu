//! What runs a VM's CPU, and all that follows from it. The host's accelerator does
//! ([`Profile::accel`]), but for an arm64 VM on an x86-64 host. No other file asks whether that is
//! TCG: each asks here for what it needs to know, the arguments for QEMU ([`args`]), whether the CPU
//! is emulated ([`emulated`]), the memory it takes beside the guest's ([`beside_ram_mib`]), whether
//! such a VM can be suspended ([`suspends`]).
//!
//! KVM, HVF and WHPX run a guest on the host's own CPU, so they run no arm64 guest on an x86-64
//! host, whatever QEMU lists. There a VM's CPU is emulated by TCG, which is several times slower.
//! A QEMU that `REIMS_CTL_QEMU` names can have an accelerator made for this pair, which QEMU itself
//! has not. So on the hosts of [`OWN_ON`] a start asks the QEMU it is about to run what accelerators
//! it lists (`-accel help`). A name that is none of QEMU's own ([`QEMUS`]) counts once it has
//! worked: QEMU, given no machine and that accelerator, answers and ends well ([`tried`]). The VM
//! then runs with it alone, with TCG nowhere behind it, so what is said of the VM, and the sound
//! devices it gets, are of what runs it.
//!
//! Every other VM asks nothing. Where QEMU lists no such name, does not answer in time, or can't
//! run with it, the VM runs on TCG, as if nothing had been asked.

use crate::ask;
use crate::host::{Arch, Host, Os, Profile};
use crate::vm::Vm;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::time::{Duration, SystemTime};

/// QEMU's accelerators, none of which runs an arm64 guest on an x86-64 host but TCG, which
/// emulates it.
const QEMUS: [&str; 9] = [
    "hvf", "kvm", "mshv", "nitro", "nvmm", "qtest", "tcg", "whpx", "xen",
];

/// The hosts where an accelerator of the QEMU's own may run an arm64 VM in TCG's place. None has run
/// a guest on Windows yet, so there QEMU isn't asked, whatever it lists: a row here lets a host in.
const OWN_ON: [(Os, Arch); 1] = [(Os::Linux, Arch::X86_64)];

/// What QEMU keeps of the code TCG translates for a VM, at most (its default `tb-size`).
const TRANSLATED_MIB: u64 = 1024;

/// How long QEMU has for each of its answers. Past it the VM runs on TCG.
const LIMIT: Duration = Duration::from_secs(5);

/// What [`tried`] sends QEMU: which accelerator it runs with, then to end.
const QUESTIONS: &str = "{\"execute\": \"qmp_capabilities\"}\n\
                         {\"execute\": \"query-accelerators\"}\n\
                         {\"execute\": \"quit\"}\n";

/// What a QEMU has for arm64 VMs beside its emulation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Found {
    /// The accelerator that runs the VM; None where TCG does.
    pub name: Option<String>,
    /// Those it lists and can't run with on this host, each with what it said.
    pub refused: Vec<(String, String)>,
}

/// The answers this process has, by QEMU's binary and its modification time, which an update
/// changes.
static FOUND: Mutex<Option<HashMap<Binary, Found>>> = Mutex::new(None);
type Binary = (PathBuf, Option<SystemTime>);

fn binary(qemu: &Path) -> Binary {
    let built = std::fs::metadata(qemu).and_then(|m| m.modified()).ok();
    (qemu.to_path_buf(), built)
}

fn kept(qemu: &Path) -> Option<Found> {
    let found = FOUND.lock().unwrap_or_else(|e| e.into_inner());
    found.as_ref()?.get(&binary(qemu)).cloned()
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
/// accelerator `engine` of QEMU's own or by none. An arm64 guest runs with the GIC in the kernel on
/// HVF, and on TCG a thread for each vCPU; these are the options Ambrosia's boot check runs it with
/// (firmware/ambrosia/check-boot.sh).
///
/// The CPU is the machine's own but under TCG: under HVF and KVM the host's, which signs pointers
/// itself, and an accelerator of QEMU's own brings the one it runs the guest on. An x86-64 host has
/// no pointer authentication, and working out each signature takes a tenth of the vCPUs' time, so
/// under TCG the VM's CPU signs with nothing: the guest runs as it does on an arm64 host, and a
/// forged pointer is not caught. On an arm64 host pointers are signed whatever runs the VM.
pub fn args<'a>(profile: Profile, host: Host, engine: Option<&'a str>) -> Vec<&'a str> {
    if let Some(engine) = engine {
        return vec!["-accel", engine];
    }
    match (profile, profile.accel(host)) {
        (Profile::VmappleArm64, "hvf") => vec!["-accel", "hvf,kernel-irqchip=on"],
        (Profile::VmappleArm64, "tcg") => {
            vec!["-accel", "tcg,thread=multi", "-cpu", "max,pauth-null=on"]
        }
        (_, accel) => vec!["-accel", accel],
    }
}

/// The memory that what runs a VM of `profile` on `host` takes beside the guest's, at most, in MiB:
/// what TCG translates.
pub fn beside_ram_mib(profile: Profile, host: Host) -> u64 {
    if foreign(profile, host) {
        TRANSLATED_MIB
    } else {
        0
    }
}

/// Whether what runs the CPU of a VM of `profile` on `host` can save it: KVM an x86-64 VM's, and TCG
/// an arm64 one's.
pub fn suspends(profile: Profile, host: Host) -> bool {
    match profile {
        Profile::Q35X86_64 => profile.accel(host) == "kvm",
        Profile::VmappleArm64 => foreign(profile, host),
    }
}

/// What `qemu` has for a VM of `profile` on `host`, asked once by a process.
pub fn found(profile: Profile, host: Host, qemu: &Path) -> Found {
    if !asks(profile, host) {
        return Found::default();
    }
    if let Some(found) = kept(qemu) {
        return found;
    }
    let found = ask(qemu);
    let mut all = FOUND.lock().unwrap_or_else(|e| e.into_inner());
    all.get_or_insert_default()
        .insert(binary(qemu), found.clone());
    found
}

/// [`found`] of the QEMU a start of such a VM would run now.
pub fn installed(profile: Profile, host: Host) -> Found {
    match crate::install::qemu_binary(profile) {
        Ok(qemu) if asks(profile, host) => found(profile, host, &qemu),
        _ => Found::default(),
    }
}

/// The accelerator [`installed`] found, where this process has asked by now, for what is drawn
/// often and must not wait.
pub fn known(profile: Profile, host: Host) -> Option<String> {
    if !asks(profile, host) {
        return None;
    }
    kept(&crate::install::qemu_binary(profile).ok()?)?.name
}

/// The accelerator that runs `vm`, by its own command line where it runs, as another QEMU may be
/// installed since; else [`known`].
pub fn of(vm: &Vm, host: Host) -> Option<String> {
    let profile = vm.config.profile;
    if !asks(profile, host) {
        return None;
    }
    match crate::runtime::pid(vm).and_then(crate::os::cmdline) {
        Some(line) => own(&accel_in(&line)?),
        None => known(profile, host),
    }
}

/// Whether a VM of `profile` on `host`, run by the accelerator `engine` of QEMU's own or by none,
/// has its CPU emulated.
pub fn emulated(profile: Profile, host: Host, engine: Option<&str>) -> bool {
    engine.is_none() && foreign(profile, host)
}

/// What a start, and doctor, say where QEMU lists an accelerator it can't run with here.
pub fn refused_note(found: &Found) -> Option<String> {
    let (name, said) = found.refused.first().filter(|_| found.name.is_none())?;
    Some(format!(
        "this QEMU lists the accelerator {name}, which doesn't start here ({said}), so arm64 VMs \
         run on TCG, QEMU's emulation, which is slower"
    ))
}

/// What a report says of what runs `vm`, where the host's own CPU doesn't: which does now, and what
/// became of the accelerators of its own that the installed QEMU lists.
pub fn report(vm: &Vm, host: Host) -> Option<String> {
    let profile = vm.config.profile;
    if !foreign(profile, host) {
        return None;
    }
    let found = installed(profile, host);
    let name = of(vm, host);
    let mut said = format!("runs on {}\n", name.as_deref().unwrap_or("tcg"));
    for (name, why) in &found.refused {
        said += &format!("{name}, which QEMU lists, does not start: {why}\n");
    }
    Some(said)
}

/// `name`, where it can be an accelerator that is none of QEMU's own.
fn own(name: &str) -> Option<String> {
    let word = |b: u8| b.is_ascii_alphanumeric() || b == b'-' || b == b'_';
    let is_name = !name.is_empty() && name.bytes().all(word);
    (is_name && !QEMUS.contains(&name)).then(|| name.to_string())
}

/// The accelerator a QEMU's command `line` names first, without its options. Its arguments are
/// apart by NULs, or on Windows by spaces.
fn accel_in(line: &[u8]) -> Option<String> {
    let line = String::from_utf8_lossy(line).replace('\0', " ");
    let (_, value) = line.split_once(" -accel ")?;
    let name = value.split([',', ' ']).next()?;
    Some(name.to_string())
}

fn ask(qemu: &Path) -> Found {
    let mut found = Found::default();
    let mut help = Command::new(qemu);
    help.args(["-accel", "help"]);
    let Ok(listed) = ask::ask_within(&mut help, LIMIT) else {
        return found;
    };
    let listed = String::from_utf8_lossy(&listed.stdout).into_owned();
    for name in listed.lines().filter_map(|l| own(l.trim())) {
        match tried(qemu, &name) {
            Ok(()) => {
                found.name = Some(name);
                break;
            }
            Err(said) => found.refused.push((name, said)),
        }
    }
    found
}

/// Whether `qemu` runs with its accelerator `name` on this host, or why not in a line. It is given
/// no machine, so it starts nothing.
fn tried(qemu: &Path, name: &str) -> Result<(), String> {
    let mut run = Command::new(qemu);
    run.args(["-machine", "none", "-nodefaults", "-display", "none"]);
    run.args(["-qmp", "stdio", "-accel", name]);
    let out = ask::ask_telling(&mut run, QUESTIONS, LIMIT).map_err(|e| e.to_string())?;
    if !out.status.success() {
        let said = why(&String::from_utf8_lossy(&out.stderr), name);
        return Err(said.unwrap_or_else(|| format!("it ended with {}", out.status)));
    }
    // A QEMU before query-accelerators answers it with an error, and has run with the one it was
    // given, as it ends at its start on one it can't have.
    let answers = String::from_utf8_lossy(&out.stdout);
    let runs = answers.lines().find_map(|l| {
        let answer: serde_json::Value = serde_json::from_str(l).ok()?;
        Some(answer["return"]["enabled"].as_str()?.to_string())
    });
    match runs {
        Some(other) if other != name => Err(format!("QEMU ran with {other} in its place")),
        _ => Ok(()),
    }
}

/// Why QEMU did not start with the accelerator `name`, from what it `said` on its standard error:
/// its last line. That line says only that the accelerator failed where the accelerator itself said
/// why on the line before (QEMU's system/vl.c), which then comes first. Both without the program
/// and the option that QEMU puts before them.
fn why(said: &str, name: &str) -> Option<String> {
    let option = format!(": -accel {name}: ");
    let mut lines = (said.lines().rev().map(str::trim))
        .filter(|l| !l.is_empty())
        .map(|l| l.split_once(&option).map_or(l, |(_, words)| words));
    let last = lines.next()?;
    let reason = lines
        .next()
        .filter(|_| last.starts_with("failed to initialize "));
    Some(reason.map_or_else(|| last.to_string(), |r| format!("{r}; {last}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testenv::{Env, program};

    const LINUX: Host = Host {
        os: Os::Linux,
        arch: Arch::X86_64,
    };

    /// A stand-in QEMU in `env`'s directory `at` that lists `names`, notes each question in `asked`, and answers a
    /// trial with the shell commands `trial`, which have the accelerator's name in `$a`.
    fn stand_in(env: &Env, at: &str, names: &str, trial: &str) -> PathBuf {
        let dir = env.root.join(at);
        std::fs::create_dir_all(&dir).unwrap();
        let script = format!(
            "#!/bin/sh\n\
             echo \"$*\" >> {asked}\n\
             [ \"$2\" = help ] && {{ printf 'Accelerators supported in QEMU binary:\\n{names}'; exit; }}\n\
             for a; do :; done\n\
             {trial}\n",
            asked = crate::testenv::sh(&dir.join("asked")),
        );
        program(&dir.join("qemu-system-aarch64"), &script)
    }

    /// How often the stand-in at `at` was asked.
    fn asked(env: &Env, at: &str) -> usize {
        let asked = std::fs::read_to_string(env.root.join(at).join("asked")).unwrap_or_default();
        asked.lines().count()
    }

    const RUNS: &str = "read -r l; read -r l; read -r l\n\
                        echo '{\"QMP\": {}}'; echo '{\"return\": {}}'\n\
                        echo '{\"return\": {\"enabled\": \"'$a'\", \"present\": []}}'\n\
                        echo '{\"return\": {}}'";

    fn arm64(env: &Env, at: &str, names: &str, trial: &str) -> Found {
        let qemu = stand_in(env, at, names, trial);
        found(Profile::VmappleArm64, LINUX, &qemu)
    }

    /// Every x86-64 host runs an arm64 VM on TCG, and only those of [`OWN_ON`] ask QEMU for another:
    /// on Windows one that QEMU lists is not even tried.
    #[test]
    fn only_a_host_that_was_let_in_asks() {
        let env = Env::new("engine-hosts");
        let qemu = stand_in(&env, "q", "swift\\n", RUNS);
        let windows = Host {
            os: Os::Windows,
            ..LINUX
        };
        let arm = Profile::VmappleArm64;
        assert_eq!(found(arm, windows, &qemu), Found::default());
        assert_eq!(asked(&env, "q"), 0);
        assert_eq!(found(arm, LINUX, &qemu).name.as_deref(), Some("swift"));
        for host in [LINUX, windows] {
            assert!(foreign(arm, host) && emulated(arm, host, None) && suspends(arm, host));
            assert_eq!(beside_ram_mib(arm, host), TRANSLATED_MIB);
        }
    }

    /// What QEMU is told to run a VM's CPU with, on each host.
    #[test]
    fn each_host_has_its_accelerator_and_cpu() {
        let on = |os, arch| Host { os, arch };
        let (arm, x86) = (Profile::VmappleArm64, Profile::Q35X86_64);
        let tcg = ["-accel", "tcg,thread=multi", "-cpu", "max,pauth-null=on"];
        let windows = on(Os::Windows, Arch::X86_64);
        for host in [LINUX, windows] {
            assert_eq!(args(arm, host, None), tcg);
            assert_eq!(args(arm, host, Some("swift")), ["-accel", "swift"]);
        }
        let mac = args(arm, on(Os::Mac, Arch::Aarch64), None);
        assert_eq!(mac, ["-accel", "hvf,kernel-irqchip=on"]);
        let arm_linux = args(arm, on(Os::Linux, Arch::Aarch64), None);
        assert_eq!(arm_linux, ["-accel", "kvm"]);
        // Pointer authentication is the host's on every arm64 host.
        for os in [Os::Mac, Os::Linux, Os::Windows, Os::Other] {
            assert!(
                !args(arm, on(os, Arch::Aarch64), None).contains(&"-cpu"),
                "{os:?}"
            );
        }
        assert_eq!(args(x86, LINUX, None), ["-accel", "kvm"]);
        assert_eq!(args(x86, windows, None), ["-accel", "whpx"]);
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
            let code = text.split("\nmod tests {").next().unwrap_or_default();
            let of = code.lines().filter(|l| l.contains("\"tcg\""));
            let f = f.strip_prefix(&src).unwrap().display().to_string();
            names.extend(of.map(|l| format!("{f}: {}", l.trim())));
        }
        names.retain(|n| !n.starts_with("engine.rs: "));
        assert_eq!(names, ["host.rs: (Profile::VmappleArm64, ..) => \"tcg\","]);
    }

    /// None of QEMU's own accelerators runs an arm64 VM on an x86-64 host, KVM neither, so none of
    /// them is tried there.
    #[test]
    fn qemus_own_accelerators_never_count() {
        let env = Env::new("engine-own");
        for (at, names) in [
            ("tcg", "tcg\\n"),
            ("three", "tcg\\nkvm\\nxen\\n"),
            ("kvm", "kvm\\n"),
            ("none", ""),
        ] {
            assert_eq!(arm64(&env, at, names, RUNS), Found::default(), "{at}");
            assert_eq!(asked(&env, at), 1, "{at}");
        }
    }

    /// An accelerator QEMU itself has not runs the VM once QEMU ran with it, and one it can't run
    /// with leaves the VM on TCG, with QEMU's words. Each QEMU is asked once.
    #[test]
    fn an_accelerator_counts_once_it_ran() {
        let env = Env::new("engine-runs");
        let qemu = stand_in(&env, "runs", "tcg\\nswift\\n", RUNS);
        for _ in 0..2 {
            let found = found(Profile::VmappleArm64, LINUX, &qemu);
            assert_eq!(found.name.as_deref(), Some("swift"));
            assert_eq!(refused_note(&found), None);
        }
        assert_eq!(asked(&env, "runs"), 2);

        let fails = "echo start >&2; echo \"qemu: no /dev/kvm\" >&2; exit 1";
        let found = arm64(&env, "refused", "swift\\ntcg\\n", fails);
        assert_eq!(found.name, None);
        assert_eq!(
            found.refused,
            [("swift".to_string(), "qemu: no /dev/kvm".to_string())]
        );
        let note = refused_note(&found).unwrap();
        assert!(
            note.contains("swift") && note.contains("no /dev/kvm"),
            "{note}"
        );

        // QEMU that runs with TCG in its place.
        let found = arm64(&env, "other", "swift\\n", &RUNS.replace("$a", "tcg"));
        assert_eq!(found.name, None);
        assert_eq!(found.refused[0].1, "QEMU ran with tcg in its place");

        // One without query-accelerators.
        let older = "read -r l; echo '{\"error\": {\"class\": \"CommandNotFound\"}}'";
        let found = arm64(&env, "older", "swift\\n", older);
        assert_eq!(found.name.as_deref(), Some("swift"));

        // The first that runs.
        let second = format!("[ $a = kite ] && exit 1\n{RUNS}");
        let found = arm64(&env, "two", "kite\\nswift\\n", &second);
        assert_eq!(found.name.as_deref(), Some("swift"));
        assert_eq!(found.refused.len(), 1);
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
        let on = |qemu: &Path| found(Profile::VmappleArm64, LINUX, qemu);
        assert_eq!(on(&none), Found::default());
        let broken = program(&env.root.join("broken"), "#!/bin/sh\nexit 1\n");
        assert_eq!(on(&broken), Found::default());
    }

    /// Only an arm64 VM on an x86-64 host asks: any other starts as it did.
    #[test]
    fn no_other_vm_asks() {
        let env = Env::new("engine-others");
        let qemu = stand_in(&env, "q", "swift\\n", RUNS);
        let on = |os, arch| Host { os, arch };
        for (profile, host) in [
            (Profile::Q35X86_64, LINUX),
            (Profile::Q35X86_64, on(Os::Windows, Arch::X86_64)),
            (Profile::VmappleArm64, on(Os::Linux, Arch::Aarch64)),
            (Profile::VmappleArm64, on(Os::Mac, Arch::Aarch64)),
        ] {
            assert_eq!(found(profile, host, &qemu), Found::default());
            assert!(!emulated(profile, host, None));
        }
        assert_eq!(asked(&env, "q"), 0);
    }

    /// What is said of a VM names its accelerator once QEMU was asked, and waits for no answer.
    #[test]
    fn a_vms_kind_names_its_accelerator() {
        let env = Env::new("engine-kind");
        let qemu = stand_in(&env, "q", "swift\\ntcg\\n", RUNS);
        env.set("REIMS_CTL_QEMU", &qemu);
        let vm = crate::qemu::tests::arm64_vm();
        let of = |what: &str| {
            let said = crate::cli::describe(&vm, LINUX, None);
            said.into_iter().find(|(k, _)| k == what).unwrap().1
        };
        assert!(of("kind").contains("emulated by TCG"), "{}", of("kind"));
        assert_eq!(asked(&env, "q"), 0);
        let found = installed(vm.config.profile, LINUX);
        assert_eq!(found.name.as_deref(), Some("swift"));
        assert!(of("kind").contains("Ambrosia, swift)"), "{}", of("kind"));
        assert!(!of("audio").contains("arm64"), "{}", of("audio"));
        assert_eq!(report(&vm, LINUX).unwrap(), "runs on swift\n");
        assert_eq!(asked(&env, "q"), 2);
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
        assert_eq!(of(b"/q/qemu\0-m\x004G\0"), None);
        for no in ["", "a b", "a,b", "a=b"] {
            assert_eq!(own(no), None, "{no}");
        }
    }
}
