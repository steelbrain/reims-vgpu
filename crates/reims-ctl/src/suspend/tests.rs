use super::*;
use crate::testenv::{Env, SocketDir};
use serde_json::Value;
use std::io::{BufRead, BufReader, Write};
use std::sync::{Arc, Mutex};

/// A VM of its own directory with a disk, an OpenCore image and its firmware's files.
fn vm(env: &Env) -> Vm {
    let dir = env.root.join("vms").join("t");
    std::fs::create_dir_all(&dir).unwrap();
    let mut c = crate::vm::tests::x86_64_config();
    c.disk = "disk.img".into();
    c.disk_format = crate::vm::ImageFormat::Raw;
    let q = c.q35.as_mut().unwrap();
    q.installer = None;
    q.firmware_code = "OVMF_CODE.fd".into();
    q.firmware_vars = "OVMF_VARS.fd".into();
    q.opencore = "opencore.qcow2".into();
    for file in ["disk.img", "OVMF_CODE.fd", "OVMF_VARS.fd", "opencore.qcow2"] {
        std::fs::write(dir.join(file), file).unwrap();
    }
    let vm = Vm { dir, config: c };
    vm.save().unwrap();
    vm
}

/// No Ctrl-C.
static GO: AtomicBool = AtomicBool::new(false);

/// Leaves `vm` suspended, its state whole, on no file of its own.
pub(crate) fn leave_suspended(vm: &Vm) {
    let dir = vm.dir.join(DIR);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(vm.dir.join("disk.img"), "").unwrap();
    let mut state = std::fs::File::create(dir.join(STATE)).unwrap();
    packed::pack(&mut std::io::empty(), &mut state, &AtomicU64::new(0), &GO).unwrap();
    let record = Record {
        state_bytes: state.metadata().unwrap().len(),
        ..record(vm)
    };
    std::fs::write(dir.join(RECORD), toml::to_string(&record).unwrap()).unwrap();
}

/// Leaves `vm` suspended on its own files as they are, its state `memory` alone, with a QEMU kept.
pub(crate) fn leave_with(vm: &Vm, memory: &str) {
    let (dir, bin) = (vm.dir.join(DIR), vm.dir.join(QEMU).join("build/bin"));
    for d in [&dir, &bin] {
        std::fs::create_dir_all(d).unwrap();
    }
    std::fs::write(bin.join("qemu"), "a QEMU").unwrap();
    let mut state = std::fs::File::create(dir.join(STATE)).unwrap();
    packed::pack(&mut memory.as_bytes(), &mut state, &AtomicU64::new(0), &GO).unwrap();
    let files = vm.files();
    for f in files.iter().filter(|f| !f.exists()) {
        std::fs::write(f, "").unwrap();
    }
    let record = Record {
        program: bin.join("qemu"),
        state_bytes: state.metadata().unwrap().len(),
        files: files.iter().map(|f| Stamp::of(f).unwrap()).collect(),
        ..record(vm)
    };
    write_record(&dir.join(RECORD), &record).unwrap();
}

/// [`leave_with`], on a QEMU, a copy of `sh`, that ran with `args`, which a script beside it, holding
/// `script`, started.
#[cfg(target_os = "linux")]
pub(crate) fn leave_started_by(vm: &Vm, script: &str, args: &[String]) {
    leave_with(vm, "open");
    let bin = vm.dir.join(QEMU).join("build/bin");
    let mut r = read(vm).unwrap();
    r.program = sh_as_qemu(&bin);
    let script = format!("#!/bin/sh\n{script}\n");
    r.script = Some(crate::testenv::program(&bin.join("start"), &script));
    r.args = args.to_vec();
    write_record(&vm.dir.join(DIR).join(RECORD), &r).unwrap();
}

/// A copy of `sh` as `bin`'s QEMU, in the place of what is there, by its real path. A child makes it
/// ([`crate::testenv::program`]).
#[cfg(target_os = "linux")]
pub(crate) fn sh_as_qemu(bin: &Path) -> PathBuf {
    let qemu = std::fs::canonicalize(bin).unwrap().join("qemu");
    let mut install = std::process::Command::new("install");
    install.args(["-m", "755", "/bin/sh"]).arg(&qemu);
    assert!(install.status().unwrap().success());
    qemu
}

/// The script that process `pid` notes started it.
#[cfg(target_os = "linux")]
pub(crate) fn noted_script(pid: i32) -> Option<String> {
    let (exe, _) = running_command(pid).unwrap();
    script_of(pid, &exe).map(|s| s.into_string().unwrap())
}

/// What the state of the suspended `vm` holds, whole as its start finds it, which uses it up.
pub(crate) fn use_up(vm: &Vm) -> Result<String> {
    let saved = open(vm)?;
    let mut memory = Vec::new();
    let state = std::fs::File::open(saved.dir.join(STATE))?;
    packed::unpack(&state, &mut memory, &GO)?;
    drop(state);
    std::fs::remove_dir_all(saved.dir)?;
    Ok(String::from_utf8(memory)?)
}

/// Leaves `vm` with a suspend that was cut off as it wrote its state: the directory of that.
pub(crate) fn leave_part(vm: &Vm) -> PathBuf {
    let part = vm.dir.join(PART);
    std::fs::create_dir_all(&part).unwrap();
    std::fs::write(part.join(STATE), "").unwrap();
    part
}

/// A suspend of `vm` under way, until what it returns drops.
pub(crate) fn under_way_on(vm: &Vm) -> impl Sized {
    Lock::new(vm).unwrap()
}

fn record(vm: &Vm) -> Record {
    Record {
        version: RECORD_ONE_STREAM,
        suspended: "2026-12-22 03:00:00".into(),
        program: vm.dir.join("disk.img"),
        script: None,
        args: ["-cpu", "Skylake,+invtsc", "-nographic"]
            .map(String::from)
            .to_vec(),
        tsc_frequency: 3_800_000_000,
        headless: true,
        state_bytes: 0,
        channel_bytes: Vec::new(),
        changing: false,
        files: Vec::new(),
    }
}

/// What the guest of a [`Fake`] holds.
const MEMORY: &str = "the guest's memory";

/// QEMU's QMP at a socket, each command answered by `answer`, in place of `{}` where it gives
/// one; an `Err` is QMP's error. The commands' names, in order. A migration it does not refuse has
/// it write [`MEMORY`] to the socket it names, and [`memory_of`] each channel it was set to use, or
/// read all that comes from there.
struct Fake {
    dir: SocketDir,
    said: Arc<Mutex<Vec<String>>>,
    loads: Arc<Mutex<Option<Loading>>>,
}

/// A load of a [`Fake`]: what came over each of its streams, once all ended.
type Loading = JoinHandle<Vec<Vec<u8>>>;

/// What a [`Fake`] gives over its stream `index`: [`MEMORY`] over its first.
fn memory_of(index: usize) -> String {
    match index {
        0 => MEMORY.to_string(),
        channel => format!("what channel {channel} has of it"),
    }
}

/// The answer to a `cont` at which the fake lets the guest run and ends, as a QEMU that crashes.
const ENDS_RUNNING: &str = "ends";

/// The answer to a command at which the fake answers nothing until its load has ended, and then that
/// it failed, as a QEMU that waits for its channels.
const WAITS: &str = "waits";

impl Fake {
    fn new(
        tag: &str,
        answer: impl FnMut(&str, &Value) -> Option<Result<Value, String>> + Send + 'static,
    ) -> Fake {
        Fake::reading(tag, Duration::ZERO, answer)
    }

    /// [`Fake::new`], which waits for `pace` after each 4 KiB it reads of a load.
    fn reading(
        tag: &str,
        pace: Duration,
        mut answer: impl FnMut(&str, &Value) -> Option<Result<Value, String>> + Send + 'static,
    ) -> Fake {
        let dir = SocketDir::new(tag);
        let said = Arc::new(Mutex::new(Vec::new()));
        let listener = crate::os::UnixListener::bind(dir.0.join("qmp.sock")).unwrap();
        let log = Arc::clone(&said);
        let loads = Arc::new(Mutex::new(None::<Loading>));
        let loading = Arc::clone(&loads);
        let read = move |mut from: crate::os::UnixStream| {
            let (mut read, mut some) = (Vec::new(), [0; 4096]);
            while let Ok(n @ 1..) = std::io::Read::read(&mut from, &mut some) {
                read.extend(&some[..n]);
                std::thread::sleep(pace);
            }
            read
        };
        std::thread::spawn(move || {
            let mut channels = 0;
            let Some(Ok(mut conn)) = listener.incoming().next() else {
                return;
            };
            let _ = conn.write_all(b"{\"QMP\": {}}\n");
            let reader = BufReader::new(conn.try_clone().unwrap());
            for line in reader.lines().map_while(Result::ok) {
                let v: Value = serde_json::from_str(&line).unwrap();
                let command = v["execute"].as_str().unwrap();
                log.lock().unwrap().push(command.to_string());
                let mut answer = answer(command, &v["arguments"]).unwrap_or(Ok(json!({})));
                if answer.as_ref().is_err_and(|e| e == WAITS) {
                    if let Some(l) = loading.lock().unwrap().take() {
                        l.join().unwrap();
                    }
                    answer = Ok(json!({ "status": "failed" }));
                }
                if let Some(set) = v["arguments"]["capabilities"].as_array() {
                    assert_eq!(set[0]["capability"], "multifd");
                    channels = usize::from(set[0]["state"] == true);
                }
                if let Some(many) = v["arguments"]["multifd-channels"].as_u64() {
                    assert_eq!(channels, 1, "set on first");
                    channels = many as usize;
                }
                if answer.as_ref().is_err_and(|e| e == ENDS_RUNNING) {
                    let _ = conn.write_all(b"{\"event\": \"RESUME\"}\n");
                    return;
                }
                let at = v["arguments"]["uri"].as_str();
                match (at.and_then(|u| u.strip_prefix("unix:")), command) {
                    (Some(at), "migrate") if answer.is_ok() => {
                        // All connected before any ends, as QEMU has them.
                        let streams: Vec<_> = (0..=channels)
                            .map(|_| crate::os::UnixStream::connect(Path::new(at)).unwrap())
                            .collect();
                        for (i, mut to) in streams.into_iter().enumerate() {
                            to.write_all(memory_of(i).as_bytes()).unwrap();
                        }
                    }
                    (Some(at), "migrate-incoming") if answer.is_ok() => {
                        let from = crate::os::UnixListener::bind(at).unwrap();
                        *loading.lock().unwrap() = Some(std::thread::spawn(move || {
                            let streams: Vec<_> = (from.incoming().take(channels + 1))
                                .map(|from| std::thread::spawn(move || read(from.unwrap())))
                                .collect();
                            streams.into_iter().map(|s| s.join().unwrap()).collect()
                        }));
                    }
                    _ => {}
                }
                let answer = match answer {
                    Ok(v) => json!({ "return": v }),
                    Err(e) => json!({ "error": { "desc": e } }),
                };
                let _ = conn.write_all(format!("{answer}\n").as_bytes());
            }
        });
        Fake { dir, said, loads }
    }

    fn connect(&self) -> Qmp {
        Qmp::connect(&self.dir.0.join("qmp.sock"), Duration::from_secs(20)).unwrap()
    }

    /// What it was given to load over its one stream, once that ended.
    fn loaded(&self) -> String {
        let mut streams = self.streams();
        assert_eq!(streams.len(), 1);
        streams.remove(0)
    }

    /// What it was given to load over each of its streams, once all ended.
    fn streams(&self) -> Vec<String> {
        let loads = self.loads.lock().unwrap().take().expect("a load");
        let read = |stream| String::from_utf8(stream).unwrap();
        loads.join().unwrap().into_iter().map(read).collect()
    }

    /// The commands since the client's `qmp_capabilities`, a poll said again left out.
    fn said(&self) -> Vec<String> {
        let mut said = self.said.lock().unwrap().split_off(1);
        said.dedup();
        said
    }
}

/// The file a `file:` URI of `args` names.
fn file_of(args: &Value) -> PathBuf {
    PathBuf::from(args["uri"].as_str().unwrap().strip_prefix("file:").unwrap())
}

/// Suspends the VM of `env` on a QEMU that answers `status` for its migration.
fn suspended(env: &Env, tag: &str, status: Value) -> (Vm, Fake, Result<()>) {
    suspended_with(env, tag, status, &[])
}

/// [`suspended`], its QEMU's command ending in `more`.
fn suspended_with(env: &Env, tag: &str, status: Value, more: &[String]) -> (Vm, Fake, Result<()>) {
    let vm = vm(env);
    let mut record = record(&vm);
    record.args.extend(more.iter().cloned());
    let (part, socket) = (vm.dir.join(PART), vm.state_socket());
    let fake = Fake::new(tag, move |command, args| match command {
        "migrate" => {
            assert_eq!(args["uri"], format!("unix:{}", socket.display()));
            assert!(part.join(STATE).is_file());
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
                if crate::testenv::keeps_modes(&part) {
                    assert_eq!(mode(&part.join(STATE)), 0o600);
                    assert_eq!(mode(&part), 0o700);
                }
                assert_eq!(mode(socket.parent().unwrap()) & 0o022, 0);
            }
            None
        }
        "query-migrate" => Some(Ok(status.clone())),
        _ => None,
    });
    let mut told = Vec::new();
    let saved = save(
        &mut fake.connect(),
        &vm,
        record,
        &mut |line| told.push(line.to_owned()),
        &AtomicBool::new(false),
        &|| false,
    );
    if saved.is_ok() {
        let first = "saving: leave the computer on until this ends";
        assert_eq!(told, [first, "saving: writing it to the disk"]);
    }
    (vm, fake, saved)
}

/// A suspend pauses the VM, has QEMU write its state into a file its user alone may read, from
/// before its first byte, and puts it in place whole with its record; what it left is what a start
/// takes, on the guest's own TSC frequency and standing still.
#[test]
fn a_suspend_leaves_a_whole_state_that_a_start_takes() {
    let env = Env::new("suspend-whole");
    let (vm, fake, answer) = suspended(&env, "sus-whole", json!({ "status": "completed" }));
    answer.unwrap();
    assert_eq!(
        fake.said(),
        ["stop", "migrate-set-parameters", "migrate", "query-migrate"]
    );
    assert!(saved(&vm));
    assert!(!vm.dir.join(PART).exists());
    assert_eq!(since(&vm).as_deref(), Some("2026-12-22 03:00:00"));
    let s = open(&vm).unwrap();
    assert!(s.headless());
    assert!(!vm.state_socket().exists());
    let state = std::fs::File::open(vm.dir.join(DIR).join(STATE)).unwrap();
    assert_eq!(s.record.state_bytes, state.metadata().unwrap().len());
    let mut stream = Vec::new();
    packed::unpack(&state, &mut stream, &GO).unwrap();
    assert_eq!(stream, MEMORY.as_bytes());
    assert_eq!(s.record.files.len(), 4);
    assert_eq!(
        s.args(),
        [
            "-cpu",
            "Skylake,+invtsc,tsc-frequency=3800000000",
            "-nographic",
            "-S",
            "-incoming",
            "defer"
        ]
    );
    #[cfg(unix)]
    if crate::testenv::keeps_modes(&vm.dir) {
        use std::os::unix::fs::PermissionsExt;
        let m = std::fs::metadata(vm.dir.join(DIR).join(RECORD)).unwrap();
        assert_eq!(m.permissions().mode() & 0o777, 0o600);
    }
}

/// A QEMU that stands still at the state it saved runs on from it once: the state is used before
/// the guest runs. Where the guest doesn't, the VM is suspended as it was.
#[test]
fn a_saved_qemu_runs_on_and_uses_its_state_up() {
    for runs in [true, false] {
        let env = Env::new("suspend-runs-on");
        let vm = vm(&env);
        leave_suspended(&vm);
        let (dir, used) = (vm.dir.join(DIR), vm.dir.join(USED));
        let there = (dir.clone(), used.clone());
        let fake = Fake::new("sus-runs-on", move |command, _| {
            let used = !there.0.exists() && there.1.exists();
            assert_eq!(command != "qmp_capabilities", used);
            let refused = command == "cont" && !runs;
            refused.then(|| Err("Permission denied".to_string()))
        });
        let ran = run_from(&dir, &vm, &mut fake.connect());
        assert_eq!(ran.is_ok(), runs, "{ran:?}");
        assert_eq!((saved(&vm), used.exists()), (!runs, runs));
        let said: &[_] = if runs {
            &["cont"]
        } else {
            &["cont", "query-status"]
        };
        assert_eq!(fake.said(), said);
    }
}

/// A save QEMU refuses or that fails says why, the graphics device's reason as a sentence of its
/// own with the VM's name in it, and a processor's that was too late with what to do, removes what
/// it wrote and lets the guest run on
#[test]
fn a_suspend_that_fails_lets_the_guest_run_on() {
    const LATE: &str = "t was not suspended, and runs on: one of its processors did not stop in time, as can \
             happen while this computer is short of memory. Suspend t again in a moment; if that \
             keeps failing, shut macOS down in it and start it again";
    let answers = [
        ("No space", "t was not suspended, and runs on: No space"),
        (
            "Save failed: reims-graphics-pci: the VM can't be suspended on this computer's \
             graphics: their driver can't restore graphics memory",
            "t can't be suspended on this computer's graphics: their driver can't restore \
             graphics memory. t runs on",
        ),
        (
            "reims-graphics-pci: the device was not saved: No space left on device",
            "t was not suspended, and runs on: the device was not saved: No space left on device",
        ),
        (
            "pre-save for rootstock failed: vCPU 1 has not come to a stop between two instructions",
            LATE,
        ),
        (
            "pre-save for rootstock failed: the monitor's own vCPU has not come to a stop",
            LATE,
        ),
        (
            "pre-save for rootstock failed: the VM has only just been started, and can't be saved yet",
            "t was not suspended, and runs on: it has only just been started. Suspend t again in a \
             moment",
        ),
    ];
    for (why, said) in answers {
        let env = Env::new("suspend-fails");
        let status = json!({ "status": "failed", "error-desc": why });
        let (vm, fake, answer) = suspended(&env, "sus-fails", status);
        assert_eq!(format!("{:#}", answer.unwrap_err()), said);
        assert_eq!(fake.said().last().map(String::as_str), Some("cont"));
        assert!(!saved(&vm));
        assert!(!vm.dir.join(PART).exists());
    }
}

/// A suspend of a paused VM says that a resume lets it run on, but where the hypervisor failed on
/// it, which no resume ends: there it says what a resume's refusal does.
#[test]
fn a_suspend_of_a_vm_that_stands_still_says_the_way_on() {
    let env = Env::new("suspend-still");
    let vm = vm(&env);
    let name = vm.name();
    let resume = format!("reims-ctl resume {name}");
    assert!(not_running(&vm, "paused").contains(&resume));
    let failed = not_running(&vm, "internal-error");
    let why = runtime::Paused::Failed.explain(&vm);
    assert_eq!(failed, format!("{name} cannot be suspended: {why}"));
}

/// A failed save whose guest does not run on names the resume that tries again, but where the
/// hypervisor failed on the VM since the suspend looked: there it says to turn the VM off.
#[test]
fn a_failed_save_whose_guest_does_not_run_on_says_the_way_on() {
    let failed = runtime::Paused::Failed;
    for (tag, status) in [("sus-still", "paused"), ("sus-dead", "internal-error")] {
        let env = Env::new("suspend-stays");
        let vm = vm(&env);
        let fake = Fake::new(tag, move |command, _| match command {
            "query-migrate" => Some(Ok(json!({ "status": "failed", "error-desc": "No space" }))),
            "query-status" => Some(Ok(json!({ "running": false, "status": status }))),
            "cont" => Some(Err("refused".into())),
            _ => None,
        });
        let answer = save(
            &mut fake.connect(),
            &vm,
            record(&vm),
            &mut |_| {},
            &GO,
            &|| false,
        );
        let way_on = match status {
            "paused" => "It is paused, and did not run on (QMP cont: refused): reims-ctl resume t \
                         tries again"
                .into(),
            _ => format!("It did not run on: {}", failed.explain(&vm)),
        };
        let said = format!("{:#}", answer.unwrap_err());
        assert_eq!(said, format!("t was not suspended: No space. {way_on}"));
    }
}

/// A QEMU that hangs holds a suspend for a minute at a step, or five as it stops the VM, not for as
/// long as a save may take: only the save itself has that time.
#[test]
fn a_hung_qemu_has_the_long_wait_in_the_save_alone() {
    assert!(STANDS_WAIT <= Duration::from_secs(60) && STOP_WAIT <= Duration::from_secs(300));
    for (tag, refuses, waits) in [
        ("sus-hung-stop", "stop", STANDS_WAIT),
        ("sus-hung-save", "migrate", STANDS_WAIT),
        ("sus-hung-not", "", QMP_WAIT),
    ] {
        let env = Env::new("suspend-hung");
        let vm = vm(&env);
        let fake = Fake::new(tag, move |command, _| match command {
            c if c == refuses => Some(Err("refused".into())),
            "query-migrate" => Some(Ok(json!({ "status": "completed" }))),
            _ => None,
        });
        let mut q = fake.connect();
        let saved = save(&mut q, &vm, record(&vm), &mut |_| {}, &GO, &|| false);
        assert_eq!(
            (saved.is_ok(), q.waits()),
            (refuses.is_empty(), waits),
            "{tag}"
        );
    }
}

/// A file an argument names by its whole path is found as the host writes one, its commas doubled, and
/// one from the directory QEMU runs in is not
#[test]
fn a_file_is_named_from_the_hosts_root() {
    let named = |value: &str| file_named(&format!("if=none,file={value},format=raw"), "file");
    let at = |path: &str| Some(PathBuf::from(path));
    assert_eq!(named("/vms/a,,b/disk.img"), at("/vms/a,b/disk.img"));
    for relative in ["disk.img", "vms/disk.img", ""] {
        assert_eq!(named(relative), None, "{relative}");
    }
    if cfg!(windows) {
        for whole in [
            r"C:\vms\disk.img",
            "C:/vms/disk.img",
            r"\\?\C:\vms\disk.img",
            r"\\nas\vms\disk.img",
        ] {
            assert_eq!(named(whole), at(whole));
        }
        assert_eq!(named(r"C:\vms\a,,b.img"), at(r"C:\vms\a,b.img"));
        assert_eq!(named("C:disk.img"), None);
    }
}

/// The VMs a user can have, each in a directory of its own with the files that kind has, and what its
/// QEMU runs on: an x86-64 one, macOS's or a Linux's, whose files are the same; an arm64 one that
/// reims-ctl restored; one from another app, whose macOS needs no patches of ours; and one whose
/// restored auxiliary storage is gone, as QEMU never reads it once it has its copy
fn each_kind(env: &Env) -> Vec<(&'static str, Vm, Vec<String>)> {
    let x86 = vm(env);
    let args = [&x86.disk(), &x86.dir.join("opencore.qcow2")]
        .map(|f| format!("file={},if=none", escaped(f)));
    let mut kinds = vec![("x86-64", x86, args.to_vec())];
    let arm64 = crate::snapshot::tests::arm64_vm(env);
    for (kind, files) in [
        ("restored", &["aux.img", "config.cpio"][..]),
        ("another app's", &["aux.img"]),
        ("without its aux.img", &[]),
    ] {
        let mut vm = arm64.clone();
        vm.dir = env.root.join(kind);
        std::fs::create_dir_all(&vm.dir).unwrap();
        let (bios, bundle) = (vm.dir.join("ambrosia.bin"), vm.dir.join("bundle.cpio"));
        let had = files.iter().map(|f| vm.dir.join(f));
        for f in had.chain([vm.disk(), vm.aux_trimmed(), bios.clone(), bundle.clone()]) {
            std::fs::write(f, "a file").unwrap();
        }
        let args = [
            BIOS.into(),
            bios.to_str().unwrap().to_owned(),
            format!("loader,file={},force-raw=on", escaped(&bundle)),
            format!("file={},if=pflash,format=raw", escaped(&vm.aux_trimmed())),
            format!("file={},if=none", escaped(&vm.disk())),
        ];
        kinds.push((kind, vm, args.to_vec()));
    }
    kinds
}

/// Every kind of VM is saved whole and read back; and where a file is missing that its start would
/// need, or QEMU could write its memory nowhere, that is refused while the guest still runs: QEMU is
/// not told to stop it, and no minutes of a save are thrown away
#[test]
fn what_would_throw_a_save_away_is_refused_before_the_guest_stops() {
    let env = Env::new("suspend-kinds");
    let tries = |vm: &Vm, args: &[String]| {
        let fake = Fake::new("sus-kinds", |command, _| {
            (command == "query-migrate").then(|| Ok(json!({ "status": "completed" })))
        });
        let mut record = record(vm);
        record.program = vm.disk();
        record.args = args.to_vec();
        let mut told = Vec::new();
        let tell = &mut |line: &str| told.push(line.to_owned());
        let answer = save(&mut fake.connect(), vm, record, tell, &GO, &|| false);
        (
            answer.map_err(|e| format!("{e:#}")),
            fake.said.lock().unwrap().split_off(1),
            told,
        )
    };
    for (kind, vm, args) in each_kind(&env) {
        let named = files_named(&args);
        assert!(named.len() >= 2, "{kind}");
        for f in &named {
            let aside = f.with_extension("aside");
            std::fs::rename(f, &aside).unwrap();
            let (answer, said, told) = tries(&vm, &args);
            let why = answer.unwrap_err();
            assert!(
                why.starts_with("t was not suspended, and runs on: "),
                "{kind}: {why}"
            );
            assert_eq!(said, Vec::<String>::new(), "{kind}: {}", f.display());
            assert_eq!(told, Vec::<String>::new(), "{kind}: {}", f.display());
            assert!(!vm.dir.join(PART).exists() && !saved(&vm), "{kind}");
            std::fs::rename(&aside, f).unwrap();
        }
        let (answer, said, told) = tries(&vm, &args);
        assert_eq!(answer, Ok(()), "{kind}");
        assert_eq!(told[0], SAVING, "{kind}");
        assert_eq!(said.first().map(String::as_str), Some("stop"), "{kind}");
        let held = open(&vm).unwrap().record.files;
        // Nor does what QEMU never reads keep it from coming back.
        if vm.config.vmapple.is_some() {
            assert_eq!(
                held.len(),
                2,
                "{kind}: its disk and its auxiliary storage's copy"
            );
            std::fs::write(vm.ambrosia_config(), "another").unwrap();
            open(&vm).unwrap();
        }
    }
}

/// What QEMU or its graphics device would refuse as a save begins is refused before anything of
/// it: no command changes the VM. A QEMU whose device lacks the property is from before an update,
/// and the way out is told; one with vmware-svga in its place can't be suspended, and one without
/// the device goes on to the save
#[test]
fn a_refusal_known_before_the_save_changes_nothing() {
    let asked = |tag: &str, blocked: Value, device: Result<Value, String>| {
        let fake = Fake::new(tag, move |command, args| match command {
            "query-migrate" => Some(Ok(blocked.clone())),
            "qom-get" => {
                assert_eq!(args["path"], crate::qmp::DISPLAY_PATH);
                assert_eq!(args["property"], SNAPSHOT_REFUSAL);
                Some(device.clone())
            }
            _ => None,
        });
        let answer = refuse_now(&mut fake.connect(), "t").map_err(|e| format!("{e:#}"));
        let said = fake.said();
        assert!(
            said.iter().all(|c| c == "query-migrate" || c == "qom-get"),
            "{said:?}"
        );
        answer
    };
    let why = "the VM can't be suspended on this computer's graphics: their driver can't restore \
               graphics memory";
    assert_eq!(
        asked("sus-now-device", json!({}), Ok(json!(why))),
        Err(format!("{}. t runs on", why.replace("the VM", "t")))
    );
    let blocked = json!({ "blocked-reasons": ["0000:01:00.0: VFIO migration is not supported"] });
    assert_eq!(
        asked("sus-now-blocked", blocked, Ok(json!(""))),
        Err(
            "t was not suspended, and runs on: 0000:01:00.0: VFIO migration is not supported"
                .to_owned()
        )
    );
    assert_eq!(asked("sus-now-none", json!({}), Ok(json!(""))), Ok(()));
    let old = Err("Property 'reims-graphics-pci.snapshot-refusal' not found".to_owned());
    assert_eq!(
        asked("sus-now-old", json!({}), old),
        Err(
            "t was not suspended, and runs on: its reims-vgpu is from before an update, and can't \
             save it. Shut macOS down in it once and start it again, then suspend it"
                .to_owned()
        )
    );
    let svga = Err("Property 'vmware-svga.snapshot-refusal' not found".to_owned());
    assert_eq!(
        asked("sus-now-svga", json!({}), svga),
        Err(
            "t was not suspended, and runs on: its graphics are vmware-svga, and only a VM with \
             reims-vgpu's can be suspended"
                .to_owned()
        )
    );
    let other = Err("Device '/machine/peripheral/gfx' not found".to_owned());
    assert_eq!(asked("sus-now-other", json!({}), other), Ok(()));
}

/// A refusal over what an app is changing or loading, which can pass, is asked again until it does or the
/// suspend's time for it is over, and told once; any other refusal, and one of a suspend the user
/// gave up, is told at once
#[test]
fn a_refusal_that_can_pass_is_asked_again() {
    let memory = "an app is changing its graphics: suspend t again in a moment";
    let library = "an app is still loading its graphics: suspend t again in a moment";
    let tried = |mut until: Option<Instant>, cancelled: bool, refusals: &[&str]| {
        let (mut asks, mut told) = (0, Vec::new());
        let answer = while_it_passes(
            &mut until,
            &AtomicBool::new(cancelled),
            &mut |line| told.push(line.to_owned()),
            |progress| {
                asks += 1;
                progress("saving");
                match refusals.get(asks - 1) {
                    Some(why) => Err(runs_on_for("t", why)),
                    None => Ok(()),
                }
            },
        );
        (asks, told.len(), answer.is_ok())
    };
    assert_eq!(tried(None, false, &[]), (1, 1, true));
    assert_eq!(tried(None, false, &[memory, library]), (3, 2, true));
    // Another wait of the same suspend had begun: what is left of its time, and no second line.
    let later = Instant::now() + PASSING;
    assert_eq!(tried(Some(later), false, &[memory]), (2, 1, true));
    assert_eq!(tried(Some(Instant::now()), false, &[memory]), (1, 1, false));
    assert_eq!(tried(None, true, &[memory]), (1, 1, false));
    assert_eq!(
        tried(None, false, &["a video is playing", memory]),
        (1, 1, false)
    );
    let held = "an app uses graphics memory that a suspend can't save: quit some of your apps";
    assert_eq!(tried(None, false, &[held, memory]), (1, 1, false));
}

/// A VM on Rootstock whose processor was too late to stop for its save is saved at the second try,
/// having run on in between, and the user is told of the wait alone.
#[test]
fn a_save_that_a_processor_was_late_for_is_tried_again() {
    let env = Env::new("suspend-late");
    let vm = vm(&env);
    let mut saves = 0;
    let fake = Fake::new("sus-late", move |command, _| match command {
        "migrate" => {
            saves += 1;
            None
        }
        "query-migrate" if saves == 1 => Some(Ok(json!({
            "status": "failed",
            "error-desc": "pre-save for rootstock failed: vCPU 1 has not come to a stop between \
                           two instructions",
        }))),
        "query-migrate" => Some(Ok(json!({ "status": "completed" }))),
        _ => None,
    });
    let (mut q, mut told) = (fake.connect(), Vec::new());
    while_it_passes(
        &mut None,
        &GO,
        &mut |line| told.push(line.to_owned()),
        |progress| save(&mut q, &vm, record(&vm), progress, &GO, &|| false),
    )
    .unwrap();
    assert!(saved(&vm));
    let said = fake.said();
    let asked = |command: &str| said.iter().filter(|c| *c == command).count();
    assert_eq!((asked("stop"), asked("cont")), (2, 1), "{said:?}");
    let wait = "the VM is busy: trying again for up to 10 seconds";
    let writes = "saving: writing it to the disk";
    assert_eq!(told, [SAVING, wait, writes]);
}

/// Every file below `dir` with its bytes and its time of last change.
fn files_of(dir: &Path) -> Vec<(PathBuf, Vec<u8>, std::time::SystemTime)> {
    let mut out = Vec::new();
    let mut dirs = vec![dir.to_path_buf()];
    while let Some(d) = dirs.pop() {
        for e in std::fs::read_dir(d).unwrap() {
            let at = e.unwrap().path();
            if at.is_dir() {
                dirs.push(at);
            } else {
                let changed = at.metadata().unwrap().modified().unwrap();
                out.push((at.clone(), std::fs::read(&at).unwrap(), changed));
            }
        }
    }
    out.sort();
    out
}

/// A load that fails at any of its steps leaves the VM's disk, its other files and its suspended
/// state byte for byte as they were, and never lets the guest run
#[test]
fn a_load_that_fails_at_any_step_leaves_every_file_as_it_was() {
    let env = Env::new("suspend-untouched");
    let (vm, _, answer) = suspended(&env, "sus-untouched", json!({ "status": "completed" }));
    answer.unwrap();
    let was = files_of(&vm.dir);
    assert!(was.iter().any(|(at, ..)| *at == vm.disk()));
    for step in ["migrate-incoming", "query-migrate", "failed", "cont"] {
        let fake = Fake::new("sus-untouched-load", move |command, _| match command {
            c if c == step => Some(Err("no".to_string())),
            "query-migrate" if step == "failed" => Some(Ok(json!({ "status": "failed" }))),
            "query-migrate" => Some(Ok(json!({ "status": "completed" }))),
            _ => None,
        });
        let s = open(&vm).unwrap();
        s.load_on(&mut fake.connect(), &vm, &[&GO]).unwrap_err();
        let ran = fake.said().contains(&"cont".to_string());
        assert_eq!(ran, step == "cont", "{step}: asked to run");
        assert!(files_of(&vm.dir) == was, "{step}");
    }
}

/// A save ends in one of two ways, whichever one step of it is refused, or whichever command QEMU
/// carries out without its answer coming back: the VM is suspended, its state one that a start
/// takes, or it is not, nothing of the save is left, and the guest runs.
#[test]
fn a_save_refused_at_any_step_lets_the_guest_run_on_or_is_whole() {
    let mut bad = Vec::new();
    let steps = steps::refused_in_turn(
        |turn| {
            let env = Env::new("suspend-refused");
            let vm = vm(&env);
            let fake = Fake::new("sus-refused", |command, _| {
                (command == "query-migrate").then(|| Ok(json!({ "status": "completed" })))
            });
            let mut q = fake.connect();
            let go = AtomicBool::new(false);
            let answer = turn.run(|| save(&mut q, &vm, record(&vm), &mut |_| {}, &go, &|| false));
            (env, vm, fake, answer)
        },
        |(_env, vm, fake, answer), step| {
            let said = fake.said();
            let last = |of: &str| said.iter().rposition(|c| c == of);
            let runs = last("cont") >= last("stop");
            let whole = match &answer {
                Ok(()) => saved(&vm) && !runs && open(&vm).is_ok(),
                Err(_) => !saved(&vm) && runs,
            };
            if !whole || vm.dir.join(PART).exists() {
                bad.push(format!("{step}: {answer:?}, QEMU was told {said:?}"));
            }
        },
    );
    assert!(steps.len() > 10, "{steps:#?}");
    assert_eq!(bad, Vec::<String>::new());
}

/// A load ends in one of two ways too: the guest runs, its state used up, or it never ran, and the
/// VM's every file is as it was, for the next start to try again.
#[test]
fn a_load_refused_at_any_step_keeps_the_state_or_uses_it_up() {
    let mut bad = Vec::new();
    let steps = steps::refused_in_turn(
        |turn| {
            let env = Env::new("suspend-load-refused");
            let (vm, _, answer) = suspended(&env, "sus-lr", json!({ "status": "completed" }));
            answer.unwrap();
            let was = files_of(&vm.dir);
            let mut runs = false;
            let fake = Fake::new("sus-lr-load", move |command, _| match command {
                "query-migrate" => Some(Ok(json!({ "status": "completed" }))),
                "query-status" => Some(Ok(json!({ "running": runs }))),
                "cont" => {
                    runs = true;
                    None
                }
                _ => None,
            });
            let mut q = fake.connect();
            let answer = turn.run(|| open(&vm).and_then(|s| s.load_on(&mut q, &vm, &[&GO])));
            (env, vm, was, fake, answer)
        },
        |(_env, vm, was, fake, answer), step| {
            let said = fake.said();
            let ran = said.iter().any(|c| c == "cont");
            let whole = match &answer {
                Ok(()) => ran && !saved(&vm),
                Err(_) => !ran && files_of(&vm.dir) == was,
            };
            if !whole {
                bad.push(format!("{step}: {answer:?}, QEMU was told {said:?}"));
            }
        },
    );
    assert!(steps.len() > 5, "{steps:#?}");
    assert_eq!(bad, Vec::<String>::new());
}

/// What a start says of the VM of [`ends_as_it_runs`], whose state is used up.
#[cfg(unix)]
const USED_UP: &str = "t came back, and its QEMU ended as it ran on: QMP closed the connection. \
                       What was unsaved in its open apps is lost; reims-ctl start t boots it";

/// Suspends a VM with the extra arguments `more`, and brings it back in a QEMU that ends at its
/// `cont` without an answer, once it said that it lets the guest run, and wrote `wrote` of the VM's
/// files by then. Whether its pid file names it is `known`. What the start says, where the VM's
/// state is used up, or `None` where it and the files are as they were.
#[cfg(unix)]
fn ends_as_it_runs(env: &Env, more: &[&str], known: bool, wrote: Option<&str>) -> Option<String> {
    let own = [crate::qemu::LAST, "qemu.pid"];
    let more: Vec<String> = own.iter().chain(more).map(|a| a.to_string()).collect();
    let done = json!({ "status": "completed" });
    let (vm, _, answer) = suspended_with(env, "sus-le", done, &more);
    answer.unwrap();
    let mut qemu = runtime::test_qemu(&vm.pidfile());
    if !known {
        std::fs::remove_file(vm.pidfile()).unwrap();
    }
    let was = files_of(&vm.dir);
    let writes = wrote.map(|file| vm.dir.join(file));
    let fake = Fake::new("sus-le-load", move |command, _| match command {
        "query-migrate" => Some(Ok(json!({ "status": "completed" }))),
        "cont" => {
            if let Some(file) = &writes {
                std::fs::write(file, "the guest's").unwrap();
            }
            qemu.kill().unwrap();
            qemu.wait().unwrap();
            Some(Err(ENDS_RUNNING.to_string()))
        }
        _ => None,
    });
    let s = open(&vm).unwrap();
    let e = s.load_on(&mut fake.connect(), &vm, &[&GO]).unwrap_err();
    let said = kept(&vm, &e);
    if !saved(&vm) {
        return Some(said);
    }
    assert!(files_of(&vm.dir) == was);
    assert_eq!(
        said,
        "t could not be brought back: QMP closed the connection. Its suspended state is kept as it \
         was, and the next start tries it again. Or reims-ctl start t --discard-suspended gives \
         that state up and boots it fresh, which loses what was unsaved in its open apps"
    );
    let fake = Fake::new("sus-le-again", |command, _| match command {
        "query-migrate" => Some(Ok(json!({ "status": "completed" }))),
        _ => None,
    });
    let s = open(&vm).unwrap();
    s.load_on(&mut fake.connect(), &vm, &[&GO]).unwrap();
    assert!(!saved(&vm));
    None
}

/// A QEMU that ends as the guest runs has used the state up where one of the VM's files changed, as
/// the state may no longer fit it, and where its end can't be seen, as it may write them yet. Where
/// it is gone and none did the guest wrote nothing, and the next start brings the VM back.
#[test]
#[cfg(unix)]
fn a_qemu_that_ends_as_the_guest_runs_uses_its_state_up_unless_no_file_changed() {
    let ends = |known, wrote| ends_as_it_runs(&Env::new("suspend-load-ends"), &[], known, wrote);
    assert_eq!(ends(true, None), None);
    for (known, wrote) in [
        (true, Some("disk.img")),
        (true, Some("OVMF_VARS.fd")),
        (false, None),
    ] {
        let said = ends(known, wrote);
        assert_eq!(said.as_deref(), Some(USED_UP), "{known} {wrote:?}");
    }
}

/// The extra arguments of a VM are told from reims-ctl's own, whatever machine it is, and any of
/// them uses the state of a QEMU that ends as the guest runs up, as they may give it a disk that no
/// file of the VM's is.
#[test]
#[cfg(unix)]
fn a_vm_with_extra_arguments_uses_the_state_of_a_qemu_that_ends_up() {
    use crate::qemu::tests::{arm64_ctx, arm64_vm, ctx, linux, q35_vm};
    let given = ["-device", "vhost-user-blk-pci,chardev=c"].map(String::from);
    for (mut vm, ctx) in [(q35_vm(), ctx(linux())), (arm64_vm(), arm64_ctx(linux()))] {
        for more in [&[][..], &given] {
            vm.config.extra_args = more.to_vec();
            let args = crate::qemu::invocation(&vm, &ctx).unwrap().args;
            assert_eq!(extras(&args), Some(more), "{args:?}");
        }
    }
    let env = Env::new("suspend-load-more");
    let said = ends_as_it_runs(&env, &["-hdb", "/dev/null"], true, None);
    assert_eq!(said.as_deref(), Some(USED_UP));
}

/// The state of a suspended VM that a snapshot keeps comes back whole, or the VM says that it
/// can't be brought back: never a state that a start takes for another. Once more, with nothing
/// refused, it ends as it would have.
#[test]
fn a_kept_state_put_back_is_whole_after_any_refused_step() {
    let mut bad = Vec::new();
    let steps = steps::refused_in_turn(
        |turn| {
            let env = Env::new("suspend-put-in");
            let vm = vm(&env);
            leave_with(&vm, "as the snapshot has it");
            let kept = env.root.join("kept");
            keep_in(&vm, &kept).unwrap();
            discard(&vm).unwrap();
            leave_with(&vm, "as it is now");
            let answer = turn.run(|| put_in(&vm, &kept).and_then(|()| settle(&vm)));
            (env, vm, kept, answer)
        },
        |(_env, vm, kept, answer), step| {
            if answer.is_ok() {
                let memory = use_up(&vm);
                if !matches!(memory.as_deref(), Ok("as the snapshot has it")) {
                    bad.push(format!("{step}: put back, {memory:?}"));
                }
                return;
            }
            let again = put_in(&vm, &kept).and_then(|()| settle(&vm));
            let memory = again.and_then(|()| use_up(&vm));
            if !matches!(memory.as_deref(), Ok("as the snapshot has it")) {
                bad.push(format!("{step}: put back again, {memory:?}"));
            }
        },
    );
    assert!(steps.len() > 5, "{steps:#?}");
    assert_eq!(bad, Vec::<String>::new());
}

/// A state of another graphics driver is refused in the device's words, with both ways on: the
/// driver it was suspended on, which the kept state still comes back on, and a fresh boot, which
/// says what it loses. The suspend said so ahead
#[test]
fn a_state_of_another_graphics_driver_is_kept_and_the_ways_on_told() {
    let env = Env::new("suspend-driver");
    let (vm, _, answer) = suspended(&env, "sus-driver", json!({ "status": "completed" }));
    answer.unwrap();
    let was = files_of(&vm.dir);
    let device = "this computer's graphics driver changed since the VM was suspended (Mesa 1 \
                  then, Mesa 2 now): go back to the driver it was suspended on and start it again";
    let fake = Fake::new("sus-driver-load", move |command, _| match command {
        "query-migrate" => Some(Ok(json!({
            "status": "failed",
            "error-desc": format!("error while loading state: reims-graphics-pci: {device}"),
        }))),
        _ => None,
    });
    let s = open(&vm).unwrap();
    let why = s.load_on(&mut fake.connect(), &vm, &[&GO]).unwrap_err();
    assert!(files_of(&vm.dir) == was);
    let name = vm.name();
    assert_eq!(
        kept(&vm, &why),
        format!(
            "{name} could not be brought back: {}. Its suspended state is kept as it was, and \
             the next start tries it again. Or reims-ctl start {name} --discard-suspended gives \
             that state up and boots it fresh, which loses what was unsaved in its open apps",
            device.replace("the VM", name)
        )
    );
    assert!(before_an_update(&vm).contains("after an update it can't be brought back"));

    // With the driver it was suspended on back, the same state comes back.
    let fake = Fake::new("sus-driver-back", |command, _| match command {
        "query-migrate" => Some(Ok(json!({ "status": "completed" }))),
        _ => None,
    });
    let s = open(&vm).unwrap();
    s.load_on(&mut fake.connect(), &vm, &[&GO]).unwrap();
}

/// An update of reims-vgpu alone is said to be fine, as the VM keeps the QEMU it ran on, and one of a
/// whole system to bring a new driver, perhaps; of a package that the system's own command updates,
/// nothing is said.
#[test]
fn what_an_update_of_reims_vgpu_itself_means_is_said() {
    let fine = ". Updating reims-vgpu itself is fine";
    let package = |channels: Option<&str>| crate::install::Packaged {
        update: "sudo pacman -Syu".into(),
        channels: channels.map(Into::into),
    };
    let system = Source::System(package(Some("/c")), "/c".into());
    assert_eq!(own_update(Some(&Source::Checkout)), fine);
    assert_eq!(
        own_update(Some(&system)),
        ". Here reims-ctl update can bring a new graphics driver too"
    );
    assert_eq!(own_update(Some(&Source::Package(package(None)))), "");
    let env = Env::new("suspend-own-update");
    let root = env.root.join("reims");
    for d in ["bin", "qemu"] {
        std::fs::create_dir_all(root.join(d)).unwrap();
    }
    let version = "reims-vgpu 2026-12-05.c5bc54c\ncommit c5bc54c0\nplatform linux-x86_64\n";
    std::fs::write(root.join("VERSION"), version).unwrap();
    let archive = Source::of(&root.join("bin").join("reims-ctl")).unwrap();
    assert!(matches!(archive, Source::Archive(_)));
    assert_eq!(own_update(Some(&archive)), fine);
    let (vm, _, answer) = suspended(&env, "sus-own", json!({ "status": "completed" }));
    answer.unwrap();
    let said = before_an_update(&vm);
    assert!(
        said.ends_with(&format!("open apps is lost{fine}")),
        "{said}"
    );
}

/// A state the graphics card has no room for now is kept, with the device's words on what to do and
/// the way to give it up; once there is room, the next start brings it back
#[test]
fn a_state_with_no_room_on_the_graphics_card_is_kept_for_the_next_start() {
    let env = Env::new("suspend-no-room");
    let (vm, _, answer) = suspended(&env, "sus-room", json!({ "status": "completed" }));
    answer.unwrap();
    let was = files_of(&vm.dir);
    let fake = Fake::new("sus-room-load", |command, _| match command {
        "query-migrate" => Some(Ok(json!({
            "status": "failed",
            "error-desc": "error while loading state: reims-graphics-pci: There isn't enough \
                           free graphics memory to bring the VM back. Close what uses the \
                           graphics card, such as games, browsers and other VMs, and start the \
                           VM again",
        }))),
        _ => None,
    });
    let s = open(&vm).unwrap();
    let why = s.load_on(&mut fake.connect(), &vm, &[&GO]).unwrap_err();
    assert!(files_of(&vm.dir) == was, "kept byte for byte");
    assert_eq!(
        kept(&vm, &why),
        "There isn't enough free graphics memory to bring t back. Close what uses the graphics \
         card, such as games, browsers and other VMs, and start t again: its suspended state is \
         kept. To give that state up and boot fresh, losing unsaved work: reims-ctl start t \
         --discard-suspended"
    );
    let fake = Fake::new("sus-room-later", |command, _| match command {
        "query-migrate" => Some(Ok(json!({ "status": "completed" }))),
        _ => None,
    });
    let s = open(&vm).unwrap();
    s.load_on(&mut fake.connect(), &vm, &[&GO]).unwrap();
    assert!(!saved(&vm));
}

/// Ctrl-C while QEMU writes the state cancels the save, once, and the guest runs on
#[test]
fn an_interrupted_suspend_lets_the_guest_run_on() {
    let env = Env::new("suspend-interrupted");
    let vm = vm(&env);
    let mut asked = 0;
    let mut cancelled = false;
    let fake = Fake::new("sus-interrupted", move |command, _| match command {
        "migrate_cancel" => {
            cancelled = true;
            None
        }
        "query-migrate" if cancelled => {
            asked += 1;
            let status = if asked > 2 { "cancelled" } else { "cancelling" };
            Some(Ok(json!({ "status": status })))
        }
        "query-migrate" => Some(Ok(json!({ "status": "active" }))),
        _ => None,
    });
    let answer = save(
        &mut fake.connect(),
        &vm,
        record(&vm),
        &mut |_| {},
        &AtomicBool::new(true),
        &|| false,
    );
    assert_eq!(
        format!("{:#}", answer.unwrap_err()),
        "t was not suspended, and runs on: it was interrupted"
    );
    let said = fake.said();
    assert_eq!(said.iter().filter(|c| *c == "migrate_cancel").count(), 1);
    assert_eq!(said.last().map(String::as_str), Some("cont"));
    assert!(!vm.dir.join(PART).exists());
}

/// While a suspend is under way every other process of reims-ctl sees that it is, a second one of
/// the VM is refused, and a stop waits for its end, which ended the VM
#[cfg(unix)]
#[test]
fn a_stop_waits_for_the_suspend_under_way() {
    let env = Env::new("suspend-under-way");
    let vm = vm(&env);
    assert!(!under_way(&vm));
    let lock = Lock::new(&vm).unwrap();
    assert!(under_way(&vm));
    let second = Lock::new(&vm).err().map(|e| format!("{e:#}"));
    assert_eq!(second.as_deref(), Some("t is being suspended already"));
    // It ends once the stop has said that it waits.
    let mut lock = Some(lock);
    let mut said = Vec::new();
    let off = end_with(&vm, &mut |s| {
        said.push(s.to_string());
        if let Some(lock) = lock.take() {
            std::fs::create_dir(vm.dir.join(DIR)).unwrap();
            drop(lock);
        }
    })
    .unwrap();
    assert_eq!(off, runtime::Off::Shut);
    assert!(!under_way(&vm));
    assert!(said[0].starts_with("it is being suspended, and turns off by itself once it is saved"));
    assert_eq!(said[1..], ["suspended"]);

    // One whose VM ended with nothing saved, as a forced stop from elsewhere ends it.
    std::fs::remove_dir(vm.dir.join(DIR)).unwrap();
    said.clear();
    let off = end_with(&vm, &mut |s| said.push(s.to_string())).unwrap();
    assert_eq!(off, runtime::Off::Cut);
    assert_eq!(
        said[1..],
        ["it is off, but was not saved: what was unsaved in its open apps is lost"]
    );
}

/// A forced stop goes on to end QEMU as soon as the suspend has given its save up, though that
/// holds its lock until QEMU has ended; one stuck in its save is waited for no longer than
/// [`GIVE_UP_WAIT`]
#[cfg(unix)]
#[test]
fn a_forced_stop_waits_for_the_save_alone() {
    let env = Env::new("suspend-give-up");
    let vm = vm(&env);
    let part = vm.dir.join(PART);
    let lock = Lock::new(&vm).unwrap();
    std::fs::create_dir(&part).unwrap();
    let gives_up = std::thread::spawn({
        let part = part.clone();
        move || {
            while !part.join(GIVE_UP).exists() {
                std::thread::sleep(Duration::from_millis(10));
            }
            std::fs::remove_dir_all(&part).unwrap();
        }
    });
    assert!(give_up(&vm, &mut |_| {}));
    gives_up.join().unwrap();
    assert!(under_way(&vm));

    std::fs::create_dir(&part).unwrap();
    let begun = Instant::now();
    assert!(!give_up(&vm, &mut |_| {}));
    assert!(begun.elapsed() >= GIVE_UP_WAIT);
    drop(lock);
    assert!(give_up(&vm, &mut |_| {}));
}

/// A forced stop has the suspend under way give its save up, whose guest does not run on, as the
/// stop ends it: the suspend then says that the VM is off, and that it runs on only where the stop
/// did not end it. The stop removes what is left of the save; one that was whole by then is kept,
/// and it says so
#[test]
fn a_forced_stop_gives_the_save_up() {
    let env = Env::new("suspend-given-up");
    let vm = vm(&env);
    let mut given_up_at = None;
    let part = vm.dir.join(PART);
    let fake = Fake::new("sus-given-up", move |command, _| match command {
        "migrate" => {
            std::fs::write(part.join(GIVE_UP), "").unwrap();
            given_up_at = Some(());
            None
        }
        "migrate_cancel" => {
            given_up_at = None;
            None
        }
        "query-migrate" => {
            let status = match given_up_at {
                Some(_) => "active",
                None => "cancelled",
            };
            Some(Ok(json!({ "status": status })))
        }
        _ => None,
    });
    let answer = save(
        &mut fake.connect(),
        &vm,
        record(&vm),
        &mut |_| {},
        &AtomicBool::new(false),
        &|| false,
    );
    assert!(answer.unwrap_err().is::<GivenUp>());
    assert!(!vm.dir.join(PART).exists());
    assert_eq!(
        fake.said().last().map(String::as_str),
        Some("query-migrate")
    );

    let stopped = Fake::new("sus-not-ended", |_, _| None);
    let socket = stopped.dir.0.join("qmp.sock");
    assert_eq!(
        turned_off(&vm, &socket, &|| true).to_string(),
        "t is off: a forced stop gave its save up. What was unsaved in its open apps is lost; \
         reims-ctl start t boots it"
    );
    assert_eq!(
        turned_off(&vm, &socket, &|| false).to_string(),
        "t was not suspended, and runs on: a forced stop gave its save up, but did not turn it off"
    );
    assert_eq!(stopped.said(), ["cont"]);

    std::fs::create_dir(vm.dir.join(PART)).unwrap();
    std::fs::write(vm.dir.join(PART).join(STATE), "half of it").unwrap();
    assert_eq!(
        given_up(&vm),
        "its save was not finished, and it is off: what was unsaved in its open apps is lost"
    );
    assert!(!vm.dir.join(PART).exists());
    std::fs::create_dir(vm.dir.join(DIR)).unwrap();
    assert!(given_up(&vm).ends_with("it is suspended"));
    assert!(saved(&vm));
}

/// A QEMU that ends while it writes the state leaves the VM off, and the suspend says so, never
/// that it is paused, and leaves no part of the state
#[test]
fn a_qemu_that_ends_in_the_save_leaves_the_vm_off() {
    let env = Env::new("suspend-qemu-ends");
    let vm = vm(&env);
    let fake = Fake::new("sus-qemu-ends", |command, _| match command {
        "query-migrate" | "cont" => Some(Err("QEMU is gone".into())),
        _ => None,
    });
    let answer = save(
        &mut fake.connect(),
        &vm,
        record(&vm),
        &mut |_| {},
        &AtomicBool::new(false),
        &|| true,
    );
    assert_eq!(
        format!("{:#}", answer.unwrap_err()),
        "t is off, and its save was not finished: QEMU ended while it wrote it. What was unsaved \
         in its open apps is lost; reims-ctl start t boots it"
    );
    assert!(!saved(&vm) && !vm.dir.join(PART).exists());
}

#[test]
fn clipboard_on_resume_follows_current_settings_before_cont() {
    for (device, supported, enabled) in [
        ("reims-graphics-pci,id=gfx", true, false),
        ("reims-graphics-pci,id=gfx,clipboard=off", true, true),
        ("reims-graphics-pci,id=gfx", false, false),
        ("reims-graphics-pci,displays=4", false, false),
    ] {
        let env = Env::new("clipboard-resume");
        let (mut vm, _, answer) = suspended(&env, "clip-save", json!({ "status": "completed" }));
        answer.unwrap();
        let mut s = open(&vm).unwrap();
        s.record.args.push(device.into());
        assert!(s.args().iter().any(|arg| arg == device));
        vm.config.clipboard = enabled;
        let fake = Fake::new("clip-load", move |command, args| match command {
            "query-migrate" => Some(Ok(json!({ "status": "completed" }))),
            "qom-list" if supported => Some(Ok(json!([{ "name": "clipboard" }]))),
            "qom-list" => {
                assert!(device.contains("id=gfx"));
                Some(Ok(json!([])))
            }
            "qom-set" => {
                assert_eq!(args["path"], crate::qmp::DISPLAY_PATH);
                assert_eq!(args["property"], "clipboard");
                assert_eq!(args["value"], enabled);
                None
            }
            _ => None,
        });
        s.load_on(&mut fake.connect(), &vm, &[&GO]).unwrap();
        let said = fake.said();
        assert_eq!(said.iter().any(|c| c == "qom-set"), supported);
        assert_eq!(said.last().unwrap(), "cont");
    }
}

/// A load puts the state out of reach of a second one before the guest runs, and a load that
/// fails, or whose guest does not run, keeps it
#[test]
fn a_state_is_loaded_once_and_a_failed_load_keeps_it() {
    let env = Env::new("suspend-load");
    let (vm, _, answer) = suspended(&env, "sus-load", json!({ "status": "completed" }));
    answer.unwrap();
    let s = open(&vm).unwrap();

    let why = "the VM was suspended on other graphics (A; this computer's are now B)";
    let desc = format!("error while loading state: reims-graphics-pci: {why}");
    let why = why.replace("the VM", "t");
    let status = json!({ "status": "failed", "error-desc": desc });
    let fake = Fake::new("sus-load-fails", move |command, args| match command {
        "migrate-incoming" => {
            assert_eq!(args["exit-on-error"], false);
            None
        }
        "query-migrate" => Some(Ok(status.clone())),
        _ => None,
    });
    let e = s.load_on(&mut fake.connect(), &vm, &[&GO]).unwrap_err();
    assert_eq!(format!("{e:#}"), why);
    assert_eq!(fake.said(), ["migrate-incoming", "query-migrate"]);
    assert!(open(&vm).is_ok(), "kept whole");
    let told = kept(&vm, &e);
    assert!(
        told.contains(&why) && told.contains("--discard-suspended"),
        "{told}"
    );

    // Ctrl-C while QEMU still reads it.
    let stop = Arc::new(AtomicBool::new(false));
    let pressed = Arc::clone(&stop);
    let fake = Fake::new("sus-load-stopped", move |command, _| {
        (command == "query-migrate").then(|| {
            pressed.store(true, Ordering::SeqCst);
            Ok(json!({ "status": "active" }))
        })
    });
    let e = s.load_on(&mut fake.connect(), &vm, &[&stop]).unwrap_err();
    assert_eq!(e.to_string(), "it was interrupted");
    assert!(open(&vm).is_ok(), "kept whole");

    let loads = |tag: &str, runs: bool| {
        let dir = vm.dir.clone();
        Fake::new(tag, move |command, _| match command {
            "query-migrate" => Some(Ok(json!({ "status": "completed" }))),
            "cont" => {
                assert!(
                    !dir.join(DIR).exists(),
                    "out of reach before the guest runs"
                );
                (!runs).then(|| Err("no".to_string()))
            }
            _ => None,
        })
    };
    let fake = loads("sus-load-no", false);
    s.load_on(&mut fake.connect(), &vm, &[&GO]).unwrap_err();
    assert!(open(&vm).is_ok(), "the guest never ran from it");
    let fake = loads("sus-load-yes", true);
    s.load_on(&mut fake.connect(), &vm, &[&GO]).unwrap();
    assert!(!vm.state_socket().exists());
    assert!(!saved(&vm));
    assert!(!tidy(&vm), "no suspend was cut off");
    for left in [PART, USED, QEMU] {
        assert!(!vm.dir.join(left).exists(), "{left}");
    }
}

/// QEMU is given the state as it wrote it, though the file holds it packed.
#[test]
fn a_load_gives_qemu_the_state_as_it_wrote_it() {
    let env = Env::new("suspend-same");
    let (vm, _, answer) = suspended(&env, "sus-same", json!({ "status": "completed" }));
    answer.unwrap();
    // As QEMU, which has the whole state only once it read its end.
    let mut asked = 0;
    let fake = Fake::new("sus-same-load", move |command, _| {
        (command == "query-migrate").then(|| {
            asked += 1;
            let status = if asked > 5 { "completed" } else { "active" };
            Ok(json!({ "status": status }))
        })
    });
    let s = open(&vm).unwrap();
    s.load_on(&mut fake.connect(), &vm, &[&GO]).unwrap();
    assert_eq!(fake.loaded(), MEMORY);
}

/// Suspends the VM of `env` on a QEMU that gives its memory over `channels` channels.
fn suspended_over(env: &Env, tag: &str, channels: usize) -> (Vm, Fake) {
    let vm = vm(env);
    let record = Record {
        version: RECORD_VERSION,
        channel_bytes: vec![0; channels],
        ..record(&vm)
    };
    let fake = Fake::new(tag, |command, _| {
        (command == "query-migrate").then(|| Ok(json!({ "status": "completed" })))
    });
    let (mut q, go) = (fake.connect(), AtomicBool::new(false));
    save(&mut q, &vm, record, &mut |_| {}, &go, &|| false).unwrap();
    (vm, fake)
}

/// A QEMU that gives the guest's memory over channels has each in a file of its own, which its user
/// alone may read, and gets each back as it was; its channels are off again once each has ended, for
/// a reims-ctl from before them.
#[test]
fn a_state_over_channels_comes_back() {
    let env = Env::new("suspend-channels");
    let (vm, fake) = suspended_over(&env, "sus-channels", 3);
    let off = "migrate-set-capabilities";
    assert_eq!(
        fake.said(),
        [
            "stop",
            off,
            "migrate-set-parameters",
            "migrate",
            "query-migrate",
            off
        ]
    );
    let s = open(&vm).unwrap();
    assert_eq!((s.record.version, s.record.channel_bytes.len()), (3, 3));
    // A list says it, and a report's state.txt, which both go by this.
    assert_eq!(since(&vm).as_ref(), Some(&s.record.suspended));
    let said = runtime::state_line(&vm, None, None);
    let since = format!("suspended since {}: ", s.record.suspended);
    assert!(said.starts_with(&since), "{said}");
    let streams = s.record.streams(&s.dir);
    let taken = |(at, _): &(PathBuf, u64)| crate::os::allocated(&at.metadata().unwrap());
    let all: u64 = streams.iter().map(taken).sum();
    assert_eq!(kept_bytes(&vm.dir), all, "a snapshot counts them all");
    for (i, (at, bytes)) in streams.iter().enumerate() {
        let file = std::fs::File::open(at).unwrap();
        assert_eq!(*bytes, file.metadata().unwrap().len());
        #[cfg(unix)]
        if crate::testenv::keeps_modes(&vm.dir) {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(file.metadata().unwrap().permissions().mode() & 0o777, 0o600);
        }
        let mut stream = Vec::new();
        packed::unpack(&file, &mut stream, &GO).unwrap();
        assert_eq!(stream, memory_of(i).as_bytes());
    }

    let mut asked = 0;
    let fake = Fake::new("sus-channels-load", move |command, _| {
        (command == "query-migrate").then(|| {
            asked += 1;
            let status = if asked > 5 { "completed" } else { "active" };
            Ok(json!({ "status": status }))
        })
    });
    s.load_on(&mut fake.connect(), &vm, &[&GO]).unwrap();
    assert_eq!(
        fake.said(),
        [
            off,
            "migrate-set-parameters",
            "migrate-incoming",
            "query-migrate",
            off,
            "cont"
        ]
    );
    assert_eq!(fake.streams(), [0, 1, 2, 3].map(memory_of));
    assert!(!saved(&vm) && !vm.state_socket().exists());
}

/// A state one of whose channels' files is missing or was cut short is refused before a QEMU runs, and
/// one whose channel changed on the disk fails its load, saying that. Each is kept.
#[test]
fn a_state_with_a_broken_channel_is_refused_and_kept() {
    let env = Env::new("suspend-channel-broken");
    let (vm, _) = suspended_over(&env, "sus-chb", 3);
    let channel = stream_file(&vm.dir.join(DIR), 2);
    let whole = std::fs::read(&channel).unwrap();

    std::fs::remove_file(&channel).unwrap();
    let e = format!("{:#}", open(&vm).err().unwrap());
    assert!(e.contains("state-2") && saved(&vm), "{e}");
    std::fs::write(&channel, &whole[..whole.len() - 1]).unwrap();
    let e = format!("{:#}", open(&vm).err().unwrap());
    let says = format!(
        "state-2 has {} bytes, not the {}",
        whole.len() - 1,
        whole.len()
    );
    assert!(e.contains(&says) && saved(&vm), "{e}");

    let mut changed = whole.clone();
    changed[10] ^= 1;
    std::fs::write(&channel, &changed).unwrap();
    let fake = Fake::new("sus-chb-load", |command, _| {
        (command == "query-migrate").then(|| Err(WAITS.to_string()))
    });
    let s = open(&vm).expect("whole, as far as its length tells");
    let e = s.load_on(&mut fake.connect(), &vm, &[&GO]).unwrap_err();
    let why = format!("{e:#}");
    assert!(
        why.starts_with("its saved state is damaged (piece 0: "),
        "{why}"
    );
    assert!(!fake.said().contains(&"cont".to_string()) && saved(&vm));

    std::fs::write(&channel, &whole).unwrap();
    assert!(open(&vm).is_ok());
}

/// Ctrl-C ends a load whose QEMU answers nothing as it waits for its channels, long before it has the
/// whole state, which is kept
#[test]
fn ctrl_c_ends_a_load_that_waits_for_its_channels() {
    let env = Env::new("suspend-channel-stop");
    let (vm, _) = suspended_over(&env, "sus-chs", 2);
    // Of zeros, at 4 KiB in 5 ms: 80 s.
    let mut long = std::io::Read::take(std::io::repeat(0), 64 << 20);
    let channel = stream_file(&vm.dir.join(DIR), 1);
    let mut file = std::fs::File::create(&channel).unwrap();
    packed::pack(&mut long, &mut file, &AtomicU64::new(0), &GO).unwrap();
    let mut record = read(&vm).unwrap();
    record.channel_bytes[0] = file.metadata().unwrap().len();
    write_record(&vm.dir.join(DIR).join(RECORD), &record).unwrap();

    let stop = Arc::new(AtomicBool::new(false));
    let pressed = Arc::clone(&stop);
    let fake = Fake::reading(
        "sus-chs-load",
        Duration::from_millis(5),
        move |command, _| {
            (command == "query-migrate").then(|| {
                pressed.store(true, Ordering::SeqCst);
                Err(WAITS.to_string())
            })
        },
    );
    let s = open(&vm).unwrap();
    let began = Instant::now();
    let e = s.load_on(&mut fake.connect(), &vm, &[&stop]).unwrap_err();
    assert_eq!(e.to_string(), "it was interrupted");
    let took = began.elapsed();
    assert!(took < Duration::from_secs(30), "{took:?}");
    assert!(open(&vm).is_ok(), "kept whole");
}

/// A load over channels takes as long as it takes, though QEMU answers nothing meanwhile: only one
/// that takes no more of the state for as long as an answer may take is given up.
#[test]
fn a_load_that_goes_on_outlasts_the_wait_for_an_answer() {
    let env = Env::new("suspend-long-load");
    let vm = vm(&env);
    let load = |tag: &str, goes_on: bool| {
        let mut asked = 0;
        let fake = Fake::new(tag, move |command, _| {
            (command == "query-migrate").then(|| {
                asked += 1;
                if asked == 1 {
                    std::thread::sleep(Duration::from_secs(2));
                }
                Ok(json!({ "status": "completed" }))
            })
        });
        let mut q = fake.connect();
        q.answers_within(Duration::from_millis(500)).unwrap();
        let given = Arc::new(AtomicU64::new(1));
        let unpacking = Unpacking {
            stop: Arc::new(AtomicBool::new(false)),
            given: Arc::clone(&given),
            threads: Vec::new(),
        };
        let ended = AtomicBool::new(false);
        std::thread::scope(|s| {
            s.spawn(|| {
                while goes_on && !ended.load(Ordering::SeqCst) {
                    given.fetch_add(1, Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(10));
                }
            });
            let loaded = Saved::wait_loaded(&mut q, &vm, &[], Some(unpacking));
            ended.store(true, Ordering::SeqCst);
            loaded
        })
    };
    load("sus-long-load", true).unwrap();
    let e = load("sus-hung-load", false).unwrap_err();
    assert!(e.is::<Unanswered>(), "{e:#}");
}

/// The state goes over a channel for each of the VM's CPUs, up to eight, where the QEMU that runs the
/// VM says it can, and over one stream on one from before them. An arm64 VM's goes over one.
#[test]
fn an_older_qemu_gives_its_state_over_one_stream() {
    let ask = |tag: &str, profile, cpus: usize, can: Result<Value, String>| {
        let fake = Fake::new(tag, move |command, args| match command {
            "qom-get" => {
                assert_eq!(args["property"], SNAPSHOT_CHANNELS);
                Some(can.clone())
            }
            "query-cpus-fast" => Some(Ok(vec![json!({}); cpus].into())),
            _ => None,
        });
        channels(&mut fake.connect(), profile)
    };
    let none = "Property 'reims-graphics-pci.snapshot-channels' not found";
    let (x86, arm) = (Profile::Q35X86_64, Profile::VmappleArm64);
    assert_eq!(ask("sus-old", x86, 8, Err(none.into())), 0);
    assert_eq!(ask("sus-arm", arm, 8, Ok(json!(true))), 0);
    let threads = std::thread::available_parallelism().unwrap().get();
    for (tag, cpus, over) in [
        ("sus-new-1", 1, 0),
        ("sus-new-4", 4, 4),
        ("sus-new-12", 12, 8),
    ] {
        let over = if threads == 1 { 0 } else { over.min(threads) };
        assert_eq!(ask(tag, x86, cpus, Ok(json!(true))), over, "{tag}");
    }
}

/// Where the disk fills up under one channel, its connection closes, at which QEMU gives up, and that
/// is why the save fails, whatever becomes of the other streams.
#[test]
fn a_full_disk_under_a_channel_is_why_a_save_fails() {
    let env = Env::new("suspend-channel-full");
    let vm = vm(&env);
    let socket = state_socket(&vm).unwrap();
    let listener = crate::os::UnixListener::bind(&socket).unwrap();
    let mut files: Vec<_> = (0..3)
        .map(|i| std::fs::File::create(stream_file(&env.root, i)).unwrap())
        .collect();
    // It takes no byte.
    files[1] = std::fs::File::open(stream_file(&env.root, 1)).unwrap();
    let at = socket.clone();
    let packing = std::thread::spawn(move || {
        let (written, stop) = (AtomicU64::new(0), AtomicBool::new(false));
        pack_streams(&listener, &at, files, &written, &stop)
    });
    let mut qemu: Vec<_> = (0..3)
        .map(|_| crate::os::UnixStream::connect(&socket).unwrap())
        .collect();
    let piece = vec![7; 1 << 20];
    while qemu[1].write_all(&piece).is_ok() {}
    drop(qemu);
    let e = packing.join().unwrap().unwrap_err();
    assert!(e.is::<packed::Unwritten>(), "{e:#}");
    assert!(!socket.exists());
}

/// A start killed before it connected to its QEMU leaves that waiting for the state on its socket:
/// the next one gives it the state, and where there is no socket to give it on, says so in the end
#[test]
fn a_start_killed_before_it_connects_is_finished_by_the_next() {
    let env = Env::new("suspend-unconnected");
    let (vm, _, answer) = suspended(&env, "sus-unconnected", json!({ "status": "completed" }));
    answer.unwrap();
    let mut asked = 0;
    let fake = Fake::new("sus-unconnected-load", move |command, _| {
        (command == "query-migrate").then(|| {
            asked += 1;
            let status = if asked > 5 { "completed" } else { "setup" };
            Ok(json!({ "status": status }))
        })
    });
    let mut q = fake.connect();
    let uri = json!({ "uri": socket_uri(&vm).unwrap() });
    state_socket(&vm).unwrap();
    q.execute("migrate-incoming", Some(uri)).unwrap();
    let s = open(&vm).unwrap();
    s.finish_load(&vm, &mut q).unwrap();
    assert!(!vm.state_socket().exists(), "nobody connected");
    assert_eq!(fake.loaded(), MEMORY);
    assert!(!saved(&vm));

    leave_suspended(&vm);
    let fake = Fake::new("sus-unconnected-none", |command, _| {
        (command == "query-migrate").then(|| Ok(json!({ "status": "setup" })))
    });
    let s = open(&vm).unwrap();
    let e = s.finish_load(&vm, &mut fake.connect()).unwrap_err();
    assert!(format!("{e:#}").starts_with("connect to QEMU: "), "{e:#}");
    assert!(saved(&vm));
}

/// A guest that is brought back has the cable of each of its cards pulled and put back once it runs,
/// bridged or behind this computer, whose connections went with the QEMU that had them; a VM with
/// no network has none to pull, an arm64 one's card on nothing among them
#[test]
fn a_vm_brought_back_has_its_cables_out_for_a_moment() {
    let env = Env::new("suspend-cables");
    let vm = vm(&env);
    let card = "virtio-net-pci,netdev=net0,id=net0";
    let user = "user,id=net0,ipv6=off,hostfwd=tcp:127.0.0.1:2326-:22";
    let none: [&str; 0] = [];
    for (tag, args, cards) in [
        (
            "user",
            &["-netdev", user, "-device", card][..],
            &["net0"][..],
        ),
        ("bridge", &["-netdev", "bridge,id=net0,br=br0"], &["net0"]),
        (
            "two",
            &["-netdev", user, "-netdev", "user,id=mine"],
            &["net0", "mine"],
        ),
        (
            "arm",
            &["-nic", "none", "-device", "virtio-net-pci,id=net0"],
            &none,
        ),
    ] {
        leave_suspended(&vm);
        let mut s = open(&vm).unwrap();
        s.record.args.extend(args.iter().map(ToString::to_string));
        let pulled = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&pulled);
        let fake = Fake::new(&format!("sus-cables-{tag}"), move |command, args| {
            if command == "set_link" {
                let name = args["name"].as_str().unwrap().to_string();
                log.lock().unwrap().push((name, args["up"] == true));
            }
            (command == "query-migrate").then(|| Ok(json!({ "status": "completed" })))
        });
        s.finish_load(&vm, &mut fake.connect()).unwrap();
        let said = fake.said();
        let ran = said.iter().position(|c| c == "cont").unwrap();
        assert!(!said[..ran].iter().any(|c| c == "set_link"), "{said:?}");
        let each = |up| cards.iter().map(move |c| (c.to_string(), up));
        let expected: Vec<_> = each(false).chain(each(true)).collect();
        assert_eq!(*pulled.lock().unwrap(), expected, "{tag}");
    }
}

/// A state that changed on the disk is never given to a guest: its load fails, saying that it is
/// damaged, though QEMU tells only of a state that broke off, and one that was cut short is refused
/// before QEMU runs. Both are kept, with the way to boot the VM fresh, which then boots
#[test]
fn a_damaged_state_is_refused_and_the_vm_still_boots_fresh() {
    let env = Env::new("suspend-damaged");
    let (vm, _, answer) = suspended(&env, "sus-damaged", json!({ "status": "completed" }));
    answer.unwrap();
    let state = vm.dir.join(DIR).join(STATE);
    let mut bytes = std::fs::read(&state).unwrap();
    bytes[10] ^= 1;
    std::fs::write(&state, &bytes).unwrap();
    let broke_off = |command: &str, _: &Value| {
        let desc = "load of migration failed: Input/output error";
        (command == "query-migrate").then(|| Ok(json!({ "status": "failed", "error-desc": desc })))
    };
    let fake = Fake::new("sus-damaged-load", broke_off);
    let s = open(&vm).expect("whole, as far as its length tells");
    let e = s.load_on(&mut fake.connect(), &vm, &[&GO]).unwrap_err();
    assert!(!fake.said().contains(&"cont".to_string()));
    assert_eq!(fake.loaded(), "", "nothing of the piece");
    let told = kept(&vm, &e);
    let says = "t could not be brought back: its saved state is damaged (piece 0: ";
    assert!(told.starts_with(says), "{told}");
    assert!(
        told.contains("reims-ctl start t --discard-suspended"),
        "{told}"
    );

    // Cut short, its record made to fit: the table of its pieces is gone.
    std::fs::write(&state, &bytes[..bytes.len() - 4]).unwrap();
    let mut record = read(&vm).unwrap();
    record.state_bytes -= 4;
    let text = toml::to_string(&record).unwrap();
    std::fs::write(vm.dir.join(DIR).join(RECORD), text).unwrap();
    let e = format!("{:#}", open(&vm).err().unwrap());
    assert!(
        e.contains("its saved state is damaged (its end is not there)"),
        "{e}"
    );

    assert!(saved(&vm));
    assert!(discard(&vm).unwrap());
    assert!(!saved(&vm), "its next start boots it");
}

/// A disk that fills up while the state is written is why a suspend fails, not that QEMU then finds
/// its socket closed, and the guest runs on
#[test]
fn a_full_disk_is_why_a_save_fails() {
    let env = Env::new("suspend-full");
    let vm = vm(&env);
    let mut packing = Packing::start(&vm, &env.root, 0).unwrap();
    let socket = vm.state_socket();
    drop(crate::os::UnixStream::connect(&socket).unwrap());
    packing.joined().unwrap();
    let full = std::io::Error::from(std::io::ErrorKind::StorageFull);
    packing.thread = Some(std::thread::spawn(|| Err(packed::Unwritten(full).into())));
    let e = packing.end().unwrap_err();
    assert!(e.is::<packed::Unwritten>());
    assert!(
        format!("{e:#}").starts_with("write the state to the disk: "),
        "{e:#}"
    );
    assert!(!socket.exists());
}

/// A state a reims-ctl from before 2026-12-23 left, QEMU's stream as it is, still comes back: QEMU
/// reads its file. One of a reims-ctl newer than this is refused, and says that
#[test]
fn a_state_of_an_earlier_reims_ctl_still_comes_back() {
    let env = Env::new("suspend-earlier");
    let (vm, _, answer) = suspended(&env, "sus-earlier", json!({ "status": "completed" }));
    answer.unwrap();
    let dir = vm.dir.join(DIR);
    let keep = |version, state_bytes| {
        let record = Record {
            version,
            state_bytes,
            ..read(&vm).unwrap()
        };
        std::fs::write(dir.join(RECORD), toml::to_string(&record).unwrap()).unwrap();
    };
    std::fs::write(dir.join(STATE), MEMORY).unwrap();
    keep(RECORD_UNPACKED, MEMORY.len() as u64);
    let state = dir.join(STATE);
    let fake = Fake::new("sus-earlier-load", move |command, args| match command {
        "migrate-incoming" => {
            assert_eq!(file_of(args), state);
            None
        }
        "query-migrate" => Some(Ok(json!({ "status": "completed" }))),
        _ => None,
    });
    let s = open(&vm).unwrap();
    s.load_on(&mut fake.connect(), &vm, &[&GO]).unwrap();
    assert!(!saved(&vm));

    std::fs::rename(vm.dir.join(USED), &dir).unwrap();
    keep(RECORD_VERSION + 1, MEMORY.len() as u64);
    let e = format!("{:#}", open(&vm).err().unwrap());
    assert!(
        e.contains("a newer reims-ctl suspended it (record 4, and this one reads up to 3)"),
        "{e}"
    );
}

/// A state whose VM's disk changed since, or that is not as long as it was written, is refused,
/// and kept
#[test]
fn a_state_that_no_longer_fits_its_files_is_refused() {
    let env = Env::new("suspend-changed");
    let (vm, _, answer) = suspended(&env, "sus-changed", json!({ "status": "completed" }));
    answer.unwrap();
    std::fs::write(vm.disk(), "another system's writes").unwrap();
    let e = format!("{:#}", open(&vm).err().unwrap());
    assert!(e.contains("disk.img changed since t was suspended"), "{e}");
    std::fs::write(vm.dir.join(DIR).join(STATE), "half").unwrap();
    let e = format!("{:#}", open(&vm).err().unwrap());
    assert!(e.contains("has 4 bytes, not the "), "{e}");
    assert!(saved(&vm));
    assert!(discard(&vm).unwrap());
    assert!(!saved(&vm));
    assert!(!discard(&vm).unwrap(), "nothing left to discard");
}

/// A disk the VM's extra arguments give it is watched as its own are: a state is refused once it
/// changed. One its QEMU only reads may change
#[cfg(unix)]
#[test]
fn a_state_whose_extra_disk_changed_is_refused() {
    let env = Env::new("suspend-extra");
    let [work, reads] = ["my, work.qcow2", "reads.img"].map(|f| env.root.join(f));
    std::fs::write(&work, "work").unwrap();
    std::fs::write(&reads, "reads").unwrap();
    let escaped = work.to_string_lossy().replace(',', ",,");
    let more = [
        "-drive".to_string(),
        format!("if=none,id=work,file={escaped},format=qcow2"),
        "-drive".to_string(),
        format!("file={},if=none,id=reads,readonly=on", reads.display()),
    ];
    let done = json!({ "status": "completed" });
    let (vm, _, answer) = suspended_with(&env, "sus-extra", done, &more);
    answer.unwrap();
    let files = files_in(&vm.dir).unwrap();
    assert!(
        files.contains(&work) && !files.contains(&reads),
        "{files:?}"
    );
    std::fs::write(&reads, "another's writes").unwrap();
    assert!(open(&vm).is_ok());
    std::fs::write(&work, "another VM's writes").unwrap();
    let e = format!("{:#}", open(&vm).err().unwrap());
    assert!(
        e.contains("my, work.qcow2 changed since t was suspended"),
        "{e}"
    );
}

/// While a VM is suspended, its settings can't be saved, its snapshots wait and no script of
/// `command` starts it, each saying so with both ways on; once its state is given up, they go on
#[test]
fn what_would_change_a_suspended_vm_is_refused() {
    let env = Env::new("suspend-guards");
    let (vm, _, answer) = suspended(&env, "sus-guards", json!({ "status": "completed" }));
    answer.unwrap();
    let settings = std::fs::read(vm.dir.join(crate::vm::CONFIG_FILE)).unwrap();
    let mut changed = vm.clone();
    changed.config.cpus += 1;
    let cancel = AtomicBool::new(false);
    // A DMG, whose copy would replace the installer in the VM's directory.
    let dmg = env.root.join("x.dmg");
    let mut trailer = vec![0u8; 512];
    trailer[..4].copy_from_slice(b"koly");
    std::fs::write(&dmg, trailer).unwrap();
    let insert = crate::cli::set_installer(&mut vm.clone(), Some(dmg), &mut |_| {});
    let refusals = [
        insert.unwrap_err(),
        changed.save().unwrap_err(),
        crate::snapshot::take(&vm, None, &mut |_| {}, &cancel).unwrap_err(),
        crate::snapshot::restore(&vm, "one", &mut |_| {}, &cancel).unwrap_err(),
        crate::snapshot::refuse_waiting(&vm).unwrap_err(),
    ];
    for e in refusals {
        let e = format!("{e:#}");
        assert!(e.starts_with("t is suspended, and "), "{e}");
        assert!(e.contains("reims-ctl start t brings it back"), "{e}");
        assert!(e.contains("--discard-suspended"), "{e}");
    }
    let now = std::fs::read(vm.dir.join(crate::vm::CONFIG_FILE)).unwrap();
    assert!(now == settings);
    assert!(discard(&vm).unwrap());
    changed.save().unwrap();
}

/// The command a VM comes back with is the one it ran on, but for the host's USB devices, and for
/// what the start that brought it back once had added to it
#[test]
fn a_vm_comes_back_on_the_command_it_ran_on() {
    let args = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    let ran = [
        "-cpu",
        "Skylake,+invtsc,tsc-frequency=3800000000,model-id=X",
        "-device",
        "usb-host,id=usb-1,bus=xhci.0",
        "-device",
        "usb-kbd,bus=xhci.0",
        "-S",
        "-incoming",
        "defer",
        "-m",
        "8192",
    ];
    let kept = [
        "-cpu",
        "Skylake,+invtsc,model-id=X",
        "-device",
        "usb-kbd,bus=xhci.0",
        "-m",
        "8192",
    ];
    assert_eq!(cleaned(args(&ran)), args(&kept));
    assert_eq!(cleaned(args(&kept)), args(&kept), "as a boot runs it");
    assert!(refuse_command("t", &args(&kept)).is_ok());
    for lost in ["-snapshot", "if=none,file=/d.img,snapshot=on"] {
        assert!(refuse_command("t", &args(&["-m", "1", lost])).is_err());
    }
    // With the host's Wi-Fi, AirDrop's link on it too, or its Bluetooth, and what to do instead.
    for device in [
        "reims-wlan,id=wlan,netdev=wifi0",
        "reims-wlan,id=wlan,netdev=wifi0,awdl=/run/guests",
        "usb-reims-bt,id=bt",
    ] {
        let refused = refuse_command("t", &args(&["-device", device])).unwrap_err();
        let said = refused.to_string();
        assert!(said.contains("reims-ctl set t --wireless false"), "{said}");
    }
}

/// The QEMU a VM ran on is kept beside its state, its whole build's directory and its device's
/// option ROM, and the command names them there, by whichever name it named them; one kept
/// already, as a VM that was brought back runs on, stays
#[test]
#[cfg(unix)]
fn the_qemu_a_vm_ran_on_is_kept() {
    let env = Env::new("suspend-qemu");
    let vm = vm(&env);
    let root = std::fs::canonicalize(&env.root).unwrap();
    let build = root.join("qemu").join("1,2");
    std::fs::create_dir_all(build.join("bin")).unwrap();
    std::fs::create_dir_all(build.join("share")).unwrap();
    std::fs::write(build.join("bin/qemu"), "qemu").unwrap();
    std::fs::write(build.join("share/code.fd"), "code").unwrap();
    // It is about the build's links, soft and hard: CI's FAT disk leaves it out.
    assert!(crate::testenv::links(
        "code.fd",
        &build.join("share/link.fd")
    ));
    assert!(crate::testenv::links(&build, &root.join("qemu/current")));
    let rom = root.join("ReimsGraphics-1.rom");
    std::fs::write(&rom, "rom").unwrap();
    let args = vec![
        "-drive".to_string(),
        format!(
            "if=pflash,file={}/share/code.fd,readonly=on",
            root.join("qemu/current").display()
        ),
        "-device".to_string(),
        format!(
            "reims-graphics-pci,id=gfx,romfile={},connected=1",
            rom.display()
        ),
        "-pidfile".to_string(),
        format!("{}/qemu.pid", vm.dir.display()),
    ];
    let exe = build.join("bin/qemu");
    let dir = std::fs::canonicalize(&vm.dir).unwrap();
    let (made, synced) =
        crate::copy::without_reflinks(|| keep_qemu(&dir, &exe, args.clone()).unwrap());
    let (program, now) = made;
    let kept = dir.join(QEMU);
    assert_eq!(program, kept.join("build/bin/qemu"));
    // The one file copied, as the build is hard links, is on the disk before the suspend's record.
    let synced: Vec<_> = synced.into_iter().map(|s| s.path).collect();
    assert_eq!(synced, [kept.join("ReimsGraphics-1.rom")]);
    assert_eq!(
        now[1],
        format!(
            "if=pflash,file={}/build/share/code.fd,readonly=on",
            kept.display()
        )
    );
    assert_eq!(
        now[3],
        format!(
            "reims-graphics-pci,id=gfx,romfile={}/ReimsGraphics-1.rom,connected=1",
            kept.display()
        )
    );
    assert_eq!(now[5], args[5]);
    std::fs::remove_dir_all(root.join("qemu")).unwrap();
    std::fs::remove_file(&rom).unwrap();
    assert_eq!(std::fs::read(&program).unwrap(), b"qemu");
    assert_eq!(
        std::fs::read(kept.join("build/share/link.fd")).unwrap(),
        b"code"
    );
    assert_eq!(
        std::fs::read(kept.join("ReimsGraphics-1.rom")).unwrap(),
        b"rom"
    );
    let again = keep_qemu(&dir, &program, now.clone()).unwrap();
    assert_eq!(again, (program, now));
}

/// A build with symbolic links in it, to a file and to a folder, is kept whole on a file system that
/// takes none, each as what it leads to, last changed when that was; a link to a folder it is in,
/// which has no end so, is refused
#[test]
#[cfg(unix)]
fn a_build_s_links_are_kept_where_the_file_system_takes_none() {
    let env = Env::new("suspend-links");
    let build = env.root.join("build");
    std::fs::create_dir_all(build.join("lib")).unwrap();
    let lib = build.join("lib/libz.so.1");
    std::fs::write(&lib, "z").unwrap();
    let day = std::time::SystemTime::now() - Duration::from_secs(86400);
    let f = std::fs::OpenOptions::new().write(true).open(&lib).unwrap();
    f.set_modified(day).unwrap();
    // The file system of CI's FAT disk takes none to begin with, and so has none in a build.
    if !crate::testenv::links("libz.so.1", &build.join("lib/libz.so"))
        || !crate::testenv::links("lib", &build.join("lib64"))
    {
        return;
    }
    let kept = |turn: &steps::Turn| {
        let to = env.root.join("kept");
        let _ = std::fs::remove_dir_all(&to);
        turn.run(|| link_tree(&build, &to)).map(|()| to)
    };
    let mut refused = Vec::new();
    steps::refused_in_turn(kept, |to, step| {
        if !step.starts_with("symlink ") {
            return;
        }
        let to = to.unwrap();
        for name in [
            "lib/libz.so.1",
            "lib/libz.so",
            "lib64/libz.so.1",
            "lib64/libz.so",
        ] {
            assert_eq!(
                std::fs::read(to.join(name)).unwrap(),
                b"z",
                "{step}: {name}"
            );
            assert!(same_build(&to.join(name), &lib), "{step}: {name}");
        }
        let link = |name| std::fs::read_link(to.join(name)).is_ok();
        let links = (link("lib/libz.so"), link("lib64"));
        assert_eq!(links, (step != "symlink libz.so", step != "symlink lib64"));
        refused.push(step.to_owned());
    });
    refused.sort();
    assert_eq!(refused, ["symlink lib64", "symlink libz.so"]);

    assert!(crate::testenv::links("..", &build.join("lib/up")));
    let mut said = Vec::new();
    steps::refused_in_turn(kept, |to, step| {
        if step == "symlink up" {
            said.push(format!("{:#}", to.unwrap_err()));
        }
    });
    assert!(said[0].ends_with("leads to a folder it is in"), "{said:?}");
}

/// An arm64 VM's firmware and the configuration that firmware reads lie outside QEMU's build, where
/// an update puts others: both are kept with the QEMU, the command names them there, and a start
/// refuses a state whose firmware is gone. No start holds them for files the guest writes
#[test]
fn an_arm64_vm_s_firmware_is_kept() {
    let env = Env::new("suspend-firmware");
    let vm = vm(&env);
    let root = std::fs::canonicalize(&env.root).unwrap();
    let (exe, bios) = (root.join("qemu"), root.join("ambrosia,1.bin"));
    let config = root.join("Config-1.cpio");
    for f in [&exe, &bios, &config] {
        std::fs::write(f, f.file_name().unwrap().to_str().unwrap()).unwrap();
    }
    let args: Vec<String> = [
        BIOS,
        bios.to_str().unwrap(),
        "-device",
        &format!("loader,file={},addr=0x1,force-raw=on", escaped(&config)),
        "-device",
        "virtio-net-pci,netdev=net0,romfile=",
    ]
    .map(String::from)
    .to_vec();
    let dir = std::fs::canonicalize(&vm.dir).unwrap();
    let (program, now) = keep_qemu(&dir, &exe, args.clone()).unwrap();
    assert_eq!(program, exe, "a QEMU the user named stays where it is");
    let kept = dir.join(QEMU);
    let (kept_bios, kept_config) = (kept.join("ambrosia,1.bin"), kept.join("Config-1.cpio"));
    assert_eq!(now[1], kept_bios.to_str().unwrap());
    let loader = format!(
        "loader,file={},addr=0x1,force-raw=on",
        escaped(&kept_config)
    );
    assert_eq!((&now[3], &now[5]), (&loader, &args[5]));
    std::fs::remove_file(&bios).unwrap();
    std::fs::remove_file(&config).unwrap();
    assert_eq!(std::fs::read(&kept_bios).unwrap(), b"ambrosia,1.bin");
    assert_eq!(std::fs::read(&kept_config).unwrap(), b"Config-1.cpio");
    assert!(!super::files_of(&vm, &now).contains(&kept_config));

    let record = Record {
        program,
        args: now,
        ..record(&vm)
    };
    record.names_what_is_there().unwrap();
    std::fs::remove_file(&kept_bios).unwrap();
    let gone = format!("{:#}", record.names_what_is_there().unwrap_err());
    assert!(
        gone.contains("ambrosia,1.bin, is no longer there"),
        "{gone}"
    );
}

/// An x86-64 VM is suspended with KVM and an arm64 one on an x86-64 host, both on Linux alone; what
/// else runs a VM's CPU is refused, in the interface as at the command, and no menu has it
#[test]
fn what_runs_a_vm_s_cpu_decides_whether_it_is_suspended() {
    use crate::host::{Arch, Os};
    let env = Env::new("suspend-cpu");
    let x86 = vm(&env);
    let mut arm64 = x86.clone();
    arm64.config.profile = Profile::VmappleArm64;
    let on = |os, arch| Host { os, arch };
    let pc = on(Os::Linux, Arch::X86_64);
    for vm in [&x86, &arm64] {
        assert_eq!(unsaved_cpu(vm, pc), None);
        assert!(supported(vm, pc).is_ok());
        assert!(offered(vm.config.profile, pc));
        assert_eq!(known_refusal(vm, pc, false), None);
    }
    let others = [
        (&x86, on(Os::Windows, Arch::X86_64), "without KVM"),
        (&arm64, on(Os::Linux, Arch::Aarch64), "own arm64 CPU"),
        (&arm64, on(Os::Mac, Arch::Aarch64), "own arm64 CPU"),
    ];
    for (vm, host, why) in others {
        let told = known_refusal(vm, host, false).unwrap();
        assert!(told.starts_with("t runs ") && told.contains(why), "{told}");
        assert!(supported(vm, host).is_err());
        assert!(!offered(vm.config.profile, host));
    }
}

/// A suspended VM whose kept QEMU is not the installed one is said to be on the older build, with
/// the way to the new one; not while they are the same build, linked or copied, nor for a VM that
/// has none kept or is not suspended
#[test]
fn a_vm_suspended_on_an_older_build_says_so() {
    let env = Env::new("suspend-old");
    let vm = vm(&env);
    let build = env.root.join("qemu");
    std::fs::create_dir_all(build.join("bin")).unwrap();
    let installed = build.join("bin").join(vm.config.profile.qemu_binary());
    std::fs::write(&installed, "one").unwrap();
    assert_eq!(kept_build(&vm), None);
    keep_qemu(&vm.dir, &installed, Vec::new()).unwrap();
    assert_eq!(kept_build(&vm), None, "neither suspended nor running");
    suspended_on(&vm.dir, &[]);
    let kept = kept_build(&vm).unwrap();
    assert!(same_build(&kept, &installed));

    // An update puts another file in its place.
    std::fs::remove_file(&installed).unwrap();
    std::fs::write(&installed, "another").unwrap();
    assert!(!same_build(&kept, &installed));
    // One of the same size, of another time.
    std::fs::write(&installed, "two").unwrap();
    let day = std::fs::metadata(&kept).unwrap().modified().unwrap() + Duration::from_secs(86400);
    let f = (std::fs::OpenOptions::new().write(true).open(&installed)).unwrap();
    f.set_modified(day).unwrap();
    assert!(!same_build(&kept, &installed));
    let said = left_by_an_update(&vm).unwrap();
    assert!(
        said.starts_with("t is still on the reims-vgpu it was suspended with")
            && said.ends_with("start it, shut down macOS in it once, and start it again."),
        "{said}"
    );
}

/// A VM that was brought back is suspended and brought back again, and again: what it runs on is
/// kept through all of them, for a QEMU of reims-ctl's and for one the user named, of which only
/// the device's option ROM is. A state that names a file that is gone is refused, by the suspend
/// that would leave it and by the start that would run on it
#[test]
#[cfg(unix)]
fn a_vm_is_suspended_and_brought_back_again_and_again() {
    for named in [false, true] {
        let env = Env::new("suspend-again");
        let vm = vm(&env);
        let dir = std::fs::canonicalize(&vm.dir).unwrap();
        let root = std::fs::canonicalize(&env.root).unwrap();
        let build = root.join("build");
        std::fs::create_dir_all(build.join("bin")).unwrap();
        let mut exe = match named {
            false => build.join("bin/qemu"),
            true => root.join("my-qemu"),
        };
        std::fs::write(&exe, "qemu").unwrap();
        let rom = root.join("ReimsGraphics-1.rom");
        std::fs::write(&rom, "rom").unwrap();
        let mut args = vec![
            "-drive".to_string(),
            format!("file={}/disk.img,if=none", dir.display()),
            "-device".to_string(),
            format!("reims-graphics-pci,romfile={},displays=4", rom.display()),
        ];
        for round in 0..3 {
            let (program, now) = keep_qemu(&vm.dir, &exe, args).unwrap();
            let fake = Fake::new("sus-again", |command, _| match command {
                "query-migrate" => Some(Ok(json!({ "status": "completed" }))),
                _ => None,
            });
            let record = Record {
                program,
                args: now,
                ..record(&vm)
            };
            save(
                &mut fake.connect(),
                &vm,
                record.clone(),
                &mut |_| {},
                &AtomicBool::new(false),
                &|| false,
            )
            .unwrap();
            if round == 0 {
                // An update of reims-ctl takes both away.
                std::fs::remove_file(&rom).unwrap();
                std::fs::remove_dir_all(&build).unwrap();
            }
            let s = open(&vm).unwrap();
            assert!(files_named(&s.args()).iter().all(|f| f.is_file()));
            assert_eq!(files_named(&s.args()).len(), 2);
            let fake = Fake::new("sus-again-load", |command, _| match command {
                "query-migrate" => Some(Ok(json!({ "status": "completed" }))),
                _ => None,
            });
            s.load_on(&mut fake.connect(), &vm, &[&GO]).unwrap();
            std::fs::remove_dir_all(vm.dir.join(USED)).unwrap();
            (exe, args) = (s.program(), s.args());
        }

        let kept = dir.join(QEMU).join("ReimsGraphics-1.rom");
        assert!(runs_on(&dir.join(QEMU), &exe, &args));
        let lost = Record {
            program: exe,
            args: cleaned(args),
            ..record(&vm)
        };
        assert!(lost.names_what_is_there().is_ok());
        // A suspend that fails, or whose VM runs on, leaves what the VM runs on.
        let_go_of_kept(&vm, runs_on(&dir.join(QEMU), &lost.program, &lost.args));
        assert!(kept.is_file(), "{}", kept.display());
        // The state is whole, and a start refuses it once a file it names is gone.
        let fake = Fake::new("sus-again-whole", |command, _| match command {
            "query-migrate" => Some(Ok(json!({ "status": "completed" }))),
            _ => None,
        });
        save(
            &mut fake.connect(),
            &vm,
            lost.clone(),
            &mut |_| {},
            &AtomicBool::new(false),
            &|| false,
        )
        .unwrap();
        assert!(open(&vm).is_ok());
        std::fs::remove_file(&kept).unwrap();
        let e = format!("{:#}", open(&vm).err().unwrap());
        assert!(e.contains(": a file it ran on, "), "{e}");
        assert!(saved(&vm), "a refused state is kept");
        std::fs::remove_dir_all(dir.join(DIR)).unwrap();
        let fake = Fake::new("sus-again-lost", |command, _| match command {
            "query-migrate" => Some(Ok(json!({ "status": "completed" }))),
            _ => None,
        });
        let e = save(
            &mut fake.connect(),
            &vm,
            lost,
            &mut |_| {},
            &AtomicBool::new(false),
            &|| false,
        )
        .unwrap_err();
        assert!(
            format!("{e:#}").contains("t was not suspended, and runs on: a file it ran on, "),
            "{e:#}"
        );
        assert!(!saved(&vm));
        let_go_of_kept(&vm, false);
        assert!(!dir.join(QEMU).exists());
    }
}

/// A QEMU that a script beside it ran by `exec` is suspended with the script's name, however often:
/// the way back runs the kept script, which runs the kept QEMU as it ran, once an update has taken
/// both away. One started with no note, as by an older reims-ctl, or by a program elsewhere, has none
#[test]
#[cfg(target_os = "linux")]
fn a_vm_a_script_started_comes_back_by_the_script() {
    let env = Env::new("suspend-script");
    let vm = vm(&env);
    let kept = std::fs::canonicalize(&vm.dir).unwrap().join(QEMU);
    let bin = std::fs::canonicalize(&env.root).unwrap().join("1/bin");
    std::fs::create_dir_all(&bin).unwrap();
    // By a link to its build, as the installer's `current` is, where the disk takes one.
    let current = env.root.join("current");
    let through = match crate::testenv::links("1", &current) {
        true => current,
        false => env.root.join("1"),
    };
    let mut exe = sh_as_qemu(&bin);
    let script = "#!/bin/sh\nexec \"${0%/*}/qemu\" \"$@\"\n";
    crate::testenv::program(&bin.join("start"), script);
    let mut program = through.join("bin/start");
    let elsewhere = env.root.join("start");
    std::fs::write(&elsewhere, script).unwrap();
    let pidfile = vm.pidfile().to_str().unwrap().to_owned();
    let runs = "echo $$ > \"$0\"; while [ -e \"$0\" ]; do sleep 0.1; done";
    let mut args = vec!["-c".to_owned(), runs.to_owned(), pidfile];
    let ran = |program: &Path, args: &[String], noted: Option<&Path>| {
        let mut cmd = std::process::Command::new(program);
        cmd.args(args).env_remove(STARTED);
        if let Some(noted) = noted {
            note_program(&mut cmd, noted);
        }
        runtime::writes_its_pid(&mut cmd, &vm.pidfile())
    };
    let end = |mut qemu: std::process::Child| {
        std::fs::remove_file(vm.pidfile()).unwrap();
        qemu.wait().unwrap();
    };
    for noted in [
        None,
        Some(&*elsewhere),
        Some(&*exe),
        Some(Path::new("qemu")),
    ] {
        let qemu = ran(&program, &args, noted);
        assert_eq!(noted_script(qemu.id() as i32), None, "{noted:?}");
        end(qemu);
    }
    for round in 0..3 {
        let qemu = ran(&program, &args, Some(&program));
        let pid = qemu.id() as i32;
        let (now, with) = running_command(pid).unwrap();
        assert_eq!(now, exe, "round {round}");
        let script = script_of(pid, &now);
        let (qemu_kept, with) = keep_qemu(&vm.dir, &now, with).unwrap();
        let record = Record {
            script: script.map(|s| qemu_kept.with_file_name(s)),
            program: qemu_kept,
            args: with,
            ..record(&vm)
        };
        end(qemu);
        let _ = std::fs::remove_dir_all(env.root.join("1"));
        let dir = vm.dir.join(DIR);
        let saved = Saved { record, dir };
        assert_eq!(saved.script(), Some(kept.join("build/bin/start")));
        (program, exe, args) = (saved.script().unwrap(), saved.program(), saved.args());
        let back = ran(&program, &args, Some(&program));
        assert!(saved.runs(back.id() as i32));
        end(back);
    }
}

/// A VM started with its installer still has it once it is ejected, until its next start: the
/// refusal names the installer and what to do, whether the settings still have it or not.
#[test]
fn a_suspend_with_the_installer_attached_says_how_to_take_it_out() {
    let env = Env::new("suspend-installer");
    let mut vm = vm(&env);
    let q = vm.config.q35.as_mut().unwrap();
    q.installer = Some("/isos/BaseSystem.img".into());
    let ctx = crate::qemu::tests::ctx(Host::current());
    let ran = crate::qemu::invocation(&vm, &ctx).unwrap().args;
    let e = format!("{:#}", refuse_command("t", &ran).unwrap_err());
    assert_eq!(
        e,
        "t runs with its installer, which goes at a start after it is ejected: once macOS is \
         installed, eject it (reims-ctl eject t) if you have not yet, then stop and start t, and \
         suspend it then"
    );
    // A disk of the user's own that loses its writes is still named as one.
    let own = ["-drive", "id=scratch,file=/x,snapshot=on"].map(String::from);
    let e = format!("{:#}", refuse_command("t", &own).unwrap_err());
    assert!(e.contains("whose writes are lost"), "{e}");
}

/// A suspend asks for the guest's RAM and 2 GiB beside it, naming both figures where the disk
/// has less, and refuses a USB disk, which it would pull out of the guest
#[test]
fn a_suspend_is_refused_without_room_or_with_a_usb_disk() {
    let env = Env::new("suspend-room");
    let mut vm = vm(&env);
    vm.config.memory_mib = 8192;
    let on = |fs| crate::create::tests::on_file_system(&[(&env.root, fs)]);
    let exfat = on("exfat");
    assert!(room(&vm, 10 << 30).is_ok());
    let e = format!("{:#}", room(&vm, 9 << 30).unwrap_err());
    assert!(e.contains("can take 10.7 GB on the disk"), "{e}");
    assert!(e.contains("which has 9.7 GB free"), "{e}");
    assert!(room(&vm, (10 << 30) - 1).is_err());
    // On FAT, which holds no file as large, whatever is free.
    drop(exfat);
    let _fat = on("vfat");
    let e = format!("{:#}", room(&vm, u64::MAX).unwrap_err());
    let why = "is on a FAT file system (vfat), which holds no file of 4 GB or more, and the memory \
               of t can take 10.7 GB there: shut it down instead (reims-ctl stop t)";
    assert!(e.ends_with(why), "{e}");

    #[cfg(not(windows))]
    {
        let mut stick = crate::usb::HostDevice {
            vendor: 0x781,
            product: 0x5581,
            port: "1-2".into(),
            bus: 1,
            address: 3,
            name: "Stick".into(),
            kinds: vec!["storage"],
            held: false,
            serial: None,
            holds: None,
        };
        let devices = |d: &crate::usb::HostDevice| [d.clone()];
        assert!(
            refuse_usb_storage(&vm, &devices(&stick)).is_ok(),
            "the host's"
        );
        vm.config.usb = vec![crate::vm::UsbDevice {
            id: "0781:5581".into(),
            port: None,
            name: String::new(),
            serial: None,
        }];
        let e = format!(
            "{:#}",
            refuse_usb_storage(&vm, &devices(&stick)).unwrap_err()
        );
        assert!(
            e.contains("Stick") && e.contains("--remove 0781:5581"),
            "{e}"
        );
        stick.kinds = vec!["keyboard"];
        assert!(refuse_usb_storage(&vm, &devices(&stick)).is_ok());
    }
}
