//! The settings `reims-ctl set` saves and those `create` takes, by the command line's own list of
//! them: a value that a start refuses is refused by `set`, and one that a create refuses is refused
//! before it downloads or makes anything. A setting added to the command line has no values in
//! [`values`], and fails the tests until it has.

use super::*;
use crate::host::{Arch, Os};
use crate::restore::{Request, Restored, Restorer};
use std::cell::Cell;
use std::sync::atomic::AtomicBool;

/// Values for `argument` of `set` and `create`: some that a person gives, the first and the last
/// that are allowed where there are such, and some that no VM can have. "true" for one that takes
/// none stands for the flag alone, and "" gives the argument no value to try, as it is no setting
/// of the VM's.
fn values(argument: &str) -> &'static [&'static str] {
    match argument {
        "cpus" => &["0", "1", "3", "4", "16", "17", "256", "257", "4294967295"],
        "threads_per_core" => &["1", "2"],
        "memory" => &[
            "0", "512M", "2047M", "2G", "3G", "8GB", "1T", "900000T", "-1", "lots",
        ],
        "graphics" => &["reims-vgpu", "vmware-svga", "virtio"],
        "displays" => &["0", "1", "2", "4", "5", "99"],
        "resolution" => &[
            "auto",
            "1920x1080",
            "1920x1080,2560x1440",
            "1x1",
            "0x0",
            "99999x99999",
            "16:9",
            "wide",
            "",
        ],
        "borderless" | "logs" | "audio" | "wireless" => &["true", "false"],
        "network" => &["true", "false", "bridged", "nat"],
        "refresh_rate" => &["auto", "60", "59.94", "144", "0", "-60", "NaN", "100000"],
        "gpu" => &["auto", "/no/such/driver.json"],
        "ssh_port" => &["0", "22", "2222", "65535", "65536"],
        "forwards" => &[
            "none",
            "2222:22",
            "8080:80",
            "0:80",
            "80:0",
            "udp:53:53",
            "x",
        ],
        "mac" => &[
            "52:54:00:12:34:56",
            "01:00:5e:00:00:01",
            "00:00:00:00:00:00",
            "ff:ff:ff:ff:ff:ff",
            "52:54:00",
            "",
        ],
        // set's alone
        "disk_controller" => &["ahci", "nvme", "virtio", "ide"],
        "log_level" => &["info", "debug", "warn,present=trace"],
        "audio_backend" => &["auto", "pipewire", "none", "oss", "no such one"],
        "webcam" => &["off"],
        "audio_input" | "audio_output" => &["off", "default", "alsa.mic", "alsa.out", "none"],
        "serial" => &["new", "C02ABCDEFGHJ", "a,b", "lower case", ""],
        "stop_timeout" => &["0", "90", "18446744073709551615"],
        "extra_args" => &["", "-device usb-kbd", "-m", "'unended"],
        "env" => &["A=b", "A=", "=b", "A", "A B=c", "REIMS_VGPU_LOG=x"],
        // create's alone
        "name_pos" | "name" => &["a", "a/b", ".."],
        "dir" => &["DIR/vms/other", "DIR/theirs", "DIR/file", "<name>"],
        "disk_size" => &[
            "0", "1M", "1G", "31G", "32G", "64G", "128G", "1359G", "1360G", "16T", "900000T", "big",
        ],
        "disk" => &["DIR/file", "DIR", "DIR/none.img"],
        "disk_mode" => &["copy", "in-place", "move"],
        "macos" => &["tahoe", "10.15", "list", ""],
        "prev_lang" => &["en-US:0", "no such one"],
        "installer" => &["DIR/file", "DIR", "DIR/none.dmg"],
        "ipsw" => &["latest", "DIR/none.ipsw"],
        "opencore" => &["DIR/file", "DIR/none.qcow2"],
        "offline" | "headless" | "start" => &[],
        other => panic!("give values(\"{other}\") some of its own"),
    }
}

/// The arguments of the subcommand `command`, but for the VM's name for `set`, with their flags.
fn arguments(command: &str) -> Vec<(String, String)> {
    let mut cli = Cli::command();
    cli.build();
    let command = cli.find_subcommand(command).unwrap();
    (command.get_arguments())
        .filter(|a| !["help", "version"].contains(&a.get_id().as_str()))
        .filter(|a| !(a.get_id() == "name" && a.get_long().is_none()))
        .map(|a| {
            let flag = a.get_long().map(|l| format!("--{l}")).unwrap_or_default();
            (a.get_id().to_string(), flag)
        })
        .collect()
}

/// Each argument of `command` with each of its values, as words of a command line. `DIR` in one is
/// `dir`.
fn given(command: &str, dir: &Path) -> Vec<(String, Vec<String>)> {
    let mut all = Vec::new();
    for (argument, flag) in arguments(command) {
        for value in values(&argument) {
            let value = value.replace("DIR", &dir.to_string_lossy());
            // One word, as a value may begin with a dash; a create's name is a word of its own.
            all.push((
                argument.clone(),
                vec![match flag.as_str() {
                    "" => value,
                    flag => format!("{flag}={value}"),
                }],
            ));
        }
    }
    all
}

/// The hosts a VM of `profile` runs on.
fn hosts(profile: Profile) -> Vec<Host> {
    [
        (Os::Linux, Arch::X86_64),
        (Os::Windows, Arch::X86_64),
        (Os::Linux, Arch::Aarch64),
        (Os::Mac, Arch::Aarch64),
    ]
    .map(|(os, arch)| Host { os, arch })
    .into_iter()
    .filter(|h| Profile::supported_on(*h).contains(&profile))
    .collect()
}

/// What the test's QEMU has.
const BACKENDS: [&str; 2] = ["pipewire", "none"];

/// `vm` once `set` saved `words` of its command line, or the refusal.
fn once_set(vm: &Vm, words: &[&[String]], host: Host) -> Result<Vm> {
    let line = ["reims-ctl", "set", "t"].into_iter().map(str::to_owned);
    let line = line.chain(words.iter().flat_map(|w| w.iter().cloned()));
    let Some(Cmd::Set(a)) = Cli::try_parse_from(line)?.command else {
        unreachable!()
    };
    let gpu = a.settings.gpu.as_deref().map(resolve_gpu).transpose()?;
    let device = |name: &str| crate::os::PinnableDevice {
        name: name.into(),
        description: format!("The {name}"),
    };
    let devices = |_: &Option<String>, _| crate::os::PinnableDevices {
        inputs: vec![device("alsa.mic")],
        outputs: vec![device("alsa.out")],
        missing_tool: None,
    };
    let mut vm = vm.clone();
    let backends = BACKENDS.map(str::to_owned);
    apply_set(&mut vm, &a, gpu, &backends, host, &devices)?;
    vm.config.check()?;
    Ok(vm)
}

/// What a start of `vm` on `host` refuses of its settings, by each of its looks at them, but for
/// what it refuses of the test's own host.
fn refused_at_start(vm: &Vm, host: Host) -> Vec<String> {
    let backends = BACKENDS.map(str::to_owned);
    let looks = [
        runtime::preflight(vm, host),
        runtime::refuse_no_backend(vm, &backends),
        crate::qemu::invocation(vm, &crate::qemu::tests::ctx(host)).map(|_| ()),
    ];
    (looks.into_iter())
        .filter_map(|look| look.err().map(|e| format!("{e:#}")))
        .collect()
}

/// A VM of `profile` in `dir`, on the default graphics or `graphics`, with each file it needs.
fn vm_of(dir: &Path, profile: Profile, graphics: Option<vm::Graphics>) -> Vm {
    std::fs::create_dir_all(dir).unwrap();
    let machine = match profile {
        Profile::Q35X86_64 => {
            "[q35]\nopencore = \"opencore.img\"\nopencore_format = \"raw\"\n\
             firmware_code = \"OVMF_CODE.fd\"\nfirmware_vars = \"OVMF_VARS.fd\"\n"
        }
        Profile::VmappleArm64 => "[vmapple]\naux = \"aux.img\"\necid = \"0x1234\"\n",
    };
    let text = format!(
        "name = \"t\"\nprofile = \"{}\"\ncpus = 4\nmemory_mib = 8192\ndisk = \"disk.img\"\n\
         disk_format = \"raw\"\n[network]\nmac = \"52:54:00:aa:bb:cc\"\n{machine}",
        profile.id()
    );
    std::fs::write(dir.join(vm::CONFIG_FILE), text).unwrap();
    let mut made = Vm::load(dir).unwrap();
    made.config.graphics = graphics;
    for file in made.files() {
        std::fs::write(file, b"a file").unwrap();
    }
    made
}

/// Nothing `set` saves is refused by the VM's next start, whatever is set after it: each setting's
/// values alone, on each kind of VM and host, then each two of the values that are saved.
#[test]
fn a_start_refuses_nothing_that_set_saved() {
    let env = crate::testenv::Env::new("set-start");
    // A start of a bridged VM is refused only where the host is not set up for one.
    crate::testenv::bridging_host(&env);
    env.set("REIMS_CTL_QEMU", env.root.join("none/qemu-system-x86_64"));
    let given = given("set", &env.root);
    let mut bad = std::collections::BTreeSet::new();
    let kinds = [
        (Profile::Q35X86_64, None),
        (Profile::Q35X86_64, Some(vm::Graphics::VmwareSvga)),
        (Profile::VmappleArm64, None),
    ];
    for (n, (profile, graphics)) in kinds.into_iter().enumerate() {
        let vm = vm_of(&env.root.join(format!("vm{n}")), profile, graphics);
        for (nth, host) in hosts(profile).into_iter().enumerate() {
            let before = refused_at_start(&vm, host);
            let mut look = |set: &Vm, words: &str| {
                let now = refused_at_start(set, host);
                for e in now.into_iter().filter(|e| !before.contains(e)) {
                    bad.insert(format!("{profile:?} on {:?}: set {words}: {e}", host.os));
                }
            };
            let mut saved = Vec::new();
            for (argument, words) in &given {
                if let Ok(set) = once_set(&vm, &[words], host) {
                    look(&set, &words.join(" "));
                    saved.push((argument, words, set));
                }
            }
            assert!(saved.len() > 40, "{}", saved.len());
            // Ten thousand pairs a host, which take seconds: on one.
            if nth > 0 {
                continue;
            }
            for (first, words, set) in &saved {
                for (_, more, _) in saved.iter().filter(|(second, ..)| second != first) {
                    if let Ok(both) = once_set(set, &[more], host) {
                        look(
                            &both,
                            &format!("{} then {}", words.join(" "), more.join(" ")),
                        );
                    }
                }
            }
        }
    }
    assert!(bad.is_empty(), "{} findings: {bad:#?}", bad.len());
}

/// A restorer whose IPSW is downloaded, and whose restore makes the files of one.
#[derive(Default)]
struct Restores {
    downloaded: Cell<bool>,
}

impl crate::ipsw::Source for Restores {
    fn find(&self, want: &str, _: &mut dyn FnMut(&str)) -> Result<crate::ipsw::Found> {
        if crate::ipsw::is_path(want) {
            return crate::ipsw::here(want);
        }
        Ok(crate::ipsw::Found::Download {
            entry: reims_restore::catalog::Entry {
                version: "27.2.1".into(),
                build: "26B131".into(),
                url: "https://updates.cdn-apple.com/x/a.ipsw".into(),
                sha1: None,
                size: None,
            },
            total: 1 << 20,
            have: 0,
        })
    }

    fn download(
        &self,
        _: &reims_restore::catalog::Entry,
        _: &mut dyn FnMut(&str),
        _: &AtomicBool,
    ) -> Result<PathBuf> {
        self.downloaded.set(true);
        Ok("a.ipsw".into())
    }
}

impl Restorer for Restores {
    fn ipsws(&self) -> &dyn crate::ipsw::Source {
        self
    }

    fn restore(&self, r: &Request, _: &mut dyn FnMut(&str), _: &AtomicBool) -> Result<Restored> {
        for file in ["disk.img", "aux.img", "config.cpio"] {
            std::fs::write(r.dir.join(file), b"restored").unwrap();
        }
        Ok(Restored {
            ecid: 1,
            version: "27.2.1".into(),
            build: "26B131".into(),
        })
    }
}

/// A create that refuses a value refuses it before it downloads macOS, which can take an hour, and
/// before it makes a file of the VM's: each value of each of its arguments, beside those of `base`,
/// on a Linux host of `arch`.
fn a_create_refuses_a_value_before_it_downloads(base: &[&str], arch: Arch) {
    let env = crate::testenv::Env::new("create-values");
    let root = env.root.clone();
    let bin = root.join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    env.set("REIMS_CTL_QEMU", bin.join("qemu-system-x86_64"));
    // Ones that don't run: a disk is then what its first bytes say.
    for img in ["qemu-img", "qemu-img.exe"] {
        std::fs::write(bin.join(img), b"").unwrap();
    }
    for file in ["file", "downloaded.img"] {
        std::fs::write(root.join(file), b"a file").unwrap();
    }
    std::fs::create_dir_all(root.join("theirs")).unwrap();
    std::fs::write(root.join("theirs/file"), b"theirs").unwrap();
    // reims-util downloads macOS, which it writes down, and makes an OpenCore image.
    let downloaded = root.join("downloaded");
    let made = root.join("made.qcow2");
    let image = crate::opencore::tests::image(crate::opencore::tests::plist("").as_bytes());
    std::fs::write(&made, crate::opencore::tests::qcow2(&image)).unwrap();
    let word = crate::testenv::sh;
    let installer = serde_json::json!({"event": "done", "result": {
        "title": "macOS Tahoe 26", "image": root.join("downloaded.img") } });
    let script = format!(
        "#!/bin/sh\nif [ \"$2\" = opencore ]; then\n\
         while [ \"$1\" != -o ]; do shift; done\ncp {made} \"$2\"\nd=$(dirname \"$2\")\n\
         : >\"$d/OVMF_CODE.fd\"\n: >\"$d/OVMF_VARS.fd\"\n\
         echo '{{\"event\":\"done\",\"result\":{{}}}}'\n\
         elif [ \"$3\" = list ]; then echo '{{\"event\":\"done\",\"result\":[]}}'\n\
         else\n: >{downloaded}\nprintf '%s\\n' {installer}\n\
         fi\n",
        made = word(&made),
        downloaded = word(&downloaded),
        installer = crate::testenv::sh_text(&installer.to_string()),
    );
    env.set(
        "REIMS_CTL_UTIL",
        crate::testenv::program(&root.join("reims-util"), &script),
    );
    let host = Host {
        os: Os::Linux,
        arch,
    };
    let mut bad = Vec::new();
    let mut refused = 0;
    let nothing = (String::new(), Vec::new());
    for (argument, words) in std::iter::once(&nothing).chain(&given("create", &root)) {
        let flag = words.first().and_then(|w| w.split_once('=')).map(|w| w.0);
        let mut line = vec!["reims-ctl".to_string(), "create".into()];
        if !["name", "name_pos"].contains(&argument.as_str()) {
            line.push("t".into());
        }
        let other = |b: &&&str| flag.is_none_or(|f| !b.starts_with(&format!("{f}=")));
        line.extend(base.iter().filter(other).map(|b| b.to_string()));
        line.extend(words.iter().cloned());
        let _ = std::fs::remove_file(&downloaded);
        vm::Registry::default().save().unwrap();
        for dir in ["vms", "data"] {
            let _ = std::fs::remove_dir_all(root.join(dir));
        }
        let restores = Restores::default();
        let mut said = Vec::new();
        let done = Cli::try_parse_from(&line)
            .map_err(anyhow::Error::from)
            .and_then(|cli| match cli.command {
                Some(Cmd::Create(a)) => spec_given(&a),
                _ => unreachable!(),
            })
            .and_then(|spec| {
                let say = &mut |s: &str| said.push(s.to_string());
                let go = &AtomicBool::new(false);
                let create = || create::create_with(spec, host, say, &restores, go);
                reims_restore::sys::steps::without_syncs(create)
            });
        let line = line[2..].join(" ");
        match done {
            Ok(_) => {}
            Err(e) if argument.is_empty() => panic!("{line}: {e:#}"),
            Err(e) => {
                refused += 1;
                if restores.downloaded.get() || downloaded.exists() {
                    bad.push(format!("{line}: after the download: {e:#}"));
                } else if said.iter().any(|s| s.starts_with("creating")) {
                    bad.push(format!("{line}: after {said:?}: {e:#}"));
                }
            }
        }
    }
    assert!(refused > 30, "{refused}");
    assert!(bad.is_empty(), "{} findings: {bad:#?}", bad.len());
}

/// [`a_create_refuses_a_value_before_it_downloads`], for an arm64 VM and an x86-64 one on each
/// graphics.
mod a_create_refuses_a_value {
    use super::{Arch, a_create_refuses_a_value_before_it_downloads as before_it_downloads};

    #[test]
    fn of_an_arm64_vm() {
        before_it_downloads(&["--ipsw=latest"], Arch::Aarch64);
    }
    #[test]
    fn of_an_x86_64_vm() {
        before_it_downloads(&["--macos=tahoe"], Arch::X86_64);
    }
    #[test]
    fn of_a_vm_on_vmware_svga() {
        before_it_downloads(&["--macos=tahoe", "--graphics=vmware-svga"], Arch::X86_64);
    }
}
