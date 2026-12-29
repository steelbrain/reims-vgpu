use super::*;
use std::fs;
use std::os::unix::fs::{PermissionsExt, symlink};

/// A host of the test's own under `root`, with folders for its units and its sockets.
fn files(root: &Path) -> Files {
    for folder in ["units", "run", "class", "state dir", "systemd"] {
        fs::create_dir_all(root.join(folder)).unwrap();
    }
    let (programs, units) = (root.join("lib exec"), root.join("units"));
    let service = |name, socket| Service::new(name, &programs, &units, root.join(socket));
    Files {
        bluetooth: service(NAME, "run/guests"),
        airdrop: service(airdrop::NAME, "run/airdrop-guests"),
        airdrop_kept: ["private/airdrop", "airdrop"].map(|p| root.join(p)),
        listeners: root.join("run/unix"),
        state: root.join("state dir"),
        controllers: root.join("class"),
        systemd: root.join("systemd"),
    }
}

/// An adapter is a controller of a device's own. The virtual one the service gives the host, a
/// controller's links and another device's entry are none.
#[test]
fn an_adapter_is_a_real_controller() {
    let env = crate::testenv::Env::new("bluetooth-adapter");
    let files = files(&env.root);
    let node = |path: &str, name: &str| {
        let node = env.root.join(path);
        fs::create_dir_all(&node).unwrap();
        symlink(node, files.controllers.join(name)).unwrap();
    };
    assert!(!files.has_adapter());
    node("devices/virtual/bluetooth/hci1", "hci1");
    node("devices/pci/usb1/hci0/hci0:12", "hci0:12");
    node("devices/pci/usb1/other", "hcix");
    assert!(!files.has_adapter());
    node("devices/pci/usb1/bluetooth/hci0", "hci0");
    assert!(files.has_adapter());
    let none = Files {
        controllers: env.root.join("nowhere"),
        ..files
    };
    assert!(!none.has_adapter());
}

/// The address a VM is given is the adapter's the service takes: the one it wrote down where that is
/// there, or else the first by index, whatever a virtual controller's is; and none where an adapter
/// that says no address may be the one written down.
#[test]
fn the_shared_address_is_the_adapters_the_service_takes() {
    let env = crate::testenv::Env::new("bluetooth-shared");
    let files = files(&env.root);
    let node = |path: &str, name: &str| {
        let node = env.root.join(path).join(name);
        fs::create_dir_all(&node).unwrap();
        symlink(node, files.controllers.join(name)).unwrap();
    };
    let address = |last: u16| Address::new([2, 0, 0, 0, 0, u8::try_from(last).unwrap()]);
    let shared = || files.shared_address(&address);
    assert_eq!(shared(), None);
    node("devices/virtual/bluetooth", "hci1");
    assert_eq!(shared(), None);
    node("devices/pci/usb1", "hci10");
    node("devices/pci/usb2", "hci2");
    assert_eq!(shared(), address(2));
    let taken = files.state.join(ADAPTER);
    fs::write(&taken, "02:00:00:00:00:0a\n").unwrap();
    assert_eq!(shared(), address(10));
    // Gone, or the virtual one's, or none.
    for gone in ["02:00:00:00:00:0b\n", "02:00:00:00:00:01\n", "none"] {
        fs::write(&taken, gone).unwrap();
        assert_eq!(shared(), address(2), "{gone}");
    }
    assert_eq!(files.shared_address(&|_| None), None);
    let silent = |i| address(i).filter(|_| i != 10);
    assert_eq!(files.shared_address(&silent), address(2));
    fs::write(&taken, "02:00:00:00:00:0a\n").unwrap();
    assert_eq!(files.shared_address(&silent), None);
}

/// A guest has advertising sets as the service wrote down of the adapter it shares, where the
/// service installed is the one this install carries: an older one tells a guest of none.
#[test]
fn the_guests_sets_are_the_services_word() {
    let env = crate::testenv::Env::new("bluetooth-sets");
    let files = files(&env.root);
    let node = env.root.join("devices/pci/usb1/hci3");
    fs::create_dir_all(&node).unwrap();
    symlink(node, files.controllers.join("hci3")).unwrap();
    let address = |last: u16| Address::new([2, 0, 0, 0, 0, u8::try_from(last).unwrap()]);
    let carried = env.root.join("carried");
    fs::write(&carried, "new").unwrap();
    let leaves = |carried: Option<&Path>| files.leaves_sets_with(&address, carried, 1000);
    // Nothing installed, or an older service, whatever is written there.
    let sets = files.state.join(SETS);
    fs::write(&sets, "02:00:00:00:00:03 11\n").unwrap();
    assert!(!leaves(Some(&carried)));
    let part = files.bluetooth_part(1000, 3);
    fs::create_dir_all(files.bluetooth.program.parent().unwrap()).unwrap();
    fs::write(&files.bluetooth.program, "old").unwrap();
    fs::write(&files.bluetooth.socket_unit, &part.socket_text).unwrap();
    fs::write(&files.bluetooth.service_unit, &part.service_text).unwrap();
    assert!(!leaves(Some(&carried)));
    // This install's, by what it wrote of its adapter.
    fs::write(&files.bluetooth.program, "new").unwrap();
    assert!(leaves(Some(&carried)) && !leaves(None));
    for (word, has) in [
        ("02:00:00:00:00:03 1\n", true),
        ("02:00:00:00:00:03 0\n", false),
        ("02:00:00:00:00:04 11\n", false),
    ] {
        fs::write(&sets, word).unwrap();
        assert_eq!(leaves(Some(&carried)), has, "{word}");
    }
    // It has not taken an adapter yet, as after it was removed and installed again.
    fs::remove_file(&sets).unwrap();
    assert!(!leaves(Some(&carried)) && files.is_carried(Some(&carried), 1000));
    // An adapter that says no address is not told from another.
    fs::write(&sets, "02:00:00:00:00:03 11\n").unwrap();
    assert!(!files.leaves_sets_with(&|_| None, Some(&carried), 1000));
}

/// The adapter reims-ctl goes by is the one the service takes, in every case the service's own test
/// reads too.
#[test]
fn the_rule_is_the_services() {
    let named = |text: &str| {
        let bytes: Vec<u8> = (text.split(':'))
            .filter_map(|b| u8::from_str_radix(b, 16).ok())
            .collect();
        Address::new(bytes.try_into().ok()?)
    };
    let cases = include_str!("../../../reims-vgpu-bt-arbiter/adapter-rule.txt");
    let mut read = 0;
    for case in cases.lines().filter(|l| !l.starts_with('#')) {
        let parts: Vec<&str> = case.split('|').map(str::trim).collect();
        let [there, recorded, taken] = parts[..] else {
            panic!("{case}");
        };
        let there: Vec<_> = (there.split_whitespace())
            .map(|one| {
                let (index, address) = one.split_once('=').unwrap();
                assert!(address == "-" || named(address).is_some(), "{case}");
                (index.parse().unwrap(), named(address))
            })
            .collect();
        assert!(recorded == "-" || named(recorded).is_some(), "{case}");
        assert_eq!(
            chosen(&there, named(recorded)),
            taken.parse().ok(),
            "{case}"
        );
        read += 1;
    }
    assert!(read >= 10, "{read}");
}

/// A service is the user's by its socket: installed with its unit, and there while something
/// listens on its path, not by a file a failed unit left, nor a connection to it. Each of the two
/// is told by its own.
#[test]
fn the_socket_says_whether_a_vm_can_use_it() {
    let env = crate::testenv::Env::new("bluetooth-state");
    let files = files(&env.root);
    for of_airdrop in [false, true] {
        let states = || {
            let (bluetooth, airdrop) = (files.state(), files.airdrop_state());
            if of_airdrop {
                (airdrop, bluetooth)
            } else {
                (bluetooth, airdrop)
            }
        };
        let state = || states().0;
        let service = if of_airdrop {
            &files.airdrop
        } else {
            &files.bluetooth
        };
        assert_eq!(state(), State::NotInstalled);
        fs::write(&service.socket_unit, "").unwrap();
        assert_eq!(state(), State::NotListening);
        fs::write(&service.socket, "").unwrap();
        assert_eq!(state(), State::NotListening);
        let path = service.socket.display();
        let listed = |flags: &str, path: &str| {
            let head = "Num       RefCount Protocol Flags    Type St Inode Path";
            let socket = "0000000000000000: 00000002 00000000";
            let list = format!("{head}\n{socket} {flags} 0001 01 1234 {path}\n");
            fs::write(&files.listeners, list).unwrap();
            state()
        };
        assert_eq!(listed("00000000", &path.to_string()), State::NotListening);
        assert_eq!(listed("00010000", "/run/other"), State::NotListening);
        assert_eq!(listed("00010000", ""), State::NotListening);
        assert_eq!(listed("00010000", &path.to_string()), State::Ready);
        assert_eq!(states().1, State::NotInstalled);
        fs::remove_file(&service.socket_unit).unwrap();
    }
}

/// On a host without systemd nothing is installed: a socket that listens is a service the user runs
/// by hand, which a VM can use, and which no install renews. Without one, or with another user's,
/// the user is told where it says how to run it, and is offered no install.
#[test]
fn without_systemd_the_service_is_run_by_hand() {
    let env = crate::testenv::Env::new("bluetooth-by-hand");
    let files = files(&env.root);
    let program = env.root.join(NAME);
    fs::write(&program, "b1").unwrap();
    let socket = &files.bluetooth.socket;
    fs::write(socket, "").unwrap();
    let path = socket.display();
    let list = format!("0: 00000002 00000000 00010000 0001 01 1234 {path}\n");
    fs::write(&files.listeners, list).unwrap();
    assert_eq!(files.state(), State::NotInstalled);
    fs::remove_dir(&files.systemd).unwrap();
    assert_eq!(files.state(), State::Ready);
    assert_eq!(files.airdrop_state(), State::NoSystemd);
    assert_eq!(files.old(&program, 1000), None);
    if crate::os::uid() != 0 {
        fs::remove_file(socket).unwrap();
        symlink("/etc/passwd", socket).unwrap();
        assert_eq!(files.state(), State::NoSystemd);
    }
    fs::write(&files.listeners, "").unwrap();
    assert_eq!(files.state(), State::NoSystemd);

    crate::testenv::made_up_host(&env);
    let linux = Host {
        os: Os::Linux,
        arch: crate::host::Arch::X86_64,
    };
    let asked = |_: &str| -> bool { panic!("asked") };
    let refusal = install(linux, &asked).unwrap_err().to_string();
    assert_eq!(remove(linux).unwrap_err().to_string(), refusal);
    assert!(refusal.ends_with(BY_HAND), "{refusal}");
    let said = status(linux);
    assert!(said.contains(BY_HAND) && !said.contains(INSTALL), "{said}");
    let page = include_str!("../../../../docs/wireless.md");
    let section = BY_HAND.split('"').nth(1).unwrap();
    assert!(page.contains(&format!("\n### {section}\n")), "{section}");
}

/// Runs `script` as an install does, but as the user, with systemctl and restorecon standing in,
/// which write down what they were run with: the whole of it, and whether the script ended well.
fn run(root: &Path, script: &str, input: Stdio) -> (bool, String) {
    run_failing("/bin/sh", root, script, input, "nothing")
}

/// [`run`] in the shell `sh`, the first `systemctl VERB` failing.
fn run_failing(sh: &str, root: &Path, script: &str, input: Stdio, verb: &str) -> (bool, String) {
    let bin = root.join("bin");
    fs::create_dir_all(&bin).unwrap();
    let log = root.join("ran");
    let _ = fs::remove_file(&log);
    for tool in ["systemctl", "restorecon"] {
        let stand_in = format!(
            "#!/bin/sh\necho {tool} \"$@\" >>{0}\n\
             [ \"$1\" != {verb} ] || [ \"$(grep -c '^{tool} {verb}' {0})\" != 1 ]\n",
            crate::testenv::sh(&log)
        );
        crate::testenv::program(&bin.join(tool), &stand_in);
    }
    let path = format!("{}:/usr/bin:/bin", bin.display());
    let status = Command::new(sh)
        .args(["-c", script])
        .env("PATH", path)
        .stdin(input)
        .status()
        .unwrap();
    (
        status.success(),
        fs::read_to_string(&log).unwrap_or_default(),
    )
}

/// The lines `run` has of an install of `services`.
fn installed(services: &[&Service]) -> String {
    let labelled: Vec<_> = (services.iter())
        .flat_map(|s| [&s.program, &s.socket_unit, &s.service_unit])
        .map(|p| p.display().to_string())
        .collect();
    let sockets = units(services, &["socket"]);
    let all = units(services, &["socket", "service"]);
    format!(
        "restorecon {}\nsystemctl daemon-reload\nsystemctl reset-failed {all}\n\
         systemctl enable --now {sockets}\n",
        labelled.join(" ")
    )
}

/// An install puts the program and the two units there and has systemd listen; once more, the
/// service stops first, and a new program takes the old one's place. A removal leaves none of it,
/// nor the service's state, and says nothing of AirDrop's service, which was not there.
#[test]
fn the_scripts_install_renew_and_remove() {
    let env = crate::testenv::Env::new("bluetooth-scripts");
    let files = files(&env.root);
    let service = &files.bluetooth;
    let carried = env.root.join("carried");
    let opened = || Stdio::from(fs::File::open(&carried).unwrap());
    let listens = installed(&[service]);
    fs::write(&carried, "one").unwrap();
    let script = |user| install_script(&[files.bluetooth_part(user, 3)]);
    assert_eq!(
        run(&env.root, &script(1000), opened()),
        (true, listens.clone())
    );
    assert_eq!(fs::read(&service.program).unwrap(), b"one");
    let mode = fs::metadata(&service.program).unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o755);
    assert!(!files.stale(&carried, 1000));
    // Another user's install, or another program: an install renews both.
    assert!(files.stale(&carried, 1001));
    fs::write(&carried, "two").unwrap();
    assert!(files.stale(&carried, 1000));
    let stops = format!("systemctl stop {NAME}.socket {NAME}.service\n");
    assert_eq!(
        run(&env.root, &script(1001), opened()),
        (true, stops + &listens)
    );
    assert!(!files.stale(&carried, 1001));
    // Nothing to renew it from.
    assert!(!files.stale(&env.root.join("none"), 1001));
    fs::write(files.state.join("classic-keys"), "").unwrap();
    let removed = format!(
        "systemctl disable --now {NAME}.socket\nsystemctl stop {NAME}.service\n\
         systemctl daemon-reload\n"
    );
    let script = files.remove_script();
    assert_eq!(run(&env.root, &script, Stdio::null()), (true, removed));
    assert!(!service.is_there() && !files.state.exists());
}

/// An install has the new program put right what the old service may have left, the host's own
/// Bluetooth without its adapter: once that service has stopped, before the new one can start, and
/// whatever comes of it.
#[test]
fn an_install_mends_what_the_old_service_left() {
    let env = crate::testenv::Env::new("bluetooth-mend");
    let files = files(&env.root);
    let carried = env.root.join("carried");
    let log = env.root.join("ran");
    let program = format!(
        "#!/bin/sh\necho program \"$@\" \"$STATE_DIRECTORY\" >>{}\nexit 1\n",
        crate::testenv::sh(&log)
    );
    fs::write(&carried, &program).unwrap();
    let size = u64::try_from(program.len()).unwrap();
    let script = install_script(&[files.bluetooth_part(1000, size)]);
    let opened = || Stdio::from(fs::File::open(&carried).unwrap());
    assert!(run(&env.root, &script, opened()).0);
    let (done, ran) = run(&env.root, &script, opened());
    assert!(done, "{ran}");
    let after = [
        format!("systemctl stop {NAME}.socket {NAME}.service"),
        format!("program --mend {}", files.state.display()),
        format!("systemctl enable --now {NAME}.socket"),
    ];
    let own = |line: &&str| after.iter().any(|a| a == line);
    assert_eq!(ran.lines().filter(own).collect::<Vec<_>>(), after);
}

/// One script puts both services there, each with its own program, whole, whatever bytes it has;
/// and one takes both out. An input that ends early, as of a program that changed meanwhile, leaves
/// what was installed as it was.
#[test]
fn airdrops_service_comes_and_goes_with_it() {
    let env = crate::testenv::Env::new("bluetooth-airdrop-scripts");
    let files = files(&env.root);
    let services = [&files.bluetooth, &files.airdrop];
    let programs = [b"\0one\n\n".to_vec(), [0u8, 10, 255].repeat(70_000)];
    let carried = programs.each_ref().map(|bytes| {
        let at = env.root.join(format!("carried-{}", bytes.len()));
        fs::write(&at, bytes).unwrap();
        at
    });
    let both = env.root.join("both");
    fs::write(&both, programs.concat()).unwrap();
    let opened = || Stdio::from(fs::File::open(&both).unwrap());
    let [bluetooth, airdrop] = programs.each_ref().map(|p| p.len() as u64);
    let script = |short| {
        install_script(&[
            files.bluetooth_part(1000, bluetooth),
            files.airdrop_part(1000, airdrop - short),
        ])
    };
    let (done, ran) = run(&env.root, &script(0), opened());
    assert!(done);
    assert_eq!(ran, installed(&services));
    for (service, bytes) in services.iter().zip(&programs) {
        assert!(fs::read(&service.program).unwrap() == *bytes);
    }
    assert!(!files.stale(&carried[0], 1000) && !files.airdrop_stale(&carried[1], 1000));
    assert!(files.airdrop_stale(&carried[0], 1000) && files.airdrop_stale(&carried[1], 1001));

    assert_eq!(run(&env.root, &script(1), opened()), (false, String::new()));
    assert!(!files.airdrop_stale(&carried[1], 1000));

    // What it wrote down goes with it, and the link to it.
    let [kept, link] = &files.airdrop_kept;
    fs::create_dir_all(kept).unwrap();
    fs::write(kept.join("cards"), "").unwrap();
    symlink(kept, link).unwrap();
    let (done, ran) = run(&env.root, &files.remove_script(), Stdio::null());
    assert!(done);
    assert!(!kept.exists() && fs::symlink_metadata(link).is_err());
    let name = airdrop::NAME;
    let first = format!("systemctl disable --now {NAME}.socket {name}.socket\n");
    assert!(ran.starts_with(&first), "{ran}");
    assert!(services.iter().all(|s| !s.is_there()));
}

/// After an update that changes either service's program, a VM's start names the service that is
/// older, by the program beside the Bluetooth one: AirDrop's alone too, whose user would otherwise
/// not hear of it. One that is not at hand is not old, nor one this install has no program for.
#[test]
fn an_update_of_either_program_is_told_of_as_that_service() {
    let env = crate::testenv::Env::new("bluetooth-old");
    let files = files(&env.root);
    let carried = env.root.join("carried").join(NAME);
    let airdrops = carried.with_file_name(airdrop::NAME);
    fs::create_dir_all(carried.parent().unwrap()).unwrap();
    let carry = |bluetooth: &str, airdrop: &str| {
        fs::write(&carried, bluetooth).unwrap();
        fs::write(&airdrops, airdrop).unwrap();
        files.old(&carried, 1000)
    };
    assert_eq!(carry("b1", "a1"), None, "neither is installed");

    let both = env.root.join("both");
    fs::write(&both, "b1a1").unwrap();
    let script = install_script(&[files.bluetooth_part(1000, 2), files.airdrop_part(1000, 2)]);
    let opened = Stdio::from(fs::File::open(&both).unwrap());
    assert!(run(&env.root, &script, opened).0);
    let listen = |services: &[&Service]| {
        let mut list = String::new();
        for service in services {
            fs::write(&service.socket, "").unwrap();
            let path = service.socket.display();
            list += &format!("0: 00000002 00000000 00010000 0001 01 1234 {path}\n");
        }
        fs::write(&files.listeners, list).unwrap();
    };
    listen(&[&files.bluetooth, &files.airdrop]);

    assert_eq!(carry("b1", "a1"), None);
    assert_eq!(carry("b2", "a1"), Some(Old::Bluetooth));
    assert_eq!(carry("b2", "a2"), Some(Old::Both));
    assert_eq!(carry("b1", "a2"), Some(Old::AirDrop));
    // Root is told of them as another user's, by whose units they are older.
    let to_root = |user, at_hand| files.old_where(&carried, user, at_hand);
    assert_eq!(to_root(1000, State::AnotherUsers), None);
    assert_eq!(to_root(1000, State::Ready), Some(Old::AirDrop));
    assert_eq!(owner(&files.bluetooth.socket), Some(crate::os::uid()));
    assert_eq!(
        Old::AirDrop.says_to_root(),
        "this host's AirDrop service is from an earlier version of reims-vgpu: reims-ctl \
         bluetooth-sharing install renews it. Run that as the user who runs the VMs, without sudo"
    );
    // As the sockets of another user's look, which root's file stands in for here.
    if crate::os::uid() != 0 {
        let sockets = [&files.bluetooth.socket, &files.airdrop.socket];
        for socket in sockets {
            fs::remove_file(socket).unwrap();
            symlink("/etc/passwd", socket).unwrap();
        }
        assert_eq!(to_root(1000, State::AnotherUsers), Some(Old::AirDrop));
        assert_eq!(to_root(1000, State::Ready), None);
        for socket in sockets {
            fs::remove_file(socket).unwrap();
        }
        listen(&[&files.bluetooth, &files.airdrop]);
    }
    fs::remove_file(&airdrops).unwrap();
    assert_eq!(files.old(&carried, 1000), None);
    listen(&[&files.bluetooth]);
    assert_eq!(carry("b1", "a2"), None);
    listen(&[&files.airdrop]);
    assert_eq!(carry("b2", "a2"), None);

    let end = "from an earlier version of reims-vgpu: reims-ctl bluetooth-sharing install renews";
    for (old, says) in [
        (
            Old::Bluetooth,
            format!("this host's Bluetooth sharing service is {end} it"),
        ),
        (
            Old::AirDrop,
            format!("this host's AirDrop service is {end} it"),
        ),
        (
            Old::Both,
            format!("this host's Bluetooth sharing and AirDrop services are {end} them"),
        ),
    ] {
        assert_eq!(old.says(), says);
    }
}

/// The AirDrop service as the nightlies before [`KEEPS_OFF`] installed it tries a card beside the
/// computer's own connection as soon as anything asks it. After an update of reims-ctl nothing does:
/// its program goes by the card's driver, `show` and `bluetooth-sharing` say what is to be done, and a
/// VM's start names no socket of it. A VM that ran through the update still has it, and the update
/// says so. Once the service is renewed it is asked and given again.
#[test]
fn an_airdrop_service_from_before_is_asked_nothing_and_given_to_no_vm() {
    use crate::wireless::{Halves, Uses};
    let env = crate::testenv::Env::new("bluetooth-airdrop-older");
    crate::testenv::systemd_host(&env);
    let files = files(&env.root);
    let bin = env.root.join("bin");
    fs::create_dir_all(&bin).unwrap();
    let qemu = bin.join("qemu-system-x86_64");
    crate::testenv::program(&qemu, "#!/bin/sh\necho '  awdl=<str>'\n");
    // What it is asked with. Without a socket named to it, it asks the installed service.
    let asked = env.root.join("asked");
    let script = format!(
        "#!/bin/sh\necho \"$*\" >> {}\necho \"This computer's card says so.\"\n",
        crate::testenv::sh(&asked)
    );
    let airdrops = crate::testenv::program(&bin.join(airdrop::NAME), &script);
    let carried = bin.join(NAME);
    fs::write(&carried, "b1").unwrap();
    let asks = || fs::read_to_string(&asked).unwrap_or_default();

    // The nightly's: its unit has no word of what its program keeps off.
    let user = crate::os::uid();
    let install = |unit: &dyn Fn(String) -> String, airdrop: &[u8]| {
        let both = env.root.join("both");
        fs::write(&both, [b"b1", airdrop].concat()).unwrap();
        let mut parts = [
            files.bluetooth_part(user, 2),
            files.airdrop_part(user, airdrop.len() as u64),
        ];
        let text = std::mem::take(&mut parts[1].service_text);
        parts[1].service_text = unit(text);
        let input = Stdio::from(fs::File::open(&both).unwrap());
        assert!(run(&env.root, &install_script(&parts), input).0);
    };
    // Those of one day: they kept off fewer cards.
    let first = "# Keeps off a Wi-Fi card that this computer uses, unless its driver was shown to \
                 stand both";
    for more in [".", ", and off a MediaTek card always."] {
        let line = format!("{first}{more}");
        install(&|text| text.replace(KEEPS_OFF, &line), b"a0");
        assert!(files.airdrop_is_older(), "{line}");
    }
    install(&|text| text.replace(&format!("{KEEPS_OFF}\n"), ""), b"a0");
    let mut list = String::new();
    for service in [&files.bluetooth, &files.airdrop] {
        fs::write(&service.socket, "").unwrap();
        let path = service.socket.display();
        list += &format!("0: 00000002 00000000 00010000 0001 01 1234 {path}\n");
    }
    fs::write(&files.listeners, list).unwrap();
    assert_eq!(files.airdrop_state(), State::Ready);

    let linux = Host {
        os: Os::Linux,
        arch: crate::host::Arch::X86_64,
    };
    let both = Halves {
        wifi: Ok(()),
        bluetooth: Ok(()),
    };
    let vm = || airdrop::with_files(&files, Profile::Q35X86_64, linux, &qemu, both).unwrap();
    let start = vm();
    assert_eq!(start.given, Err(airdrop::No::Older));
    let says = start.says();
    assert!(
        says.contains("can cut this computer off its Wi-Fi") && says.contains(INSTALL),
        "{says}"
    );
    assert_eq!(asks(), "--check --guests /dev/null\n");
    let card = airdrop::Card {
        says: "It can.".into(),
        can: true,
        airplay: None,
    };
    assert!(airdrop::service_says(&card, &files, true).contains(INSTALL));
    // It is offered to be renewed, and why, and what of a VM that runs.
    assert_eq!(files.old(&carried, user), Some(Old::AirDrop));
    let runs = [(
        "Tahoe".to_string(),
        Uses {
            bluetooth: true,
            airdrop: true,
        },
    )];
    let touched = Old::AirDrop.touches(&runs).unwrap();
    assert!(touched.contains("in Tahoe"), "{touched}");
    let why = why_now("\n", &files);
    assert!(
        why.contains("one that runs already does until it is updated"),
        "{why}"
    );

    let new = fs::read(&airdrops).unwrap();
    install(&|text| text, &new);
    assert_eq!(files.old(&carried, user), None);
    fs::remove_file(&asked).unwrap();
    assert_eq!(vm().given, Ok(()));
    assert_eq!(asks(), "--check\n");
    assert_eq!(why_now("\n", &files), "");
}

/// A renewal puts the new program of each older service there and no other's: with AirDrop's alone
/// older, the one that serves Bluetooth goes on. What AirDrop's wrote down of the Wi-Fi cards stays, so
/// that one which cost the computer its connection isn't tried again by the new program.
#[test]
fn a_renewal_replaces_the_older_services_alone() {
    let env = crate::testenv::Env::new("bluetooth-renew");
    let files = files(&env.root);
    let folder = env.root.join("carried");
    fs::create_dir_all(&folder).unwrap();
    let (bluetooth, airdrop) = (folder.join(NAME), folder.join(airdrop::NAME));
    let put = |old| {
        let (parts, programs) = files.renewed(old, &bluetooth, &airdrop, 1000).unwrap();
        let bytes: Vec<u8> = programs.iter().flat_map(|p| fs::read(p).unwrap()).collect();
        let input = env.root.join("input");
        fs::write(&input, bytes).unwrap();
        let opened = Stdio::from(fs::File::open(&input).unwrap());
        run(&env.root, &install_script(&parts), opened)
    };
    fs::write(&bluetooth, "b1").unwrap();
    fs::write(&airdrop, "a1").unwrap();
    assert!(put(Old::Both).0);
    let [kept, link] = &files.airdrop_kept;
    fs::create_dir_all(kept).unwrap();
    fs::write(kept.join("cards"), "a card, for good").unwrap();
    symlink(kept, link).unwrap();
    fs::write(&bluetooth, "b2").unwrap();
    fs::write(&airdrop, "a2 longer").unwrap();
    let there =
        || [&files.bluetooth, &files.airdrop].map(|s| fs::read_to_string(&s.program).unwrap());
    let (done, ran) = put(Old::AirDrop);
    assert!(done && !ran.contains(NAME), "{ran}");
    assert_eq!(there(), ["b1", "a2 longer"]);
    let (done, ran) = put(Old::Bluetooth);
    assert!(done && !ran.contains(airdrop::NAME), "{ran}");
    assert_eq!(there(), ["b2", "a2 longer"]);
    let still = fs::read_to_string(link.join("cards"));
    assert_eq!(still.unwrap(), "a card, for good");
}

/// A "not now" holds for the services this install carries then: another program of either, or
/// another user's units, is another version.
#[test]
fn a_version_is_of_both_programs_and_their_units() {
    let env = crate::testenv::Env::new("bluetooth-version");
    let files = files(&env.root);
    let program = env.root.join(NAME);
    assert_eq!(files.version(&program, 1000), None);
    fs::write(&program, "b1").unwrap();
    let version = |user| files.version(&program, user).unwrap();
    let alone = version(1000);
    fs::write(env.root.join(airdrop::NAME), "a1").unwrap();
    let both = version(1000);
    assert!(both == version(1000) && both.len() == 64);
    assert!(both != alone && both != version(1001));
    fs::write(&program, "b2").unwrap();
    assert_ne!(both, version(1000));
    // Nothing was put off here, and with no service to renew with nothing can be.
    let nothing = "there is no service to put off";
    assert!(
        !renewal_put_off() && put_off_renewal().is_err(),
        "{nothing}"
    );
}

/// What a renewal does to the VMs that run is said of those that use the service it replaces, and
/// nothing where none does.
#[test]
fn a_renewal_says_what_it_does_to_the_vms_that_run() {
    use crate::wireless::Uses;
    let vm = |name: &str, bluetooth, airdrop| (name.to_string(), Uses { bluetooth, airdrop });
    let run = [
        vm("a", true, true),
        vm("b", false, false),
        vm("c", true, false),
    ];
    let bluetooth = |vms| {
        format!(
            "Bluetooth devices of {vms}, and this host's own, disconnect for some seconds. They \
             stay paired, and Bluetooth comes back by itself."
        )
    };
    let airdrop = "A file under way over AirDrop in a may not arrive: send it again. AirDrop comes \
                   back by itself.";
    assert_eq!(Old::Bluetooth.touches(&run), Some(bluetooth("a and c")));
    assert_eq!(Old::AirDrop.touches(&run).as_deref(), Some(airdrop));
    let both = format!("{} {airdrop}", bluetooth("a"));
    assert_eq!(Old::Both.touches(&run[..2]), Some(both));
    assert_eq!(Old::Both.touches(&run[1..2]), None);
    assert_eq!(Old::AirDrop.touches(&run[1..]), None);
    // An update says it after what it asks the password for.
    let begins = "Updating this host's AirDrop service. sudo may ask for your password, as only \
                  root can replace the program it runs.";
    assert_eq!(Old::AirDrop.begins(&run[1..]), begins);
    assert_eq!(Old::AirDrop.begins(&run), format!("{begins}\n{airdrop}"));
    // So does the terminal interface's question.
    let asked = "You installed this host's Bluetooth sharing and AirDrop services with an earlier \
                 version of reims-vgpu, and this version brings newer ones. sudo may ask for your \
                 password, as only root can replace the programs they run.";
    assert_eq!(Old::Both.asked(&run[1..2]), asked);
    let touched = format!("{asked}\n\n{} {airdrop}", bluetooth("a"));
    assert_eq!(Old::Both.asked(&run[..1]), touched);
}

/// The desktop's question for the password runs the script with the programs on its input, and each
/// way it can end without one is told in words of its own. A stand-in for pkexec runs what it is
/// given as the test's user.
#[test]
fn the_desktop_asks_for_the_password() {
    let env = crate::testenv::Env::new("bluetooth-pkexec");
    let pkexec = env.root.join("pkexec");
    let asked = |stand_in: &str, script: &str| {
        crate::testenv::program(&pkexec, &format!("#!/bin/sh\n{stand_in}\n"));
        let input = env.root.join("input");
        fs::write(&input, "the program").unwrap();
        let opened = Stdio::from(fs::File::open(&input).unwrap());
        by_the_desktop(&pkexec, script, opened).map_err(|e| format!("{e:#}"))
    };
    let runs = "[ \"$1\" = --disable-internal-agent ] || exit 9\nshift\nexec \"$@\"";
    let out = env.root.join("out");
    let copies = format!("cat >{}", crate::testenv::sh(&out));
    assert_eq!(asked(runs, &copies), Ok(()));
    assert_eq!(fs::read_to_string(&out).unwrap(), "the program");
    // The script's own end, whatever its number.
    for code in [1, 126, 127] {
        let fails = format!("echo first >&2; echo 'what was there is back' >&2; exit {code}");
        assert_eq!(asked(runs, &fails), Err("what was there is back".into()));
    }
    let refused = |code: u8| asked(&format!("echo Error >&2; exit {code}"), &copies).unwrap_err();
    assert_eq!(refused(126), "the question for the password was closed");
    assert!(refused(127).starts_with("this desktop has nothing that asks for your password. "));
    assert!(refused(127).contains(INSTALL));
    fs::remove_file(&pkexec).unwrap();
    let none = by_the_desktop(&pkexec, &copies, Stdio::null()).unwrap_err();
    assert!(none.to_string().contains("no pkexec") && none.to_string().contains(INSTALL));
    // A terminal can ask where the desktop can't; one the person closed or mistyped in is not asked
    // again.
    assert!(none.is::<NoDialog>());
    let as_another = "Error executing command as another user:";
    for (code, says, no_dialog) in [
        (127, "No authentication agent found.", true),
        (127, "Not authorized", false),
        (126, "Request dismissed", false),
        (1, "", false),
    ] {
        let stand_in = format!("#!/bin/sh\necho '{as_another} {says}' >&2\nexit {code}\n");
        crate::testenv::program(&pkexec, &stand_in);
        let e = by_the_desktop(&pkexec, "", Stdio::null()).unwrap_err();
        assert_eq!(e.is::<NoDialog>(), no_dialog, "{code} {says}");
    }
}

/// An install that fails half way puts back what was there, whole, and starts it again; one on a
/// host without the service leaves none of it. No file of the install's own stays either way. In
/// dash too, some hosts' sh, where the test's host has it.
#[test]
fn an_install_that_fails_puts_back_what_was_there() {
    let shells = ["/bin/sh", "/bin/dash"].map(Path::new);
    for sh in shells.into_iter().filter(|sh| sh.exists()) {
        fails_and_puts_back(sh.to_str().unwrap());
    }
}

/// [`an_install_that_fails_puts_back_what_was_there`], in the shell `sh`.
fn fails_and_puts_back(sh: &str) {
    let env = crate::testenv::Env::new("bluetooth-undo");
    let files = files(&env.root);
    let (bluetooth, airdrop) = (&files.bluetooth, &files.airdrop);
    let carried = env.root.join("carried");
    let opened = || Stdio::from(fs::File::open(&carried).unwrap());
    let there = || {
        let mut there = Vec::new();
        for folder in [bluetooth.program.parent().unwrap(), &env.root.join("units")] {
            for entry in fs::read_dir(folder).unwrap() {
                let path = entry.unwrap().path();
                let mode = fs::metadata(&path).unwrap().permissions().mode();
                there.push((path.clone(), mode, fs::read(&path).unwrap()));
            }
        }
        there.sort();
        there
    };
    let script =
        |user| install_script(&[files.bluetooth_part(user, 3), files.airdrop_part(user, 3)]);
    fs::write(&carried, "onetwo").unwrap();
    for verb in ["daemon-reload", "enable"] {
        assert!(!run_failing(sh, &env.root, &script(1000), opened(), verb).0);
        assert!(there().is_empty(), "{verb}");
    }
    // Bluetooth's alone, as an earlier reims-vgpu installed it.
    fs::write(&carried, "old").unwrap();
    let old = install_script(&[files.bluetooth_part(1000, 3)]);
    assert!(run(&env.root, &old, opened()).0);
    let before = there();
    assert_eq!(before.len(), 3);
    fs::write(&carried, "onetwo").unwrap();
    for verb in ["daemon-reload", "enable"] {
        let (done, ran) = run_failing(sh, &env.root, &script(1000), opened(), verb);
        assert!(!done && there() == before, "{verb}: {ran}");
        let again = format!(
            "systemctl daemon-reload\nsystemctl reset-failed {0}.socket {0}.service\n\
             systemctl enable --now {0}.socket\n",
            bluetooth.name
        );
        assert!(ran.ends_with(&again), "{verb}: {ran}");
        let gone = format!("systemctl disable --now {}.socket\n", airdrop.name);
        assert!(ran.contains(&gone), "{verb}: {ran}");
    }
    assert!(run(&env.root, &script(1000), opened()).0);
    assert_eq!(there().len(), 6);
}

/// What is asked for before an install names each file it writes, and the units run the program
/// that is root's, on the socket a VM's device connects to.
#[test]
fn what_is_installed_is_what_was_said() {
    let files = Files::host();
    let bluetooth = &files.bluetooth;
    for path in [&bluetooth.program, &bluetooth.socket_unit] {
        assert!(what(false).contains(&path.display().to_string()));
    }
    assert!(what(false).contains(&format!("{NAME}.service")) && !what(false).contains("AirDrop"));
    for service in [bluetooth, &files.airdrop] {
        assert!(what(true).contains(service.name));
        assert_eq!(service.program, Path::new(PROGRAMS).join(service.name));
    }
    for said in [PROGRAMS, UNITS, ".socket", ".service"] {
        assert!(what(true).contains(said), "{said}");
    }
    let parts = [files.bluetooth_part(1000, 1), files.airdrop_part(1000, 1)];
    for (part, name) in parts.iter().zip([NAME, airdrop::NAME]) {
        assert!(what(true).contains("only for VMs you trust"));
        for line in [
            &format!("ListenStream=/run/{name}/guests\n"),
            "FileDescriptorName=guests\n",
            "SocketUser=1000\n",
            "SocketMode=0600\n",
        ] {
            assert!(part.socket_text.contains(line), "{}", part.socket_text);
        }
        let service = &part.service_text;
        assert!(
            service.contains(&format!("ExecStart=/usr/local/libexec/{name}\n")),
            "{service}"
        );
        // One that crashes is not started for ever.
        assert!(service.contains("[Unit]\n") && service.contains("StartLimitBurst=5\n"));
        let limit = service.find("StartLimitIntervalSec=60\n").unwrap();
        assert!(limit < service.find("[Service]").unwrap(), "{service}");
    }
    let [bluetooth, airdrop] = parts.map(|p| p.service_text);
    assert!(bluetooth.contains("CapabilityBoundingSet=CAP_NET_ADMIN\n"));
    // Each of its ends is followed by a look whether the host's own Bluetooth has the adapter.
    let mends = format!("ExecStopPost=-/usr/local/libexec/{NAME} --mend\n");
    assert!(bluetooth.contains(&mends) && !airdrop.contains("ExecStopPost"));
    // A start reads there which adapter the service shares.
    assert!(bluetooth.contains("StateDirectoryMode=0755\n"));
    // AirDrop's is not root's, and what it keeps is where a removal looks for it.
    let kept = format!("StateDirectory={}\n", airdrop::NAME);
    assert!(airdrop.contains(&kept) && !airdrop.contains("ProtectKernelTunables"));
    let places = [
        format!("/var/lib/private/{}", airdrop::NAME),
        format!("/var/lib/{}", airdrop::NAME),
    ];
    assert_eq!(files.airdrop_kept, places.map(PathBuf::from));
    assert!(airdrop.contains("DynamicUser=yes\n"));
    // By this line a reims-ctl knows that it may ask the program beside it.
    assert!(airdrop.lines().any(|line| line == KEEPS_OFF));
    assert!(airdrop.contains("CapabilityBoundingSet=CAP_NET_ADMIN CAP_NET_RAW\n"));
}

/// systemd has no complaint of the units, where the host has systemd-analyze to ask.
#[test]
fn systemd_takes_the_units() {
    let env = crate::testenv::Env::new("bluetooth-units");
    let mut files = files(&env.root);
    // A socket's path has at most 107 bytes, which a test's folder can pass.
    for (service, socket) in [
        (&mut files.bluetooth, SOCKET),
        (&mut files.airdrop, AIRDROP_SOCKET),
    ] {
        service.program = "/bin/true".into();
        service.socket = socket.into();
    }
    let user = crate::os::uid();
    let parts = [files.bluetooth_part(user, 0), files.airdrop_part(user, 0)];
    let mut verify = Command::new("systemd-analyze");
    verify.args(["verify", "--man=no"]);
    for part in &parts {
        let service = part.service;
        fs::write(&service.socket_unit, &part.socket_text).unwrap();
        fs::write(&service.service_unit, &part.service_text).unwrap();
        verify.args([&service.socket_unit, &service.service_unit]);
    }
    let asked = verify.output();
    let Ok(out) = asked else {
        eprintln!("skipped: no systemd-analyze here");
        return;
    };
    let said = String::from_utf8_lossy(&out.stderr);
    let of_ours = |l: &&str| l.contains(NAME) || l.contains(airdrop::NAME);
    let ours: Vec<&str> = said.lines().filter(of_ours).collect();
    assert!(ours.is_empty(), "{ours:#?}");
}

/// No other host is asked for sudo.
#[test]
fn other_hosts_have_no_service() {
    let host = Host {
        os: Os::Mac,
        arch: crate::host::Arch::Aarch64,
    };
    let asked = |_: &str| -> bool { panic!("asked") };
    assert_eq!(install(host, &asked).unwrap_err().to_string(), ONLY_LINUX);
    assert_eq!(remove(host).unwrap_err().to_string(), ONLY_LINUX);
    assert_eq!(status(host), ONLY_LINUX);
}

/// A command of a script's that a test has fail, or has the script killed at: the `nth` time the
/// script runs `tool`, from 0.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct At {
    tool: String,
    nth: usize,
}

/// What becomes of a script at the command [`At`].
#[derive(Clone, Copy, Debug, PartialEq)]
enum Then {
    Fails,
    IsKilled,
}

/// The programs that the services' scripts run: one that is not here is not found in the tests
/// ([`run_stopping`]), which fail until it is.
const TOOLS: [&str; 12] = [
    "cat",
    "chmod",
    "cp",
    "head",
    "mkdir",
    "mv",
    "restorecon",
    "rm",
    "rmdir",
    "systemctl",
    "tail",
    "wc",
];

/// Runs `script` as the user in `root`, the commands of `stops` failing or having it killed. A
/// function of its shell stands before each program, counts its runs, and has the host's do the
/// work, but for systemctl, which keeps the sockets it was told to have listen as files in
/// `root/listening`, and restorecon, which does nothing. Whether the script ended well, what it
/// said, and the commands it ran.
fn run_stopping(
    root: &Path,
    script: &str,
    input: Stdio,
    stops: &[(At, Then)],
) -> (bool, String, Vec<At>) {
    let word = crate::testenv::sh;
    let (ran, listening) = (root.join("steps-ran"), root.join("listening"));
    let _ = fs::remove_dir_all(&ran);
    fs::create_dir_all(&ran).unwrap();
    fs::create_dir_all(&listening).unwrap();
    // Of a pipe's two ends each counts its own runs, so that the commands are the same in every
    // run. In a pipe's end, a shell of its own, $$ is still the script's.
    let mut counted = format!(
        "PATH=/none\n\
         host() {{ (PATH=/usr/bin:/bin; exec \"$@\") }}\n\
         step() {{\n\
         _nth=0\n\
         while [ -e {ran}/$1.$_nth ]; do _nth=$((_nth + 1)); done\n\
         : >{ran}/$1.$_nth\n\
         case $1.$_nth in\n",
        ran = word(&ran)
    );
    for (At { tool, nth }, then) in stops {
        let ends = match then {
            Then::Fails => "return 1",
            Then::IsKilled => "kill -9 $$; exit 1",
        };
        counted.push_str(&format!("{tool}.{nth}) {ends} ;;\n"));
    }
    counted.push_str("esac\n}\n");
    for tool in TOOLS {
        let does = match tool {
            "restorecon" => ":".into(),
            "systemctl" => format!(
                "_verb=$1; shift; [ \"${{1-}}\" != --now ] || shift\n\
                 for _unit; do case $_verb:$_unit in\n\
                 enable:*.socket) [ -e {units}/$_unit ] && : >{listening}/$_unit || return 1 ;;\n\
                 disable:*.socket | stop:*.socket) host rm -f {listening}/$_unit ;;\n\
                 esac; done",
                units = word(&root.join("units")),
                listening = word(&listening),
            ),
            _ => format!("host {tool} \"$@\""),
        };
        counted.push_str(&format!(
            "{tool}() {{\nstep {tool} || return 1\n{does}\n}}\n"
        ));
    }
    let out = Command::new("/bin/sh")
        .args(["-c", &format!("{counted}{script}")])
        .stdin(input)
        .output()
        .unwrap();
    let mut commands = Vec::new();
    for tool in TOOLS {
        let nths = (0..).take_while(|nth| ran.join(format!("{tool}.{nth}")).exists());
        let tool = tool.to_string();
        commands.extend(nths.map(|nth| At {
            tool: tool.clone(),
            nth,
        }));
    }
    let said = String::from_utf8_lossy(&out.stderr).into_owned();
    (out.status.success(), said, commands)
}

/// What a host has of the services: each file, by its path, with what it holds, those an install
/// puts beside them among them, and the sockets that listen.
type There = Vec<(PathBuf, String)>;

/// The folders [`There`] is of.
fn folders(root: &Path, files: &Files) -> [PathBuf; 3] {
    let programs = files.bluetooth.program.parent().unwrap().to_path_buf();
    [programs, root.join("units"), root.join("listening")]
}

/// What `files`' host has.
fn there(root: &Path, files: &Files) -> There {
    let mut there = Vec::new();
    for folder in folders(root, files) {
        for entry in fs::read_dir(folder).into_iter().flatten() {
            let path = entry.unwrap().path();
            let holds = fs::read_to_string(&path).unwrap();
            there.push((path, holds));
        }
    }
    there.sort();
    there
}

/// `there`, for a test's words: each file's name and the start of what it holds.
fn shown(there: &There) -> Vec<String> {
    let start = |held: &str| held.chars().take(5).collect::<String>();
    (there.iter())
        .map(|(p, held)| format!("{} {:?}", crate::paths::file_name(p), start(held)))
        .collect()
}

/// Has `files`' host have `what` and nothing else of the services.
fn put(root: &Path, files: &Files, what: &There) {
    for folder in folders(root, files) {
        let _ = fs::remove_dir_all(&folder);
        fs::create_dir_all(&folder).unwrap();
    }
    for (path, holds) in what {
        fs::write(path, holds).unwrap();
    }
}

/// An install or a renewal of the services over the `old` ones, with any one of its commands
/// failing, ends as it should, or has everything be as before; where a command of the putting back
/// fails too, no file of what was there is lost, and what it says names the copies. Killed at any
/// command, it leaves whole files alone, and the next install ends as one that was never killed.
fn an_install_stopped_at_any_command_leaves_whole_services(old: &str, then: Then) {
    let env = crate::testenv::Env::new("services-steps");
    let files = files(&env.root);
    let carried = env.root.join("carried");
    // The program that a settling runs is the service's own, which these bytes are not.
    let install = |bytes: &str, user, both: bool, stops: &[(At, Then)]| {
        fs::write(&carried, bytes).unwrap();
        let from = Stdio::from(fs::File::open(&carried).unwrap());
        let mut parts = vec![files.bluetooth_part(user, 4)];
        parts.extend(both.then(|| files.airdrop_part(user, 4)));
        run_stopping(&env.root, &install_script(&parts), from, stops)
    };
    let renewed = |stops: &[(At, Then)]| install("new1new2", 1001, true, stops);
    match old {
        "bluetooth" => assert!(install("old1", 1000, false, &[]).0),
        "both" => assert!(install("old1old2", 1000, true, &[]).0),
        _ => {}
    }
    let before = there(&env.root, &files);
    let (done, _, commands) = renewed(&[]);
    let new = there(&env.root, &files);
    assert!(done && new.len() == 8, "{old}: {:?}", shown(&new));
    assert!(commands.len() > 20, "{old}: {commands:?}");
    // The commands of an install whose last one fails: those after it put back what was there.
    let last = At {
        tool: "systemctl".into(),
        nth: commands.iter().filter(|c| c.tool == "systemctl").count() - 1,
    };
    put(&env.root, &files, &before);
    let (_, _, mut undoing) = renewed(&[(last.clone(), Then::Fails)]);
    undoing.retain(|c| !commands.contains(c));
    assert!(undoing.len() > 5, "{old}: {undoing:?}");

    let doing = commands.into_iter().map(|c| vec![(c, then)]);
    let undoing = (undoing.into_iter()).map(|c| vec![(last.clone(), Then::Fails), (c, then)]);
    let killed = then == Then::IsKilled;
    let mut bad = Vec::new();
    for stops in doing.chain(undoing) {
        put(&env.root, &files, &before);
        let (done, said, _) = renewed(&stops);
        let after = there(&env.root, &files);
        let at = format!("{stops:?}: {done}, {said:?}, {:?}", shown(&after));
        // Copies of an install's own that a refused removal leaves go at the next.
        let copy = |p: &Path| {
            p.extension()
                .is_some_and(|x| x == "old" || x == "new" || x == "all")
        };
        let own: There = after.iter().filter(|(p, _)| !copy(p)).cloned().collect();
        if done && own != new {
            bad.push(format!("{at}: it ended well"));
        }
        if !done && !killed && stops.len() == 1 && after != before {
            bad.push(format!("{at}: not as before"));
        }
        for (path, holds) in &before {
            let mut kept = path.clone().into_os_string();
            kept.push(".old");
            let kept = PathBuf::from(kept);
            let is = |file: &Path, bytes| after.iter().any(|(p, held)| p == file && held == bytes);
            let renewed = new.iter().any(|(p, bytes)| p == path && is(p, bytes));
            if done || path.starts_with(env.root.join("listening")) || is(path, holds) {
                continue;
            }
            if !is(&kept, holds) && !(killed && renewed) {
                bad.push(format!("{at}: {} is lost", path.display()));
            }
            if !killed && !said.contains(&kept.display().to_string()) {
                bad.push(format!("{at}: says nothing of {}", kept.display()));
            }
        }
        for file in own
            .iter()
            .filter(|f| !before.contains(f) && !new.contains(f))
        {
            bad.push(format!("{at}: {} is in part", file.0.display()));
        }
        if killed || after != before {
            let (again, said, _) = renewed(&[]);
            let ends = there(&env.root, &files);
            if !again || ends != new {
                bad.push(format!(
                    "{at}: the next: {again}, {said:?}, {:?}",
                    shown(&ends)
                ));
            }
        }
    }
    assert!(bad.is_empty(), "{} findings: {bad:#?}", bad.len());
}

/// What an install couldn't put back stays in its copy through a next one that fails before it has
/// all of its own files, and goes with one that ends well.
#[test]
fn the_last_copy_of_a_file_stays_until_an_install_ends() {
    let env = crate::testenv::Env::new("services-last-copy");
    let files = files(&env.root);
    let carried = env.root.join("carried");
    let install = |bytes: &str, stops: &[(At, Then)]| {
        fs::write(&carried, bytes).unwrap();
        let from = Stdio::from(fs::File::open(&carried).unwrap());
        let script = install_script(&[files.bluetooth_part(1000, 4)]);
        run_stopping(&env.root, &script, from, stops)
    };
    let at = |tool: &str, nth| At {
        tool: tool.into(),
        nth,
    };
    let copy = files.bluetooth.program.with_extension("old");
    assert!(install("old1", &[]).0 && !copy.exists());
    let (_, _, commands) = install("old1", &[]);
    let last = |tool: &str| commands.iter().filter(|c| c.tool == tool).count();
    // The first move back fails, that of the program.
    let undone = [
        (at("systemctl", last("systemctl") - 1), Then::Fails),
        (at("mv", last("mv")), Then::Fails),
    ];
    let (done, said, _) = install("new1", &undone);
    assert!(
        !done && said.contains(&copy.display().to_string()),
        "{said}"
    );
    assert_eq!(fs::read_to_string(&copy).unwrap(), "old1");
    let (done, said, _) = install("new2", &[(at("chmod", 0), Then::Fails)]);
    assert!(
        !done && said.contains("before it changed anything"),
        "{said}"
    );
    assert_eq!(fs::read_to_string(&copy).unwrap(), "old1");
    assert!(install("new3", &[]).0 && !copy.exists());
}

/// [`an_install_stopped_at_any_command_leaves_whole_services`], over each of what may be there.
mod an_install_stopped_at_any_command {
    use super::{Then, an_install_stopped_at_any_command_leaves_whole_services as stopped};

    #[test]
    fn fails_where_none_was() {
        stopped("none", Then::Fails);
    }
    #[test]
    fn fails_over_bluetooths() {
        stopped("bluetooth", Then::Fails);
    }
    #[test]
    fn fails_over_both() {
        stopped("both", Then::Fails);
    }
    #[test]
    fn is_killed_where_none_was() {
        stopped("none", Then::IsKilled);
    }
    #[test]
    fn is_killed_over_bluetooths() {
        stopped("bluetooth", Then::IsKilled);
    }
    #[test]
    fn is_killed_over_both() {
        stopped("both", Then::IsKilled);
    }
}

/// A removal of the services stopped at any of its commands is ended by the next, as reims-ctl says
/// where one fails: nothing of them stays that reims-ctl then says is not installed.
#[test]
fn a_removal_stopped_at_any_command_is_ended_by_the_next() {
    let host = || {
        let env = crate::testenv::Env::new("services-removal");
        let files = files(&env.root);
        let carried = env.root.join("carried");
        fs::write(&carried, "one1two2").unwrap();
        let from = Stdio::from(fs::File::open(&carried).unwrap());
        let script = install_script(&[files.bluetooth_part(1000, 4), files.airdrop_part(1000, 4)]);
        assert!(run_stopping(&env.root, &script, from, &[]).0);
        fs::write(files.state.join("classic-keys"), "").unwrap();
        fs::create_dir_all(&files.airdrop_kept[0]).unwrap();
        (env, files)
    };
    let gone = |env: &crate::testenv::Env, files: &Files| {
        let kept = [&files.state, &files.airdrop_kept[0]];
        there(&env.root, files).is_empty() && !kept.iter().any(|k| k.exists())
    };
    let (env, files) = host();
    let (done, said, commands) =
        run_stopping(&env.root, &files.remove_script(), Stdio::null(), &[]);
    assert!(done && gone(&env, &files), "{said}");
    drop((env, files));
    let stopping = At {
        tool: "systemctl".into(),
        nth: 0,
    };
    let mut bad = Vec::new();
    for then in [Then::Fails, Then::IsKilled] {
        for command in &commands {
            let (env, files) = host();
            let stops = [(command.clone(), then)];
            let first = run_stopping(&env.root, &files.remove_script(), Stdio::null(), &stops);
            // As [`remove`] looks.
            let there_still = files.is_installed();
            if there_still {
                run_stopping(&env.root, &files.remove_script(), Stdio::null(), &[]);
            }
            // The sockets that systemctl was to stop and couldn't, as it says itself, run nothing
            // any more, and go with the next start of the host.
            if *command == stopping && then == Then::Fails {
                let _ = fs::remove_dir_all(env.root.join("listening"));
            }
            if !gone(&env, &files) {
                let left = shown(&there(&env.root, &files));
                bad.push(format!(
                    "{stops:?}: {first:?}: said there: {there_still}, {left:?}"
                ));
            }
        }
    }
    assert!(bad.is_empty(), "{} findings: {bad:#?}", bad.len());
}
