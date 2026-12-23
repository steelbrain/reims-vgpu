use super::*;
use std::fs;
use std::os::unix::fs::{PermissionsExt, symlink};

/// A host of the test's own under `root`, with folders for its units and its socket.
fn files(root: &Path) -> Files {
    for folder in ["units", "run", "class", "state dir"] {
        fs::create_dir_all(root.join(folder)).unwrap();
    }
    Files {
        program: root.join("lib exec").join(NAME),
        socket_unit: root.join("units").join(format!("{NAME}.socket")),
        service_unit: root.join("units").join(format!("{NAME}.service")),
        socket: root.join("run/guests"),
        listeners: root.join("run/unix"),
        state: root.join("state dir"),
        controllers: root.join("class"),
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

/// The service is the user's by its socket: installed with its unit, and there while something
/// listens on its path, not by a file a failed unit left, nor a connection to it.
#[test]
fn the_socket_says_whether_a_vm_can_use_it() {
    let env = crate::testenv::Env::new("bluetooth-state");
    let files = files(&env.root);
    assert_eq!(files.state(), State::NotInstalled);
    fs::write(&files.socket_unit, "").unwrap();
    assert_eq!(files.state(), State::NotListening);
    fs::write(&files.socket, "").unwrap();
    assert_eq!(files.state(), State::NotListening);
    let path = files.socket.display();
    let listed = |flags: &str, path: &str| {
        let head = "Num       RefCount Protocol Flags    Type St Inode Path";
        let socket = "0000000000000000: 00000002 00000000";
        let list = format!("{head}\n{socket} {flags} 0001 01 1234 {path}\n");
        fs::write(&files.listeners, list).unwrap();
        files.state()
    };
    assert_eq!(listed("00000000", &path.to_string()), State::NotListening);
    assert_eq!(listed("00010000", "/run/other"), State::NotListening);
    assert_eq!(listed("00010000", ""), State::NotListening);
    assert_eq!(listed("00010000", &path.to_string()), State::Ready);
}

/// Runs `script` as an install does, but as the user, with systemctl and restorecon standing in,
/// which write down what they were run with: the whole of it, and whether the script ended well.
fn run(root: &Path, script: &str, input: Stdio) -> (bool, String) {
    let bin = root.join("bin");
    fs::create_dir_all(&bin).unwrap();
    let log = root.join("ran");
    let _ = fs::remove_file(&log);
    for tool in ["systemctl", "restorecon"] {
        let stand_in = format!("#!/bin/sh\necho {tool} \"$@\" >>'{}'\n", log.display());
        crate::testenv::program(&bin.join(tool), &stand_in);
    }
    let path = format!("{}:/usr/bin:/bin", bin.display());
    let status = Command::new("/bin/sh")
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

/// An install puts the program and the two units there and has systemd listen; once more, the
/// service stops first, and a new program takes the old one's place. A removal leaves none of it,
/// nor the service's state.
#[test]
fn the_scripts_install_renew_and_remove() {
    let env = crate::testenv::Env::new("bluetooth-scripts");
    let files = files(&env.root);
    let carried = env.root.join("carried");
    let opened = || Stdio::from(fs::File::open(&carried).unwrap());
    let labelled = [&files.program, &files.socket_unit, &files.service_unit]
        .map(|p| p.display().to_string())
        .join(" ");
    let listens = format!(
        "restorecon {labelled}\nsystemctl daemon-reload\n\
             systemctl reset-failed {NAME}.socket {NAME}.service\n\
             systemctl enable --now {NAME}.socket\n"
    );
    fs::write(&carried, "one").unwrap();
    let script = files.install_script(1000);
    assert_eq!(run(&env.root, &script, opened()), (true, listens.clone()));
    assert_eq!(fs::read(&files.program).unwrap(), b"one");
    let mode = fs::metadata(&files.program).unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o755);
    assert!(!files.stale(&carried, 1000));
    // Another user's install, or another program: an install renews both.
    assert!(files.stale(&carried, 1001));
    fs::write(&carried, "two").unwrap();
    assert!(files.stale(&carried, 1000));
    let stops = format!("systemctl stop {NAME}.socket {NAME}.service\n");
    let again = files.install_script(1001);
    assert_eq!(run(&env.root, &again, opened()), (true, stops + &listens));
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
    for gone in [
        &files.program,
        &files.socket_unit,
        &files.service_unit,
        &files.state,
    ] {
        assert!(!gone.exists(), "{}", gone.display());
    }
}

/// What is asked for before an install names each file it writes, and the units run the program
/// that is root's, on the socket a VM's adapter connects to.
#[test]
fn what_is_installed_is_what_was_said() {
    let files = Files::host();
    for path in [&files.program, &files.socket_unit] {
        assert!(WHAT.contains(&path.display().to_string()));
    }
    assert!(WHAT.contains(&format!("{NAME}.service")));
    assert!(WHAT.contains("only for VMs you trust"));
    let socket = files.socket_text(1000);
    for line in [
        "ListenStream=/run/reims-vgpu-bt-arbiter/guests\n",
        "FileDescriptorName=guests\n",
        "SocketUser=1000\n",
        "SocketMode=0600\n",
    ] {
        assert!(socket.contains(line), "{socket}");
    }
    let service = files.service_text();
    assert!(
        service.contains(&format!("ExecStart={PROGRAM}\n")),
        "{service}"
    );
    assert!(service.contains("CapabilityBoundingSet=CAP_NET_ADMIN\n"));
    // A start reads there which adapter the service shares.
    assert!(service.contains("StateDirectoryMode=0755\n"));
    // One that crashes is not started for ever.
    assert!(service.contains("[Unit]\n") && service.contains("StartLimitBurst=5\n"));
    let limit = service.find("StartLimitIntervalSec=60\n").unwrap();
    assert!(limit < service.find("[Service]").unwrap(), "{service}");
}

/// systemd has no complaint of the units, where the host has systemd-analyze to ask.
#[test]
fn systemd_takes_the_units() {
    let env = crate::testenv::Env::new("bluetooth-units");
    let files = Files {
        program: "/bin/true".into(),
        // A socket's path has at most 107 bytes, which a test's folder can pass.
        socket: SOCKET.into(),
        ..files(&env.root)
    };
    fs::write(&files.socket_unit, files.socket_text(crate::os::uid())).unwrap();
    fs::write(&files.service_unit, files.service_text()).unwrap();
    let asked = Command::new("systemd-analyze")
        .args(["verify", "--man=no"])
        .args([&files.socket_unit, &files.service_unit])
        .output();
    let Ok(out) = asked else {
        eprintln!("skipped: no systemd-analyze here");
        return;
    };
    let said = String::from_utf8_lossy(&out.stderr);
    let ours: Vec<&str> = said.lines().filter(|l| l.contains(NAME)).collect();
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
