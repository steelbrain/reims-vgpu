use super::*;
use crate::host::Arch;
use std::cell::RefCell;

const LINUX: Host = Host {
    os: Os::Linux,
    arch: Arch::X86_64,
};

const WINDOWS: Host = Host {
    os: Os::Windows,
    arch: Arch::X86_64,
};

const RUNNING: &str = "running\n";
const DEVICES: &str = "ethernet:connected\nwifi:disconnected\nwifi-p2p:disconnected\n\
                       loopback:connected (externally)\n";
const PERMITTED: &str = "org.freedesktop.NetworkManager.enable-disable-network:yes\n\
                         org.freedesktop.NetworkManager.network-control:yes\n\
                         org.freedesktop.NetworkManager.wifi.scan:yes\n";

fn said(s: &str) -> Answer {
    Answer::Said(s.into())
}

/// What an x86-64 VM with its network on gets of a Linux host whose `nmcli` answers `general`,
/// `device` and `permissions` so; and what it was asked.
fn wifi(general: Answer, device: Answer, permissions: Answer) -> (Result<(), NoWifi>, Vec<String>) {
    let asked = RefCell::new(Vec::new());
    let nmcli = |args: &[&str]| {
        asked.borrow_mut().push(args.join(" "));
        match args.last() {
            Some(&"general") => general.clone(),
            Some(&"device") => device.clone(),
            Some(&"permissions") => permissions.clone(),
            _ => panic!("{args:?}"),
        }
    };
    let asks = Asks {
        nmcli: &nmcli,
        under_manager: &|| false,
        adapters: &|| panic!("Windows' adapters"),
        adapter: &|| false,
        sharing: &|| State::NotInstalled,
        qemu_has: &|_, _| true,
        takes_radio: &|_| panic!("the card's radio"),
    };
    let halves = halves_with(Profile::Q35X86_64, Graphics::ReimsVgpu, true, LINUX, &asks).unwrap();
    (halves.wifi, asked.into_inner())
}

/// A host whose NetworkManager runs, manages a radio and gives this session network control and
/// scans without a password gives its Wi-Fi: asked in nmcli's terse form, in that order.
#[test]
fn a_managed_radio_at_the_hosts_seat_is_given() {
    let (given, asked) = wifi(said(RUNNING), said(DEVICES), said(PERMITTED));
    assert_eq!(given, Ok(()));
    assert_eq!(
        asked,
        [
            "-t -f RUNNING general",
            "-t -f TYPE,STATE device",
            "-t -f PERMISSION,VALUE general permissions"
        ]
    );
    // One switched off is given too: the guest has networks once it is on again.
    let off = wifi(said(RUNNING), said("wifi:unavailable\n"), said(PERMITTED));
    assert_eq!(off.0, Ok(()));
}

/// Each thing in the way of the host's Wi-Fi is told as itself.
#[test]
fn what_keeps_the_hosts_wifi_out_is_told() {
    let radio = |general, device| wifi(general, device, said(PERMITTED)).0;
    let devices = || said(DEVICES);
    let missing = radio(Answer::NotInstalled, devices());
    assert_eq!(missing, Err(NoWifi::NoNetworkManager));
    for general in [Answer::Failed, said("asleep\n")] {
        assert_eq!(radio(general, devices()), Err(NoWifi::NotRunning));
    }
    assert_eq!(radio(Answer::Late, devices()), Err(NoWifi::NoAnswer));
    assert_eq!(radio(said(RUNNING), Answer::Late), Err(NoWifi::NoAnswer));
    for devices in [
        "ethernet:connected\nloopback:connected (externally)\n",
        "ethernet:connected\nwifi:unmanaged\n",
        "",
    ] {
        assert_eq!(radio(said(RUNNING), said(devices)), Err(NoWifi::NoRadio));
    }
}

/// A session polkit gives network control or scans only with a password, as one over SSH, or not
/// at all, has no Wi-Fi of the host's; a NetworkManager from before the scan's own action lets
/// every session scan.
#[test]
fn a_session_without_the_permissions_has_no_wifi() {
    let allowed = |permissions| wifi(said(RUNNING), said(DEVICES), permissions).0;
    for (from, to) in [
        ("network-control:yes", "network-control:auth"),
        ("network-control:yes", "network-control:no"),
        ("wifi.scan:yes", "wifi.scan:auth"),
    ] {
        let permissions = said(&PERMITTED.replace(from, to));
        assert_eq!(allowed(permissions), Err(NoWifi::NotPermitted), "{to}");
    }
    assert_eq!(allowed(Answer::Failed), Err(NoWifi::NotPermitted));
    let old = format!("{NETWORK_CONTROL}:yes\n");
    for permissions in [old.clone(), format!("{old}{SCAN}:unknown\n")] {
        assert_eq!(allowed(said(&permissions)), Ok(()));
    }
}

/// polkit is asked of the place QEMU will run in: through a scope of the user's manager where the
/// start takes one and reims-ctl runs outside that manager, as from an SSH login of a user who
/// lingers, and by reims-ctl's own nmcli everywhere else.
#[test]
fn the_permissions_are_asked_where_qemu_will_run() {
    let asked = |answers, caller_inside, lingers| {
        let manager = UserManager {
            answers,
            caller_inside,
            lingers,
            systemd_run: 262,
        };
        let command = as_qemu(&PERMISSIONS, manager);
        let args = command.get_args().map(|a| a.to_str().unwrap());
        let line: Vec<_> = std::iter::once(command.get_program().to_str().unwrap())
            .chain(args)
            .collect();
        line.join(" ")
    };
    let nmcli = "nmcli -t -f PERMISSION,VALUE general permissions";
    for (answers, caller_inside, lingers) in [
        // A desktop's terminal, whose scope polkit judges as it does the terminal.
        (true, true, false),
        (true, true, true),
        // An SSH login that QEMU stays in.
        (true, false, false),
        (false, false, true),
    ] {
        assert_eq!(asked(answers, caller_inside, lingers), nmcli);
    }
    let lingering = asked(true, false, true);
    if cfg!(target_os = "linux") {
        assert_eq!(
            lingering,
            format!(
                "systemd-run --user --scope --quiet --collect --expand-environment=no -- {nmcli}"
            )
        );
    } else {
        assert_eq!(lingering, nmcli);
    }
}

/// What this host gives a VM started from here, printed: for a run by hand in each kind of login
/// session.
#[test]
#[ignore = "reads this host's NetworkManager"]
fn this_hosts_radio_is_read() {
    let manager = UserManager::current();
    let here = nmcli(&PERMISSIONS);
    let read = |answer: &Answer| match answer {
        Answer::Said(s) => permission(s, NETWORK_CONTROL).map(str::to_owned),
        _ => None,
    };
    println!(
        "asked in a scope: {}; here {:?}, where QEMU will run {:?}; a VM: {:?}",
        manager.takes_in(),
        read(&here),
        read(&nmcli_as_qemu(&PERMISSIONS)),
        radio(&nmcli_as_qemu, &|| manager.has_qemu()).map_err(|no| no.to_string())
    );
}

/// Who is refused is told by where QEMU would run: in the SSH session itself, for which the
/// desktop is the way out, or under the user's manager, for which somebody has to be logged in at
/// the computer.
#[test]
fn a_refusal_says_what_to_do_about_it() {
    let refused = |under_manager| {
        let nmcli = |args: &[&str]| match args.last() {
            Some(&"general") => said(RUNNING),
            Some(&"device") => said(DEVICES),
            _ => said(&PERMITTED.replace(":yes", ":auth")),
        };
        radio(&nmcli, &|| under_manager).unwrap_err()
    };
    assert_eq!(refused(false), NoWifi::NotPermitted);
    assert_eq!(refused(true), NoWifi::NobodyAtTheComputer);
    let line = NoWifi::NotPermitted.to_string();
    assert!(
        line.contains("over SSH") && line.contains("own desktop"),
        "{line}"
    );
    let line = NoWifi::NobodyAtTheComputer.to_string();
    assert!(line.contains("logged in at the computer itself"), "{line}");
    assert!(!line.contains("SSH"), "{line}");
}

/// A VM that runs with the card isn't told that this session may not have it, as where `show` runs
/// over SSH and the VM was started at the desktop. Any other thing in the way is told of it too.
#[test]
fn a_running_vm_with_the_card_is_not_told_of_this_session() {
    let halves = |no| Halves {
        wifi: Err(no),
        bluetooth: Ok(()),
    };
    for no in [NoWifi::NotPermitted, NoWifi::NobodyAtTheComputer] {
        assert!(as_it_runs(halves(no), || true).wifi.is_ok());
        assert_eq!(as_it_runs(halves(no), || false), halves(no));
    }
    let gone = halves(NoWifi::NotRunning);
    assert_eq!(as_it_runs(gone, || panic!("asked of QEMU")), gone);
}

/// What a VM that runs has of the sharing services is read off its QEMU's command, whose arguments a
/// NUL ends each, and one that doesn't run has nothing of them.
#[test]
fn a_running_vm_says_which_services_it_uses() {
    let used = |args: &[&str]| used(&args.join("\0"));
    let of = |bluetooth, airdrop| Uses { bluetooth, airdrop };
    let (wifi, bluetooth) = ("reims-wlan,id=wlan", "usb-reims-bt,id=bt,bus=btusb.0");
    assert_eq!(used(&["qemu", "-device", wifi]), of(false, false));
    assert_eq!(
        used(&["-device", wifi, "-device", bluetooth]),
        of(true, false)
    );
    let airdrop = format!("{wifi},awdl={}", bluetooth_sharing::AIRDROP_SOCKET);
    assert_eq!(
        used(&["-device", &airdrop, "-device", bluetooth]),
        of(true, true)
    );
}

/// A VM with its network off gets no Wi-Fi, and one on a QEMU without the card none either; its
/// Bluetooth is a matter of its own: the adapter first, then QEMU's, then the service.
#[test]
fn each_half_is_told_apart_from_the_other() {
    let nmcli = |args: &[&str]| -> Answer { panic!("{args:?}") };
    let halves = |network, adapter, sharing, qemu: bool| {
        let asks = Asks {
            nmcli: &nmcli,
            under_manager: &|| false,
            adapters: &|| panic!("Windows' adapters"),
            adapter: &|| adapter,
            sharing: &|| sharing,
            qemu_has: &|_, _| qemu,
            takes_radio: &|_| panic!("the card's radio"),
        };
        let graphics = Graphics::ReimsVgpu;
        let halves = halves_with(Profile::Q35X86_64, graphics, network, LINUX, &asks).unwrap();
        (halves.wifi, halves.bluetooth)
    };
    let off = Err(NoWifi::NetworkOff);
    for (sharing, bluetooth) in [
        (State::Ready, Ok(())),
        (State::NotInstalled, Err(NoBluetooth::NotInstalled)),
        (State::AnotherUsers, Err(NoBluetooth::AnotherUsers)),
        (State::NotListening, Err(NoBluetooth::NotListening)),
        (State::NoSystemd, Err(NoBluetooth::NoSystemd)),
    ] {
        assert_eq!(halves(false, true, sharing, true), (off, bluetooth));
    }
    let none = Err(NoBluetooth::NoAdapter);
    assert_eq!(halves(false, false, State::Ready, true), (off, none));
    assert_eq!(
        halves(true, true, State::Ready, false),
        (Err(NoWifi::OldQemu), Err(NoBluetooth::OldQemu))
    );
}

/// Other hosts and VMs on VMware SVGA are refused before the host is asked anything.
#[test]
fn vms_that_cannot_have_it_are_refused() {
    let nmcli = |args: &[&str]| -> Answer { panic!("{args:?}") };
    let asks = Asks {
        nmcli: &nmcli,
        under_manager: &|| false,
        adapters: &|| panic!("Windows' adapters"),
        adapter: &|| panic!("the adapter"),
        sharing: &|| panic!("the service"),
        qemu_has: &|_, _| panic!("QEMU"),
        takes_radio: &|_| panic!("the card's radio"),
    };
    for os in [Os::Mac, Os::Other] {
        let host = Host { os, ..LINUX };
        for profile in [Profile::Q35X86_64, Profile::VmappleArm64] {
            let refused = halves_with(profile, Graphics::ReimsVgpu, true, host, &asks);
            assert_eq!(refused, Err(Refusal::OtherHost));
        }
    }
    for host in [LINUX, WINDOWS] {
        let graphics = Graphics::VmwareSvga;
        let svga = halves_with(Profile::Q35X86_64, graphics, true, host, &asks);
        assert_eq!(svga, Err(Refusal::VmwareSvga));
    }
    let (arm64, graphics) = (Profile::VmappleArm64, Graphics::ReimsVgpu);
    let on_windows = halves_with(arm64, graphics, true, WINDOWS, &asks);
    assert_eq!(on_windows, Err(Refusal::Arm64));
    assert_eq!(
        Refusal::VmwareSvga.to_string(),
        "wireless gives a VM this host's Wi-Fi and Bluetooth through reims-vgpu's macOS drivers, \
         which a VM on VMware SVGA doesn't have: --graphics reims-vgpu gives it those"
    );
}

/// An arm64 VM gets the Wi-Fi an x86-64 one would, and no Bluetooth, for which the host is not
/// asked; so it is refused where it can have no Wi-Fi.
#[test]
fn an_arm64_vm_has_the_wifi_alone() {
    for devices in [DEVICES, "ethernet:connected\n"] {
        let nmcli = |args: &[&str]| match args.last() {
            Some(&"general") => said(RUNNING),
            Some(&"device") => said(devices),
            _ => said(PERMITTED),
        };
        let asks = Asks {
            nmcli: &nmcli,
            under_manager: &|| false,
            adapters: &|| panic!("Windows' adapters"),
            adapter: &|| panic!("the adapter"),
            sharing: &|| panic!("the service"),
            qemu_has: &|device, _| device == WIFI_DEVICE,
            takes_radio: &|_| panic!("the card's radio"),
        };
        let arm64 = Profile::VmappleArm64;
        let halves = halves_with(arm64, Graphics::ReimsVgpu, true, LINUX, &asks).unwrap();
        assert_eq!(halves.bluetooth, Err(NoBluetooth::Arm64));
        if devices == DEVICES {
            assert_eq!(halves.wifi, Ok(()));
            assert_eq!(refused(halves), Ok(()));
            assert_eq!(
                missing(halves),
                ["No Bluetooth: arm64 VMs don't have it yet"]
            );
        } else {
            let (wifi, bluetooth) = (NoWifi::NoRadio, NoBluetooth::Arm64);
            assert_eq!(refused(halves), Err(Refusal::Neither(wifi, bluetooth)));
        }
    }
}

/// The toggle is refused only where neither half can be had, with both reasons. A Bluetooth
/// adapter that wants its service installed is one that can be.
#[test]
fn only_neither_half_is_refused() {
    let halves = |wifi, bluetooth| Halves { wifi, bluetooth };
    let no_radio = Err(NoWifi::NoRadio);
    let no_adapter = Err(NoBluetooth::NoAdapter);
    assert_eq!(refused(halves(Ok(()), no_adapter)), Ok(()));
    for bluetooth in [
        Ok(()),
        Err(NoBluetooth::NotInstalled),
        Err(NoBluetooth::AnotherUsers),
        Err(NoBluetooth::NotListening),
    ] {
        assert_eq!(refused(halves(no_radio, bluetooth)), Ok(()));
    }
    let refusal = refused(halves(no_radio, no_adapter)).unwrap_err();
    assert_eq!(
        refusal.to_string(),
        "wireless gives a VM this host's Wi-Fi and Bluetooth, and neither can be had here. Wi-Fi: \
         NetworkManager manages no Wi-Fi radio on this host. Bluetooth: this host has no Bluetooth \
         adapter"
    );
}

/// The host's adapter given as a USB device too leaves wireless none to share, which the VM's owner
/// is told with the command that takes it back.
#[test]
fn a_second_bluetooth_adapter_is_told() {
    let adapter = || UsbDevice {
        id: "8087:0032".into(),
        port: None,
        name: "AX210".into(),
        serial: None,
    };
    let named = |profile, os| two_adapters(profile, os, "t", || Some(adapter()));
    let said = named(Profile::Q35X86_64, Os::Linux).unwrap();
    for part in [
        "AX210 (8087:0032)",
        "USB device",
        "reims-ctl usb t --remove 8087:0032",
    ] {
        assert!(said.contains(part), "{said}");
    }
    // Wireless has no Bluetooth there, and the device is the VM's one adapter.
    assert_eq!(named(Profile::VmappleArm64, Os::Linux), None);
    assert_eq!(named(Profile::Q35X86_64, Os::Windows), None);
    let none = two_adapters(Profile::Q35X86_64, Os::Linux, "t", || None);
    assert_eq!(none, None);
}

/// On iwd, what macOS 15 and earlier can't join there is told by what the session may save, and
/// nothing where macOS gives the password.
#[test]
fn what_iwd_takes_no_key_for_is_told() {
    let macos = |version: &str| Macos {
        version: version.into(),
        build: None,
    };
    let told = |held: Option<&[Macos]>, may: &str| {
        let out = format!("{NETWORK_CONTROL}:yes\n{SAVE_FOR_ALL}:{may}\n");
        no_new_networks(held, &|_| Answer::Said(out.clone()))
    };
    let old = [macos("26.7.5"), macos("15.8.2")];
    for held in [None, Some(&[][..]), Some(&old[..])] {
        for (may, which) in [
            ("no", "with a password"),
            ("auth", "with a password"),
            ("yes", "that offers WPA3"),
        ] {
            let said = told(held, may).unwrap();
            assert!(said.contains(which), "{said}");
            assert!(said.contains("on this computer first"), "{said}");
        }
    }
    assert_eq!(told(Some(&old[..1]), "no"), None);
    assert_eq!(no_new_networks(None, &|_| Answer::Late), None);
}

/// What a VM does without is a sentence a half, and nothing where it has both.
#[test]
fn a_missing_half_is_one_sentence() {
    let both = Halves {
        wifi: Ok(()),
        bluetooth: Ok(()),
    };
    assert!(missing(both).is_empty());
    let one = Halves {
        bluetooth: Err(NoBluetooth::NotInstalled),
        ..both
    };
    assert_eq!(
        missing(one),
        [
            "No Bluetooth: this host's Bluetooth sharing service isn't installed: \
          reims-ctl bluetooth-sharing install installs it"
        ]
    );
}

/// What a VM gets of a Windows host whose Wi-Fi service answers `adapters`, its network on where
/// `network`, on a QEMU whose card takes that host's radio where `takes`. Nothing of Linux's is
/// asked.
fn on_windows(adapters: Result<u32, u32>, network: bool, takes: bool) -> Halves {
    let asks = Asks {
        nmcli: &|args| panic!("{args:?}"),
        under_manager: &|| false,
        adapters: &|| adapters,
        adapter: &|| panic!("the adapter"),
        sharing: &|| panic!("the service"),
        qemu_has: &|_, _| panic!("Linux's card"),
        takes_radio: &|radio| {
            assert_eq!(radio, "native-wifi");
            takes
        },
    };
    let graphics = Graphics::ReimsVgpu;
    halves_with(Profile::Q35X86_64, graphics, network, WINDOWS, &asks).unwrap()
}

/// A Windows host whose service lists an adapter gives its Wi-Fi alone; that there is no Bluetooth
/// is not said of every start, but as wireless is turned on, and no sharing service is offered for
/// it. Each thing in the way of the Wi-Fi keeps the toggle from being turned on, with what to do.
#[test]
fn a_windows_host_gives_its_wifi_alone() {
    let given = on_windows(Ok(1), true, true);
    assert_eq!(given.wifi, Ok(()));
    assert_eq!(given.bluetooth, Err(NoBluetooth::Windows));
    assert!(!NoBluetooth::Windows.is_the_services());
    // Nor is one offered that would refuse.
    assert!(!NoBluetooth::NoSystemd.is_the_services());
    assert!(bluetooth_sharing::installable(WINDOWS).is_err());
    assert_eq!(refused(given), Ok(()));
    assert!(missing(given).is_empty());

    let not_running = "Windows' Wi-Fi service, WLAN AutoConfig, doesn't run: start it in Windows' \
                       Services";
    for (halves, no, why) in [
        (
            on_windows(Ok(0), true, true),
            NoWifi::NoAdapter,
            "Windows lists no Wi-Fi adapter on this PC: plug one in, or turn it on in Windows' \
             Device Manager",
        ),
        // ERROR_SERVICE_NOT_ACTIVE, and RPC_S_SERVER_UNAVAILABLE.
        (
            on_windows(Err(1062), true, true),
            NoWifi::ServiceOff,
            not_running,
        ),
        (
            on_windows(Err(1722), true, true),
            NoWifi::ServiceOff,
            not_running,
        ),
        (
            on_windows(Err(126), true, true),
            NoWifi::NoService,
            "this Windows has no Wi-Fi service: a Windows Server has it once its Wireless LAN \
             Service feature is added",
        ),
        (
            on_windows(Ok(1), false, true),
            NoWifi::NetworkOff,
            "the VM's network is off, which its Wi-Fi uses too",
        ),
    ] {
        assert_eq!(halves.wifi, Err(no));
        assert_eq!(missing(halves), [format!("No Wi-Fi: {why}")]);
        let refusal = refused(halves).unwrap_err();
        assert_eq!(refusal, Refusal::NoWifi(no));
        assert_eq!(
            refusal.to_string(),
            format!("wireless gives a VM this host's Wi-Fi, which can't be had here: {why}")
        );
    }
    let old = on_windows(Ok(1), true, false);
    assert_eq!(old.wifi, Err(NoWifi::OldQemu));
}

/// What is told as wireless is turned on: nothing on Linux; on Windows that it is Wi-Fi alone, and
/// that Windows may ask for the location, where it asks for one and has it on.
#[test]
fn windows_own_ways_are_told_once() {
    assert!(told_once_with(LINUX, None).is_empty());
    let bluetooth = "No Bluetooth: on a Windows host, wireless gives a VM Wi-Fi only";
    for location in [None, Some(false)] {
        assert_eq!(told_once_with(WINDOWS, location), [bluetooth]);
    }
    assert_eq!(
        told_once_with(WINDOWS, Some(true)),
        [
            bluetooth,
            "Windows may ask whether QEMU, which runs the VM, may use your location, as Wi-Fi \
             networks tell where a PC is: without a yes, macOS finds no networks"
        ]
    );
}

/// Where Windows' location is off, or Windows kept the networks from the VM's last run, a warning
/// says where to look. The VM keeps its card, so it is no missing half.
#[test]
fn a_location_that_is_off_is_told() {
    for location in [None, Some(true)] {
        assert_eq!(no_networks(location, false, false), None);
        assert_eq!(
            no_networks(location, true, true).unwrap(),
            "Windows showed the VM no Wi-Fi networks in its last run: check in Windows' Settings, \
             under Privacy & security > Location, that location is on, for desktop apps and for QEMU"
        );
    }
    for refused in [false, true] {
        assert_eq!(
            no_networks(Some(false), refused, refused).unwrap(),
            "Windows' location is off, and without it Windows may show macOS no Wi-Fi networks: \
             turn it on in Windows' Settings, under Privacy & security > Location, for desktop apps \
             too"
        );
    }
}

/// The library's line of Windows' refusal, in QEMU's log of the VM's last run, has the warning name
/// the location switch though the switches read as on; no such line, or one of a run before, or the
/// line after it that Windows shows the networks now, none. The line of an adapter whose scans fail
/// is read the same way.
#[test]
fn a_refusal_in_the_vms_log_names_the_location_switch() {
    let env = crate::testenv::Env::new("wifi-refused");
    let config = "name = \"t\"\nprofile = \"q35-x86_64\"\ncpus = 2\nmemory_mib = 4096\n\
                  disk = \"disk.qcow2\"\n[q35]\nopencore = \"opencore.qcow2\"\n\
                  firmware_code = \"OVMF_CODE.fd\"\nfirmware_vars = \"OVMF_VARS.fd\"\n";
    let vm = Vm {
        dir: env.root.join("t"),
        config: toml::from_str(config).unwrap(),
    };
    std::fs::create_dir_all(vm.qemu_log().parent().unwrap()).unwrap();
    let said = |log: &str| {
        std::fs::write(vm.qemu_log(), log).unwrap();
        no_networks_of(&vm, Some(true))
    };
    let refused = "reims-vgpu: station: Windows doesn't let this process see Wi-Fi networks: its \
                   location setting is off for desktop apps\n";
    let names = said(&format!("qemu -M q35\n----\nready\n{refused}more\n")).unwrap();
    assert!(names.contains("Privacy & security > Location"), "{names}");
    assert_eq!(said("qemu -M q35\n----\nready\n"), None);
    assert_eq!(said(&format!("{refused}----\nready\n")), None);
    // A yes comes when it comes: long into the run, too.
    let shown = "reims-vgpu: station: Windows lets this process see Wi-Fi networks now\n";
    let counts = "reims-vgpu: degradation counts:\n".repeat(10_000);
    let run = format!("qemu -M q35\n----\n{refused}{counts}{shown}{counts}");
    assert_eq!(said(&run), None);
    assert!(said(&format!("{run}{refused}")).is_some());
    // So it is with an adapter that can't look for networks, whose sentence is another.
    let deaf = "reims-vgpu: station: this computer's Wi-Fi can't look for networks: for two \
                minutes every scan of Windows has failed, reason 0xc0000001\n";
    let hears = "reims-vgpu: station: this computer's Wi-Fi looks for networks again\n";
    let names = said(&format!("----\n{deaf}more\n")).unwrap();
    assert!(names.contains("Device Manager"), "{names}");
    assert_eq!(said(&format!("----\n{deaf}{hears}more\n")), None);
    assert_eq!(said(&format!("----\n{deaf}----\nready\n")), None);
}

/// The two addresses follow the network card's in its last byte, past its end too, in QEMU's
/// form.
#[test]
fn the_addresses_are_beside_the_cards() {
    assert_eq!(address("52:54:00:7b:0f:9a", 1), "52:54:00:7b:0f:9b");
    assert_eq!(address("52-54-00-7B-0F-FF", 2), "52:54:00:7B:0F:01");
}

/// A command that does not end in time is stopped, and one that is not there, fails or speaks is
/// told apart.
#[cfg(unix)]
#[test]
fn a_command_that_hangs_is_given_up() {
    let sh = |script: &str, wait| answer(Command::new("/bin/sh").args(["-c", script]), wait);
    let long = Duration::from_secs(60);
    let asked = Instant::now();
    assert_eq!(sh("exec sleep 60", Duration::from_millis(50)), Answer::Late);
    assert!(asked.elapsed() < Duration::from_secs(30));
    assert_eq!(sh("echo running", long), said(RUNNING));
    assert_eq!(sh("echo running; exit 8", long), Answer::Failed);
    let none = answer(&mut Command::new("/no/such/nmcli"), long);
    assert_eq!(none, Answer::NotInstalled);
}

/// A VM whose disk holds a macOS that no driver of the card starts in is told so, with the releases
/// that have one; and one whose disk doesn't say, an x86-64 one, is told nothing.
#[test]
fn a_macos_without_a_driver_is_named() {
    let held = |versions: &[&str]| -> Vec<Macos> {
        let of = |v: &&str| Macos {
            version: (*v).into(),
            build: None,
        };
        versions.iter().map(of).collect()
    };
    let (x86, arm64) = (Profile::Q35X86_64, Profile::VmappleArm64);
    let says = |profile, versions: &[&str]| no_driver(profile, Some(&held(versions)));
    assert_eq!(
        says(x86, &["26.5.1"]).unwrap(),
        "No Wi-Fi in macOS 26.5.1: we have no driver for its Wi-Fi card yet, so the VM stays online \
         over its wired network. Wi-Fi works in macOS 26.7.5: update macOS in the VM"
    );
    assert_eq!(
        says(x86, &["27.0"]).unwrap(),
        "No Wi-Fi in macOS 27.0: we have no driver for its Wi-Fi card yet, so the VM stays online \
         over its wired network. Wi-Fi works in macOS 11.7.11, 12.7.6, 13.7.8, 14.8.9, 14.8.10, \
         15.7.9, 15.8.2, 15.8.5, 26.6.1, 26.6.2, 26.7.2 and 26.7.5"
    );
    let older = says(x86, &["14.3.1", "15.6.1"]).unwrap();
    assert!(older.contains("in macOS 14.3.1 and 15.6.1: we"), "{older}");
    assert!(older.ends_with("in macOS 14.8.10 and 15.8.5: update macOS in the VM"));
    // One of them has no update with Wi-Fi: the list says it all.
    let mixed = says(x86, &["15.6.1", "27.0"]).unwrap();
    assert!(mixed.ends_with("26.7.2 and 26.7.5"), "{mixed}");
    assert_eq!(
        says(arm64, &["26.7.2", "26.6.2", "27.0"]).unwrap(),
        "No Wi-Fi in macOS 26.7.2 and 27.0: we have no driver for its Wi-Fi card yet, so the VM \
         stays online over its wired network. Wi-Fi works in macOS 14.6.1, 15.6.1, 26.6.2, 27.3 \
         and 27.3.1"
    );
    assert_eq!(says(x86, &["26.7.2"]), None);
    for with in ["26.6.2", "27.3", "27.3.1"] {
        assert_eq!(says(arm64, &[with]), None, "{with}");
    }
    let build = |version: &str, build: &str| Macos {
        version: version.into(),
        build: Some(build.into()),
    };
    assert_eq!(no_driver(x86, Some(&[build("26.7.2", "25G332")])), None);
    assert_eq!(no_driver(x86, Some(&[build("15.8.5", "24H350")])), None);
    assert_eq!(no_driver(x86, Some(&[build("14.8.10", "23J643")])), None);
    assert_eq!(no_driver(x86, Some(&[build("15.8", "24H23")])), None);
    assert_eq!(no_driver(x86, Some(&[build("15.8.1", "24H32")])), None);
    assert_eq!(no_driver(x86, Some(&[build("15.8.3", "24H241")])), None);
    assert_eq!(no_driver(x86, Some(&[build("15.8.4", "24H326")])), None);
    assert_eq!(no_driver(x86, Some(&[build("26.6.2", "25G83")])), None);
    assert_eq!(no_driver(x86, Some(&[build("26.7", "25G229")])), None);
    assert_eq!(no_driver(x86, Some(&[build("26.7.1", "25G241")])), None);
    assert_eq!(no_driver(x86, Some(&[build("26.7.3", "25G342")])), None);
    assert_eq!(no_driver(x86, Some(&[build("26.7.4", "25G429")])), None);
    assert_eq!(no_driver(x86, Some(&[build("11.7.10", "20G1427")])), None);
    let another = no_driver(x86, Some(&[build("26.7.2", "25G999")])).unwrap();
    assert!(another.starts_with("No Wi-Fi in macOS 26.7.2 (25G999): we have"));
    // One newer than all of its major version that have a driver is told of in another sentence.
    let unknown = |profile, held: Option<&[Macos]>, refused: bool| {
        unknown_build(profile, held, || refused, true)
    };
    for newer in ["26.7.6", "26.10", "15.8.6", "14.8.11"] {
        assert_eq!(says(x86, &[newer]), None, "{newer}");
        assert_eq!(
            unknown(x86, Some(&held(&[newer])), false).unwrap(),
            format!(
                "This reims-ctl doesn't know macOS {newer} yet, so the VM has no Wi-Fi there and \
                 stays online over its wired network; Bluetooth works. Look for an update of \
                 reims-ctl"
            )
        );
    }
    let two = ["26.7.6", "12.5"];
    assert!(says(x86, &two).unwrap().contains("in macOS 12.5: we"));
    let no_bluetooth = unknown_build(x86, Some(&held(&two)), || false, false).unwrap();
    assert!(no_bluetooth.contains("macOS 26.7.6 yet") && !no_bluetooth.contains("Bluetooth"));
    for other in ["26.7.5", "26.5", "15.6.1", "27.0", "10.15.7"] {
        assert_eq!(unknown(x86, Some(&held(&[other])), true), None, "{other}");
    }
    assert_eq!(unknown(arm64, Some(&held(&["26.7.2"])), false), None);
    // Where the disk doesn't tell, the driver's own word does.
    assert_eq!(unknown(x86, None, false), None);
    assert!(
        (unknown(x86, None, true).unwrap())
            .starts_with("This reims-ctl doesn't know this VM's macOS build yet, so the VM has no")
    );
    assert_eq!(no_driver(x86, None), None);
    assert_eq!(
        no_driver(arm64, None).unwrap(),
        "Wi-Fi works in macOS 14.6.1, 15.6.1, 26.6.2, 27.3 and 27.3.1. Any other macOS shows no \
         Wi-Fi and stays on the wired network"
    );
}
