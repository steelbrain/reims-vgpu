use super::*;
use crate::host::Arch;
use std::cell::RefCell;

const LINUX: Host = Host {
    os: Os::Linux,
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
        adapter: &|| false,
        sharing: &|| State::NotInstalled,
        qemu_has: &|_, _| true,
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

/// A VM with its network off gets no Wi-Fi, and one on a QEMU without the card none either; its
/// Bluetooth is a matter of its own: the adapter first, then QEMU's, then the service.
#[test]
fn each_half_is_told_apart_from_the_other() {
    let nmcli = |args: &[&str]| -> Answer { panic!("{args:?}") };
    let halves = |network, adapter, sharing, qemu: bool| {
        let asks = Asks {
            nmcli: &nmcli,
            adapter: &|| adapter,
            sharing: &|| sharing,
            qemu_has: &|_, _| qemu,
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
        adapter: &|| panic!("the adapter"),
        sharing: &|| panic!("the service"),
        qemu_has: &|_, _| panic!("QEMU"),
    };
    for os in [Os::Mac, Os::Windows, Os::Other] {
        let host = Host { os, ..LINUX };
        for profile in [Profile::Q35X86_64, Profile::VmappleArm64] {
            let refused = halves_with(profile, Graphics::ReimsVgpu, true, host, &asks);
            assert_eq!(refused, Err(Refusal::NotLinux));
        }
    }
    let svga = halves_with(Profile::Q35X86_64, Graphics::VmwareSvga, true, LINUX, &asks);
    assert_eq!(svga, Err(Refusal::VmwareSvga));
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
            adapter: &|| panic!("the adapter"),
            sharing: &|| panic!("the service"),
            qemu_has: &|device, _| device == WIFI_DEVICE,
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
            assert_eq!(arm64_macos(arm64, halves), Some(ARM64_MACOS.into()));
            assert_eq!(arm64_macos(Profile::Q35X86_64, halves), None);
        } else {
            assert_eq!(arm64_macos(arm64, halves), None);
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
