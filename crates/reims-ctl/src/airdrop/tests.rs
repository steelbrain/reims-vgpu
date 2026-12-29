use super::*;
use crate::wireless::{NoBluetooth, NoWifi};

const BOTH: Halves = Halves {
    wifi: Ok(()),
    bluetooth: Ok(()),
};

fn card(can: bool) -> Card {
    Card {
        says: "This computer's card says so.".into(),
        can,
        airplay: None,
    }
}

/// A VM has AirDrop where the card can do it, the VM gets both halves and the service listens; what
/// can't be mended is told before what one command mends.
#[test]
fn each_thing_in_the_way_is_told_as_itself() {
    let of = |profile, halves, can, sharing| {
        AirDrop::with(profile, halves, card(can), &|| served(sharing, false))
    };
    let x86 = Profile::Q35X86_64;
    let given = of(x86, BOTH, true, State::Ready);
    assert_eq!(given.given, Ok(()));
    assert_eq!(
        given.says(),
        "This computer's card says so. With AirDrop set to Everyone, macOS 26.7.2, 26.6.2, \
         15.8.5, 15.8.2 and 11.7.11 send and receive files, and 14.8.10, 14.8.9, \
         13.7.8 and 12.7.6 receive them."
    );
    let no_wifi = Halves {
        wifi: Err(NoWifi::NoRadio),
        ..BOTH
    };
    let no_bluetooth = Halves {
        bluetooth: Err(NoBluetooth::NotInstalled),
        ..BOTH
    };
    let install = "reims-ctl bluetooth-sharing install";
    for (airdrop, no, says) in [
        (
            of(x86, no_bluetooth, false, State::NotInstalled),
            No::Card,
            card(false).says,
        ),
        (
            of(x86, no_wifi, true, State::NotInstalled),
            No::NeedsBoth,
            "it needs both this host's Wi-Fi and its Bluetooth, and the VM doesn't get both".into(),
        ),
        (
            of(x86, no_bluetooth, true, State::Ready),
            No::NeedsBoth,
            No::NeedsBoth.to_string(),
        ),
        (
            of(x86, BOTH, true, State::NotInstalled),
            No::NotInstalled,
            format!(
                "this computer's Wi-Fi card can do it, but its service isn't installed: {install} \
                 installs it"
            ),
        ),
        (
            of(x86, BOTH, true, State::AnotherUsers),
            No::AnotherUsers,
            format!(
                "this host's AirDrop service is another user's: {install} makes it yours instead"
            ),
        ),
        (
            of(x86, BOTH, true, State::NotListening),
            No::NotListening,
            format!(
                "this host's AirDrop service is stopped (systemctl status reims-vgpu-awdl-radio \
                 says why): {install} starts it again"
            ),
        ),
    ] {
        assert_eq!(airdrop.given, Err(no));
        assert_eq!(airdrop.says(), says);
        let services = says.contains(install);
        assert_eq!(no.is_the_services(), services, "{no:?}");
    }
}

/// An arm64 VM is given the link where an x86-64 one is, and only there. It is told of no AirDrop
/// either way, nor of what an installed service would give it.
#[test]
fn an_arm64_vm_has_the_link_by_the_same_rule_and_is_told_of_no_airdrop() {
    let no_bluetooth = Halves {
        bluetooth: Err(NoBluetooth::Arm64),
        ..BOTH
    };
    for (halves, can, sharing) in [
        (BOTH, true, State::Ready),
        (no_bluetooth, true, State::Ready),
        (BOTH, false, State::Ready),
        (BOTH, true, State::NotInstalled),
    ] {
        let of = |profile| AirDrop::with(profile, halves, card(can), &|| served(sharing, false));
        let arm64 = of(Profile::VmappleArm64);
        assert_eq!(arm64.given, of(Profile::Q35X86_64).given);
        assert_eq!(
            arm64.given.is_ok(),
            halves == BOTH && can && sharing == State::Ready
        );
        assert_eq!(arm64.says(), "arm64 VMs don't have it yet");
    }
}

/// `reims-ctl bluetooth-sharing` says what the card can, and what the service lacks where it can,
/// or that it is an older install's.
#[test]
fn the_services_state_is_told_where_the_card_can() {
    let says = "AirDrop: This computer's card says so.";
    let of = |can, sharing, old| says_of(&card(can), served(sharing, false), old);
    assert_eq!(of(true, State::Ready, false), says);
    assert_eq!(of(false, State::NotInstalled, false), says);
    assert_eq!(
        of(true, State::NotInstalled, false),
        format!("AirDrop: {}.", No::NotInstalled)
    );
    assert_eq!(
        of(true, State::Ready, true),
        format!(
            "{says} Its service is from an earlier version: reims-ctl bluetooth-sharing install \
             renews it."
        )
    );
}

/// A service that would try a card this computer uses is told of before anything else, with what
/// the card can where that isn't all there is.
#[test]
fn a_service_that_is_not_to_be_used_is_told_first() {
    let older = "this host's AirDrop service is from an earlier version of reims-vgpu, which can cut \
                 this computer off its Wi-Fi, so no VM uses it any more: reims-ctl bluetooth-sharing \
                 install renews it";
    let no_bluetooth = Halves {
        bluetooth: Err(NoBluetooth::NotInstalled),
        ..BOTH
    };
    for sharing in [State::Ready, State::NotListening] {
        let of = |halves, can| {
            let served = || served(sharing, true);
            AirDrop::with(Profile::Q35X86_64, halves, card(can), &served)
        };
        for (halves, can, says) in [
            (BOTH, true, older.to_string()),
            (no_bluetooth, true, older.to_string()),
            (
                BOTH,
                false,
                format!("This computer's card says so. And {older}"),
            ),
        ] {
            let airdrop = of(halves, can);
            assert_eq!(airdrop.given, Err(No::Older));
            assert_eq!(airdrop.says(), says);
            assert_eq!(
                airdrop.airplay_says(None).unwrap(),
                "It can't: it needs this computer's AirDrop service, which is from an earlier \
                 version of reims-vgpu. The AirDrop line says what to do."
            );
        }
        let said = |can| says_of(&card(can), served(sharing, true), true);
        assert_eq!(said(true), format!("AirDrop: {older}."));
        assert_eq!(
            said(false),
            format!("AirDrop: This computer's card says so. And {older}.")
        );
    }
    assert!(No::Older.is_the_services());
    // One that is another user's or not there is told of as that.
    assert_eq!(served(State::NotInstalled, true), Err(No::NotInstalled));
    assert_eq!(served(State::AnotherUsers, true), Err(No::AnotherUsers));
}

/// Of AirPlay a VM is told what the service's program says of it where it has AirDrop, and else
/// what is in the way.
#[test]
fn airplay_is_spoken_of_with_what_is_in_its_way() {
    let of = |halves, can, sharing, airplay: Option<&str>| {
        let airplay = airplay.map(Into::into);
        let card = Card {
            airplay,
            ..card(can)
        };
        let served = || served(sharing, false);
        AirDrop::with(Profile::Q35X86_64, halves, card, &served).airplay_says(None)
    };
    let says = Some("It can't: a reason.");
    let needs = "It needs macOS 26 in the VM, with AirPlay Receiver set to Everyone. A VM looks once, \
                 as it starts: after a change, shut it down and start it again.";
    assert_eq!(
        of(BOTH, true, State::Ready, says).unwrap(),
        format!("It can't: a reason. {needs}")
    );
    assert_eq!(
        of(BOTH, true, State::Ready, None).unwrap(),
        format!(
            "This computer's AirDrop service doesn't say whether it can now. The AirDrop line says \
             when the Wi-Fi card can carry AirDrop, which AirPlay needs too. {needs}"
        )
    );
    let no_wifi = Halves {
        wifi: Err(NoWifi::NoRadio),
        ..BOTH
    };
    let no_bluetooth = Halves {
        bluetooth: Err(NoBluetooth::NoAdapter),
        ..BOTH
    };
    let neither = Halves {
        wifi: no_wifi.wifi,
        ..no_bluetooth
    };
    for (halves, can, sharing, why) in [
        (
            no_bluetooth,
            true,
            State::Ready,
            "it needs a Bluetooth adapter that this computer shares with the VM.",
        ),
        (
            no_wifi,
            true,
            State::Ready,
            "it needs this computer's Wi-Fi, which the VM doesn't get.",
        ),
        (
            neither,
            true,
            State::Ready,
            "it needs this computer's Wi-Fi and a Bluetooth adapter that this computer shares with \
             the VM, and the VM gets neither.",
        ),
        (
            BOTH,
            false,
            State::Ready,
            "it needs AirDrop's link on this computer's Wi-Fi card, which the VM doesn't get. The \
             AirDrop line says why.",
        ),
        (
            BOTH,
            true,
            State::NotInstalled,
            "it needs this computer's AirDrop service, which isn't installed. The AirDrop line says \
             what to do.",
        ),
        (
            BOTH,
            true,
            State::AnotherUsers,
            "it needs this computer's AirDrop service, which is another user's. The AirDrop line \
             says what to do.",
        ),
        (
            BOTH,
            true,
            State::NotListening,
            "it needs this computer's AirDrop service, which is stopped. The AirDrop line says what \
             to do.",
        ),
    ] {
        let line = of(halves, can, sharing, says).unwrap();
        assert_eq!(line, format!("It can't: {why}"));
    }
}

/// A VM whose disk holds only other macOS releases than AirPlay is for is told that, whatever else
/// is missing. One whose disk holds macOS 26 beside another, or doesn't tell, is not, and an arm64
/// VM is told nothing.
#[test]
fn a_vm_without_a_macos_for_airplay_is_told_that_first() {
    let held = |versions: &[&str]| -> Vec<Macos> {
        let macos = |v: &&str| Macos {
            version: v.to_string(),
            build: None,
        };
        versions.iter().map(macos).collect()
    };
    let no_bluetooth = Halves {
        bluetooth: Err(NoBluetooth::NoAdapter),
        ..BOTH
    };
    for halves in [BOTH, no_bluetooth] {
        let of = |profile, held: Option<&[Macos]>| {
            let served = || served(State::Ready, false);
            let airdrop = AirDrop::with(profile, halves, card(true), &served);
            airdrop.airplay_says(held)
        };
        let x86 = |versions: &[&str]| of(Profile::Q35X86_64, Some(&held(versions)));
        let other = Some("It can't: it needs macOS 26 in the VM.".to_string());
        let unknown = of(Profile::Q35X86_64, None);
        assert_ne!(unknown, other);
        for not_told in [&[][..], &["26.7.2"], &["15.8.5", "26.0"]] {
            assert_eq!(x86(not_told), unknown);
        }
        assert_eq!(x86(&["15.8.5"]), other);
        assert_eq!(x86(&["11.7.11", "14.8.10"]), other);
        for version in ["26.7.2", "15.8.5"] {
            assert_eq!(of(Profile::VmappleArm64, Some(&held(&[version]))), None);
        }
    }
}

/// The card's answer is the first line the service's program says, and whether it ended well. One
/// that says nothing, is not there or does not end can't have AirDrop.
#[cfg(unix)]
#[test]
fn the_program_says_what_the_card_can() {
    let sh = |script: &str| asked(Command::new("/bin/sh").args(["-c", script]));
    let says = "echo \"This computer's card says so.\"";
    assert_eq!(sh(says), card(true));
    assert_eq!(sh(&format!("{says}; exit 1")), card(false));
    // A second line is on AirPlay.
    let airplay = Some("And so of AirPlay.".into());
    let more = format!("{says}; echo And so of AirPlay.; echo more");
    assert_eq!(
        sh(&more),
        Card {
            airplay,
            ..card(true)
        }
    );
    for silent in ["exit 0", "echo; exit 0", "echo no >&2; exit 1"] {
        let card = sh(silent);
        assert!(!card.can, "{silent}");
        assert!(
            card.says.contains("doesn't say whether"),
            "{silent}: {}",
            card.says
        );
    }
    assert!(!asked(&mut Command::new("/nowhere/reims-vgpu-awdl-radio")).can);
}

/// An install has AirDrop only with every part of it, on Linux: without the service's program
/// beside QEMU, or QEMU's own part, reims-ctl says nothing of it, nor on a host without systemd, for
/// which its service is not installed.
#[cfg(unix)]
#[test]
fn an_install_without_a_part_says_nothing_of_it() {
    use crate::host::Arch;
    let env = crate::testenv::Env::new("airdrop-parts");
    crate::testenv::made_up_host(&env);
    let on = |os| Host {
        os,
        arch: Arch::X86_64,
    };
    let bin = |name: &str| env.root.join(name).join("qemu-system-x86_64");
    let qemu = |name: &str, property: &str| {
        std::fs::create_dir_all(env.root.join(name)).unwrap();
        let script = format!("#!/bin/sh\necho '  {property}=<str>'\n");
        crate::testenv::program(&bin(name), &script);
    };
    let service = |name: &str| {
        let script = "#!/bin/sh\necho \"This computer's card says so.\"\n";
        crate::testenv::program(&env.root.join(name).join(NAME), script);
    };
    qemu("whole", "awdl");
    assert_eq!(super::card(on(Os::Linux), &bin("whole")), None);
    service("whole");
    assert_eq!(super::card(on(Os::Linux), &bin("whole")), None);
    crate::testenv::systemd_host(&env);
    assert_eq!(super::card(on(Os::Linux), &bin("whole")), Some(card(true)));
    for os in [Os::Mac, Os::Windows] {
        assert_eq!(super::card(on(os), &bin("whole")), None);
    }
    qemu("older", "wired");
    service("older");
    assert_eq!(super::card(on(Os::Linux), &bin("older")), None);
    let x86 = Profile::Q35X86_64;
    let arm64 = here(Profile::VmappleArm64, on(Os::Linux), &bin("whole"), BOTH);
    assert_eq!(arm64.unwrap().says(), ARM64);
    let lacks = |p| lacks_the_service(p, on(Os::Linux), &bin("whole"), BOTH);
    assert_eq!(lacks(Profile::VmappleArm64), None);
    assert_eq!(here(x86, on(Os::Linux), &bin("older"), BOTH), None);
}
