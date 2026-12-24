use super::*;

/// A device's text as `nmcli -t` writes it, with a firmware's version that says too much.
const SHOWN: &str = "\
GENERAL.TYPE:ethernet
GENERAL.DEVICE:en0
GENERAL.STATE:100 (connected)
GENERAL.REASON:0 (No reason given)
GENERAL.DRIVER-VERSION:7.2.4
GENERAL.FIRMWARE-VERSION:
GENERAL.NM-MANAGED:yes

GENERAL.TYPE:wifi
GENERAL.DEVICE:wlan0
GENERAL.STATE:30 (disconnected)
GENERAL.REASON:53 (The Wi-Fi network could not be found)
GENERAL.DRIVER-VERSION:7.2.4-arch1-1
GENERAL.FIRMWARE-VERSION:WLAN.HMT.1.0.c5-00481 2026-01-02 04:05
GENERAL.NM-MANAGED:no
";

#[test]
fn networkmanagers_wifi_devices_are_read_from_its_list() {
    let found = devices(SHOWN);
    assert_eq!(found.len(), 1);
    let d = &found[0];
    assert_eq!((&*d.name, &*d.managed), ("wlan0", "no"));
    assert_eq!(
        stands(&d.state, &d.reason),
        "not connected (the network was not found)"
    );
    assert_eq!(version(&d.driver_version), "7.2.4");
    assert_eq!(
        firmware(&d.firmware),
        "WLAN.HMT.1.0.c5-00481 2026-01-02 (and more)"
    );
    assert_eq!(devices("Error: Zorblatt"), []);
    assert_eq!(stands("100", "0"), "connected");
    assert_eq!(
        stands("120", "77"),
        "the last try failed (NetworkManager's reason 77)"
    );
    assert_eq!(stands("Zorblatt", "Zorblatt"), "not known");
}

#[test]
fn a_firmwares_version_has_no_address() {
    for said in [
        "____010000-20240716163327",
        "89.7207fc64.0 ty-a0-gf-a0-89.uc",
    ] {
        assert_eq!(firmware(said), said);
    }
    for private in [
        "02:00:0a:0b:0c:0d",
        "02-00-0a-0b-0c-0d",
        "02000A0B0C0D",
        "192.168.7.1",
        "Caf\u{e9}",
        "",
    ] {
        assert_eq!(firmware(private), "not known", "{private}");
    }
}

#[test]
fn the_last_failure_is_the_cards_and_in_known_words() {
    let entry = |device: &str, change: &str| {
        let message =
            format!("<info>  [1798107072.1234] device ({device}): state change: {change}");
        let entry = serde_json::json!({
            "__REALTIME_TIMESTAMP": "1798107072000000",
            "MESSAGE": message,
        });
        format!("{entry}\n")
    };
    let refused = entry(
        "wlan0",
        "need-auth -> failed (reason 'no-secrets', managed-type: 'full')",
    );
    let own = ["wlan0".to_owned()];
    let log = format!(
        "{}{refused}{}{}",
        entry("wlan0", "config -> failed (reason 'ssid-not-found')"),
        entry("wlan0", "failed -> disconnected (reason 'none')"),
        entry("en0", "config -> failed (reason 'dhcp-failed')"),
    );
    assert_eq!(
        last_failure(&log, &own).as_deref(),
        Some("2026-12-24 10:11:12 +0000: there was no key, or it was wrong")
    );
    let odd = entry("wlan0", "config -> failed (reason 'Zorblatt')");
    assert_eq!(
        last_failure(&odd, &own).as_deref(),
        Some("2026-12-24 10:11:12 +0000: a reason reims-ctl doesn't know")
    );
    assert_eq!(last_failure("Zorblatt", &own), None);
}

#[test]
fn a_cards_kinds_are_told_with_the_one_that_hears_everything() {
    let phy = "\
Wiphy phy0
\twiphy index: 0
\tSupported interface modes:
\t\t * managed
\t\t * AP
\t\t * monitor
\t\t * Zorblatt
\tBand 1:
\tsoftware interface modes (can always be added):
\t\t * AP/VLAN
\t\t * monitor
Wiphy phy1
\twiphy index: 1
\tSupported interface modes:
\t\t * managed
\tsoftware interface modes (can always be added):
\tinterface combinations are not supported
";
    assert_eq!(
        kinds(phy, "phy0", Some("0")),
        "its driver offers: managed, AP, monitor, another kind; monitor: yes, beside others at any \
         time: yes"
    );
    assert_eq!(
        kinds(phy, "phy1", Some("1")),
        "its driver offers: managed; monitor: no, beside others at any time: no"
    );
}

#[test]
fn what_the_last_start_can_not_have_written_is_said() {
    let own = env!("REIMS_CTL_VERSION");
    let head =
        |by: &str| format!("reims-ctl {by} started t at 2026-12-24 10:11:00 +0000\n-device x\n");
    let none = last_start(None, true, false);
    assert!(none.starts_with("the VM's last start: none") && none.contains("missing here"));
    let same = last_start(Some(&head(own)), false, false);
    assert_eq!(same, "the VM's last start: by this reims-ctl");
    let bare = last_start(Some(&head(own)), true, false);
    assert!(bare.contains("gave it no wireless device"));
    let older = last_start(Some(&head("2026-12-05.c5bc54c")), false, true);
    assert!(
        older.contains("by another reims-ctl, 2026-12-05.c5bc54c."),
        "{older}"
    );
    assert!(older.contains("may lack lines") && older.contains("Shut it down first."));
    assert!(last_start(Some("x"), false, false).contains("another reims-ctl, an unknown version"));
}

#[test]
fn a_distribution_is_told_by_its_name_and_version() {
    for (text, said) in [
        ("NAME=\"Arch Linux\"\nID=arch\n", "Arch Linux"),
        ("NAME=Ubuntu\nVERSION_ID=\"26.10\"\n", "Ubuntu 26.10"),
        (
            "NAME=\"Caf\u{e9}: 1\"\nID=fedora\nVERSION_ID=43\n",
            "fedora 43",
        ),
        ("", "a Linux with no known name"),
    ] {
        assert_eq!(distribution(text), said);
    }
}

/// A Plug and Play ID ends in a serial number, or in an address, which is not told.
#[test]
fn windows_cards_are_told_without_their_serials() {
    let out = "\
card|PCI\\VEN_17CB&DEV_1103&SUBSYS_0308105B&REV_01\\4&2b0b1f7&0&00E1|3.0.0.1234|qcwlan64.sys|1\r
card|USB\\VID_0BDA&PID_C811\\02000A0B0C0D|1030.44.531.2023|Caf\u{e9}|0\r
failure|2026-12-24 10:11:12|0x48014\r
";
    assert_eq!(
        windows_cards(out),
        [
            "Wi-Fi card 1: PCI 17cb:1103, driver qcwlan64.sys, driver version 3.0.0.1234",
            "Wi-Fi card 2: USB 0bda:c811, driver not known, driver version 1030.44.531.2023",
            "  the last join that failed: 2026-12-24 10:11:12 +0000, Windows' reason 0x48014",
        ]
    );
    let none = windows_cards("Zorblatt|x\nfailure|Zorblatt|Zorblatt");
    assert_eq!(none[0], "Wi-Fi card: Windows names none");
    assert!(!none.join("\n").contains("Zorblatt"));
}

/// Whether a driver in the guest ever used the card parts "no driver" from every other cause.
#[test]
fn a_driver_that_used_the_card_is_told_from_none() {
    let log = |by: &str, rest: &str| {
        format!("reims-ctl {by} started t at 2026-12-24 10:11:00 +0000\n{rest}\n")
    };
    let own = env!("REIMS_CTL_VERSION");
    let card = "-device 'reims-wlan,id=wlan'\n";
    let line = |said: &str| format!("{card}reims-vgpu INFO reims_vgpu::station: station: {said}");
    assert!(used(None).starts_with("not known"));
    assert!(used(Some(&log(own, "-device x"))).contains("had no Wi-Fi card"));
    assert!(used(Some(&log(own, card))).starts_with("no, so macOS"));
    let hosts = line("the host's NetworkManager is back");
    assert!(used(Some(&log(own, &hosts))).starts_with("no, so macOS"));
    assert!(used(Some(&log("2026-12-05.c5bc54c", card))).starts_with("not known"));
    for said in [
        "the guest's Wi-Fi driver made its first request",
        "the guest joined a network",
        "the host is on a network: it scans for the guest once a minute at most",
    ] {
        for by in [own, "2026-12-05.c5bc54c"] {
            assert_eq!(used(Some(&log(by, &line(said)))), "yes", "{said}");
        }
    }
}

/// The driver's word is the last boot's, a sentence for each, and is no use of the card. A log
/// without one says nothing of it.
#[test]
fn the_drivers_word_is_told_in_a_sentence() {
    let line = |said: &str| {
        format!("reims-vgpu INFO reims_vgpu::station: station: the driver of the card says: {said}")
    };
    assert_eq!(driver_word("-device 'reims-wlan,id=wlan'\n"), None);
    let library = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../reims-vgpu-wireless/src/station.rs"
    );
    let library = std::fs::read_to_string(library).unwrap();
    assert!(library.contains(&format!("\"{DRIVER_RESET}\"")));
    for (said, word) in DRIVER_WORDS {
        assert!(library.contains(&format!("\"{said}\"")), "{said}");
        assert_eq!(driver_word(&line(said)), Some(word));
        let start = concat!(
            "reims-ctl ",
            env!("REIMS_CTL_VERSION"),
            " started t at 2026-12-24 10:11:00 +0000\n-device 'reims-wlan,id=wlan'\n"
        );
        let log = format!("{start}{}", line(said));
        assert!(used(Some(&log)).starts_with("no, so macOS"), "{said}");
    }
    let of = |word: DriverWord| word.told();
    assert_eq!(of(DriverWord::Started), "it is for this macOS, and started");
    assert_eq!(of(DriverWord::Unknown), "unknown");
    let not_started = |types: &str| {
        format!(
            "it isn't for this macOS build yet, so it didn't start; its Wi-Fi types {types}. The VM \
             is online over its wired network. Look for an update of reims-ctl"
        )
    };
    assert_eq!(
        of(DriverWord::SameTypes),
        not_started("are the ones of a build it is for")
    );
    assert_eq!(of(DriverWord::OtherTypes), not_started("are others"));
    assert_eq!(
        of(DriverWord::NoTypes),
        not_started("could not be compared")
    );
    let boots = [DRIVER_WORDS[1].0, DRIVER_WORDS[0].0, "a later word"].map(line);
    assert_eq!(driver_word(&boots.join("\n")), Some(DriverWord::Unknown));
    assert_eq!(
        driver_word(&boots[..2].join("\n")),
        Some(DriverWord::Started)
    );
    // A reset takes the word back, so a boot that never got to one has none.
    let reset = [DRIVER_WORDS[1].0, DRIVER_RESET, DRIVER_WORDS[2].0].map(line);
    assert_eq!(driver_word(&reset[..2].join("\n")), None);
    assert_eq!(driver_word(&reset.join("\n")), Some(DriverWord::OtherTypes));
}

#[test]
fn a_session_is_told_by_its_kind() {
    assert!(session(true, Some("tty")).starts_with("over SSH"));
    assert_eq!(session(false, Some("wayland")), "in a desktop session");
    assert_eq!(session(false, Some("tty")), "in a console session");
    assert_eq!(session(false, Some("Zorblatt")), "in no session it knows");
}
