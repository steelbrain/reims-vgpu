use super::*;
#[cfg(unix)]
use crate::testenv::Env;

/// The report of a card's abilities, as `iw phy` writes it for one that has two channels and one
/// that has none to give.
const PHY: &str = "\
Wiphy phy0
\twiphy index: 0
\tmax # scan SSIDs: 9
\tSupported interface modes:
\t\t * managed
\t\t * monitor
\tBand 1:
\t\tFrequencies:
\t\t\t* 2412 MHz [1] (22.0 dBm)
\t\t\t* 2437 MHz [6] (22.0 dBm)
\t\t\t* 2484 MHz [14] (disabled)
\tBand 2:
\t\tFrequencies:
\t\t\t* 5180 MHz [36] (22.0 dBm) (no IR)
\t\t\t* 5220 MHz [44] (22.0 dBm) (no IR)
\t\t\t* 5745 MHz [149] (disabled)
\tvalid interface combinations:
\t\t * #{ managed, P2P-client } <= 2, #{ P2P-GO } <= 1, #{ Zorblatt } <= 1,
\t\t   total <= 3, #channels <= 2, STA/AP BI must match
\t\t * #{ managed } <= 1, #{ monitor } <= 1,
\t\t   total <= 2, #channels <= 1
\tHT Capability overrides:
\t\t * MCS: ff ff
Wiphy phy1
\twiphy index: 1
\t\t\t* 2437 MHz [6] (22.0 dBm)
\tinterface combinations are not supported
";

#[test]
fn a_cards_abilities_are_told_in_known_words() {
    assert_eq!(
        abilities_of(PHY, "phy0", Some("0")),
        [
            "channel 6, for AirDrop's link: allowed",
            "channel 44, for AirDrop's link: only to listen to, or to use beside a network that is \
             there",
            "channel 149, for AirDrop's link: not allowed here",
            "interfaces at once: 2 managed or P2P-client, 1 P2P-GO, 1 another kind; 3 in all, on 2 \
             channels",
            "interfaces at once: 1 managed, 1 monitor; 2 in all, on 1 channels",
        ]
    );
    let second = abilities_of(PHY, "phy1", Some("1"));
    assert_eq!(
        second[1],
        "channel 44, for AirDrop's link: not one of its channels"
    );
    assert_eq!(second[3], "interfaces at once: one kind only");
    // An older iw has no index.
    let older = PHY.replace("\twiphy index: 1\n", "");
    assert_eq!(abilities_of(&older, "phy1", Some("1")), second);
    assert_eq!(abilities_of("", "phy0", Some("0")).len(), 1);
}

#[test]
fn versions_are_numbers_alone() {
    for (text, said) in [
        ("7.2.4-arch1-1", "7.2.4"),
        ("7.3.0-rc5-zorblatt+", "7.3.0-rc5"),
        ("bluetoothctl: 5.82", "5.82"),
        ("1.54.1-1.fc44\n", "1.54.1"),
        ("zorblatt", "an unknown version"),
        ("", "an unknown version"),
    ] {
        assert_eq!(version(text), said);
    }
}

#[test]
fn the_connection_is_told_without_its_network() {
    let list = "no:2412 MHz:1:80:WPA2\nyes:5180 MHz:36:64:WPA2 WPA3 Zorblatt\n";
    assert_eq!(
        connection(list),
        "on Wi-Fi now: yes, channel 36, 5180 MHz (5 GHz), signal 64 %, security WPA2 and WPA3 and \
         another kind (2 access points heard)"
    );
    assert_eq!(
        connection("yes:2437 MHz:6:50:\n"),
        "on Wi-Fi now: yes, channel 6, 2437 MHz (2.4 GHz), signal 50 %, security none (1 access \
         points heard)"
    );
    let none = "on Wi-Fi now: no (0 access points heard)";
    assert_eq!(connection(""), none);
}

#[test]
fn a_country_is_set_or_not_and_not_which() {
    let out = "global\ncountry DE: DFS-ETSI\n\t(2400 - 2483 @ 40), (N/A, 20), (N/A)\n\n\
               phy#0 (self-managed)\ncountry 00: DFS-UNSET\n";
    let said = country(out);
    assert_eq!(
        said,
        "country's rules, this computer: set; a card's own rules (1): not set"
    );
    assert_eq!(country("zorblatt"), "country's rules: iw doesn't say");
}

#[test]
fn a_units_state_is_in_systemds_words() {
    let out = "ActiveState=failed\nSubState=failed\nResult=core-dump\nNRestarts=3\n\
               ExecMainCode=3\nExecMainStatus=6\nUnitFileState=Zorblatt\n";
    assert_eq!(
        unit_state(out),
        "state failed, in detail failed, last result core-dump, at the computer's start not known, \
         restarts 3, last exit's kind 3, last exit's number 6"
    );
    assert_eq!(unit_state(""), "systemd doesn't know it");
}

#[test]
fn windows_adapters_are_told_by_their_states() {
    let says = windows_wifi(Ok(vec![1, 0]), Some(false));
    for line in [
        "Windows' Wi-Fi service (WLAN AutoConfig): runs",
        "adapter 1: on a network",
        "adapter 2: off, or not ready",
        "location: off, or off for desktop apps, so Windows may show no networks",
    ] {
        assert!(says.lines().any(|l| l == line), "{says}");
    }
    assert!(windows_wifi(Err(126), None).contains("this Windows has none"));
    assert!(windows_wifi(Err(1062), None).contains("doesn't run"));
}

/// The releases are those the page for users has, in its table: a row for each macOS, the newest
/// first, with an Intel Mac VM's releases and then an Apple silicon VM's.
#[test]
fn the_macos_releases_are_the_documents() {
    let page = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/wireless.md");
    let page = std::fs::read_to_string(page).unwrap();
    let (_, table) = page.split_once("\n## Which macOS has Wi-Fi\n").unwrap();
    let (table, _) = table.split_once("\n## ").unwrap();
    let releases = |column: usize| -> Vec<&str> {
        let rows = table.lines().rev().filter(|line| line.starts_with('|'));
        let cells = rows.filter_map(|row| row.split('|').nth(column));
        let words = cells.flat_map(|cell| cell.split([' ', ',']));
        words
            .filter(|word| word.starts_with(|c: char| c.is_ascii_digit()))
            .collect()
    };
    assert_eq!(
        releases(2),
        crate::wireless::macos_with_wifi(Profile::Q35X86_64)
    );
    assert_eq!(
        releases(3),
        crate::wireless::macos_with_wifi(Profile::VmappleArm64)
    );
    let of = |version: &str| {
        let found = Macos {
            version: version.into(),
            build: None,
        };
        guest(Profile::Q35X86_64, Some(vec![found]))
    };
    assert_eq!(
        of("26.7.2"),
        "macOS: 26.7.2, which a driver of the Wi-Fi card is for (its build isn't known)"
    );
    assert_eq!(
        of("27.0"),
        "macOS: 27.0, which no driver of the Wi-Fi card is for (its build isn't known)"
    );
    let build = |build: &str| {
        let found = Macos {
            version: "26.7.2".into(),
            build: Some(build.into()),
        };
        guest(Profile::Q35X86_64, Some(vec![found]))
    };
    assert_eq!(
        build("25G332"),
        "macOS: 26.7.2, which a driver of the Wi-Fi card is for (build 25G332 is in its list)"
    );
    assert_eq!(
        build("25G999"),
        "macOS: 26.7.2, which no driver of the Wi-Fi card is for (build 25G999 isn't in its list)"
    );
}

/// A log's lines of the VM's radios are found by who wrote them.
#[test]
fn a_logs_wireless_lines_are_found() {
    let warn = "2026-12-24T10:11:12.345678Z reims-vgpu WARN reims_vgpu::station: station: x";
    assert_eq!(wireless_line(warn), Some("station: x"));
    assert_eq!(
        line_time(warn).as_deref(),
        Some("2026-12-24 10:11:12 +0000")
    );
    let of_harness = format!("1797520306.321 {warn}");
    assert_eq!(line_time(&of_harness), line_time(warn));
    let info = "reims-vgpu INFO reims_vgpu_wireless::requests: wireless: first request: x";
    assert_eq!(wireless_line(info), Some("wireless: first request: x"));
    assert_eq!(line_time(info), None);
    let qemu = "qemu-system-x86_64: warning: reims-wlan: Wi-Fi stopped: x";
    assert_eq!(wireless_line(qemu), Some("reims-wlan: Wi-Fi stopped: x"));
    for other in [
        "reims-vgpu INFO reims_vgpu::device: station: x",
        "qemu-system-x86_64: warning: x",
        "station: x",
    ] {
        assert_eq!(wireless_line(other), None, "{other}");
    }
    assert_eq!(
        devices("-device 'usb-reims-bt,id=bt'"),
        "the Bluetooth adapter"
    );
    assert_eq!(
        devices("-device\0reims-wlan,id=wlan,awdl=/run/x\0-device\0usb-reims-bt,id=bt"),
        "the Wi-Fi card, AirDrop's link, the Bluetooth adapter"
    );
    assert_eq!(devices("-device x"), "no wireless device");
}

/// What must be in no file of a zip: names of networks, devices and people, addresses of all of
/// them, a key and a place.
#[cfg(unix)]
const PRIVATE: [&str; 22] = [
    "Ozymandias",
    "Nest 5G",
    "Caf\u{e9} Zo\u{eb}",
    "\u{65e5}\u{672c}\u{8a9e}",
    "\u{1f98a}",
    "qx",
    "Fernweh",
    "Quillfeather",
    "Percival",
    "quillbox",
    "Zorblatt",
    "horse-battery",
    "02:00:0a:0b:0c",
    "2:0:a:b:c",
    "02_00_0a_0b_0c",
    "02-00-0a-0b-0c",
    "02000a0b0c",
    "192.168.77.",
    "2001:db8:77",
    "203.0.113.",
    "Neverland",
    "SER1ALNUMBER",
];

/// A host whose every tool and file is full of names and addresses.
#[cfg(unix)]
fn talkative(env: &Env) -> Host {
    crate::testenv::no_host_tools(env);
    let tools = env.root.join("stand-ins");
    let tool = |name: &str, script: &str| {
        crate::testenv::program(&tools.join(name), &format!("#!/bin/sh\n{script}\n"));
    };
    let journal = |lines: &[(&str, &str)]| -> String {
        let entry = |(who, message): &(&str, &str)| {
            let entry = serde_json::json!({
                "__REALTIME_TIMESTAMP": "1798107072000000",
                "_HOSTNAME": "quillbox",
                "SYSLOG_IDENTIFIER": who,
                "MESSAGE": message,
            });
            format!("{entry}\n")
        };
        lines.iter().map(entry).collect()
    };
    let (bt, awdl) = (crate::bluetooth_sharing::NAME, crate::airdrop::NAME);
    let of_bt = journal(&[
        (
            bt,
            "reims-vgpu-bt-arbiter: R is hci0, H is hci1, guests connect at the socket systemd passed",
        ),
        (
            bt,
            "reims-vgpu-bt-arbiter: a phone of Percival Quillfeather came: 3",
        ),
        (
            bt,
            "reims-vgpu-bt-arbiter: hci0 could not be switched off: Fernweh refused (os error 13)",
        ),
        (
            "systemd",
            "reims-vgpu-bt-arbiter.service: Main process exited, code=dumped, status=6/ABRT",
        ),
        (
            "systemd",
            "reims-vgpu-bt-arbiter.service: Failed with result 'Zorblatt'.",
        ),
    ]);
    let of_awdl = journal(&[
        (
            awdl,
            "reims-vgpu-awdl-radio: the Wi-Fi card was tried: Lost",
        ),
        (
            awdl,
            "reims-vgpu-awdl-radio: left out: a VM's frames longer than the kernel takes, the first of 1534 bytes",
        ),
        (
            awdl,
            "reims-vgpu-awdl-radio: no radio for a VM's direct link: the kernel: 02:00:0a:0b:0c:0d is Zorblatt's",
        ),
        (
            awdl,
            "reims-vgpu-awdl-radio: the Wi-Fi card met Ozymandias Nest 5G at 192.168.77.1",
        ),
    ]);
    let of_nm = journal(&[
        (
            "NetworkManager",
            "<info>  [1.2] device (wlx02000a0b0c0d): state change: need-auth -> failed (reason \
         'no-secrets', managed-type: 'full')",
        ),
        (
            "NetworkManager",
            "<warn>  [1.3] device (wlx02000a0b0c0d): Activation: failed for connection 'Neverland'",
        ),
    ]);
    std::fs::write(env.root.join("of-nm"), of_nm).unwrap();
    std::fs::write(env.root.join("of-bt"), of_bt).unwrap();
    std::fs::write(env.root.join("of-awdl"), of_awdl).unwrap();
    std::fs::write(env.root.join("phy"), PHY).unwrap();
    let at = crate::testenv::sh(&env.root);
    tool(
        "journalctl",
        &format!(
            "echo 'Hint: quillbox is Percival Quillfeather'\\''s' >&2\n\
             case \"$*\" in *awdl*) cat {at}/of-awdl;; *NetworkManager*) cat {at}/of-nm;; *) cat {at}/of-bt;; esac"
        ),
    );
    // What it is asked decides what it says, as it does of the real one, which has the key too.
    tool(
        "nmcli",
        "case \"$*\" in\n\
         *GENERAL.TYPE*) printf '%s\\n' GENERAL.TYPE:wifi GENERAL.DEVICE:wlx02000a0b0c0d \
         'GENERAL.STATE:120 (Ozymandias)' 'GENERAL.REASON:7 (Neverland)' \
         GENERAL.DRIVER-VERSION:7.2.4-quillbox \
         'GENERAL.FIRMWARE-VERSION:____010000-20240716 02:00:0a:0b:0c:0d 02000a0b0c0d' \
         GENERAL.NM-MANAGED:yes;;\n\
         *VERSION*) echo '1.54.1-1.quillbox';;\n\
         *RUNNING*) echo running;;\n\
         *TYPE,STATE*) echo wifi:connected;;\n\
         *PERMISSION*) echo 'org.freedesktop.NetworkManager.network-control:yes';;\n\
         *TYPE,NAME*) printf '%s\\n' '802-11-wireless:Ozymandias Nest 5G' \
         '802-11-wireless:Auto Caf\u{e9} Zo\u{eb} \u{65e5}\u{672c}\u{8a9e}' '802-11-wireless:qx' \
         'vpn:Neverland';;\n\
         *ACTIVE*) printf '%s\\n' 'no:2412 MHz:1:80:WPA2' \
         'yes:5180 MHz:36:64:WPA2 Zorblatt';;\n\
         *SSID*) printf '%s\\n' 'Fernweh\\: \u{1f98a}' 'Ozymandias Nest 5G';;\n\
         *) echo 'correct-horse-battery Ozymandias 02:00:0a:0b:0c:0d'; exit 4;;\n\
         esac",
    );
    tool(
        "iw",
        &format!(
            "case \"$*\" in\n\
             phy) cat {at}/phy;;\n\
             'reg get') printf 'global\\ncountry DE: DFS-ETSI Neverland\\n';;\n\
             dev) printf 'phy#0\\n\\tInterface wlx02000a0b0c0d\\n\\t\\taddr 02:00:0a:0b:0c:0d\\n\\t\\tssid channel 6 (Fernweh)\\n\\t\\ttype managed\\n\\t\\tchannel 36 (5180 MHz), width: 80 MHz, center1: 5210 MHz\\n\\tInterface Zorblatt\\n\\t\\ttype Zorblatt\\n';;\n\
             *) echo Ozymandias >&2; exit 1;; esac"
        ),
    );
    tool(
        "bluetoothctl",
        "case \"$*\" in\n\
         devices) printf '%s\\n' 'Device 02:00:0A:0B:0C:0E Percival'\\''s phone' \
         'Device 02:00:0A:0B:0C:0F SER1ALNUMBER speaker';;\n\
         *) echo 'bluetoothctl: 5.82';; esac",
    );
    tool(
        "busctl",
        "case \"$*\" in\n\
         *Powered) echo 'b true';;\n\
         *Version) echo 'y 12';;\n\
         *ActiveInstances) echo 's \"quillbox\"';;\n\
         *) echo 'Call failed: Percival Quillfeather' >&2; exit 1;; esac",
    );
    tool(
        "systemctl",
        "printf 'Id=Zorblatt\\nActiveState=active\\nSubState=Zorblatt\\nNRestarts=2\\n'",
    );
    let write = |path: &str, text: &str| {
        let path = env.root.join("host").join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    };
    write("proc/sys/kernel/osrelease", "7.2.4-quillbox\n");
    write("proc/sys/kernel/hostname", "quillbox\n");
    write("etc/os-release", "NAME=\"Arch Linux\"\nID=arch\n");
    write(
        "etc/passwd",
        "root:x:0:0::/root:/bin/sh\nperci:x:1000:1000:Percival Quillfeather,Neverland:/home/perci:/bin/sh\n",
    );
    write(
        "etc/NetworkManager/conf.d/20-x.conf",
        "[device]\n# Neverland\nwifi.backend = iwd\n",
    );
    write("proc/10/comm", "NetworkManager\n");
    write("proc/11/comm", "bluetoothd\n");
    write("proc/12/comm", "Zorblatt\n");
    write("sys/devices/pci/02/vendor", "0x14c3\n");
    write("sys/devices/pci/02/device", "0x0616\n");
    write("sys/devices/pci/02/serial", "SER1ALNUMBER\n");
    write(
        "sys/devices/pci/02/net/wlx02000a0b0c0d/address",
        "02:00:0a:0b:0c:0d\n",
    );
    write("sys/drivers/mt7921e/x", "");
    write("sys/class/ieee80211/phy0/index", "0\n");
    write("sys/class/ieee80211/phy0/macaddress", "02:00:0a:0b:0c:0d\n");
    write("sys/class/ieee80211/phy0/rfkill1/soft", "0\n");
    write("sys/class/ieee80211/phy0/rfkill1/hard", "0\n");
    write("sys/class/bluetooth/hci0/rfkill2/soft", "1\n");
    write("sys/class/bluetooth/hci0/rfkill2/hard", "0\n");
    let link = |to: &str, at: &str| {
        let host = env.root.join("host");
        std::os::unix::fs::symlink(host.join(to), host.join(at)).unwrap();
    };
    link("sys/drivers/mt7921e", "sys/devices/pci/02/driver");
    link("sys/devices/pci/02", "sys/class/ieee80211/phy0/device");
    Host::at(&env.root.join("host"))
}

/// No name of a network, a device or a person, no address and no key is in any file of a zip, from
/// a host whose every tool answers with some and logs that quote them; and wireless.txt still says
/// what it is there for.
#[test]
#[cfg(unix)]
fn no_name_or_address_is_in_any_file_of_the_zip() {
    let env = Env::new("report-wireless");
    let host = talkative(&env);
    let downloads = env.root.join("downloads");
    std::fs::create_dir_all(&downloads).unwrap();
    env.set("XDG_DOWNLOAD_DIR", &downloads);
    let station = "2026-12-24T10:11:12.345678Z reims-vgpu WARN reims_vgpu::station: station:";
    let log = format!(
        "reims-ctl 1 started t at 2026-12-24 10:11:00 +0000\n\
         -device 'reims-wlan,id=wlan,awdl=/run/reims-vgpu-awdl-radio/guests' \\\n\
         {station} the guest's join failed: the network refused the key\n\
         {station} the guest joined Elsewhere Neverland at 02:00:0a:0b:0c:0d\n\
         {station} a new connection was not taken: org.freedesktop.NetworkManager.Failed\n\
         {station} a new connection was not taken: Neverland's key is correct-horse-battery\n\
         reims-vgpu INFO reims_vgpu_wireless: wireless: bluetooth command 0xfc01 is not known: \
         sent 02 00 0a 0b 0c 0d\n\
         qemu-system-x86_64: slirp: the neighbour 02-00-0a-0b-0c-0d is at 192.168.77.12\n\
         QEMU is on quillbox for Percival Quillfeather, \"qx\" and Caf\u{e9} Zo\u{eb} \
         \u{65e5}\u{672c}\u{8a9e} and Fernweh: \u{1f98a} and Percival's phone\n",
    );
    let vm = crate::logs::tests::vm_logging(&env, &log);
    let mut vm = vm;
    vm.config.usb = vec![crate::vm::UsbDevice {
        id: "8087:0026".into(),
        port: None,
        name: "AX201 Bluetooth".into(),
        serial: Some("SER1ALNUMBER".into()),
    }];
    // What a user may give QEMU, in the settings and the command.
    vm.config.extra_args = [
        "-device",
        "e1000,mac=02:00:0a:0b:0c:0e",
        "-nic",
        "user,hostfwd=tcp:192.168.77.9:22-:22",
    ]
    .map(String::from)
    .into();
    vm.save().unwrap();
    // Each file in the folder of the logs goes into the zip, whoever wrote it.
    for name in ["qemu.2.log", "install.log", "other"] {
        let text =
            "at 02:00:0a:0b:0c:0d, 02_00_0a_0b_0c_0e and 192.168.77.1 by Fernweh: \u{1f98a}\n";
        std::fs::write(vm.logs_dir().join(name), text).unwrap();
    }
    let earlier = log.replace("the network refused the key", "no such network answers");
    std::fs::write(vm.logs_dir().join("qemu.1.log"), earlier).unwrap();
    std::fs::write(
        vm.serial_log(),
        "InfraPeers: Updated addresses for infra peer: 2:0:a:b:c:d (192.168.77.1)FSM\n\
         en1: bssid 02:00:0a:0b:0c:0d router 2001:db8:77::1, 203.0.113.7\n\
         en1: SSID = Neverland 02:00:0a:0b:0c:0d\n\
         /org/bluez/hci0/dev_02_00_0a_0b_0c_0e SER1ALNUMBER speaker\n",
    )
    .unwrap();
    let linux = crate::host::Host {
        os: Os::Linux,
        ..crate::host::Host::current()
    };
    let zip = crate::airdrop::by_the_driver(|| {
        crate::logs::bundle_with(&vm, linux, "reims-ctl-no-vulkaninfo", &host)
    });
    let entries = crate::logs::tests::read_zip_entries(&zip.unwrap());
    for (name, bytes) in &entries {
        let text = String::from_utf8_lossy(bytes).to_lowercase();
        for private in PRIVATE {
            // The short one is looked for as it stands in the log.
            let private = match private.len() {
                ..4 => format!("\"{private}\""),
                _ => private.to_lowercase(),
            };
            assert!(!text.contains(&private), "{name} has {private:?}:\n{text}");
        }
    }
    let file = |end: &str| {
        let (_, bytes) = entries.iter().find(|(n, _)| n.ends_with(end)).unwrap();
        String::from_utf8(bytes.clone()).unwrap()
    };
    let says = file("/wireless.txt");
    for line in [
        "this computer runs: Arch Linux, Linux 7.2.4",
        "NetworkManager: runs, 1.54.1",
        "  its Wi-Fi backend: iwd, by its settings; wpa_supplicant runs: no, iwd runs: no",
        "  it manages the Wi-Fi card: yes",
        "the guest's Wi-Fi driver used the card in the last start: yes",
        "the VM is given the Bluetooth adapter 8087:0026 as a USB device: macOS 11 uses it, newer \
         macOS doesn't, and this computer can't share it while the VM runs. The VM has Wi-Fi and \
         Bluetooth of this computer's only with wireless on",
        "  it lets this session join networks: yes; look for networks: not known",
        "  it lets this session save networks for its user: not known; for everyone: not known",
        "Wi-Fi card 1: PCI 14c3:0616, driver mt7921e",
        "  driver version 7.2.4, firmware version ____010000-20240716 (and more)",
        "  its driver offers: managed, monitor; monitor: yes, beside others at any time: no",
        "this computer's own Wi-Fi: the last try failed (there was no key, or it was wrong)",
        "  its last failure: 2026-12-24 10:11:12 +0000: there was no key, or it was wrong",
        "wireless: off, so the VM has no Wi-Fi, Bluetooth or AirDrop of this computer's",
        "the VM doesn't run now",
        "kernel: 7.2.4",
        "runs its Wi-Fi: NetworkManager",
        "NetworkManager: 1.54.1",
        "card 1: PCI 14c3:0616, driver mt7921e",
        "  switched on",
        "  interface 1: managed, on channel 36, 5180 MHz (5 GHz), 80 MHz wide",
        "  interface 2: another kind",
        "  channel 6, for AirDrop's link: allowed",
        "on Wi-Fi now: yes, channel 36, 5180 MHz (5 GHz), signal 64 %, security WPA2 and another \
         kind (2 access points heard)",
        "country's rules, this computer: set",
        "BlueZ: 5.82",
        "adapter 0: a virtual one",
        "  switched off in software (rfkill)",
        "  on for this computer: true; Bluetooth version: 5.3; advertisements at once: not known in \
         use, not known more",
        "2026-12-24 10:11:12 +0000  R is hci0, H is hci1, guests connect at the socket systemd passed",
        "2026-12-24 10:11:12 +0000  Main process exited, code=dumped, status=6/ABRT",
        "2026-12-24 10:11:12 +0000  the Wi-Fi card was tried: Lost",
        "2026-12-24 10:11:12 +0000  left out: a VM's frames longer than the kernel takes, the first \
         of 1534 bytes",
        "2026-12-24 10:11:12 +0000  no radio for a VM's direct link: the kernel: (its text is not \
         shown)",
        "(1 other lines, not copied as this reims-ctl doesn't know them)",
        "== logs/qemu.log, the start of 2026-12-24 10:11:00 +0000",
        "== logs/qemu.1.log, the start of 2026-12-24 10:11:00 +0000",
        "its QEMU had the Wi-Fi card, AirDrop's link",
        "2026-12-24 10:11:12 +0000  station: the guest's join failed: the network refused the key",
        "2026-12-24 10:11:12 +0000  station: the guest's join failed: no such network answers",
        "(2 other lines, not copied as this reims-ctl doesn't know them)",
    ] {
        assert!(says.lines().any(|l| l == line), "no {line:?} in\n{says}");
    }
    let refused = std::io::Error::from_raw_os_error(13);
    assert!(says.contains(&format!("hci0 could not be switched off: {refused}")));
    // Each address has one stand-in in every file.
    let settings = file("/vm.toml");
    assert!(settings.contains("mac=<address 1>") && settings.contains("hostfwd=tcp:<IP 1>:22"));
    for name in ["/logs/qemu.2.log", "/logs/install.log", "/logs/other"] {
        let text = file(name);
        assert!(
            text.starts_with("at <address 2>, <address 1> and <IP 2> by"),
            "{text}"
        );
    }
    let serial = file("/logs/serial.log");
    let router = "infra peer: <address 2> (<IP 2>)FSM";
    assert!(serial.contains(router) && serial.contains("bssid <address 2> router"));
    let qemu = file("/logs/qemu.log");
    for part in [
        "station: the guest's join failed: the network refused the key",
        "reims_vgpu::station: (a line this reims-ctl doesn't know, which is not shown)",
        "is not known: sent (not shown)",
        "QEMU is on <host> for <person>, \"<network",
    ] {
        assert!(qemu.contains(part), "no {part:?} in\n{qemu}");
    }
}

/// The report of a VM that gets no Bluetooth says that AirPlay needs it, of one that has run as of
/// one that hasn't.
#[test]
#[cfg(unix)]
fn a_report_says_that_airplay_needs_bluetooth() {
    let env = Env::new("report-airplay");
    crate::testenv::wifi_alone(&env);
    let ran = "reims-ctl 1 started t at 2026-12-24 10:11:00 +0000\n\
               -device 'reims-wlan,id=wlan' \\\n";
    for log in ["", ran] {
        let mut vm = crate::logs::tests::vm_logging(&env, log);
        vm.config.wireless = true;
        let says = crate::airdrop::by_the_driver(|| the_vm(&vm, Os::Linux, None));
        let line = "AirPlay, by the same: It can't: it needs a Bluetooth adapter that this computer \
                    shares with the VM.";
        assert!(says.lines().any(|l| l == line), "no {line:?} in\n{says}");
    }
}

/// Where the user may not read the journal, the file names the command that shows it.
#[test]
#[cfg(unix)]
fn a_journal_the_user_may_not_read_is_said_to_be_so() {
    let env = Env::new("report-journal");
    crate::testenv::no_host_tools(&env);
    let journalctl = env.root.join("stand-ins/journalctl");
    let says = |script: &str| {
        crate::testenv::program(&journalctl, &format!("#!/bin/sh\n{script}\n"));
        journal(&Host::at(&env.root), crate::airdrop::NAME, "airdrop")
    };
    let hint = "echo 'No journal files were opened due to insufficient permissions.' >&2; exit 1";
    assert!(says(hint).ends_with("sudo journalctl --unit reims-vgpu-awdl-radio"));
    assert!(says("exit 0").starts_with("No lines"));
    assert_eq!(says("exit 7"), "journalctl failed, with 7");
}
