use super::*;
use crate::testenv::Env;
use std::fs;

/// A host of the test's own under `root`, whose interfaces are made by [`Net`].
fn files(root: &Path) -> Files {
    let files = Files::under(&root.join("host"));
    for f in [&files.interfaces, files.routes.parent().unwrap()] {
        fs::create_dir_all(f).unwrap();
    }
    fs::write(&files.routes, ROUTES).unwrap();
    files
}

const ROUTES: &str =
    "Iface\tDestination\tGateway \tFlags\tRefCnt\tUse\tMetric\tMask\t\tMTU\tWindow\tIRTT\n";

/// An interface `name` with the empty files and folders `has`; a folder's name ends in a slash.
fn interface(files: &Files, name: &str, has: &[&str]) {
    let folder = files.interfaces.join(name);
    fs::create_dir_all(&folder).unwrap();
    fs::write(folder.join("carrier"), "1\n").unwrap();
    for h in has {
        fs::create_dir_all(folder.join(h)).unwrap();
    }
}

/// The host reaches others by each of `ways`, an interface and its metric.
fn routes(files: &Files, ways: &[(&str, u32)]) {
    let mut table = ROUTES.to_string();
    table.push_str("eth9\t0002000A\t00000000\t0001\t0\t0\t1\t00FFFFFF\t0\t0\t0\n");
    for (name, metric) in ways {
        table.push_str(&format!(
            "{name}\t00000000\t0202000A\t0003\t0\t0\t{metric}\t00000000\t0\t0\t0\n"
        ));
    }
    fs::write(&files.routes, table).unwrap();
}

/// What a bridge is made of goes by the interface the host is on its network with: a bridge that
/// holds its card is used, a wired card is made one of, and Wi-Fi alone, a bond, or no network are
/// refused with why. A VPN, libvirt's bridge and Docker's are passed over.
#[test]
fn the_bridge_is_the_hosts_own_or_made_of_its_wired_card() {
    let env = Env::new("bridge-way");
    let files = files(&env.root);
    let refused = |asked| files.way(asked).unwrap_err().to_string();
    assert!(
        refused(None).contains("no wired network"),
        "{}",
        refused(None)
    );
    interface(&files, "wlan0", &["device", "wireless"]);
    interface(&files, "tun0", &[]);
    interface(&files, "virbr0", &["bridge", "brif/vnet0"]);
    interface(&files, "vnet0", &[]);
    routes(&files, &[("tun0", 50), ("wlan0", 600), ("virbr0", 700)]);
    assert_eq!(refused(None), WIRED_ONLY);
    // A cable beside the Wi-Fi, which the host prefers or not.
    interface(&files, "enp1s0", &["device"]);
    routes(&files, &[("tun0", 50), ("wlan0", 90), ("enp1s0", 100)]);
    assert_eq!(files.way(None).unwrap(), Way::Make("enp1s0".into()));
    // A bridge of the user's, on a bond of two cards.
    interface(&files, "bond0", &["lower_enp1s0", "lower_enp2s0"]);
    routes(&files, &[("bond0", 100)]);
    assert!(refused(None).contains("bond0 is none"), "{}", refused(None));
    interface(&files, "br0", &["bridge", "brif/bond0"]);
    routes(&files, &[("br0", 100), ("wlan0", 600)]);
    assert_eq!(files.way(None).unwrap(), Way::There("br0".into()));
    // One named.
    assert_eq!(files.way(Some("br0")).unwrap(), Way::There("br0".into()));
    assert!(refused(Some("virbr0")).contains("has no network card"));
    assert!(refused(Some("enp1s0")).contains("no bridge enp1s0"));
}

/// A card is found beneath a bridge however many interfaces lie between, as a VLAN of a bond of two
/// cards, each of which names only those right beneath it. The same on no card is refused, and a
/// host on such a VLAN without a bridge is told to make one.
#[test]
fn a_bridge_s_card_is_found_beneath_a_vlan_of_a_bond() {
    let env = Env::new("bridge-vlan");
    let files = files(&env.root);
    interface(&files, "enp1s0", &["device"]);
    interface(&files, "enp2s0", &["device"]);
    interface(&files, "bond0", &["lower_enp1s0", "lower_enp2s0"]);
    interface(&files, "bond0.10", &["lower_bond0"]);
    interface(&files, "br0", &["bridge", "brif/bond0.10"]);
    routes(&files, &[("br0", 100)]);
    assert_eq!(files.way(None).unwrap(), Way::There("br0".into()));
    assert_eq!(files.way(Some("br0")).unwrap(), Way::There("br0".into()));
    assert_eq!(files.notes("br0"), [""; 0]);
    // The same of a bond of no card's.
    interface(&files, "bond1", &["lower_dummy0"]);
    interface(&files, "bond1.10", &["lower_bond1"]);
    interface(&files, "br1", &["bridge", "brif/bond1.10"]);
    let refused = |asked| files.way(asked).unwrap_err().to_string();
    assert!(refused(Some("br1")).contains("has no network card"));
    routes(&files, &[("bond0.10", 100)]);
    assert!(
        refused(None).contains("make a bridge with bond0.10 on it"),
        "{}",
        refused(None)
    );
}

/// A VM starts on the bridge of the helper's list, and on none where that is not set up, is another
/// user's, is gone or has lost its card, each said with what to do.
#[test]
fn a_start_takes_the_bridge_that_is_set_up() {
    use std::os::unix::fs::PermissionsExt;
    let env = Env::new("bridge-ready");
    let files = files(&env.root);
    let says = |what: &str| {
        let e = files.ready().unwrap_err().to_string();
        assert!(e.contains(what), "{e}");
    };
    says("Bridge isn't set up on this computer yet");
    for f in [&files.helper, &files.list] {
        fs::create_dir_all(f.parent().unwrap()).unwrap();
    }
    fs::write(
        &files.list,
        "# Written by reims-ctl bridge install\nallow br0\n",
    )
    .unwrap();
    says("Bridge isn't set up on this computer yet");
    fs::write(&files.helper, "").unwrap();
    fs::set_permissions(&files.helper, fs::Permissions::from_mode(0o600)).unwrap();
    says("another user");
    fs::set_permissions(&files.helper, fs::Permissions::from_mode(0o700)).unwrap();
    says("the bridge br0, which connects VMs to your network, isn't there");
    interface(&files, "br0", &["bridge", "brif/tap0"]);
    says("no network card on it now");
    interface(&files, "br0", &["brif/enp1s0"]);
    interface(&files, "enp1s0", &["device"]);
    assert_eq!(files.ready().unwrap(), "br0");
    assert_eq!(files.notes("br0"), [""; 0]);
    // The cable out, and a firewall that filters bridges.
    fs::write(files.interfaces.join("enp1s0/carrier"), "0\n").unwrap();
    fs::create_dir_all(files.filtered.parent().unwrap()).unwrap();
    fs::write(&files.filtered, "1\n").unwrap();
    let notes = files.notes("br0");
    assert!(notes[0].contains("plug the network cable in"), "{notes:?}");
    assert!(
        notes[1].contains("iptables -I FORWARD -i br0 -o br0 -j ACCEPT"),
        "{notes:?}"
    );
    assert_eq!(notes.len(), 2);
    fs::write(&files.filtered, "0\n").unwrap();
    assert_eq!(files.notes("br0").len(), 1);
}

/// The forwards of a VM that is bridged are told of as unused, and those of no other.
#[test]
fn a_bridged_vm_s_forwards_are_told_of() {
    let mut network = crate::vm::Network {
        bridged: true,
        ..Default::default()
    };
    assert_eq!(forwards_note(&network), None);
    network.ssh_port = Some(2222);
    assert!(
        forwards_note(&network)
            .unwrap()
            .contains("not used with Bridge")
    );
    network.bridged = false;
    assert_eq!(forwards_note(&network), None);
}

/// Runs `script` with `args` as an install does, with an `nmcli` that writes each command of its down
/// and answers what the script asks: the card is on the connection `old`, `$KEEP` says whether the
/// user keeps the change. Whether it went well, and the commands.
#[cfg(target_os = "linux")]
fn run(env: &Env, script: &str, args: &[&str], keep: bool) -> (bool, Vec<String>) {
    let log = env.root.join("commands");
    let _ = fs::remove_file(&log);
    let tools = env.root.join("tools");
    fs::create_dir_all(&tools).unwrap();
    let kept = if keep { "true" } else { "exit 3" };
    crate::testenv::program(
        &tools.join("nmcli"),
        &format!(
            "#!/bin/sh\n\
             log() {{ echo \"$*\" | head -n 1 >>{}; }}\n\
             case \"$*\" in\n\
             'device checkpoint'*) log \"$@\"; while [ \"$1\" != -- ]; do shift; done; shift\n\
             \"$@\" || exit 1; {kept};;\n\
             *'GENERAL.CON-UUID device show'*) echo old;;\n\
             *'GENERAL.STATE device show'*) echo '100 (connected)';;\n\
             *'-g ipv4.method connection show uuid old') echo manual;;\n\
             *'-g ipv4.addresses connection show uuid old') echo '10.0.2.50/24, 10.0.2.51/24';;\n\
             *'-g connection.uuid connection show'*) exit 10;;\n\
             *'connection.interface-name connection show'*) echo lo;;\n\
             *'connection show'*) ;;\n\
             *) log \"$@\";;\n\
             esac\n",
            crate::testenv::sh(&log)
        ),
    );
    let mut sh = Command::new("sh");
    sh.args(["-c", script, "sh"])
        .args(args)
        .stdin(Stdio::null());
    let path = std::env::var("PATH").unwrap();
    sh.env("PATH", format!("{}:{path}", tools.display()));
    let ended = sh.output().unwrap();
    let said = fs::read_to_string(&log).unwrap_or_default();
    (
        ended.status.success(),
        said.lines().map(String::from).collect(),
    )
}

/// The bridge takes the settings of the card's connection, both of its connections start by
/// themselves only once the user kept the change, and a change that is not kept leaves neither.
#[test]
#[cfg(target_os = "linux")]
fn a_bridge_is_kept_only_where_the_user_says_so() {
    let env = Env::new("bridge-make");
    let made = |keep| run(&env, MAKE, &["reimsbr0", "lo", "60"], keep);
    let (well, commands) = made(true);
    assert!(well, "{commands:?}");
    // What an earlier install left goes first.
    assert!(
        commands[..2]
            .iter()
            .all(|c| c.starts_with("connection delete"))
    );
    let commands = &commands[2..];
    let bridge = &commands[0];
    for part in [
        "type bridge ifname reimsbr0 con-name reims-ctl bridge connection.autoconnect no",
        "bridge.stp no bridge.mac-address 00:00:00:00:00:00",
        "ipv4.method manual ipv4.addresses 10.0.2.50/24, 10.0.2.51/24",
    ] {
        assert!(bridge.contains(part), "{bridge}");
    }
    assert!(
        commands[1].contains("connection.autoconnect no"),
        "{commands:?}"
    );
    assert!(
        commands[1].ends_with("port-type bridge controller reimsbr0"),
        "{commands:?}"
    );
    assert!(commands[2].starts_with("device checkpoint --timeout 60 lo -- sh -c"));
    let kept = [
        "connection modify reims-ctl bridge connection.autoconnect yes",
        "connection modify reims-ctl bridge port connection.autoconnect yes",
    ];
    assert_eq!(commands[commands.len() - 2..], kept);
    let (well, commands) = made(false);
    assert!(!well);
    let gone = [
        "connection delete reims-ctl bridge port",
        "connection delete reims-ctl bridge",
    ];
    assert_eq!(commands[commands.len() - 2..], gone, "{commands:?}");
    // And its removal goes by NetworkManager's checkpoint too.
    let (well, commands) = run(&env, UNMAKE, &["reimsbr0", "60"], true);
    assert!(well, "{commands:?}");
    assert!(commands[0].starts_with("device checkpoint --timeout 60 reimsbr0 lo -- sh -c"));
    assert_eq!(
        commands[1],
        "connection delete reims-ctl bridge port reims-ctl bridge"
    );
    assert!(!run(&env, UNMAKE, &["reimsbr0", "60"], false).0);
}
