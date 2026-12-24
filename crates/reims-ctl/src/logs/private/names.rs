//! The names a Linux host knows that say whose it is or where: of its Wi-Fi networks, saved and in
//! reach, of its Bluetooth devices, its own and its user's full one. They are read for one purpose,
//! to have them replaced in a report's logs, and no key or password is asked for. Nothing is
//! scanned: NetworkManager tells the networks it heard last.

use crate::logs::wireless::{Host, lines};

/// Each name `host` knows, with its stand-in.
pub(super) fn known(host: &Host) -> Vec<(String, String)> {
    let mut names = Vec::new();
    let mut add = |found: Vec<String>, stand_in: &dyn Fn(usize) -> String| {
        let mut said: Vec<String> = Vec::new();
        for name in found {
            let name = name.trim().to_owned();
            if !name.is_empty() && !said.contains(&name) && !lines::has_word(&name) {
                said.push(name);
            }
        }
        let all = said.into_iter().enumerate();
        names.extend(all.map(|(n, name)| (name, stand_in(n + 1))));
    };
    add(networks(host), &|n| format!("<network {n}>"));
    add(devices(host), &|n| format!("<device {n}>"));
    let own = host.file("proc/sys/kernel/hostname").into_iter();
    // A name every new system of its kind has is no one's.
    let system = host.file("etc/os-release").unwrap_or_default();
    let ids = system.lines().filter_map(|l| l.strip_prefix("ID="));
    let ids: Vec<String> = ids.map(|id| id.trim_matches('"').to_owned()).collect();
    let own = own
        .filter(|n| !["localhost", "linux"].contains(&n.trim()) && !ids.contains(&n.trim().into()));
    add(own.collect(), &|_| "<host>".into());
    add(person(host).into_iter().collect(), &|_| "<person>".into());
    names
}

/// The Wi-Fi networks NetworkManager has saved or heard last, by their names.
fn networks(host: &Host) -> Vec<String> {
    if !host.runs("NetworkManager") {
        return Vec::new();
    }
    let saved = host.ask("nmcli", &["-t", "-f", "TYPE,NAME", "connection", "show"]);
    let heard = [
        "-t", "-f", "SSID", "device", "wifi", "list", "--rescan", "no",
    ];
    let heard = host.ask("nmcli", &heard).unwrap_or_default();
    let mut names = Vec::new();
    for line in saved.unwrap_or_default().lines() {
        if let Some(name) = line.strip_prefix("802-11-wireless:") {
            let name = unescaped(name);
            // The name it gives a network's connection by itself, on some desktops.
            names.extend(name.strip_prefix("Auto ").map(str::to_owned));
            names.push(name);
        }
    }
    names.extend(heard.lines().map(unescaped));
    names
}

/// A value of `nmcli -t`, which writes `\` before a colon and a `\` of the value's own.
fn unescaped(value: &str) -> String {
    let mut chars = value.chars();
    let mut said = String::new();
    while let Some(c) = chars.next() {
        said.extend(if c == '\\' { chars.next() } else { Some(c) });
    }
    said
}

/// The Bluetooth devices BlueZ knows, by their names.
fn devices(host: &Host) -> Vec<String> {
    if !host.runs("bluetoothd") {
        return Vec::new();
    }
    let known = host.ask("bluetoothctl", &["devices"]).unwrap_or_default();
    let name = |line: &str| Some(line.strip_prefix("Device ")?.split_once(' ')?.1.to_owned());
    known.lines().filter_map(name).collect()
}

/// The user's full name, as the host's list of users has it.
fn person(host: &Host) -> Option<String> {
    let users = host.file("etc/passwd")?;
    let own = users.lines().find_map(|line| {
        let fields: Vec<&str> = line.split(':').collect();
        let own = fields.get(2)?.parse() == Ok(host.user);
        own.then(|| fields.get(4).copied()).flatten()
    })?;
    own.split(',').next().map(str::to_owned)
}
