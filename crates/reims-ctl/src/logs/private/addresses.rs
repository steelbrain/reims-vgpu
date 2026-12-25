//! The addresses in a log, by their form: a hardware address, of a network card, an access point, a
//! router or a Bluetooth device, and an IP address. macOS writes the router's of its Wi-Fi network
//! to the serial port, both of them, and the first without its groups' leading zeros:
//! `InfraPeers: Updated addresses for infra peer: 52:55:a:0:2:2 (10.0.2.2)` (**measured** in VMs of
//! macOS 26.6.2 and 26.7.2).
//!
//! A version can have the form of an IPv4 address. What has it is taken for an address, whatever words
//! its line holds, but where its place shows a version: a field of [`FIELDS`], a kernel's release
//! ([`kernels`]) or a package's ([`packages`]). A version that a report hides by mistake costs a
//! question, and an address it shows stays public.

use std::cell::RefCell;
use std::net::{Ipv4Addr, Ipv6Addr};
use std::ops::Range;

/// The addresses a report has replaced so far, each by its place: the same one has the same number
/// in each file.
#[derive(Default)]
pub(super) struct Seen {
    hardware: RefCell<Vec<Vec<u8>>>,
    ip: RefCell<Vec<String>>,
}

/// The number of `one` in `seen`, from 1.
fn number<T: PartialEq>(seen: &RefCell<Vec<T>>, one: T) -> usize {
    let mut seen = seen.borrow_mut();
    let at = seen.iter().position(|s| *s == one).unwrap_or_else(|| {
        seen.push(one);
        seen.len() - 1
    });
    at + 1
}

impl Seen {
    /// `input` with a stand-in for each address; None where it holds none.
    pub(super) fn hide(&self, input: &[u8]) -> Option<Vec<u8>> {
        let mut out = Vec::new();
        let mut kept = 0;
        let mut at = 0;
        while at < input.len() {
            let whole = at == 0 || !input[at - 1].is_ascii_alphanumeric();
            let hex = input[at].is_ascii_hexdigit() || input[at] == b':';
            let rest = &input[at..];
            let found = (whole && hex)
                .then(|| {
                    hardware(rest)
                        .map(|(len, address)| (len, self.hardware(address)))
                        .or_else(|| ipv6(rest).map(|(len, ip)| (len, self.ip(ip))))
                })
                .flatten()
                .map(|(len, stand_in)| (at..at + len, stand_in))
                .or_else(|| ipv4(input, at).map(|(place, ip)| (place, self.ip(ip))));
            match found {
                Some((place, stand_in)) => {
                    out.extend_from_slice(&input[kept..place.start]);
                    out.extend_from_slice(stand_in.as_bytes());
                    at = place.end;
                    kept = at;
                }
                None => at += 1,
            }
        }
        if kept == 0 {
            return None;
        }
        out.extend_from_slice(&input[kept..]);
        Some(out)
    }

    fn hardware(&self, address: Vec<u8>) -> String {
        format!("<address {}>", number(&self.hardware, address))
    }

    fn ip(&self, address: String) -> String {
        format!("<IP {}>", number(&self.ip, address))
    }
}

/// What stands before `at` in its line in `input`, in small letters.
fn before(input: &[u8], at: usize) -> Vec<u8> {
    /// The most of it looked at.
    const NEAR: usize = 40;
    let near = &input[at.saturating_sub(NEAR)..at];
    let line = near.iter().rposition(|&b| b == b'\n').map_or(0, |n| n + 1);
    near[line..].to_ascii_lowercase()
}

/// The hardware address `text` starts with, its length there and its bytes: six groups or more, as
/// a Thunderbolt or InfiniBand card's has, of two hexadecimal digits between one kind of `:`, `-` or
/// `_`, the last as in the names of BlueZ's objects; between colons one digit is enough. None for
/// one of zeros or ones alone, which is no device's.
fn hardware(text: &[u8]) -> Option<(usize, Vec<u8>)> {
    let mut bytes = Vec::new();
    let mut between = None;
    let mut at = 0;
    loop {
        let digits = text[at..].iter().take_while(|b| b.is_ascii_hexdigit());
        let digits = digits.take(3).count();
        let group = std::str::from_utf8(&text[at..at + digits]).ok()?;
        let whole = match between {
            Some(b':') | None => (1..=2).contains(&digits),
            _ => digits == 2,
        };
        if !whole {
            return None;
        }
        bytes.push(u8::from_str_radix(group, 16).ok()?);
        at += digits;
        match text.get(at) {
            Some(b) if between.is_none() && b":-_".contains(b) => between = Some(*b),
            Some(b) if Some(*b) == between => {
                // One that ends a sentence, or a label, is no part of it.
                let more = text.get(at + 1).is_some_and(u8::is_ascii_hexdigit);
                if !more {
                    break;
                }
            }
            Some(b) if b.is_ascii_alphanumeric() => return None,
            _ => break,
        }
        at += 1;
    }
    // A first group of one digit before a `-` or `_`.
    let short = between != Some(b':') && !text.get(2).is_some_and(|b| b":-_".contains(b));
    let nobodys = bytes.iter().all(|b| *b == 0) || bytes.iter().all(|b| *b == 0xff);
    (bytes.len() >= 6 && !short && !nobodys).then_some((at, bytes))
}

/// The names of the fields that hold a version of four numbers, as a report has them, in small
/// letters: vulkaninfo's and [`crate::gpu`]'s, that of a Wi-Fi card's driver
/// ([`super::super::wireless`]), and that of Windows' display adapters, whose line reims-ctl writes
/// (`NAME  [DEVICE]  driver VERSION`). The number is its whole value, or begins it.
const FIELDS: [&[u8]; 6] = [
    b"driverversion",
    b"driverinfo",
    b"conformanceversion",
    b"apiversion",
    b"driver version",
    b"]  driver",
];

/// Whether what stands in a line `before` four numbers is one of [`FIELDS`], a sign and quotes
/// aside: `driverVersion = `, `DriverVersion : `, `driverInfo "`.
fn field(before: &[u8]) -> bool {
    let sign = |b: &u8| b" \t=:\"".contains(b);
    let name = before.iter().rposition(|b| !sign(b)).map_or(0, |n| n + 1);
    name < before.len() && FIELDS.iter().any(|field| before[..name].ends_with(field))
}

/// Whether the numbers between `before` and `after` in a line are a Linux kernel's release: WSL's,
/// `6.18.58.1-microsoft-standard-WSL2`, or one where `uname -srvm` says it, `Linux RELEASE #1 SMP`.
fn kernels(before: &[u8], after: &[u8]) -> bool {
    const LINUX: &[u8] = b"linux ";
    const WSL: &[u8] = b"-microsoft-standard";
    let wsl = after.len() >= WSL.len() && after[..WSL.len()].eq_ignore_ascii_case(WSL);
    let start = before.strip_suffix(LINUX);
    let said = start.is_some_and(|start| start.last().is_none_or(u8::is_ascii_whitespace));
    let end = after.iter().position(u8::is_ascii_whitespace);
    wsl || (said && end.is_some_and(|end| after[end..].starts_with(b" #")))
}

/// Whether the numbers after `before` are a package's version by what they are written onto: a `v`
/// that is a word's start, or `ubuntu`, as in `26.3.1-1ubuntu1.26.4.1`.
fn packages(before: &[u8]) -> bool {
    let v = before.strip_suffix(b"v");
    v.is_some_and(|start| !start.last().is_some_and(u8::is_ascii_alphanumeric))
        || before.ends_with(b"ubuntu")
}

/// Whether an address tells nothing: this computer's own (127.0.0.0/8), one of QEMU's own network,
/// 10.0.2.0/24, and one that is no computer's: 0.0.0.0/8, a group's, a network's mask.
fn nobodys(ip: Ipv4Addr) -> bool {
    let [first, ..] = ip.octets();
    ip.is_loopback() || first == 0 || first >= 224 || ip.octets()[..3] == [10, 0, 2]
}

/// The IPv4 address in the row of numbers that starts at `at` in `input`, its place there and its
/// text, whatever is written onto it: a number at one end, as the port tcpdump and macOS's netstat
/// write, `203.0.113.9.443`, a port or a network's length, the rest of a name or a word. None for one
/// that is [`nobodys`], for a version, and in a longer row.
fn ipv4(input: &[u8], at: usize) -> Option<(Range<usize>, String)> {
    let digit = |at: usize| input.get(at).is_some_and(u8::is_ascii_digit);
    let within = at > 0 && (digit(at - 1) || (input[at - 1] == b'.' && at > 1 && digit(at - 2)));
    if !digit(at) || within {
        return None;
    }
    let mut end = at;
    while digit(end) || (input.get(end) == Some(&b'.') && digit(end + 1)) {
        end += 1;
    }
    let row = std::str::from_utf8(&input[at..end]).ok()?;
    let before = before(input, at);
    if field(&before) || packages(&before) {
        return None;
    }
    let one = |start: usize, said: &str| {
        let ip: Ipv4Addr = said.parse().ok()?;
        let release = !ip.is_private() && kernels(&before, &input[end..]);
        (!nobodys(ip) && !release).then(|| (start..start + said.len(), ip.to_string()))
    };
    match row.split('.').count() {
        4 => one(at, row),
        5 => {
            let (first, _) = row.rsplit_once('.')?;
            let (_, last) = row.split_once('.')?;
            one(at, first).or_else(|| one(end - last.len(), last))
        }
        _ => None,
    }
}

/// The IPv6 address `text` starts with, its length there and its text, one that ends in an IPv4
/// address too, `::ffff:203.0.113.9`. None for one that tells nothing: this computer's own, none (::),
/// those of QEMU's own network, fec0::/64, and an IPv4 address's that is [`nobodys`].
fn ipv6(text: &[u8]) -> Option<(usize, String)> {
    let run = |more: &dyn Fn(u8) -> bool| {
        let is = |b: &&u8| b.is_ascii_hexdigit() || **b == b':' || more(**b);
        std::str::from_utf8(&text[..text.iter().take_while(is).count()]).ok()
    };
    let parse = |said: &str| said.parse::<Ipv6Addr>().ok().map(|ip| (said.len(), ip));
    // With an IPv4 address at its end, and maybe a port or a full stop after that.
    let mut mixed = run(&|b| b == b'.')?;
    let mut found = None;
    while let (None, Some((start, _))) = (found, mixed.rsplit_once('.')) {
        found = parse(mixed);
        mixed = start;
    }
    let (len, ip) = found.or_else(|| {
        let said = run(&|_| false)?;
        // One from a network of the internet's, or of a home, is one with a word written onto it too.
        let of_a_network = said.as_bytes().get(4) == Some(&b':')
            && ["2", "3", "fe8", "fc", "fd"]
                .iter()
                .any(|start| said.to_ascii_lowercase().starts_with(start));
        let ends = !text.get(said.len()).is_some_and(u8::is_ascii_alphanumeric);
        (ends || of_a_network).then_some(())?;
        // What ends in one colon is a label, `fe80::1:`.
        let said = match said.strip_suffix(':') {
            Some(rest) if !rest.ends_with(':') => rest,
            _ => said,
        };
        // A name in C++ can have the form too, `add::dead`: two parts at most, and no digit.
        let parts = said.split(':').filter(|part| !part.is_empty()).count();
        let name = parts <= 2 && !said.bytes().any(|b| b.is_ascii_digit());
        (!name).then(|| parse(said)).flatten()
    })?;
    let nothing = ip.is_loopback()
        || ip.is_unspecified()
        || ip.segments()[..4] == [0xfec0, 0, 0, 0]
        || ip.to_ipv4_mapped().is_some_and(nobodys);
    (!nothing).then(|| (len, ip.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn addresses_have_stand_ins_and_what_only_looks_like_one_stays() {
        let seen = Seen::default();
        let hides = |text: &str| {
            let hidden = seen.hide(text.as_bytes());
            String::from_utf8(hidden.unwrap_or_else(|| text.into())).unwrap()
        };
        for (text, said) in [
            (
                "peer: 2:0:a:0:b:c (192.168.7.1)FSM",
                "peer: <address 1> (<IP 1>)FSM",
            ),
            ("bssid=02:00:0A:00:0B:0C,", "bssid=<address 1>,"),
            ("/org/bluez/hci0/dev_02_00_0A_00_0B_0D/x", {
                "/org/bluez/hci0/dev_<address 2>/x"
            }),
            ("02-00-0a-00-0b-0d: gone", "<address 2>: gone"),
            (
                "eth 2001:db8::7: up, fe80::1%en0",
                "eth <IP 2>: up, <IP 3>%en0",
            ),
            (
                "to 192.168.7.1. Then 203.0.113.9:80",
                "to <IP 1>. Then <IP 4>:80",
            ),
            ("8 groups 02:00:00:0a:00:00:00:0b", "8 groups <address 3>"),
            // Beside Linux's name, but no kernel's release.
            (
                "linux: 203.0.113.9 and 192.168.7.1-lan",
                "linux: <IP 4> and <IP 1>-lan",
            ),
            // No digit, as a C++ name, but more parts.
            (
                "from fdab:cdef::feed:beef, dead::beef:cafe",
                "from <IP 5>, <IP 6>",
            ),
        ] {
            assert_eq!(hides(text), said);
        }
        for stays in [
            "at 12:34:56.789, 2026-12-24T10:11:12Z, 0000:02:00.0, 10de:2204",
            "127.0.0.1:5900 0.0.0.0 10.0.2.15 fec0::2 ::1 00:00:00:00:00:00 ff:ff:ff:ff:ff:ff",
            "std::add::dead IONScanManager::startScan() cafe::Beef",
            "4a2b8c1d-0e3f-4a5b-8c6d-7e8f9a0b1c2d 1-2-3-4-5-6",
            "x02:00:0a:00:0b:0c",
        ] {
            assert_eq!(hides(stays), stays);
        }
        assert_eq!(seen.hide(b"no address"), None);
        let raw = seen.hide(b"\xff\xfe 02:00:0a:00:0b:0c \x80").unwrap();
        assert_eq!(raw, b"\xff\xfe <address 1> \x80");
    }

    /// A public address goes from each kind of line a report has, whatever words stand beside it and
    /// whatever is written onto it
    #[test]
    fn a_public_address_goes_from_every_line() {
        for line in [
            // QEMU's log, and the commands and settings a user gives it.
            "qemu-system-x86_64: -vnc @:0: Failed to bind socket: driver version 1",
            "-blockdev driver=nbd,server.host=@,server.port=10809",
            r#"extra_args = ["-blockdev", "{\"driver\":\"nbd\",\"host\":\"@\"}"]"#,
            "-netdev user,id=n,hostfwd=tcp:@:2222-:22 -device vulkan-version",
            "-drive file=nbd://@:10809/disk,format=raw",
            "qemu: Failed to connect to '@:4444': driver version mismatch",
            "WARN reims_vgpu: Vulkan driver version of the VM at @ is not known",
            // The guest's serial port.
            "en0: driver version 3 link up, router @",
            "InfraPeers: Updated addresses for infra peer: (@)FSM",
            "IP @.443 > @.51820: driver",
            "utun3: @ --> @/32, Darwin Kernel Version 26.5.0",
            "kernel: addr@ version",
            // Beside Linux's name, or a kernel's, but no release.
            "Linux version at @, linux @-lan, archlinux @-1 #1",
            "Linux guest @-microsoft-pc",
            "linux: @ and Linux @ is up",
            // No field's own value.
            "[nbd] driver @, version @, version=@, vulkan @",
            "driverVersion of @, srv@, the version is v1.2 at @.",
            "from @..@, then @...",
            "eth0.@, 2026-12-300.@ up",
            "host.@.static.example and ptr @.in-addr.arpa",
            "a_@_b, <@>, [@], '@', \"@\", @,@;@",
        ] {
            let seen = Seen::default();
            let hidden = seen.hide(line.replace('@', "203.0.113.9").as_bytes());
            let want = line.replace('@', "<IP 1>");
            assert_eq!(String::from_utf8(hidden.unwrap()).unwrap(), want);
        }
        for line in [
            "driver version 1: nbd://[@]:10809",
            "vulkan: @, @%en0, @/64, (@)FSM, @.",
            "inet6 @ prefixlen 64 autoconf driver",
            "host=@,driver=nbd",
        ] {
            for address in ["2001:db8::7", "2001:db8:1:2:3:4:5:6", "::ffff:203.0.113.9"] {
                let seen = Seen::default();
                let hidden = seen.hide(line.replace('@', address).as_bytes());
                let want = line.replace('@', "<IP 1>");
                assert_eq!(String::from_utf8(hidden.unwrap()).unwrap(), want);
            }
        }
        let seen = Seen::default();
        let ported = seen.hide(b"IP6 ::ffff:203.0.113.9.443 > 2001:db8::7.443: tcp");
        assert_eq!(ported.unwrap(), b"IP6 <IP 1>.443 > <IP 2>.443: tcp");
    }

    /// The versions a report has stay, also of four numbers that an address could have
    #[test]
    fn a_version_stays() {
        for line in [
            // vulkaninfo's.
            "    driverVersion      = 610.47.5.0 (2559705088)",
            "\tdriverVersion      = 31.0.15.4",
            "\tconformanceVersion = 1.4.1.3",
            "\tapiVersion         = 1.4.329 (4211017)",
            "\tdriverInfo         = Mesa 26.3.1-arch1.1",
            "Vulkan Instance Version: 1.4.329",
            // Of system.txt.
            "    driverVersion 0x986bc140, driverName \"NVIDIA\", driverInfo \"610.47.05\"",
            "    driverVersion 0x1, driverName \"Intel\", driverInfo \"9.17.10.4\"",
            "NVIDIA GeForce RTX 2080, 610.47.05, 8192 MiB",
            "Mesa 26.3.1-1ubuntu1.26.4.1, 26.3.1-0ubuntu0.26.10.1, 26.4.0-devel (git-3f2.1a)",
            "DriverVersion : 32.0.15.6094",
            "DriverVersion : 9.17.10.4\r\nDriverVersion        : 32.0.101.8132",
            "Contoso GPU  [PCI\\VEN_1002&DEV_744C&SUBSYS_00000000]  driver 31.0.15.4",
            "Contoso GPU  [PCI\\VEN_10DE&DEV_2204&SUBSYS_00000000]  driver 32.0.15.6094",
            "Microsoft Windows 11 Pro  10.0.26300",
            "Wi-Fi card 1: PCI 17cb:1103, driver qcwlan64.sys, driver version 3.0.0.123",
            "ProductVersion:\t\t26.7.2\nBuildVersion:\t\t25H123",
            "macOS 26.7.2 (25H123), Darwin Kernel Version 26.5.0: root:xnu-12377.61.12~1",
            "Linux 6.18.58.1-microsoft-standard-WSL2 #1 SMP PREEMPT_DYNAMIC x86_64",
            "uname: Linux 6.18.58.1-custom+ #1 SMP x86_64",
            "Linux 7.3.8-1-cachyos #1 SMP PREEMPT_DYNAMIC x86_64",
            "kernel 5.15.90.1-Microsoft-standard-WSL2",
            "QEMU emulator version 11.0.50 (v11.0.0-1234-g0123456789), firmware v1.2.3.4",
            // No version and no address.
            "255.255.255.0 224.0.0.251 0.0.0.0 usb 3-2.1.1.1.1.1.1.1 OID 1.3.6.1.4.1",
            "core::f32::max, a2::b3x, 0000:02:00.0, 12:34:56.789, ::ffff:127.0.0.1",
        ] {
            let hidden = Seen::default().hide(line.as_bytes());
            let hidden = hidden.map(|hidden| String::from_utf8(hidden).unwrap());
            assert_eq!(hidden, None, "{line}");
        }
    }
}
