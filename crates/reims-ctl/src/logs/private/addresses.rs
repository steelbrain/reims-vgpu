//! The addresses in a log, by their form: a hardware address, of a network card, an access point, a
//! router or a Bluetooth device, and an IP address. macOS writes the router's of its Wi-Fi network
//! to the serial port, both of them, and the first without its groups' leading zeros:
//! `InfraPeers: Updated addresses for infra peer: 52:55:a:0:2:2 (10.0.2.2)` (**measured** in VMs of
//! macOS 26.6.2 and 26.7.2).

use std::cell::RefCell;
use std::net::{Ipv4Addr, Ipv6Addr};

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
            let starts = input[at].is_ascii_hexdigit() || input[at] == b':';
            if !starts || (at > 0 && input[at - 1].is_ascii_alphanumeric()) {
                at += 1;
                continue;
            }
            let rest = &input[at..];
            let found = hardware(rest)
                .map(|(len, address)| (len, self.hardware(address)))
                .or_else(|| ip(input, at).map(|(len, ip)| (len, self.ip(ip))));
            match found {
                Some((len, stand_in)) => {
                    out.extend_from_slice(&input[kept..at]);
                    out.extend_from_slice(stand_in.as_bytes());
                    at += len;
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

/// The line of `input` that `at` is in, before `at` and from it.
fn line(input: &[u8], at: usize) -> (&[u8], &[u8]) {
    /// The most of it looked at on either side.
    const NEAR: usize = 200;
    let from = at.saturating_sub(NEAR);
    let to = input.len().min(at + NEAR);
    let before = input[from..at].iter().rposition(|&b| b == b'\n');
    let after = input[at..to].iter().position(|&b| b == b'\n');
    let before = &input[before.map_or(from, |n| from + n + 1)..at];
    (before, &input[at..after.map_or(to, |n| at + n)])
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

/// Whether the four numbers between `before` and `after` in a line are a Linux kernel's release, as
/// WSL's, `6.18.58.1-microsoft-standard-WSL2`: a suffix follows them, and it is Microsoft's or the
/// word `Linux` stands right before them, as in what `uname` says.
fn kernels(before: &[u8], after: &[u8]) -> bool {
    let word = before.len().checked_sub(b"linux ".len());
    let linux = word.is_some_and(|at| {
        let whole = at == 0 || before[at - 1].is_ascii_whitespace();
        whole && before[at..].eq_ignore_ascii_case(b"linux ")
    });
    let microsofts = after.to_ascii_lowercase().starts_with(b"-microsoft");
    after.starts_with(b"-") && (linux || microsofts)
}

/// The IP address that starts at `at` in `input`: its length there and its text. None for one that
/// tells nothing: this computer's own (127.0.0.1), none (0.0.0.0) and those of QEMU's own network,
/// 10.0.2.0/24 and fec0::/64. A public one of four numbers in a line that names a version or a
/// driver is a version, and so is a kernel's release ([`kernels`]); no driver is named where QEMU is
/// given one, `driver=nbd,server.host=ADDRESS` or as JSON, whose quotes a VM's settings escape.
fn ip(input: &[u8], at: usize) -> Option<(usize, String)> {
    let text = &input[at..];
    let run = |is: fn(&u8) -> bool| {
        let len = text.iter().take_while(|b| is(b)).count();
        let ends = |b: &u8| !b.is_ascii_alphanumeric();
        text.get(len).is_none_or(ends).then_some(len)
    };
    let four = run(|b| b.is_ascii_digit() || *b == b'.').and_then(|len| {
        let said = std::str::from_utf8(&text[..len]).ok()?;
        let said = said.trim_end_matches('.');
        let ip: Ipv4Addr = said.parse().ok()?;
        let nobodys = ip.is_loopback()
            || ip.is_unspecified()
            || ip.is_broadcast()
            || ip.octets()[..3] == [10, 0, 2];
        let near = ip.is_private() || ip.is_link_local();
        let (before, from) = line(input, at);
        let whole = [before, from].concat().to_ascii_lowercase();
        let names = |word: &[u8]| {
            let mut ends = (word.len()..=whole.len()).filter(|&end| whole[..end].ends_with(word));
            ends.any(|end| {
                word != b"driver" || !matches!(whole.get(end), Some(b'=' | b'"' | b'\\'))
            })
        };
        let kernel = kernels(before, &from[said.len()..]);
        let version = kernel || names(b"version") || names(b"driver") || names(b"vulkan");
        (!nobodys && (near || !version)).then(|| (said.len(), ip.to_string()))
    });
    let six = || {
        let len = run(|b| b.is_ascii_hexdigit() || *b == b':')?;
        let said = std::str::from_utf8(&text[..len]).ok()?;
        // What ends in one colon is a label, `fe80::1:`.
        let said = match said.strip_suffix(':') {
            Some(rest) if !rest.ends_with(':') => rest,
            _ => said,
        };
        let ip: Ipv6Addr = said.parse().ok()?;
        // A name in C++ can have the form too, `add::dead`: two parts at most, and no digit.
        let parts = said.split(':').filter(|part| !part.is_empty()).count();
        let name = parts <= 2 && !said.bytes().any(|b| b.is_ascii_digit());
        (!name).then_some(())?;
        let nobodys =
            ip.is_loopback() || ip.is_unspecified() || ip.segments()[..4] == [0xfec0, 0, 0, 0];
        (!nobodys).then(|| (said.len(), ip.to_string()))
    };
    four.or_else(six)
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
            // Of a line about Linux, with a suffix as a release has.
            (
                "Linux guest at 203.0.113.9-lan, archlinux 203.0.113.9-1",
                "Linux guest at <IP 4>-lan, archlinux <IP 4>-1",
            ),
            ("ssh linux:203.0.113.9-22", "ssh linux:<IP 4>-22"),
            // Of a user's own QEMU arguments.
            (
                "-blockdev driver=nbd,server.host=203.0.113.9",
                "-blockdev driver=nbd,server.host=<IP 4>",
            ),
            (
                r#"{"driver":"nbd","server":{"host":"203.0.113.9"}}"#,
                r#"{"driver":"nbd","server":{"host":"<IP 4>"}}"#,
            ),
            (
                r#"\"driver\":\"nbd\",\"host\":\"203.0.113.9\""#,
                r#"\"driver\":\"nbd\",\"host\":\"<IP 4>\""#,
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
            "driverVersion = 31.0.15.4, DriverVersion : 31.0.15.4, driver 31.0.15.4",
            "driver version 31.0.15.4 macOS 26.7.2 vulkan 1.4.32.0",
            "Linux 6.18.58.1-microsoft-standard-WSL2 #1 SMP PREEMPT_DYNAMIC x86_64",
            "uname: Linux 6.18.58.1-custom+ x86_64",
            "kernel 5.15.90.1-Microsoft-standard-WSL2",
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
}
