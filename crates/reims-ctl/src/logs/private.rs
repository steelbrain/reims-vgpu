//! Replaces known host and VM values in a bug report's files before they enter the zip: a report
//! is attached to public GitHub issues, and its logs, settings and launch script carry paths,
//! addresses and serials from the user's machine.
//!
//! Only known values collected for the report are replaced, never guesses by pattern, and each
//! stand-in says what stood there:
//! - the user's home directory (and its canonicalized form, where that differs) -> `~`, only as the
//!   start of a path and whole parts of it, and never when the home is empty, `/` or a bare drive
//!   root; on Windows with `\`, `/` and `\\`, ASCII case-insensitively;
//! - the user's name (`USER` else `LOGNAME` on Unix, `USERNAME` on Windows, and the home's last
//!   component, skipping `root` and the names of system directories) -> `<user>`, only as a whole path component after a separator, so
//!   a bare name such as `amd`, `intel` or `mac` does not garble the log;
//! - the VM's MAC (`vm.config.network.mac`), its Wi-Fi card's and its Bluetooth adapter's addresses,
//!   the host adapter's kept for it among them -> `<mac>`, ASCII case-insensitively;
//! - each passed-through USB device's serial (`vm.config.usb[].serial`) of at least 8 bytes, as a
//!   shorter one, such as the `1` some devices all have, is no one's and would match any number ->
//!   `<serial>`;
//! - each passed-through host disk under `/dev/disk/by-id/` -> its link name as `<disk N>`,
//!   counted from 1, leaving loop devices and other paths unchanged;
//! - the VM's OpenCore identity, read best-effort from its image without mounting: serial ->
//!   `<serial>`, MLB -> `<mlb>`, UUID -> `<uuid>` (ASCII case-insensitive), and ROM in plain
//!   hex form -> `<rom>` (ASCII case-insensitive), each whether or not the image has the others;
//! - an arm64 VM's ECID, in hex and in decimal -> `<ecid>`;
//! - an arm64 VM's serial number, its settings' own and one its extra QEMU arguments give, of at
//!   least 8 bytes, as a USB device's -> `<serial>`;
//! - values of `extra_env` variables whose name contains `TOKEN`, `PASSWORD` or `SECRET` (ASCII
//!   case-insensitive) of at least 8 bytes, as a shorter one may be a word of the log -> `<hidden>`, and whatever a line that sets such a
//!   variable, `export NAME=` or `NAME = "`, gives it: a start's one-off `--env`, an earlier
//!   start's value and one the shell or TOML quotes are none of the settings' own text.
//!
//! In the logs, and in what a report quotes of them, two more things are replaced, as macOS writes its
//! router's address to the serial port, and a program may quote what it was near. The first is in
//! system.txt, vm.toml and launch.sh too, as a user may give QEMU a card or a network of their own:
//! - every hardware address, by its form, and every IP address but the host's own loopback and those
//!   of QEMU's own network, as `<address N>` and `<IP N>`, each one the same number throughout the
//!   report ([`Private::scrub_log`]); a version of four numbers stays where its place shows that it is
//!   one ([`mod@addresses`]);
//! - on Linux, the names of the networks and Bluetooth devices the host knows, the host's own name
//!   and the user's full one ([`names`]), as `<network N>`, `<device N>`, `<host>` and `<person>`,
//!   as whole words: one of under 4 bytes between quotes or brackets only, and none that
//!   reims-vgpu's own lines have as a word;
//! - what a line gives an `SSID`, with the rest of it -> `<hidden>`.
//!
//! What the VM's settings no longer hold, a MAC or a device since changed, is not known here, and
//! stays in the logs of the starts that had it, as do the lines after the first of a one-off secret
//! of several.
//!
//! Longer values are replaced before shorter ones, and empty values are ignored. Replacements run
//! on raw bytes so non-UTF-8 bytes in logs are left unchanged.

mod addresses;
mod names;

use crate::vm::Vm;
use std::borrow::Cow;
use std::path::{Path, PathBuf};

/// Whether `text` holds what a log's lines have a stand-in for as an address.
pub(super) fn has_address(text: &str) -> bool {
    addresses::Seen::default().hide(text.as_bytes()).is_some()
}

/// Known values for one report and their stand-ins, ordered longest needle first.
pub(super) struct Private {
    rules: Vec<Rule>,
    /// The names, for the logs ([`Private::scrub_log`]).
    names: Vec<Rule>,
    addresses: addresses::Seen,
}

/// How a match's edges must sit in the surrounding bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Boundary {
    /// Anywhere in the bytes.
    Any,
    /// Must start a path and end one of its parts, so `/home/al` matches neither in
    /// `/home/alice` nor in `/mnt/home/al`, where [`Boundary::PathComponent`] finds the name.
    PathStart,
    /// Must be a whole part of a path after a separator (`/` on Unix; `/` or `\` on Windows).
    PathComponent { windows: bool },
    /// Must be a whole word or several: no letter or digit beside it.
    Words,
    /// Must stand between quotes or brackets, or after an equals sign and before a space or the
    /// line's end.
    Quoted,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Rule {
    needle: Vec<u8>,
    stand_in: String,
    case_insensitive: bool,
    boundary: Boundary,
}

/// The known values collected for one report, before they are turned into replacement rules.
#[derive(Default)]
struct Sources {
    windows: bool,
    homes: Vec<String>,
    env_user: Option<String>,
    mac: Option<String>,
    /// The addresses of the VM's Wi-Fi card and Bluetooth adapter.
    wireless: Vec<String>,
    /// The USB devices' serial numbers, and an arm64 VM's own.
    serials: Vec<String>,
    host_disks: Vec<PathBuf>,
    /// The OpenCore identity's values and their stand-ins.
    identity: Vec<(String, &'static str)>,
    ecid: Option<u64>,
    /// Names the user's directories go by beside the home's own.
    other_users: Vec<String>,
    extra_env: Vec<(String, String)>,
}

impl Private {
    /// Collects the known private values for `vm` on this host, once per report.
    pub(super) fn for_vm(vm: &Vm, host: &super::wireless::Host) -> Private {
        let home = crate::paths::home();
        let mut homes = vec![home.to_string_lossy().into_owned()];
        if let Ok(canon) = std::fs::canonicalize(&home) {
            let s = canon.to_string_lossy().into_owned();
            if !homes.contains(&s) {
                homes.push(s);
            }
        }
        let opencore = vm.config.q35.as_ref().and_then(|q| {
            crate::opencore::Config::read(&vm.path(&q.opencore), q.opencore_format).ok()
        });
        let cfg = &vm.config;
        let usb = cfg.usb.iter().filter_map(|u| u.serial.clone());
        let own = cfg.vmapple.as_ref().and_then(|v| v.serial.clone());
        let given = cfg.serial_in_extra_args().map(String::from);
        let src = Sources {
            windows: cfg!(windows),
            homes,
            env_user: env_user(),
            mac: Some(cfg.network.mac.clone()),
            wireless: [1, 2]
                .map(|n| crate::wireless::address(&cfg.network.mac, n))
                .into_iter()
                .chain(crate::bluetooth_address::kept_text(vm))
                .collect(),
            serials: usb.chain(own).chain(given).collect(),
            host_disks: cfg.host_disks.iter().map(|d| d.path.clone()).collect(),
            identity: opencore.map(|c| identity(&c)).unwrap_or_default(),
            ecid: cfg.vmapple.as_ref().map(|v| v.ecid),
            other_users: if cfg!(windows) {
                short_user(&std::env::temp_dir().to_string_lossy())
                    .into_iter()
                    .collect()
            } else {
                Vec::new()
            },
            extra_env: cfg.extra_env.clone().into_iter().collect(),
        };
        let mut p = Private::from_sources(src);
        p.add_names(names::known(host));
        p
    }

    /// No replacements, for tests of the zip writer alone.
    #[cfg(test)]
    pub(super) fn empty() -> Private {
        Private::from_sources(Sources::default())
    }

    /// Has the logs' names replaced ([`Private::scrub_log`]), each with its stand-in.
    fn add_names(&mut self, names: Vec<(String, String)>) {
        for (name, stand_in) in names {
            let boundary = match name.len() {
                ..4 => Boundary::Quoted,
                _ => Boundary::Words,
            };
            let rule = Rule {
                needle: name.into_bytes(),
                stand_in,
                case_insensitive: false,
                boundary,
            };
            if !rule.needle.is_empty() && !self.names.iter().any(|r| same_rule(r, &rule)) {
                self.names.push(rule);
            }
        }
        let longest_first = |r: &Rule| std::cmp::Reverse(r.needle.len());
        self.names.sort_by_key(longest_first);
    }

    /// Builds the ordered rules from `src`.
    fn from_sources(src: Sources) -> Private {
        let mut p = Private {
            rules: Vec::new(),
            names: Vec::new(),
            addresses: addresses::Seen::default(),
        };
        for home in &src.homes {
            p.add_home(home, src.windows);
        }
        for u in src.env_user.iter().chain(&src.other_users) {
            p.add_user(u, src.windows);
        }
        for home in &src.homes {
            if let Some(last) = last_component(home, src.windows) {
                p.add_user(last, src.windows);
            }
        }
        for mac in src.mac.into_iter().chain(src.wireless) {
            p.push_plain(mac, "<mac>", true);
        }
        for serial in src.serials {
            if serial.len() >= 8 {
                p.push_plain(serial, "<serial>", false);
            }
        }
        let mut disk_num = 0usize;
        for path in &src.host_disks {
            if let Some(link) = by_id_link_name(path) {
                disk_num += 1;
                p.push_plain(link.to_string(), &format!("<disk {disk_num}>"), false);
            }
        }
        for (value, stand_in) in src.identity {
            p.push_plain(value, stand_in, true);
        }
        // A short ECID, such as a hand-written 0x1, is no one's, and would match any number.
        if let Some(ecid) = src.ecid.filter(|e| *e > u64::from(u32::MAX)) {
            p.push_plain(format!("{ecid:016x}"), "<ecid>", true);
            p.push_plain(format!("{ecid:x}"), "<ecid>", true);
            p.push_plain(ecid.to_string(), "<ecid>", false);
        }
        for (key, value) in src.extra_env {
            if is_secret_env(&key) && value.len() >= 8 {
                p.push_plain(value, "<hidden>", false);
            }
        }
        p.rules.sort_by(|a, b| {
            let key = |r: &Rule| (std::cmp::Reverse(r.needle.len()), boundary_rank(r.boundary));
            key(a).cmp(&key(b)).then_with(|| a.needle.cmp(&b.needle))
        });
        p
    }

    fn push_plain(&mut self, needle: String, stand_in: &str, case_insensitive: bool) {
        self.push_rule(Rule {
            needle: needle.into_bytes(),
            stand_in: stand_in.into(),
            case_insensitive,
            boundary: Boundary::Any,
        });
    }

    fn push_rule(&mut self, rule: Rule) {
        if rule.needle.is_empty() || self.rules.iter().any(|r| same_rule(r, &rule)) {
            return;
        }
        self.rules.push(rule);
    }

    fn add_home(&mut self, home: &str, windows: bool) {
        if !windows {
            let trimmed = home.trim_end_matches('/');
            if trimmed.is_empty() {
                return;
            }
            self.push_rule(Rule {
                needle: trimmed.as_bytes().to_vec(),
                stand_in: "~".into(),
                case_insensitive: false,
                boundary: Boundary::PathStart,
            });
            return;
        }
        let norm = home.replace('/', "\\");
        let mut candidates = vec![norm.as_str()];
        // std::fs::canonicalize on Windows prepends `\\?\`; match both forms.
        if let Some(rest) = norm.strip_prefix(r"\\?\")
            && starts_with_drive(rest)
        {
            candidates.push(rest);
        }
        for cand in candidates {
            let trimmed = cand.trim_end_matches('\\');
            if is_bare_windows_home(trimmed) {
                continue;
            }
            for spelling in [
                trimmed.to_string(),
                trimmed.replace('\\', "/"),
                trimmed.replace('\\', "\\\\"),
            ] {
                self.push_rule(Rule {
                    needle: spelling.into_bytes(),
                    stand_in: "~".into(),
                    case_insensitive: true,
                    boundary: Boundary::PathStart,
                });
            }
        }
    }

    fn add_user(&mut self, name: &str, windows: bool) {
        if name.is_empty()
            || NOT_USERS.contains(&name)
            || name.contains('/')
            || (windows && name.contains('\\'))
        {
            return;
        }
        self.push_rule(Rule {
            needle: name.as_bytes().to_vec(),
            stand_in: "<user>".into(),
            case_insensitive: windows,
            boundary: Boundary::PathComponent { windows },
        });
    }

    /// Replaces every known value in `input` with its stand-in, leaving every other byte
    /// unchanged. Borrows `input` where nothing matched.
    pub(super) fn scrub<'a>(&self, input: &'a [u8]) -> Cow<'a, [u8]> {
        // The values first: one of several lines is whole only before its first line is hidden.
        match replace(&self.rules, input) {
            Cow::Borrowed(b) => hide_set_secrets(b),
            Cow::Owned(o) => match hide_set_secrets(&o) {
                Cow::Borrowed(_) => Cow::Owned(o),
                Cow::Owned(hidden) => Cow::Owned(hidden),
            },
        }
    }

    /// [`Private::scrub`] of a log, or of what quotes one: the names and every address of a device's
    /// too.
    pub(super) fn scrub_log<'a>(&self, input: &'a [u8]) -> Cow<'a, [u8]> {
        let then = |done: Cow<'a, [u8]>, next: &dyn Fn(&[u8]) -> Option<Vec<u8>>| {
            next(&done).map_or(done, Cow::Owned)
        };
        let done = self.scrub(input);
        let done = then(done, &|b| match replace(&self.names, b) {
            Cow::Borrowed(_) => None,
            Cow::Owned(o) => Some(o),
        });
        let done = then(done, &hide_ssids);
        then(done, &|b| self.addresses.hide(b))
    }

    /// `input`, a VM's settings or a command made of them, with stand-ins for the known values and
    /// for each address.
    pub(super) fn scrub_settings<'a>(&self, input: &'a [u8]) -> Cow<'a, [u8]> {
        let done = self.scrub(input);
        match self.addresses.hide(&done) {
            Some(hidden) => Cow::Owned(hidden),
            None => done,
        }
    }
}

/// `input` with the rest of each line that gives an `SSID`, a network's name, a value: the guest's
/// macOS joins networks this host may know nothing of. None where no line does.
fn hide_ssids(input: &[u8]) -> Option<Vec<u8>> {
    const KEY: &[u8] = b"ssid";
    let value = |line: &[u8]| {
        let mut keys = line.windows(KEY.len()).enumerate();
        keys.find_map(|(at, word)| {
            let is = word.eq_ignore_ascii_case(KEY);
            let bssid = at > 0 && line[at - 1].eq_ignore_ascii_case(&b'b');
            let after = at + KEY.len();
            let blanks = line[after..].iter().take_while(|b| **b == b' ').count();
            let set = matches!(line.get(after + blanks), Some(b'=' | b':'));
            (is && !bssid && set).then_some(after + blanks + 1)
        })
    };
    let mut out = Vec::new();
    let mut any = false;
    for line in input.split_inclusive(|&b| b == b'\n') {
        match value(line) {
            Some(at) => {
                any = true;
                out.extend_from_slice(&line[..at]);
                out.extend_from_slice(b"<hidden>");
                out.extend(line.ends_with(b"\n").then_some(b'\n'));
            }
            None => out.extend_from_slice(line),
        }
    }
    any.then_some(out)
}

/// `input` with what `rules`, the longest first, find replaced.
fn replace<'a>(rules: &[Rule], input: &'a [u8]) -> Cow<'a, [u8]> {
    if rules.is_empty() || input.is_empty() {
        return Cow::Borrowed(input);
    }
    // Non-overlapping `(start, end, rule_index)` spans in `input`, sorted by `start`.
    // Earlier (longer) rules claim their spans first, so shorter values never break a longer
    // match and later rules never match inside an earlier rule's stand-in.
    let mut taken: Vec<(usize, usize, usize)> = Vec::new();
    for (rule_idx, rule) in rules.iter().enumerate() {
        let added = find_rule(input, rule, rule_idx, &taken);
        if !added.is_empty() {
            taken = merge_spans(taken, added);
        }
    }
    if taken.is_empty() {
        return Cow::Borrowed(input);
    }
    let mut out = Vec::with_capacity(input.len());
    let mut at = 0;
    for (start, end, rule_idx) in taken {
        out.extend_from_slice(&input[at..start]);
        out.extend_from_slice(rules[rule_idx].stand_in.as_bytes());
        at = end;
    }
    out.extend_from_slice(&input[at..]);
    Cow::Owned(out)
}

/// Names no path part is replaced for: `root`, which is no one's, and those of the directories
/// system paths start with, which a user of that name would take out of the whole report.
pub(super) const NOT_USERS: [&str; 25] = [
    "user", "local", "share", ".", "..", "root", "bin", "boot", "dev", "disk", "etc", "home",
    "lib", "lib64", "media", "mnt", "opt", "proc", "run", "sbin", "srv", "sys", "tmp", "usr",
    "var",
];

/// `input` with what a line gives a variable whose name marks a secret ([`set_secret`]) hidden.
fn hide_set_secrets(input: &[u8]) -> Cow<'_, [u8]> {
    let mut out = Vec::new();
    let mut kept = 0;
    let mut at = 0;
    for line in input.split_inclusive(|&b| b == b'\n') {
        let text = line.strip_suffix(b"\n").unwrap_or(line);
        let text = text.strip_suffix(b"\r").unwrap_or(text);
        if let Some(value) = set_secret(text) {
            out.extend_from_slice(&input[kept..at + value]);
            out.extend_from_slice(b"<hidden>");
            kept = at + text.len();
        }
        at += line.len();
    }
    if kept == 0 {
        return Cow::Borrowed(input);
    }
    out.extend_from_slice(&input[kept..]);
    Cow::Owned(out)
}

/// Where the value starts in a line that gives a variable whose name marks a secret one, as a
/// shell script (`export NAME=value`) or TOML (`NAME = "value"`) does.
fn set_secret(line: &[u8]) -> Option<usize> {
    let mut at = line.iter().take_while(|b| b.is_ascii_whitespace()).count();
    let export = line[at..].starts_with(b"export ");
    if export {
        at += b"export ".len();
    }
    let eq = at + line[at..].iter().take(256).position(|&b| b == b'=')?;
    let name = std::str::from_utf8(&line[at..eq]).ok()?.trim();
    let name = name.trim_matches(['"', '\'']);
    if name.contains(char::is_whitespace) || !is_secret_env(name) {
        return None;
    }
    let value = eq + 1 + line[eq + 1..].iter().take_while(|&&b| b == b' ').count();
    let quoted = matches!(line.get(value), Some(b'"' | b'\''));
    (export || quoted).then_some(value)
}

/// The values of `config`'s identity a report replaces, each one it has, with their stand-ins.
fn identity(config: &crate::opencore::Config) -> Vec<(String, &'static str)> {
    let text = |key, stand_in| {
        let value = config.generic_text(key)?.trim();
        // A placeholder shorter than any of Apple's would match text that is not it.
        (value.len() >= 8).then(|| (value.to_string(), stand_in))
    };
    let rom = config.rom_hex().filter(|r| r.len() >= 8);
    [
        text("SystemSerialNumber", "<serial>"),
        text("MLB", "<mlb>"),
        text("SystemUUID", "<uuid>"),
        rom.map(|r| (r, "<rom>")),
    ]
    .into_iter()
    .flatten()
    .collect()
}

/// The user's directory in `temp`, Windows' `%TEMP%`, which may spell it in its short form
/// (`C:\Users\JOHNSM~1\AppData\Local\Temp`).
fn short_user(temp: &str) -> Option<String> {
    let mut parts = temp.split(['\\', '/']);
    parts.find(|p| p.eq_ignore_ascii_case("users"))?;
    parts.next().map(String::from)
}

/// Every match of `rule` in `input` that does not overlap any span in `taken` (sorted,
/// non-overlapping), in order of `start`.
fn find_rule(
    input: &[u8],
    rule: &Rule,
    rule_idx: usize,
    taken: &[(usize, usize, usize)],
) -> Vec<(usize, usize, usize)> {
    let n = rule.needle.len();
    if n == 0 || n > input.len() {
        return Vec::new();
    }
    let first = rule.needle[0];
    let (first_lo, first_hi) = (first.to_ascii_lowercase(), first.to_ascii_uppercase());
    let mut added = Vec::new();
    let mut gap_start = 0usize;
    let sentinel = (input.len(), input.len(), 0);
    for &(t_start, t_end, _) in taken.iter().chain(std::iter::once(&sentinel)) {
        let gap_end = t_start;
        let mut pos = gap_start;
        while pos + n <= gap_end {
            let search = &input[pos..=gap_end - n];
            let offset = if rule.case_insensitive {
                search.iter().position(|&b| b == first_lo || b == first_hi)
            } else {
                search.iter().position(|&b| b == first)
            };
            let Some(off) = offset else {
                break;
            };
            let start = pos + off;
            let end = start + n;
            let matched = if rule.case_insensitive {
                input[start..end].eq_ignore_ascii_case(&rule.needle)
            } else {
                &input[start..end] == rule.needle.as_slice()
            };
            if matched && boundary_ok(input, start, end, rule.boundary) {
                added.push((start, end, rule_idx));
                pos = end;
            } else {
                pos = start + 1;
            }
        }
        gap_start = t_end;
    }
    added
}

/// Merges two sorted, non-overlapping span lists into one sorted by `start`.
fn merge_spans(
    a: Vec<(usize, usize, usize)>,
    b: Vec<(usize, usize, usize)>,
) -> Vec<(usize, usize, usize)> {
    if a.is_empty() {
        return b;
    }
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut ia, mut ib) = (0, 0);
    while ia < a.len() && ib < b.len() {
        if a[ia].0 <= b[ib].0 {
            out.push(a[ia]);
            ia += 1;
        } else {
            out.push(b[ib]);
            ib += 1;
        }
    }
    out.extend_from_slice(&a[ia..]);
    out.extend_from_slice(&b[ib..]);
    out
}

fn boundary_ok(input: &[u8], start: usize, end: usize, boundary: Boundary) -> bool {
    match boundary {
        Boundary::Any => true,
        Boundary::PathStart => {
            // A log's stray byte past ASCII, unlike a name's letter, may stand before a path.
            let within = start > 0 && {
                let b = input[start - 1];
                b.is_ascii() && is_path_name_byte(b)
            };
            !within && ends_part(input, end)
        }
        Boundary::PathComponent { windows } => {
            start > 0 && is_sep(input[start - 1], windows) && ends_part(input, end)
        }
        Boundary::Words => {
            // A byte past ASCII is a part of a letter.
            let letter = |b: &u8| b.is_ascii_alphanumeric() || !b.is_ascii();
            let before = start.checked_sub(1).and_then(|at| input.get(at));
            !before.is_some_and(letter) && !input.get(end).is_some_and(letter)
        }
        Boundary::Quoted => {
            let before = start.checked_sub(1).map(|at| input[at]);
            before.is_some_and(|b| b"\"'`(<[{=".contains(&b))
                && input.get(end).is_none_or(|b| b"\"'`)>]}, \r\n".contains(b))
        }
    }
}

/// Whether a path's part ends at `end`: no byte of a name follows, but for a dot that ends a
/// sentence.
fn ends_part(input: &[u8], end: usize) -> bool {
    match input.get(end) {
        Some(b'.') => input.get(end + 1).is_none_or(|&b| !is_path_name_byte(b)),
        Some(&b) => !is_path_name_byte(b),
        None => true,
    }
}

fn is_path_name_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.') || !b.is_ascii()
}

fn is_sep(b: u8, windows: bool) -> bool {
    b == b'/' || (windows && b == b'\\')
}

fn boundary_rank(b: Boundary) -> u8 {
    match b {
        Boundary::PathStart => 0,
        Boundary::Any => 1,
        Boundary::PathComponent { .. } => 2,
        Boundary::Words | Boundary::Quoted => 3,
    }
}

fn same_rule(a: &Rule, b: &Rule) -> bool {
    a.case_insensitive == b.case_insensitive
        && a.boundary == b.boundary
        && if a.case_insensitive {
            a.needle.eq_ignore_ascii_case(&b.needle)
        } else {
            a.needle == b.needle
        }
}

fn starts_with_drive(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':'
}

fn is_drive_root(s: &str) -> bool {
    s.len() == 2 && starts_with_drive(s)
}

fn is_bare_windows_home(trimmed: &str) -> bool {
    trimmed.is_empty()
        || is_drive_root(trimmed)
        || trimmed
            .strip_prefix(r"\\?\")
            .is_some_and(|rest| rest.is_empty() || is_drive_root(rest))
}

/// The last path component of `path`, or `None` for an empty path, `/` or a bare drive root.
fn last_component(path: &str, windows: bool) -> Option<&str> {
    let trimmed = if windows {
        path.trim_end_matches(['/', '\\'])
    } else {
        path.trim_end_matches('/')
    };
    if trimmed.is_empty() {
        return None;
    }
    let last = if windows {
        trimmed.rsplit(['/', '\\']).next()
    } else {
        trimmed.rsplit('/').next()
    }?;
    if last.is_empty() || last == "." || last == ".." || (windows && is_drive_root(last)) {
        return None;
    }
    Some(last)
}

/// The link name of a disk path under `/dev/disk/by-id/`, or `None` for loop devices and other
/// paths.
fn by_id_link_name(path: &Path) -> Option<&str> {
    let rest = path.to_str()?.strip_prefix("/dev/disk/by-id/")?;
    let rest = rest.trim_end_matches('/');
    (!rest.is_empty() && !rest.contains('/')).then_some(rest)
}

/// Whether an environment variable's name marks a secret whose value should be hidden.
fn is_secret_env(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    upper.contains("TOKEN") || upper.contains("PASSWORD") || upper.contains("SECRET")
}

#[cfg(unix)]
fn env_user() -> Option<String> {
    std::env::var("USER")
        .ok()
        .filter(|s| !s.is_empty())
        .or_else(|| std::env::var("LOGNAME").ok().filter(|s| !s.is_empty()))
}

#[cfg(windows)]
fn env_user() -> Option<String> {
    std::env::var("USERNAME").ok().filter(|s| !s.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scrub_str(p: &Private, s: &str) -> String {
        String::from_utf8(p.scrub(s.as_bytes()).into_owned()).unwrap()
    }

    /// Home is replaced at every path boundary (separator, quote, colon, end of input), and not
    /// where a longer name continues it (`/home/alice`, `/home/al-old`, `/home/al_2`,
    /// `/home/al.bak`). Empty, `/` and bare drive roots are never replaced.
    #[test]
    fn home_matches_only_at_path_boundaries_and_skips_bare_roots() {
        let p = Private::from_sources(Sources {
            homes: vec!["/home/al".into(), "/var/home/al".into()],
            ..Sources::default()
        });
        assert_eq!(scrub_str(&p, "/home/al/x"), "~/x");
        assert_eq!(scrub_str(&p, "/home/al\""), "~\"");
        assert_eq!(scrub_str(&p, "/home/al"), "~");
        assert_eq!(scrub_str(&p, "/home/al:"), "~:");
        assert_eq!(scrub_str(&p, "/var/home/al/vms"), "~/vms");
        assert_eq!(scrub_str(&p, "/home/alice"), "/home/alice");
        assert_eq!(scrub_str(&p, "/home/alice/x"), "/home/alice/x");
        assert_eq!(scrub_str(&p, "/home/al-old"), "/home/al-old");
        assert_eq!(scrub_str(&p, "/home/al_2/x"), "/home/al_2/x");
        assert_eq!(scrub_str(&p, "/home/al.bak"), "/home/al.bak");
        assert_eq!(scrub_str(&p, "no space in /home/al."), "no space in ~.");
        // Not at a path's start, the home stays a path, and its last part is the user's name.
        assert_eq!(
            scrub_str(&p, "/mnt/home/al/x -L/home/al/lib"),
            "/mnt/home/<user>/x -L/home/<user>/lib"
        );

        let bare_unix = Private::from_sources(Sources {
            homes: vec!["".into(), "/".into(), "///".into()],
            ..Sources::default()
        });
        assert_eq!(scrub_str(&bare_unix, "/usr/bin/qemu"), "/usr/bin/qemu");

        let bare_win = Private::from_sources(Sources {
            windows: true,
            homes: vec![
                "".into(),
                "\\".into(),
                "/".into(),
                "C:".into(),
                r"C:\".into(),
                "C:/".into(),
                r"\\?\C:\".into(),
            ],
            ..Sources::default()
        });
        assert_eq!(
            scrub_str(&bare_win, r"C:\Windows\System32"),
            r"C:\Windows\System32"
        );
    }

    /// A user name is replaced only as a whole path component, never bare or
    /// inside another component, and `root` is never replaced.
    #[test]
    fn user_name_matches_only_as_a_whole_path_component() {
        let p = Private::from_sources(Sources {
            homes: vec!["/home/amd".into()],
            env_user: Some("alice".into()),
            ..Sources::default()
        });
        assert_eq!(
            scrub_str(&p, "/run/media/alice/disk"),
            "/run/media/<user>/disk"
        );
        assert_eq!(
            scrub_str(&p, "/run/media/alice/alice/disk"),
            "/run/media/<user>/<user>/disk"
        );
        assert_eq!(
            scrub_str(&p, "AMD Ryzen amd64 /dev/amdgpu /mnt/amd/vol /mnt/alice"),
            "AMD Ryzen amd64 /dev/amdgpu /mnt/<user>/vol /mnt/<user>"
        );
        assert_eq!(
            scrub_str(&p, "/home/amd/vms and /run/media/alice-2/disk"),
            "~/vms and /run/media/alice-2/disk"
        );

        let root = Private::from_sources(Sources {
            homes: vec!["/root".into()],
            env_user: Some("root".into()),
            ..Sources::default()
        });
        assert_eq!(
            scrub_str(&root, "/var/root/files and /root/vms"),
            "/var/root/files and ~/vms"
        );
    }

    /// On Windows, home matches with `\`, `/` and `\\`, ASCII case-insensitively, at path
    /// boundaries, and user name matches between `\` or `/` separators case-insensitively.
    #[test]
    fn windows_home_matches_all_three_spellings_case_insensitively() {
        let p = Private::from_sources(Sources {
            windows: true,
            homes: vec![r"C:\Users\Alice".into(), r"\\?\C:\Users\Alice".into()],
            env_user: Some("Alice".into()),
            ..Sources::default()
        });
        assert_eq!(scrub_str(&p, r"C:\Users\Alice\vms"), r"~\vms");
        assert_eq!(scrub_str(&p, r"c:\users\alice\vms"), r"~\vms");
        assert_eq!(scrub_str(&p, "c:/Users/ALICE/vms"), "~/vms");
        assert_eq!(
            scrub_str(&p, r#"path = "C:\\Users\\Alice\\disk.qcow2""#),
            r#"path = "~\\disk.qcow2""#
        );
        assert_eq!(
            scrub_str(&p, r#"path = "c:\\users\\alice""#),
            r#"path = "~""#
        );
        assert_eq!(scrub_str(&p, r"\\?\C:\Users\Alice\vms"), r"~\vms");
        assert_eq!(
            scrub_str(&p, r"C:\Users\Alice2\vms and C:\Users\Alice-old\vms"),
            r"C:\Users\Alice2\vms and C:\Users\Alice-old\vms"
        );
        assert_eq!(
            scrub_str(&p, r"D:\backup\alice\disk and D:\\backup\\ALICE\\disk"),
            r"D:\backup\<user>\disk and D:\\backup\\<user>\\disk"
        );
    }

    /// The VM's MAC and OpenCore UUID and ROM match ASCII case-insensitively; OpenCore serial,
    /// MLB and USB serial match as given.
    #[test]
    fn mac_usb_and_opencore_identity_are_replaced() {
        let p = Private::from_sources(Sources {
            mac: Some("52:54:00:ab:cd:ef".into()),
            wireless: vec!["52:54:00:ab:cd:f1".into(), "02:00:00:ab:cd:01".into()],
            serials: vec!["00008110-001234567890001E".into()],
            identity: vec![
                ("C02D40VEPN5T".into(), "<serial>"),
                ("C02029100GU0000JA".into(), "<mlb>"),
                ("4A2B8C1D-0E3F-4A5B-8C6D-7E8F9A0B1C2D".into(), "<uuid>"),
                ("525400AB12CD".into(), "<rom>"),
            ],
            ..Sources::default()
        });
        assert_eq!(
            scrub_str(&p, "mac=52:54:00:AB:CD:EF and 52:54:00:Ab:cd:ef"),
            "mac=<mac> and <mac>"
        );
        assert_eq!(
            scrub_str(&p, "address=52:54:00:ab:cd:f1, then 02:00:00:AB:CD:01"),
            "address=<mac>, then <mac>"
        );
        assert_eq!(
            scrub_str(&p, "usb-hold/00008110-001234567890001E"),
            "usb-hold/<serial>"
        );
        assert_eq!(
            scrub_str(
                &p,
                "iMac20,1 C02D40VEPN5T C02029100GU0000JA \
                 4a2b8c1d-0e3f-4a5b-8c6d-7e8f9a0b1c2d 525400ab12cd"
            ),
            "iMac20,1 <serial> <mlb> <uuid> <rom>"
        );
    }

    /// The library's lines of what stands reach a report whole.
    #[test]
    fn a_report_keeps_the_lines_of_what_stands() {
        let p = Private::from_sources(Sources::default());
        for line in [
            "2026-01-02T03:04:05.678901Z reims-vgpu INFO reims_vgpu::graphics: a wait is open for \
             2.0 s so far: context 20's create of compute pipeline 0x140000000011 (kernel blur) \
             waits for its reply: its functions are translated",
            "2026-01-02T03:04:05.678901Z reims-vgpu INFO reims_vgpu::graphics: still open after \
             61.0 s: context 20's create of compute pipeline 0x140000000011 (kernel blur) waits \
             for its reply: its functions are translated",
            "2026-01-02T03:04:05.678901Z reims-vgpu INFO reims_vgpu::graphics: context 20 \
             completed no command buffer for 2.0 s while others' completed: the oldest of its own \
             the GPU may run is 0x140000000011 on queue 0x140000000001, committed 2.1 s ago. Its \
             work runs long, or never ends",
        ] {
            assert_eq!(String::from_utf8_lossy(&p.scrub_log(line.as_bytes())), line);
        }
    }

    /// A USB device's short serial, which every device of its model may have, stays, and with it
    /// every number of the log that holds it.
    #[test]
    fn a_short_usb_serial_leaves_the_logs_numbers_alone() {
        let p = Private::from_sources(Sources {
            serials: vec!["1".into(), "".into(), "00008110-001234567890001E".into()],
            ..Sources::default()
        });
        assert_eq!(
            scrub_str(&p, "cpus = 12, 1024x768, usb 00008110-001234567890001E"),
            "cpus = 12, 1024x768, usb <serial>"
        );
    }

    /// An image's identity is replaced value by value, so one it lacks spares no other.
    #[test]
    fn an_identity_without_a_rom_is_still_replaced() {
        let plist = crate::opencore::tests::plist("").replace("<data>UlQAAQID</data>", "<data/>");
        let config = crate::opencore::Config::parse(plist.as_bytes()).unwrap();
        assert!(config.identity().is_err());
        assert_eq!(
            identity(&config),
            [
                ("C02D40VEPN5T".to_string(), "<serial>"),
                ("C02029100GU0000JA".into(), "<mlb>"),
                ("4A2B8C1D-0E3F-4A5B-8C6D-7E8F9A0B1C2D".into(), "<uuid>"),
            ]
        );
    }

    /// An arm64 VM's serial number goes from its settings and from QEMU's command line, its own
    /// and the one its extra arguments give.
    #[test]
    fn an_arm64_vms_serial_number_is_replaced() {
        let config = "name = \"t\"\nprofile = \"vmapple-arm64\"\ncpus = 2\nmemory_mib = 4096\n\
                      disk = \"disk.img\"\n\
                      extra_args = [\"-global\", \"vmapple-cfg.serial=MINE12345\"]\n\
                      [vmapple]\naux = \"aux.img\"\necid = \"0x1\"\nserial = \"REIMS4K7PXW2M9Q\"\n";
        let vm = Vm {
            dir: "/vms/t".into(),
            config: toml::from_str(config).unwrap(),
        };
        assert_eq!(
            scrub_str(
                &Private::for_vm(&vm, &crate::logs::wireless::Host::at("/nowhere".as_ref())),
                "serial = \"REIMS4K7PXW2M9Q\" -global vmapple-cfg.serial=MINE12345"
            ),
            "serial = \"<serial>\" -global vmapple-cfg.serial=<serial>"
        );
    }

    /// An arm64 VM's ECID goes in QEMU's hex and in the decimal vm.toml may hold; a small one,
    /// which would match any number, stays.
    #[test]
    fn an_arm64_vms_ecid_is_replaced() {
        let with = |ecid| {
            Private::from_sources(Sources {
                ecid: Some(ecid),
                ..Sources::default()
            })
        };
        assert_eq!(
            scrub_str(
                &with(0x0e35_f01e_dc0c_5536),
                "vmapple,uuid=0x0e35f01edc0c5536 ecid = \"0xE35F01EDC0C5536\" \
                 ecid = 1023988505628136758"
            ),
            "vmapple,uuid=0x<ecid> ecid = \"0x<ecid>\" ecid = <ecid>"
        );
        assert_eq!(
            scrub_str(&with(1), "ecid = 1, cpus = 12"),
            "ecid = 1, cpus = 12"
        );
    }

    /// A line that sets a secret variable loses its value though the settings do not hold it, as
    /// a one-off `--env`'s, or the script quotes it; other lines that name one stay.
    #[test]
    fn a_line_that_sets_a_secret_loses_its_value() {
        let inv = crate::qemu::Invocation {
            program: "/q/qemu".into(),
            args: vec!["-S".into()],
            env: vec![
                ("GITHUB_TOKEN".into(), "ghp_once".into()),
                ("X_PASSWORD".into(), r"hunter^2\2".into()),
                ("MESA_VK_DEVICE_SELECT".into(), "10de:2204".into()),
            ],
            unset: Vec::new(),
            dirs: Vec::new(),
        };
        let p = Private::from_sources(Sources {
            extra_env: vec![("Y_SECRET".into(), "second\nline".into())],
            ..Sources::default()
        });
        assert_eq!(
            scrub_str(&p, &inv.shell_script("c")),
            "#!/bin/sh\n# c\nexport GITHUB_TOKEN=<hidden>\nexport X_PASSWORD=<hidden>\n\
             export MESA_VK_DEVICE_SELECT=10de:2204\nexec /q/qemu \\\n  -S\n"
        );
        assert_eq!(
            scrub_str(&p, "export Y_SECRET='second\nline'\nnext\n"),
            "export Y_SECRET=<hidden>\nnext\n"
        );
        assert_eq!(
            scrub_str(&p, "X_PASSWORD = \"a\\\"b\"\r\n\"A_TOKEN\"='c'\r\ncpus = 2"),
            "X_PASSWORD = <hidden>\r\n\"A_TOKEN\"=<hidden>\r\ncpus = 2"
        );
        // A value the settings hold may start another's, whose rest goes too.
        let p = Private::from_sources(Sources {
            extra_env: vec![("API_TOKEN".into(), "testtest".into())],
            ..Sources::default()
        });
        assert_eq!(
            scrub_str(&p, "export GITHUB_TOKEN=testtest_live_99\n"),
            "export GITHUB_TOKEN=<hidden>\n"
        );
        for kept in [
            "the token = \"x\"",
            "tokens=5",
            "export A=1",
            "no token here",
        ] {
            assert_eq!(scrub_str(&p, kept), kept);
        }
    }

    /// A user named as a system directory is leaves system paths alone.
    #[test]
    fn a_user_named_dev_leaves_device_paths_alone() {
        let p = Private::from_sources(Sources {
            homes: vec!["/home/dev".into()],
            env_user: Some("dev".into()),
            ..Sources::default()
        });
        assert_eq!(
            scrub_str(&p, "/dev/dri/renderD128 /home/dev/vms"),
            "/dev/dri/renderD128 ~/vms"
        );
    }

    /// `%TEMP%`'s short form of the user's directory is a name of the user's too.
    #[test]
    fn windows_short_user_name_is_replaced() {
        let temp = r"C:\Users\JOHNSM~1\AppData\Local\Temp";
        assert_eq!(short_user(temp).as_deref(), Some("JOHNSM~1"));
        assert_eq!(short_user(r"D:\Temp"), None);
        let p = Private::from_sources(Sources {
            windows: true,
            other_users: vec!["JOHNSM~1".into()],
            ..Sources::default()
        });
        assert_eq!(scrub_str(&p, temp), r"C:\Users\<user>\AppData\Local\Temp");
    }

    /// Disks under `/dev/disk/by-id/` get numbered stand-ins from 1 so two disks stay apart,
    /// longer link names match before shorter prefixes, and loop devices or `/dev/sdX` stay.
    #[test]
    fn two_by_id_disks_stay_apart_and_other_paths_stay() {
        let p = Private::from_sources(Sources {
            host_disks: vec![
                PathBuf::from("/dev/disk/by-id/nvme-Samsung_980_S123"),
                PathBuf::from("/dev/loop7"),
                PathBuf::from("/dev/disk/by-id/nvme-Samsung_980_S123_1"),
            ],
            ..Sources::default()
        });
        assert_eq!(
            scrub_str(
                &p,
                "/dev/disk/by-id/nvme-Samsung_980_S123 \
                 /dev/disk/by-id/nvme-Samsung_980_S123_1 \
                 /dev/loop7"
            ),
            "/dev/disk/by-id/<disk 1> /dev/disk/by-id/<disk 2> /dev/loop7"
        );
    }

    /// Secret `extra_env` values (name containing TOKEN, PASSWORD or SECRET in any case, length
    /// at least 8) are hidden, while short values and ordinary variables such as
    /// `MESA_VK_DEVICE_SELECT` stay.
    #[test]
    fn secret_env_values_are_hidden_and_ordinary_ones_stay() {
        let p = Private::from_sources(Sources {
            extra_env: vec![
                ("GITHUB_TOKEN".into(), "ghp_secret12345".into()),
                ("my_Password".into(), "p@ssw0rd".into()),
                ("app_secret".into(), "abc".into()),
                ("MESA_VK_DEVICE_SELECT".into(), "10de:2204".into()),
            ],
            ..Sources::default()
        });
        assert_eq!(
            scrub_str(
                &p,
                "GITHUB_TOKEN=ghp_secret12345 my_Password=p@ssw0rd \
                 app_secret=abc MESA_VK_DEVICE_SELECT=10de:2204"
            ),
            "GITHUB_TOKEN=<hidden> my_Password=<hidden> \
             app_secret=abc MESA_VK_DEVICE_SELECT=10de:2204"
        );
    }

    /// Invalid UTF-8 bytes pass through unchanged beside replaced values, and a longer value
    /// wins even when a shorter value overlaps its start.
    #[test]
    fn invalid_utf8_bytes_pass_through_unchanged() {
        let p = Private::from_sources(Sources {
            homes: vec!["/home/alice".into()],
            extra_env: vec![
                ("SHORT_TOKEN".into(), "xx12".into()),
                ("LONG_TOKEN".into(), "12345678".into()),
            ],
            ..Sources::default()
        });
        let mut raw = Vec::new();
        raw.extend_from_slice(b"\xff\xfe/home/alice/log ");
        raw.extend_from_slice(b"xx12345678");
        raw.extend_from_slice(b"\x80\x81");
        let got = p.scrub(&raw);
        let mut want = Vec::new();
        want.extend_from_slice(b"\xff\xfe~/log ");
        want.extend_from_slice(b"xx<hidden>");
        want.extend_from_slice(b"\x80\x81");
        assert_eq!(got.as_ref(), want.as_slice());
    }
}
