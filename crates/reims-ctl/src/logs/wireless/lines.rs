//! Which log lines of reims-vgpu's own a report copies into wireless.txt, and what of each
//! ([`Lines`]): the two system services' and, in a VM's QEMU log, those of its Wi-Fi card and
//! Bluetooth adapter. `lines.txt` has the shape of each. A line of another shape is counted and not
//! copied, so that a network's name, an address or a device's name in an error's text, or in a line
//! a later version writes, stays out.

use std::collections::BTreeMap;
use std::sync::OnceLock;

/// The most lines of one shape kept: the first ones and the last.
const FIRST: usize = 2;
const LAST: usize = 6;

/// The shapes, by section.
fn shapes() -> &'static BTreeMap<&'static str, Vec<&'static str>> {
    static SHAPES: OnceLock<BTreeMap<&str, Vec<&str>>> = OnceLock::new();
    SHAPES.get_or_init(|| {
        let mut all = BTreeMap::new();
        let mut section = "";
        for line in include_str!("lines.txt").lines() {
            let named = line.strip_prefix('[').and_then(|l| l.strip_suffix(']'));
            if let Some(name) = named {
                section = name;
            } else if !line.is_empty() && !line.starts_with('#') {
                all.entry(section).or_insert_with(Vec::new).push(line);
            }
        }
        all
    })
}

/// What a report says of `line`, a line of `section`: the shape it has, and its text without what
/// the shape leaves out. None for a line of no known shape.
fn known(section: &str, line: &str) -> Option<(&'static str, String)> {
    let shapes = shapes().get(section)?;
    shapes
        .iter()
        .find_map(|shape| Some((*shape, fill(shape, line)?)))
}

/// Whether one of the shapes has `name`, a word, as one of its own: a log with a stand-in for that
/// would say little, and such a name tells of no one.
pub(in crate::logs) fn has_word(name: &str) -> bool {
    let words = |shape: &&str| {
        let letter = |c: char| c.is_alphanumeric() || c == '-';
        shape
            .split(|c| !letter(c))
            .any(|word| word.eq_ignore_ascii_case(name))
    };
    shapes().values().flatten().any(words)
}

/// `line` as `section` has it, where it has it.
pub(super) fn copied(section: &str, line: &str) -> Option<String> {
    known(section, line).map(|(_, said)| said)
}

/// `line` where it is of `shape`, but for what the shape leaves out.
fn fill(shape: &str, line: &str) -> Option<String> {
    let Some((before, rest)) = shape.split_once('{') else {
        return (shape == line).then(|| line.to_owned());
    };
    let (name, after) = rest.split_once('}')?;
    let line = line.strip_prefix(before)?;
    // As long as they go, as no digit follows one in a shape.
    let run = |is: fn(char) -> bool, most: usize| {
        let end = line.find(|c| !is(c)).unwrap_or(line.len());
        let (value, rest) = line.split_at(end);
        let filled = (1..=most).contains(&end).then(|| fill(after, rest))??;
        Some(format!("{before}{value}{filled}"))
    };
    let whole = |said: String| Some(format!("{before}{said}"));
    match name {
        "n" => run(|c| c.is_ascii_digit(), 20),
        "hex" => run(|c| c.is_ascii_digit() || matches!(c, 'a'..='f'), 8),
        "driver" => run(
            |c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_',
            40,
        ),
        "bus" => [
            "org.freedesktop.DBus.Error.",
            "org.freedesktop.NetworkManager.",
        ]
        .iter()
        .any(|start| line.starts_with(start))
        .then(|| run(|c| c.is_ascii_alphanumeric() || c == '.', 100))?,
        "error" => whole(os_error(line).unwrap_or_else(|| "(its text is not shown)".into())),
        "hidden" => whole("(not shown)".into()),
        "asks" => whole(list(line, &["{asked} x{n}", "{asked} x{n} ({n} bytes)"])),
        "lefts" => whole(list(line, &["{left} ({n})"])),
        "rates" => whole(list(line, &["{n} by {rate}"])),
        section => {
            let filled = (shapes().get(section)?.iter())
                .find_map(|one| fill(&format!("{one}{after}"), line))?;
            whole(filled)
        }
    }
}

/// The error of the system's that `text` ends with, `… (os error 95)`, in this system's words.
fn os_error(text: &str) -> Option<String> {
    let number = text.strip_suffix(')')?.rsplit_once("(os error ")?.1;
    let number: i32 = number.parse().ok().filter(|n| (1..4096).contains(n))?;
    Some(std::io::Error::from_raw_os_error(number).to_string())
}

/// The items of `line`'s list that are of one of `shapes`, and how many are not.
fn list(line: &str, shapes: &[&str]) -> String {
    let mut others = 0;
    let mut said: Vec<String> = Vec::new();
    for item in line.split(", ") {
        match shapes.iter().find_map(|shape| fill(shape, item)) {
            Some(item) => said.push(item),
            None => others += 1,
        }
    }
    if others > 0 {
        said.push(format!("{others} more (not shown)"));
    }
    said.join(", ")
}

/// The lines of one log that are to be copied, in their order: of those of one shape the first and
/// the last, as a signal's strength is written all day.
pub(super) struct Lines {
    section: &'static str,
    said: Vec<(&'static str, String)>,
    /// How many there were of each shape.
    seen: BTreeMap<&'static str, usize>,
    /// How many were of none.
    others: usize,
}

impl Lines {
    /// None yet, of `section`.
    pub(super) fn of(section: &'static str) -> Lines {
        Lines {
            section,
            said: Vec::new(),
            seen: BTreeMap::new(),
            others: 0,
        }
    }

    /// Takes `line`, written at `at`.
    pub(super) fn take(&mut self, at: Option<String>, line: &str) {
        match known(self.section, line) {
            Some(known) => self.keep(at, known),
            None => self.others += 1,
        }
    }

    /// Takes `line` where it is of another section, `section`, and drops it else.
    pub(super) fn take_known(&mut self, at: Option<String>, section: &str, line: &str) {
        if let Some(known) = known(section, line) {
            self.keep(at, known);
        }
    }

    fn keep(&mut self, at: Option<String>, (shape, said): (&'static str, String)) {
        let seen = self.seen.entry(shape).or_default();
        *seen += 1;
        if *seen > FIRST + LAST {
            let of_shape = self
                .said
                .iter()
                .enumerate()
                .filter(|(_, (s, _))| *s == shape);
            let oldest = of_shape.map(|(at, _)| at).nth(FIRST);
            oldest.map(|at| self.said.remove(at));
        }
        let at = at.unwrap_or_else(|| "at no known time".into());
        self.said.push((shape, format!("{at}  {said}")));
    }

    /// Them all, a line each, and how many were left out; `none` where there was no line at all.
    pub(super) fn text(&self, none: &str) -> String {
        let mut s: String = self.said.iter().map(|(_, l)| format!("{l}\n")).collect();
        let kept = self.said.len();
        let more = self.seen.values().sum::<usize>() - kept;
        if more > 0 {
            s.push_str(&format!("({more} more like these, between them)\n"));
        }
        if self.others > 0 {
            s.push_str(&format!(
                "({} other lines, not copied as this reims-ctl doesn't know them)\n",
                self.others
            ));
        }
        if s.is_empty() {
            return format!("{none}\n");
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A line is copied whole where its shape says all of it, and without the text of an error,
    /// which can quote a name.
    #[test]
    fn a_line_is_copied_by_its_shape() {
        fn says(section: &str, line: &str, said: Option<&str>) {
            assert_eq!(copied(section, line).as_deref(), said);
        }
        for whole in [
            "the Wi-Fi card is shared with a VM's direct link, on channel 44",
            "the Wi-Fi card was tried: Silent",
            "left out: 0 refused, 1 past the share, 2 longer than the kernel takes, 3 not sent, 4 \
             to nodes the card won't know, 5 to nodes that aren't there, 6 too long to hear",
            "no radio for a VM's direct link: the Wi-Fi card is being tried",
            "no radio for a VM's direct link: the host uses the Wi-Fi card itself, and its driver \
             iwlmld wasn't shown to stand both",
            "no radio for a VM's direct link: a Wi-Fi card with the driver mt7921e may stop for good \
             with it",
            "the host's own connection, beside a VM's direct link: lost, reason 4 from this computer",
            "the direct link goes to channel 157, where its node is in 15 of 16 slots, from channel \
             6, where it is in 1",
            "data heard for the VM: 900 frames, 12 sent again, 880 by older rate 54",
            "data heard for the VM: 900 frames, 12 sent again, 880 by 802.11ac MCS 7 x2 at 80 \
             MHz, 20 by older rate 6",
            "sent: 900 frames for one node, 899 acknowledged, 3 sent again, 390 Mbit/s and 92 us \
             each, 880 by 802.11n MCS 15 at 40 MHz, 20 by older rate 54",
            "data heard for the VM: 900 frames, 12 sent again",
            "unread frames for the VM: 1 with another header, 2 short, 3 with broken elements, 4 \
             long, 5 with another protocol",
            "what nodes near said of themselves: 40 frames, 0 sent again, 39 by older rate 6, 1 by \
             older rate 24",
        ] {
            says("airdrop", whole, Some(whole));
        }
        let again = "the host's Wi-Fi card is Anna's again";
        says("airdrop", again, None);
        says("airdrop", "the Wi-Fi card was tried: Anna", None);
        let named =
            "the host's own connection, beside a VM's direct link: lost, reason 4 from Anna";
        says("airdrop", named, None);
        says(
            "airdrop",
            "the Wi-Fi card doesn't take the direct link: Anna's phone",
            Some("the Wi-Fi card doesn't take the direct link: (its text is not shown)"),
        );
        says(
            "airdrop",
            "what nodes near said of themselves: 3 frames, 0 sent again, 2 by older rate 6, 1 by \
             Anna's phone",
            Some(
                "what nodes near said of themselves: 3 frames, 0 sent again, 2 by older rate 6, 1 \
                 more (not shown)",
            ),
        );
        let refused = std::io::Error::from_raw_os_error(1);
        says(
            "airdrop",
            "the Wi-Fi card doesn't take the direct link: Anna's phone (os error 1)",
            Some(&format!(
                "the Wi-Fi card doesn't take the direct link: {refused}"
            )),
        );
        says(
            "qemu",
            "station: a new connection was not taken: \
             org.freedesktop.NetworkManager.PermissionDenied",
            Some(
                "station: a new connection was not taken: \
                 org.freedesktop.NetworkManager.PermissionDenied",
            ),
        );
        says(
            "qemu",
            "station: a new connection was not taken: cafe",
            None,
        );
        let named = "org.freedesktop.NetworkManager.Failed: cafe";
        says(
            "qemu",
            &format!("station: a new connection was not taken: {named}"),
            None,
        );
        says(
            "qemu",
            "wireless: bluetooth command 0xfc01 is not known: sent 0a 0b 0c 0d 0e 0f",
            Some("wireless: bluetooth command 0xfc01 is not known: sent (not shown)"),
        );
        says(
            "qemu",
            "wireless: bluetooth sharing: linked x2, linked by a look x1, Anna's phone x3, \
             ACL data to the arbiter x7 (99 bytes)",
            Some(
                "wireless: bluetooth sharing: linked x2, linked by a look x1, ACL data to the \
                 arbiter x7 (99 bytes), 1 more (not shown)",
            ),
        );
        says(
            "qemu",
            "awdl: left out in all: frames the radio lost (3), cafe (1)",
            Some("awdl: left out in all: frames the radio lost (3), 1 more (not shown)"),
        );
        says(
            "qemu",
            "station: the signal of the host's Wi-Fi link is -52 dBm",
            { Some("station: the signal of the host's Wi-Fi link is -52 dBm") },
        );
        for (line, named) in [
            (
                "station: Windows says that a connection failed, reason 0x38001",
                "station: Windows says that a connection to cafe failed, reason 0x38001",
            ),
            (
                "station: Windows took 23012 ms for the end of a connection: error 0",
                "station: Windows took 23012 ms for cafe: error 0",
            ),
            (
                "station: Windows did not answer for the signal: error 87",
                "station: Windows did not answer for cafe: error 87",
            ),
        ] {
            says("qemu", line, Some(line));
            says("qemu", named, None);
        }
        for kind in shapes()["kind"].iter().filter(|k| !k.contains('{')) {
            let line = format!("bt arbiter: {kind} (first; later ones counted)");
            says("bluetooth", &line, Some(&line));
            let count = format!("{kind}: 12");
            says("bluetooth", &count, Some(&count));
        }
        says("bluetooth", "Anna's phone: 12", None);
        let ended = "the guest's connect failed, status 0x04, while the host searched";
        for whole in [format!("bt arbiter: {ended}"), format!("{ended}: 3")] {
            says("bluetooth", &whole, Some(&whole));
        }
        let anna = "bt arbiter: the guest's connect failed, status 0x04, while Anna searched";
        says("bluetooth", anna, None);
    }

    /// Of many lines of one shape the first two and the last six are kept, and those of no known
    /// shape are counted.
    #[test]
    fn many_lines_of_one_shape_are_a_few() {
        let mut lines = Lines::of("qemu");
        for n in 1..=20 {
            let at = Some(format!("{n:02}"));
            let signal = format!("station: the signal of the host's Wi-Fi link is -{n} dBm");
            lines.take(at, &signal);
        }
        lines.take(None, "station: the guest joined a network");
        lines.take(None, "station: the guest joined cafe");
        let text = lines.text("none");
        let said: Vec<&str> = text.lines().collect();
        assert_eq!(said.len(), 8 + 1 + 2, "{text}");
        assert!(said[1].starts_with("02") && said[2].starts_with("15"));
        assert_eq!(
            said[8..],
            [
                "at no known time  station: the guest joined a network",
                "(12 more like these, between them)",
                "(1 other lines, not copied as this reims-ctl doesn't know them)",
            ]
        );
        assert_eq!(Lines::of("qemu").text("none"), "none\n");
    }

    /// `text` of a Rust file without its own tests, and each of its long strings on one line.
    fn code(path: &std::path::Path) -> String {
        let text = std::fs::read_to_string(path).unwrap();
        let text = text.split("#[cfg(test)]\nmod tests").next().unwrap();
        let mut out = String::new();
        let mut lines = text.lines();
        while let Some(line) = lines.next() {
            let mut line = line.to_owned();
            while line.ends_with('\\') {
                line.pop();
                line.push_str(lines.next().unwrap_or_default().trim_start());
            }
            out.push_str(&line);
            out.push('\n');
        }
        out
    }

    /// The first string of `text`, from its opening quote's place on, as the program has it.
    fn string(text: &str) -> Option<String> {
        let mut chars = text.split_once('"')?.1.chars();
        let mut said = String::new();
        loop {
            match chars.next()? {
                '"' => return Some(said),
                '\\' => said.push(chars.next()?),
                c => said.push(c),
            }
        }
    }

    /// Whether a line that starts with `said`, up to what the program fills in, is of a shape of
    /// `section`.
    fn has(section: &str, said: &str) -> bool {
        let start = |text: &str| text.split('{').next().unwrap_or_default().to_owned();
        let said = start(said);
        shapes()[section].iter().any(|shape| {
            let shape = start(shape);
            shape.starts_with(&said) || said.starts_with(&shape) && !shape.is_empty()
        })
    }

    /// Every line the crates log is of a shape here: a new one that is not would be counted in a
    /// report, and never read.
    #[test]
    fn the_shapes_are_those_the_crates_write() {
        let crates = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let mut checked = 0;
        for (section, files) in [
            (
                "bluetooth",
                &[
                    "reims-vgpu-bt-arbiter/src/bin/reims-vgpu-bt-arbiter.rs",
                    "reims-vgpu-bt-arbiter/src/connects.rs",
                    "reims-vgpu-bt-arbiter/src/counts.rs",
                    "reims-vgpu-bt-arbiter/src/mend.rs",
                    "reims-vgpu-bt-arbiter/src/service.rs",
                ][..],
            ),
            (
                "airdrop",
                &[
                    "reims-vgpu-awdl-radio/src/bin/reims-vgpu-awdl-radio.rs",
                    "reims-vgpu-awdl-radio/src/kernel.rs",
                    "reims-vgpu-awdl-radio/src/radio.rs",
                    "reims-vgpu-awdl-radio/src/serve.rs",
                    "reims-vgpu-awdl-radio/src/trial.rs",
                ],
            ),
            (
                "qemu",
                &[
                    "reims-vgpu-wireless/src/awdl.rs",
                    "reims-vgpu-wireless/src/bluetooth/device.rs",
                    "reims-vgpu-wireless/src/requests.rs",
                    "reims-vgpu-wireless/src/station.rs",
                    "reims-vgpu-wireless/src/station/host.rs",
                    "reims-vgpu-wireless/src/station/native_wifi/follow.rs",
                    "reims-vgpu-wireless/src/station/network_manager.rs",
                    "reims-vgpu-wireless/src/station/network_manager/follow.rs",
                ],
            ),
        ] {
            for file in files {
                let text = code(&crates.join(file));
                for call in ["log::info!(", "log::warn!(", "log::error!("] {
                    for (at, _) in text.match_indices(call) {
                        let call = &text[at + call.len()..];
                        // The line comes after its target and its fields.
                        let said = match call.trim_start().starts_with("target:") {
                            true => {
                                string(call.split_once('"').unwrap().1.split_once('"').unwrap().1)
                            }
                            false => string(call),
                        };
                        let said = said.unwrap();
                        assert!(
                            said.starts_with('{') || has(section, &said),
                            "{file}: {said:?} is of no shape of [{section}]"
                        );
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 60, "{checked}");
        // What the Bluetooth service counts, by the names it has for each.
        let mut kinds = 0;
        for file in ["arbiter.rs", "arbiter", "runner.rs", "drv.rs"] {
            let path = crates.join("reims-vgpu-bt-arbiter/src").join(file);
            let files = match path.is_dir() {
                true => (std::fs::read_dir(&path).unwrap())
                    .map(|f| f.unwrap().path())
                    .filter(|f| f.is_file())
                    .collect(),
                false => vec![path],
            };
            for file in files {
                let text = code(&file);
                for at in ["&str =", "note(", "=>"] {
                    for (i, _) in text.match_indices(at) {
                        let rest = text[i + at.len()..].trim_start();
                        let Some(kind) = rest.starts_with('"').then(|| string(rest).unwrap())
                        else {
                            continue;
                        };
                        if kind.contains(' ') {
                            let listed = shapes()["kind"].contains(&kind.as_str());
                            assert!(listed, "{}: {kind:?}", file.display());
                            kinds += 1;
                        }
                    }
                }
            }
        }
        assert!(kinds > 90, "{kinds}");
        // How the guest's connects ended, and what was beside each.
        let text = code(&crates.join("reims-vgpu-bt-arbiter/src/connects.rs"));
        let said: Vec<String> = (text.match_indices("=> \""))
            .map(|(at, _)| string(&text[at..]).unwrap())
            .collect();
        let listed = [&shapes()["ending"][..], &shapes()["beside"][..]].concat();
        assert_eq!(said, listed);
    }
}
