//! The names in an OpenCore image's config.plist by which an x86-64 macOS takes a VM's USB
//! Bluetooth adapter for its Mac's own ([`crate::wireless`]), under Apple's NVRAM GUID:
//! - `bt-transport-override=0` among the boot arguments, which has bluetoothd look for its
//!   controller on USB;
//! - `bt_pcie_srs=1` before it, where the guest may use advertising sets
//!   ([`crate::bluetooth_advertising`]), which has bluetoothd advertise over Bluetooth LE through
//!   them. It also points bluetoothd away from USB, which the argument after it takes back;
//! - `bluetoothInternalControllerInfo`, 14 zero bytes, and `bluetoothExternalDongleFailed`, a
//!   zero byte, without which it takes the adapter for a dongle beside a controller of the Mac's.
//!
//! OpenCore's NVRAM > Add sets each at a boot, and its NVRAM > Delete deletes what NVRAM held
//! before, without which an older value stays.
//!
//! The image may be the user's own, with names of its own: one that is there already stays as it
//! is, either argument among them, and what is added is written down in Add beside it,
//! under [`RECORD`], so that taking it out again leaves the user's. OpenCore skips a key that
//! starts with `#`; its own Sample.plist has such a one in that dictionary. In an image with that
//! record, a `bt_pcie_srs=1` before all other arguments is taken for reims-ctl's
//! ([`with_bluetooth`]).
//!
//! The text is edited and not written anew from what it holds, so the rest of the user's file
//! stays as they wrote it. It keeps its length, which a write into a qcow2 image needs
//! ([`super::Qcow2::write`]): the added names take their room from the indentation at the file's
//! end, which a property list's reader ignores, and names taken out leave spaces there ([`fit`]).

use super::{APPLE_NVRAM, Config};
use anyhow::{Context, Result, bail, ensure};
use std::ops::Range;

/// The boot argument for USB, and the one for advertising sets, which goes before it. What is
/// before the `=` tells one from the others whatever its value.
const TRANSPORT: &str = "bt-transport-override=0";
const SETS: &str = "bt_pcie_srs=1";
const BOOT_ARGS: &str = "boot-args";
/// The variables, with their bytes as a property list has them.
const VARIABLES: [(&str, &str); 2] = [
    ("bluetoothInternalControllerInfo", "AAAAAAAAAAAAAAAAAAA="),
    ("bluetoothExternalDongleFailed", "AA=="),
];
/// The key whose text names what was added ([`Added`]).
const RECORD: &str = "#INFO (added by reims-ctl for Bluetooth)";

const ADD: [&str; 3] = ["NVRAM", "Add", APPLE_NVRAM];
const DELETE: [&str; 3] = ["NVRAM", "Delete", APPLE_NVRAM];

/// What an image is to name to macOS.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Named {
    /// No Bluetooth adapter, as the VM has none.
    Nothing,
    /// The VM's adapter.
    Adapter,
    /// The adapter, whose advertising sets macOS is to use.
    AdapterWithSets,
}

/// The config.plist `bytes` with the names of what is `named`, and without others added before;
/// None where that is what it holds. One that nothing was added to is not read for
/// [`Named::Nothing`].
pub fn with_bluetooth(bytes: &[u8], named: Named) -> Result<Option<Vec<u8>>> {
    let recorded = bytes.windows(RECORD.len()).any(|w| w == RECORD.as_bytes());
    if named == Named::Nothing && !recorded {
        return Ok(None);
    }
    let old = std::str::from_utf8(bytes).context("its config.plist is not UTF-8 text")?;
    let had = Config::parse(bytes)?.0;
    // Without what was added before, which today's names replace.
    let mut text = old.to_string();
    let mut without = had.clone();
    if let Some(mut added) = Added::of(&had) {
        // An older reims-ctl that starts the VM in between writes a record of its own, which does
        // not know this argument, and leaves it where a newer one put it: before all others.
        added.sets |= arguments(&had).split_whitespace().next() == Some(SETS);
        added.take_out(&mut text)?;
        added.undo(&mut without);
        ensure!(
            same(&parsed(&text)?, &without),
            "the config.plist without the Bluetooth adapter's names does not read as the old one"
        );
    }
    if named != Named::Nothing {
        let added = Added::to(&without, named);
        added.put_in(&mut text)?;
        let mut undone = parsed(&text)?;
        ensure!(
            Added::of(&undone).as_ref() == Some(&added) && complete(&undone, named),
            "the new config.plist does not name the Bluetooth adapter"
        );
        added.undo(&mut undone);
        ensure!(
            same(&undone, &without),
            "the new config.plist does not read as the old one but for the Bluetooth adapter's names"
        );
    }
    let new = parsed(&text)?;
    if new == had {
        return Ok(None);
    }
    let text = fit(text, old.len());
    ensure!(
        parsed(&text)? == new,
        "the new config.plist does not read the same at the old one's length"
    );
    Ok(Some(text.into_bytes()))
}

fn parsed(text: &str) -> Result<plist::Dictionary> {
    Ok(Config::parse(text.as_bytes())?.0)
}

/// What was added to a config.plist, or is to be.
#[derive(Clone, Debug, Default, PartialEq)]
struct Added {
    /// The variables under Add.
    variables: Vec<String>,
    /// Whether [`SETS`] and [`TRANSPORT`] are among the boot arguments, and boot-args with them.
    sets: bool,
    transport: bool,
    boot_args: bool,
    /// The names under Delete.
    delete: Vec<String>,
}

impl Added {
    /// What `config` says was added to it.
    fn of(config: &plist::Dictionary) -> Option<Added> {
        let record = at(config, &ADD)?
            .as_dictionary()?
            .get(RECORD)?
            .as_string()?;
        let mut words = record.split_whitespace();
        let mut added = Added::default();
        for word in words.by_ref().take_while(|w| *w != "Delete:") {
            match word {
                "Add:" => {}
                SETS => added.sets = true,
                TRANSPORT => added.transport = true,
                BOOT_ARGS => added.boot_args = true,
                name => added.variables.push(name.into()),
            }
        }
        added.delete = words.map(String::from).collect();
        Some(added)
    }

    /// What `config`, which holds nothing added, lacks of what is `named`, the adapter at least.
    fn to(config: &plist::Dictionary, named: Named) -> Added {
        let add = at(config, &ADD).and_then(plist::Value::as_dictionary);
        let has = |name: &str| add.is_some_and(|d| d.contains_key(name));
        let deletes = |name: &str| {
            at(config, &DELETE)
                .and_then(plist::Value::as_array)
                .is_some_and(|a| a.iter().any(|v| v.as_string() == Some(name)))
        };
        let names = VARIABLES.map(|(name, _)| name);
        Added {
            variables: (names.iter().filter(|n| !has(n)))
                .map(|n| n.to_string())
                .collect(),
            sets: named == Named::AdapterWithSets && !has_argument(config, SETS),
            transport: !has_argument(config, TRANSPORT),
            boot_args: !has(BOOT_ARGS),
            delete: (names.iter().chain(&[BOOT_ARGS]))
                .filter(|n| !deletes(n))
                .map(|n| n.to_string())
                .collect(),
        }
    }

    /// The text under [`RECORD`].
    fn record(&self) -> String {
        let mut words = vec!["Add:"];
        words.extend(self.variables.iter().map(String::as_str));
        words.extend(self.boot_args.then_some(BOOT_ARGS));
        words.extend(self.sets.then_some(SETS));
        words.extend(self.transport.then_some(TRANSPORT));
        words.push("Delete:");
        words.extend(self.delete.iter().map(String::as_str));
        words.join(" ")
    }

    /// Adds all of it to `text`, a config.plist's, making the dictionaries and the list it lacks.
    fn put_in(&self, text: &mut String) -> Result<()> {
        for (path, last) in [(ADD, "<dict></dict>"), (DELETE, "<array></array>")] {
            for i in 0..path.len() {
                let (parent, key) = (&path[..i], path[i]);
                let new = if i + 1 == path.len() {
                    last
                } else {
                    "<dict></dict>"
                };
                if value(text, &path[..=i])?.is_none() {
                    append(text, parent, &format!("<key>{key}</key>{new}"))?;
                }
            }
        }
        if self.boot_args {
            append(
                text,
                &ADD,
                &format!("<key>{BOOT_ARGS}</key><string></string>"),
            )?;
        }
        if self.sets || self.transport {
            let args = boot_args(text)?;
            let had = &text[args.inside.clone()];
            // The first before any bt-transport-override, the user's own among them: of the two
            // bluetoothd goes by the later one.
            let words: Vec<&str> = (self.sets.then_some(SETS).into_iter())
                .chain(Some(had).filter(|had| !had.is_empty()))
                .chain(self.transport.then_some(TRANSPORT))
                .collect();
            let now = words.join(" ");
            text.replace_range(args.all, &format!("<string>{now}</string>"));
        }
        for (name, data) in VARIABLES {
            if self.variables.iter().any(|v| v == name) {
                append(text, &ADD, &format!("<key>{name}</key><data>{data}</data>"))?;
            }
        }
        let record = self.record();
        append(
            text,
            &ADD,
            &format!("<key>{RECORD}</key><string>{record}</string>"),
        )?;
        for name in &self.delete {
            append(text, &DELETE, &format!("<string>{name}</string>"))?;
        }
        Ok(())
    }

    /// Takes all of it out of `text`, but for a dictionary or the list left empty. What the user
    /// has taken out or changed since is left so.
    fn take_out(&self, text: &mut String) -> Result<()> {
        for name in &self.delete {
            let Some(list) = value(text, &DELETE)? else {
                break;
            };
            let named = |e: &Element| text[e.inside.clone()] == **name;
            if let Some(e) = children(text, list.inside)?.into_iter().find(named) {
                remove(text, e.all);
            }
        }
        if (self.sets || self.transport)
            && value(text, &[&ADD[..], &[BOOT_ARGS]].concat())?.is_some()
        {
            let args = boot_args(text)?;
            let now = self.out_of(&text[args.inside.clone()]);
            text.replace_range(args.all, &format!("<string>{now}</string>"));
        }
        let emptied = self.boot_args && boot_args(text).is_ok_and(|a| text[a.inside].is_empty());
        let names = (self.variables.iter().map(String::as_str))
            .chain(emptied.then_some(BOOT_ARGS))
            .chain([RECORD]);
        for name in names {
            let dict = value(text, &ADD)?.context("no NVRAM > Add")?;
            if let Some((key, value)) = member(text, &dict, name)? {
                remove(text, key.all.start..value.all.end);
            }
        }
        Ok(())
    }

    /// What [`Added::take_out`] does to a config.plist's text, done to what it holds.
    fn undo(&self, config: &mut plist::Dictionary) {
        if let Some(list) = at_mut(config, &DELETE).and_then(plist::Value::as_array_mut) {
            for name in &self.delete {
                if let Some(i) = list.iter().position(|v| v.as_string() == Some(name)) {
                    list.remove(i);
                }
            }
        }
        let Some(add) = at_mut(config, &ADD).and_then(plist::Value::as_dictionary_mut) else {
            return;
        };
        if (self.sets || self.transport)
            && let Some(args) = add.get(BOOT_ARGS).and_then(plist::Value::as_string)
        {
            let args = self.out_of(args);
            add.insert(BOOT_ARGS.into(), args.into());
        }
        let args = add.get(BOOT_ARGS).and_then(plist::Value::as_string);
        if self.boot_args && args == Some("") {
            add.remove(BOOT_ARGS);
        }
        for name in &self.variables {
            add.remove(name);
        }
        add.remove(RECORD);
    }

    /// The boot arguments `args` without those of them it added.
    fn out_of(&self, args: &str) -> String {
        let ours = [
            self.sets.then_some(SETS),
            self.transport.then_some(TRANSPORT),
        ];
        let mut args = args.to_string();
        for argument in ours.into_iter().flatten() {
            args = without(&args, argument);
        }
        args
    }
}

/// Whether `config` has all the names of what is `named`, its own or added.
fn complete(config: &plist::Dictionary, named: Named) -> bool {
    let nothing_lacks = Added::to(config, named);
    nothing_lacks == Added::default()
}

/// Whether the boot arguments of `config` have `argument`, whatever its value.
fn has_argument(config: &plist::Dictionary, argument: &str) -> bool {
    let name = argument.split('=').next();
    (arguments(config).split_whitespace()).any(|a| a.split('=').next() == name)
}

/// The boot arguments of `config`, empty for none.
fn arguments(config: &plist::Dictionary) -> &str {
    at(config, &ADD)
        .and_then(plist::Value::as_dictionary)
        .and_then(|d| d.get(BOOT_ARGS))
        .and_then(plist::Value::as_string)
        .unwrap_or_default()
}

/// Whether the boot arguments of `config` have macOS use advertising sets: the last that names them
/// says so.
pub fn uses_sets(config: &plist::Dictionary) -> bool {
    let name = SETS.split('=').next();
    let mut last_first = arguments(config).split_whitespace().rev();
    last_first.find(|a| a.split('=').next() == name) == Some(SETS)
}

/// The boot arguments `args` without the last `argument` and the space before it, or after it
/// where it is the first.
fn without(args: &str, argument: &str) -> String {
    let is_word = |i: &usize| {
        let before = args[..*i].chars().next_back();
        let after = args[i + argument.len()..].chars().next();
        [before, after]
            .iter()
            .all(|c| c.is_none_or(char::is_whitespace))
    };
    let mut last_first = args.rmatch_indices(argument).map(|(i, _)| i);
    let Some(i) = last_first.find(is_word) else {
        return args.into();
    };
    let (before, after) = (&args[..i], &args[i + argument.len()..]);
    match before.strip_suffix(char::is_whitespace) {
        Some(before) => format!("{before}{after}"),
        None => after
            .strip_prefix(char::is_whitespace)
            .unwrap_or(after)
            .into(),
    }
}

/// The value at `path` of `config`, a key a step.
fn at<'a>(config: &'a plist::Dictionary, path: &[&str]) -> Option<&'a plist::Value> {
    let (first, rest) = path.split_first()?;
    let mut value = config.get(first)?;
    for key in rest {
        value = value.as_dictionary()?.get(key)?;
    }
    Some(value)
}

/// [`at`], to change it.
fn at_mut<'a>(config: &'a mut plist::Dictionary, path: &[&str]) -> Option<&'a mut plist::Value> {
    let (first, rest) = path.split_first()?;
    let mut value = config.get_mut(first)?;
    for key in rest {
        value = value.as_dictionary_mut()?.get_mut(key)?;
    }
    Some(value)
}

/// Whether `a` and `b` hold the same but for the dictionaries and the list of the names' that one
/// has empty and the other lacks.
fn same(a: &plist::Dictionary, b: &plist::Dictionary) -> bool {
    let pruned = |config: &plist::Dictionary| {
        let mut config = config.clone();
        for path in [ADD, DELETE] {
            for i in (0..path.len()).rev() {
                let empty = match at(&config, &path[..=i]) {
                    Some(plist::Value::Dictionary(d)) => d.is_empty(),
                    Some(plist::Value::Array(a)) => a.is_empty(),
                    _ => false,
                };
                if !empty {
                    continue;
                }
                if i == 0 {
                    config.remove(path[0]);
                } else if let Some(d) =
                    at_mut(&mut config, &path[..i]).and_then(plist::Value::as_dictionary_mut)
                {
                    d.remove(path[i]);
                }
            }
        }
        config
    };
    pruned(a) == pruned(b)
}

/// An element of a property list's text.
#[derive(Clone, Debug)]
pub(super) struct Element {
    name: String,
    /// From its first tag's `<` to its last's `>`.
    pub(super) all: Range<usize>,
    /// What is between its tags; empty, at its end, where it has one tag (`<dict/>`).
    inside: Range<usize>,
}

/// The elements of `text` in `inside`, those within another left out.
fn children(text: &str, inside: Range<usize>) -> Result<Vec<Element>> {
    let mut found: Vec<Element> = Vec::new();
    // Where the open one began, its first tag's end, and how many are open within it.
    let mut open: Option<(String, usize, usize, usize)> = None;
    let mut from = inside.start;
    while let Some(i) = text[from..inside.end].find('<') {
        let start = from + i;
        let rest = &text[start..inside.end];
        let ends = match rest {
            r if r.starts_with("<!--") => "-->",
            r if r.starts_with("<![CDATA[") => "]]>",
            _ => ">",
        };
        let length = rest.find(ends).context("its config.plist is cut short")? + ends.len();
        let tag = &rest[..length];
        from = start + length;
        if tag.starts_with("<!") || tag.starts_with("<?") {
            continue;
        }
        if tag.starts_with("</") {
            let (name, began, first, depth) = open
                .take()
                .context("its config.plist closes what is not open")?;
            if depth > 0 {
                open = Some((name, began, first, depth - 1));
            } else {
                found.push(Element {
                    name,
                    all: began..from,
                    inside: first..start,
                });
            }
        } else if !tag.ends_with("/>") {
            open = Some(match open.take() {
                Some((name, began, first, depth)) => (name, began, first, depth + 1),
                None => (name_of(tag), start, from, 0),
            });
        } else if open.is_none() {
            found.push(Element {
                name: name_of(tag),
                all: start..from,
                inside: from..from,
            });
        }
    }
    ensure!(open.is_none(), "its config.plist is cut short");
    Ok(found)
}

/// The name in a first tag.
fn name_of(tag: &str) -> String {
    let ends = |c: char| c.is_whitespace() || matches!(c, '/' | '>');
    tag[1..].split(ends).next().unwrap_or_default().into()
}

/// `key` in the dictionary `dict`, with its value.
fn member(text: &str, dict: &Element, key: &str) -> Result<Option<(Element, Element)>> {
    ensure!(
        dict.name == "dict",
        "its config.plist has a <{}> where a dictionary goes",
        dict.name
    );
    let mut children = children(text, dict.inside.clone())?.into_iter();
    while let (Some(k), Some(v)) = (children.next(), children.next()) {
        if text[k.inside.clone()] == *key {
            return Ok(Some((k, v)));
        }
    }
    Ok(None)
}

/// The value at `path` from the text's dictionary, a key a step: that dictionary for none.
pub(super) fn value(text: &str, path: &[&str]) -> Result<Option<Element>> {
    let root = |inside, name: &str| -> Result<Element> {
        let found = children(text, inside)?.into_iter().find(|e| e.name == name);
        found.with_context(|| format!("its config.plist has no <{name}>"))
    };
    let mut at = root(root(0..text.len(), "plist")?.inside, "dict")?;
    for key in path {
        match member(text, &at, key)? {
            Some((_, value)) => at = value,
            None => return Ok(None),
        }
    }
    Ok(Some(at))
}

/// The boot arguments, which are to be text.
fn boot_args(text: &str) -> Result<Element> {
    let path = [&ADD[..], &[BOOT_ARGS]].concat();
    let args = value(text, &path)?.context("its config.plist has no boot-args")?;
    if args.name != "string" {
        bail!(
            "its config.plist's boot-args are a <{}>, not text",
            args.name
        );
    }
    Ok(args)
}

/// Adds `new` as the last thing in the dictionary or list at `path`.
fn append(text: &mut String, path: &[&str], new: &str) -> Result<()> {
    let into = value(text, path)?.with_context(|| format!("no {}", path.join(" > ")))?;
    let name = &into.name;
    if text[into.all.clone()].ends_with("/>") && into.inside.is_empty() {
        let whole = format!("<{name}>{new}</{name}>");
        text.replace_range(into.all, &whole);
    } else {
        let last = into.inside.start + text[into.inside].trim_end().len();
        text.insert_str(last, new);
    }
    Ok(())
}

/// Takes `range` out of `text`, with the whitespace before it.
fn remove(text: &mut String, range: Range<usize>) {
    let start = text[..range.start].trim_end().len();
    text.replace_range(start..range.end, "");
}

/// `text`, a property list's, at `length` bytes: spaces added before its last tag where it is
/// shorter; where it is longer, whitespace between its tags taken out, the last first. One with
/// too little stays longer.
pub(super) fn fit(mut text: String, length: usize) -> String {
    if text.len() < length {
        let end = text.rfind("</plist>").unwrap_or(text.len());
        text.insert_str(end, &" ".repeat(length - text.len()));
        return text;
    }
    let mut over = text.len() - length;
    let mut to = text.len();
    while over > 0
        && let Some(i) = text[..to].rfind('>')
    {
        let after = &text[i + 1..];
        let spaces = after.len() - after.trim_start().len();
        let tag = &text[text[..i].rfind('<').unwrap_or(i)..=i];
        // Not the text of a <string>, <key> or <data>, which could be all whitespace.
        let between =
            tag.starts_with("</") || tag.ends_with("/>") || matches!(tag, "<dict>" | "<array>");
        if between {
            let n = spaces.min(over);
            text.replace_range(i + 1..i + 1 + n, "");
            over -= n;
        }
        to = i;
    }
    text
}

#[cfg(test)]
pub(super) mod tests;
