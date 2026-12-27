//! The TOML files reims-ctl keeps its records in, written so that what another build of reims-ctl
//! wrote into them stays as it was ([`text_over`]): each VM's `vm.toml`, the registry
//! (`vms.toml`), the install's record (`install.toml`) and the migrations' (`migrations.toml`).
//!
//! A newer build may add keys to a record, and an older build may save the same file: one still
//! open from before an update, or one a switch of channel installed. Re-serialising its own struct
//! would drop the keys it does not know. So each save edits the file as it is, with `toml_edit`:
//! a key the saving build does not know keeps its place and its form, and so does each key it
//! knows whose value it leaves unchanged; only what it changes is written. A record of any type
//! that serializes to TOML and reads back as itself can be written this way.
//!
//! A file this build cannot edit so is never written over: the save is refused ([`Refused`]),
//! and the file stays as it is. So is one it cannot read: a save reads the file as it is with
//! [`old_text`], which takes only a file that is not there for no file.
//!
//! A save writes the record's text into a file of its own beside it and renames that over it
//! ([`replace`]): a reader never meets the record half-written, and of two saves at once, from
//! two processes or two threads, the last rename leaves its whole text, never a mix of the two.

use anyhow::{Context, Result};
use reims_restore::sys::steps;
use serde::Serialize;
use serde::de::DeserializeOwned;
use std::path::{Path, PathBuf};
use toml_edit::{ArrayOfTables, DocumentMut, Item, Table, TableLike};

/// A save refused because its record's file holds what this build cannot keep through it
/// ([`text_over`]): the file is left as it is.
#[derive(Debug)]
pub struct Refused {
    /// The record's file.
    pub file: PathBuf,
    /// Why this build cannot keep what the file holds.
    pub why: String,
}

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} was left as it is: {}. Saving over it would drop what it holds that this \
             reims-ctl doesn't know, which a newer reims-ctl may have written. Update or restart \
             reims-ctl, or move the file aside and try again",
            crate::paths::tilde(&self.file),
            self.why
        )
    }
}

impl std::error::Error for Refused {}

/// Saves `record` into `file`, over the file as it is: read with [`old_text`], edited by
/// [`text_over`], which drops the keys of `retired`, and written by [`replace`].
pub fn save<T>(record: &T, file: &Path, retired: &[&str]) -> Result<()>
where
    T: Serialize + DeserializeOwned + PartialEq,
{
    let text = text_over(record, file, old_text(file)?.as_deref(), retired)?;
    replace(file, text.as_bytes()).with_context(|| format!("write {}", file.display()))
}

/// `record`'s text written over `old`, the text of its file, `file`, as it is now, where there is
/// one: `old` itself, edited in place.
/// - A key this build reads is written as `record` has it. Its value is replaced where it
///   differs, keeping the old value's place and spacing. The key is removed where `record`
///   leaves it out, as a cleared setting is, and added at the end of its table where `old` lacks
///   it.
/// - Every other key stays where and as it is: one a newer build wrote. The exceptions are the
///   `retired` keys, as dotted paths (`display.hidpi`), which an older build wrote and this one
///   reads past and drops.
/// - A `[[name]]` array's tables are matched to `old`'s by what this build reads of them, so a
///   table left as it was keeps its other keys while others are added or removed.
///
/// `record`'s own text where there is no file. Refused ([`Refused`]) where `old` is not TOML this
/// build reads, or not TOML it reads as such a record, as a newer build may write, or where the
/// edited text would not read back as `record`, as a key this build reads under another name
/// would make it: a write would drop what the file holds.
pub fn text_over<T>(record: &T, file: &Path, old: Option<&str>, retired: &[&str]) -> Result<String>
where
    T: Serialize + DeserializeOwned + PartialEq,
{
    let new = toml::to_string_pretty(record)?;
    let Some(old) = old else {
        return Ok(new);
    };
    edited(record, old, &new, retired).map_err(|why| {
        Refused {
            file: file.to_path_buf(),
            why,
        }
        .into()
    })
}

/// A name for a file or directory written beside `place` and then renamed into it, apart from
/// every other writer's: `.<name>.<pid>-<n>.tmp`, `n` counting the names this process gave. Two
/// writers sharing one name would write into one file, each truncating what the other wrote,
/// and the first rename would install it while the second still writes.
pub fn beside(place: &Path) -> PathBuf {
    static GIVEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = GIVEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut name = std::ffi::OsString::from(".");
    name.push(place.file_name().unwrap_or_default());
    name.push(format!(".{}-{n}.tmp", std::process::id()));
    place.with_file_name(name)
}

/// Writes `bytes` over `file` through a file of its own beside it ([`beside`]), synced and renamed
/// over `file` once written ([`crate::os::rename_held`]), so `file` holds either what it held or
/// all of `bytes`, after a power cut too, and all of them once this returned.
/// The file beside it is removed where the write or the rename fails. Where `file` is a link, as
/// to a person's own repository of settings, it stays one, and the file it leads to is written.
pub fn replace(file: &Path, bytes: &[u8]) -> std::io::Result<()> {
    replace_through(file, bytes, |tmp| steps::create(tmp))
}

/// [`replace`], with a file that its user alone may read and write.
pub fn replace_private(file: &Path, bytes: &[u8]) -> std::io::Result<()> {
    replace_through(file, bytes, private_file)
}

/// A new file at `path` that its user alone may read and write.
pub fn private_file(path: &Path) -> std::io::Result<std::fs::File> {
    steps::step("private_file", path)?;
    let mut o = std::fs::OpenOptions::new();
    o.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
    o.open(path)
}

/// [`replace`], through the file `new` makes beside `file`.
fn replace_through(
    file: &Path,
    bytes: &[u8],
    new: impl FnOnce(&Path) -> std::io::Result<std::fs::File>,
) -> std::io::Result<()> {
    let file = &crate::paths::real(file);
    let tmp = beside(file);
    let written = new(&tmp)
        .and_then(|mut f| std::io::Write::write_all(&mut f, bytes))
        .and_then(|()| crate::os::rename_held(&tmp, file, crate::os::HELD_FILE));
    if written.is_err() {
        let _ = steps::remove_file(&tmp);
    }
    written
}

/// The files written beside `place` ([`beside`]) that are there still: none once every save
/// ended, as each renames its own or removes it.
#[cfg(test)]
pub fn left_beside(place: &Path) -> Vec<PathBuf> {
    let mut head = std::ffi::OsString::from(".");
    head.push(place.file_name().unwrap_or_default());
    head.push(".");
    let head = head.to_string_lossy().into_owned();
    let Ok(entries) = std::fs::read_dir(place.parent().unwrap_or(Path::new("."))) else {
        return Vec::new();
    };
    (entries.flatten())
        .map(|e| e.path())
        .filter(|p| {
            let name = p.file_name().unwrap_or_default().to_string_lossy();
            name.starts_with(&head) && name.ends_with(".tmp")
        })
        .collect()
}

/// The text of `file`, a record's, as it is now, for a save over it ([`text_over`]): `None` where
/// there is no file. Refused ([`Refused`]) where there is one this build can't read: one that
/// isn't UTF-8, or that a permission or an I/O error keeps from it. A save that took it for no
/// file would write its own text over what the file holds.
pub fn old_text(file: &Path) -> Result<Option<String>> {
    match std::fs::read_to_string(file) {
        Ok(text) => Ok(Some(text)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(Refused {
            file: file.to_path_buf(),
            why: format!("this reims-ctl can't read it ({e})"),
        }
        .into()),
    }
}

/// Checks that `save`, a save of the record whose file is `file`, syncs what it writes, whole,
/// before it renames it over `file`, and the folder with that name after: a power cut after the
/// save then leaves neither an empty file there nor the old one.
#[cfg(test)]
pub(crate) fn assert_synced_before_renamed(file: &Path, save: &dyn Fn() -> Result<()>) {
    use reims_restore::sys::syncs::{Holds, watch};
    std::fs::create_dir_all(file.parent().unwrap()).unwrap();
    let (saved, synced) = watch(save);
    saved.unwrap();
    let (s, after) = synced.split_first().expect("a file is synced");
    let dir = std::fs::canonicalize(file.parent().unwrap()).unwrap();
    // A folder is synced on Unix alone.
    assert_eq!(after.len(), usize::from(cfg!(unix)), "{synced:?}");
    for a in after {
        let Holds::Names(names) = &a.holds else {
            panic!("not the folder: {a:?}");
        };
        let name = file.file_name().unwrap().to_str().unwrap();
        assert!(a.path == dir && names.iter().any(|n| n == name), "{a:?}");
    }
    assert_eq!(s.path.parent(), Some(&*dir));
    assert_ne!(s.path.file_name(), file.file_name(), "renamed before it");
    assert_eq!(s.holds, Holds::Bytes(std::fs::read(file).unwrap()));
}

/// Checks that `save`, a save of the record whose file is `file`, is refused ([`Refused`], naming
/// `file`) where the file is there and this build can't read it, and leaves the file byte for
/// byte as it was: one that isn't UTF-8, and on Unix one its mode keeps from the test's user,
/// where the mode does (root reads it all the same).
#[cfg(test)]
pub(crate) fn assert_unreadable_refused(file: &Path, save: &dyn Fn() -> Result<()>) {
    let refused = |what: &str| {
        let e = save().expect_err(what);
        let Some(x) = e.downcast_ref::<Refused>() else {
            panic!("{what}: not refused: {e:#}");
        };
        assert_eq!(x.file, file, "{what}");
        assert!(
            x.why.starts_with("this reims-ctl can't read it ("),
            "{what}: {x}"
        );
    };
    std::fs::create_dir_all(file.parent().unwrap()).unwrap();
    let not_utf8 = b"name = \"\xff\xfe\"\n";
    std::fs::write(file, not_utf8).unwrap();
    refused("not UTF-8");
    assert_eq!(std::fs::read(file).unwrap(), not_utf8);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let text = b"name = \"kept\"\n";
        std::fs::write(file, text).unwrap();
        let mode = |m| {
            let mode = std::fs::Permissions::from_mode(m);
            std::fs::set_permissions(file, mode).unwrap();
        };
        mode(0o000);
        let kept_from_us = std::fs::read(file).is_err();
        if kept_from_us {
            refused("unreadable by its mode");
        }
        mode(0o644);
        assert_eq!(std::fs::read(file).unwrap(), text);
    }
}

/// [`text_over`]'s edit of `old`, where it can make one that reads back as `record`, whose own
/// text is `new`; else why it cannot.
fn edited<T>(record: &T, old: &str, new: &str, retired: &[&str]) -> Result<String, String>
where
    T: Serialize + DeserializeOwned + PartialEq,
{
    let mut doc: DocumentMut = old.parse().map_err(|e: toml_edit::TomlError| {
        format!("it isn't TOML this reims-ctl reads ({})", e.message())
    })?;
    let read: T = toml::from_str(old)
        .map_err(|e| format!("this reims-ctl can't read what it holds ({})", e.message()))?;
    // What this build reads of the file, as it writes it: the keys it knows.
    let ours = |r: &T| -> Option<DocumentMut> { toml::to_string_pretty(r).ok()?.parse().ok() };
    let (Some(known), Some(new)) = (ours(&read), new.parse::<DocumentMut>().ok()) else {
        return Err("this reims-ctl can't write its record as TOML".into());
    };
    merge_table(
        doc.as_table_mut(),
        Some(known.as_table() as &dyn TableLike),
        new.as_table(),
        "",
        retired,
    );
    let text = doc.to_string();
    match toml::from_str::<T>(&text) {
        Ok(r) if r == *record => Ok(text),
        _ => Err("this reims-ctl can't write its changes around what else it holds".into()),
    }
}

/// Writes `new`'s keys into `old`, the table at `path`, whose keys this build knows are
/// `known`'s ([`text_over`]).
fn merge_table(
    old: &mut dyn TableLike,
    known: Option<&dyn TableLike>,
    new: &dyn TableLike,
    path: &str,
    retired: &[&str],
) {
    let at = |key: &str| {
        if path.is_empty() {
            key.to_string()
        } else {
            format!("{path}.{key}")
        }
    };
    let gone: Vec<String> = old
        .iter()
        .map(|(k, _)| k.to_string())
        .filter(|k| !new.contains_key(k))
        .filter(|k| known.is_some_and(|t| t.contains_key(k)) || retired.contains(&at(k).as_str()))
        .collect();
    for k in gone {
        old.remove(&k);
    }
    for (k, n) in new.iter() {
        let known = known.and_then(|t| t.get(k));
        match old.get_mut(k) {
            Some(o) => merge_item(o, known, n, &at(k), retired),
            None => {
                let mut n = n.clone();
                unplace(&mut n);
                old.insert(k, n);
            }
        }
    }
}

/// Writes `new` over `old`, the item at `path`, of which this build knows `known`.
fn merge_item(old: &mut Item, known: Option<&Item>, new: &Item, path: &str, retired: &[&str]) {
    if let (Some(o), Some(n)) = (old.as_table_like_mut(), new.as_table_like()) {
        merge_table(o, known.and_then(Item::as_table_like), n, path, retired);
        return;
    }
    if let (Some(o), Some(n)) = (old.as_array_of_tables_mut(), new.as_array_of_tables()) {
        merge_tables(
            o,
            known.and_then(Item::as_array_of_tables),
            n,
            path,
            retired,
        );
        return;
    }
    if let (Some(o), Some(n)) = (old.as_value_mut(), new.as_value()) {
        if read(&Item::Value(o.clone())) != read(&Item::Value(n.clone())) {
            let decor = o.decor().clone();
            *o = n.clone();
            *o.decor_mut() = decor;
        }
        return;
    }
    *old = new.clone();
    unplace(old);
}

/// Writes `new`'s tables over `old`'s, the `[[path]]` array of which this build knows `known`:
/// each of `new`'s, in its order, is the table of `old`'s that reads as it, with that table's
/// other keys, or else as `new` has it.
fn merge_tables(
    old: &mut ArrayOfTables,
    known: Option<&ArrayOfTables>,
    new: &ArrayOfTables,
    path: &str,
    retired: &[&str],
) {
    let known: Vec<&Table> = known
        .filter(|k| k.len() == old.len())
        .map(|k| k.iter().collect())
        .unwrap_or_default();
    let known_read: Vec<_> = known
        .iter()
        .map(|t| read(&Item::Table((*t).clone())))
        .collect();
    // Every table at the place of the first, so they stay together, in the array's order.
    let place = old.get(0).and_then(Table::position);
    let mut used = vec![false; known.len()];
    let mut out = ArrayOfTables::new();
    for n in new.iter() {
        let wanted = read(&Item::Table(n.clone()));
        let found = (0..known.len()).find(|&i| !used[i] && known_read[i] == wanted);
        let mut t = match (found, found.and_then(|i| old.get(i))) {
            (Some(i), Some(o)) => {
                used[i] = true;
                let mut o = o.clone();
                merge_table(&mut o, Some(known[i] as &dyn TableLike), n, path, retired);
                o
            }
            _ => {
                let mut n = n.clone();
                unplace_table(&mut n);
                n
            }
        };
        t.set_position(place);
        out.push(t);
    }
    *old = out;
}

/// What `item` reads as, however it is written: its value as a key's, `v`'s. None where it does
/// not read.
fn read(item: &Item) -> Option<toml::Value> {
    let mut item = item.clone();
    unplace(&mut item);
    let mut doc = DocumentMut::new();
    doc.insert("v", item);
    toml::from_str::<toml::Table>(&doc.to_string())
        .ok()?
        .remove("v")
}

/// `item`'s tables with no place of their own in a document: one taken from another document
/// follows the tables before it in the one it joins.
fn unplace(item: &mut Item) {
    match item {
        Item::Table(t) => unplace_table(t),
        Item::ArrayOfTables(a) => a.iter_mut().for_each(unplace_table),
        _ => {}
    }
}

fn unplace_table(t: &mut Table) {
    t.set_position(None);
    for (_, item) in t.iter_mut() {
        unplace(item);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct Record {
        n: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        note: Option<String>,
        inner: Inner,
        #[serde(default, rename = "item", skip_serializing_if = "Vec::is_empty")]
        items: Vec<Element>,
    }

    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct Inner {
        a: bool,
    }

    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct Element {
        id: String,
    }

    fn record(text: &str) -> Record {
        toml::from_str(text).unwrap()
    }

    /// A record's file that is a link stays one, and the file it leads to has the new text, with
    /// nothing left beside either.
    #[cfg(unix)]
    #[test]
    fn a_record_that_is_a_link_is_written_where_it_leads() {
        let d = std::env::temp_dir().join(format!("reims-ctl-linked-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("kept")).unwrap();
        let (link, kept) = (d.join("vms.toml"), d.join("kept/vms.toml"));
        std::fs::write(&kept, b"old").unwrap();
        std::os::unix::fs::symlink("kept/vms.toml", &link).unwrap();
        replace(&link, b"new").unwrap();
        assert_eq!(
            std::fs::read_link(&link).unwrap(),
            Path::new("kept/vms.toml")
        );
        assert_eq!(std::fs::read(&kept).unwrap(), b"new");
        assert!(left_beside(&link).is_empty() && left_beside(&kept).is_empty());
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// The file the tests' records are written over.
    fn file() -> &'static Path {
        Path::new("/r/record.toml")
    }

    /// A file another build wrote, with keys, a table and comments of its own and values in
    /// forms this build does not write, is edited where this build's record changes, and stays
    /// as it was elsewhere: an unchanged value keeps its form, and a changed one its comment.
    #[test]
    fn a_record_is_written_over_its_file_as_the_file_is() {
        let old = "# kept\nn = 0x10 # sixteen\nnote = 'hi'\nlater = [1, 2]\n\n[inner]\na = true\n\
                   b = \"another build's\"\n\n[theirs]\nx = 1\n";
        let mut r = record(old);
        assert_eq!(
            r,
            Record {
                n: 16,
                note: Some("hi".into()),
                inner: Inner { a: true },
                items: vec![],
            }
        );
        let same = text_over(&r, file(), Some(old), &[]).unwrap();
        assert_eq!(same, old);
        r.n = 17;
        r.note = None;
        r.inner.a = false;
        let edited = text_over(&r, file(), Some(old), &[]).unwrap();
        assert_eq!(
            edited,
            "# kept\nn = 17 # sixteen\nlater = [1, 2]\n\n[inner]\na = false\n\
             b = \"another build's\"\n\n[theirs]\nx = 1\n"
        );
        assert_eq!(record(&edited), r);
        // Retired keys go.
        let retired = text_over(&r, file(), Some(&edited), &["later", "inner.b"]).unwrap();
        assert_eq!(
            retired,
            "# kept\nn = 17 # sixteen\n\n[inner]\na = false\n\n[theirs]\nx = 1\n"
        );
    }

    /// A `[[item]]` table this build leaves as it was keeps the keys it does not know, while one
    /// before it is removed and another is added after it.
    #[test]
    fn an_array_s_tables_keep_their_keys_as_others_come_and_go() {
        let old = "n = 1\n\n[inner]\na = true\n\n[[item]]\nid = \"a\"\nspeed = 1\n\n\
                   [[item]]\nid = \"b\"\nspeed = 2\n";
        let mut r = record(old);
        r.items.remove(0);
        r.items.push(Element { id: "c".into() });
        let text = text_over(&r, file(), Some(old), &[]).unwrap();
        assert!(
            text.starts_with("n = 1\n\n[inner]\na = true\n\n[[item]]\nid = \"b\"\nspeed = 2\n"),
            "{text}"
        );
        assert!(text.ends_with("[[item]]\nid = \"c\"\n"), "{text}");
        assert!(!text.contains("\"a\""), "{text}");
        assert_eq!(record(&text), r);
    }

    /// With no file, the record's own text is written. A file whose keys this build can't keep
    /// through the save is refused, typed and naming the file, so it is left as it is: one that
    /// isn't TOML, one this build can't read as the record, as a newer build may write, and one
    /// whose edit wouldn't read back as the record, as a key this build reads under another name
    /// makes it.
    #[test]
    fn a_file_this_build_cannot_keep_is_refused() {
        let r = record("n = 1\n[inner]\na = true\n");
        let own = toml::to_string_pretty(&r).unwrap();
        assert_eq!(text_over(&r, file(), None, &[]).unwrap(), own);
        let refused = |e: anyhow::Error| {
            let x = e.downcast_ref::<Refused>().expect("a Refused");
            assert_eq!(x.file, file());
            assert!(x.to_string().contains(" was left as it is: "), "{x}");
            x.why.clone()
        };
        let not_toml = refused(text_over(&r, file(), Some("n = ["), &[]).unwrap_err());
        assert!(not_toml.starts_with("it isn't TOML"), "{not_toml}");
        let other = "n = \"one\"\n[inner]\na = true\n";
        let unread = refused(text_over(&r, file(), Some(other), &[]).unwrap_err());
        assert!(unread.starts_with("this reims-ctl can't read"), "{unread}");

        #[derive(Debug, PartialEq, Serialize, Deserialize)]
        struct Renamed {
            #[serde(alias = "count")]
            n: u32,
        }
        let e = text_over(&Renamed { n: 2 }, file(), Some("count = 1\n"), &[]).unwrap_err();
        let around = refused(e);
        assert!(around.contains("around what else it holds"), "{around}");
    }
}
