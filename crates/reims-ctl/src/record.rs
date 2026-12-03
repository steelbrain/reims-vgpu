//! The TOML files reims-ctl keeps its records in, a VM's `vm.toml` first, written so that what
//! another build of reims-ctl wrote into them stays as it was ([`text_over`]).
//!
//! A newer build may add keys to a record, and an older build may save the same file: one still
//! open from before an update, or one a switch of channel installed. Re-serialising its own struct
//! would drop the keys it does not know. So each save edits the file as it is, with `toml_edit`:
//! a key the saving build does not know keeps its place and its form, and so does each key it
//! knows whose value it leaves unchanged; only what it changes is written. A record of any type
//! that serializes to TOML and reads back as itself can be written this way.

use anyhow::Result;
use serde::Serialize;
use serde::de::DeserializeOwned;
use toml_edit::{ArrayOfTables, DocumentMut, Item, Table, TableLike};

/// `record`'s text written over `old`, the text of its file as it is now, where there is one:
/// `old` itself, edited in place.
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
/// `record`'s own text, as before, where `old` is none, where it is not TOML that reads as such a
/// record, or where the edited text would not read back as `record`.
pub fn text_over<T>(record: &T, old: Option<&str>, retired: &[&str]) -> Result<String>
where
    T: Serialize + DeserializeOwned + PartialEq,
{
    let new = toml::to_string_pretty(record)?;
    Ok(old
        .and_then(|old| edited(record, old, &new, retired))
        .unwrap_or(new))
}

/// [`text_over`]'s edit of `old`, where it can make one that reads back as `record`, whose own
/// text is `new`.
fn edited<T>(record: &T, old: &str, new: &str, retired: &[&str]) -> Option<String>
where
    T: Serialize + DeserializeOwned + PartialEq,
{
    let mut doc: DocumentMut = old.parse().ok()?;
    // What this build reads of the file, as it writes it: the keys it knows.
    let known: DocumentMut = toml::to_string_pretty(&toml::from_str::<T>(old).ok()?)
        .ok()?
        .parse()
        .ok()?;
    let new: DocumentMut = new.parse().ok()?;
    merge_table(
        doc.as_table_mut(),
        Some(known.as_table() as &dyn TableLike),
        new.as_table(),
        "",
        retired,
    );
    let text = doc.to_string();
    (toml::from_str::<T>(&text).ok()? == *record).then_some(text)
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
        let same = text_over(&r, Some(old), &[]).unwrap();
        assert_eq!(same, old);
        r.n = 17;
        r.note = None;
        r.inner.a = false;
        let edited = text_over(&r, Some(old), &[]).unwrap();
        assert_eq!(
            edited,
            "# kept\nn = 17 # sixteen\nlater = [1, 2]\n\n[inner]\na = false\n\
             b = \"another build's\"\n\n[theirs]\nx = 1\n"
        );
        assert_eq!(record(&edited), r);
        // Retired keys go.
        let retired = text_over(&r, Some(&edited), &["later", "inner.b"]).unwrap();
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
        let text = text_over(&r, Some(old), &[]).unwrap();
        assert!(
            text.starts_with("n = 1\n\n[inner]\na = true\n\n[[item]]\nid = \"b\"\nspeed = 2\n"),
            "{text}"
        );
        assert!(text.ends_with("[[item]]\nid = \"c\"\n"), "{text}");
        assert!(!text.contains("\"a\""), "{text}");
        assert_eq!(record(&text), r);
    }

    /// A file that is not TOML, or not such a record, is written over with the record's own
    /// text, as is no file.
    #[test]
    fn a_file_this_build_cannot_read_is_written_anew() {
        let r = record("n = 1\n[inner]\na = true\n");
        let own = toml::to_string_pretty(&r).unwrap();
        for old in [
            None,
            Some("n = ["),
            Some("n = \"one\"\n[inner]\na = true\n"),
        ] {
            assert_eq!(text_over(&r, old, &[]).unwrap(), own, "{old:?}");
        }
    }
}
