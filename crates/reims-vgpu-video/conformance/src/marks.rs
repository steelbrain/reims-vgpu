//! What the conformance suite's scripts write beside their streams, for the tests that decode
//! those streams elsewhere (`tools/lib.sh`'s `refusals`, and `tools/hevc-check.sh`):
//! `refused.txt`, the streams the decoder refuses on every host, a line each, `NAME|BEFORE|SAYS`
//! (the Annex B stream's file name, the pictures it decodes before its refusal, and what the
//! refusal says), and `range-extensions.txt`, the range extensions' streams, a file name a line
//! ([`Marks`]).
//!
//! A test holds each stream's decode to them ([`Marks::judge`]): a stream they name as refused
//! is refused as they say, after the pictures they say; a refusal they do not name fails the
//! test, as does a named stream that decodes past its refusal. So a stream that decoded and
//! starts being refused turns the test red, and a test skips no refusal for being one.

use std::collections::{HashMap, HashSet};
use std::path::Path;

/// A refusal `refused.txt` names.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal {
    /// The pictures the stream decodes before it.
    pub before: usize,
    /// What it says: text the decoder's error holds.
    pub says: String,
}

/// The lists of the directories read, by stream file name.
#[derive(Clone, Debug, Default)]
pub struct Marks {
    /// `refused.txt`'s streams.
    pub refused: HashMap<String, Refusal>,
    /// `range-extensions.txt`'s streams.
    pub range_extensions: HashSet<String>,
}

/// How a stream's decode ended.
#[derive(Clone, Copy, Debug)]
pub enum Ended<'a> {
    /// At the stream's end, every access unit decoded.
    Whole,
    /// Where the caller stopped it, before its end.
    Stopped,
    /// At a refusal, which says this.
    Refused(&'a str),
}

impl Marks {
    /// The lists in each of `dirs`; a directory without them names none. `Err` where one does
    /// not read, or holds a line that does not parse.
    pub fn read<P: AsRef<Path>>(dirs: impl IntoIterator<Item = P>) -> Result<Self, String> {
        let mut marks = Self::default();
        for dir in dirs {
            let read = |name: &str| {
                let path = dir.as_ref().join(name);
                match std::fs::read_to_string(&path) {
                    Ok(text) => Ok(text),
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(String::new()),
                    Err(error) => Err(format!("{}: {error}", path.display())),
                }
            };
            for line in read("refused.txt")?.lines().filter(|line| !line.is_empty()) {
                let mut fields = line.splitn(3, '|');
                let (Some(stream), Some(before), Some(says)) =
                    (fields.next(), fields.next(), fields.next())
                else {
                    return Err(format!("refused.txt: a line of three fields, not {line:?}"));
                };
                let before = (before.parse())
                    .map_err(|_| format!("refused.txt: a count of pictures, not {before:?}"))?;
                let says = says.to_owned();
                marks
                    .refused
                    .insert(stream.to_owned(), Refusal { before, says });
            }
            let names = read("range-extensions.txt")?;
            let names = names.lines().filter(|line| !line.is_empty());
            marks.range_extensions.extend(names.map(str::to_owned));
        }
        Ok(marks)
    }

    /// Whether `range-extensions.txt` names the stream `name`.
    pub fn is_range_extensions(&self, name: &str) -> bool {
        self.range_extensions.contains(name)
    }

    /// The decode of the stream `name`, which gave `decoded` pictures and ended as `ended` says,
    /// held to `refused.txt` (module doc): `Ok(Some(line))`, naming the stream and its refusal,
    /// where it was refused as the list says; `Ok(None)` where the list names no refusal it
    /// reached; `Err` saying how it differs otherwise.
    pub fn judge(
        &self,
        name: &str,
        decoded: usize,
        ended: Ended<'_>,
    ) -> Result<Option<String>, String> {
        let listed = self.refused.get(name);
        let said = |r: &Refusal| format!("after {} pictures: {}", r.before, r.says);
        match (ended, listed) {
            (Ended::Refused(error), Some(r)) if decoded == r.before && error.contains(&r.says) => {
                Ok(Some(format!("{name}: after {decoded} pictures: {error}")))
            }
            (Ended::Refused(error), Some(r)) => Err(format!(
                "{name}: refused after {decoded} pictures: {error}; the suite's list says {}",
                said(r)
            )),
            (Ended::Refused(error), None) => Err(format!(
                "{name}: refused after {decoded} pictures, which the suite's list does not say: \
                 {error}"
            )),
            (Ended::Whole, Some(r)) => Err(format!(
                "{name}: decoded whole, {decoded} pictures, where the suite's list says it is \
                 refused {}",
                said(r)
            )),
            (Ended::Stopped, Some(r)) if decoded > r.before => Err(format!(
                "{name}: {decoded} pictures decoded, past its refusal: the suite's list says {}",
                said(r)
            )),
            _ => Ok(None),
        }
    }
}

#[cfg(test)]
mod tests;
