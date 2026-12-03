//! The video hand-over table, `docs/video/hand-overs.md`, held to the tree it ships in: each test
//! a row names is a function of the tree's, and each sentence a row quotes is in the file the row
//! names before it. A test renamed, or a doc rewritten, fails the check until the table follows.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use crate::util::{read, repo_root, walk};

/// The table, from the repository's root.
const TABLE: &str = "docs/video/hand-overs.md";

/// A row's cells: its number, then the hand-over, the writer, the reader, the wait, its
/// documentation, its test and what the reader gets when nothing landed.
const CELLS: usize = 8;

/// The cell of a row's documentation, which quotes the sentences.
const DOC: usize = 5;

/// The cell of a row's tests, which names them by their module paths.
const TESTS: usize = 6;

/// The comment markers a line of a source may start with, the longest first.
const MARKERS: [&str; 3] = ["//!", "///", "//"];

/// What a check of the table found.
#[derive(Debug)]
struct Checked {
    /// The rows read.
    rows: usize,
    /// The tests and the quotes' cuts checked.
    names: usize,
    /// Each test or cut the tree does not hold, and each row it could not read, by its row.
    misses: Vec<String>,
}

/// Checks `table`'s rows against `fns`, the tree's function names, and `text`, which answers the
/// text of a file a row names, as [`flat`] makes it, or none where the tree has no such file.
fn check(table: &str, fns: &BTreeSet<String>, text: &dyn Fn(&str) -> Option<String>) -> Checked {
    let mut rows = 0;
    let mut names = 0;
    let mut misses = Vec::new();
    for line in table.lines() {
        let Some(row) = number(line) else {
            continue;
        };
        rows += 1;
        let cells: Vec<&str> = line.trim().trim_matches('|').split('|').collect();
        if cells.len() != CELLS {
            let cells = cells.len();
            misses.push(format!("row {row}: {cells} cells, not {CELLS}"));
            continue;
        }
        for name in code_spans(cells[TESTS]) {
            if !is_test_path(name) {
                continue;
            }
            names += 1;
            let function = name.rsplit("::").next().unwrap_or(name);
            if !fns.contains(function) {
                misses.push(format!("row {row}: no function {name}"));
            }
        }
        // The quotes are the odd pieces between double quotes; each takes the file named last
        // before it, outside a quote.
        let mut file = None;
        for (i, piece) in cells[DOC].split('"').enumerate() {
            if i % 2 == 0 {
                for span in code_spans(piece) {
                    if span.ends_with(".rs") || span.ends_with(".md") {
                        file = Some(span);
                    }
                }
                continue;
            }
            let Some(path) = file else {
                misses.push(format!("row {row}: a quote with no file before it"));
                continue;
            };
            let Some(source) = text(path) else {
                misses.push(format!("row {row}: no file {path}"));
                continue;
            };
            for cut in piece.split("[...]") {
                let cut = words(cut);
                if cut.is_empty() {
                    continue;
                }
                names += 1;
                if !source.contains(&cut) {
                    misses.push(format!("row {row}: {path} holds no \"{cut}\""));
                }
            }
        }
    }
    Checked {
        rows,
        names,
        misses,
    }
}

/// The number of the table's row `line`, where it is one: a line that starts with a cell of
/// digits alone.
fn number(line: &str) -> Option<&str> {
    let first = line.strip_prefix("| ")?.split('|').next()?.trim();
    let digits = !first.is_empty() && first.bytes().all(|b| b.is_ascii_digit());
    digits.then_some(first)
}

/// The code spans of `cell`, the pieces between its backticks.
fn code_spans(cell: &str) -> impl Iterator<Item = &str> {
    cell.split('`').skip(1).step_by(2)
}

/// Whether `span` names a test by its module path: identifiers of lowercase letters, digits and
/// underscores, joined by `::`.
fn is_test_path(span: &str) -> bool {
    let identifier = |part: &str| {
        let word = |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_';
        !part.is_empty() && part.bytes().all(word)
    };
    span.contains("::") && span.split("::").all(identifier)
}

/// `text`'s words, one space between each.
fn words(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// `source` as one line of words: each line's comment marker (`//!`, `///`, `//`) cut, so that a
/// sentence a doc comment wraps reads whole.
fn flat(source: &str) -> String {
    let mut lines = Vec::new();
    for line in source.lines() {
        let line = line.trim();
        let uncommented = MARKERS.iter().find_map(|m| line.strip_prefix(*m));
        lines.push(uncommented.unwrap_or(line));
    }
    words(&lines.join(" "))
}

/// Adds the name of each function `source` defines to `fns`: each `fn` followed by a name and
/// then `(` or `<`.
fn functions(source: &str, fns: &mut BTreeSet<String>) {
    for (at, _) in source.match_indices("fn ") {
        let before = source[..at].bytes().next_back();
        if before.is_some_and(|b| b.is_ascii_alphanumeric() || b == b'_') {
            continue;
        }
        let rest = &source[at + 3..];
        let end = rest
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .unwrap_or(rest.len());
        if end > 0 && rest[end..].starts_with(['(', '<']) {
            fns.insert(rest[..end].to_owned());
        }
    }
}

/// The file a row names: under `docs/`, the repository's; else under `crates/`.
fn path_of(root: &Path, named: &str) -> PathBuf {
    if named.starts_with("docs/") {
        root.join(named)
    } else {
        root.join("crates").join(named)
    }
}

/// The table, against the tree at `root`.
fn check_tree(root: &Path) -> Checked {
    let table = read(&root.join(TABLE)).unwrap_or_default();
    let mut fns = BTreeSet::new();
    for file in walk(&root.join("crates"), &[".rs"]) {
        functions(&read(&file).unwrap_or_default(), &mut fns);
    }
    let text = |named: &str| read(&path_of(root, named)).ok().map(|t| flat(&t));
    check(&table, &fns, &text)
}

/// Each test the hand-over table names is a function of the tree's, and each sentence it quotes
/// is in the file it names: the table says what is true of the tree it ships in.
#[test]
fn the_hand_over_table_names_only_what_the_tree_holds() {
    let checked = check_tree(&repo_root());
    assert!(checked.rows > 0, "no rows in {TABLE}");
    assert!(checked.names > 0, "no tests or quotes in {TABLE}");
    assert_eq!(checked.misses, Vec::<String>::new(), "{TABLE}");
}

/// A row's test that no function names, a quote's cut its file does not hold (a sentence a doc
/// comment wraps holds whole), a file the tree does not hold and a row short of its cells are
/// each a miss; what the tree holds is none.
#[test]
fn a_row_misses_what_the_tree_does_not_hold() {
    let fns = BTreeSet::from(["a_test_there".to_owned()]);
    let file = "//! The wait\n//!   returns once the work is done. Then it is said written.\n";
    let text = |named: &str| (named == "a/src/b.rs").then(|| flat(file));
    let table = "\
| # | H | W | R | Wait | Doc | Test | None |
|---|---|---|---|---|---|---|---|
| 1 | h | w | r | x | `a/src/b.rs`: \"The wait returns once [...] it is said written.\" | `m::tests::a_test_there` | n |
| 2 | h | w | r | x | `a/src/b.rs`: \"The wait returns at once\" | `m::tests::a_test_gone`, `Not::a_test` | n |
| 3 | h | w | r | x | `a/src/c.rs`: \"Anything\" | None | n |
| 4 | h | w | r | x |
";
    let checked = check(table, &fns, &text);
    assert_eq!(checked.rows, 4);
    assert_eq!(checked.names, 5);
    assert_eq!(
        checked.misses,
        [
            "row 2: no function m::tests::a_test_gone",
            "row 2: a/src/b.rs holds no \"The wait returns at once\"",
            "row 3: no file a/src/c.rs",
            "row 4: 5 cells, not 8",
        ]
    );
}

/// A function is named where `fn` starts it, with its generics or its arguments after it.
#[test]
fn functions_are_named_where_they_are_defined() {
    let mut fns = BTreeSet::new();
    let source = "\
fn a_b() {}
pub(crate) fn c<T>(t: T) {}
let fn_d = 1; // no fn here
";
    functions(source, &mut fns);
    assert_eq!(fns, BTreeSet::from(["a_b".to_owned(), "c".to_owned()]));
}
