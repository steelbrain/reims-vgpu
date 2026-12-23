//! `cargo xtask codes`: the register of the degradation codes, `docs/degradation-codes.md`, read
//! from the library's sources; with `--check`, a failure where the committed register differs
//! from the one the tree gives, or where a count names its code in a shape the scanner cannot read.
//!
//! A code is what the library counts under (`reims_vgpu_vulkan::answer`'s `count_kind`,
//! `count_kind_by`, `count_kinds_as`, `count_made`, `count_gone`, `making_as`, `refusing_as`,
//! `live_now`, `Counter::new` and `Counter::each`, and the fields of a `MadeCodes` or of another
//! `...Codes` struct), and the counts line carries it. Each code argument of those calls is one of
//! the shapes the scanner reads, or the check refuses it, naming its file and line:
//! - a literal, `"rt-imports"`;
//! - a const or static, `IMPORTS_CODE`, `shapes::IN_PLACE`, `SPARES_DROPPED.1`, `CODES[at]`: the
//!   codes its value holds;
//! - a kind's code, `kind.code()` or `kind.codes().made`: the codes the arms of its type's `code`
//!   (or `codes`) function give, the type the parameter's or the impl's;
//! - a code made by a function, `why_code(PREFIX, why)`: the literals and consts its body names,
//!   and its `format!` templates, each `{piece}` the call's value of it or `<piece>`;
//! - a binding, `code`, `codes.made`, `self.reused`: traced to the parameter it is, its `let` or
//!   `for`, or the struct fields that set it;
//! - a macro's `concat!`, whose codes are its invocations'.
//!
//! A function whose parameter is a code argument passes a code on, as `counted(code, ..)` does:
//! each of its calls is read as a count call is, in every file, and refused the same way. Only a
//! call that is provably another function's of the name is left out: one its qualifier or the
//! file's `use` puts in another module that has a function of the name, or the file's own one.
//! A method that passes a code on is read at every `.name(` call, as the scanner knows no
//! receiver's type, and is refused where a function of the tree that is not of its own trait has
//! its name. `cargo xtask codes` lists the functions it found.
//!
//! The scanner reads the library's crates' `src` trees, leaving out what only a test build holds
//! (`#[cfg(test)]`, the `testkit` feature, `tests` and `testkit` directories, `tests.rs`, the files
//! of a module declared for a test build alone). It parses no Rust: it reads the text with
//! comments and string contents masked, by brackets and names. Each code's row carries the doc
//! comment where the code is declared: the const's (or that of the consts right above it, with no
//! blank line between), the enum variant's for a kind's arm, the field's and the kind's for a
//! macro's, the function's for a code it makes.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::Path;

use crate::util::{Res, read, rel, repo_root, walk, write_if_changed};

/// The register, from the repository's root.
pub const REGISTER: &str = "docs/degradation-codes.md";

/// The crates whose sources hold the library's codes.
const CRATES: [&str; 6] = [
    "reims-vgpu",
    "reims-vgpu-c",
    "reims-vgpu-graphics",
    "reims-vgpu-video",
    "reims-vgpu-vulkan",
    "reims-vgpu-window",
];

/// The file of the count API, whose own functions pass codes on to each other.
const API_HOME: &str = "crates/reims-vgpu-vulkan/src/answer.rs";

/// The fields of a `...Codes` struct that hold no code: `MadeCodes`' says how its kind is made.
const NO_CODES: [&str; 1] = ["addressed"];

/// The functions of [`API_HOME`] whose calls of the API are the API's own.
const API_OWN: [&str; 8] = [
    "count_kind",
    "count_kind_by",
    "count_made",
    "count_gone",
    "live_now",
    "each",
    "new",
    "degradation_counts",
];

/// The count API's calls, each with what its first argument holds; the longer of two names that
/// start alike first.
const API: [(&str, Takes); 10] = [
    ("count_kind_by", Takes::Code),
    ("count_kinds_as", Takes::Pairs),
    ("count_kind", Takes::Code),
    ("count_made", Takes::Code),
    ("count_gone", Takes::Code),
    ("making_as", Takes::Code),
    ("refusing_as", Takes::Code),
    ("live_now", Takes::Code),
    ("Counter::new", Takes::Code),
    ("Counter::each", Takes::Each),
];

/// What a count call's first argument holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Takes {
    /// A code.
    Code,
    /// A slice of `(code, count)` pairs.
    Pairs,
    /// An array of codes, or a const that is one.
    Each,
}

fn cmd_usage() -> String {
    "usage: cargo xtask codes [--check]".to_owned()
}

/// `cargo xtask codes [--check]`.
pub fn cmd_codes(args: &[String]) -> Res<bool> {
    let check = match args {
        [] => false,
        [flag] if flag == "--check" => true,
        _ => return Err(cmd_usage()),
    };
    let root = repo_root();
    let Scan {
        text,
        codes,
        refusals,
        wrappers,
    } = generate(&root)?;
    if !check {
        println!(
            "codes: {} functions pass a code on, each call's argument read as a count's:",
            wrappers.len()
        );
        for w in &wrappers {
            println!("  {w}");
        }
    }
    for r in &refusals {
        eprintln!("error: {r}");
    }
    if !refusals.is_empty() {
        eprintln!(
            "codes: {} code arguments in no shape the scanner reads (xtask/src/codes.rs): write \
             each as one, or teach the scanner the new shape",
            refusals.len()
        );
        return Ok(false);
    }
    let path = root.join(REGISTER);
    if check {
        let committed = read(&path).unwrap_or_default();
        return Ok(match stale(&committed, &text) {
            None => {
                println!(
                    "codes: ok ({REGISTER} is the tree's: {codes} codes, {} functions that pass \
                     a code on)",
                    wrappers.len()
                );
                true
            }
            Some(why) => {
                eprintln!("error: {REGISTER} is stale: {why}; `cargo xtask codes` writes it");
                false
            }
        });
    }
    if write_if_changed(&path, &text)? {
        println!("codes: wrote {REGISTER}, {codes} codes");
    } else {
        println!("codes: {REGISTER} unchanged, {codes} codes");
    }
    Ok(true)
}

/// What the scan of a tree gives.
struct Scan {
    /// The register's text.
    text: String,
    /// How many codes it holds.
    codes: usize,
    /// The code arguments refused, each with its file and line.
    refusals: Vec<String>,
    /// The functions that pass a parameter on as a code, each `file:line: name, its parameter`.
    wrappers: Vec<String>,
}

/// The scan of the tree at `root`.
fn generate(root: &Path) -> Res<Scan> {
    let mut sources = Vec::new();
    for krate in CRATES {
        let dir = root.join("crates").join(krate).join("src");
        for path in walk(&dir, &[".rs"]) {
            let name = rel(&path, root);
            if skipped(&name) {
                continue;
            }
            sources.push(Source::new(name, read(&path)?));
        }
    }
    sources.sort_by(|a, b| a.rel.cmp(&b.rel));
    let tree = Tree::new(library(sources));
    let mut register = Register::new(&tree);
    register.scan();
    Ok(Scan {
        text: render(&register.rows),
        codes: register.rows.len(),
        wrappers: register.wrapper_names(),
        refusals: register.refusals,
    })
}

/// `sources` but the files of the modules declared for a test build alone
/// ([`Source::test_mods`]), and those below them.
fn library(sources: Vec<Source>) -> Vec<Source> {
    let tests: Vec<String> = (sources.iter())
        .flat_map(|s| {
            let dir = module_dir(&s.rel);
            s.test_mods.iter().map(move |m| format!("{dir}/{m}"))
        })
        .collect();
    let test = |rel: &str| {
        (tests.iter()).any(|t| {
            rel.strip_prefix(t.as_str())
                .is_some_and(|rest| rest == ".rs" || rest.starts_with('/'))
        })
    };
    sources.into_iter().filter(|s| !test(&s.rel)).collect()
}

/// The directory of the files of the modules the file `rel` declares: its own for a `mod.rs`,
/// `lib.rs` or `main.rs`, else the one named as the file is.
fn module_dir(rel: &str) -> String {
    let (dir, file) = rel.rsplit_once('/').unwrap_or(("", rel));
    match file {
        "mod.rs" | "lib.rs" | "main.rs" => dir.to_owned(),
        _ => format!("{dir}/{}", file.strip_suffix(".rs").unwrap_or(file)),
    }
}

/// Whether the file at `name` is a test build's alone: under a `tests` or `testkit` directory, or
/// a `tests.rs` or `*_tests.rs`.
fn skipped(name: &str) -> bool {
    let parts: Vec<&str> = name.split('/').collect();
    let file = parts.last().copied().unwrap_or("");
    let dirs = parts.get(..parts.len().saturating_sub(1)).unwrap_or(&[]);
    dirs.iter().any(|d| *d == "tests" || *d == "testkit")
        || file == "tests.rs"
        || file.ends_with("_tests.rs")
}

/// Where `committed` first differs from `generated`, by line; `None` where they are equal.
fn stale(committed: &str, generated: &str) -> Option<String> {
    if committed == generated {
        return None;
    }
    let mut old = committed.lines();
    let mut new = generated.lines();
    let mut line = 1;
    loop {
        match (old.next(), new.next()) {
            (Some(a), Some(b)) if a == b => line += 1,
            (Some(a), Some(b)) => {
                return Some(format!(
                    "line {line} is `{}`, the tree's is `{}`",
                    short(a),
                    short(b)
                ));
            }
            (Some(a), None) => {
                return Some(format!("line {line}, `{}`, is not the tree's", short(a)));
            }
            (None, Some(b)) => return Some(format!("it ends before line {line}, `{}`", short(b))),
            (None, None) => return Some("its line ends differ".to_owned()),
        }
    }
}

/// `line` cut to 100 characters, for a message.
fn short(line: &str) -> String {
    let cut: String = line.chars().take(100).collect();
    if cut.len() < line.len() {
        format!("{cut}...")
    } else {
        cut
    }
}

// ---------------------------------------------------------------------------------------------
// Text

/// A byte that can be part of a name.
fn is_word(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// `text`'s words, one space between each.
fn words(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Whether `v` is a code: lowercase words of letters and digits joined by `-`, two at least.
fn is_code(v: &str) -> bool {
    let parts: Vec<&str> = v.split('-').collect();
    parts.len() >= 2
        && parts.iter().all(|p| {
            !p.is_empty()
                && p.bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
        })
}

/// Whether `v` is a name of lowercase letters, digits and `_`, not starting with a digit.
fn is_lower_name(v: &str) -> bool {
    let b = v.as_bytes();
    !b.is_empty()
        && (b[0].is_ascii_lowercase() || b[0] == b'_')
        && b.iter()
            .all(|&c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_')
}

/// Whether `v` is a const's name: an uppercase letter, then uppercase letters, digits and `_`.
fn is_upper_name(v: &str) -> bool {
    let b = v.as_bytes();
    !b.is_empty()
        && b[0].is_ascii_uppercase()
        && b.iter()
            .all(|&c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == b'_')
}

/// Whether `v` is a type's or a variant's name: an uppercase letter, then letters and digits.
fn is_type_name(v: &str) -> bool {
    let b = v.as_bytes();
    !b.is_empty() && b[0].is_ascii_uppercase() && b.iter().all(u8::is_ascii_alphanumeric)
}

/// The end of the name that starts at `at` in `code`.
fn word_end(code: &[u8], at: usize) -> usize {
    let mut j = at;
    while j < code.len() && is_word(code[j]) {
        j += 1;
    }
    j
}

/// The start of the name that ends at `end` in `code`.
fn word_start(code: &[u8], end: usize) -> usize {
    let mut j = end;
    while j > 0 && is_word(code[j - 1]) {
        j -= 1;
    }
    j
}

/// `at` past the whitespace there.
fn skip_ws(code: &[u8], at: usize) -> usize {
    let mut j = at;
    while j < code.len() && code[j].is_ascii_whitespace() {
        j += 1;
    }
    j
}

/// Whether the name `word` is at `at` in `code`, with no name character on either side.
fn word_at(code: &[u8], at: usize, word: &str) -> bool {
    code.get(at..at + word.len()) == Some(word.as_bytes())
        && (at == 0 || !is_word(code[at - 1]))
        && code.get(at + word.len()).is_none_or(|&b| !is_word(b))
}

/// Each position in `code[a..b]` where the name `word` stands alone.
fn words_at(code: &[u8], a: usize, b: usize, word: &str) -> Vec<usize> {
    let mut out = Vec::new();
    let w = word.as_bytes();
    if w.is_empty() || b < w.len() {
        return out;
    }
    let mut j = a;
    while j + w.len() <= b {
        if code[j..j + w.len()] == *w && word_at(code, j, word) {
            out.push(j);
            j += w.len();
        } else {
            j += 1;
        }
    }
    out
}

/// Whether the name `word` stands alone somewhere in `text`.
fn has_word(text: &str, word: &str) -> bool {
    !words_at(text.as_bytes(), 0, text.len(), word).is_empty()
}

/// The spans of `code[a..b]` between commas outside brackets, blank ones left out.
fn top_split(code: &[u8], a: usize, b: usize) -> Vec<(usize, usize)> {
    let mut parts = Vec::new();
    let mut depth = 0i32;
    let mut start = a;
    for (j, &c) in code.iter().enumerate().take(b.min(code.len())).skip(a) {
        match c {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth -= 1,
            b',' if depth == 0 => {
                parts.push((start, j));
                start = j + 1;
            }
            _ => {}
        }
    }
    parts.push((start, b.min(code.len())));
    parts.retain(|&(x, y)| code[x..y].iter().any(|c| !c.is_ascii_whitespace()));
    parts
}

/// The positions of `code`'s brackets, each opening one's closing one.
fn pairs_of(code: &[u8]) -> HashMap<usize, usize> {
    let mut stack = Vec::new();
    let mut pairs = HashMap::new();
    for (k, &c) in code.iter().enumerate() {
        match c {
            b'(' | b'[' | b'{' => stack.push(k),
            b')' | b']' | b'}' => {
                if let Some(o) = stack.pop() {
                    pairs.insert(o, k);
                }
            }
            _ => {}
        }
    }
    pairs
}

/// `src` with its comments blanked and its string and character literals' contents masked, each
/// byte where it was; and the value of each plain and raw string literal, by its first byte.
fn mask(src: &str) -> (Vec<u8>, BTreeMap<usize, String>) {
    let s = src.as_bytes();
    let n = s.len();
    let mut out = s.to_vec();
    let mut strings = BTreeMap::new();
    let blank = |out: &mut [u8], a: usize, b: usize, with: u8| {
        for c in &mut out[a..b.min(n)] {
            if *c != b'\n' {
                *c = with;
            }
        }
    };
    let mut i = 0;
    while i < n {
        let c = s[i];
        let after_word = i > 0 && is_word(s[i - 1]);
        if s[i..].starts_with(b"//") {
            let j = s[i..].iter().position(|&b| b == b'\n').map_or(n, |k| i + k);
            blank(&mut out, i, j, b' ');
            i = j;
        } else if s[i..].starts_with(b"/*") {
            let (mut depth, mut j) = (1, i + 2);
            while j < n && depth > 0 {
                if s[j..].starts_with(b"/*") {
                    depth += 1;
                    j += 2;
                } else if s[j..].starts_with(b"*/") {
                    depth -= 1;
                    j += 2;
                } else {
                    j += 1;
                }
            }
            blank(&mut out, i, j, b' ');
            i = j;
        } else if let Some((open, hashes)) = (!after_word).then(|| raw_open(s, i)).flatten() {
            let start = i + open;
            let mut close = vec![b'"'];
            close.extend(std::iter::repeat_n(b'#', hashes));
            let end = (start..n)
                .find(|&k| s[k..].starts_with(&close))
                .unwrap_or(n);
            if c == b'r' {
                strings.insert(i, src[start..end].to_owned());
            }
            blank(&mut out, start, end, b'_');
            i = end + 1 + hashes;
        } else if c == b'"' || (c == b'b' && !after_word && s[i..].starts_with(b"b\"")) {
            let start = i + if c == b'b' { 2 } else { 1 };
            let mut j = start;
            while j < n && s[j] != b'"' {
                j += if s[j] == b'\\' { 2 } else { 1 };
            }
            let j = j.min(n);
            if c == b'"' {
                strings.insert(i, src[start..j].to_owned());
            }
            blank(&mut out, start, j, b'_');
            i = j + 1;
        } else if c == b'\'' {
            match char_literal(src, i) {
                Some(len) => {
                    blank(&mut out, i + 1, i + len - 1, b'_');
                    i += len;
                }
                None => i += 1,
            }
        } else {
            i += 1;
        }
    }
    (out, strings)
}

/// A raw string literal's opening at `i` (`r"`, `r#"`, `br"`, ...): its length and the number of
/// its `#`s.
fn raw_open(s: &[u8], i: usize) -> Option<(usize, usize)> {
    let mut j = i;
    if s.get(j) == Some(&b'b') {
        j += 1;
    }
    if s.get(j) != Some(&b'r') {
        return None;
    }
    j += 1;
    let hashes = s[j..].iter().take_while(|&&b| b == b'#').count();
    j += hashes;
    (s.get(j) == Some(&b'"')).then_some((j + 1 - i, hashes))
}

/// The length of the character literal at `i` (`'a'`, `'\n'`, `'\x41'`, `'\u{e9}'`), where one
/// is there: a lifetime is none.
fn char_literal(src: &str, i: usize) -> Option<usize> {
    let s = src.as_bytes();
    let mut j = i + 1;
    if s.get(j) == Some(&b'\\') {
        j += 1;
        if s.get(j) == Some(&b'x')
            && s.get(j + 1..j + 3)
                .is_some_and(|h| h.iter().all(u8::is_ascii_hexdigit))
        {
            j += 3;
        } else if s.get(j) == Some(&b'u') && s.get(j + 1) == Some(&b'{') {
            let hex = s[j + 2..]
                .iter()
                .take_while(|b| b.is_ascii_hexdigit())
                .count();
            if hex == 0 || s.get(j + 2 + hex) != Some(&b'}') {
                return None;
            }
            j += 3 + hex;
        } else {
            j += src.get(j..)?.chars().next()?.len_utf8();
        }
    } else {
        let ch = src.get(j..)?.chars().next()?;
        if ch == '\\' || ch == '\'' || ch == '\n' {
            return None;
        }
        j += ch.len_utf8();
    }
    (s.get(j) == Some(&b'\'')).then_some(j + 1 - i)
}

/// Whether a `cfg` predicate holds only in a test build: `test`, the `testkit` feature, an
/// `all(..)` with one of them, or an `any(..)` of only them.
fn test_only(pred: &str) -> bool {
    let pred = pred.trim();
    for (op, all) in [("all", Some(true)), ("any", Some(false)), ("not", None)] {
        let Some(rest) = pred.strip_prefix(op) else {
            continue;
        };
        let rest = rest.trim_start();
        let Some(inner) = rest.strip_prefix('(').and_then(|r| r.strip_suffix(')')) else {
            continue;
        };
        let parts: Vec<&str> = top_split(inner.as_bytes(), 0, inner.len())
            .into_iter()
            .map(|(a, b)| &inner[a..b])
            .collect();
        return match all {
            Some(true) => parts.iter().any(|p| test_only(p)),
            Some(false) => !parts.is_empty() && parts.iter().all(|p| test_only(p)),
            None => false,
        };
    }
    if pred == "test" {
        return true;
    }
    let Some(rest) = pred.strip_prefix("feature") else {
        return false;
    };
    let Some(rest) = rest.trim_start().strip_prefix('=') else {
        return false;
    };
    rest.trim_start() == "\"testkit\""
}

/// A file of the library's.
struct Source {
    /// Its path, from the repository's root.
    rel: String,
    /// Its text.
    src: String,
    /// Its text masked ([`mask`]), what only a test build holds blanked.
    code: Vec<u8>,
    /// Its brackets' pairs ([`pairs_of`]).
    pairs: HashMap<usize, usize>,
    /// Its string literals' values, by their first byte, those of a test build's alone left out.
    strings: BTreeMap<usize, String>,
    /// Each line's first byte.
    starts: Vec<usize>,
    /// The modules it declares for a test build alone, `#[cfg(test)] mod name;`, by name.
    test_mods: Vec<String>,
}

impl Source {
    fn new(rel: String, src: String) -> Source {
        let (masked, mut strings) = mask(&src);
        let pairs = pairs_of(&masked);
        let code = cut_tests(&src, &masked, &pairs);
        let (built, tests) = mod_files(&masked, &code);
        let test_mods = tests.into_iter().filter(|m| !built.contains(m)).collect();
        strings.retain(|&at, _| matches!(code.get(at), Some(b'"' | b'r')));
        let starts = std::iter::once(0)
            .chain(src.match_indices('\n').map(|(k, _)| k + 1))
            .collect();
        Source {
            rel,
            src,
            code,
            pairs,
            strings,
            starts,
            test_mods,
        }
    }

    /// The closing bracket of the one at `at`, or the end where none closes it.
    fn close(&self, at: usize) -> usize {
        self.pairs.get(&at).copied().unwrap_or(self.code.len())
    }

    /// The masked text of `a..b`.
    fn text(&self, a: usize, b: usize) -> String {
        String::from_utf8_lossy(&self.code[a.min(self.code.len())..b.min(self.code.len())])
            .into_owned()
    }

    /// The text of the 0-based line `i`.
    fn line_text(&self, i: usize) -> &str {
        let start = self.starts.get(i).copied().unwrap_or(self.src.len());
        let end = self.starts.get(i + 1).map_or(self.src.len(), |e| e - 1);
        self.src.get(start..end.max(start)).unwrap_or("")
    }

    /// The 1-based line of `at`.
    fn line(&self, at: usize) -> usize {
        self.starts.partition_point(|&s| s <= at)
    }

    /// The literal that starts at `at`.
    fn literal(&self, at: usize) -> Option<&str> {
        self.strings.get(&at).map(String::as_str)
    }

    /// The literals that start in `a..b`, in order.
    fn literals(&self, a: usize, b: usize) -> Vec<(usize, String)> {
        (self.strings.range(a..b.max(a)))
            .map(|(&k, v)| (k, v.clone()))
            .collect()
    }

    /// The first non-blank byte of `a..b`.
    fn lead(&self, a: usize, b: usize) -> usize {
        (a..b.min(self.code.len()))
            .find(|&k| !self.code[k].is_ascii_whitespace())
            .unwrap_or(b)
    }

    /// The `///` doc of the item whose line holds `at`; an item with none takes that of the lines
    /// right above it, with no blank line between them.
    fn doc(&self, at: usize) -> String {
        let mut doc: Vec<&str> = Vec::new();
        let mut k = self.line(at).checked_sub(2);
        while let Some(i) = k {
            let t = self.line_text(i).trim();
            let kept =
                t.starts_with("#[") || (doc.is_empty() && !t.is_empty() && !t.starts_with("//"));
            if let Some(d) = t.strip_prefix("///") {
                doc.insert(0, d.trim());
            } else if !kept {
                break;
            }
            k = i.checked_sub(1);
        }
        words(&doc.join(" "))
    }
}

/// `code` with each item that only a test build holds blanked: the item after a `#[cfg(..)]`
/// whose predicate is a test's alone ([`test_only`]).
fn cut_tests(src: &str, code: &[u8], pairs: &HashMap<usize, usize>) -> Vec<u8> {
    let mut out = code.to_vec();
    let n = code.len();
    let close = |at: usize| pairs.get(&at).copied().unwrap_or(n);
    let mut from = 0;
    while let Some(k) = find(code, from, b"#[cfg(") {
        from = k + 1;
        let o = k + 5;
        let c = close(o);
        if !test_only(src.get(o + 1..c).unwrap_or("")) {
            continue;
        }
        let mut j = c + 2;
        while j < n {
            match code[j] {
                b'{' => {
                    j = close(j) + 1;
                    let rest = skip_ws(code, j);
                    if matches!(code.get(rest), Some(b';' | b',')) {
                        j = rest + 1;
                    }
                    break;
                }
                b';' | b',' => {
                    j += 1;
                    break;
                }
                b')' | b']' | b'}' => break,
                b'(' | b'[' => j = close(j) + 1,
                _ => j += 1,
            }
        }
        for b in &mut out[k..j.min(n)] {
            if *b != b'\n' {
                *b = b' ';
            }
        }
    }
    out
}

/// The modules `masked` declares from files, `mod name;`, by name: those `code` (`masked` with what
/// only a test build holds blanked) keeps, and those it blanked.
fn mod_files(masked: &[u8], code: &[u8]) -> (Vec<String>, Vec<String>) {
    let mut built = Vec::new();
    let mut tests = Vec::new();
    for k in words_at(masked, 0, masked.len(), "mod") {
        let a = skip_ws(masked, k + 3);
        let e = word_end(masked, a);
        if e == a || masked.get(skip_ws(masked, e)) != Some(&b';') {
            continue;
        }
        let name = String::from_utf8_lossy(&masked[a..e]).into_owned();
        if code[k] == b' ' {
            tests.push(name);
        } else {
            built.push(name);
        }
    }
    (built, tests)
}

/// The first `pat` in `code` at or after `from`.
fn find(code: &[u8], from: usize, pat: &[u8]) -> Option<usize> {
    if pat.is_empty() || from >= code.len() {
        return None;
    }
    code[from..]
        .windows(pat.len())
        .position(|w| w == pat)
        .map(|k| from + k)
}

// ---------------------------------------------------------------------------------------------
// The tree's items and functions

/// A const or static.
struct Item {
    /// Its file, an index into the tree's sources.
    src: usize,
    /// Its `const` or `static`.
    at: usize,
    /// Its value.
    init: (usize, usize),
}

/// A function.
struct Func {
    src: usize,
    name: String,
    /// Its `fn`.
    at: usize,
    /// Its parameters: each pattern, `self` for a receiver, and its type.
    params: Vec<(String, String)>,
    /// What follows its parameters up to its body: its return type.
    ret: String,
    /// Its body, braces included; none for a declaration.
    body: Option<(usize, usize)>,
    /// The type of the impl it is in, or the trait that declares it.
    imp: Option<String>,
    /// The trait it is a method of: its impl's, or the one that declares it.
    of: Option<String>,
}

impl Func {
    /// Its parameters past its receiver.
    fn args(&self) -> impl Iterator<Item = &(String, String)> {
        self.params
            .iter()
            .filter(|(name, _)| !name.ends_with("self"))
    }

    /// Whether it takes a receiver.
    fn method(&self) -> bool {
        self.params.iter().any(|(name, _)| name.ends_with("self"))
    }

    /// Whether it gives a code: a body, and a return type that names `&'static str` or a
    /// `...Codes` struct.
    fn makes_codes(&self) -> bool {
        self.body.is_some() && (self.ret.contains("&'static str") || has_codes_type(&self.ret))
    }
}

/// Whether `ty` names a type whose name ends in `Codes`.
fn has_codes_type(ty: &str) -> bool {
    let b = ty.as_bytes();
    words_at_end(b, "Codes")
}

/// Whether `text` has `suffix` at the end of a name.
fn words_at_end(b: &[u8], suffix: &str) -> bool {
    let w = suffix.as_bytes();
    (0..b.len().saturating_sub(w.len() - 1))
        .any(|j| b[j..].starts_with(w) && b.get(j + w.len()).is_none_or(|&c| !is_word(c)))
}

/// Whether a parameter's type carries a code: `&str`, `&'static str` or a `...Codes` struct.
fn codeish(ty: &str) -> bool {
    let t = ty.as_bytes();
    let mut j = 0;
    while let Some(k) = find(t, j, b"&") {
        j = k + 1;
        let mut r = skip_ws(t, k + 1);
        if t[r..].starts_with(b"'static") {
            let after = r + "'static".len();
            if t.get(after).is_some_and(|b| b.is_ascii_whitespace()) {
                r = skip_ws(t, after);
            }
        }
        if word_at(t, r, "str") {
            return true;
        }
    }
    has_codes_type(ty)
}

/// The library's sources, their consts and statics by name, and their functions.
struct Tree {
    srcs: Vec<Source>,
    items: HashMap<String, Vec<Item>>,
    fns: Vec<Func>,
    by_name: HashMap<String, Vec<usize>>,
    by_src: HashMap<usize, Vec<usize>>,
}

impl Tree {
    fn new(srcs: Vec<Source>) -> Tree {
        let mut items: HashMap<String, Vec<Item>> = HashMap::new();
        let mut fns = Vec::new();
        for (i, s) in srcs.iter().enumerate() {
            read_items(i, s, &mut items);
            read_fns(i, s, &mut fns);
        }
        let mut by_name: HashMap<String, Vec<usize>> = HashMap::new();
        let mut by_src: HashMap<usize, Vec<usize>> = HashMap::new();
        for (k, f) in fns.iter().enumerate() {
            by_name.entry(f.name.clone()).or_default().push(k);
            if f.body.is_some() {
                by_src.entry(f.src).or_default().push(k);
            }
        }
        Tree {
            srcs,
            items,
            fns,
            by_name,
            by_src,
        }
    }

    /// The innermost function whose body holds `at` in source `s`.
    fn enclosing(&self, s: usize, at: usize) -> Option<usize> {
        let mut best: Option<(usize, usize)> = None;
        for &k in self.by_src.get(&s).map_or(&[][..], Vec::as_slice) {
            if let Some((a, b)) = self.fns[k].body
                && a <= at
                && at <= b
                && best.is_none_or(|(ba, _)| a > ba)
            {
                best = Some((a, k));
            }
        }
        best.map(|(_, k)| k)
    }

    /// The consts and statics named `name` that a use in source `s` can mean: its own file's,
    /// else those of the module `qual` names last, else every one.
    fn item(&self, name: &str, s: usize, qual: &str) -> Vec<&Item> {
        let found: Vec<&Item> = self
            .items
            .get(name)
            .map(|v| v.iter().collect())
            .unwrap_or_default();
        let same: Vec<&Item> = found.iter().copied().filter(|i| i.src == s).collect();
        if !same.is_empty() {
            return same;
        }
        if !qual.is_empty() {
            let stem = qual.rsplit("::").next().unwrap_or("");
            let end = format!("/{stem}.rs");
            let named: Vec<&Item> = (found.iter().copied())
                .filter(|i| self.srcs[i.src].rel.ends_with(&end))
                .collect();
            if !named.is_empty() {
                return named;
            }
        }
        found
    }

    /// The functions named `name` that give a code.
    fn makers(&self, name: &str) -> Vec<usize> {
        (self.by_name.get(name).map_or(&[][..], Vec::as_slice).iter())
            .copied()
            .filter(|&k| self.fns[k].makes_codes())
            .collect()
    }
}

/// Reads the consts and statics of source `si` into `items`.
fn read_items(si: usize, s: &Source, items: &mut HashMap<String, Vec<Item>>) {
    let code = &s.code;
    let n = code.len();
    for keyword in ["const", "static"] {
        for at in words_at(code, 0, n, keyword) {
            let before = code[..at].iter().rposition(|b| !b.is_ascii_whitespace());
            if before.is_some_and(|k| matches!(code[k], b'<' | b',')) {
                continue; // a const generic parameter
            }
            let name_at = skip_ws(code, at + keyword.len());
            if name_at == at + keyword.len() {
                continue;
            }
            let name_end = word_end(code, name_at);
            let name = String::from_utf8_lossy(&code[name_at..name_end]).into_owned();
            if !is_upper_name(&name) || code.get(skip_ws(code, name_end)) != Some(&b':') {
                continue;
            }
            let mut j = skip_ws(code, name_end) + 1;
            while j < n && !matches!(code[j], b'=' | b';') {
                if matches!(code[j], b'(' | b'[' | b'{') {
                    j = s.close(j);
                }
                j += 1;
            }
            if j >= n || code[j] != b'=' {
                continue;
            }
            let mut k = j + 1;
            while k < n && code[k] != b';' {
                if matches!(code[k], b'(' | b'[' | b'{') {
                    k = s.close(k);
                }
                k += 1;
            }
            items.entry(name).or_default().push(Item {
                src: si,
                at,
                init: (j + 1, k.min(n)),
            });
        }
    }
    for v in items.values_mut() {
        v.sort_by_key(|i| (i.src, i.at));
    }
}

/// Reads the functions of source `si` into `fns`, each with the impl it is in.
fn read_fns(si: usize, s: &Source, fns: &mut Vec<Func>) {
    let code = &s.code;
    let n = code.len();
    let mut impls = Vec::new();
    for at in words_at(code, 0, n, "impl") {
        let mut j = at + 4;
        while j < n && !matches!(code[j], b'{' | b';') {
            if matches!(code[j], b'(' | b'[') {
                j = s.close(j);
            }
            j += 1;
        }
        if j >= n || code[j] != b'{' {
            continue;
        }
        let head = s.text(at + 4, j);
        impls.push((j, s.close(j), impl_type(&head), impl_trait(&head)));
    }
    for at in words_at(code, 0, n, "trait") {
        let name_at = skip_ws(code, at + 5);
        let name_end = word_end(code, name_at);
        let Some(o) = find(code, name_end, b"{") else {
            continue;
        };
        if name_end == name_at || code[name_end..o].contains(&b';') {
            continue;
        }
        let name = String::from_utf8_lossy(&code[name_at..name_end]).into_owned();
        impls.push((o, s.close(o), name.clone(), Some(name)));
    }
    for at in words_at(code, 0, n, "fn") {
        let name_at = skip_ws(code, at + 2);
        if name_at == at + 2 {
            continue;
        }
        let name_end = word_end(code, name_at);
        let name = String::from_utf8_lossy(&code[name_at..name_end]).into_owned();
        if !is_lower_name(&name) {
            continue;
        }
        let mut p0 = skip_ws(code, name_end);
        if code.get(p0) == Some(&b'<') {
            let Some(paren) = find(code, p0, b"(") else {
                continue;
            };
            if code[p0..paren].trim_ascii_end().last() != Some(&b'>') {
                continue;
            }
            p0 = paren;
        }
        if code.get(p0) != Some(&b'(') {
            continue;
        }
        let p1 = s.close(p0);
        let mut j = p1 + 1;
        while j < n && !matches!(code[j], b'{' | b';') {
            if matches!(code[j], b'(' | b'[') {
                j = s.close(j);
            }
            j += 1;
        }
        let body = (j < n && code[j] == b'{').then(|| (j, s.close(j)));
        let params = (top_split(code, p0 + 1, p1).into_iter())
            .map(|(a, b)| {
                let text = s.text(a, b);
                let (name, ty) = text.split_once(':').unwrap_or((text.as_str(), ""));
                let name = words(name).replace("mut ", "").replace('&', "");
                (name.trim().to_owned(), words(ty))
            })
            .collect();
        let inside = (impls.iter().rev()).find(|&&(o, c, _, _)| o < at && at < c);
        fns.push(Func {
            src: si,
            name,
            at,
            params,
            ret: words(&s.text(p1 + 1, j)),
            body,
            imp: inside.map(|(_, _, ty, _)| ty.clone()),
            of: inside.and_then(|(_, _, _, tr)| tr.clone()),
        });
    }
}

/// The type an impl's head (what lies between `impl` and its `{`) is for: its last path segment,
/// generics left out.
fn impl_type(head: &str) -> String {
    let mut ty = head.rsplit(" for ").next().unwrap_or(head);
    if !head.contains(" for ")
        && let Some(rest) = ty.trim_start().strip_prefix('<')
        && let Some((_, r)) = rest.split_once('>')
    {
        ty = r;
    }
    let ty = ty.split('<').next().unwrap_or("");
    ty.trim()
        .rsplit("::")
        .next()
        .unwrap_or("")
        .trim()
        .to_owned()
}

/// The trait an impl's head is of, `Trait` of `<T> a::Trait<T> for Type`: none for an inherent
/// impl.
fn impl_trait(head: &str) -> Option<String> {
    let (before, _) = head.split_once(" for ")?;
    let mut tr = before.trim();
    if let Some(rest) = tr.strip_prefix('<')
        && let Some((_, r)) = rest.split_once('>')
    {
        tr = r.trim();
    }
    let tr = tr.split('<').next().unwrap_or("");
    Some(tr.rsplit("::").next().unwrap_or("").trim().to_owned())
}

/// The module a file is: its name, or its directory's for a `mod.rs`.
fn module_stem(rel: &str) -> &str {
    let mut parts = rel.rsplit('/');
    let file = parts.next().unwrap_or("");
    if file == "mod.rs" {
        parts.next().unwrap_or("")
    } else {
        file.strip_suffix(".rs").unwrap_or(file)
    }
}

// ---------------------------------------------------------------------------------------------
// Shapes of a code argument

/// A const's use, `a::B.c[d]`: the path before it and its name.
fn path_up(text: &str) -> Option<(String, String)> {
    let t = text.strip_prefix('&').unwrap_or(text).as_bytes();
    let mut j = 0;
    let mut qual = String::new();
    loop {
        let e = word_end(t, j);
        if e == j || !(t[j].is_ascii_alphabetic() || t[j] == b'_') {
            return None;
        }
        let name = String::from_utf8_lossy(&t[j..e]).into_owned();
        if t[e..].starts_with(b"::") {
            qual.push_str(&name);
            qual.push_str("::");
            j = e + 2;
            continue;
        }
        if !is_upper_name(&name) || !suffixes(&t[e..]) {
            return None;
        }
        return Some((qual, name));
    }
}

/// Whether `t` is only `.field`s, `.0`s and `[index]`es.
fn suffixes(t: &[u8]) -> bool {
    let mut j = 0;
    while j < t.len() {
        match t[j] {
            b'.' => {
                let e = (j + 1..t.len())
                    .find(|&k| {
                        !(t[k].is_ascii_lowercase() || t[k].is_ascii_digit() || t[k] == b'_')
                    })
                    .unwrap_or(t.len());
                if e == j + 1 {
                    return false;
                }
                j = e;
            }
            b'[' => match t[j + 1..].iter().position(|&b| b == b']') {
                Some(k) => j = j + 2 + k,
                None => return false,
            },
            _ => return false,
        }
    }
    true
}

/// A binding's use, `code`, `codes.made`, `self.codes.dropped`: its head (`self.codes` for a
/// field of `self`, else the name).
fn path_low(text: &str) -> Option<String> {
    let t = text.strip_prefix('&').unwrap_or(text);
    let b = t.as_bytes();
    let head = |at: usize| {
        let e = word_end(b, at);
        (e > at && is_lower_name(&t[at..e])).then_some(e)
    };
    if let Some(rest) = t.strip_prefix("self.")
        && let Some(e) = head(5)
        && !rest.is_empty()
        && suffixes(&b[e..])
    {
        return Some(t[..e].to_owned());
    }
    let e = head(0)?;
    suffixes(&b[e..]).then(|| t[..e].to_owned())
}

/// A kind's code, `kind.code()` or `kind.codes().made`: the receiver, and `code` or `codes`.
fn kind_code(text: &str) -> Option<(String, &'static str)> {
    let t = text.strip_prefix('&').unwrap_or(text);
    let b = t.as_bytes();
    for i in (0..b.len()).rev() {
        for which in ["code", "codes"] {
            let call = format!(".{which}()");
            if b[i..].starts_with(call.as_bytes()) && only_fields(&b[i + call.len()..]) {
                return Some((t[..i].to_owned(), which));
            }
        }
    }
    None
}

/// Whether `t` is only `.field`s.
fn only_fields(t: &[u8]) -> bool {
    !t.contains(&b'[') && suffixes(t)
}

/// A call, `a::b(`: the function's name.
fn call_name(text: &str) -> Option<String> {
    let t = text.as_bytes();
    let mut j = 0;
    loop {
        let e = word_end(t, j);
        if e == j || !(t[j].is_ascii_alphabetic() || t[j] == b'_') {
            return None;
        }
        if t[e..].starts_with(b"::") {
            j = e + 2;
            continue;
        }
        let name = &text[j..e];
        return (is_lower_name(name) && t.get(skip_ws(t, e)) == Some(&b'('))
            .then(|| name.to_owned());
    }
}

// ---------------------------------------------------------------------------------------------
// The register

/// A code's declarations: each file, line and doc.
type Rows = BTreeMap<String, BTreeSet<(String, usize, String)>>;

/// The scan of the tree: the codes found, and the code arguments refused.
struct Register<'t> {
    t: &'t Tree,
    rows: Rows,
    refusals: Vec<String>,
    seen: HashSet<String>,
    wrapped: HashSet<(usize, usize)>,
    /// The functions that pass a parameter on as a code, each with that parameter's index, in
    /// the order found.
    wrappers: Vec<(usize, usize)>,
}

impl<'t> Register<'t> {
    fn new(t: &'t Tree) -> Register<'t> {
        Register {
            t,
            rows: BTreeMap::new(),
            refusals: Vec::new(),
            seen: HashSet::new(),
            wrapped: HashSet::new(),
            wrappers: Vec::new(),
        }
    }

    fn add(&mut self, code: &str, s: usize, at: usize, doc: &str) {
        let src = &self.t.srcs[s];
        (self.rows.entry(code.to_owned()).or_default()).insert((
            src.rel.clone(),
            src.line(at),
            doc.to_owned(),
        ));
    }

    fn refuse(&mut self, s: usize, at: usize, via: &str, text: &str, why: &str) {
        let src = &self.t.srcs[s];
        self.refusals.push(format!(
            "{}:{}: {via}: `{text}` {why}",
            src.rel,
            src.line(at)
        ));
    }

    /// The functions that pass a code on, sorted: `file:line: name, its parameter`, the name its
    /// impl's type's where it has one.
    fn wrapper_names(&self) -> Vec<String> {
        let t = self.t;
        let mut out: Vec<(String, usize, String)> = (self.wrappers.iter())
            .map(|&(f, i)| {
                let func = &t.fns[f];
                let src = &t.srcs[func.src];
                let param = func.args().nth(i).map_or("", |(name, _)| name.as_str());
                let name = match &func.imp {
                    Some(imp) => format!("{imp}::{}", func.name),
                    None => func.name.clone(),
                };
                let line = src.line(func.at);
                let text = format!("{}:{line}: {name}, its `{param}`", src.rel);
                (src.rel.clone(), func.at, text)
            })
            .collect();
        out.sort();
        out.into_iter().map(|(_, _, line)| line).collect()
    }

    /// The doc of function `f`, or none.
    fn fn_doc(&self, f: Option<usize>) -> String {
        f.map(|k| self.t.srcs[self.t.fns[k].src].doc(self.t.fns[k].at))
            .unwrap_or_default()
    }

    /// Reads every count call's code arguments, and the codes the counts line names itself.
    fn scan(&mut self) {
        let t = self.t;
        for (si, s) in t.srcs.iter().enumerate() {
            let code = &s.code;
            let mut j = 0;
            while j < code.len() {
                let at = j;
                let Some((name, takes, o)) = api_call(code, at) else {
                    j += 1;
                    continue;
                };
                j = o + 1;
                if defined_here(code, at) {
                    continue;
                }
                let f = t.enclosing(si, o);
                if s.rel == API_HOME && f.is_none_or(|k| API_OWN.contains(&t.fns[k].name.as_str()))
                {
                    continue;
                }
                let args = top_split(code, o + 1, s.close(o));
                let Some(&(a, b)) = args.first() else {
                    continue; // another type's `new()`, of no code
                };
                match takes {
                    Takes::Code => self.argument(si, a, b, f, name),
                    Takes::Pairs => self.pairs(si, a, b, f, name),
                    Takes::Each => self.each(si, a, b, f, name),
                }
            }
            for at in codes_structs(code) {
                let o = skip_ws(code, word_end(code, at));
                let f = t.enclosing(si, at);
                let name = s.text(at, word_end(code, at)) + " field";
                for (a, b) in top_split(code, o + 1, s.close(o)) {
                    let Some(k) = (a..b).find(|&k| code[k] == b':') else {
                        continue;
                    };
                    let field = s.text(a, k);
                    if code.get(k + 1) == Some(&b':') || NO_CODES.contains(&field.trim()) {
                        continue;
                    }
                    self.argument(si, k + 1, b, f, &name);
                }
            }
        }
        for (si, s) in t.srcs.iter().enumerate() {
            if s.rel != API_HOME {
                continue;
            }
            for &k in t.by_src.get(&si).map_or(&[][..], Vec::as_slice) {
                let f = &t.fns[k];
                let Some((a, b)) = f.body.filter(|_| f.name == "degradation_counts") else {
                    continue;
                };
                let doc = s.doc(f.at);
                for (at, v) in s.literals(a, b) {
                    if is_code(&v) {
                        self.add(&v, si, at, &doc);
                    }
                }
            }
        }
    }

    /// The pairs of a `count_kinds_as(&[(code, n), ...])`.
    fn pairs(&mut self, s: usize, a: usize, b: usize, f: Option<usize>, via: &str) {
        let src = &self.t.srcs[s];
        let Some(o) = (a..b).find(|&k| src.code[k] == b'[') else {
            let text = words(&src.text(a, b));
            return self.refuse(s, a, via, &text, "is no slice of (code, count)");
        };
        for (x, y) in top_split(&src.code, o + 1, src.close(o)) {
            let p = src.lead(x, y);
            if src.code.get(p) != Some(&b'(') {
                let text = words(&src.text(x, y));
                self.refuse(s, x, via, &text, "is no (code, count)");
                continue;
            }
            if let Some(&(pa, pb)) = top_split(&src.code, p + 1, src.close(p)).first() {
                self.argument(s, pa, pb, f, via);
            }
        }
    }

    /// The codes of a `Counter::each([...])` or `Counter::each(CODES)`.
    fn each(&mut self, s: usize, a: usize, b: usize, f: Option<usize>, via: &str) {
        let src = &self.t.srcs[s];
        let p = src.lead(a, b);
        if src.code.get(p) == Some(&b'[') {
            for (x, y) in top_split(&src.code, p + 1, src.close(p)) {
                self.argument(s, x, y, f, via);
            }
        } else {
            self.argument(s, a, b, f, via);
        }
    }

    /// A code argument of the count API: of a shape the scanner reads, or refused.
    fn argument(&mut self, s: usize, a: usize, b: usize, f: Option<usize>, via: &str) {
        let t = self.t;
        let src = &t.srcs[s];
        let text = words(&src.text(a, b));
        let doc = self.fn_doc(f);
        let lead = src.lead(a, b);
        if text.starts_with('"')
            && let Some(lit) = src.literal(lead)
        {
            if is_code(lit) {
                let lit = lit.to_owned();
                return self.add(&lit, s, lead, &doc);
            }
            let shown = words(src.src.get(a..b).unwrap_or(""));
            return self.refuse(s, a, via, &shown, "is not a code");
        }
        if let Some((qual, name)) = path_up(&text) {
            let items = t.item(&name, s, qual.trim_end_matches(':'));
            if items.is_empty() {
                return self.refuse(s, a, via, &text, "names no const or static");
            }
            for i in items {
                let doc = t.srcs[i.src].doc(i.at);
                self.collect(
                    i.src,
                    i.init.0,
                    i.init.1,
                    None,
                    &doc,
                    false,
                    &BTreeMap::new(),
                );
            }
            return self.collect(s, a, b, f, &doc, true, &BTreeMap::new());
        }
        if let Some((receiver, which)) = kind_code(&text) {
            return self.kind_codes(s, f, &receiver, which);
        }
        if let Some(name) = call_name(&text)
            && !t.makers(&name).is_empty()
        {
            return self.collect(s, a, b, f, &doc, true, &BTreeMap::new());
        }
        if text.starts_with("concat!(") && f.is_none() {
            return; // a macro's: its codes are its invocations' (`macro_codes`)
        }
        if let Some(head) = path_low(&text) {
            if let Some(k) = f
                && self.binding(s, a, k, &head, true)
            {
                return;
            }
            return self.refuse(s, a, via, &text, "is bound nowhere the scanner reads");
        }
        self.refuse(s, a, via, &text, "is no shape of a code the scanner reads");
    }

    /// The codes the expression `a..b` of source `s` holds: its literals (but a macro's
    /// arguments, a `format!` template's made into codes), the consts and statics it names, its
    /// kinds' codes, the codes its calls of functions that make them give (`calls`), and the
    /// binding it starts with. `subs` are the values of a function's parameters for its templates.
    #[expect(
        clippy::too_many_arguments,
        reason = "the expression, where it is, and what its codes are read with"
    )]
    fn collect(
        &mut self,
        s: usize,
        a: usize,
        b: usize,
        f: Option<usize>,
        doc: &str,
        calls: bool,
        subs: &BTreeMap<String, BTreeSet<String>>,
    ) {
        let key = format!("{s}:{a}:{b}:{subs:?}");
        if !self.seen.insert(key) {
            return;
        }
        let t = self.t;
        let src = &t.srcs[s];
        let code = &src.code;
        let b = b.min(code.len());
        let mut given: Vec<(usize, usize)> = Vec::new();
        if calls {
            for (at, name) in lower_calls(code, a, b) {
                let o = skip_ws(code, at + name.len());
                let makers = t.makers(&name);
                let here: Vec<usize> = (makers.iter().copied())
                    .filter(|&k| t.fns[k].src == s)
                    .collect();
                for &k in if here.is_empty() { &makers } else { &here } {
                    self.maker(k, s, o, f);
                }
                if !makers.is_empty() {
                    given.push((o, src.close(o)));
                }
            }
        }
        let macros = macro_calls(code, a, b, src);
        for (at, v) in src.literals(a, b) {
            if given.iter().any(|&(o, c)| o < at && at < c) {
                continue;
            }
            let inside: Vec<&(usize, usize, String)> = macros
                .iter()
                .filter(|(o, c, _)| *o < at && at < *c)
                .collect();
            if inside.iter().any(|(_, _, m)| m == "format") {
                let opens = |(o, _, m): &&(usize, usize, String)| {
                    m == "format" && code[o + 1..at].iter().all(u8::is_ascii_whitespace)
                };
                if inside.iter().any(opens) {
                    self.template(s, at, &v, f, doc, subs);
                }
                continue;
            }
            if inside.iter().any(|(_, _, m)| m != "concat") {
                continue; // a macro's argument: a log line's, an assert's, a macro of codes'
            }
            if is_code(&v) {
                self.add(&v, s, at, doc);
            }
        }
        for (start, qual, name) in upper_names(code, a, b) {
            if start > 0 && code[start - 1] == b'.' {
                continue;
            }
            if given.iter().any(|&(o, c)| o < start && start < c) {
                continue;
            }
            for i in t.item(&name, s, qual.trim_end_matches(':')) {
                let doc = t.srcs[i.src].doc(i.at);
                self.collect(
                    i.src,
                    i.init.0,
                    i.init.1,
                    None,
                    &doc,
                    false,
                    &BTreeMap::new(),
                );
            }
        }
        for (receiver, which) in kind_calls(code, a, b) {
            self.kind_codes(s, f, &receiver, which);
        }
        if let Some(k) = f
            && let Some(head) = leading_binding(&src.text(a, b))
        {
            self.binding(s, a, k, &head, false);
        }
    }

    /// A call at `o` (its `(`) in source `s` of function `g`, which makes a code: its body's
    /// codes, its templates' pieces given the values of the call's arguments.
    fn maker(&mut self, g: usize, s: usize, o: usize, f: Option<usize>) {
        let t = self.t;
        let src = &t.srcs[s];
        let args = top_split(&src.code, o + 1, src.close(o));
        let mut subs = BTreeMap::new();
        for ((name, _), &(x, y)) in t.fns[g].args().zip(&args) {
            let values: BTreeSet<String> = self.values(s, x, y, f, 0).into_iter().collect();
            subs.insert(name.clone(), values);
        }
        let gf = &t.fns[g];
        if let Some((a, b)) = gf.body {
            let doc = t.srcs[gf.src].doc(gf.at);
            self.collect(gf.src, a, b, Some(g), &doc, true, &subs);
        }
    }

    /// A `format!` template `v` at `at` that makes a code: each `{NAME}` piece a const's value,
    /// each `{param}` the call's values of it, any other `<piece>`.
    fn template(
        &mut self,
        s: usize,
        at: usize,
        v: &str,
        f: Option<usize>,
        doc: &str,
        subs: &BTreeMap<String, BTreeSet<String>>,
    ) {
        let t = self.t;
        let mut options = vec![String::new()];
        let mut rest = v;
        while !rest.is_empty() {
            let (plain, piece, after) = match rest.find('{') {
                Some(o) => match rest[o..].find('}') {
                    Some(c) => (&rest[..o], Some(&rest[o + 1..o + c]), &rest[o + c + 1..]),
                    None => (rest, None, ""),
                },
                None => (rest, None, ""),
            };
            for o in &mut options {
                o.push_str(plain);
            }
            if let Some(piece) = piece {
                let name = piece.split(':').next().unwrap_or("");
                let mut vals: Vec<String> = Vec::new();
                if is_upper_name(name) {
                    for i in t.item(name, s, "") {
                        let isrc = &t.srcs[i.src];
                        vals.extend(
                            (isrc.literals(i.init.0, i.init.1).into_iter())
                                .map(|(_, x)| x)
                                .filter(|x| is_code(x)),
                        );
                    }
                } else if let Some(given) = subs.get(name) {
                    vals = given.iter().cloned().collect();
                }
                if vals.is_empty() {
                    vals.push(format!("<{}>", if name.is_empty() { "n" } else { name }));
                }
                options = (options.iter())
                    .flat_map(|o| vals.iter().map(move |x| format!("{o}{x}")))
                    .collect();
            }
            rest = after;
        }
        let fdoc = self.fn_doc(f);
        let doc = if fdoc.is_empty() {
            doc.to_owned()
        } else {
            fdoc
        };
        for o in options {
            if is_family(&o) {
                self.add(&o, s, at, &doc);
            }
        }
    }

    /// The code values the expression `a..b` can have, nothing added: its literals, the values of
    /// the consts it names, and those of the binding it is.
    fn values(&self, s: usize, a: usize, b: usize, f: Option<usize>, depth: usize) -> Vec<String> {
        let t = self.t;
        let src = &t.srcs[s];
        let mut out: Vec<String> = (src.literals(a, b).into_iter())
            .map(|(_, v)| v)
            .filter(|v| is_code(v))
            .collect();
        for name in caps_words(&src.code, a, b) {
            for i in t.item(&name, s, "") {
                let isrc = &t.srcs[i.src];
                out.extend(
                    (isrc.literals(i.init.0, i.init.1).into_iter())
                        .map(|(_, v)| v)
                        .filter(|v| is_code(v)),
                );
            }
        }
        if let Some(head) = path_low(&words(&src.text(a, b)))
            && let Some(k) = f
            && depth < 3
        {
            for (x, y) in self.lets(s, a, k, &head) {
                out.extend(self.values(s, x, y, f, depth + 1));
            }
        }
        out
    }

    /// The right-hand sides that bind `head` in function `f` before `at`: each `let`'s, `for`'s,
    /// `if let`'s and `while let`'s.
    fn lets(&self, s: usize, at: usize, f: usize, head: &str) -> Vec<(usize, usize)> {
        let src = &self.t.srcs[s];
        let code = &src.code;
        let n = code.len();
        let Some((a, _)) = self.t.fns[f].body else {
            return Vec::new();
        };
        let mut found: Vec<usize> = words_at(code, a, at, "let");
        found.extend(words_at(code, a, at, "for"));
        found.sort_unstable();
        let mut out = Vec::new();
        for m in found {
            let p = m + 3; // `let` or `for`
            let window = &code[m.saturating_sub(8).max(a)..m];
            let t = window.trim_ascii_end();
            let cond = t.len() < window.len()
                && ["if", "while"].iter().any(|w| {
                    t.ends_with(w.as_bytes())
                        && (t.len() == w.len() || !is_word(t[t.len() - w.len() - 1]))
                });
            let mut q = p;
            while q < at && !(matches!(code[q], b'=' | b';') || code[q..].starts_with(b" in ")) {
                if matches!(code[q], b'(' | b'[' | b'{') {
                    q = src.close(q);
                }
                q += 1;
            }
            if q >= at || code[q] == b';' || code[q..].starts_with(b"==") {
                continue;
            }
            if words_at(code, p, q, head).is_empty() {
                continue;
            }
            let is_in = code[q..].starts_with(b" in ");
            let r = q + if is_in { 4 } else { 1 };
            let mut e = r;
            while e < n && code[e] != b';' {
                if code[e] == b'{' {
                    if cond {
                        break;
                    }
                    let lead = code[r..e].trim_ascii_start();
                    let keyword = ["match", "if"].iter().any(|w| {
                        lead.starts_with(w.as_bytes())
                            && lead.get(w.len()).is_none_or(|&c| !is_word(c))
                    });
                    if keyword || lead.is_empty() {
                        e = src.close(e);
                    } else if is_in {
                        break;
                    } else {
                        e = src.close(e);
                    }
                } else if matches!(code[e], b'(' | b'[') {
                    e = src.close(e);
                }
                e += 1;
            }
            out.push((r, e.min(n)));
        }
        out
    }

    /// The binding `path` (its head) that an expression at `at` in function `f` starts with: its
    /// parameter, its `let` or `for`, or its field of `self`. False where none is found. Where the
    /// expression is a code argument (`strict`), a parameter makes `f` a function that passes a
    /// code on, whose callers' arguments are then read ([`Self::wrapper`]); elsewhere only a
    /// parameter whose type carries a code does ([`codeish`]).
    fn binding(&mut self, s: usize, at: usize, f: usize, path: &str, strict: bool) -> bool {
        let t = self.t;
        let head = path
            .split('.')
            .next()
            .unwrap_or("")
            .split('[')
            .next()
            .unwrap_or("");
        if head == "self" {
            return match path.split('.').nth(1) {
                Some(field) => self.field(s, field, strict),
                None => false,
            };
        }
        let param = (t.fns[f].args().enumerate())
            .find(|(_, (name, _))| has_word(name, head))
            .map(|(i, (_, ty))| (i, codeish(ty)));
        if let Some((i, carries)) = param {
            if carries || strict {
                self.wrapper(f, i);
            }
            return true;
        }
        let lets = self.lets(s, at, f, head);
        let doc = self.fn_doc(Some(f));
        for &(x, y) in &lets {
            self.collect(s, x, y, Some(f), &doc, true, &BTreeMap::new());
        }
        if !lets.is_empty() {
            return true;
        }
        let src = &t.srcs[s];
        let Some((a, _)) = t.fns[f].body else {
            return false;
        };
        let body = src.text(a, at);
        closure_param(&body, head) || wrapped_in(&body, head)
    }

    /// The field `name` of `self`: each struct literal's value for it, in source `s`, and each
    /// shorthand one's binding (`strict` as [`Self::binding`]'s).
    fn field(&mut self, s: usize, name: &str, strict: bool) -> bool {
        let t = self.t;
        let src = &t.srcs[s];
        let code = &src.code;
        let mut found = false;
        let mut sites = Vec::new();
        let w = name.as_bytes();
        let mut j = 0;
        while let Some(k) = find(code, j, w) {
            j = k + 1;
            if k > 0 && (is_word(code[k - 1]) || code[k - 1] == b'.') {
                continue;
            }
            let after = k + w.len();
            if code.get(after).is_some_and(|&b| is_word(b)) {
                continue;
            }
            let before = code[..k].iter().rposition(|b| !b.is_ascii_whitespace());
            if !before.is_some_and(|p| matches!(code[p], b'{' | b',')) {
                continue;
            }
            let c = skip_ws(code, after);
            if code.get(c) == Some(&b':') {
                let v = skip_ws(code, c + 1);
                if code.get(c + 1) == Some(&b':') || code.get(v) == Some(&b':') {
                    continue;
                }
                sites.push((k, Some(v)));
            } else if matches!(code.get(c), Some(b',' | b'}')) {
                sites.push((k, None));
            }
        }
        for (k, value) in sites {
            let g = t.enclosing(s, k);
            match value {
                Some(a) => {
                    let mut e = a;
                    while e < code.len() && !matches!(code[e], b',' | b'}') {
                        if matches!(code[e], b'(' | b'[' | b'{') {
                            e = src.close(e);
                        }
                        e += 1;
                    }
                    let doc = if g.is_some() {
                        self.fn_doc(g)
                    } else {
                        src.doc(k)
                    };
                    self.collect(s, a, e, g, &doc, true, &BTreeMap::new());
                    found = true;
                }
                None => {
                    if let Some(g) = g {
                        found = self.binding(s, k, g, name, strict) || found;
                    }
                }
            }
        }
        found
    }

    /// Function `f` passes its parameter `index` on as a code: each call's argument there is a
    /// code argument, read as a count call's is ([`Self::argument`]), and refused where it is in
    /// no shape the scanner reads. A free function's calls are those of its name in every file,
    /// but the calls that are provably another function's ([`elsewhere`]); an associated
    /// function's, `Self::` in its file and its type's anywhere; a method's, its type's and each
    /// `.name(` anywhere. As the scanner knows no receiver's type, a method whose name a function
    /// of the tree has, but those of its own trait, is refused: its `.name(` calls cannot be told
    /// from the other's.
    fn wrapper(&mut self, f: usize, index: usize) {
        if !self.wrapped.insert((f, index)) {
            return;
        }
        let first = !self.wrappers.iter().any(|&(g, _)| g == f);
        self.wrappers.push((f, index));
        let t = self.t;
        let func = &t.fns[f];
        let stem = module_stem(&t.srcs[func.src].rel).to_owned();
        let method = func.method();
        let same = t.by_name.get(&func.name).map_or(&[][..], Vec::as_slice);
        let apart = method
            && (same.iter()).any(|&g| g != f && (func.of.is_none() || t.fns[g].of != func.of));
        if apart && first {
            let src = &t.srcs[func.src];
            let name = match &func.imp {
                Some(imp) => format!("{imp}::{}", func.name),
                None => func.name.clone(),
            };
            self.refusals.push(format!(
                "{}:{}: {name}: a method that passes a code on, whose name another function of \
                 the tree has: its `.{}(` calls cannot be told from that one's, so give it a name \
                 of its own",
                src.rel,
                src.line(func.at),
                func.name
            ));
        }
        for (si, s) in t.srcs.iter().enumerate() {
            let code = &s.code;
            for k in words_at(code, 0, code.len(), &func.name) {
                let o = skip_ws(code, k + func.name.len());
                if code.get(o) != Some(&b'(') || defined_here(code, k) {
                    continue;
                }
                let qual = qualifier(code, k);
                let dot = k > 0 && code[k - 1] == b'.';
                match &func.imp {
                    None => {
                        if dot || elsewhere(t, f, si, &qual, &stem) {
                            continue;
                        }
                    }
                    Some(imp) => {
                        let last = qual.trim_end_matches(':').rsplit("::").next().unwrap_or("");
                        if last == "Self" && si != func.src {
                            continue;
                        }
                        let typed = last == "Self" || last == imp;
                        if !(typed || (method && dot && !apart)) {
                            continue;
                        }
                    }
                }
                let args = top_split(code, o + 1, s.close(o));
                let Some(&(x, y)) = args.get(index) else {
                    continue;
                };
                let g = t.enclosing(si, o);
                self.argument(si, x, y, g, &func.name);
            }
        }
    }

    /// `receiver.code()` (or `.codes()`) in function `f` of source `s`: the codes of the arms of
    /// its type's function, the type the parameter's or, for `self`, the impl's; else that of
    /// source `s`. A type outside the tree (rt's) gives none.
    fn kind_codes(&mut self, s: usize, f: Option<usize>, receiver: &str, which: &str) {
        let t = self.t;
        let receiver = receiver.trim_start_matches('&').trim();
        let mut ty: Option<String> = None;
        if let Some(k) = f {
            let func = &t.fns[k];
            if receiver == "self" {
                ty.clone_from(&func.imp);
            } else {
                for (name, pty) in &func.params {
                    if name == receiver {
                        let bare = pty.trim_start_matches('&').trim();
                        let bare = bare.split('<').next().unwrap_or("");
                        ty = Some(bare.rsplit("::").next().unwrap_or("").trim().to_owned());
                    }
                }
            }
        }
        let makers = t.makers(which);
        let typed: Vec<usize> = match ty.filter(|ty| !ty.is_empty()) {
            Some(ty) => (makers.iter().copied())
                .filter(|&g| t.fns[g].imp.as_deref() == Some(ty.as_str()))
                .collect(),
            None => makers
                .iter()
                .copied()
                .filter(|&g| t.fns[g].src == s)
                .collect(),
        };
        for g in typed {
            self.arms(g);
        }
    }

    /// The codes of the arms of function `g`, a kind's `code` or `codes`: each arm's value, a
    /// literal's doc its variant's.
    fn arms(&mut self, g: usize) {
        if !self.seen.insert(format!("arms:{g}")) {
            return;
        }
        let t = self.t;
        let func = &t.fns[g];
        let Some((a, b)) = func.body else {
            return;
        };
        let s = func.src;
        let src = &t.srcs[s];
        let code = &src.code;
        for (variant, p) in arm_heads(code, a, b) {
            let mut e = p;
            while e < b && !matches!(code[e], b',' | b'}') {
                if matches!(code[e], b'(' | b'[' | b'{') {
                    e = src.close(e);
                }
                e += 1;
            }
            let doc = match variant_doc(src, &variant) {
                d if d.is_empty() => src.doc(func.at),
                d => d,
            };
            let value = words(&src.text(p, e));
            let name_end = value.find('!').unwrap_or(0);
            if name_end > 0
                && is_lower_name(&value[..name_end])
                && value[name_end..].starts_with("!(")
            {
                let lit = (p..e)
                    .find(|&k| code[k] == b'"')
                    .and_then(|k| src.literal(k))
                    .map(str::to_owned);
                self.macro_codes(&value[..name_end], lit.as_deref(), &doc);
            } else {
                self.collect(s, p, e, Some(g), &doc, true, &BTreeMap::new());
            }
        }
    }

    /// The codes a `macro_rules!` named `name` makes by `concat!`, its argument `arg` in place of
    /// its metavariable, each with the doc of the field it fills and the kind's, `kind_doc`.
    fn macro_codes(&mut self, name: &str, arg: Option<&str>, kind_doc: &str) {
        let t = self.t;
        for (si, s) in t.srcs.iter().enumerate() {
            let code = &s.code;
            let Some(o) = macro_body(code, name) else {
                continue;
            };
            let c = s.close(o);
            for k in words_at(code, o, c, "concat") {
                let p = skip_ws(code, k + "concat".len());
                if code.get(p) != Some(&b'!') {
                    continue;
                }
                let p = skip_ws(code, p + 1);
                if code.get(p) != Some(&b'(') {
                    continue;
                }
                let mut out = String::new();
                for (x, y) in top_split(code, p + 1, s.close(p)) {
                    match s.literal(s.lead(x, y)) {
                        Some(lit) => out.push_str(lit),
                        None => match arg {
                            Some(arg) => out.push_str(arg),
                            None => {
                                let piece = s.text(x, y);
                                out.push_str(&format!(
                                    "<{}>",
                                    piece.trim().trim_start_matches('$')
                                ));
                            }
                        },
                    }
                }
                if !is_code(&out) {
                    continue;
                }
                let fdoc = macro_field(s, o, p).map(|at| s.doc(at)).unwrap_or_default();
                let doc = if kind_doc.is_empty() {
                    words(&fdoc)
                } else {
                    words(&format!("{fdoc} The kind: {kind_doc}"))
                };
                self.add(&out, si, p, &doc);
            }
        }
    }
}

/// A count call at `j` in `code`: its name, what it takes, and its `(`.
fn api_call(code: &[u8], j: usize) -> Option<(&'static str, Takes, usize)> {
    if j > 0 && is_word(code[j - 1]) {
        return None;
    }
    for (name, takes) in API {
        if code[j..].starts_with(name.as_bytes()) {
            let o = skip_ws(code, j + name.len());
            if code.get(o) == Some(&b'(') {
                return Some((name, takes, o));
            }
        }
    }
    None
}

/// Whether the name at `at` follows `fn`: a function's definition, not a call.
fn defined_here(code: &[u8], at: usize) -> bool {
    let before = code[..at].trim_ascii_end();
    before.len() < at
        && before.ends_with(b"fn")
        && word_start(before, before.len()) == before.len() - 2
}

/// Whether the call `qual name(` in source `si`, `name` that of the free function `f` of module
/// `stem`, is provably another function's: an associated function's (`Type::name`), or that of
/// the module its qualifier names; outside `f`'s file, also `si`'s own function's of the name, or
/// that of the modules every `use` of `si` that names it takes it from. A call that may be `f`'s,
/// through a glob or a re-export among others, is not.
fn elsewhere(t: &Tree, f: usize, si: usize, qual: &str, stem: &str) -> bool {
    let func = &t.fns[f];
    let s = &t.srcs[si];
    let same = t.by_name.get(&func.name).map_or(&[][..], Vec::as_slice);
    let free: Vec<&Func> = same
        .iter()
        .filter(|&&g| g != f && t.fns[g].imp.is_none())
        .map(|&g| &t.fns[g])
        .collect();
    let theirs = |m: &str| m != stem && free.iter().any(|g| module_stem(&t.srcs[g.src].rel) == m);
    if !qual.is_empty() {
        let module = from_module(&s.rel, qual);
        return module.starts_with(|c: char| c.is_ascii_uppercase()) || theirs(&module);
    }
    if si == func.src {
        return false;
    }
    if free.iter().any(|g| g.src == si) {
        return true;
    }
    let named = imported_from(s, &func.name);
    !named.is_empty() && named.iter().all(|m| theirs(m))
}

/// The module, by its stem, that a `use` path or a call's qualifier `path` (`a::b::`, `super::`)
/// takes a name from: its last segment, `self`, `super` and `crate` resolved from the file `rel`
/// (`lib` for a crate's root).
fn from_module(rel: &str, path: &str) -> String {
    let segs: Vec<&str> = path
        .split("::")
        .map(str::trim)
        .filter(|x| !x.is_empty())
        .collect();
    let Some(&last) = segs.last() else {
        return String::new();
    };
    match last {
        "self" => module_stem(rel).to_owned(),
        "super" => parent_stem(
            rel,
            segs.iter().rev().take_while(|&&x| x == "super").count(),
        ),
        "crate" => "lib".to_owned(),
        _ => last.to_owned(),
    }
}

/// The stem of the module `up` levels above the file `rel`'s: a directory's name, or `lib` for a
/// crate's root (`src`).
fn parent_stem(rel: &str, up: usize) -> String {
    let parts: Vec<&str> = rel.split('/').collect();
    let Some((&file, dirs)) = parts.split_last() else {
        return String::new();
    };
    let mut own: Vec<&str> = dirs.to_vec();
    if file != "mod.rs" {
        own.push(file.strip_suffix(".rs").unwrap_or(file));
    }
    match own.len().checked_sub(1 + up).map(|k| own[k]) {
        Some("src") => "lib".to_owned(),
        Some(m) => m.to_owned(),
        None => String::new(),
    }
}

/// The path before the name at `k` in the `use` text `u`: `a::b::` of `a::b::name` and of
/// `a::b::{c, name}`; empty where there is none.
fn use_path(u: &[u8], k: usize) -> String {
    let back = |mut e: usize| {
        while e > 0 && u[e - 1].is_ascii_whitespace() {
            e -= 1;
        }
        e
    };
    let mut e = back(k);
    if !(e >= 2 && u[e - 2..e] == *b"::") {
        let mut depth = 0usize;
        let mut open = None;
        for j in (0..k).rev() {
            match u[j] {
                b'}' => depth += 1,
                b'{' if depth == 0 => {
                    open = Some(j);
                    break;
                }
                b'{' => depth -= 1,
                _ => {}
            }
        }
        let Some(o) = open else {
            return String::new();
        };
        e = back(o);
        if !(e >= 2 && u[e - 2..e] == *b"::") {
            return String::new();
        }
    }
    let mut start = e - 2;
    while start > 0 && (is_word(u[start - 1]) || u[start - 1] == b':') {
        start -= 1;
    }
    String::from_utf8_lossy(&u[start..e]).into_owned()
}

/// The modules, by their stems, that the `use`s of source `s` take the name `name` from.
fn imported_from(s: &Source, name: &str) -> Vec<String> {
    let code = &s.code;
    let mut out = Vec::new();
    for k in words_at(code, 0, code.len(), "use") {
        let end = (k..code.len())
            .find(|&e| code[e] == b';')
            .unwrap_or(code.len());
        let u = &code[k + 3..end];
        for w in words_at(u, 0, u.len(), name) {
            out.push(from_module(&s.rel, &use_path(u, w)));
        }
    }
    out
}

/// The `a::b::` path right before the name at `at`.
fn qualifier(code: &[u8], at: usize) -> String {
    let mut start = at;
    while start >= 2 && code[start - 2..start] == *b"::" {
        let s0 = word_start(code, start - 2);
        if s0 == start - 2 {
            break;
        }
        start = s0;
    }
    String::from_utf8_lossy(&code[start..at]).into_owned()
}

/// Each struct literal of a `...Codes` type in `code`: its name's start.
fn codes_structs(code: &[u8]) -> Vec<usize> {
    let mut out = Vec::new();
    let mut j = 0;
    while let Some(k) = find(code, j, b"Codes") {
        j = k + 1;
        let end = k + 5;
        if code.get(end).is_some_and(|&b| is_word(b)) {
            continue;
        }
        let start = word_start(code, k);
        if start == k || !is_type_name(&String::from_utf8_lossy(&code[start..end])) {
            continue;
        }
        if code.get(skip_ws(code, end)) != Some(&b'{') {
            continue;
        }
        let before = String::from_utf8_lossy(&code[start.saturating_sub(12)..start]).into_owned();
        let last = before.split_whitespace().next_back().unwrap_or("");
        if before.ends_with(|c: char| c.is_ascii_whitespace())
            && ["struct", "impl", "for", "enum"]
                .iter()
                .any(|w| last.ends_with(w))
        {
            continue;
        }
        out.push(start);
    }
    out
}

/// Each call in `code[a..b]` of a lowercase name not after `.`, `!` or a name character: its
/// position and name.
fn lower_calls(code: &[u8], a: usize, b: usize) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    let mut j = a;
    while j < b {
        if !is_word(code[j])
            || (j > 0 && (is_word(code[j - 1]) || matches!(code[j - 1], b'.' | b'!')))
        {
            j += 1;
            continue;
        }
        let e = word_end(code, j).min(b);
        let name = String::from_utf8_lossy(&code[j..e]).into_owned();
        let o = skip_ws(code, e);
        if is_lower_name(&name) && o < b && code[o] == b'(' {
            out.push((j, name));
        }
        j = e.max(j + 1);
    }
    out
}

/// Each macro call `name!(..)` in `code[a..b]`: its `(`, its `)` and its name.
fn macro_calls(code: &[u8], a: usize, b: usize, src: &Source) -> Vec<(usize, usize, String)> {
    let mut out = Vec::new();
    let mut j = a;
    while j < b {
        if !is_word(code[j]) || (j > 0 && is_word(code[j - 1])) {
            j += 1;
            continue;
        }
        let e = word_end(code, j);
        let name = String::from_utf8_lossy(&code[j..e]).into_owned();
        if is_lower_name(&name) && code.get(e) == Some(&b'!') {
            let o = skip_ws(code, e + 1);
            if code.get(o) == Some(&b'(') && o < b {
                out.push((o, src.close(o), name));
            }
        }
        j = e.max(j + 1);
    }
    out
}

/// Each const's name in `code[a..b]`, two characters at least: where its path starts, its path
/// and its name. A name that a longer path's segment is belongs to that path.
fn upper_names(code: &[u8], a: usize, b: usize) -> Vec<(usize, String, String)> {
    let mut out = Vec::new();
    let mut j = a;
    while j < b {
        if !is_word(code[j]) || (j > 0 && is_word(code[j - 1])) {
            j += 1;
            continue;
        }
        let e = word_end(code, j).min(b);
        let name = String::from_utf8_lossy(&code[j..e]).into_owned();
        j = e.max(j + 1);
        if name.len() < 2 || !is_upper_name(&name) {
            continue;
        }
        if path_goes_on(code, e, b) {
            continue;
        }
        let qual = qualifier(code, e - name.len());
        out.push((e - name.len() - qual.len(), qual, name));
    }
    out
}

/// Each name of two characters at least in `code[a..b]` that is a const's.
fn caps_words(code: &[u8], a: usize, b: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut j = a;
    while j < b {
        if !is_word(code[j]) || (j > 0 && is_word(code[j - 1])) {
            j += 1;
            continue;
        }
        let e = word_end(code, j).min(b);
        let name = String::from_utf8_lossy(&code[j..e]).into_owned();
        j = e.max(j + 1);
        if name.len() >= 2 && is_upper_name(&name) {
            out.push(name);
        }
    }
    out
}

/// Whether the path at `e` goes on to a const's name: `::` and names, the last a const's.
fn path_goes_on(code: &[u8], e: usize, b: usize) -> bool {
    let mut k = e;
    let mut last = None;
    while k + 2 <= b && code[k..].starts_with(b"::") {
        let s = k + 2;
        let t = word_end(code, s).min(b);
        if t == s {
            break;
        }
        last = Some((s, t));
        k = t;
    }
    last.is_some_and(|(s, t)| t - s >= 2 && is_upper_name(&String::from_utf8_lossy(&code[s..t])))
}

/// Each `receiver.code()` or `receiver.codes()` in `code[a..b]`: its receiver and its name.
fn kind_calls(code: &[u8], a: usize, b: usize) -> Vec<(String, &'static str)> {
    let mut out = Vec::new();
    let mut j = a;
    while j < b {
        let which = if code[j..b].starts_with(b".codes()") {
            "codes"
        } else if code[j..b].starts_with(b".code()") {
            "code"
        } else {
            j += 1;
            continue;
        };
        let mut start = j;
        while start > a && (is_word(code[start - 1]) || code[start - 1] == b'.') {
            start -= 1;
        }
        let first = (start..j).find(|&k| code[k].is_ascii_alphabetic() || code[k] == b'_');
        if let Some(first) = first {
            out.push((String::from_utf8_lossy(&code[first..j]).into_owned(), which));
        }
        j += which.len() + 3;
    }
    out
}

/// The binding an expression starts with, `(&mut x`, `self.codes`: none for a call, a macro or
/// a keyword.
fn leading_binding(text: &str) -> Option<String> {
    let mut t = text.trim_start();
    t = t.strip_prefix('(').unwrap_or(t).trim_start();
    t = t.strip_prefix('&').unwrap_or(t).trim_start();
    if let Some(rest) = t.strip_prefix("mut")
        && rest.starts_with(|c: char| c.is_ascii_whitespace())
    {
        t = rest.trim_start();
    }
    let b = t.as_bytes();
    let pick = |len: usize| -> Option<String> {
        let after = skip_ws(b, len);
        (!matches!(b.get(after), Some(b'(' | b'!'))).then(|| t[..len].to_owned())
    };
    let name_end = |at: usize| {
        let e = word_end(b, at);
        (e > at && is_lower_name(&t[at..e])).then_some(e)
    };
    let found = match t.strip_prefix("self.").and(name_end(5)) {
        Some(e) => pick(e).or_else(|| name_end(0).and_then(pick)),
        None => name_end(0).and_then(pick),
    };
    found.filter(|h| !["if", "match", "Some", "true", "false"].contains(&h.as_str()))
}

/// Whether `body` has `head` among a closure's parameters, between two `|`s.
fn closure_param(body: &str, head: &str) -> bool {
    let pipes: Vec<usize> = body.match_indices('|').map(|(k, _)| k).collect();
    pipes
        .windows(2)
        .any(|w| has_word(&body[w[0] + 1..w[1]], head))
}

/// Whether `body` binds `head` as `Some(head)`, `Ok(head)` or `Err(head)`.
fn wrapped_in(body: &str, head: &str) -> bool {
    ["Some(", "Ok(", "Err("].iter().any(|w| {
        body.match_indices(w).any(|(k, _)| {
            let rest = body[k + w.len()..].trim_start();
            rest.strip_prefix(head)
                .is_some_and(|r| r.trim_start().starts_with(')'))
        })
    })
}

/// The heads of the arms in `code[a..b]`, `Kind::Variant .. =>`: each variant's name and the
/// position past its `=>`.
fn arm_heads(code: &[u8], a: usize, b: usize) -> Vec<(String, usize)> {
    let mut out = Vec::new();
    let mut j = a;
    while let Some(k) = find(code, j, b"::").filter(|&k| k < b) {
        j = k + 2;
        let ls = word_start(code, k);
        let left = String::from_utf8_lossy(&code[ls..k]).into_owned();
        if ls == k || !(left == "Self" || is_type_name(&left)) {
            continue;
        }
        let re = word_end(code, k + 2);
        let right = String::from_utf8_lossy(&code[k + 2..re]).into_owned();
        if re == k + 2 || !is_type_name(&right) {
            continue;
        }
        let mut e = re;
        let mut end = None;
        while e + 1 < b {
            match code[e] {
                b';' | b'{' | b'}' => break,
                b'=' => {
                    if code[e + 1] == b'>' {
                        end = Some(e + 2);
                    }
                    break;
                }
                _ => e += 1,
            }
        }
        if let Some(end) = end {
            out.push((right, end));
            j = end;
        }
    }
    out
}

/// The doc of the variant `variant` in source `s`: the first line that starts with its name and
/// then `,`, `(` or `{`.
fn variant_doc(s: &Source, variant: &str) -> String {
    let code = &s.code;
    for k in words_at(code, 0, code.len(), variant) {
        let line_start = code[..k]
            .iter()
            .rposition(|&b| b == b'\n')
            .map_or(0, |p| p + 1);
        if !code[line_start..k].iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        if matches!(
            code.get(skip_ws(code, k + variant.len())),
            Some(b',' | b'(' | b'{')
        ) {
            return s.doc(k);
        }
    }
    String::new()
}

/// The `{` of the body of `macro_rules! name` in `code`.
fn macro_body(code: &[u8], name: &str) -> Option<usize> {
    let mut j = 0;
    while let Some(k) = find(code, j, b"macro_rules!") {
        j = k + 1;
        let n = skip_ws(code, k + "macro_rules!".len());
        if word_at(code, n, name) {
            let o = skip_ws(code, n + name.len());
            if code.get(o) == Some(&b'{') {
                return Some(o);
            }
        }
    }
    None
}

/// The field definition whose value the `concat!` at `p` in the macro body from `o` fills: the
/// outermost `field:` around it, found where the struct defines it.
fn macro_field(s: &Source, o: usize, p: usize) -> Option<usize> {
    let code = &s.code;
    let mut names = Vec::new();
    let mut j = o;
    while j < p {
        if !is_word(code[j]) || (j > 0 && is_word(code[j - 1])) {
            j += 1;
            continue;
        }
        let e = word_end(code, j);
        let name = String::from_utf8_lossy(&code[j..e]).into_owned();
        j = e.max(j + 1);
        let c = skip_ws(code, e);
        if !is_lower_name(&name) || code.get(c) != Some(&b':') {
            continue;
        }
        let fo = skip_ws(code, c + 1);
        if code.get(fo) == Some(&b':') || code.get(c + 1) == Some(&b':') {
            continue;
        }
        let opens = code.get(fo) == Some(&b'{') || {
            let te = word_end(code, fo);
            te > fo
                && is_type_name(&String::from_utf8_lossy(&code[fo..te]))
                && code.get(skip_ws(code, te)) == Some(&b'{')
        };
        if opens
            && let Some(br) = find(code, fo, b"{")
            && s.close(br) > p
        {
            names.push(name);
            continue;
        }
        let value: Vec<u8> = (code[fo.min(p)..p].iter())
            .copied()
            .filter(|b| !b.is_ascii_whitespace())
            .collect();
        if value == b"concat!" {
            names.push(name);
        }
    }
    let name = names.first()?;
    for k in words_at(code, 0, code.len(), name) {
        let line_start = code[..k]
            .iter()
            .rposition(|&b| b == b'\n')
            .map_or(0, |q| q + 1);
        let lead = String::from_utf8_lossy(&code[line_start..k]).into_owned();
        let lead = lead.trim();
        let public = lead.is_empty()
            || lead == "pub"
            || (lead.starts_with("pub(")
                && lead.ends_with(')')
                && is_lower_name(&lead[4..lead.len() - 1]));
        if public && code.get(skip_ws(code, k + name.len())) == Some(&b':') {
            return Some(k);
        }
    }
    None
}

/// Whether `o` is a code a `format!` template can make: lowercase words of letters, digits, `_`
/// and `<piece>`s, joined by `-`, starting with a letter or digit.
fn is_family(o: &str) -> bool {
    let parts: Vec<&str> = o.split('-').collect();
    o.starts_with(|c: char| c.is_ascii_lowercase() || c.is_ascii_digit())
        && parts.len() >= 2
        && parts.iter().all(|p| {
            !p.is_empty()
                && p.bytes().all(|b| {
                    b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'_' | b'<' | b'>')
                })
        })
}

// ---------------------------------------------------------------------------------------------
// The register's text

/// The register's text: a table of every code, sorted, with the files that declare it and the
/// first doc of its declarations.
fn render(rows: &Rows) -> String {
    let mut out = String::from(
        "# Degradation codes\n\
         \n\
         <!-- Generated by `cargo xtask codes` from the library's sources (xtask/src/codes.rs).\n\
         Do not edit it by hand: `cargo xtask codes` writes it again, and `cargo xtask codes\n\
         --check`, which `cargo xtask check` runs, fails where it differs. -->\n\
         \n\
         Every code the library counts under, which the counts line,\n\
         `reims-vgpu: degradation counts: <code> <n>, ...`, carries once counted\n\
         ([conventions.md](conventions.md), \"Each degradation is logged once per boot, then\n\
         counted\"). Each row has the files that declare the code and the doc comment written\n\
         there. A `<piece>` in a code is a part the library fills in as it counts. The codes of\n\
         rt's precision notes, `metal2vulkan-degrade-<note>`, are named in metal2vulkan's sources\n\
         and are not listed here.\n\
         \n\
         | code | declared in | what its declaration says |\n\
         |---|---|---|\n",
    );
    for (code, decl) in rows {
        let files: BTreeSet<&str> = decl.iter().map(|(f, _, _)| f.as_str()).collect();
        let files: Vec<String> = files.iter().map(|f| format!("`{f}`")).collect();
        let doc = decl
            .iter()
            .map(|(_, _, d)| d.as_str())
            .find(|d| !d.is_empty())
            .unwrap_or("");
        out.push_str(&format!(
            "| `{code}` | {} | {} |\n",
            files.join(", "),
            table_text(doc)
        ));
    }
    out
}

/// A doc as a table cell's text: each `` [`link`] `` its code span, each `|` escaped.
fn table_text(doc: &str) -> String {
    let mut out = String::new();
    let mut rest = doc;
    while let Some(k) = rest.find("[`") {
        let after = &rest[k + 1..];
        match after[1..].find('`').map(|c| c + 2) {
            Some(e) if after[e..].starts_with(']') => {
                out.push_str(&rest[..k]);
                out.push_str(&after[..e]);
                rest = &after[e + 1..];
            }
            _ => {
                out.push_str(&rest[..k + 1]);
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out.replace('|', "\\|")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The register and refusals of `files`, each a path and its text.
    fn scanned(files: &[(&str, &str)]) -> (Rows, Vec<String>) {
        let sources = (files.iter())
            .map(|(rel, text)| Source::new((*rel).to_owned(), (*text).to_owned()))
            .collect();
        let tree = Tree::new(library(sources));
        let mut register = Register::new(&tree);
        register.scan();
        (register.rows, register.refusals)
    }

    /// One code in each shape the scanner reads, each with the doc where it is declared: a
    /// literal, a const, a kind's code, a code a function makes and a parameter's; and a code
    /// made in the count call itself, which no shape is, refused with its file and line.
    #[test]
    fn each_shape_of_a_code_is_read_and_an_unreadable_one_refused() {
        let file = r#"
/// The const's code.
const B_CODE: &str = "b-const";

/// The code the parameter is given.
const E_CODE: &str = "e-binding";

/// A kind.
enum K {
    /// The kind's one variant.
    X,
}

impl K {
    /// Its code.
    fn code(self) -> &'static str {
        match self {
            Self::X => "c-kind",
        }
    }
}

/// The code `d-made-<why>`.
fn made(why: &str) -> &'static str {
    Box::leak(format!("d-made-{why}").into_boxed_str())
}

/// Counts `code`.
fn counts(code: &'static str) {
    count_kind(code);
}

/// The calls.
fn calls(k: K, why: &str, n: u64) {
    count_kind("a-literal");
    count_kind_by(B_CODE, n);
    count_kind(k.code());
    count_kind(made(why));
    counts(E_CODE);
    count_kind(&format!("x-{why}"));
}

#[cfg(test)]
mod tests {
    fn unseen() {
        count_kind("t-test");
    }
}
"#;
        let (rows, refusals) = scanned(&[("crates/a/src/lib.rs", file)]);
        let docs: Vec<(&str, &str)> = (rows.iter())
            .map(|(code, decl)| {
                (
                    code.as_str(),
                    decl.iter().next().map_or("", |d| d.2.as_str()),
                )
            })
            .collect();
        assert_eq!(
            docs,
            [
                ("a-literal", "The calls."),
                ("b-const", "The const's code."),
                ("c-kind", "The kind's one variant."),
                ("d-made-<why>", "The code `d-made-<why>`."),
                ("e-binding", "The code the parameter is given."),
            ]
        );
        assert_eq!(
            refusals,
            [
                "crates/a/src/lib.rs:40: count_kind: `&format!(\"_______\")` is no shape of a code the \
              scanner reads"
            ]
        );
    }

    /// A `MadeCodes` struct's fields, a `Counter`'s code, a pair of `count_kinds_as` and a field
    /// of `self` set where the struct is made are read as the count calls are.
    #[test]
    fn struct_fields_counters_pairs_and_fields_of_self_are_read() {
        let file = r#"
/// Made and most.
const MADE: MadeCodes = MadeCodes {
    made: "f-made",
    live_most: "f-made-live-most",
    addressed: false,
};

/// Counted with no lock.
static COUNTER: Counter = Counter::new("g-counter");

/// Its codes.
struct Imports {
    made: &'static str,
}

impl Imports {
    /// A decoder's.
    fn decoder() -> Self {
        Self { made: "h-field" }
    }

    /// Counts one.
    fn one(&self) {
        count_kind(self.made);
    }
}

/// Values.
fn values(n: u64) {
    count_kinds_as(&[("i-pair", n)]);
}
"#;
        let (rows, refusals) = scanned(&[("crates/a/src/lib.rs", file)]);
        let codes: Vec<&str> = rows.keys().map(String::as_str).collect();
        assert_eq!(
            codes,
            [
                "f-made",
                "f-made-live-most",
                "g-counter",
                "h-field",
                "i-pair"
            ]
        );
        assert_eq!(refusals, Vec::<String>::new());
    }

    /// A function that passes a code on is read at its calls in every file that can call it, by
    /// a `use` of its name or of its module's every name; a call of another module's function
    /// of the name, or of a file's own, is not one; and a call whose argument is in no shape the
    /// scanner reads is refused.
    #[test]
    fn calls_of_a_function_that_passes_a_code_on_are_read_in_every_file() {
        let stage = "\
/// Counts `code`.
pub(crate) fn counted(code: &'static str) {
    count_kind(code);
}

/// Counts `code` too.
pub(crate) fn tally(code: &'static str) {
    count_kind(code);
}
";
        let pipeline = r#"use super::stage::{counted, other};
fn make() {
    counted("j-imported");
}
"#;
        let glob = r#"use super::stage::*;
fn go() {
    tally("k-glob");
}
"#;
        let own = r#"fn counted(n: u64) -> u64 {
    n
}
fn mine() {
    counted(3);
}
"#;
        let other = r#"use super::own::counted;
fn theirs() {
    counted(4);
}
"#;
        let bad = r#"use super::stage::counted;
fn bad(n: u64) {
    counted(&format!("x-{n}"));
}
"#;
        let files = [
            ("crates/a/src/stage.rs", stage),
            ("crates/a/src/pipeline.rs", pipeline),
            ("crates/a/src/glob.rs", glob),
            ("crates/a/src/own.rs", own),
            ("crates/a/src/other.rs", other),
            ("crates/a/src/bad.rs", bad),
        ];
        let sources = (files.iter())
            .map(|(rel, text)| Source::new((*rel).to_owned(), (*text).to_owned()))
            .collect();
        let tree = Tree::new(sources);
        let mut register = Register::new(&tree);
        register.scan();
        let codes: Vec<&str> = register.rows.keys().map(String::as_str).collect();
        assert_eq!(codes, ["j-imported", "k-glob"]);
        assert_eq!(
            register.refusals,
            [
                "crates/a/src/bad.rs:3: counted: `&format!(\"_____\")` is no shape of a code the \
                 scanner reads"
            ]
        );
        assert_eq!(
            register.wrapper_names(),
            [
                "crates/a/src/stage.rs:2: counted, its `code`",
                "crates/a/src/stage.rs:7: tally, its `code`",
            ]
        );
    }

    /// A method that passes a code on is refused where a function of the tree that is not of its
    /// own trait has its name, its `.name(` calls left unread; one whose name only its trait's
    /// declaration and impls share is read at each `.name(` call.
    #[test]
    fn a_method_that_passes_a_code_on_and_shares_its_name_is_refused() {
        let file = r#"
struct A;

impl A {
    /// Counts `code`.
    fn count(&self, code: &'static str) {
        count_kind(code);
    }
}

/// Another type's.
fn count(n: u64) -> u64 {
    n
}

/// A trait whose methods count.
trait Tally {
    /// Nothing by default.
    fn tally(&self, _code: &'static str) {}
}

struct B;

impl Tally for B {
    fn tally(&self, code: &'static str) {
        count_kind(code);
    }
}

/// The calls.
fn calls(a: A, b: B) {
    a.count("l-shared");
    b.tally("m-trait");
}
"#;
        let (rows, refusals) = scanned(&[("crates/a/src/lib.rs", file)]);
        let codes: Vec<&str> = rows.keys().map(String::as_str).collect();
        assert_eq!(codes, ["m-trait"]);
        assert_eq!(
            refusals,
            [
                "crates/a/src/lib.rs:6: A::count: a method that passes a code on, whose name \
                 another function of the tree has: its `.count(` calls cannot be told from that \
                 one's, so give it a name of its own"
            ]
        );
    }

    /// The files of a module declared for a test build alone, and those below them, are left
    /// out; a module's declared for every build are read.
    #[test]
    fn the_files_of_a_test_builds_modules_are_left_out() {
        let (rows, refusals) = scanned(&[
            (
                "crates/a/src/lib.rs",
                "#[cfg(test)]\nmod harness;\nmod real;\n",
            ),
            (
                "crates/a/src/harness.rs",
                "fn h() {\n    count_kind(\"n-harness\");\n}\n",
            ),
            (
                "crates/a/src/harness/deep.rs",
                "fn d() {\n    count_kind(\"p-deep\");\n}\n",
            ),
            (
                "crates/a/src/real.rs",
                "fn r() {\n    count_kind(\"o-real\");\n}\n",
            ),
        ]);
        let codes: Vec<&str> = rows.keys().map(String::as_str).collect();
        assert_eq!(codes, ["o-real"]);
        assert_eq!(refusals, Vec::<String>::new());
    }

    /// A macro's code takes the doc of the field its `concat!` fills, the field of the struct or
    /// one a struct the field holds, and its kind's variant's.
    #[test]
    fn a_macros_code_takes_its_fields_doc_and_its_kinds() {
        let file = r#"
/// A kind's codes.
struct Codes {
    /// Refused, `q-refused-<kind>`: a diagnostic.
    pub(crate) refused: &'static str,
    /// Made, `q-made-<kind>`.
    pub(crate) made: MadeCodes,
}

macro_rules! codes {
    ($kind:literal) => {
        Codes {
            refused: concat!("q-refused-", $kind),
            made: MadeCodes {
                made: concat!("q-made-", $kind),
            },
        }
    };
}

/// A kind.
enum Kind {
    /// A buffer.
    Buffer,
}

impl Kind {
    /// Its codes.
    fn codes(self) -> Codes {
        match self {
            Kind::Buffer => codes!("buffer"),
        }
    }
}

/// Counts.
fn count(k: Kind) {
    count_kind(k.codes().refused);
}
"#;
        let (rows, refusals) = scanned(&[("crates/a/src/lib.rs", file)]);
        let docs: Vec<(&str, &str)> = (rows.iter())
            .map(|(code, decl)| {
                (
                    code.as_str(),
                    decl.iter().next().map_or("", |d| d.2.as_str()),
                )
            })
            .collect();
        assert_eq!(
            docs,
            [
                (
                    "q-made-buffer",
                    "Made, `q-made-<kind>`. The kind: A buffer."
                ),
                (
                    "q-refused-buffer",
                    "Refused, `q-refused-<kind>`: a diagnostic. The kind: A buffer."
                ),
            ]
        );
        assert_eq!(refusals, Vec::<String>::new());
    }

    /// The module a `use` path or a qualifier takes a name from, `super` resolved from the file.
    #[test]
    fn a_use_names_the_module_it_takes_a_name_from() {
        let u = b"super::stage::{StageKey, counted}";
        let k = u.len() - "counted}".len();
        assert_eq!(use_path(u, k), "super::stage::");
        assert_eq!(from_module("crates/a/src/x/y.rs", &use_path(u, k)), "stage");
        assert_eq!(from_module("crates/a/src/x/y.rs", "super::"), "x");
        assert_eq!(from_module("crates/a/src/x/mod.rs", "super::"), "lib");
        assert_eq!(from_module("crates/a/src/x/y.rs", "super::super::"), "lib");
        assert_eq!(from_module("crates/a/src/x/y.rs", "self::"), "y");
        assert_eq!(use_path(b"a::b::name", 6), "a::b::");
        assert_eq!(use_path(b"name", 0), "");
    }

    /// A committed register equal to the tree's passes the check; one that differs fails it,
    /// naming its first differing line.
    #[test]
    fn a_stale_register_fails_the_check_and_names_its_line() {
        let (rows, _) = scanned(&[("crates/a/src/lib.rs", "fn f() { count_kind(\"a-b\"); }")]);
        let fresh = render(&rows);
        assert_eq!(stale(&fresh, &fresh), None);
        let old = fresh.replace("| `a-b` |", "| `a-c` |");
        let why = stale(&old, &fresh).expect("a stale register fails");
        assert!(why.contains("`| `a-c` |"), "{why}");
        let line = fresh
            .lines()
            .position(|l| l.starts_with("| `a-b`"))
            .expect("its row")
            + 1;
        assert!(why.starts_with(&format!("line {line} ")), "{why}");
        assert!(stale("", &fresh).is_some());
    }

    /// A `cfg` predicate is a test's alone where no build but a test's meets it.
    #[test]
    fn test_only_predicates_are_a_tests_alone() {
        for (pred, only) in [
            ("test", true),
            ("feature = \"testkit\"", true),
            ("all(test, target_os = \"linux\")", true),
            ("any(test, feature = \"testkit\")", true),
            ("any(target_os = \"linux\", test)", false),
            ("not(test)", false),
            ("unix", false),
        ] {
            assert_eq!(test_only(pred), only, "{pred}");
        }
    }

    /// Comments are blanked and literals masked, each byte where it was, and each string
    /// literal's value kept by its first byte; a lifetime is no literal.
    #[test]
    fn masking_keeps_positions_and_string_values() {
        let src = "let a = \"x-y\"; // \"no\"\nlet b: &'static str = r#\"z\"#; let c = '\"';";
        let (code, strings) = mask(src);
        assert_eq!(code.len(), src.len());
        let code = String::from_utf8(code).expect("ascii");
        let masked = format!(
            "let a = \"___\";{}\nlet b: &'static str = r#\"_\"#; let c = '_';",
            " ".repeat(8)
        );
        assert_eq!(code, masked);
        let values: Vec<&str> = strings.values().map(String::as_str).collect();
        assert_eq!(values, ["x-y", "z"]);
    }

    /// reims-ctl starts a VM once more by a code of the library's in QEMU's log, by its name
    /// (`NO_GPU_OPENED`): the register has that code, so a code renamed on either side alone fails
    /// here, in the library's own checks, which do not run reims-ctl's tests.
    #[test]
    fn the_code_reims_ctl_reads_is_in_the_register() {
        let root = repo_root();
        let ctl = read(&root.join("crates/reims-ctl/src/runtime.rs")).unwrap();
        let code = (ctl.split_once("const NO_GPU_OPENED: &str = \""))
            .and_then(|(_, rest)| rest.split_once('"'))
            .map(|(code, _)| code)
            .expect("reims-ctl's NO_GPU_OPENED");
        let register = read(&root.join(REGISTER)).unwrap();
        let row = format!("| `{code}` |");
        assert!(register.lines().any(|l| l.starts_with(&row)), "{row}");
    }
}
