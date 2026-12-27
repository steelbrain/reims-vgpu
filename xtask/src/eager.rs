//! The lint of values built only to be dropped. `then_some(Held(p))` builds its `Held` whether the
//! condition holds or not, and drops it at once where it does not, as `unwrap_or`, `ok_or`,
//! `map_or`, `or` and `get_or_insert` do where their value is not taken. Where the type gives a
//! handle back as it drops, that frees what was never made: a null library was closed so, and the
//! process died. Clippy's `or_fun_call` passes a type's constructor by.
//!
//! It reads text, not types. A type is found by its name, in the nearest of its file, its crate and
//! the workspace that defines one, and a name that a macro makes is not seen, nor what a plain
//! function returns.

use std::collections::BTreeSet;

use crate::lint::Report;
use crate::since::literals;
use crate::util::{Res, read, rel, repo_root, walk};

/// The calls that take their value built, each with the one that builds it only where it is taken.
const EAGER: [(&str, &str); 6] = [
    ("then_some", "then"),
    ("unwrap_or", "unwrap_or_else"),
    ("ok_or", "ok_or_else"),
    ("map_or", "map_or_else"),
    ("or", "or_else"),
    ("get_or_insert", "get_or_insert_with"),
];

/// A source: its path, its text without strings and comments, the types it defines and those it
/// gives a `Drop`.
struct Source<'a> {
    path: &'a str,
    code: String,
    defines: BTreeSet<String>,
    drops: BTreeSet<String>,
}

/// The Rust sources of the crates of all three workspaces, (path, text).
pub fn sources() -> Res<Vec<(String, String)>> {
    let root = repo_root();
    let files = walk(&root.join("crates"), &[".rs"]);
    files
        .iter()
        .map(|p| Ok((rel(p, &root), read(p)?)))
        .collect()
}

/// Checks the Rust sources `files` (path, text) for a value of a type with a `Drop` built as the
/// argument of a call that may not take it ([`EAGER`]).
pub fn built_to_drop(files: &[(String, String)]) -> Report {
    let sources: Vec<Source<'_>> = files.iter().map(|(p, t)| Source::new(p, t)).collect();
    let mut rep = Report::default();
    for source in &sources {
        let code = &source.code;
        for (call, lazy) in EAGER {
            for (at, found) in code.match_indices(&format!(".{call}(")) {
                let from = at + found.len();
                // `map_or`'s second is a closure.
                let value = argument(&code[from..], call == "map_or");
                for (name, module) in builds(value) {
                    let name = match name {
                        "Self" => implemented(&code[..at]),
                        name => name,
                    };
                    if has_drop(&sources, source, name, module) {
                        rep.errors.push(format!(
                            "{}:{}: `{call}` builds its `{name}` even where it does not take it, \
                             and drops it there: use `{lazy}`",
                            source.path,
                            code[..at].matches('\n').count() + 1
                        ));
                    }
                }
            }
        }
    }
    rep
}

impl<'a> Source<'a> {
    fn new(path: &'a str, text: &str) -> Source<'a> {
        let code = without_text(text);
        let after = |keyword: &str| -> BTreeSet<String> {
            code.match_indices(keyword)
                .filter(|(at, _)| !code[..*at].ends_with(in_name))
                .map(|(at, _)| path_at(&code[at + keyword.len()..]))
                .map(|path| path.rsplit("::").next().unwrap_or(path).to_owned())
                .collect()
        };
        let mut defines = after("struct ");
        defines.append(&mut after("enum "));
        let drops = after("Drop for ");
        Source {
            path,
            code,
            defines,
            drops,
        }
    }

    /// The directory of its crate, `crates/NAME`, or its first directory.
    fn package(&self) -> &str {
        let depth = if self.path.starts_with("crates/") {
            2
        } else {
            1
        };
        let end = self.path.match_indices('/').nth(depth - 1);
        end.map_or(self.path, |(end, _)| &self.path[..=end])
    }
}

fn in_name(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// The path (`a::B`) that `code` starts with.
fn path_at(code: &str) -> &str {
    let end = code.find(|c| !in_name(c) && c != ':');
    code[..end.unwrap_or(code.len())].trim_end_matches(':')
}

/// `text` with its comments and what its strings and bracket characters hold blanked, each byte
/// in its place.
fn without_text(text: &str) -> String {
    let mut bytes = text.as_bytes().to_vec();
    let mut blank = |from: usize, to: usize| {
        for byte in bytes.iter_mut().take(to).skip(from) {
            if *byte != b'\n' {
                *byte = b' ';
            }
        }
    };
    let mut from = 0;
    let strings = literals(text);
    // The code between two strings holds the comments, and a string in a comment is none.
    for (start, end) in strings
        .iter()
        .map(|(at, held)| (at + 1, at + 1 + held.len()))
        .chain([(text.len(), text.len())])
    {
        let mut at = from;
        while let Some(found) = text.get(at..start).and_then(|t| t.find("//")) {
            let begins = at + found;
            at = text[begins..].find('\n').map_or(text.len(), |n| begins + n);
            blank(begins, at);
        }
        blank(start, end);
        from = end;
    }
    for bracket in ["'('", "')'", "'['", "']'", "'{'", "'}'"] {
        for (at, _) in text.match_indices(bracket) {
            blank(at, at + bracket.len());
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

/// The arguments of the call whose `(` stands before `code`, or its first alone.
fn argument(code: &str, first: bool) -> &str {
    let mut depth = 0;
    for (at, c) in code.char_indices() {
        match c {
            ')' | ']' | '}' if depth == 0 => return &code[..at],
            ',' if first && depth == 0 => return &code[..at],
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            _ => {}
        }
    }
    code
}

/// The types that `value` builds, by `Name(..)`, `Name { .. }` or `Name::new(..)`, each with the
/// module that a path names it in.
fn builds(value: &str) -> Vec<(&str, Option<&str>)> {
    let mut out = Vec::new();
    let mut at = 0;
    while let Some(found) = value[at..].find(in_name) {
        let path = path_at(&value[at + found..]);
        at += found + path.len().max(1);
        if !value[at..].trim_start().starts_with(['(', '{']) {
            continue;
        }
        let of_type = |part: &&str| part.starts_with(|c: char| c.is_ascii_uppercase());
        let parts: Vec<&str> = path.split("::").collect();
        let types: Vec<&str> = parts.iter().copied().filter(of_type).collect();
        // Two are a variant of an enum, which has a type of its own.
        if let [name] = types[..] {
            let before = parts.iter().position(|p| *p == name).unwrap_or(0);
            out.push((name, before.checked_sub(1).map(|n| parts[n])));
        }
    }
    out
}

/// The type of the last `impl` that begins in `code`.
fn implemented(code: &str) -> &str {
    let mut heads = code.lines().rev().map(str::trim_start);
    let head = heads.find_map(|l| l.strip_prefix("impl").filter(|l| !l.starts_with(in_name)));
    let head = head.unwrap_or_default();
    // Past the generics, where it has any.
    let mut depth = 0;
    let end = head.find(|c| {
        depth += i32::from(c == '<') - i32::from(c == '>');
        depth == 0
    });
    let of = head[end.unwrap_or(0)..].trim_start_matches(['>', ' ']);
    let path = path_at(of.split_once(" for ").map_or(of, |(_, of)| of));
    path.rsplit("::").next().unwrap_or(path)
}

/// Whether `name` in `source` is a type with a `Drop`: the one defined in the nearest of its file,
/// its crate and the workspace, or in `module`, where a path names that.
fn has_drop(sources: &[Source<'_>], source: &Source<'_>, name: &str, module: Option<&str>) -> bool {
    let named = module.filter(|m| !matches!(*m, "self" | "super" | "crate"));
    let in_module = |s: &Source<'_>| {
        named.is_none_or(|m| {
            s.path.ends_with(&format!("/{m}.rs")) || s.path.contains(&format!("/{m}/"))
        })
    };
    let scopes: [&dyn Fn(&Source<'_>) -> bool; 3] = [
        &|s| s.path == source.path,
        &|s| s.package() == source.package(),
        &|_| true,
    ];
    let nearest = scopes.iter().find_map(|scope| {
        let mut there = sources.iter().filter(|s| scope(s) && in_module(s));
        let defined = there.clone().any(|s| s.defines.contains(name));
        defined.then(|| there.any(|s| s.drops.contains(name)))
    });
    nearest.unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the lint says of one file, or of several of one crate.
    fn said(files: &[(&str, &str)]) -> Vec<String> {
        let own = |(p, t): &(&str, &str)| (format!("crates/{p}"), (*t).to_owned());
        built_to_drop(&files.iter().map(own).collect::<Vec<_>>()).errors
    }

    const HELD: &str =
        "struct Held(*mut c_void);\nimpl Drop for Held {\n    fn drop(&mut self) {}\n}\n";

    /// The slip that closed a null library, and its kin, are refused where they stand.
    #[test]
    fn a_value_that_frees_is_not_built_to_be_dropped() {
        for value in [
            "(!p.is_null()).then_some(Held(p))",
            "found.unwrap_or(Held::new(p))",
            "found.ok_or(Refusal::With(Held { p }))",
            "found.map_or(Held(p), |f| f.held())",
            "found\n        .map(f)\n        .or(Some(Held(p)))",
            "p.ok().get_or_insert(crate::Held(p))",
        ] {
            let text = format!("{HELD}\nfn hold(p: *mut c_void) {{\n    {value}\n}}\n");
            let said = said(&[("a/src/x.rs", &text)]);
            assert_eq!(said.len(), 1, "{value}: {said:#?}");
            assert!(said[0].starts_with("crates/a/src/x.rs:"), "{}", said[0]);
            assert!(said[0].contains("`Held`"), "{}", said[0]);
        }
        let own = format!(
            "{HELD}impl Held {{\n    fn new(p: P) -> Option<Self> {{\n        ok.then_some(Self(p))\n    }}\n}}\n"
        );
        assert_eq!(
            said(&[("a/src/x.rs", &own)]),
            [
                "crates/a/src/x.rs:7: `then_some` builds its `Held` even where it does not take it, and drops it there: use `then`"
            ]
        );
        let generic = format!(
            "{HELD}impl<T: Target> Drop for Held<T> {{\n    fn f() {{\n        ok.then_some(Self {{ p }})\n    }}\n}}\n"
        );
        assert_eq!(said(&[("a/src/x.rs", &generic)]).len(), 1);
        let user = "fn f() {\n    ok.then_some(Held(p))\n}\n";
        assert_eq!(said(&[("a/src/x.rs", user), ("a/src/y.rs", HELD)]).len(), 1);
        assert_eq!(said(&[("a/src/x.rs", user), ("b/src/y.rs", HELD)]).len(), 1);
    }

    /// This tree has none.
    #[test]
    fn this_tree_builds_nothing_to_be_dropped() {
        let errors = built_to_drop(&sources().unwrap()).errors;
        assert_eq!(errors, Vec::<String>::new());
    }

    /// Values built where they are taken pass, and types that only share the name.
    #[test]
    fn what_frees_nothing_passes() {
        for value in [
            "(!p.is_null()).then(|| Held(p))",
            "found.unwrap_or_else(|| Held(p))",
            "found.map_or(0, |f| Held(f).0)",
            "found.map_or(null(), Held::raw)",
            "found.then_some(Message::Held(p))",
            "found.then_some(\"Held(p)\") // .then_some(Held(p))",
            "found.ok_or(')').map(|f| Held(f))",
        ] {
            let text = format!("{HELD}\nfn hold(p: *mut c_void) {{\n    {value}\n}}\n");
            assert_eq!(
                said(&[("a/src/x.rs", &text)]),
                Vec::<String>::new(),
                "{value}"
            );
        }
        let plain = "struct Held(u32);\nfn f() {\n    ok.then_some(Held(1))\n}\n";
        assert!(said(&[("a/src/x.rs", plain), ("a/src/y.rs", HELD)]).is_empty());
        assert!(said(&[("a/src/x.rs", plain), ("b/src/y.rs", HELD)]).is_empty());
        let of_module = "fn f() {\n    ok.then_some(plain::Held(1))\n}\n";
        let files = [
            ("a/src/x.rs", of_module),
            ("a/src/plain.rs", "struct Held(u32);\n"),
            ("a/src/y.rs", HELD),
        ];
        assert!(said(&files).is_empty());
    }
}
