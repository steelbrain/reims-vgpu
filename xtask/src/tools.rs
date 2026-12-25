//! What `dist` and `check` share: the external programs they run ([`Tools`]), Cargo's profiles
//! and target directory.

use std::path::PathBuf;

use crate::util::{Res, repo_root};

/// A Cargo profile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Profile(pub String);

impl Profile {
    /// The directory under the target dir the profile writes to (`dev` writes to `debug`).
    pub fn dir(&self) -> &str {
        match self.0.as_str() {
            "dev" => "debug",
            other => other,
        }
    }
}

/// The external programs xtask runs: Cargo, `make`, `xcrun` tools and `codesign`. Tests record
/// the calls instead.
pub trait Tools {
    /// Runs `program` with `args`, failing on a non-zero exit.
    fn run(&mut self, program: &str, args: &[String]) -> Res<()>;
    /// Runs `program` with `args` and returns its trimmed stdout.
    fn output(&mut self, program: &str, args: &[String]) -> Res<String>;
}

/// The real tools, run in the repository's root.
pub struct System;

impl Tools for System {
    fn run(&mut self, program: &str, args: &[String]) -> Res<()> {
        println!("$ {program} {}", args.join(" "));
        let status = std::process::Command::new(program)
            .args(args)
            .current_dir(repo_root())
            .status()
            .map_err(|e| format!("{program}: {e}"))?;
        if status.success() {
            Ok(())
        } else {
            Err(format!("{program} {} failed ({status})", args.join(" ")))
        }
    }

    fn output(&mut self, program: &str, args: &[String]) -> Res<String> {
        let mut cmd = std::process::Command::new(program);
        cmd.args(args).current_dir(repo_root());
        crate::util::run_capture(&mut cmd).map(|s| s.trim().to_owned())
    }
}

/// Cargo's target directory, as Cargo itself resolves it (`CARGO_TARGET_DIR`, relative to the
/// directory Cargo runs in, or `build.target-dir` from a config file): `cargo metadata`'s
/// `target_directory`, run where [`System`] runs Cargo.
pub fn target_dir(tools: &mut dyn Tools) -> Res<PathBuf> {
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned());
    let args = ["metadata", "--format-version", "1", "--no-deps"].map(str::to_owned);
    let json = tools.output(&cargo, &args)?;
    parse_target_directory(&json)
        .ok_or_else(|| "cargo metadata printed no target_directory".to_owned())
}

/// The `target_directory` string of `cargo metadata`'s JSON, unescaped.
pub fn parse_target_directory(json: &str) -> Option<PathBuf> {
    json_strings(json, "target_directory")
        .into_iter()
        .next()
        .map(PathBuf::from)
}

/// Every string value of `key` in `json`, unescaped, in their order: what xtask reads of Cargo's
/// and nextest's JSON needs no more of its structure. A key inside a string is escaped there, so
/// it is not matched; a value of the key that is not a string is passed over.
pub fn json_strings(json: &str, key: &str) -> Vec<String> {
    let pattern = format!("\"{key}\":");
    let mut out = Vec::new();
    let mut rest = json;
    while let Some(at) = rest.find(&pattern) {
        rest = rest[at + pattern.len()..].trim_start();
        if let Some((value, after)) = json_string(rest) {
            out.push(value);
            rest = after;
        }
    }
    out
}

/// The JSON string `text` starts with, unescaped, and the text after it.
fn json_string(text: &str) -> Option<(String, &str)> {
    let body = text.strip_prefix('"')?;
    let mut chars = body.char_indices();
    let mut out = String::new();
    loop {
        match chars.next()? {
            (at, '"') => return Some((out, &body[at + 1..])),
            (_, '\\') => match chars.next()?.1 {
                'u' => {
                    let hex: String = chars.by_ref().take(4).map(|(_, c)| c).collect();
                    out.push(char::from_u32(u32::from_str_radix(&hex, 16).ok()?)?);
                }
                'n' => out.push('\n'),
                't' => out.push('\t'),
                'r' => out.push('\r'),
                'b' => out.push('\u{8}'),
                'f' => out.push('\u{c}'),
                c => out.push(c),
            },
            (_, c) => out.push(c),
        }
    }
}

/// A JSON value, as `check --since` reads Cargo's metadata, where [`json_strings`] is not enough:
/// which package a value is of counts there. Numbers, booleans and null are [`Json::Other`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Json {
    Text(String),
    List(Vec<Json>),
    Map(Vec<(String, Json)>),
    Other,
}

impl Json {
    /// The value `text` is.
    pub fn parse(text: &str) -> Option<Json> {
        let (value, rest) = Json::value(text)?;
        rest.trim().is_empty().then_some(value)
    }

    /// The value `text` starts with, and the text after it.
    fn value(text: &str) -> Option<(Json, &str)> {
        let text = text.trim_start();
        match text.chars().next()? {
            '"' => json_string(text).map(|(s, rest)| (Json::Text(s), rest)),
            '[' => {
                let mut list = Vec::new();
                let rest = Json::items(&text[1..], ']', |text| {
                    let (value, rest) = Json::value(text)?;
                    list.push(value);
                    Some(rest)
                })?;
                Some((Json::List(list), rest))
            }
            '{' => {
                let mut map = Vec::new();
                let rest = Json::items(&text[1..], '}', |text| {
                    let (key, rest) = json_string(text)?;
                    let (value, rest) = Json::value(rest.trim_start().strip_prefix(':')?)?;
                    map.push((key, value));
                    Some(rest)
                })?;
                Some((Json::Map(map), rest))
            }
            _ => {
                let end = text.find([',', ']', '}']).unwrap_or(text.len());
                let word = text[..end].trim_end();
                let known =
                    matches!(word, "null" | "true" | "false") || word.parse::<f64>().is_ok();
                known.then_some((Json::Other, &text[end..]))
            }
        }
    }

    /// Hands `item` the text at each item up to `end`, for the text after it; the text after `end`.
    fn items(text: &str, end: char, mut item: impl FnMut(&str) -> Option<&str>) -> Option<&str> {
        let mut rest = text.trim_start();
        if let Some(rest) = rest.strip_prefix(end) {
            return Some(rest);
        }
        loop {
            rest = item(rest)?.trim_start();
            if let Some(rest) = rest.strip_prefix(end) {
                return Some(rest);
            }
            rest = rest.strip_prefix(',')?.trim_start();
        }
    }

    /// The value of `key` in a map.
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Map(map) => map.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn text(&self) -> Option<&str> {
        match self {
            Json::Text(s) => Some(s),
            _ => None,
        }
    }

    /// A list's items: none for anything else.
    pub fn list(&self) -> &[Json] {
        match self {
            Json::List(list) => list,
            _ => &[],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dist::testing::Log;

    #[test]
    fn profile_dir_maps_dev_to_debug() {
        assert_eq!(Profile("dev".into()).dir(), "debug");
        assert_eq!(Profile("release".into()).dir(), "release");
        assert_eq!(Profile("debugging".into()).dir(), "debugging");
    }

    #[test]
    fn parse_target_directory_reads_cargo_metadata() {
        let json = r#"{"packages":[],"target_directory":"/a/b \"c\"é","version":1}"#;
        assert_eq!(
            parse_target_directory(json),
            Some(PathBuf::from("/a/b \"c\"\u{e9}"))
        );
        assert_eq!(parse_target_directory("{}"), None);
    }

    /// nextest's list names each test binary by its `binary-path`; the key's other values, a
    /// non-string one and an escaped key inside a string, are passed over.
    #[test]
    fn json_strings_reads_every_string_value_of_a_key() {
        let json = r#"{"rust-suites":{"a":{"binary-path":"/t/build/a/1/out/a-1","note":"\"binary-path\":\"/no\""},"b":{"binary-path":null},"c":{"binary-path": "/t/d\u00e9ps/c-2\n"}}}"#;
        assert_eq!(
            json_strings(json, "binary-path"),
            ["/t/build/a/1/out/a-1", "/t/d\u{e9}ps/c-2\n"]
        );
        assert!(json_strings(json, "binary-id").is_empty());
    }

    /// Values nest, a value cut short or followed by more is refused, and a key is looked up in
    /// its own map alone.
    #[test]
    fn json_reads_a_document() {
        let json = r#" {"a": [1, {"b": "x\"}", "c": null}, []], "d": {}, "e": -1.5e3} "#;
        let read = Json::parse(json).unwrap();
        let a = read.get("a").unwrap().list();
        assert_eq!(a.len(), 3);
        assert_eq!(a[1].get("b").and_then(Json::text), Some("x\"}"));
        assert_eq!(a[1].get("c"), Some(&Json::Other));
        assert_eq!(read.get("b"), None);
        assert_eq!(read.get("d"), Some(&Json::Map(Vec::new())));
        for broken in ["", "[1", "[1 2]", "{\"a\"}", "{\"a\":1,}", "[] []", "nul"] {
            assert_eq!(Json::parse(broken), None, "{broken}");
        }
    }

    #[test]
    fn target_dir_asks_cargo_metadata() {
        let mut log = Log {
            answer: r#"{"target_directory":"/w/t"}"#.to_owned(),
            ..Log::default()
        };
        assert_eq!(target_dir(&mut log).unwrap(), PathBuf::from("/w/t"));
        assert_eq!(
            log.calls[0].1,
            ["metadata", "--format-version", "1", "--no-deps"].map(str::to_owned)
        );
    }

    #[test]
    fn target_dir_matches_cargo_for_a_relative_env_dir() {
        // The real System: cargo resolves a relative CARGO_TARGET_DIR against the directory it
        // runs in, which System makes repo_root() whatever the xtask's cwd.
        let got = target_dir(&mut System).unwrap();
        let want = match std::env::var_os("CARGO_TARGET_DIR").map(PathBuf::from) {
            Some(p) if p.is_absolute() => p,
            Some(p) => repo_root().join(p),
            None => got.clone(),
        };
        assert_eq!(got, want);
    }
}
