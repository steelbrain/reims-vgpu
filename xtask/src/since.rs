//! What `cargo xtask check --since REV` checks: the crates the changes since REV reach. A crate is
//! reached where one of its files changed, where a crate it depends on was reached, or where it
//! reads a file that changed ([`scan`], [`walkers`]). In doubt it is more crates, never fewer: a
//! file the build may read and no rule here knows reaches the whole workspace.
//!
//! The workspaces beside the library's (reims-ctl's, reims-ctl-gui's and reims-restore's) have a
//! check of their own, `make check-ctl`, which this one doesn't run: it says where a change
//! reaches them.

use std::collections::{BTreeMap, BTreeSet};

use crate::tools::Json;
use crate::util::{Res, read, repo_root};

/// The name [`Selection`] and [`Read`] give the workspaces `make check-ctl` checks, all as one.
const CTL: &str = "make check-ctl";

/// The crate that another OS's target is linted with a feature of, so that it has to be named
/// where any crate named is built on it.
pub const WINDOW: &str = "reims-vgpu-window";

/// This crate, whose tests read the whole tree, and are always run.
const XTASK: &str = "xtask";

/// Files every workspace of the repository is built with.
const EVERY_WORKSPACE: [&str; 6] = [
    "rust-toolchain.toml",
    "rust-toolchain",
    "clippy.toml",
    "rustfmt.toml",
    ".rustfmt.toml",
    ".cargo/",
];

/// Files the library's workspace alone is built or tested with.
const LIBRARY_WORKSPACE: [&str; 3] = ["Cargo.toml", "Cargo.lock", ".config/"];

/// Files outside every crate that no cargo step reads by itself. One a crate's own code names is
/// found there ([`scan`]), and the check's whole-tree lints read the rest they need every time.
const NOT_BUILT: [&str; 16] = [
    "AGENTS.md",
    "LICENSE",
    "LICENSES/",
    "Makefile",
    "README.md",
    ".gitattributes",
    ".github/",
    ".gitignore",
    ".gitmodules",
    "assets/",
    "docs/",
    "firmware/",
    "guest/",
    "os/",
    "scripts/",
    "vendor/",
];

/// Whether `path` is `at`, or under it where `at` is a directory (with or without its `/`).
fn under(path: &str, at: &str) -> bool {
    let at = at.trim_end_matches('/');
    path.strip_prefix(at)
        .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
}

/// A crate of the library's workspace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Crate {
    pub name: String,
    /// Its directory, from the repository's root.
    pub dir: String,
    /// The workspace's crates it depends on on any target, true where its tests alone do.
    pub deps: Vec<(String, bool)>,
}

/// A file or directory outside a crate that the crate's code names.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Read {
    /// The crate's name, or [`CTL`].
    pub by: String,
    pub path: String,
    /// The file that names it.
    pub from: String,
    /// Only test code names it, so that what depends on the crate isn't reached.
    pub test: bool,
}

/// The repository, as the selection sees it.
#[derive(Debug, Default)]
pub struct Tree {
    pub crates: Vec<Crate>,
    /// The directories of the crates of [`CTL`]'s workspaces.
    pub ctl: Vec<String>,
    pub reads: Vec<Read>,
}

/// What a change reaches.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Selection {
    /// Why the whole workspace is, where it is.
    pub whole: Option<String>,
    /// The crates to lint and test, and why each.
    pub crates: BTreeMap<String, String>,
    /// The crates to test and not to lint, as only what their tests read changed: why, and the
    /// nextest filter of the tests that read it, or none for all of the crate's.
    pub tested: BTreeMap<String, (String, Option<&'static str>)>,
    /// Why [`CTL`] is reached, where it is.
    pub ctl: Option<String>,
    /// Whether a crate to lint is built on [`WINDOW`].
    window: bool,
}

impl Selection {
    fn whole(&mut self, why: &str) {
        self.whole.get_or_insert_with(|| why.to_owned());
    }

    fn ctl(&mut self, why: &str) {
        self.ctl.get_or_insert_with(|| why.to_owned());
    }

    fn test(&mut self, name: &str, why: String, filter: Option<&'static str>) {
        let test = self.tested.entry(name.to_owned());
        let test = test.or_insert_with(|| (why.clone(), filter));
        // Two filters, or one and all the tests: all of them.
        if test.1 != filter {
            *test = (why, None);
        }
    }

    /// The packages to lint, where the whole workspace isn't.
    pub fn linted(&self) -> Vec<String> {
        self.crates.keys().cloned().collect()
    }

    /// The packages to lint for another OS than the host's.
    pub fn cross_linted(&self) -> Vec<String> {
        let mut names = self.linted();
        if self.window && !self.crates.contains_key(WINDOW) {
            names.push(WINDOW.to_owned());
        }
        names
    }

    /// The packages to test, and the filter of their tests, where it leaves any out.
    pub fn tests(&self) -> (Vec<String>, Option<String>) {
        let names: BTreeSet<_> = self.crates.keys().chain(self.tested.keys()).collect();
        let filters: Vec<_> = names
            .iter()
            .map(|name| match self.tested.get(*name) {
                Some((_, Some(filter))) if !self.crates.contains_key(*name) => {
                    format!("(package(={name}) & {filter})")
                }
                _ => format!("package(={name})"),
            })
            .collect();
        let all = filters.iter().all(|f| !f.starts_with('('));
        (
            names.into_iter().cloned().collect(),
            (!all).then(|| filters.join(" | ")),
        )
    }

    /// What is chosen and why, a line each.
    pub fn lines(&self) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(why) = &self.whole {
            out.push(format!("the whole workspace: {why}"));
        } else {
            out.extend(self.crates.iter().map(|(n, why)| format!("{n}: {why}")));
            for (name, (why, filter)) in &self.tested {
                if !self.crates.contains_key(name) {
                    let which = filter.map_or(String::new(), |f| format!(", {f}"));
                    out.push(format!("{name} (its tests alone{which}): {why}"));
                }
            }
        }
        if let Some(why) = &self.ctl {
            out.push(format!("not run here: `{CTL}`, which this reaches: {why}"));
        }
        out
    }
}

/// Whether `path`, a file of a crate at `dir`, is compiled into its tests alone, or is text no
/// build takes in: nothing that depends on the crate changes with it.
fn tests_own(path: &str, dir: &str) -> bool {
    let own = path.strip_prefix(dir).unwrap_or(path);
    own.contains("/tests/")
        || own.ends_with("/tests.rs")
        || own.starts_with("/examples/")
        || own.starts_with("/benches/")
        || own.ends_with(".md")
}

/// The crates `changed`, files from the repository's root, reach in `tree`. `text` reads a file
/// of the tree, none where it is gone.
pub fn select(tree: &Tree, changed: &[String], text: &dyn Fn(&str) -> Option<String>) -> Selection {
    let mut sel = Selection::default();
    // The crates whose change what depends on them sees.
    let mut open: Vec<String> = Vec::new();
    let guards = guards(text);
    for path in changed {
        let owner = tree
            .crates
            .iter()
            .filter(|c| under(path, &c.dir))
            .max_by_key(|c| c.dir.len());
        let ctl = tree.ctl.iter().any(|dir| under(path, dir));
        let mut known = ctl || owner.is_some();
        if ctl {
            sel.ctl(&format!("{path} changed"));
        }
        if let Some(owner) = owner.filter(|_| !ctl) {
            let why = format!("{path} changed");
            // The features a manifest asks of a shared dependency are every crate's.
            if path.ends_with("/Cargo.toml") {
                sel.whole(&why);
            }
            sel.crates.entry(owner.name.clone()).or_insert(why);
            if !tests_own(path, &owner.dir) {
                open.push(owner.name.clone());
            }
        }
        for read in tree.reads.iter().filter(|r| under(path, &r.path)) {
            known = true;
            let why = format!("{path} changed, which {} reads", read.from);
            if read.by == CTL {
                sel.ctl(&why);
            } else if read.test {
                sel.test(&read.by, why, None);
            } else {
                sel.crates.entry(read.by.clone()).or_insert(why);
                open.push(read.by.clone());
            }
        }
        for (name, filter) in walkers(path, &guards, text) {
            if tree.crates.iter().any(|c| c.name == name) {
                sel.test(
                    name,
                    format!("{path} changed, which they read"),
                    Some(filter),
                );
            }
        }
        if EVERY_WORKSPACE.iter().any(|at| under(path, at)) {
            sel.whole(&format!("{path} changed"));
            sel.ctl(&format!("{path} changed"));
        } else if LIBRARY_WORKSPACE.iter().any(|at| under(path, at)) {
            sel.whole(&format!("{path} changed"));
        } else if path == "Makefile" {
            sel.ctl("Makefile changed, which says what it runs");
        } else if !known && !NOT_BUILT.iter().any(|at| under(path, at)) {
            let why = format!("{path} changed, which no rule of xtask/src/since.rs knows");
            sel.whole(&why);
            sel.ctl(&why);
        }
    }
    // What depends on a crate that changed. A crate whose tests alone depend on it is reached, and
    // what depends on that crate isn't.
    let mut followed = BTreeSet::new();
    while let Some(name) = open.pop() {
        if !followed.insert(name.clone()) {
            continue;
        }
        for krate in &tree.crates {
            let on: Vec<_> = krate.deps.iter().filter(|(d, _)| *d == name).collect();
            if on.is_empty() {
                continue;
            }
            let why = format!("depends on {name}");
            sel.crates.entry(krate.name.clone()).or_insert(why);
            if on.iter().any(|(_, tests_alone)| !tests_alone) {
                open.push(krate.name.clone());
            }
        }
    }
    sel.window = built_on(tree, sel.crates.keys(), WINDOW);
    sel.tested
        .entry(XTASK.to_owned())
        .or_insert_with(|| ("they read the whole tree".to_owned(), None));
    sel
}

/// Whether any of `names`, or its tests, is built on `on`.
fn built_on<'a>(tree: &'a Tree, names: impl Iterator<Item = &'a String>, on: &str) -> bool {
    let mut open: Vec<_> = names.collect();
    let mut seen = BTreeSet::new();
    while let Some(name) = open.pop() {
        if name == on {
            return true;
        }
        if seen.insert(name) {
            let krate = tree.crates.iter().filter(|c| c.name == *name);
            open.extend(krate.flat_map(|c| c.deps.iter().map(|(dep, _)| dep)));
        }
    }
    false
}

/// The calls `crates/reims-vgpu-vulkan/tests/one_queue.rs` looks for in every source, split so
/// that this file holds none.
const QUEUE_CALLS: [&str; 3] = [
    concat!("get_device", "_queue"),
    concat!("queue", "_present"),
    concat!("vkQueue", "Present"),
];

/// The texts that name tests of other crates, which the window crate's `features` tests look up.
const GUARD_LISTS: [&str; 2] = [
    "crates/reims-vgpu-window/features.md",
    "scripts/internal/walk_window_macos.sh",
];

/// Where the modules [`GUARD_LISTS`] name lie: `crates/reims-vgpu/src/graphics/tests` for
/// `reims-vgpu::graphics::tests::a_name`, whose file has `.rs` after that or is under it.
fn guards(text: &dyn Fn(&str) -> Option<String>) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for list in GUARD_LISTS {
        let list = text(list).unwrap_or_default();
        let word = |c: char| c.is_ascii_alphanumeric() || "_-:".contains(c);
        for name in list.split(|c| !word(c)) {
            let mut parts: Vec<_> = name.trim_matches(':').split("::").collect();
            parts.pop();
            // A name with no crate's before it is the window crate's own.
            if let Some((krate, module)) = parts.split_first()
                && krate.contains('-')
            {
                out.insert(format!("crates/{krate}/src/{}", module.join("/")));
            }
        }
    }
    out
}

/// The tests that find `path` by walking the tree, so that no text of theirs names it
/// (`ROOT_READERS`): each one's crate and its nextest filter.
fn walkers(
    path: &str,
    guards: &BTreeSet<String>,
    text: &dyn Fn(&str) -> Option<String>,
) -> Vec<(&'static str, &'static str)> {
    let mut out = Vec::new();
    let source = path.ends_with(".rs") && (under(path, "crates") || under(path, XTASK));
    if source && text(path).is_some_and(|t| QUEUE_CALLS.iter().any(|c| t.contains(c))) {
        out.push(("reims-vgpu-vulkan", "binary(=one_queue)"));
    }
    let named = |at: &String| under(path, at) || path.strip_suffix(".rs") == Some(at);
    if source && guards.iter().any(named) {
        out.push(("reims-vgpu-window", "test(/^features::/)"));
    }
    out
}

/// `path` from `base`, both from the repository's root, with its `.` and `..` resolved: empty for
/// the root itself, and none where it leaves the repository.
fn join(base: &str, path: &str) -> Option<String> {
    let mut parts: Vec<&str> = base.split('/').filter(|p| !p.is_empty()).collect();
    for part in path.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                parts.pop()?;
            }
            part => parts.push(part),
        }
    }
    Some(parts.join("/"))
}

/// The string literals of the Rust source `source`, each with where it starts, comments left out.
/// Escapes stay as written, as no path here has one.
pub fn literals(source: &str) -> Vec<(usize, &str)> {
    let bytes = source.as_bytes();
    let find = |from: usize, what: &str| {
        let rest = source.get(from..).unwrap_or_default();
        rest.find(what).map_or(bytes.len(), |at| from + at)
    };
    let mut out = Vec::new();
    let mut at = 0;
    while let Some(&byte) = bytes.get(at) {
        let next = bytes.get(at + 1).copied();
        match byte {
            b'/' if next == Some(b'/') => at = find(at, "\n"),
            b'/' if next == Some(b'*') => at = find(at + 2, "*/") + 2,
            // A raw string: r"..." or r#"..."#, and not the end of a name.
            b'r' if matches!(next, Some(b'"' | b'#'))
                && !(at > 0
                    && matches!(bytes[at - 1], b'_' | b'0'..=b'9' | b'A'..=b'Z' | b'a'..=b'z')
                    && bytes[at - 1] != b'b') =>
            {
                let hashes = bytes[at + 1..].iter().take_while(|b| **b == b'#').count();
                let start = at + 1 + hashes;
                if bytes.get(start) != Some(&b'"') {
                    at = start;
                    continue;
                }
                let end = find(start + 1, &format!("\"{}", "#".repeat(hashes)));
                out.push((start, source.get(start + 1..end).unwrap_or_default()));
                at = end + 1 + hashes;
            }
            b'"' => {
                let mut end = at + 1;
                while bytes.get(end).is_some_and(|b| *b != b'"') {
                    end += if bytes[end] == b'\\' { 2 } else { 1 };
                }
                out.push((at, source.get(at + 1..end).unwrap_or_default()));
                at = end + 1;
            }
            // A quote as a character; any other quote starts a character or a lifetime.
            b'\'' if next == Some(b'"') => at += 3,
            b'\'' if next == Some(b'\\') => at += 4,
            _ => at += 1,
        }
    }
    out
}

/// Where the modules of `source` that only tests compile lie: from a `#[cfg(test)]` at the start
/// of a line, before an inline module, to the `}` at the start of a line that ends it, as rustfmt
/// lays them out.
fn test_modules(source: &str) -> Vec<std::ops::Range<usize>> {
    let mut out = Vec::new();
    for (at, _) in source.match_indices("#[cfg(") {
        let rest = &source[at..];
        let gated = ["#[cfg(test)]", "#[cfg(all(test,"];
        let starts_line = at == 0 || source.as_bytes()[at - 1] == b'\n';
        if !starts_line || !gated.iter().any(|g| rest.starts_with(g)) {
            continue;
        }
        let item = rest.lines().find(|l| !l.starts_with("#["));
        let module = |l: &str| (l.starts_with("mod ") || l.starts_with("pub")) && l.ends_with('{');
        if item.is_some_and(|l| module(l) && l.contains("mod ")) {
            let end = rest.find("\n}").map_or(source.len(), |end| at + end);
            out.push(at..end);
        }
    }
    out
}

/// What the crates' sources read outside their crates, and the files that reach the repository's
/// root or `crates/` from their crate's directory, each with the [`Read::by`] of its crate.
#[derive(Debug, Default)]
pub struct Scan {
    pub reads: Vec<Read>,
    pub roots: Vec<(String, String)>,
}

/// What the Rust sources among `files`, the repository's, name outside their crate. A string that
/// starts with `../` is a path from its file (`include_str!`, `#[path]`) or from its crate's
/// directory (`CARGO_MANIFEST_DIR`, which a build script or a test joins it to). In a crate where
/// one of these is the root itself, or `crates/`, any string that is the path of a file or
/// directory from there counts too. This crate's own are left out: its tests always run. A string that only looks like such a path adds a crate; a path
/// made at run time from less than that is [`walkers`]'.
pub fn scan(
    crates: &[Crate],
    ctl: &[String],
    files: &[String],
    text: &dyn Fn(&str) -> Option<String>,
) -> Scan {
    let mut there: BTreeSet<&str> = BTreeSet::new();
    for file in files {
        let mut at = file.as_str();
        // Each directory above it, until one a file before this was in.
        while there.insert(at) {
            match at.rsplit_once('/') {
                Some((dir, _)) => at = dir,
                None => break,
            }
        }
    }
    let dirs: Vec<(&str, &str)> = (crates.iter().map(|c| (c.name.as_str(), c.dir.as_str())))
        .chain(ctl.iter().map(|dir| (CTL, dir.as_str())))
        .collect();
    let owner = |path: &str| {
        let owners = dirs.iter().filter(|(_, dir)| under(path, dir));
        owners.max_by_key(|(_, dir)| dir.len()).copied()
    };
    let mut out = Scan::default();
    // Each crate's bases, and its strings that may be paths from one: the string, its file, and
    // whether test code holds it.
    let mut bases: BTreeMap<&str, BTreeSet<String>> = BTreeMap::new();
    let mut named: BTreeMap<&str, Vec<(String, &str, bool)>> = BTreeMap::new();
    for file in files.iter().filter(|f| f.ends_with(".rs")) {
        let Some((by, dir)) = owner(file) else {
            continue;
        };
        if by == XTASK {
            continue;
        }
        let source = text(file).unwrap_or_default();
        // `..` alone is as often two dots or some other directory's parent.
        let from_crate = source.contains("CARGO_MANIFEST_DIR");
        let tests = test_modules(&source);
        let whole_file = tests_own(file, dir);
        for (at, literal) in literals(&source) {
            let test = whole_file || tests.iter().any(|t| t.contains(&at));
            // The directory a formatted name is in.
            let path = match literal.split_once('{') {
                Some((before, _)) => before.rsplit_once('/').map_or("", |(dir, _)| dir),
                None => literal,
            };
            let path = path
                .strip_prefix('/')
                .filter(|p| p.starts_with(".."))
                .unwrap_or(path);
            if path != ".." && !path.starts_with("../") {
                if !path.is_empty() && !path.starts_with(['.', '/']) {
                    named
                        .entry(by)
                        .or_default()
                        .push((path.to_owned(), file, test));
                }
                continue;
            }
            let beside = file.rsplit_once('/').map_or("", |(dir, _)| dir);
            for base in [beside, dir] {
                let Some(path) = join(base, path) else {
                    continue;
                };
                if path.is_empty() || path == "crates" {
                    // From the file's own directory `..` is a module's parent, never the root.
                    if base == dir && (literal != ".." || from_crate) {
                        out.roots.push((by.to_owned(), file.clone()));
                        bases.entry(by).or_default().insert(path);
                    }
                } else if there.contains(path.as_str()) && owner(&path).is_none_or(|o| o.0 != by) {
                    let (by, from) = (by.to_owned(), file.clone());
                    out.reads.push(Read {
                        by,
                        path,
                        from,
                        test,
                    });
                }
            }
        }
    }
    let tracked: BTreeSet<&str> = files.iter().map(String::as_str).collect();
    for (by, bases) in &bases {
        for (literal, from, test) in named.get(by).into_iter().flatten() {
            for base in bases {
                let Some(path) = join(base, literal) else {
                    continue;
                };
                // A lone word is as often no path: only a file's name counts.
                let path_like = literal.contains('/') || tracked.contains(path.as_str());
                if path_like
                    && there.contains(path.as_str())
                    && owner(&path).is_none_or(|o| o.0 != *by)
                {
                    out.reads.push(Read {
                        by: (*by).to_owned(),
                        path,
                        from: (*from).to_owned(),
                        test: *test,
                    });
                }
            }
        }
    }
    out.reads.sort();
    out.reads.dedup();
    out.roots.sort();
    out.roots.dedup();
    out
}

/// The workspace's crates, from `cargo metadata --no-deps`' JSON.
pub fn crates_of(metadata: &str) -> Option<Vec<Crate>> {
    let json = Json::parse(metadata)?;
    let root = json.get("workspace_root")?.text()?.replace('\\', "/");
    let dir_of = |path: &str| {
        let path = path.replace('\\', "/");
        let path = path.strip_prefix(&root)?.trim_start_matches('/');
        Some(
            path.trim_end_matches("Cargo.toml")
                .trim_end_matches('/')
                .to_owned(),
        )
    };
    let mut out = Vec::new();
    for package in json.get("packages")?.list() {
        let mut deps = Vec::new();
        for dep in package.get("dependencies")?.list() {
            // Those of the repository alone have a path.
            if dep.get("path").and_then(Json::text).is_some() {
                let tests_alone = dep.get("kind").and_then(Json::text) == Some("dev");
                deps.push((dep.get("name")?.text()?.to_owned(), tests_alone));
            }
        }
        out.push(Crate {
            name: package.get("name")?.text()?.to_owned(),
            dir: dir_of(package.get("manifest_path")?.text()?)?,
            deps,
        });
    }
    Some(out)
}

/// The directories of the crates among `files` that aren't of the library's workspace.
fn ctl_dirs(crates: &[Crate], files: &[String]) -> Vec<String> {
    let dirs = files.iter().filter_map(|f| f.strip_suffix("/Cargo.toml"));
    dirs.filter(|dir| under(dir, "crates") && !crates.iter().any(|c| c.dir == *dir))
        .map(str::to_owned)
        .collect()
}

/// `lock`, a Cargo.lock, less the lines that name metal2vulkan's commit: the committed file has
/// none, and the first build writes them (docs/development.md, "From a checkout to a VM").
fn without_pin(lock: &str) -> String {
    let pin = "source = \"git+https://github.com/steelbrain/metal2vulkan";
    lock.lines()
        .filter(|l| !l.starts_with(pin))
        .flat_map(|l| [l, "\n"])
        .collect()
}

/// `git args`' output in the repository's root.
fn git(args: &[&str]) -> Res<String> {
    let mut git = std::process::Command::new("git");
    crate::util::run_capture(git.args(args).current_dir(repo_root()))
}

/// The paths of a `-z` listing.
fn paths(listing: &str) -> impl Iterator<Item = String> + '_ {
    let paths = listing.split('\0').filter(|p| !p.is_empty());
    paths.map(str::to_owned)
}

/// The files changed since `rev`, committed or not, new ones git doesn't track or ignore among
/// them: since where this branch left it, where `rev` has moved on, as the tree has none of what
/// it took since.
fn changed(rev: &str) -> Res<Vec<String>> {
    // A REV that starts with a dash is refused by git, not read as an option.
    let commit = git(&[
        "rev-parse",
        "--verify",
        "--end-of-options",
        &format!("{rev}^{{commit}}"),
    ])?;
    let base = git(&["merge-base", commit.trim(), "HEAD"])?;
    let base = base.trim();
    println!("check: since {rev}, from {base}");
    let diff = git(&["diff", "--name-only", "--no-renames", "-z", base, "--"])?;
    let new = git(&["ls-files", "--others", "--exclude-standard", "-z"])?;
    let mut out: BTreeSet<String> = paths(&diff).chain(paths(&new)).collect();
    if out.contains("Cargo.lock") {
        let was = git(&["show", &format!("{base}:Cargo.lock")]).unwrap_or_default();
        let is = read(&repo_root().join("Cargo.lock")).unwrap_or_default();
        if without_pin(&was) == without_pin(&is) {
            println!("check: Cargo.lock differs only by the lines a build adds");
            out.remove("Cargo.lock");
        }
    }
    Ok(out.into_iter().collect())
}

/// The repository's files: those git tracks and `more`, which may be new or gone.
fn files(more: &[String]) -> Res<Vec<String>> {
    let listed = git(&["ls-files", "-z"])?;
    let files: BTreeSet<_> = paths(&listed).chain(more.iter().cloned()).collect();
    Ok(files.into_iter().collect())
}

/// [`Tree`], as the repository is.
fn tree(files: &[String]) -> Res<Tree> {
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned());
    let mut metadata = std::process::Command::new(cargo);
    metadata.args(["metadata", "--no-deps", "--format-version", "1"]);
    let metadata = crate::util::run_capture(metadata.current_dir(repo_root()))?;
    let crates = crates_of(&metadata).ok_or("cargo metadata: not the JSON it was")?;
    let ctl = ctl_dirs(&crates, files);
    let reads = scan(&crates, &ctl, files, &text).reads;
    Ok(Tree { crates, ctl, reads })
}

/// The file at `path` from the repository's root, none where it is gone or holds no text.
fn text(path: &str) -> Option<String> {
    read(&repo_root().join(path)).ok()
}

/// What the changes since `rev` reach, told on stdout.
pub fn selection(rev: &str) -> Res<Selection> {
    let changed = changed(rev)?;
    let tree = tree(&files(&changed)?)?;
    let sel = select(&tree, &changed, &text);
    println!("check: {} files changed, which reach:", changed.len());
    for line in sel.lines() {
        println!("  {line}");
    }
    Ok(sel)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn owned(names: &[&str]) -> Vec<String> {
        names.iter().map(|n| (*n).to_owned()).collect()
    }

    fn krate(name: &str, deps: &[(&str, bool)]) -> Crate {
        Crate {
            name: name.to_owned(),
            dir: format!("crates/{name}"),
            deps: deps.iter().map(|(n, d)| ((*n).to_owned(), *d)).collect(),
        }
    }

    fn a_read(by: &str, path: &str, test: bool) -> Read {
        Read {
            by: by.to_owned(),
            path: path.to_owned(),
            from: format!("{by}'s.rs"),
            test,
        }
    }

    /// `leaf`, which `mid` depends on, which `top` depends on; `side`'s tests alone depend on
    /// `mid`, and `far` depends on `side`.
    fn a_tree() -> Tree {
        Tree {
            crates: vec![
                krate("leaf", &[]),
                krate("mid", &[("leaf", false), ("leaf", true)]),
                krate("top", &[("mid", false)]),
                krate("side", &[("mid", true)]),
                krate("far", &[("side", false)]),
            ],
            ctl: owned(&["crates/ctl"]),
            reads: Vec::new(),
        }
    }

    fn picks(tree: &Tree, changed: &[&str]) -> Selection {
        select(tree, &owned(changed), &|_| None)
    }

    fn names(sel: &Selection) -> Vec<String> {
        assert_eq!(sel.whole, None);
        sel.linted()
    }

    /// A crate's change reaches what depends on it, at any depth, and a crate whose tests alone
    /// do, but not what depends on that one.
    #[test]
    fn a_change_reaches_what_depends_on_it() {
        let tree = a_tree();
        let sel = picks(&tree, &["crates/leaf/src/lib.rs"]);
        assert_eq!(names(&sel), ["leaf", "mid", "side", "top"]);
        assert_eq!(sel.crates["leaf"], "crates/leaf/src/lib.rs changed");
        assert_eq!(sel.crates["top"], "depends on mid");
        assert_eq!(sel.ctl, None);
        assert_eq!(names(&picks(&tree, &["crates/top/src/a.rs"])), ["top"]);
        // Reached by its tests first and then by its own change, it is followed all the same.
        let both = ["crates/leaf/src/lib.rs", "crates/side/src/lib.rs"];
        assert_eq!(
            names(&picks(&tree, &both)),
            ["far", "leaf", "mid", "side", "top"]
        );
        // A file under the name of a crate that only starts alike is no crate's.
        assert!(picks(&tree, &["crates/leafy/src/lib.rs"]).whole.is_some());
    }

    /// Another OS's lint names the window crate where a crate it lints is built on it, and only
    /// there.
    #[test]
    fn the_window_crate_is_named_where_it_is_built() {
        let tree = Tree {
            crates: vec![
                krate("leaf", &[]),
                krate(WINDOW, &[]),
                krate("mid", &[(WINDOW, false)]),
                krate("top", &[("mid", false)]),
            ],
            ..Tree::default()
        };
        let sel = picks(&tree, &["crates/top/src/lib.rs"]);
        assert_eq!(sel.linted(), ["top"]);
        assert_eq!(sel.cross_linted(), ["top", WINDOW]);
        let sel = picks(&tree, &["crates/leaf/src/lib.rs"]);
        assert_eq!(sel.cross_linted(), ["leaf"]);
        let sel = picks(&tree, &["crates/reims-vgpu-window/src/lib.rs"]);
        assert_eq!(sel.cross_linted(), ["mid", WINDOW, "top"]);
    }

    /// A change to a crate's tests reaches that crate alone.
    #[test]
    fn a_change_to_tests_reaches_no_other_crate() {
        let tree = a_tree();
        for file in [
            "tests/a.rs",
            "src/b/tests.rs",
            "src/b/tests/c.rs",
            "README.md",
        ] {
            let sel = picks(&tree, &[&format!("crates/leaf/{file}")]);
            assert_eq!(names(&sel), ["leaf"], "{file}");
        }
    }

    /// A changed file that another crate's code reads reaches that crate and what depends on it,
    /// and one its tests alone read, its tests alone.
    #[test]
    fn a_change_reaches_the_crates_that_read_it() {
        let mut tree = a_tree();
        tree.reads = vec![
            a_read("mid", "tests/shaders", false),
            a_read("leaf", "crates/top/src/a.rs", true),
            a_read(CTL, "docs/a.md", true),
        ];
        let sel = picks(&tree, &["tests/shaders/a.metallib"]);
        assert_eq!(names(&sel), ["mid", "side", "top"]);
        let sel = picks(&tree, &["crates/top/src/a.rs"]);
        assert_eq!(names(&sel), ["top"]);
        assert_eq!(sel.tests(), (owned(&["leaf", "top", "xtask"]), None));
        let sel = picks(&tree, &["docs/a.md"]);
        assert_eq!(names(&sel), [""; 0]);
        assert!(sel.ctl.unwrap().starts_with("docs/a.md changed"));
        // Of the shaders, only the directory read.
        assert!(picks(&tree, &["tests/shaders-old/a"]).whole.is_some());
    }

    /// What every crate is built with, and a file no rule knows, reach the whole workspace; docs
    /// reach this crate's tests alone.
    #[test]
    fn in_doubt_the_whole_workspace() {
        let tree = a_tree();
        for (file, ctl) in [
            ("Cargo.toml", false),
            ("Cargo.lock", false),
            ("crates/leaf/Cargo.toml", false),
            (".config/nextest.toml", false),
            (".cargo/config.toml", true),
            ("rust-toolchain.toml", true),
            ("clippy.toml", true),
            ("a-new-thing/file", true),
            ("crates/gone/src/lib.rs", true),
        ] {
            let sel = picks(&tree, &["docs/b.md", file]);
            assert!(sel.whole.is_some(), "{file}");
            assert_eq!(sel.ctl.is_some(), ctl, "{file}");
        }
        for file in ["docs/b.md", "README.md", "vendor/qemu", "guest/kext/a.cpp"] {
            let sel = picks(&tree, &[file]);
            assert_eq!(names(&sel), [""; 0], "{file}");
            assert_eq!(sel.tests(), (owned(&["xtask"]), None), "{file}");
            assert_eq!(sel.ctl, None, "{file}");
        }
        assert!(picks(&tree, &["Makefile"]).ctl.is_some());
        let sel = picks(&tree, &["crates/ctl/src/main.rs"]);
        assert_eq!(names(&sel), [""; 0]);
        assert_eq!(sel.ctl.unwrap(), "crates/ctl/src/main.rs changed");
    }

    /// The tests that walk the tree run where a changed file has what they look for, by name.
    #[test]
    fn walking_tests_run_alone() {
        let tree = Tree {
            crates: vec![
                krate("leaf", &[]),
                krate("reims-vgpu-vulkan", &[]),
                krate("reims-vgpu-window", &[]),
            ],
            ..Tree::default()
        };
        let call = QUEUE_CALLS[1];
        let text = |path: &str| {
            let text = match path {
                "crates/leaf/src/a.rs" => format!("api.{call}(queue)"),
                "crates/reims-vgpu-window/features.md" => {
                    "`test: leaf-x::a::tests::name`, `test: own::name`".to_owned()
                }
                _ => return None,
            };
            Some(text)
        };
        let tests = |path: &str| select(&tree, &owned(&[path]), &text).tests();
        assert_eq!(
            tests("crates/leaf/src/a.rs"),
            (
                owned(&["leaf", "reims-vgpu-vulkan", "xtask"]),
                Some(
                    "package(=leaf) | (package(=reims-vgpu-vulkan) & binary(=one_queue)) | \
                     package(=xtask)"
                        .to_owned()
                )
            )
        );
        assert_eq!(
            tests("crates/leaf/src/b.rs"),
            (owned(&["leaf", "xtask"]), None)
        );
        let guards = guards(&text);
        assert_eq!(
            guards,
            BTreeSet::from(["crates/leaf-x/src/a/tests".to_owned()])
        );
        let window = |path: &str| walkers(path, &guards, &text).len();
        assert_eq!(window("crates/leaf-x/src/a/tests.rs"), 1);
        assert_eq!(window("crates/leaf-x/src/a/tests/b.rs"), 1);
        assert_eq!(window("crates/leaf-x/src/a.rs"), 0);
    }

    /// Two filters for one crate, or one and all its tests, are all its tests, and a crate linted
    /// is tested whole.
    #[test]
    fn a_filter_never_leaves_out_what_another_reason_takes() {
        let mut sel = Selection::default();
        sel.test("a", String::new(), Some("test(x)"));
        sel.test("a", String::new(), Some("test(x)"));
        assert_eq!(sel.tests().1.unwrap(), "(package(=a) & test(x))");
        sel.crates.insert("a".to_owned(), String::new());
        assert_eq!(sel.tests(), (owned(&["a"]), None));
        sel.crates.clear();
        sel.test("a", String::new(), Some("test(y)"));
        assert_eq!(sel.tests(), (owned(&["a"]), None));
        sel.test("a", String::new(), Some("test(x)"));
        assert_eq!(sel.tests(), (owned(&["a"]), None));
    }

    #[test]
    fn paths_join_from_the_root() {
        assert_eq!(
            join("crates/a/src", "../../b/x.rs").as_deref(),
            Some("crates/b/x.rs")
        );
        assert_eq!(join("crates/a", "../..").as_deref(), Some(""));
        assert_eq!(join("crates", "./a//b/").as_deref(), Some("crates/a/b"));
        assert_eq!(join("crates", "../../x"), None);
    }

    /// Strings are read past comments, quotes as characters, lifetimes, escapes and raw strings.
    #[test]
    fn literals_are_the_strings_of_the_code() {
        let source = r###"
// "a comment's"
/* "another's" */
fn a<'a>(b: &'a str) { f('"', "one", '\'', "t\"wo", b"three"); }
const C: &str = r#"fo"ur"#; let var"###;
        let source = format!("{source} = \"five\";");
        let found: Vec<_> = literals(&source).into_iter().map(|(_, l)| l).collect();
        assert_eq!(found, ["one", "t\\\"wo", "three", "fo\"ur", "five"]);
    }

    /// Each kind of path the tree's sources reach out of their crate with.
    #[test]
    fn scan_finds_what_sources_read_outside_their_crate() {
        let sources = [
            (
                "crates/leaf/src/a/b.rs",
                "const A: &[u8] = include_bytes!(\"../../../../tests/shaders/a.metallib\");\n\
                 const OWN: &str = include_str!(\"../lib.rs\");\n\
                 const NONE: &str = \"../nowhere\";\n\
                 #[cfg(test)]\nmod tests {\n    const T: &str = include_str!(\"../../../top/src/t.rs\");\n}\n",
            ),
            ("crates/leaf/src/lib.rs", "if name == \"..\" {}"),
            ("crates/top/build.rs", "dir.join(\"../../guest/set\")"),
            ("crates/top/src/t.rs", "\"docs/a.md\""),
            (
                "crates/ctl/src/lines.rs",
                "env!(\"CARGO_MANIFEST_DIR\").join(\"..\"); [\"leaf/src/lib.rs\", \"leaf\", \"gone/a.rs\"]",
            ),
            (
                "crates/ctl/src/tests.rs",
                "concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/../top/src/t.rs\")",
            ),
        ];
        let mut files = owned(&["tests/shaders/a.metallib", "guest/set/x", "docs/a.md"]);
        files.extend(sources.iter().map(|(path, _)| (*path).to_owned()));
        let text = |path: &str| {
            let found = sources.iter().find(|(p, _)| *p == path);
            found.map(|(_, text)| (*text).to_owned())
        };
        let crates = [krate("leaf", &[]), krate("top", &[])];
        let scan = scan(&crates, &owned(&["crates/ctl"]), &files, &text);
        let read = |by: &str, path: &str, from: &str, test: bool| Read {
            by: by.to_owned(),
            path: path.to_owned(),
            from: from.to_owned(),
            test,
        };
        assert_eq!(
            scan.reads,
            [
                read(
                    "leaf",
                    "crates/top/src/t.rs",
                    "crates/leaf/src/a/b.rs",
                    true
                ),
                read(
                    "leaf",
                    "tests/shaders/a.metallib",
                    "crates/leaf/src/a/b.rs",
                    false
                ),
                read(
                    CTL,
                    "crates/leaf/src/lib.rs",
                    "crates/ctl/src/lines.rs",
                    false
                ),
                read(CTL, "crates/top/src/t.rs", "crates/ctl/src/tests.rs", true),
                read("top", "guest/set", "crates/top/build.rs", false),
            ]
        );
        let ctl = (CTL.to_owned(), "crates/ctl/src/lines.rs".to_owned());
        assert_eq!(scan.roots, [ctl]);
    }

    #[test]
    fn crates_of_reads_cargo_metadata() {
        let json = r#"{"packages":[{"name":"a","manifest_path":"/w/crates/a/Cargo.toml",
            "dependencies":[{"name":"log","kind":null},
                {"name":"b","kind":null,"path":"/w/crates/b"},
                {"name":"c","kind":"dev","path":"/w/crates/c"}]}],"workspace_root":"/w"}"#;
        let a = krate("a", &[("b", false), ("c", true)]);
        assert_eq!(crates_of(json), Some(vec![a]));
        assert_eq!(crates_of("{}"), None);
    }

    /// The lines of metal2vulkan's commit, which the first build adds, are no change.
    #[test]
    fn a_lock_a_build_wrote_is_the_one_committed() {
        let committed = "name = \"metal2vulkan\"\nversion = \"0.2.0\"\n";
        let built = "name = \"metal2vulkan\"\nversion = \"0.2.0\"\n\
                     source = \"git+https://github.com/steelbrain/metal2vulkan?rev=1#1\"\n";
        assert_eq!(without_pin(built), without_pin(committed));
        assert_ne!(without_pin(built), without_pin("version = \"0.3.0\"\n"));
    }

    /// The files of the library's crates that reach the repository's root. What they read from
    /// there [`scan`] finds where a string of the crate is its path. For a file that walks
    /// directories, or makes its paths of less, [`walkers`] has a rule. A new one is added here
    /// once one of the two holds for it.
    const ROOT_READERS: [&str; 4] = [
        // Asks git of the tree, and names the library's crates.
        "crates/reims-vgpu-c/build.rs",
        "crates/reims-vgpu-c/src/build_stamp.rs",
        // Reads each crate's Cargo.toml, a change to which reaches the whole workspace.
        "crates/reims-vgpu-bt-arbiter/src/tier2/tests.rs",
        // walkers
        "crates/reims-vgpu-vulkan/tests/one_queue.rs",
    ];

    /// This tree's own reads: every file that reaches the root is known, and what turned GitHub's
    /// check red in December 2026, a change to a line the wireless crates log, which reims-ctl's
    /// list of them is held against, reaches `make check-ctl`.
    #[test]
    fn this_trees_reads_are_known() {
        let files = files(&[]).unwrap();
        let tree = tree(&files).unwrap();
        let scan = scan(&tree.crates, &tree.ctl, &files, &text);
        let roots: BTreeSet<_> = (scan.roots.iter().filter(|(by, _)| by != CTL))
            .map(|(_, from)| from.as_str())
            .collect();
        assert_eq!(roots, BTreeSet::from(ROOT_READERS));

        let pick = |path: &str| select(&tree, &owned(&[path]), &text);
        let radio = pick("crates/reims-vgpu-awdl-radio/src/serve.rs");
        assert_eq!(radio.linted(), ["reims-vgpu-awdl-radio"]);
        assert!(radio.ctl.unwrap().contains("wireless/lines.rs"));
        let vulkan = pick("crates/reims-vgpu-vulkan/src/lib.rs");
        assert_eq!(
            vulkan.linted(),
            [
                "reims-vgpu",
                "reims-vgpu-c",
                "reims-vgpu-vulkan",
                "reims-vgpu-window"
            ]
        );
        // Text of reims-ctl's that the Vulkan crate's tests hold theirs against.
        let ctl = pick("crates/reims-ctl/src/runtime.rs");
        assert_eq!(ctl.whole, None);
        assert!(ctl.ctl.is_some());
        assert!(ctl.tests().0.contains(&"reims-vgpu-vulkan".to_owned()));
        assert_eq!(ctl.linted(), [""; 0]);
    }
}
