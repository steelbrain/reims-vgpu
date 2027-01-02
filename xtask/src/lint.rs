//! The tree's lints that read files, not code:
//! - the testkit manifest check (D50): the testkits stay out of the product. The Vulkan crate's
//!   `core` module declares its `testkit` module under `#[cfg(any(test, feature = "testkit"))]`,
//!   and only dev-dependencies turn on any crate's feature of that name, so a product build cannot
//!   name it, and has none of the video crate's test-only delays (`video_delay`);
//! - the paths' check ([`windows_paths`]): every path git tracks checks out on Windows;
//! - the thread-local variables' ([`thread_locals`]): none of the library's has a destructor;
//! - the library's pipes' and socket pairs' ([`pairs`]): each is one that a write cannot end the
//!   host by;
//! - README.md's ([`readme`]): it stays a short introduction, and its links lead somewhere.

/// A check's result: errors fail the command.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Report {
    pub errors: Vec<String>,
}

/// The gate core's `core.rs` puts on its testkit module.
const GATE: &str = "#[cfg(any(test, feature = \"testkit\"))]";

/// Checks core's `core.rs` (`lib`, its text) and the crates' manifests (path, text).
pub fn testkit_manifests(lib: &str, manifests: &[(String, String)]) -> Report {
    let mut rep = Report::default();
    let mut prev = "";
    for (i, line) in lib.lines().enumerate() {
        let t = line.trim();
        if (t.starts_with("pub mod testkit") || t.starts_with("mod testkit")) && prev != GATE {
            rep.errors.push(format!(
                "crates/reims-vgpu-vulkan/src/core.rs:{}: `mod testkit` must be under {GATE} (D50)",
                i + 1
            ));
        }
        if !t.is_empty() {
            prev = t;
        }
    }
    for (path, text) in manifests {
        let mut section = String::new();
        for (i, line) in text.lines().enumerate() {
            let t = line.trim();
            if t.starts_with('[') {
                section = t.to_owned();
                continue;
            }
            let dev = section.contains("dev-dependencies");
            let deps = section.contains("dependencies");
            if deps && !dev && t.contains("\"testkit\"") {
                rep.errors.push(format!(
                    "{path}:{}: the `testkit` feature outside [dev-dependencies] (D50)",
                    i + 1
                ));
            }
            if section == "[features]" && t.starts_with("default") && t.contains("testkit\"") {
                rep.errors.push(format!(
                    "{path}:{}: `testkit` in the default features (D50)",
                    i + 1
                ));
            }
        }
    }
    rep
}

/// The thread-local variables of the library's that keep a destructor, by the end of their file's
/// path and their name.
const WITH_A_DESTRUCTOR: [(&str, &str); 2] = [
    // Registered as a thread of ours starts (`core::work::thread`).
    ("os/linux/thread_times.rs", "KEPT"),
    // Windows', whose std keeps the destructors itself, under no lock of the loader's.
    ("wake/windows.rs", "TIMER"),
];

/// The library's files that are the tests' own by the line that names them (`#[cfg(test)] mod`), and
/// not by their path.
const TESTS_FILES: [&str; 2] = ["src/rt_test_end.rs", "decode/fuzz.rs"];

/// Checks the thread-local variables of the library's sources (path, text), but its tests': each is a
/// `Cell`, whose value a thread leaves with no destructor to run, or lies in a `ManuallyDrop`, and
/// what a scope puts in it the scope takes out. A destructor is registered at a thread's first use of
/// the variable, under the lock a `dlopen` holds until the disk has given its library, so the thread
/// could wait for the disk in the middle of a guest's call (`core::work::thread`'s
/// `register_thread_locals`).
pub fn thread_locals(sources: &[(String, String)]) -> Report {
    let mut rep = Report::default();
    for (path, text) in sources {
        let tests_file = TESTS_FILES.iter().any(|file| path.ends_with(file));
        if tests_file || path.contains("/tests") || path.contains("testkit") {
            continue;
        }
        // Whether the line lies in a module of the tests', and in a `thread_local!`; and whether the
        // attribute above the line, or above the `thread_local!`, is the tests'.
        let (mut tests_module, mut inside) = (false, false);
        let (mut tests_own, mut block_is_tests) = (false, false);
        for (at, line) in text.lines().enumerate() {
            if tests_module {
                tests_module = line != "}";
                continue;
            }
            if tests_own && line.contains("mod ") && line.ends_with('{') {
                (tests_module, tests_own) = (true, false);
                continue;
            }
            let line = line.trim();
            if line.starts_with("thread_local!") {
                (inside, block_is_tests) = (true, tests_own);
            }
            if inside
                && let Some((name, rest)) =
                    (line.split_once("static ")).and_then(|(_, of)| of.split_once(": "))
            {
                let kept = (WITH_A_DESTRUCTOR.iter())
                    .any(|(file, of)| path.ends_with(file) && *of == name);
                let of = rest.trim_start_matches("std::cell::");
                let plain = ["Cell<", "(Cell<", "ManuallyDrop<"]
                    .iter()
                    .any(|plain| of.starts_with(plain));
                if !(kept || plain || tests_own || block_is_tests) {
                    rep.errors.push(format!(
                        "{path}:{}: the thread-local variable {name} may have a destructor, whose \
                         registration can wait for the disk: put it in a ManuallyDrop, and take out \
                         what is put in it",
                        at + 1
                    ));
                }
            }
            if line == "}" || line.ends_with(");") {
                inside = false;
            }
            if !line.starts_with("//") {
                tests_own = line.starts_with("#[cfg(") && line.contains("test");
            }
        }
    }
    rep
}

/// The library's files that make a pipe or a socket pair, each with what keeps a write to it from
/// ending a host that does not ignore `SIGPIPE`, as a program in C.
const PAIRS: [(&str, &str); 4] = [
    (
        "reims-vgpu/src/battery/sleep.rs",
        "the waker holds both ends",
    ),
    (
        "reims-vgpu-graphics/src/wake/unix.rs",
        "`Wake` holds both ends",
    ),
    (
        "reims-vgpu-window/src/native/linux/wayland_dnd.rs",
        "the other program writes to it, and the library reads",
    ),
    (
        "reims-vgpu-wireless/src/bluetooth/device.rs",
        "nothing is written: one end's close is the word",
    ),
];

/// Checks that the library's `sources` (path, text) make no pipe and no socket pair but those of
/// [`PAIRS`], its tests' left out. A write to one whose other end is closed ends the process by
/// `SIGPIPE` where the host does not ignore it: on macOS a write to either, on Linux one to a pipe,
/// as Rust's own socket writes ask for no signal there.
pub fn pairs(sources: &[(String, String)]) -> Report {
    let mut rep = Report::default();
    for (path, text) in sources {
        if path.contains("/tests") || PAIRS.iter().any(|(file, _)| path.ends_with(file)) {
            continue;
        }
        let mut tests_own = false;
        let mut tests_module = false;
        for (at, line) in text.lines().enumerate() {
            if tests_module {
                tests_module = line != "}";
                continue;
            }
            if tests_own && line.contains("mod ") && line.ends_with('{') {
                (tests_module, tests_own) = (true, false);
                continue;
            }
            let line = line.trim();
            if line.starts_with("//") {
                continue;
            }
            let makes = ["UnixStream::pair(", "pipe(", "pipe2(", "socketpair("];
            if !tests_own && makes.iter().any(|make| line.contains(make)) {
                rep.errors.push(format!(
                    "{path}:{}: a write to a pipe or socket whose other end is closed ends a host \
                     that does not ignore SIGPIPE: let the writer hold both ends, as the battery's \
                     waker does, and name the file in xtask's lint::PAIRS",
                    at + 1
                ));
            }
            tests_own = line.starts_with("#[cfg(") && line.contains("test");
        }
    }
    rep
}

/// The names Windows keeps for devices, beside `COM1` to `COM9` and `LPT1` to `LPT9`: no file or
/// directory there takes one, in any case, with or without an extension (`aux.rs` as much as
/// `aux`), as git for Windows reads them (`is_valid_win32_path`, under `core.protectNTFS`, on by
/// default).
const WINDOWS_DEVICES: [&str; 6] = ["CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"];

/// The characters no Windows file name holds, beside the control characters.
const WINDOWS_REFUSED: &str = "<>:\"|?*\\";

/// Whether `name`, one component of a path, is a device name Windows keeps ([`WINDOWS_DEVICES`],
/// `COM1` to `LPT9`): its part before the first dot, less the spaces that end it, in any case.
fn windows_device(name: &str) -> bool {
    let base = name
        .split('.')
        .next()
        .unwrap_or_default()
        .trim_end_matches(' ');
    let upper = base.to_ascii_uppercase();
    WINDOWS_DEVICES.contains(&upper.as_str())
        || (upper.len() == 4
            && (upper.starts_with("COM") || upper.starts_with("LPT"))
            && matches!(upper.as_bytes()[3], b'1'..=b'9'))
}

/// Checks the paths git tracks (`git ls-files`, `/`-separated) for what a Windows checkout
/// refuses: a component that is a device name ([`windows_device`]), holds a character Windows
/// refuses or a control character, or ends in a dot or a space; and for two paths, or two
/// directories, whose names differ only by case, which Windows' file systems hold as one. Git
/// for Windows checks out no tree with the first ("invalid path"), so a Windows clone of it
/// fails, and potluck seeds no workspace of it there; the second leaves one file of the two.
pub fn windows_paths(paths: &[String]) -> Report {
    let mut rep = Report::default();
    // Each path and directory, by its lowercase form, to its first spelling.
    let mut seen: std::collections::BTreeMap<String, String> = Default::default();
    for path in paths {
        let mut prefix = String::new();
        for name in path.split('/') {
            if !prefix.is_empty() {
                prefix.push('/');
            }
            prefix.push_str(name);
            if windows_device(name) {
                rep.errors.push(format!(
                    "{path}: `{name}` is a device name Windows keeps (CON, PRN, AUX, NUL, COM1 to \
                     COM9, LPT1 to LPT9), which no file there takes, with or without an extension"
                ));
            } else if let Some(c) = name
                .chars()
                .find(|&c| WINDOWS_REFUSED.contains(c) || c.is_ascii_control())
            {
                rep.errors.push(format!(
                    "{path}: `{name}` holds {c:?}, which no Windows file name holds"
                ));
            } else if name.ends_with('.') || name.ends_with(' ') {
                rep.errors.push(format!(
                    "{path}: `{name}` ends in a dot or a space, which Windows drops from a name"
                ));
            }
            let first = seen
                .entry(prefix.to_lowercase())
                .or_insert_with(|| prefix.clone());
            if *first != prefix {
                rep.errors.push(format!(
                    "{prefix} and {first} differ only by case, and Windows holds them as one"
                ));
                // Once for the two, not for each path below them.
                *first = prefix.clone();
            }
        }
    }
    rep.errors.dedup();
    rep
}

/// The most words README.md has: it introduces the project to someone who visits it for the first
/// time, and what a user or a contributor looks up is in `docs/` (AGENTS.md, "Rules for changing
/// code").
const README_WORDS: usize = 400;

/// Checks README.md (`text`): it has no more than [`README_WORDS`] words, and `exists` finds each
/// file of the repository it links to or shows.
pub fn readme(text: &str, exists: impl Fn(&str) -> bool) -> Report {
    let mut rep = Report::default();
    let words = text.split_whitespace().count();
    if words > README_WORDS {
        rep.errors.push(format!(
            "README.md has {words} words, and {README_WORDS} are the most: it is an introduction \
             for a first visit, so put details, tested systems and how-tos into docs/"
        ));
    }
    for link in text.split("](").skip(1) {
        let Some((to, _)) = link.split_once(')') else {
            continue;
        };
        let path = to.split_once('#').map_or(to, |(path, _)| path);
        if !path.is_empty() && !path.contains("://") && !exists(path) {
            rep.errors
                .push(format!("README.md links to {path}, which is not there"));
        }
    }
    rep
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A thread-local variable that may have a destructor is refused, but in the tests and the two
    /// that are named, each in its file.
    #[test]
    fn a_thread_local_with_a_destructor_is_refused() {
        let checked = |path: &str, text: &str| {
            let rep = thread_locals(&[(path.to_owned(), text.to_owned())]);
            rep.errors.len()
        };
        let block = |of: &str| format!("thread_local! {{\n    /// It.\n    {of}\n}}\n");
        let held = block("static A: RefCell<Option<Held>> = const { RefCell::new(None) };");
        assert_eq!(checked("crates/a/src/a.rs", &held), 1);
        assert_eq!(checked("crates/a/src/testkit/a.rs", &held), 0);
        assert_eq!(checked("crates/a/src/a/tests.rs", &held), 0);
        assert_eq!(checked("a.rs", &format!("#[cfg(test)]\n{held}")), 0);
        assert_eq!(
            checked("a.rs", &format!("#[cfg(test)]\nmod tests {{\n{held}}}")),
            0
        );
        let after =
            format!("#[cfg(any(test, feature = \"testkit\"))]\nmod fake {{\n    x\n}}\n{held}");
        assert_eq!(checked("a.rs", &after), 1);
        let two = format!("#[cfg(test)]\n{held}\n{held}");
        assert_eq!(checked("a.rs", &two), 1);
        assert_eq!(
            checked(
                "a.rs",
                &block("static A: Cell<bool> = const { Cell::new(false) };")
            ),
            0
        );
        assert_eq!(
            checked("a.rs", &block("static A: ManuallyDrop<RefCell<Vec<u8>>> =")),
            0
        );
        assert_eq!(
            checked(
                "a.rs",
                "thread_local!(static A: Held = Held::new());\nstatic B: C = D;"
            ),
            1
        );
        let kept = block("static KEPT: Kept = const { Kept(Cell::new(0)) };");
        assert_eq!(checked("crates/a/src/os/linux/thread_times.rs", &kept), 0);
        assert_eq!(checked("crates/a/src/os/linux/threads.rs", &kept), 1);
    }

    /// A pipe or a socket pair in a file that is not named is refused, but in the tests.
    #[test]
    fn a_pair_that_no_one_looked_at_is_refused() {
        let checked = |path: &str, text: &str| pairs(&[(path.to_owned(), text.to_owned())]);
        let pair = "let (a, b) = UnixStream::pair()?;\n";
        let pipe = "if unsafe { libc::pipe(fds.as_mut_ptr()) } != 0 {\n";
        for made in [pair, pipe] {
            assert_eq!(checked("crates/a/src/a.rs", made).errors.len(), 1, "{made}");
            assert!(checked("crates/a/src/a/tests.rs", made).errors.is_empty());
            let own = format!("#[cfg(test)]\nmod tests {{\n    {made}}}\n");
            assert!(checked("crates/a/src/a.rs", &own).errors.is_empty());
        }
        for (file, _) in PAIRS {
            assert!(checked(&format!("crates/{file}"), pair).errors.is_empty());
        }
        assert!(checked("a.rs", "// UnixStream::pair()\n").errors.is_empty());
    }

    /// This tree's README.md passes; one that grew past the limit, or links to a file that moved,
    /// fails.
    #[test]
    fn the_readme_stays_a_short_introduction() {
        let root = crate::util::repo_root();
        let exists = |p: &str| root.join(p).exists();
        let ours = std::fs::read_to_string(root.join("README.md")).unwrap();
        assert_eq!(readme(&ours, exists).errors, Vec::<String>::new());
        let long = "word ".repeat(README_WORDS);
        assert!(readme(&long, exists).errors.is_empty());
        let r = readme(&format!("{long}more"), exists);
        assert_eq!(r.errors.len(), 1, "{:#?}", r.errors);
        let r = readme(
            "[a](docs/gone.md#x) [b](https://example.com) [c](#d)",
            exists,
        );
        assert_eq!(
            r.errors,
            ["README.md links to docs/gone.md, which is not there"]
        );
    }

    /// A path holding a device name Windows keeps, with an extension or none, in any case, fails,
    /// as `aux.rs` failed every Windows checkout; names that only start like one pass.
    #[test]
    fn windows_paths_refuses_the_device_names_windows_keeps() {
        let paths = |p: &[&str]| p.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        for bad in [
            "crates/reims-restore/src/aux.rs",
            "aux",
            "docs/NUL",
            "a/Con.txt/b.rs",
            "prn.tar.gz",
            "COM1.log",
            "x/lpt9",
            "aux .rs",
            "conout$.md",
        ] {
            let r = windows_paths(&paths(&[bad]));
            assert_eq!(r.errors.len(), 1, "{bad}: {:#?}", r.errors);
            assert!(
                r.errors[0].contains("device name"),
                "{bad}: {}",
                r.errors[0]
            );
        }
        let fine = [
            "crates/reims-restore/src/aux_storage.rs",
            "auxiliary.rs",
            "console.rs",
            "nullable/x",
            "com10.rs",
            "lpt0",
            "com.rs",
            "src/con-test.rs",
        ];
        assert_eq!(windows_paths(&paths(&fine)).errors, Vec::<String>::new());
    }

    /// A name with a character Windows refuses, or ending in a dot or a space, fails; so do two
    /// paths or directories that differ only by case, once for the pair.
    #[test]
    fn windows_paths_refuses_characters_endings_and_case_twins() {
        let paths = |p: &[&str]| p.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        for bad in [
            "a:b.rs",
            "q?",
            "x/<y>",
            "pipe|",
            "star*",
            "quote\"",
            "back\\slash",
            "tab\t",
            "dot.",
            "space ",
        ] {
            assert_eq!(windows_paths(&paths(&[bad])).errors.len(), 1, "{bad:?}");
        }
        let r = windows_paths(&paths(&["src/Foo.rs", "src/foo.rs"]));
        assert_eq!(r.errors.len(), 1, "{:#?}", r.errors);
        assert!(r.errors[0].contains("differ only by case"));
        let r = windows_paths(&paths(&["Docs/a.md", "docs/b.md", "docs/c.md"]));
        assert_eq!(r.errors.len(), 1, "{:#?}", r.errors);
        assert!(r.errors[0].starts_with("docs and Docs"), "{}", r.errors[0]);
        assert!(
            windows_paths(&paths(&["docs/a.md", "docs/b.md"]))
                .errors
                .is_empty()
        );
    }

    #[test]
    fn testkit_manifests_checks_the_gate_and_the_manifests() {
        let lib = "#[cfg(any(test, feature = \"testkit\"))]\npub mod testkit;\npub mod real;\n";
        let manifests = vec![(
            "crates/a/Cargo.toml".to_owned(),
            concat!(
                "[dependencies]\n",
                "reims-vgpu-vulkan = { path = \"x\", features = [\"testkit\"] }\n",
                "reims-vgpu-video = { path = \"x\", features = [\"testkit\"] }\n",
                "[dev-dependencies]\n",
                "reims-vgpu-vulkan = { path = \"x\", features = [\"testkit\"] }\n",
                "[features]\n",
                "testkit = [\"reims-vgpu-video/testkit\"]\n",
                "default = [\"reims-vgpu-video/testkit\"]\n",
            )
            .to_owned(),
        )];
        let r = testkit_manifests(lib, &manifests);
        assert_eq!(r.errors.len(), 3, "{:#?}", r.errors);
        for (error, line) in r.errors.iter().zip([2, 3, 8]) {
            assert!(error.contains(&format!("Cargo.toml:{line}:")), "{error}");
        }
        assert!(testkit_manifests(lib, &[]).errors.is_empty());
        let ungated = testkit_manifests("pub mod testkit;\n", &[]);
        assert_eq!(ungated.errors.len(), 1);
        assert!(ungated.errors[0].contains("core.rs:1"));
    }
}
