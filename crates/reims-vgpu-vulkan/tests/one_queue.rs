//! The window's presents stay on the one queue rt submits all its work on (docs/lessons.md): a
//! scan of every Rust source of the repository, the files under `crates/` and `xtask/` (build
//! trees, `target` and `target-*`, left out), for the calls that take a Vulkan queue (ash's
//! `get_device_queue` and `get_device_queue2`) and that present (ash's `queue_present`,
//! `vkQueuePresentKHR`), their `//` comments cut. Each must be one of the two places [`ALLOWED`]
//! names, by file and call: the VA-API arm's own device's queue, which never presents, and the
//! window's present in the closure `rt_platform::swapchain` runs inside rt's
//! `Device::with_present_queue`. A new place fails the test until it is reviewed and named there.
//! It runs at test time alone: nothing runs beside the library's work.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::{Path, PathBuf};

/// The call that takes a queue of a device, split so this file holds neither name.
const TAKE: &str = concat!("get_device", "_queue");
/// The call that presents.
const PRESENT: &str = concat!("queue", "_present");

/// The rule and why, which a failure ends with.
const RULE: &str = "every present goes inside rt's `Device::with_present_queue`, on the one queue \
                    rt submits all its work on, and no Vulkan queue is taken but the VA-API arm's \
                    own device's, since a present on any queue but the one rt submits on lost the \
                    device on GTX 10-series cards (docs/lessons.md)";

/// A place a call of [`TAKE`] or [`PRESENT`] may stand.
struct Allowed {
    /// The file, from the repository's root.
    file: &'static str,
    /// The call's line, as the file holds it, trimmed.
    call: &'static str,
    /// Where the call must sit: the line that opens the closure it is in, and the call the file
    /// passes that closure to after the closure's end.
    inside: Option<(&'static str, &'static str)>,
}

/// The two places, each found once.
const ALLOWED: [Allowed; 2] = [
    // The VA-API arm's spin flag: a device of its own, whose one queue never presents.
    Allowed {
        file: "crates/reims-vgpu-video/src/vaapi/va/spin.rs",
        call: concat!(
            "let queue = unsafe { device.get_device",
            "_queue(family, 0) };"
        ),
        inside: None,
    },
    // The window's present, on the queue rt hands the closure under its lock.
    Allowed {
        file: "crates/reims-vgpu-vulkan/src/rt_platform/swapchain.rs",
        call: concat!(
            "let presented = unsafe { api.queue",
            "_present(queue, &info) };"
        ),
        inside: Some((
            "let present = |queue: vk::Queue| {",
            "with_present_queue(present)",
        )),
    },
];

/// The repository's root, from the crate's directory, which cargo and nextest give a test
/// process: read at run time, so the test is the same binary in every worktree.
fn root() -> PathBuf {
    let dir = std::env::var_os("CARGO_MANIFEST_DIR")
        .map(PathBuf::from)
        .expect("CARGO_MANIFEST_DIR: run the tests with cargo or nextest");
    let root = dir.join("../..");
    assert!(
        root.join("Cargo.toml").is_file() && root.join("crates").is_dir(),
        "no repository root at {}",
        root.display()
    );
    root
}

/// The `.rs` files under `dir`, by their paths from `root` with `/` between the parts; no build
/// tree (a directory named `target` or `target-*`), no directory named `.*` and no link is
/// entered.
fn rust_files(root: &Path, dir: &Path, out: &mut Vec<(String, PathBuf)>) {
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap())
        .collect();
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let kind = entry.file_type().unwrap();
        let name = entry.file_name().to_string_lossy().into_owned();
        let path = entry.path();
        let build = name == "target" || name.starts_with("target-");
        if kind.is_dir() && !build && !name.starts_with('.') {
            rust_files(root, &path, out);
        } else if kind.is_file() && name.ends_with(".rs") {
            let rel = path.strip_prefix(root).unwrap();
            let parts: Vec<_> = rel.iter().map(|p| p.to_string_lossy()).collect();
            out.push((parts.join("/"), path));
        }
    }
}

/// The line with its `//` comment cut, outside string literals.
fn code(line: &str) -> &str {
    let mut in_str = false;
    let mut prev = ' ';
    for (i, c) in line.char_indices() {
        match c {
            '"' if prev != '\\' => in_str = !in_str,
            '/' if !in_str && prev == '/' => return line.get(..i - 1).unwrap_or(""),
            _ => {}
        }
        prev = c;
    }
    line
}

/// The opening braces of a code line less its closing ones, outside string and char literals.
fn braces(line: &str) -> i64 {
    let line = line.replace("'{'", "").replace("'}'", "");
    let mut in_str = false;
    let mut prev = ' ';
    let mut depth = 0;
    for c in line.chars() {
        match c {
            '"' if prev != '\\' => in_str = !in_str,
            '{' if !in_str => depth += 1,
            '}' if !in_str => depth -= 1,
            _ => {}
        }
        prev = c;
    }
    depth
}

/// Where `call`, at code line `at` of a file's code lines, breaks `inside`, if it does: the call
/// must sit in the one closure the opening line starts, which the file passes on after its end.
fn outside(lines: &[&str], at: usize, (opens, passed): (&str, &str)) -> Option<String> {
    let opened: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter(|(_, line)| line.trim() == opens)
        .map(|(n, _)| n)
        .collect();
    let &[open] = opened.as_slice() else {
        return Some(format!(
            "the closure `{opens}` stands {} times, where it must stand once",
            opened.len()
        ));
    };
    let mut depth = 0;
    let mut end = None;
    for (n, line) in lines.iter().enumerate().skip(open) {
        depth += braces(line);
        if depth <= 0 {
            end = Some(n);
            break;
        }
    }
    let Some(end) = end else {
        return Some(format!("the closure `{opens}` does not end"));
    };
    if !(open < at && at < end) {
        return Some(format!("not inside the closure `{opens}`"));
    }
    if !lines[end + 1..].iter().any(|l| l.contains(passed)) {
        return Some(format!("its closure is not passed on as `{passed}`"));
    }
    None
}

/// Every call of [`TAKE`] or [`PRESENT`] in `files` (path from the root, text) that is not one of
/// [`ALLOWED`], and every allowed place not found exactly once: one line each.
fn check(files: &[(String, String)]) -> Vec<String> {
    let mut errors = Vec::new();
    let mut found = [0; ALLOWED.len()];
    for (file, text) in files {
        let lines: Vec<&str> = text.lines().map(code).collect();
        for (n, line) in lines.iter().enumerate() {
            if !line.contains(TAKE) && !line.contains(PRESENT) {
                continue;
            }
            let at = format!("{file}:{}: `{}`", n + 1, line.trim());
            let place = ALLOWED
                .iter()
                .position(|a| a.file == file.as_str() && a.call == line.trim());
            let Some(place) = place else {
                errors.push(at);
                continue;
            };
            found[place] += 1;
            if let Some(inside) = ALLOWED[place].inside
                && let Some(why) = outside(&lines, n, inside)
            {
                errors.push(format!("{at}: {why}"));
            }
        }
    }
    for (allowed, count) in ALLOWED.iter().zip(found) {
        if count != 1 {
            errors.push(format!(
                "{}: the allowed call `{}` stands {count} times, where it must stand once",
                allowed.file, allowed.call
            ));
        }
    }
    errors
}

/// No source takes a Vulkan queue but the VA-API arm's own device, and none presents but the
/// window's swapchain inside rt's `Device::with_present_queue` (the module doc).
#[test]
fn presents_stay_on_rt_s_one_queue() {
    let root = root();
    let mut paths = Vec::new();
    for top in ["crates", "xtask"] {
        rust_files(&root, &root.join(top), &mut paths);
    }
    let files: Vec<(String, String)> = paths
        .into_iter()
        .map(|(rel, path)| (rel, std::fs::read_to_string(path).unwrap()))
        .collect();
    let errors = check(&files);
    assert!(errors.is_empty(), "{}\n{RULE}", errors.join("\n"));
}

/// The check fails a queue taken or a present made anywhere but its two places, a present moved
/// out of its closure, and an allowed place gone or doubled.
#[test]
fn the_check_fails_a_queue_or_a_present_anywhere_else() {
    let spin = ALLOWED[0].call.to_owned();
    let swapchain = format!(
        "fn present() {{\n    let present = |queue: vk::Queue| {{\n        {}\n        \
         presented\n    }};\n    let presented = rt.with_present_queue(present);\n}}\n",
        ALLOWED[1].call
    );
    let files = |extra: &[(&str, String)]| {
        let mut files = vec![
            (ALLOWED[0].file.to_owned(), spin.clone()),
            (ALLOWED[1].file.to_owned(), swapchain.clone()),
        ];
        files.extend(extra.iter().map(|(f, t)| ((*f).to_owned(), t.clone())));
        files
    };
    assert_eq!(check(&files(&[])), Vec::<String>::new());
    // A comment may name either call.
    let comment = format!("// {TAKE} and {PRESENT}\n");
    assert_eq!(
        check(&files(&[("crates/a.rs", comment)])),
        Vec::<String>::new()
    );
    // A queue taken in another file, or the allowed call copied into one.
    let taken = format!("let q = unsafe {{ rt_device.{TAKE}(family, 1) }};\n");
    assert_eq!(check(&files(&[("crates/a.rs", taken)])).len(), 1);
    assert_eq!(check(&files(&[("crates/a.rs", spin.clone())])).len(), 1);
    // A second present in the swapchain's file, outside the closure.
    let twice = format!("{swapchain}fn again() {{\n    {}\n}}\n", ALLOWED[1].call);
    let errors = check(&[
        (ALLOWED[0].file.to_owned(), spin.clone()),
        (ALLOWED[1].file.to_owned(), twice),
    ]);
    assert!(
        errors.iter().any(|e| e.contains("not inside the closure")),
        "{errors:?}"
    );
    assert!(
        errors.iter().any(|e| e.contains("stands 2 times")),
        "{errors:?}"
    );
    // The closure no longer passed to rt's lock.
    let unlocked = swapchain.replace("rt.with_present_queue(present)", "present(other)");
    let errors = check(&[
        (ALLOWED[0].file.to_owned(), spin.clone()),
        (ALLOWED[1].file.to_owned(), unlocked),
    ]);
    assert!(
        errors.iter().any(|e| e.contains("not passed on")),
        "{errors:?}"
    );
    // An allowed place gone.
    let errors = check(&[(ALLOWED[1].file.to_owned(), swapchain.clone())]);
    assert!(
        errors.iter().any(|e| e.contains("stands 0 times")),
        "{errors:?}"
    );
}
