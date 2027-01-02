//! `cargo xtask <command>`: the workspace's lints and packaging (architecture 2.1, 13.1, 11.3).

// xtask is tooling, not product behaviour: it keeps its own tables in std's maps and sorts freely.
#![allow(clippy::disallowed_types, clippy::disallowed_methods)]

mod dist;
mod eager;
#[cfg(test)]
mod handovers;
mod header;
#[cfg(all(test, unix))]
mod land;
mod lint;
mod metallibs;
mod since;
mod tools;
mod util;

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use util::{Res, read, repo_root};

/// One subcommand: its name and what it does.
struct Command {
    name: &'static str,
    about: &'static str,
    run: Runner,
}

/// A command's body: its arguments in, whether it passed out.
type Runner = fn(&[String]) -> Res<bool>;

const COMMANDS: &[Command] = &[
    Command {
        name: "header",
        about: "regenerate include/reims_vgpu.h with cbindgen; --check fails when the committed header differs from cbindgen's output",
        run: header::cmd_header,
    },
    Command {
        name: "dist",
        about: "the library as a plain library in target/dist-vulkan: libreims_vgpu.a, reims_vgpu.h and reims-vgpu.pc; --profile <p>, --out DIR",
        run: dist::cmd_dist,
    },
    #[cfg(target_os = "linux")]
    Command {
        name: "link-order",
        about: "rewrite crates/reims-vgpu-c/link-order.txt, the order Linux's archive lays the library's functions out in: BINARY CALL_GRAPH, a QEMU lld linked with --call-graph-ordering-file=CALL_GRAPH, after this tree's dist (docs/development.md, \"The link order\")",
        run: dist::order::cmd_link_order,
    },
    Command {
        name: "metallibs",
        about: "the Vulkan platform's metallibs and their record, metallibs.toml, compiled on a Mac into crates/reims-vgpu-vulkan/metallibs, which a build elsewhere takes them from",
        run: metallibs::cmd_metallibs,
    },
    Command {
        name: "check",
        about: "the paths a Windows checkout refuses, core's testkit turned on by dev-dependencies alone, no value with a Drop built where a call may not take it, header --check, the records of the prebuilt option ROM and guest kexts (make -C firmware prebuilt-check, make -C guest prebuilt-check), rustfmt, clippy and cargo nextest; on a Mac, also clippy for x86-64 Linux, links to Homebrew's Vulkan loader and KosmicKrisp in ../lib of each test binary's directory (cargo nextest list); off Windows, clippy for x86-64 Windows; --lints runs all but the tests, --tests the tests alone; --since REV lints and tests only the crates the changes since REV reach, and says which and why",
        run: cmd_check,
    },
];

fn usage() {
    eprintln!("usage: cargo xtask <command> [args...]\n\ncommands:");
    for c in COMMANDS {
        eprintln!("  {:<13} {}", c.name, c.about);
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(name) = args.first() else {
        usage();
        return ExitCode::from(2);
    };
    match COMMANDS.iter().find(|c| c.name == name) {
        Some(c) => match (c.run)(args.get(1..).unwrap_or(&[])) {
            Ok(true) => ExitCode::SUCCESS,
            Ok(false) => ExitCode::FAILURE,
            Err(e) => {
                eprintln!("xtask {name}: {e}");
                ExitCode::FAILURE
            }
        },
        None => {
            eprintln!("xtask: unknown command `{name}`");
            usage();
            ExitCode::from(2)
        }
    }
}

fn flag(args: &[String], f: &str) -> bool {
    args.iter().any(|a| a == f)
}

/// Prints a report; true when it has no errors.
fn show(name: &str, rep: &lint::Report) -> bool {
    for e in &rep.errors {
        eprintln!("error: {e}");
    }
    if rep.errors.is_empty() {
        println!("{name}: ok");
    } else {
        eprintln!("{name}: {} errors", rep.errors.len());
    }
    rep.errors.is_empty()
}

// ---------------------------------------------------------------------------------------------

/// The paths git tracks in the whole tree, reims-ctl's and reims-restore's workspaces among them,
/// checked for what a Windows checkout refuses ([`lint::windows_paths`]).
fn check_paths() -> Res<bool> {
    let out = std::process::Command::new("git")
        .args(["ls-files", "-z"])
        .current_dir(repo_root())
        .output()
        .map_err(|e| format!("git ls-files: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "git ls-files: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let paths: Vec<String> = String::from_utf8_lossy(&out.stdout)
        .split('\0')
        .filter(|p| !p.is_empty())
        .map(str::to_owned)
        .collect();
    Ok(show("paths", &lint::windows_paths(&paths)))
}

/// The testkit manifest check ([`lint::testkit_manifests`]) over the crates' manifests.
fn check_testkit() -> Res<bool> {
    let root = repo_root();
    let lib = read(&root.join("crates/reims-vgpu-vulkan/src/core.rs"))?;
    let mut manifests = Vec::new();
    for p in util::walk(&root.join("crates"), &["Cargo.toml"]) {
        manifests.push((util::rel(&p, &root), read(&p)?));
    }
    Ok(show("testkit", &lint::testkit_manifests(&lib, &manifests)))
}

/// The library's crates' thread-local variables ([`lint::thread_locals`]). The window's are its UI
/// thread's, which no guest waits for.
fn check_thread_locals() -> Res<bool> {
    let root = repo_root();
    let mut sources = Vec::new();
    for of in ["", "-c", "-graphics", "-video", "-vulkan"] {
        for p in util::walk(&root.join(format!("crates/reims-vgpu{of}/src")), &[".rs"]) {
            sources.push((util::rel(&p, &root).replace('\\', "/"), read(&p)?));
        }
    }
    Ok(show("thread-locals", &lint::thread_locals(&sources)))
}

/// The pipes and socket pairs of the crates that a host in C links ([`lint::pairs`]).
fn check_pairs() -> Res<bool> {
    let root = repo_root();
    let mut sources = Vec::new();
    for of in [
        "",
        "-c",
        "-graphics",
        "-video",
        "-vulkan",
        "-window",
        "-wireless",
    ] {
        for p in util::walk(&root.join(format!("crates/reims-vgpu{of}/src")), &[".rs"]) {
            sources.push((util::rel(&p, &root).replace('\\', "/"), read(&p)?));
        }
    }
    Ok(show("pairs", &lint::pairs(&sources)))
}

/// README.md's check ([`lint::readme`]).
fn check_readme() -> Res<bool> {
    let root = repo_root();
    let text = read(&root.join("README.md"))?;
    let rep = lint::readme(&text, |p| root.join(p).exists());
    Ok(show("readme", &rep))
}

/// The check for values built only to be dropped ([`eager::built_to_drop`]), over the crates of
/// the three workspaces.
fn check_eager() -> Res<bool> {
    Ok(show("eager", &eager::built_to_drop(&eager::sources()?)))
}

/// Runs one of the check's cargo steps, in the environment the check started in: incremental, as
/// cargo's dev and test profiles are, so a check run again after a fix rebuilds only what changed.
fn cargo(args: &[&str]) -> Res<bool> {
    cargo_with(args, &[])
}

/// [`cargo`], with `env` added to Cargo's environment.
fn cargo_with(args: &[&str], env: &[(&str, &Path)]) -> Res<bool> {
    let shown: String = env
        .iter()
        .map(|(k, v)| format!("{k}={} ", v.display()))
        .collect();
    println!("$ {shown}cargo {}", args.join(" "));
    let status =
        std::process::Command::new(std::env::var("CARGO").unwrap_or_else(|_| "cargo".into()))
            .args(args)
            .envs(only_checks(args).then_some(UNSHARED))
            .envs(env.iter().copied())
            .current_dir(repo_root())
            .status()
            .map_err(|e| format!("cargo: {e}"))?;
    Ok(status.success())
}

/// Has kache share no build script's directory: it can refuse a crate over one where Cargo only
/// checks the crates ([`only_checks`]; `scripts/internal/dev-env.sh` says why, and does the same for a
/// shell's own commands).
pub(crate) const UNSHARED: (&str, &str) = ("KACHE_BUILD_SCRIPT_HERMETIC", "0");

/// Whether Cargo, run with `args`, checks crates in place of building them.
fn only_checks(args: &[&str]) -> bool {
    matches!(args.first(), Some(&("check" | "clippy" | "doc")))
}

/// Clippy over every crate and target kind for `target`, another than the host's: every file of its
/// OS and processor, type-checked with no host of it, as build scripts run here and nothing links. Adds the
/// target to the toolchain first, which lists none (rust-toolchain.toml); rustup downloads one it
/// has not once. `packages` are [`Packages::args`]'. `env` is added to Cargo's environment.
fn cross_clippy(target: &str, packages: &[&str], env: &[(&str, &Path)]) -> Res<bool> {
    println!("$ rustup target add {target}");
    let status = std::process::Command::new("rustup")
        .args(["target", "add", target])
        .current_dir(repo_root())
        .status();
    if !status.as_ref().is_ok_and(|s| s.success()) {
        // A toolchain from elsewhere than rustup may have the target: clippy says where not.
        println!("check: rustup did not add {target}: {status:?}");
    }
    let mut args = [
        &["clippy"],
        packages,
        &["--all-targets", "--target", target],
    ]
    .concat();
    // Cargo refuses a feature of a package it isn't told to take.
    if packages
        .iter()
        .any(|p| ["--workspace", since::WINDOW].contains(p))
    {
        args.extend(["--features", CROSS_CHECK_FEATURES]);
    }
    args.extend(["--", "-D", "warnings"]);
    cargo_with(&args, env)
}

/// Runs `make` with `args` from the repository's root: one of the check's steps that are not
/// cargo's.
fn make(args: &[&str]) -> Res<bool> {
    println!("$ make {}", args.join(" "));
    let status = std::process::Command::new("make")
        .args(args)
        .current_dir(repo_root())
        .status()
        .map_err(|e| format!("make: {e}"))?;
    Ok(status.success())
}

/// The Linux targets the library ships for, each with its processor and the variable jemalloc's
/// build script (`tikv-jemalloc-sys`, the C API's allocator on Linux) reads for it as a library to
/// link in place of the one it builds. Every host type-checks those that aren't its own, but
/// Windows: a C `char` is an i8 on x86-64 and a u8 on arm64, so code can build on one of them
/// alone. The check sets the variable to an empty archive ([`empty_archive`]), as the host has no C
/// toolchain for the target to build jemalloc with, and nothing links.
const LINUX_TARGETS: [(&str, &str, &str); 2] = [
    (
        "x86_64-unknown-linux-gnu",
        "x86_64",
        "X86_64_UNKNOWN_LINUX_GNU_JEMALLOC_OVERRIDE",
    ),
    (
        "aarch64-unknown-linux-gnu",
        "aarch64",
        "AARCH64_UNKNOWN_LINUX_GNU_JEMALLOC_OVERRIDE",
    ),
];

/// The Windows the library ships for, which every other OS type-checks.
const WINDOWS_TARGET: &str = "x86_64-pc-windows-gnullvm";

/// The feature another host's target is type-checked with ([`LINUX_TARGETS`] and
/// [`WINDOWS_TARGET`]): SDL's sources left unbuilt, as the host has no C toolchain for that target
/// and nothing links.
const CROSS_CHECK_FEATURES: &str = "reims-vgpu-window/sdl-no-link";

/// An archive with no members, `libjemalloc.a` under the target directory, written for
/// [`LINUX_TARGETS`]' variables.
fn empty_archive() -> Res<std::path::PathBuf> {
    let dir = tools::target_dir(&mut tools::System)?.join("linux-check");
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let path = dir.join("libjemalloc.a");
    std::fs::write(&path, b"!<arch>\n").map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(path)
}

/// The Vulkan libraries a Mac's tests load, under Homebrew's prefix: its loader, and Mesa's
/// KosmicKrisp, each through its formula's `opt` directory, which `brew upgrade` moves to the new
/// version, as the Makefile's `vulkan-links` links them for QEMU.
const MAC_TEST_LIBS: [&str; 2] = [
    "opt/vulkan-loader/lib/libvulkan.1.dylib",
    "opt/mesa/lib/libvulkan_kosmickrisp.dylib",
];

/// Where each of `binaries` finds the Vulkan libraries: `../lib` from its directory, where the rt
/// platform looks (`crates/reims-vgpu-vulkan/src/os/macos/rt_driver.rs`), each once, sorted.
fn test_lib_dirs(binaries: &[PathBuf]) -> Vec<PathBuf> {
    let mut dirs: Vec<_> = (binaries.iter())
        .filter_map(|b| Some(b.parent()?.parent()?.join("lib")))
        .collect();
    dirs.sort();
    dirs.dedup();
    dirs
}

/// A symbolic link at `at` to `to`.
#[cfg(unix)]
fn symlink(to: &Path, at: &Path) -> std::io::Result<()> {
    std::os::unix::fs::symlink(to, at)
}

/// A symbolic link at `at` to `to`: refused, as only a Mac's check links.
#[cfg(not(unix))]
fn symlink(_to: &Path, _at: &Path) -> std::io::Result<()> {
    Err(std::io::Error::other("the check links only on a Mac"))
}

/// On a Mac, links [`MAC_TEST_LIBS`] where each test binary of the run loads them
/// ([`test_lib_dirs`]): the rt platform loads both only from beside the process's executable or
/// from `../lib`, and without them every test that opens a device finds none. Where Cargo puts a
/// test binary is its own: `<target>/debug/deps` before its build-dir layout,
/// `build/<crate>/<hash>/out` under it. So the paths are nextest's, from `cargo nextest list`
/// with the run's arguments, which builds the binaries the run then takes. A file Homebrew lacks
/// is named and not linked, as `vulkan-links` does. False where the list fails or names no binary.
fn link_mac_test_libs(packages: &Packages) -> Res<bool> {
    let more = ["--list-type", "binaries-only", "--message-format", "json"];
    let args = [&["nextest", "list"], &packages.args()[..], &more].concat();
    println!("$ cargo {}", args.join(" "));
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".into());
    let out = std::process::Command::new(cargo)
        .args(args)
        .current_dir(repo_root())
        .stderr(std::process::Stdio::inherit())
        .output()
        .map_err(|e| format!("cargo: {e}"))?;
    if !out.status.success() {
        println!("check: cargo nextest list failed ({})", out.status);
        return Ok(false);
    }
    let listed = tools::json_strings(&String::from_utf8_lossy(&out.stdout), "binary-path");
    let binaries: Vec<PathBuf> = listed.into_iter().map(PathBuf::from).collect();
    if binaries.is_empty() {
        println!("check: cargo nextest list named no test binary");
        return Ok(false);
    }
    let dirs = test_lib_dirs(&binaries);
    let prefix = match tools::Tools::output(&mut tools::System, "brew", &["--prefix".to_owned()]) {
        Ok(p) => PathBuf::from(p),
        Err(e) => {
            println!("check: no Homebrew ({e}): no Vulkan library linked for the tests");
            return Ok(true);
        }
    };
    for lib in MAC_TEST_LIBS {
        let from = prefix.join(lib);
        let name = from.file_name().unwrap_or_default();
        if !from.is_file() {
            println!(
                "check: Homebrew has no {}: {} not linked for the tests",
                from.display(),
                name.to_string_lossy()
            );
            continue;
        }
        for dir in &dirs {
            std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
            let at = dir.join(name);
            // A link left by an earlier check, which may name another prefix.
            let _ = std::fs::remove_file(&at);
            symlink(&from, &at).map_err(|e| format!("{}: {e}", at.display()))?;
        }
        println!(
            "check: {} linked in {} directories, ../lib of the {} test binaries",
            name.to_string_lossy(),
            dirs.len(),
            binaries.len()
        );
    }
    Ok(true)
}

/// The halves of `check` its flags ask for, (its lints, its tests): `--lints` every step but the
/// tests, `--tests` the tests alone (the test libraries' links on a Mac among them), and neither
/// flag both. CI's Mac runs the tests alone, as the lints read the same on its Linux. The two flags
/// together would run nothing and answer ok, so they are refused.
fn check_halves(args: &[String]) -> Res<(bool, bool)> {
    match (flag(args, "--lints"), flag(args, "--tests")) {
        (true, true) => Err(
            "--lints and --tests together run nothing: give one of them, or neither for the \
             whole check"
                .to_owned(),
        ),
        (lints_alone, tests_alone) => Ok((!tests_alone, !lints_alone)),
    }
}

/// The packages a cargo step of the check takes: all of the workspace's, or those named.
enum Packages {
    Workspace,
    Named(Vec<String>),
}

impl Packages {
    /// Cargo's arguments for them.
    fn args(&self) -> Vec<&str> {
        match self {
            Packages::Workspace => vec!["--workspace"],
            Packages::Named(names) => names.iter().flat_map(|n| ["-p", n]).collect(),
        }
    }
}

/// The REV of `--since REV`, none without the flag.
fn since_rev(args: &[String]) -> Res<Option<&str>> {
    let Some(at) = args.iter().position(|a| a == "--since") else {
        return Ok(None);
    };
    match args.get(at + 1).filter(|rev| !rev.starts_with('-')) {
        Some(rev) => Ok(Some(rev)),
        None => Err("--since takes a revision: --since development".to_owned()),
    }
}

fn cmd_check(args: &[String]) -> Res<bool> {
    let mut ok = true;
    let (lints, tests) = check_halves(args)?;
    let since = since_rev(args)?.map(since::selection).transpose()?;
    let (linted, cross, tested, filter) = match &since {
        Some(sel) if sel.whole.is_none() => {
            let (tested, filter) = sel.tests();
            let linted = Packages::Named(sel.linted());
            let cross = Packages::Named(sel.cross_linted());
            (linted, cross, Packages::Named(tested), filter)
        }
        _ => {
            use Packages::Workspace;
            (Workspace, Workspace, Workspace, None)
        }
    };
    if lints {
        // First, as the cheapest: a path Windows refuses stops every checkout there.
        ok &= check_paths()?;
        ok &= check_testkit()?;
        ok &= check_thread_locals()?;
        ok &= check_pairs()?;
        ok &= check_readme()?;
        ok &= check_eager()?;
        ok &= header::cmd_header(&["--check".to_owned()])?;
        // The option ROM and the guest's kexts reims-ctl carries are built from the tree's
        // sources: a change to what they are built from (the wire header among them) without
        // them built again fails here, though the library's checks reach neither
        // (firmware/prebuilt.sh, guest/tools/prebuilt.py).
        ok &= make(&["-C", "firmware", "prebuilt-check"])?;
        ok &= make(&["-C", "guest", "prebuilt-check"])?;
        ok &= cargo(&["fmt", "--all", "--check"])?;
        let packages = linted.args();
        // With none named, clippy would take them all.
        if !packages.is_empty() {
            let cross = cross.args();
            let more = ["--all-targets", "--all-features", "--", "-D", "warnings"];
            ok &= cargo(&[&["clippy"], &packages[..], &more].concat())?;
            if !cfg!(target_os = "windows") {
                let jemalloc = empty_archive()?;
                for (target, arch, jemalloc_override) in LINUX_TARGETS {
                    // The host's own was linted above.
                    if cfg!(target_os = "linux") && arch == std::env::consts::ARCH {
                        continue;
                    }
                    let env = [(jemalloc_override, jemalloc.as_path())];
                    ok &= cross_clippy(target, &cross, &env)?;
                }
                // Nothing else here builds for Windows, which links no jemalloc.
                ok &= cross_clippy(WINDOWS_TARGET, &cross, &[])?;
            }
        }
    }
    if tests {
        if cfg!(target_os = "macos") {
            ok &= link_mac_test_libs(&tested)?;
        }
        // The crates' dev-dependencies turn the testkits on.
        let mut args = [&["nextest", "run"], &tested.args()[..], &["--no-fail-fast"]].concat();
        if let Some(filter) = &filter {
            args.extend(["-E", filter]);
        }
        ok &= cargo(&args)?;
    }
    if let Some(why) = since.as_ref().and_then(|s| s.ctl.as_ref()) {
        println!("check: this change reaches `make check-ctl` too, not run here: {why}");
    }
    println!("check: {}", if ok { "ok" } else { "FAILED" });
    Ok(ok)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `--lints` and `--tests` each ask one half of the check and neither asks both, while the
    /// two together, which would run nothing and answer ok, are refused.
    #[test]
    fn check_runs_the_half_each_flag_asks_and_refuses_both() {
        let halves = |flags: &[&str]| {
            check_halves(&flags.iter().map(|f| (*f).to_owned()).collect::<Vec<_>>())
        };
        assert_eq!(halves(&[]), Ok((true, true)));
        assert_eq!(halves(&["--lints"]), Ok((true, false)));
        assert_eq!(halves(&["--tests"]), Ok((false, true)));
        assert!(halves(&["--lints", "--tests"]).is_err());
    }

    /// `--since` takes the word after it, and is refused without one rather than checking
    /// everything or nothing.
    #[test]
    fn since_takes_a_revision() {
        let rev = |args: &[&str]| {
            let args: Vec<_> = args.iter().map(|a| (*a).to_owned()).collect();
            since_rev(&args).map(|rev| rev.map(str::to_owned))
        };
        assert_eq!(rev(&["--lints"]), Ok(None));
        assert_eq!(
            rev(&["--since", "HEAD~1", "--lints"]),
            Ok(Some("HEAD~1".to_owned()))
        );
        assert!(rev(&["--since"]).is_err());
        assert!(rev(&["--since", "--lints"]).is_err());
    }

    /// Text is checked out with LF line ends whatever core.autocrlf says (5fdd3c05f): Git for
    /// Windows' installer sets it true, and a user's install then stopped in `cargo xtask dist`,
    /// where reims-vgpu-vulkan's build script hashed CRLF .metal sources against the committed
    /// metallibs. Asked of git for files the build and its checks read byte for byte.
    #[test]
    fn text_is_checked_out_with_lf_whatever_autocrlf_says() {
        let files = [
            "crates/reims-vgpu-vulkan/src/gpu/shaders.metal",
            "crates/reims-vgpu-c/include/reims_vgpu.h",
            "guest/prebuilt/ReimsGraphics.kext/Contents/Info.plist",
        ];
        let out = std::process::Command::new("git")
            .args(["check-attr", "text", "eol", "--"])
            .args(files)
            .current_dir(repo_root())
            .output()
            .expect("git check-attr");
        assert!(out.status.success(), "{out:?}");
        let said: String = files
            .iter()
            .map(|f| format!("{f}: text: auto\n{f}: eol: lf\n"))
            .collect();
        assert_eq!(String::from_utf8_lossy(&out.stdout), said);
    }

    /// Each test binary's `../lib`, once a directory: under Cargo's build-dir layout each binary
    /// has a directory of its own, and before it they share `deps`.
    #[test]
    fn the_test_libs_go_in_lib_beside_each_binarys_directory() {
        let binaries = [
            "/t/debug/build/a/1f/out/a-1f",
            "/t/debug/build/a/2e/out/a-2e",
            "/t/debug/deps/b-3d",
            "/t/debug/deps/c-4c",
        ]
        .map(PathBuf::from);
        assert_eq!(
            test_lib_dirs(&binaries),
            [
                "/t/debug/build/a/1f/lib",
                "/t/debug/build/a/2e/lib",
                "/t/debug/lib",
            ]
            .map(PathBuf::from)
        );
    }
}
