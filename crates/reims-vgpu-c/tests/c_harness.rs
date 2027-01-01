//! Builds `tests/c/harness.c` against the committed `include/reims_vgpu.h`, links it to this
//! crate's dynamic library, and runs it. The harness uses the platform the library is built on, as
//! a C host does: by default the one over metal2vulkan-runtime, which on macOS runs on Mesa's
//! KosmicKrisp, found beside the harness ([`link_vulkan`]). On Windows it links the DLL's import
//! library.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use reims_vgpu_vulkan::core::testkit::child::{exit_signal, no_core_at_spawn};

#[path = "support/cdylib.rs"]
mod cdylib;

#[cfg(target_env = "msvc")]
#[path = "support/msvc.rs"]
mod msvc;

/// The crate's directory, which cargo and nextest give a test process: read at run time, so the
/// test is the same binary in every worktree (docs/development.md, "Building through kache").
fn crate_dir() -> PathBuf {
    std::env::var_os("CARGO_MANIFEST_DIR")
        .map(PathBuf::from)
        .expect("CARGO_MANIFEST_DIR: run the tests with cargo or nextest")
}

/// The C compiler: `cc`, and on Windows `clang`, MSYS2 CLANG64's, the toolchain the library is
/// built with there. For the MSVC target, [`msvc`]'s.
#[cfg(not(target_env = "msvc"))]
const CC: &str = if cfg!(windows) { "clang" } else { "cc" };

/// Compiles `source` into `out`; panics with the compiler's output. For the MSVC target, with
/// its native tools, against the DLL's MSVC import library.
#[cfg(target_env = "msvc")]
fn compile(source: &Path, out: &Path) {
    let import_lib = cdylib::dir().join("reims_vgpu_c.dll.lib");
    msvc::compile_c11(source, &crate_dir().join("include"), &import_lib, out);
}

/// Compiles `source` into `out`; panics with the compiler's output.
#[cfg(not(target_env = "msvc"))]
fn compile(source: &Path, out: &Path) {
    let deps = cdylib::dir();
    let mut cc = Command::new(CC);
    cc.args(["-std=c11", "-Wall", "-Wextra", "-Werror", "-pedantic"])
        .arg("-I")
        .arg(crate_dir().join("include"))
        .arg(source);
    if cfg!(windows) {
        // The DLL's import library, beside it; the harness finds the DLL on its PATH (`run`).
        cc.arg(deps.join("libreims_vgpu_c.dll.a"));
    } else {
        cc.arg("-L")
            .arg(&deps)
            .arg("-lreims_vgpu_c")
            .arg(format!("-Wl,-rpath,{}", deps.display()));
    }
    let status = cc.arg("-o").arg(out).output().unwrap();
    assert!(
        status.status.success(),
        "cc failed:\n{}",
        String::from_utf8_lossy(&status.stderr)
    );
}

/// The harness binary, built into a directory of its own; the directory is removed with the
/// returned guard.
struct Harness {
    dir: PathBuf,
    bin: PathBuf,
    /// The Vulkan files [`link_vulkan`] found missing, each its path: none off macOS.
    vulkan_missing: Vec<String>,
}

impl Drop for Harness {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn harness(name: &str) -> Harness {
    let dylib = cdylib::dir().join(cdylib::file_name());
    assert!(dylib.exists(), "{} is missing", dylib.display());
    let dir = std::env::temp_dir().join(format!("rvg-api-harness-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let bin = dir.join(format!("harness{}", std::env::consts::EXE_SUFFIX));
    compile(&crate_dir().join("tests/c/harness.c"), &bin);
    #[cfg(target_os = "macos")]
    let vulkan_missing = link_vulkan(&dir);
    #[cfg(not(target_os = "macos"))]
    let vulkan_missing = Vec::new();
    Harness {
        dir,
        bin,
        vulkan_missing,
    }
}

/// The Vulkan files the rt platform loads on macOS: the loader, and Mesa's KosmicKrisp, each as
/// its file's name and the path under Homebrew's prefix of its formula's `opt` directory, the
/// files `make vulkan-links` links for QEMU.
#[cfg(target_os = "macos")]
const VULKAN_FILES: [(&str, &str); 2] = [
    (
        "libvulkan.1.dylib",
        "opt/vulkan-loader/lib/libvulkan.1.dylib",
    ),
    (
        "libvulkan_kosmickrisp.dylib",
        "opt/mesa/lib/libvulkan_kosmickrisp.dylib",
    ),
];

/// Links [`VULKAN_FILES`] into `dir`, beside the harness: the rt platform loads each only from
/// beside the process's executable or from `../lib` from it (reims-vgpu-vulkan's
/// `os/macos/rt_driver.rs`), as a QEMU install has them in its `lib`. Each comes from where the
/// same lookup finds it for this test's own executable, so the harness runs on the files the
/// library's other tests run on, else from Homebrew. Returns each file found in neither place.
#[cfg(target_os = "macos")]
fn link_vulkan(dir: &Path) -> Vec<String> {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf));
    let prefix = Command::new("brew")
        .arg("--prefix")
        .output()
        .ok()
        .filter(|out| out.status.success())
        .map(|out| PathBuf::from(String::from_utf8_lossy(&out.stdout).trim()));
    let mut missing = Vec::new();
    for (name, under_brew) in VULKAN_FILES {
        let beside = exe_dir
            .iter()
            .flat_map(|d| [d.join(name), d.join("../lib").join(name)]);
        let brew = prefix.iter().map(|p| p.join(under_brew));
        let candidates: Vec<PathBuf> = beside.chain(brew).collect();
        match candidates.iter().find(|from| from.is_file()) {
            Some(from) => {
                let at = dir.join(name);
                std::os::unix::fs::symlink(from, &at)
                    .unwrap_or_else(|e| panic!("{}: {e}", at.display()));
            }
            None => missing.push(format!(
                "{name} (looked in {})",
                candidates
                    .iter()
                    .map(|c| c.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            )),
        }
    }
    missing
}

/// Runs the harness with `args`. Windows has no rpath: the DLL's directory leads the harness's
/// PATH, where the loader looks for it.
fn run(h: &Harness, args: &[&str]) -> Output {
    let mut command = Command::new(&h.bin);
    // `die-null` ends the harness on purpose: it leaves no core.
    if args.first() == Some(&"die-null") {
        no_core_at_spawn(&mut command);
    }
    // Why a create was refused, which one test reads, or what still held a GPU device that its
    // release could not let go of: a failing test shows it.
    command.env("REIMS_VGPU_LOG", "warn");
    command.args(args);
    if cfg!(windows) {
        let path = std::env::var_os("PATH").unwrap_or_default();
        let dirs = std::iter::once(cdylib::dir()).chain(std::env::split_paths(&path));
        command.env("PATH", std::env::join_paths(dirs).unwrap());
    }
    command.output().unwrap()
}

/// The C API from C, end to end on the library's platform — every check of tests/c/harness.c
/// passes, and its quiesce ahead of the exit answers once, whatever it is asked again
#[test]
fn c_harness_passes() {
    let h = harness("run");
    assert!(
        h.vulkan_missing.is_empty(),
        "the harness's library has no Vulkan driver to run on: {} missing (on macOS 26 or later, \
         brew install vulkan-loader mesa)",
        h.vulkan_missing.join(" and ")
    );
    let out = run(&h, &[]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    // Shown where the test fails: the library's lines on stderr name what was still running where
    // the quiesce answers false.
    println!("{stdout}\n{}", String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "{}", out.status);
    assert!(stdout.contains("harness: ok"));
    // By lines, which end in "\r\n" where the harness, a C program, writes its stdout on Windows.
    let answered = "harness: quiesce answered true";
    assert!(stdout.lines().any(|line| line == answered));
}

/// A process opens and lets go of device after device, as no VM does and a host with several might:
/// at each open the GPU's video driver is asked and checked, beside what the device before left
/// running, its driver's trials and its display's end among them. Processes that did so ended in
/// crashes of Intel's video driver on Windows (docs/video/bugs.md, U46).
#[test]
fn a_process_opens_many_devices_one_after_another() {
    let h = harness("many-opens");
    let missing = h.vulkan_missing.join(" and ");
    assert!(missing.is_empty(), "no Vulkan driver to run on: {missing}");
    let out = run(&h, &["many-opens"]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{}\n{stdout}\n{stderr}", out.status);
    let answered = "harness: after its opens, quiesce answered true";
    assert!(
        stdout.lines().any(|line| line == answered),
        "{stdout}\n{stderr}"
    );
}

/// A create refused once the GPU device is open leaves none live: the host has no device to
/// release, and QEMU then ends with `exit`, which runs the driver's exit handlers
#[test]
fn a_refused_create_leaves_no_gpu_device_live() {
    let h = harness("refused");
    let missing = h.vulkan_missing.join(" and ");
    assert!(missing.is_empty(), "no Vulkan driver to run on: {missing}");
    let out = run(&h, &["refused-create"]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stdout}\n{stderr}");
    let answered = "harness: after a refused create, quiesce answered true";
    assert!(
        stdout.lines().any(|line| line == answered),
        "{stdout}\n{stderr}"
    );
    let overlap = "starts before the previous one's end";
    assert!(
        stderr.contains(overlap),
        "refused for another reason: {stderr}"
    );
}

/// On macOS the dylib's install name is `@rpath/libreims_vgpu_c.dylib`, and the harness links it
/// by that name, so the harness finds the library through its rpath, not through the path of the
/// build that first linked it (`build.rs`)
#[cfg(target_os = "macos")]
#[test]
fn the_dylib_is_found_by_rpath() {
    let otool = |flag: &str, file: &Path| {
        let out = Command::new("otool").arg(flag).arg(file).output().unwrap();
        assert!(out.status.success(), "otool {flag}: {out:?}");
        String::from_utf8(out.stdout).unwrap()
    };
    let install_name = format!("@rpath/{}", cdylib::file_name());
    let dylib = cdylib::dir().join(cdylib::file_name());
    let id = otool("-D", &dylib);
    assert_eq!(
        id.lines().nth(1).map(str::trim),
        Some(install_name.as_str()),
        "{id}"
    );
    let h = harness("rpath");
    let linked = otool("-L", &h.bin);
    assert!(
        linked
            .lines()
            .any(|l| l.trim().starts_with(&format!("{install_name} ("))),
        "{linked}"
    );
}

/// The GPU's check writes the build, the GPU, its checks and that they are done on stdout, before
/// what the host writes there after it, and leaves no GPU device live. Whether each check is right
/// is the driver's (reims-vgpu's own tests hold what it may answer on the test hosts).
#[test]
fn the_gpu_check_writes_its_lines_and_leaves_no_device() {
    let h = harness("check-gpu");
    let missing = h.vulkan_missing.join(" and ");
    assert!(missing.is_empty(), "no Vulkan driver to run on: {missing}");
    let out = run(&h, &["check-gpu"]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let all = format!("{stdout}\n{}", String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "{all}");
    let at = |starts: &str| stdout.lines().position(|line| line.starts_with(starts));
    let lines = [
        at("GPU: "),
        at("compute-atomics: "),
        at("every check is done, after "),
        at("harness: the GPU check answered "),
    ];
    assert!(
        lines.iter().all(Option::is_some) && lines.is_sorted(),
        "{all}"
    );
    assert!(stdout.trim_end().ends_with(", quiesce true"), "{all}");
}

/// A NULL handle given to a function without a status ends the process (SIGABRT; on Windows the
/// fast fail an abort is)
#[test]
fn c_harness_null_handle_aborts() {
    let h = harness("die");
    let out = run(&h, &["die-null"]);
    assert_eq!(exit_signal(out.status), Some(6), "{out:?}");
    assert!(!String::from_utf8_lossy(&out.stdout).contains("survived"));
}

/// Tests/c/harness.c calls every function include/reims_vgpu.h declares
#[test]
fn c_harness_calls_every_function() {
    let header = std::fs::read_to_string(crate_dir().join("include/reims_vgpu.h")).unwrap();
    let harness = std::fs::read_to_string(crate_dir().join("tests/c/harness.c")).unwrap();
    let mut declared: Vec<&str> = header
        .lines()
        .filter(|l| !l.starts_with("//") && !l.starts_with(' '))
        .filter_map(|l| {
            let i = l.find("rvg_")?;
            let rest = &l[i..];
            let end = rest.find('(')?;
            Some(&rest[..end])
        })
        .collect();
    // A function with a form of each OS's (Windows's under `#if defined(_WIN32)`, the others'
    // under `#if !defined(_WIN32)`) is declared once per form, one after the other.
    declared.dedup();
    assert_eq!(declared.len(), 58, "{declared:?}");
    let missing: Vec<&str> = declared
        .iter()
        .copied()
        .filter(|f| !harness.contains(&format!("{f}(")))
        .collect();
    assert!(missing.is_empty(), "harness.c never calls {missing:?}");
}

/// The header also compiles as C++, alone, with the MSVC target's native tools
#[cfg(target_env = "msvc")]
#[test]
fn header_compiles_as_cxx_and_objc() {
    msvc::check_cxx17(
        &crate_dir().join("include"),
        "#include \"reims_vgpu.h\"\nint main(void) { return RVG_GRAPHICS_MSIX_VECTORS == 1 ? 0 : 1; }\n",
    );
}

/// The header also compiles as C++ and, where the compiler has it (macOS), as Objective-C, alone
#[cfg(not(target_env = "msvc"))]
#[test]
fn header_compiles_as_cxx_and_objc() {
    let include = crate_dir().join("include");
    let objc = cfg!(target_os = "macos").then_some(("objective-c", "-std=c11"));
    for (lang, std) in std::iter::once(("c++", "-std=c++17")).chain(objc) {
        let out = Command::new(CC)
            .args(["-x", lang, std, "-fsyntax-only", "-Wall", "-Werror", "-I"])
            .arg(&include)
            .arg("-")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .and_then(|mut c| {
                use std::io::Write as _;
                c.stdin.take().unwrap().write_all(
                    b"#include \"reims_vgpu.h\"\nint main(void) { return RVG_GRAPHICS_MSIX_VECTORS == 1 ? 0 : 1; }\n",
                )?;
                c.wait_with_output()
            })
            .unwrap();
        assert!(
            out.status.success(),
            "{lang}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

/// The committed header is cbindgen's output for this crate (the drift check of
/// `cargo xtask header --check`), when the pinned cbindgen is installed
#[test]
fn header_has_no_drift() {
    let Ok(v) = Command::new("cbindgen").arg("--version").output() else {
        eprintln!("cbindgen not installed: skipped");
        return;
    };
    if !String::from_utf8_lossy(&v.stdout).contains("0.29.4") {
        eprintln!("cbindgen is not 0.29.4: skipped");
        return;
    }
    let dir = crate_dir();
    let tmp = std::env::temp_dir().join(format!("rvg-api-drift-{}.h", std::process::id()));
    let out = Command::new("cbindgen")
        .current_dir(&dir)
        .arg("--quiet")
        .arg("--config")
        .arg(dir.join("cbindgen.toml"))
        .arg("--output")
        .arg(&tmp)
        .arg(&dir)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let generated = std::fs::read_to_string(&tmp).unwrap();
    let _ = std::fs::remove_file(&tmp);
    let committed = std::fs::read_to_string(dir.join("include/reims_vgpu.h")).unwrap();
    assert!(
        generated == committed,
        "include/reims_vgpu.h is stale: run `cargo xtask header`"
    );
}
