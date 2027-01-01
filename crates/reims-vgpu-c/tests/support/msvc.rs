//! The native tools of the MSVC target (`x86_64-pc-windows-msvc`), for the tests that build C
//! against this crate's header and DLL or read the DLL's exports, where the tests written for
//! MSYS2 CLANG64 (`clang` on the PATH, the DLL's `.dll.a`, `nm`) have none of theirs: Visual
//! Studio's own first, `cl.exe` and `dumpbin.exe` in the environment its `vcvars64.bat` sets up,
//! from the newest install with the x64 C++ tools that `vswhere.exe` finds; else LLVM's
//! `clang.exe` and `llvm-readobj.exe` for the MSVC target (`clang` on the PATH whose target is
//! `*-windows-msvc`, or LLVM's installer's `%ProgramFiles%\LLVM\bin`), which find Visual Studio's
//! headers and libraries by themselves. Either links the DLL's MSVC import library,
//! `reims_vgpu_c.dll.lib`, beside it.

// Each test crate that includes this file calls a part of it.
#![allow(dead_code)]

use std::collections::BTreeSet;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::OnceLock;

/// The tools found, once per test process.
enum Tools {
    /// Visual Studio's: the environment `vcvars64.bat` leaves, and the directory of its `cl.exe`.
    Msvc {
        env: Vec<(OsString, OsString)>,
        bin: PathBuf,
    },
    /// LLVM's, the directory of its `clang.exe`.
    Llvm { bin: PathBuf },
}

fn tools() -> &'static Tools {
    static TOOLS: OnceLock<Tools> = OnceLock::new();
    TOOLS.get_or_init(|| {
        msvc().or_else(llvm).unwrap_or_else(|| {
            panic!(
                "no C toolchain for the MSVC target: install Visual Studio's C++ x64 tools \
                 (or LLVM, with clang on the PATH)"
            )
        })
    })
}

/// Visual Studio's tools: `vswhere.exe` names the newest install with the x64 C++ tools, and
/// `cmd` runs its `vcvars64.bat` and prints the environment the script leaves.
fn msvc() -> Option<Tools> {
    use std::os::windows::process::CommandExt as _;
    let x86 = std::env::var_os("ProgramFiles(x86)")?;
    let vswhere = Path::new(&x86).join("Microsoft Visual Studio/Installer/vswhere.exe");
    let found = Command::new(vswhere)
        .args(["-latest", "-products", "*", "-property", "installationPath"])
        .args([
            "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
        ])
        .output()
        .ok()
        .filter(|out| out.status.success())?;
    let install = String::from_utf8_lossy(&found.stdout).trim().to_owned();
    let vcvars = Path::new(&install).join(r"VC\Auxiliary\Build\vcvars64.bat");
    if install.is_empty() || !vcvars.is_file() {
        return None;
    }
    // `/u`: `set` writes UTF-16 to the pipe, not the console's code page. `/s`: cmd takes the
    // text between the first and the last quote as the command, as is.
    let out = Command::new("cmd")
        .args(["/d", "/u", "/s", "/c"])
        .raw_arg(format!("\"call \"{}\" >nul && set\"", vcvars.display()))
        .output()
        .ok()
        .filter(|out| out.status.success())?;
    let (pairs, _) = out.stdout.as_chunks::<2>();
    let units: Vec<u16> = pairs.iter().map(|&pair| u16::from_le_bytes(pair)).collect();
    let env: Vec<(OsString, OsString)> = String::from_utf16_lossy(&units)
        .lines()
        .filter_map(|line| line.split_once('='))
        .filter(|(name, _)| !name.is_empty())
        .map(|(name, value)| (name.into(), value.into()))
        .collect();
    let path = env
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case("PATH"))
        .map(|(_, value)| value.clone())?;
    let bin = std::env::split_paths(&path).find(|dir| dir.join("cl.exe").is_file())?;
    Some(Tools::Msvc { env, bin })
}

/// LLVM's tools: `clang` on the PATH whose target is the MSVC one's (another `clang` there may
/// be an old one of another toolchain's), else the LLVM installer's default directory.
fn llvm() -> Option<Tools> {
    let msvc_target = |clang: &Path| {
        Command::new(clang)
            .arg("--version")
            .output()
            .ok()
            .filter(|out| out.status.success())
            .is_some_and(|out| String::from_utf8_lossy(&out.stdout).contains("-windows-msvc"))
    };
    let path = std::env::var_os("PATH").unwrap_or_default();
    let on_path = std::env::split_paths(&path);
    let installed = std::env::var_os("ProgramFiles").map(|p| Path::new(&p).join(r"LLVM\bin"));
    on_path
        .chain(installed)
        .find(|dir| dir.join("clang.exe").is_file() && msvc_target(&dir.join("clang.exe")))
        .map(|bin| Tools::Llvm { bin })
}

/// `msvc_tool` or `llvm_tool` (`cl` or `clang`, …), whichever of the tools found, in their
/// environment.
fn command(msvc_tool: &str, llvm_tool: &str) -> Command {
    match tools() {
        Tools::Msvc { env, bin } => {
            let mut command = Command::new(bin.join(format!("{msvc_tool}.exe")));
            command.env_clear().envs(env.iter().map(|(k, v)| (k, v)));
            command
        }
        Tools::Llvm { bin } => Command::new(bin.join(format!("{llvm_tool}.exe"))),
    }
}

fn check(what: &str, out: &Output) {
    assert!(
        out.status.success(),
        "{what} failed:\n{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

/// Compiles C11 `source`, with `include` on its include path, and links it to `import_lib` into
/// the executable `out`, all warnings errors: `cl /W4 /WX` (with its C11 atomics, which
/// `<stdatomic.h>` needs there, and less C4389, a signed/unsigned `==` clang's `-Wall -Wextra`
/// leave alone), or `clang -Wall -Wextra -Werror -pedantic`.
pub fn compile_c11(source: &Path, include: &Path, import_lib: &Path, out: &Path) {
    let objects = out.parent().unwrap_or(Path::new("."));
    let mut cc = match tools() {
        Tools::Msvc { .. } => {
            let mut cl = command("cl", "clang");
            cl.args(["/nologo", "/std:c11", "/experimental:c11atomics"])
                .args(["/W4", "/WX", "/wd4389", "/I"])
                .arg(include)
                .arg(source)
                .arg(import_lib)
                .arg(format!("/Fo{}\\", objects.display()))
                .arg(format!("/Fe{}", out.display()));
            cl
        }
        Tools::Llvm { .. } => {
            let mut clang = command("cl", "clang");
            clang
                .args(["-std=c11", "-Wall", "-Wextra", "-Werror", "-pedantic", "-I"])
                .arg(include)
                .arg(source)
                .arg(import_lib)
                .arg("-o")
                .arg(out);
            clang
        }
    };
    check("cc", &cc.output().unwrap());
}

/// Checks that C++17 `text`, written to a file in the temporary directory, compiles with
/// `include` on its include path, all warnings errors, syntax only.
pub fn check_cxx17(include: &Path, text: &str) {
    let file = std::env::temp_dir().join(format!("rvg-api-cxx17-{}.cpp", std::process::id()));
    std::fs::write(&file, text).unwrap();
    let mut cc = match tools() {
        Tools::Msvc { .. } => {
            let mut cl = command("cl", "clang");
            cl.args(["/nologo", "/TP", "/std:c++17", "/W4", "/WX", "/Zs", "/I"]);
            cl
        }
        Tools::Llvm { .. } => {
            let mut clang = command("cl", "clang");
            clang.args([
                "-x",
                "c++",
                "-std=c++17",
                "-fsyntax-only",
                "-Wall",
                "-Werror",
                "-I",
            ]);
            clang
        }
    };
    let out = cc.arg(include).arg(&file).output().unwrap();
    let _ = std::fs::remove_file(&file);
    check("c++", &out);
}

/// The names `dll` exports: the rows under `dumpbin /exports`' `ordinal hint RVA name` heading
/// (an incrementally linked DLL's name is followed by `= ` and the thunk's), or
/// `llvm-readobj --coff-exports`' `Name:` lines.
pub fn dll_exports(dll: &Path) -> BTreeSet<String> {
    let msvc = matches!(tools(), Tools::Msvc { .. });
    let mut read = command("dumpbin", "llvm-readobj");
    if msvc {
        read.args(["/nologo", "/exports"]);
    } else {
        read.arg("--coff-exports");
    }
    let out = read.arg(dll).output().unwrap();
    check("reading the exports", &out);
    let text = String::from_utf8_lossy(&out.stdout);
    let rows = text
        .lines()
        .map(|line| line.split_whitespace().collect::<Vec<_>>());
    let names: Vec<&str> = if msvc {
        rows.skip_while(|words| words[..] != ["ordinal", "hint", "RVA", "name"])
            .skip(1)
            .take_while(|words| words.first() != Some(&"Summary"))
            .filter(|words| words.first().is_some_and(|w| w.parse::<u32>().is_ok()))
            .filter_map(|words| words.get(3).copied())
            .collect()
    } else {
        rows.filter(|words| words.first() == Some(&"Name:"))
            .filter_map(|words| words.get(1).copied())
            .collect()
    };
    names.into_iter().map(str::to_owned).collect()
}
