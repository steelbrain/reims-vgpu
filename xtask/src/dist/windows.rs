//! `cargo xtask dist` on Windows, run in MSYS2's CLANG64 environment: the library for
//! `x86_64-pc-windows-gnullvm` ([`TARGET`]), the target whose archive QEMU's MinGW build links
//! (docs/qemu.md, "Windows hosts"). The archive is rustc's staticlib for that target with its
//! objects' symbols renamed ([`localize`]). `Libs.private` is what rustc prints for linking the
//! archive (`--print native-static-libs`).
//!
//! No import library is installed, so a host links the archive: `-lreims_vgpu` takes
//! `libreims_vgpu.a` in lld's and GNU ld's MinGW search, which take `libreims_vgpu.dll.a` before
//! it where there is one, and so does meson's static lookup (QEMU's `static: true` dependency),
//! as `libreims_vgpu.a` comes first among its static names.
//!
//! The library's shaders are metallibs that only a Mac compiles: the build copies those the
//! repository holds (`crates/reims-vgpu-vulkan/metallibs`).
//!
//! **The archive's symbols.** As on Linux (`linux.rs`), the archive bundles Rust's standard
//! library and SDL3, and a host that links it beside its own SDL (QEMU's `-display sdl`, SDL 2)
//! would have its `SDL_*` calls bind to the archive's SDL3. Linux links the archive's objects into
//! one and makes every global but the C API's local. That does not work for COFF, measured on a
//! toolchain of 2026-11 (LLVM's tools of MSYS2's CLANG64, and its GNU binutils 2.47): lld makes
//! no relocatable object, and GNU `ld -r` resolves the objects' COMDAT sections, leaving static
//! symbols in section 0 and relocations to symbols it dropped, which lld refuses
//! (`GCC_except_table36 should not refer to special section 0`). So the objects stay as built,
//! and `llvm-objcopy --redefine-syms` gives every global they define but the C API's functions
//! the suffix [`RENAMED`] (`SDL_Init.rvg`), in each object that defines or uses it, and its
//! `__imp_` name with it: no name of the host's own (a C name, or another Rust library's) is one
//! of them, while each of the archive's references binds where it bound before. Of the archive's
//! 7536 members, 767 are objects; the other 6769 are rustc's raw-dylib imports, short import
//! members named after their DLL, which stay as they were: one for each function the crates of
//! Windows' bindings declare, of which a host's link takes those the objects call. `dist` checks that the objects define no other global but the C API's functions.

use std::path::{Path, PathBuf};

use super::archive::{
    API_PREFIX, api_functions, check_globals, defined_global, defined_globals, nm_args,
};
use super::{LIB, Options, install, strs, strs_with, write};
use crate::tools::Tools;
use crate::util::Res;

/// The target the library is built for: MinGW's, with LLVM's runtime, which QEMU's Windows build
/// links.
pub const TARGET: &str = "x86_64-pc-windows-gnullvm";

/// LLVM's archiver, symbol lister and object copier, as MSYS2's CLANG64 environment names them.
const AR: &str = "llvm-ar";
const NM: &str = "llvm-nm";
const OBJCOPY: &str = "llvm-objcopy";

/// The suffix of every global the archive's objects define but the C API's functions (module
/// doc). A `.` is in no C name.
const RENAMED: &str = ".rvg";

/// Cargo's arguments of this OS's own for the library's build and the helper's: for [`TARGET`].
pub fn cargo_args() -> Vec<String> {
    strs(&["--target", TARGET])
}

/// The directory Cargo's profiles write in: [`TARGET`]'s.
pub fn build_dir(target_dir: &Path) -> PathBuf {
    target_dir.join(TARGET)
}

/// What the archive's objects are named to end in.
const OBJECT_ENDINGS: [&str; 2] = ["o", "obj"];

/// What the images that Windows' bindings import from are named to end in: `kernel32.dll`, and
/// `winspool.drv`, `ntoskrnl.exe` and `clfs.sys`, DLLs by other endings.
const IMAGE_ENDINGS: [&str; 7] = ["dll", "drv", "exe", "sys", "cpl", "ocx", "ax"];

/// Whether an archive's member is one of rustc's raw-dylib import members, which it names after
/// their DLL, and not an object. A member that is neither by its name is an error that names it:
/// an import taken for an object fails `llvm-objcopy`, which says no name, and an object taken for
/// an import would keep its globals' names unseen.
fn is_import(member: &str) -> Res<bool> {
    let ending = member.rsplit_once('.').map_or("", |(_, ending)| ending);
    let one_of = |endings: &[&str]| endings.iter().any(|of| ending.eq_ignore_ascii_case(of));
    if one_of(&OBJECT_ENDINGS) {
        Ok(false)
    } else if one_of(&IMAGE_ENDINGS) {
        Ok(true)
    } else {
        Err(format!(
            "the archive's member {member} is by its name neither an object nor an import of a \
             DLL's: xtask/src/dist/windows.rs has the endings of each"
        ))
    }
}

/// Writes `archive`, the archive installed, from `built`, Cargo's, in `work` (module doc): its
/// objects with every global but the C API's renamed, after its import members as built, and
/// installed with mode 0644. `llvm-ar` and `llvm-objcopy` keep the members' zero dates, so the same
/// build gives the same bytes and leaves the installed archive as it was. Fails where the objects
/// define no `rvg_` function, or where the archive written still defines another global outside its
/// import members.
pub fn localize(
    tools: &mut dyn Tools,
    _: &Options,
    built: &Path,
    work: &Path,
    archive: &Path,
) -> Res<()> {
    let members = tools.output(AR, &strs_with(&["t"], built))?;
    let (mut imports, mut objects) = (Vec::new(), Vec::new());
    for member in members.lines() {
        if is_import(member)? {
            imports.push(member);
        } else {
            objects.push(member);
        }
    }

    let built_objects = work.join("objects.a");
    copy(built, &built_objects)?;
    remove_members(tools, &built_objects, &imports, &work.join("imports.rsp"))?;
    let globals = defined_globals(&tools.output(NM, &nm_args(&built_objects))?);
    api_functions(&globals, &built_objects)?;
    let renames = work.join("rename-symbols");
    write(&renames, &rename_list(&globals))?;
    let renamed = work.join("renamed.a");
    let mut rename = vec![format!("--redefine-syms={}", renames.display())];
    rename.push(built_objects.to_string_lossy().into_owned());
    rename.push(renamed.to_string_lossy().into_owned());
    tools.run(OBJCOPY, &rename)?;

    let packed = work.join(format!("lib{LIB}.a"));
    copy(built, &packed)?;
    remove_members(tools, &packed, &objects, &work.join("objects.rsp"))?;
    let mut pack = strs_with(&["qLsD"], &packed);
    pack.push(renamed.to_string_lossy().into_owned());
    tools.run(AR, &pack)?;
    install(&packed, archive, 0o644)?;
    let listing = tools.output(NM, &nm_args(archive))?;
    let mut globals = Vec::new();
    for (member, name) in member_globals(&listing) {
        if !is_import(member)? && !name.ends_with(RENAMED) {
            globals.push(name.to_owned());
        }
    }
    check_globals(archive, globals)
}

/// `llvm-objcopy --redefine-syms`' list for `globals`, the globals the archive's objects define:
/// each but the C API's functions, once, with its [`RENAMED`] name, then its `__imp_` name with
/// that name's, a line each, in name order.
fn rename_list(globals: &[String]) -> String {
    let mut names: Vec<&str> = globals
        .iter()
        .map(String::as_str)
        .filter(|name| !name.starts_with(API_PREFIX))
        .collect();
    names.sort_unstable();
    names.dedup();
    let mut list = String::new();
    for name in names {
        for prefix in ["", "__imp_"] {
            list.push_str(prefix);
            list.push_str(name);
            list.push(' ');
            list.push_str(prefix);
            list.push_str(name);
            list.push_str(RENAMED);
            list.push('\n');
        }
    }
    list
}

/// Copies Cargo's archive to `to`, a file of `work` that `llvm-ar` then changes.
fn copy(built: &Path, to: &Path) -> Res<()> {
    std::fs::copy(built, to)
        .map(drop)
        .map_err(|e| format!("{} to {}: {e}", built.display(), to.display()))
}

/// Removes `names` from `archive` with `llvm-ar d`, one member for each time a name is listed, so
/// an archive's members of the same name all go. The names go in a response file, `rsp`: an
/// archive's objects are more than a command line holds.
fn remove_members(tools: &mut dyn Tools, archive: &Path, names: &[&str], rsp: &Path) -> Res<()> {
    let mut list = names.join("\n");
    list.push('\n');
    write(rsp, &list)?;
    let mut args = strs_with(&["d"], archive);
    args.push(format!("@{}", rsp.display()));
    tools.run(AR, &args)
}

/// The global symbols an archive's members define, from `llvm-nm -g --defined-only -P`'s listing
/// of it, as (member, name) in its order. Each member's lines follow a line of its name and a
/// colon, `member:` or `archive[member]:`.
fn member_globals(nm: &str) -> Vec<(&str, &str)> {
    let mut member = "";
    let mut globals = Vec::new();
    for line in nm.lines() {
        if let Some(name) = defined_global(line) {
            globals.push((member, name));
        } else if let Some(head) = line.trim().strip_suffix(':') {
            member = match head.strip_suffix(']').and_then(|h| h.split_once('[')) {
                Some((_, inner)) => inner,
                None => head,
            };
        }
    }
    globals
}

#[cfg(test)]
pub mod tests {
    use super::super::archive::with_json_messages;
    use super::super::testing::{Log, built, put, tmp};
    use super::super::{dist, library_args, parse_args};
    use super::*;

    /// What `cargo rustc --message-format json ... -- --print native-static-libs` prints for
    /// [`TARGET`]: the note, as rustc printed it for the library on 2026-11-15, among the other
    /// messages.
    const CARGO: &str = r#"{"reason":"compiler-artifact","package_id":"path+file:///C:/r/crates/reims-vgpu-vulkan#0.1.0","fresh":true}
{"reason":"compiler-message","package_id":"path+file:///C:/r/crates/reims-vgpu-c#0.1.0","message":{"rendered":"note: native-static-libs: -lm -lkernel32 -luser32 -lgdi32 -lwinmm -limm32 -lole32 -loleaut32 -lversion -luuid -ladvapi32 -lsetupapi -lshell32 -lkernel32 -lntdll -luserenv -lws2_32 -ldbghelp -lsynchronization\n\n","children":[],"level":"note","message":"native-static-libs: -lm -lkernel32 -luser32 -lgdi32 -lwinmm -limm32 -lole32 -loleaut32 -lversion -luuid -ladvapi32 -lsetupapi -lshell32 -lkernel32 -lntdll -luserenv -lws2_32 -ldbghelp -lsynchronization","spans":[]}}
{"reason":"build-finished","success":true}"#;

    /// The members `llvm-ar t` lists for Cargo's archive: objects, and import members that share
    /// their DLL's name.
    const MEMBERS: &str = "std-0a.std.0b-cgu.0.rcgu.o\nbcryptprimitives.dll\n\
                           reims_vgpu_c-1c.0d-cgu.0.rcgu.o\nbcryptprimitives.dll\nSDL.c.obj\n";

    fn options(args: &[&str], target: &Path) -> Options {
        parse_args(&strs(args), target).unwrap()
    }

    /// The archive a build of the library's tests left, the newest: the tests link the crate's
    /// dynamic library, and Cargo builds each of the crate's types with it. In each of Cargo's
    /// layouts of its build directory (`crates/reims-vgpu-c/tests/support/cdylib.rs`).
    fn tests_archive(target: &Path) -> Option<PathBuf> {
        let debug = build_dir(target).join("debug");
        let units = std::fs::read_dir(debug.join("build").join("reims-vgpu-c"));
        (units.into_iter().flatten().flatten())
            .map(|unit| unit.path().join("out"))
            .chain([debug.join("deps")])
            .map(|dir| dir.join("libreims_vgpu_c.a"))
            .filter_map(|archive| Some((archive.metadata().ok()?.modified().ok()?, archive)))
            .max()
            .map(|(_, archive)| archive)
    }

    /// What a dist does with the library's archive, by the real tools and on the real archive, and
    /// a host's link with it: the archive the library's tests were built with goes through
    /// [`localize`], and the C harness, which calls every function of the C API, links with it as
    /// QEMU does. A crate of Windows' bindings that brings imports [`is_import`] does not know
    /// fails here, before a dist does. Ignored, as it needs that build; the CI's Windows job runs
    /// it after the library's tests.
    #[test]
    #[ignore = "needs the build of the library's tests, and MSYS2 CLANG64's tools"]
    fn the_tests_archive_is_one_a_host_links() {
        let mut tools = crate::tools::System;
        let target = crate::tools::target_dir(&mut tools).unwrap();
        let built = tests_archive(&target).expect("build the library's tests first");
        // Not in the target directory: a CI's cache keeps that, and these are gigabytes.
        let work = tmp("tests-archive");
        let archive = work.join("lib").join(format!("lib{LIB}.a"));
        std::fs::create_dir_all(work.join("lib")).unwrap();
        let localized = localize(&mut tools, &options(&[], &target), &built, &work, &archive);
        let linked = localized.and_then(|()| {
            let api = crate::util::repo_root().join("crates/reims-vgpu-c");
            let mut args = strs_with(&["-std=c11", "-I"], &api.join("include"));
            args.extend(strs_with(&["-o"], &work.join("harness.exe")));
            args.push(api.join("tests/c/harness.c").to_string_lossy().into_owned());
            args.push(archive.to_string_lossy().into_owned());
            // The libraries of a build of 2026-11-15: a crate that needs another adds it here.
            args.extend(super::super::archive::native_static_libs(CARGO)?);
            tools.run("clang", &args)
        });
        std::fs::remove_dir_all(&work).unwrap();
        linked.unwrap();
    }

    /// The JSON build is the same build, so Cargo finds it fresh
    #[test]
    fn json_messages_change_nothing_else_of_the_build() {
        let o = options(&["--profile", "dev"], Path::new("t"));
        let args = library_args(&o, &cargo_args());
        assert_eq!(
            args.join(" "),
            "rustc --profile dev -p reims-vgpu-c --lib --crate-type staticlib \
             --target x86_64-pc-windows-gnullvm -- --print native-static-libs"
        );
        let mut json = with_json_messages(args.clone());
        assert_eq!(
            json.join(" "),
            "rustc --profile dev -p reims-vgpu-c --lib --crate-type staticlib \
             --target x86_64-pc-windows-gnullvm --message-format json \
             -- --print native-static-libs"
        );
        json.retain(|a| a != "--message-format" && a != "json");
        assert_eq!(json, args);
    }

    /// The programs of a dist that succeeds.
    pub fn programs() -> impl Tools {
        Programs::new(OBJECTS, LOCALIZED_ARCHIVE)
    }

    /// The programs as `dist` runs them: each call recorded; `llvm-ar qLsD` writes the archive it
    /// names; `llvm-nm` lists `objects` for the
    /// built archive's objects and `archive` for the archive installed.
    struct Programs {
        log: Log,
        objects: String,
        archive: String,
    }

    impl Programs {
        fn new(objects: &str, archive: &str) -> Programs {
            Programs {
                log: Log {
                    answer: CARGO.to_owned(),
                    ..Log::default()
                },
                objects: objects.to_owned(),
                archive: archive.to_owned(),
            }
        }
    }

    impl Tools for Programs {
        fn run(&mut self, program: &str, args: &[String]) -> Res<()> {
            if program == AR && args[0] == "qLsD" {
                put(Path::new(&args[1]), "localized");
            }
            self.log.run(program, args)
        }
        fn output(&mut self, program: &str, args: &[String]) -> Res<String> {
            let answer = self.log.output(program, args)?;
            let last = args.last().map_or("", String::as_str);
            Ok(match program {
                AR => MEMBERS.to_owned(),
                NM if last.ends_with("objects.a") => self.objects.clone(),
                NM => self.archive.clone(),
                _ => answer,
            })
        }
    }

    /// `llvm-nm -P`'s listing of the built archive's objects: the C API's functions, Rust's and
    /// SDL's, a COMDAT function that two objects define.
    const OBJECTS: &str = "reims_vgpu_c-1c.0d-cgu.0.rcgu.o:\n\
                           rvg_graphics_device_create T 1000 20\nrvg_status_message T 1020 8\n\
                           _ZN4core3fmt5write17h0E T 3000 10\n\
                           std-0a.std.0b-cgu.0.rcgu.o:\n_ZN4core3fmt5write17h0E T 0 10\n\
                           SDL.c.obj:\nSDL_Init T 2000 40\n";
    /// `llvm-nm -P`'s listing of the archive installed: the import members' symbols, then the
    /// objects': the C API's functions and the renamed globals.
    const LOCALIZED_ARCHIVE: &str = "bcryptprimitives.dll:\n__imp_ProcessPrng T 0 0\n\
                                     ProcessPrng T 0 0\n\
                                     bcryptprimitives.dll:\n\
                                     __IMPORT_DESCRIPTOR_bcryptprimitives D 0 0\n\
                                     reims_vgpu_c-1c.0d-cgu.0.rcgu.o:\n\
                                     rvg_graphics_device_create T 1000 20\n\
                                     rvg_status_message T 1020 8\n\
                                     _ZN4core3fmt5write17h0E.rvg T 3000 10\n\
                                     SDL.c.obj:\nSDL_Init.rvg T 2000 40\n";

    #[test]
    fn dist_writes_the_tree_with_rustcs_libraries() {
        let (root, target, header) = built("tree");
        let o = options(&[], &target);
        // A previous tree's files are replaced.
        put(&o.out.join("lib/libreims_vgpu.a"), "old");
        let mut tools = Programs::new(OBJECTS, LOCALIZED_ARCHIVE);
        let out = dist(&mut tools, &o, &target, &header).unwrap();
        assert_eq!(out, target.join("dist-vulkan"));
        let read = |p: &str| std::fs::read_to_string(out.join(p)).unwrap();
        assert_eq!(read("lib/libreims_vgpu.a"), "localized");
        assert_eq!(read("include/reims_vgpu.h"), "header");
        assert!(read("lib/pkgconfig/reims-vgpu.pc").contains(
            "Libs.private: -lm -lkernel32 -luser32 -lgdi32 -lwinmm -limm32 -lole32 -loleaut32 \
             -lversion -luuid -ladvapi32 -lsetupapi -lshell32 -lkernel32 -lntdll -luserenv \
             -lws2_32 -ldbghelp -lsynchronization\n"
        ));
        assert!(!out.join("lib/libreims_vgpu.dll.a").exists());
        assert_eq!(read("bin/reims-vgpu-compile.exe"), "helper");

        let work = target.join("dist-localized");
        let work_file = |name: &str| std::fs::read_to_string(work.join(name)).unwrap();
        assert_eq!(
            work_file("imports.rsp"),
            "bcryptprimitives.dll\nbcryptprimitives.dll\n"
        );
        assert_eq!(
            work_file("objects.rsp"),
            "std-0a.std.0b-cgu.0.rcgu.o\nreims_vgpu_c-1c.0d-cgu.0.rcgu.o\nSDL.c.obj\n"
        );
        assert_eq!(
            work_file("rename-symbols"),
            "SDL_Init SDL_Init.rvg\n__imp_SDL_Init __imp_SDL_Init.rvg\n\
             _ZN4core3fmt5write17h0E _ZN4core3fmt5write17h0E.rvg\n\
             __imp__ZN4core3fmt5write17h0E __imp__ZN4core3fmt5write17h0E.rvg\n"
        );

        let built = target
            .join(TARGET)
            .join("release")
            .join("libreims_vgpu_c.a");
        let (objects, renamed) = (work.join("objects.a"), work.join("renamed.a"));
        let packed = work.join("libreims_vgpu.a");
        let archive = out.join("lib/libreims_vgpu.a");
        let calls = tools.log.lines();
        let build = library_args(&o, &cargo_args()).join(" ");
        assert!(calls[0].ends_with(&format!(" {build}")), "{}", calls[0]);
        assert_eq!(calls[1].replacen(" --message-format json", "", 1), calls[0]);
        assert_eq!(
            calls[2..9],
            [
                format!("llvm-ar t {}", built.display()),
                format!(
                    "llvm-ar d {} @{}",
                    objects.display(),
                    work.join("imports.rsp").display()
                ),
                format!("llvm-nm -g --defined-only -P {}", objects.display()),
                format!(
                    "llvm-objcopy --redefine-syms={} {} {}",
                    work.join("rename-symbols").display(),
                    objects.display(),
                    renamed.display()
                ),
                format!(
                    "llvm-ar d {} @{}",
                    packed.display(),
                    work.join("objects.rsp").display()
                ),
                format!("llvm-ar qLsD {} {}", packed.display(), renamed.display()),
                format!("llvm-nm -g --defined-only -P {}", archive.display()),
            ]
        );
        assert!(
            calls[9].ends_with(
                " build --profile release -p reims-vgpu-c -p reims-vgpu \
                 --bin reims-vgpu-compile --target x86_64-pc-windows-gnullvm"
            ),
            "{}",
            calls[9]
        );
        assert_eq!(calls.len(), 10, "{calls:?}");
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// A global an object still defines under its own name besides the C API's fails the dist,
    /// naming it; the import members' globals are theirs
    #[test]
    fn dist_fails_where_the_archive_keeps_another_global() {
        let (root, target, header) = built("leak");
        let o = options(&[], &target);
        let leaky = "bcryptprimitives.dll:\n__imp_ProcessPrng T 0 0\n\
                     libreims_vgpu.a[SDL.c.obj]:\nrvg_graphics_device_create T 1000 20\n\
                     _ZN4core3fmt5write17h0E.rvg T 3000 10\nSDL_Init T 2000 40\n";
        let mut tools = Programs::new(OBJECTS, leaky);
        let e = dist(&mut tools, &o, &target, &header).unwrap_err();
        assert!(e.contains("1 global symbols besides the C API's"), "{e}");
        assert!(e.contains("SDL_Init"), "{e}");
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// Objects with no `rvg_` function are refused before anything is renamed
    #[test]
    fn dist_refuses_an_archive_without_the_c_api() {
        let (root, target, header) = built("noapi");
        let o = options(&[], &target);
        let mut tools = Programs::new("SDL.c.obj:\nSDL_Init T 2000 40\n", LOCALIZED_ARCHIVE);
        let e = dist(&mut tools, &o, &target, &header).unwrap_err();
        assert!(e.contains("defines no rvg_ function"), "{e}");
        assert!(
            !tools.log.lines().iter().any(|l| l.contains("objcopy")),
            "{:?}",
            tools.log.lines()
        );
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// Red where a DLL by an ending other than `.dll` is taken for an object: `ntoskrnl.exe` and
    /// `clfs.sys` came with a binding of the kernel's functions, and failed the dist
    #[test]
    fn is_import_takes_dll_names() {
        for import in [
            "bcryptprimitives.dll",
            "KERNEL32.DLL",
            "winspool.drv",
            "ntoskrnl.exe",
            "clfs.sys",
        ] {
            assert_eq!(is_import(import), Ok(true), "{import}");
        }
        for object in ["std-0a.std.0b-cgu.0.rcgu.o", "SDL.c.obj", "dll.o"] {
            assert_eq!(is_import(object), Ok(false), "{object}");
        }
        for neither in ["lib.rmeta", "dll"] {
            let e = is_import(neither).unwrap_err();
            assert!(e.contains(&format!("member {neither} is")), "{e}");
        }
    }

    /// Each global but the C API's is renamed once, with its `__imp_` name, in name order
    #[test]
    fn rename_list_renames_every_global_but_the_c_apis_once() {
        let globals = strs(&["SDL_Quit", "rvg_status_message", "SDL_Init", "SDL_Quit"]);
        assert_eq!(
            rename_list(&globals),
            "SDL_Init SDL_Init.rvg\n__imp_SDL_Init __imp_SDL_Init.rvg\n\
             SDL_Quit SDL_Quit.rvg\n__imp_SDL_Quit __imp_SDL_Quit.rvg\n"
        );
        assert_eq!(rename_list(&strs(&["rvg_status_message"])), "");
    }

    /// CRLF listings keep duplicate symbols and share the original member
    /// name across entries. A non-symbol line does not change the member.
    #[test]
    fn member_names_and_symbols_borrow_the_listing() {
        let nm =
            "build.a[part.obj]:\r\nalpha T 0 4\r\n\r\nalpha T 4 4\r\nnext.obj:\r\nbeta D 0 4\r\n";
        let found = member_globals(nm);
        assert_eq!(
            found,
            [
                ("part.obj", "alpha"),
                ("part.obj", "alpha"),
                ("next.obj", "beta")
            ]
        );
        assert!(std::ptr::eq(found[0].0, found[1].0));
        for (member, name) in found {
            for token in [member, name] {
                assert!(nm.as_bytes().as_ptr_range().contains(&token.as_ptr()));
            }
        }
    }

    /// Each global goes with the member whose line heads it, in either form llvm-nm writes
    #[test]
    fn member_globals_reads_each_members_names() {
        let pairs = |nm: &str| -> Vec<String> {
            member_globals(nm)
                .into_iter()
                .map(|(m, n)| format!("{m} {n}"))
                .collect()
        };
        assert_eq!(
            pairs(LOCALIZED_ARCHIVE),
            strs(&[
                "bcryptprimitives.dll __imp_ProcessPrng",
                "bcryptprimitives.dll ProcessPrng",
                "bcryptprimitives.dll __IMPORT_DESCRIPTOR_bcryptprimitives",
                "reims_vgpu_c-1c.0d-cgu.0.rcgu.o rvg_graphics_device_create",
                "reims_vgpu_c-1c.0d-cgu.0.rcgu.o rvg_status_message",
                "reims_vgpu_c-1c.0d-cgu.0.rcgu.o _ZN4core3fmt5write17h0E.rvg",
                "SDL.c.obj SDL_Init.rvg",
            ])
        );
        assert_eq!(
            pairs("libreims_vgpu.a[reims_vgpu.o]:\nrvg_a T 0 0\n"),
            strs(&["reims_vgpu.o rvg_a"])
        );
        assert!(member_globals("").is_empty());
    }
}
