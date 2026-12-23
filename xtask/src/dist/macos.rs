//! `cargo xtask dist` on macOS: the library for arm64 macOS [`DEPLOYMENT_TARGET`], on the Vulkan
//! platform over KosmicKrisp. `Libs.private` is what rustc prints for linking the archive
//! (`--print native-static-libs`).
//!
//! **The archive's symbols.** The archive bundles what the library links statically, Rust's
//! standard library among it. A host that links the archive next to a library that has a function
//! of the same name would have its calls bind to the archive's, which is listed first. So the
//! archive installed is one object, the built archive's members linked into it (`ld -r`), whose
//! global symbols are the C API's `rvg_*` functions alone: every other one is made a static symbol
//! ([`localize`]). `dist` then checks the archive installed: any other global it defines fails the
//! build.
//!
//! Apple's Clang makes a global that C declares with no value, as some of jemalloc's are, a common
//! symbol, which `ld -r` leaves global: so the C the library links is built with [`C_FLAGS`].
//!
//! The object `ld -r` writes holds no DWARF of its own, only a debug map that names the built
//! archive's members (`<target>/<profile>/libreims_vgpu_c.a`): a debugger finds the library's
//! lines in a host linked with it while that build is the target dir's latest.

use std::path::{Path, PathBuf};

use super::archive::{
    API_PREFIX, LOCALIZED, api_functions, check_globals, defined_globals, nm_args,
};
use super::{
    LIB, Options, build_library, helper_args, install, install_helper, layout, library_args,
    pc_file, strs, strs_with, write,
};
use crate::tools::Tools;
use crate::util::Res;

/// The macOS the library is built for (`MACOSX_DEPLOYMENT_TARGET`): rustc's own default for
/// `aarch64-apple-darwin`. The C a dependency compiles (objc2's exception helper, `try_catch.o`)
/// would otherwise be built for the SDK's version (`cc` asks `xcrun --show-sdk-version`), and a
/// host that targets an older macOS, as QEMU does, would get a linker warning for it. A
/// `MACOSX_DEPLOYMENT_TARGET` set in the environment wins.
pub const DEPLOYMENT_TARGET: &str = "11.0";

/// The `cargo build` arguments that build the helper ([`super::HELPER`]) in the profile, with
/// the library's `[env]` entries ([`configs`]), so the crates the two share are built once.
pub fn helper_build_args(o: &Options) -> Vec<String> {
    let mut args = vec!["build".to_owned()];
    args.extend(helper_args(o));
    args.extend(configs());
    args
}

/// The C flags of the crates that build C for the library (the `cc` crate's
/// `CFLAGS_aarch64_apple_darwin`): no common symbol, which `ld -r` leaves global (module doc).
const C_FLAGS: &str = "-fno-common";

/// The `--config` arguments of the library's build and the helper's: for [`DEPLOYMENT_TARGET`],
/// their C with [`C_FLAGS`], each an `[env]` entry, which rustc, its wrapper and every build script
/// see, and which a value set in the environment overrides.
fn configs() -> Vec<String> {
    vec![
        "--config".to_owned(),
        format!("env.MACOSX_DEPLOYMENT_TARGET=\"{DEPLOYMENT_TARGET}\""),
        "--config".to_owned(),
        format!("env.CFLAGS_aarch64_apple_darwin=\"{C_FLAGS}\""),
    ]
}

/// Builds and writes the tree with `tools`; `header` is the committed header. Returns the output
/// directory.
pub fn dist(tools: &mut dyn Tools, o: &Options, target_dir: &Path, header: &Path) -> Res<PathBuf> {
    if !cfg!(target_arch = "aarch64") {
        return Err("the library is arm64 macOS only".to_owned());
    }
    let libs = build_library(tools, library_args(o, &configs()))?;
    let built = target_dir.join(o.profile.dir());
    let [archive, pc, include, helper] = layout().map(|p| o.out.join(p));

    localize(
        tools,
        &built.join("libreims_vgpu_c.a"),
        &target_dir.join(LOCALIZED),
        &archive,
    )?;
    install(header, &include, 0o644)?;
    write(&pc, &pc_file(env!("CARGO_PKG_VERSION"), &libs))?;
    install_helper(tools, &helper_build_args(o), &built, &helper)?;
    Ok(o.out.clone())
}

/// Writes `archive`, the archive installed, from `built`, Cargo's, in `work` (module doc): its
/// members linked into one object whose globals are the C API's alone, archived alone in `work`
/// with zero dates (`libtool -D`), and installed with mode 0644, so the same build gives the same
/// bytes and leaves the installed archive as it was. Fails where the archive written defines no
/// `rvg_` function, or another global.
fn localize(tools: &mut dyn Tools, built: &Path, work: &Path, archive: &Path) -> Res<()> {
    std::fs::create_dir_all(work).map_err(|e| format!("{}: {e}", work.display()))?;
    let exported = work.join("exported-symbols");
    write(&exported, &format!("_{API_PREFIX}*\n"))?;
    let object = work.join(format!("{LIB}.o"));
    let mut link = strs(&[
        "ld",
        "-r",
        "-arch",
        "arm64",
        "-platform_version",
        "macos",
        DEPLOYMENT_TARGET,
        DEPLOYMENT_TARGET,
    ]);
    link.extend(strs_with(&["-exported_symbols_list"], &exported));
    link.extend(strs_with(&["-force_load"], built));
    link.extend(strs_with(&["-o"], &object));
    tools.run("xcrun", &link)?;
    let packed = work.join(format!("lib{LIB}.a"));
    if std::fs::symlink_metadata(&packed).is_ok() {
        std::fs::remove_file(&packed).map_err(|e| format!("{}: {e}", packed.display()))?;
    }
    let mut pack = strs_with(&["libtool", "-static", "-D", "-o"], &packed);
    pack.push(object.to_string_lossy().into_owned());
    tools.run("xcrun", &pack)?;
    install(&packed, archive, 0o644)?;
    // The symbol table alone, as the linker reads it. The objects also hold the LLVM bitcode
    // rustc embeds, which nm otherwise reads beside the symbol table, and an nm whose LLVM is
    // older than rustc's stops on that bitcode ("Not an int attribute"); `--no-llvm-bc` reads
    // the Mach-O symbol table alone.
    let mut nm = strs(&["nm", "--no-llvm-bc"]);
    nm.extend(nm_args(archive));
    // Mach-O's names of C symbols begin with an underscore.
    let globals: Vec<String> = defined_globals(&tools.output("xcrun", &nm)?)
        .iter()
        .map(|name| name.strip_prefix('_').unwrap_or(name).to_owned())
        .collect();
    api_functions(&globals, archive)?;
    check_globals(archive, globals)
}

#[cfg(test)]
mod tests {
    use super::super::testing::{Log, mode, put, tmp};
    use super::super::{DEFAULT_OUT, parse_args, strs};
    use super::*;
    use crate::tools::Profile;

    #[test]
    fn parse_args_defaults() {
        let o = parse_args(&[], Path::new("/t")).unwrap();
        assert_eq!(o.profile, Profile("release".into()));
        assert_eq!(o.out, PathBuf::from("/t/dist-vulkan"));
    }

    #[test]
    fn library_args_build_the_archive_alone() {
        let o = parse_args(&[], Path::new("/t")).unwrap();
        assert_eq!(
            library_args(&o, &configs()).join(" "),
            "rustc --profile release -p reims-vgpu-c --lib --crate-type staticlib \
             --config env.MACOSX_DEPLOYMENT_TARGET=\"11.0\" \
             --config env.CFLAGS_aarch64_apple_darwin=\"-fno-common\" \
             -- --print native-static-libs"
        );
    }

    /// What `cargo rustc --message-format json -- --print native-static-libs` prints on a Mac: the
    /// note alone, of the frameworks and libraries the crates name.
    const CARGO: &str = r#"{"reason":"compiler-message","message":{"message":"native-static-libs: -framework AppKit -framework Metal -liconv -lSystem -lobjc -lc -lm"}}"#;

    /// `nm -g --defined-only -P`'s listing of the localized archive: its member, then the C API's
    /// functions.
    const LOCALIZED_ARCHIVE: &str = "libreims_vgpu.a[reims_vgpu.o]:\n\
        _rvg_graphics_device_create T 1000 20\n_rvg_status_message T 1020 8\n";

    /// The programs as `dist` runs them: each call recorded; `libtool` writes the archive its
    /// `-o` names, `nm` lists `nm`, and Cargo answers [`CARGO`].
    struct Programs {
        log: Log,
        nm: String,
    }

    impl Programs {
        fn new(nm: &str) -> Programs {
            Programs {
                log: Log {
                    answer: CARGO.to_owned(),
                    ..Log::default()
                },
                nm: nm.to_owned(),
            }
        }
    }

    impl Tools for Programs {
        fn run(&mut self, program: &str, args: &[String]) -> Res<()> {
            if args.first().map(String::as_str) == Some("libtool") {
                let out = args.iter().position(|a| a == "-o").unwrap() + 1;
                put(Path::new(&args[out]), "localized");
            }
            self.log.run(program, args)
        }
        fn output(&mut self, program: &str, args: &[String]) -> Res<String> {
            let answer = self.log.output(program, args)?;
            Ok(if args.first().map(String::as_str) == Some("nm") {
                self.nm.clone()
            } else {
                answer
            })
        }
    }

    /// A tree the build would write: the archive Cargo built, the helper and the header.
    fn built(name: &str) -> (PathBuf, PathBuf, PathBuf) {
        let root = tmp(name);
        let target = root.join("target");
        put(&target.join("release/libreims_vgpu_c.a"), "archive");
        put(&target.join("release/reims-vgpu-compile"), "helper");
        let header = root.join("reims_vgpu.h");
        put(&header, "header");
        (root.clone(), target, header)
    }

    #[test]
    fn dist_writes_the_tree_with_rustcs_libraries() {
        let (root, target, header) = built("tree");
        let o = parse_args(&[], &target).unwrap();
        // A previous tree's files are replaced.
        put(&o.out.join("lib/libreims_vgpu.a"), "old");
        let mut tools = Programs::new(LOCALIZED_ARCHIVE);
        let out = dist(&mut tools, &o, &target, &header).unwrap();
        assert_eq!(out, target.join(DEFAULT_OUT));
        let read = |p: &str| std::fs::read_to_string(out.join(p)).unwrap();
        assert_eq!(read("lib/libreims_vgpu.a"), "localized");
        assert_eq!(read("include/reims_vgpu.h"), "header");
        assert!(read("lib/pkgconfig/reims-vgpu.pc").contains(
            "Libs.private: -framework AppKit -framework Metal -liconv -lSystem -lobjc -lc -lm\n"
        ));
        assert_eq!(read("bin/reims-vgpu-compile"), "helper");
        assert_eq!(mode(&out.join("lib/libreims_vgpu.a")), 0o644);
        assert_eq!(mode(&out.join("bin/reims-vgpu-compile")), 0o755);
        let work = target.join("dist-localized");
        let exported = work.join("exported-symbols");
        assert_eq!(std::fs::read_to_string(&exported).unwrap(), "_rvg_*\n");
        let object = work.join("reims_vgpu.o");
        let packed = work.join("libreims_vgpu.a");
        let archive = out.join("lib/libreims_vgpu.a");
        let calls = tools.log.lines();
        let build = library_args(&o, &configs()).join(" ");
        assert!(calls[0].ends_with(&format!(" {build}")), "{}", calls[0]);
        assert_eq!(calls[1].replacen(" --message-format json", "", 1), calls[0]);
        assert!(calls[5].ends_with(
            " build --profile release -p reims-vgpu-c -p reims-vgpu-vulkan \
             --bin reims-vgpu-compile --config env.MACOSX_DEPLOYMENT_TARGET=\"11.0\" \
             --config env.CFLAGS_aarch64_apple_darwin=\"-fno-common\""
        ));
        assert_eq!(
            calls[2..5],
            [
                format!(
                    "xcrun ld -r -arch arm64 -platform_version macos 11.0 11.0 \
                     -exported_symbols_list {} -force_load {} -o {}",
                    exported.display(),
                    target.join("release/libreims_vgpu_c.a").display(),
                    object.display()
                ),
                format!(
                    "xcrun libtool -static -D -o {} {}",
                    packed.display(),
                    object.display()
                ),
                format!(
                    "xcrun nm --no-llvm-bc -g --defined-only -P {}",
                    archive.display()
                ),
            ]
        );
        assert_eq!(calls.len(), 6, "{calls:?}");
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// A global the archive still defines besides the C API's fails the dist, naming it
    #[test]
    fn dist_fails_where_the_archive_keeps_another_global() {
        let (root, target, header) = built("leak");
        let o = parse_args(&[], &target).unwrap();
        let leaky = "libreims_vgpu.a[reims_vgpu.o]:\n_rvg_graphics_device_create T 1000 20\n\
                     _helper T 2000 40\n";
        let mut tools = Programs::new(leaky);
        let e = dist(&mut tools, &o, &target, &header).unwrap_err();
        assert!(e.contains("1 global symbols besides the C API's"), "{e}");
        assert!(e.contains("helper"), "{e}");
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// An archive with no `rvg_` function is refused
    #[test]
    fn dist_refuses_an_archive_without_the_c_api() {
        let (root, target, header) = built("noapi");
        let o = parse_args(&[], &target).unwrap();
        let mut tools = Programs::new("libreims_vgpu.a[reims_vgpu.o]:\n_helper T 2000 40\n");
        let e = dist(&mut tools, &o, &target, &header).unwrap_err();
        assert!(e.contains("defines no rvg_ function"), "{e}");
        std::fs::remove_dir_all(&root).unwrap();
    }
}
