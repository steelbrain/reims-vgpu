//! `cargo xtask dist` on macOS: the library for arm64 macOS [`DEPLOYMENT_TARGET`], on the Vulkan
//! platform over KosmicKrisp. The dylib's install name is
//! `@rpath/libreims_vgpu.dylib`, and it is signed ad hoc again after the name changes, both on a
//! copy under the target dir that is then installed, so a dylib whose bytes come out the same is
//! left as it was. `Libs.private` names every library the dylib links (`otool -L`).
//!
//! **The archive's symbols.** The archive bundles what the library links statically, Rust's
//! standard library among it. A host that links the archive next to a library that has a function
//! of the same name would have its calls bind to the archive's, which is listed first. So the
//! archive installed is one object, the built archive's members linked into it (`ld -r`), whose
//! global symbols are the C API's `rvg_*` functions alone: every other one is made a static symbol
//! ([`localize`]). `dist` then checks the archive installed: any other global it defines fails the
//! build. The dylib needs no localizing: rustc exports the C API's functions alone.
//!
//! Apple's Clang makes a global that C declares with no value, as some of jemalloc's are, a common
//! symbol, which `ld -r` leaves global: so the C the library links is built with [`C_FLAGS`].
//!
//! The object `ld -r` writes holds no DWARF of its own, only a debug map that names the built
//! archive's members (`<target>/<profile>/libreims_vgpu_c.a`): a debugger finds the library's
//! lines in a host linked with it while that build is the target dir's latest.

use std::path::{Path, PathBuf};

use super::{
    LIB, LIBRARY_TYPES, Options, c_api_args, helper_args, install, install_helper, layout, pc_file,
    strs, strs_with, write,
};
use crate::tools::Tools;
use crate::util::Res;

/// The shared library's extension: `lib/libreims_vgpu.dylib`.
pub const SHARED_LIBRARY_EXTENSION: &str = "dylib";
/// The macOS the library is built for (`MACOSX_DEPLOYMENT_TARGET`): rustc's own default for
/// `aarch64-apple-darwin`. The C a dependency compiles (objc2's exception helper, `try_catch.o`)
/// would otherwise be built for the SDK's version (`cc` asks `xcrun --show-sdk-version`), and a
/// host that targets an older macOS, as QEMU does, would get a linker warning for it. A
/// `MACOSX_DEPLOYMENT_TARGET` set in the environment wins.
pub const DEPLOYMENT_TARGET: &str = "11.0";
/// The dylib's install name.
pub const INSTALL_NAME: &str = "@rpath/libreims_vgpu.dylib";

/// The `cargo rustc` arguments: `reims-vgpu-c`'s libraries ([`LIBRARY_TYPES`]) in the profile, on
/// the platform, for [`DEPLOYMENT_TARGET`], its C with [`C_FLAGS`]: each an `[env]` entry,
/// which rustc, its wrapper and every build script see, and which a value set in the environment
/// overrides.
pub fn cargo_args(o: &Options) -> Vec<String> {
    let mut args = vec!["rustc".to_owned()];
    args.extend(c_api_args(o));
    args.extend(strs(&LIBRARY_TYPES));
    args.extend(configs());
    args
}

/// The `cargo build` arguments that build the helper ([`super::HELPER`]) in the profile, with
/// the library's `[env]` entries ([`cargo_args`]), so the crates the two share are built once.
pub fn helper_build_args(o: &Options) -> Vec<String> {
    let mut args = vec!["build".to_owned()];
    args.extend(helper_args(o));
    args.extend(configs());
    args
}

/// The C flags of the crates that build C for the library (the `cc` crate's
/// `CFLAGS_aarch64_apple_darwin`): no common symbol, which `ld -r` leaves global (module doc).
const C_FLAGS: &str = "-fno-common";

/// The `--config` arguments of [`cargo_args`]: its `[env]` entries.
fn configs() -> Vec<String> {
    vec![
        "--config".to_owned(),
        format!("env.MACOSX_DEPLOYMENT_TARGET=\"{DEPLOYMENT_TARGET}\""),
        "--config".to_owned(),
        format!("env.CFLAGS_aarch64_apple_darwin=\"{C_FLAGS}\""),
    ]
}

/// `Libs.private` from `otool -L` of the dylib, in otool's order: `-framework X` for each
/// framework under `/System/Library/Frameworks` (`-weak_framework X` for a weak one), and `-lX`
/// for each `/usr/lib/libX[.version].dylib`. The dylib's own install name, `own`, is skipped;
/// anything else is refused, since the library links only the system.
pub fn libs_private(otool: &str, own: &str) -> Res<Vec<String>> {
    let mut libs = Vec::new();
    // The first line names the file otool read.
    for line in otool.lines().skip(1) {
        let Some((path, versions)) = line.trim().split_once(" (") else {
            continue;
        };
        if path == own {
            continue;
        }
        let framework = path
            .strip_prefix("/System/Library/Frameworks/")
            .and_then(|p| p.split_once(".framework/"))
            .map(|(name, _)| name);
        let usr_lib = path
            .strip_prefix("/usr/lib/lib")
            .filter(|f| !f.contains('/') && f.ends_with(".dylib"))
            .and_then(|f| f.split('.').next());
        if let Some(name) = framework {
            let weak = versions.trim_end_matches(')').ends_with(", weak");
            libs.push(
                if weak {
                    "-weak_framework"
                } else {
                    "-framework"
                }
                .to_owned(),
            );
            libs.push(name.to_owned());
        } else if let Some(name) = usr_lib {
            libs.push(format!("-l{name}"));
        } else {
            return Err(format!(
                "the dylib links {path}, which is neither a system framework nor in /usr/lib"
            ));
        }
    }
    if libs.is_empty() {
        return Err(format!("otool -L listed nothing the dylib links:\n{otool}"));
    }
    Ok(libs)
}

/// Builds and writes the tree with `tools`; `header` is the committed header. Returns the output
/// directory.
pub fn dist(tools: &mut dyn Tools, o: &Options, target_dir: &Path, header: &Path) -> Res<PathBuf> {
    if !cfg!(target_arch = "aarch64") {
        return Err("the library is arm64 macOS only".to_owned());
    }
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned());
    tools.run(&cargo, &cargo_args(o))?;
    let built = target_dir.join(o.profile.dir());
    let [archive, dylib, pc, include, helper] = layout().map(|p| o.out.join(p));

    localize(
        tools,
        &built.join("libreims_vgpu_c.a"),
        &target_dir.join(LOCALIZED),
        &archive,
    )?;
    let named = target_dir.join(LOCALIZED).join(format!("lib{LIB}.dylib"));
    install(&built.join("libreims_vgpu_c.dylib"), &named, 0o755)?;
    // Cargo names the cdylib after the crate; the library's install name is its own.
    tools.run(
        "xcrun",
        &strs_with(&["install_name_tool", "-id", INSTALL_NAME], &named),
    )?;
    tools.run("codesign", &strs_with(&["-s", "-", "-f"], &named))?;
    install(&named, &dylib, 0o755)?;
    install(header, &include, 0o644)?;
    let otool = tools.output("xcrun", &strs_with(&["otool", "-L"], &dylib))?;
    let libs = libs_private(&otool, INSTALL_NAME)?;
    write(&pc, &pc_file(env!("CARGO_PKG_VERSION"), &libs))?;
    install_helper(tools, &helper_build_args(o), &built, &helper)?;
    Ok(o.out.clone())
}

/// The directory under the target dir the archive is localized in ([`localize`]).
const LOCALIZED: &str = "dist-localized";

/// The prefix of every symbol the archive keeps global: the C API's functions, as Mach-O names
/// them.
const API_PREFIX: &str = "_rvg_";

/// Writes `archive`, the archive installed, from `built`, Cargo's, in `work` (module doc): its
/// members linked into one object whose globals are the C API's alone, archived alone in `work`
/// with zero dates (`libtool -D`), and installed with mode 0644, so the same build gives the same
/// bytes and leaves the installed archive as it was. Fails where the archive written defines no
/// `rvg_` function, or another global ([`check_archive`]).
fn localize(tools: &mut dyn Tools, built: &Path, work: &Path, archive: &Path) -> Res<()> {
    std::fs::create_dir_all(work).map_err(|e| format!("{}: {e}", work.display()))?;
    let exported = work.join("exported-symbols");
    write(&exported, &format!("{API_PREFIX}*\n"))?;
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
    let nm = tools.output(
        "xcrun",
        &strs_with(&["nm", "--defined-only", "-P", "--no-llvm-bc"], archive),
    )?;
    check_archive(&nm, archive)
}

/// The symbols in `nm --defined-only -P`'s output, in its order: each line of a name and a
/// one-letter type, past the lines that name an archive's member. The type is upper case for a
/// global, lower case for a static symbol.
fn defined_symbols(nm: &str) -> Vec<(&str, char)> {
    nm.lines()
        .filter_map(|line| {
            let mut fields = line.split_whitespace();
            let name = fields.next()?;
            let mut kind = fields.next()?.chars();
            let letter = kind.next()?;
            kind.next().is_none().then_some((name, letter))
        })
        .collect()
}

/// Fails where `nm`, the archive's symbols, has no C API function, or a global not of the C API,
/// naming the first few.
fn check_archive(nm: &str, archive: &Path) -> Res<()> {
    let globals: Vec<&str> = defined_symbols(nm)
        .into_iter()
        .filter(|(_, kind)| kind.is_ascii_uppercase())
        .map(|(name, _)| name)
        .collect();
    if !globals.iter().any(|name| name.starts_with(API_PREFIX)) {
        return Err(format!(
            "{} defines no {API_PREFIX} function: the C API is missing",
            archive.display()
        ));
    }
    let first = |names: &[&str]| names.iter().take(8).copied().collect::<Vec<_>>().join(", ");
    let others: Vec<&str> = globals
        .iter()
        .copied()
        .filter(|name| !name.starts_with(API_PREFIX))
        .collect();
    if !others.is_empty() {
        return Err(format!(
            "{} defines {} global symbols besides the C API's, such as {}: a host's own copies \
             would clash with them",
            archive.display(),
            others.len(),
            first(&others)
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::testing::{Log, mode, put, tmp};
    use super::super::{DEFAULT_OUT, parse_args, strs};
    use super::*;
    use crate::tools::Profile;

    const OTOOL: &str = "\
/t/dist/lib/libreims_vgpu.dylib:
\t@rpath/libreims_vgpu.dylib (compatibility version 0.0.0, current version 0.0.0)
\t/System/Library/Frameworks/AppKit.framework/Versions/C/AppKit (compatibility version 45.0.0, current version 2685.60.104, weak)
\t/System/Library/Frameworks/Metal.framework/Versions/A/Metal (compatibility version 1.0.0, current version 373.2.0)
\t/usr/lib/libSystem.B.dylib (compatibility version 1.0.0, current version 1356.0.0)
\t/usr/lib/libiconv.2.dylib (compatibility version 7.0.0, current version 7.0.0)
\t/usr/lib/libobjc.A.dylib (compatibility version 1.0.0, current version 228.0.0)
";

    #[test]
    fn parse_args_defaults() {
        let o = parse_args(&[], Path::new("/t")).unwrap();
        assert_eq!(o.profile, Profile("release".into()));
        assert_eq!(o.out, PathBuf::from("/t/dist-vulkan"));
    }

    #[test]
    fn cargo_args_build_the_c_api_crate_only() {
        let o = parse_args(&[], Path::new("/t")).unwrap();
        assert_eq!(
            cargo_args(&o).join(" "),
            "rustc --profile release -p reims-vgpu-c --lib --crate-type cdylib,staticlib \
             --config env.MACOSX_DEPLOYMENT_TARGET=\"11.0\" \
             --config env.CFLAGS_aarch64_apple_darwin=\"-fno-common\""
        );
    }

    #[test]
    fn libs_private_names_frameworks_and_usr_lib_in_order() {
        assert_eq!(
            libs_private(OTOOL, INSTALL_NAME).unwrap(),
            strs(&[
                "-weak_framework",
                "AppKit",
                "-framework",
                "Metal",
                "-lSystem",
                "-liconv",
                "-lobjc"
            ])
        );
    }

    #[test]
    fn libs_private_refuses_what_is_not_the_system() {
        let otool = format!(
            "{OTOOL}\t/opt/homebrew/lib/libz.1.dylib (compatibility version 1.0.0, current version 1.3.1)\n"
        );
        let e = libs_private(&otool, INSTALL_NAME).unwrap_err();
        assert!(e.contains("/opt/homebrew/lib/libz.1.dylib"), "{e}");
        // The dylib's own install name, under another name, is not its own.
        let e = libs_private(OTOOL, "@rpath/other.dylib").unwrap_err();
        assert!(e.contains("@rpath/libreims_vgpu.dylib"), "{e}");
        assert!(libs_private("/x.dylib:\n", INSTALL_NAME).is_err());
    }

    #[test]
    fn layout_names_the_dylib() {
        assert_eq!(layout()[1], "lib/libreims_vgpu.dylib");
    }

    /// `nm --defined-only -P`'s listing of the localized archive: its member, the C API's
    /// functions, then a static symbol and a class.
    const LOCALIZED_ARCHIVE: &str = "libreims_vgpu.a[reims_vgpu.o]:\n\
        _rvg_graphics_device_create T 1000 20\n_rvg_status_message T 1020 8\n\
        _helper t 2000 40\n_OBJC_CLASS_$_RvgView s 3000 28\n";

    /// The programs as `dist` runs them: each call recorded; `libtool` writes the archive its
    /// `-o` names, `nm` lists `nm`, and anything else answers otool's listing.
    struct Programs {
        log: Log,
        nm: String,
    }

    impl Programs {
        fn new(nm: &str) -> Programs {
            Programs {
                log: Log {
                    answer: OTOOL.to_owned(),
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

    /// A tree the build would write: the libraries Cargo built and the header.
    fn built(name: &str) -> (PathBuf, PathBuf, PathBuf) {
        let root = tmp(name);
        let target = root.join("target");
        put(&target.join("release/libreims_vgpu_c.a"), "archive");
        put(&target.join("release/libreims_vgpu_c.dylib"), "dylib");
        put(&target.join("release/reims-vgpu-compile"), "helper");
        let header = root.join("reims_vgpu.h");
        put(&header, "header");
        (root.clone(), target, header)
    }

    #[test]
    fn dist_writes_the_tree_and_renames_the_dylib() {
        let (root, target, header) = built("tree");
        let o = parse_args(&[], &target).unwrap();
        // A previous tree's files are replaced.
        put(&o.out.join("lib/libreims_vgpu.a"), "old");
        let mut tools = Programs::new(LOCALIZED_ARCHIVE);
        let out = dist(&mut tools, &o, &target, &header).unwrap();
        assert_eq!(out, target.join(DEFAULT_OUT));
        let read = |p: &str| std::fs::read_to_string(out.join(p)).unwrap();
        assert_eq!(read("lib/libreims_vgpu.a"), "localized");
        assert_eq!(read("lib/libreims_vgpu.dylib"), "dylib");
        assert_eq!(read("include/reims_vgpu.h"), "header");
        assert!(read("lib/pkgconfig/reims-vgpu.pc").contains(
            "Libs.private: -weak_framework AppKit -framework Metal -lSystem -liconv -lobjc\n"
        ));
        assert_eq!(read("bin/reims-vgpu-compile"), "helper");
        assert_eq!(mode(&out.join("lib/libreims_vgpu.dylib")), 0o755);
        assert_eq!(mode(&out.join("lib/libreims_vgpu.a")), 0o644);
        assert_eq!(mode(&out.join("bin/reims-vgpu-compile")), 0o755);
        let dylib = out.join("lib/libreims_vgpu.dylib");
        let d = dylib.to_str().unwrap();
        let work = target.join("dist-localized");
        let named = work.join("libreims_vgpu.dylib");
        let n = named.to_str().unwrap();
        let exported = work.join("exported-symbols");
        assert_eq!(std::fs::read_to_string(&exported).unwrap(), "_rvg_*\n");
        let object = work.join("reims_vgpu.o");
        let packed = work.join("libreims_vgpu.a");
        let archive = out.join("lib/libreims_vgpu.a");
        let calls = tools.log.lines();
        assert!(calls[0].ends_with(
            " rustc --profile release -p reims-vgpu-c --lib --crate-type cdylib,staticlib \
             --config env.MACOSX_DEPLOYMENT_TARGET=\"11.0\" \
             --config env.CFLAGS_aarch64_apple_darwin=\"-fno-common\""
        ));
        assert!(calls[7].ends_with(
            " build --profile release -p reims-vgpu-c -p reims-vgpu-vulkan \
             --bin reims-vgpu-compile --config env.MACOSX_DEPLOYMENT_TARGET=\"11.0\" \
             --config env.CFLAGS_aarch64_apple_darwin=\"-fno-common\""
        ));
        assert_eq!(
            calls[1..7],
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
                    "xcrun nm --defined-only -P --no-llvm-bc {}",
                    archive.display()
                ),
                format!("xcrun install_name_tool -id @rpath/libreims_vgpu.dylib {n}"),
                format!("codesign -s - -f {n}"),
                format!("xcrun otool -L {d}"),
            ]
        );
        assert_eq!(calls.len(), 8, "{calls:?}");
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
        assert!(e.contains("_helper"), "{e}");
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// An archive with no `rvg_` function is refused
    #[test]
    fn dist_refuses_an_archive_without_the_c_api() {
        let (root, target, header) = built("noapi");
        let o = parse_args(&[], &target).unwrap();
        let mut tools = Programs::new("libreims_vgpu.a[reims_vgpu.o]:\n_helper t 2000 40\n");
        let e = dist(&mut tools, &o, &target, &header).unwrap_err();
        assert!(e.contains("defines no _rvg_ function"), "{e}");
        std::fs::remove_dir_all(&root).unwrap();
    }
}
