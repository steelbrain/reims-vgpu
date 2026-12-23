//! Compiles the library's own shaders, `src/gpu/shaders.metal`, into `$OUT_DIR/shaders.metallib`
//! with Apple's tools, which `src/gpu/shaders.rs` includes, and the tests' into a metallib each:
//! the runtime makes libraries of metallibs, not of source. The tests' are those of one source
//! each, `src/gpu/<name>.metal` ([`TEST_LIBRARIES`]), whose head says what it is for;
//! `rounding.metal`'s again with fast math off, `rounding_safe`; the Core Image kernel
//! `ci_kernel.metal`, compiled as Core Image compiles one (`-fcikernel`, then `metallib
//! -cikernel`); and the shell tests' stitchable functions, `guest/bundle/tests/stitchable.metal`,
//! with the library Metal's stitcher makes of them into `$OUT_DIR/stitched.metallib`
//! ([`stitched`]). The two commands compile with the language Metal 4.0 and fast math, which are
//! what Metal's own `newLibraryWithSource:options:error:` compiles the same source with: a new
//! `MTLCompileOptions` reads `languageVersion` Metal 4.0 and `mathMode` Fast (measured on an M3
//! Max, macOS 26.7, 25G229). They need Xcode's Metal toolchain (`xcrun -sdk macosx metal`); a
//! `MACOSX_DEPLOYMENT_TARGET` changes no byte of the output. **Measured** with Metal 32023.922 on
//! an M3 Max (2026-11-07): a compile in another directory writes the same metallib (the AIR names
//! the source's path, the metallib does not), and so does a second compile, the stitched library's
//! included. The bytes follow the toolchain: a metallib records the compiler's version and its AIR
//! version and target (`air64_v29-apple-macosx27.2.0` there, `air64_v28-apple-macosx26.0.0` from
//! Metal 32023.921), so a Mac with another Xcode writes each file again with the same sources.
//!
//! No Rust test loads those marked [`Reader::Guest`]: with the rest of `metallibs/`, they are the
//! corpus of the guest's AIR reader test, `guest/bundle/tests/air_arguments_test.cpp`, which reads
//! every metallib the directory holds (`RGFX_COMMITTED_METALLIBS`, `make -C guest test`). So a
//! Mac's build compiles them only where it writes that directory, `cargo xtask metallibs`' build.
//!
//! A build takes the metallibs a Mac compiled before: those committed in `metallibs/` beside this
//! file ([`COMMITTED`]), or, on any host but a Mac, those in the directory `RVG_METALLIB_DIR`
//! names. So a Mac needs no Metal toolchain to build the library, which Apple's Command Line Tools
//! lack and most people's Macs with it; it compiles them itself, with its Xcode, only where the
//! committed ones are not of this tree's sources, as after an edit of one. Each file is copied once
//! the directory's `metallibs.toml` names it with the sha256 of the commands and sources this tree
//! would compile it from ([`digest`]); a file it names with another fails the build off a Mac,
//! which `cargo xtask metallibs` on a Mac mends. That command builds with
//! `RVG_METALLIB_EXPORT=<dir>` (`metallibs/` unless it is given one), which compiles every file and
//! then copies them and the record into `<dir>`. Every build writes the record of this tree's
//! sources into `$OUT_DIR/metallibs.toml` too, which a test holds `metallibs/`'s equal to
//! (`gpu::shaders`), so a source changed without its metallib fails `cargo xtask check` on a Mac. A
//! Mac ignores `RVG_METALLIB_DIR`, with a warning.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use sha2::{Digest, Sha256};

/// The commands that compile a metallib of one source: to AIR, then the library.
const COMPILE: [&str; 3] = ["metal", "-std=metal4.0", "-c"];

/// The commands that compile a metallib of one source with fast math off.
const COMPILE_SAFE: [&str; 4] = ["metal", "-std=metal4.0", "-fno-fast-math", "-c"];

/// The commands that compile a Core Image kernel library of one source, as Core Image's own,
/// read from standard input: of a file, `-fcikernel` writes the file's absolute path into the
/// metallib, and of standard input no path (measured with Apple metal 32023.922).
const CI_KERNEL: [&str; 6] = ["metal", "-fcikernel", "-x", "metal", "-c", "-"];

/// The commands that make the metallib of a Core Image kernel.
const CI_KERNEL_LIBRARY: [&str; 2] = ["metallib", "-cikernel"];

/// The commands that build `src/gpu/stitch.m`, the stitcher [`stitched`] runs.
const STITCH_TOOL: [&str; 6] = [
    "clang",
    "-fobjc-arc",
    "-framework",
    "Metal",
    "-framework",
    "Foundation",
];

/// Who reads a metallib of the tests'.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Reader {
    /// The Rust tests, from `OUT_DIR`, so every build has it.
    Tests,
    /// The guest's AIR reader test alone, from `metallibs/`.
    Guest,
}

/// The tests' metallibs of one source each, `src/gpu/<name>.metal`, in the record's order.
const TEST_LIBRARIES: [(&str, Reader); 22] = [
    ("no_draw", Reader::Guest),
    ("icb_encode", Reader::Guest),
    ("barycentric", Reader::Guest),
    ("vertex_ids", Reader::Guest),
    ("reach", Reader::Tests),
    ("rounding", Reader::Tests),
    ("ycbcr_probe", Reader::Tests),
    ("refused", Reader::Guest),
    ("simd_stages", Reader::Guest),
    ("depth_denormals", Reader::Guest),
    ("slice_write_repro", Reader::Guest),
    ("unrasterized", Reader::Guest),
    ("icb_color1", Reader::Guest),
    ("numbered_samplers", Reader::Tests),
    ("spin", Reader::Guest),
    ("rgbx", Reader::Guest),
    ("argument_probe", Reader::Guest),
    ("linked_caller", Reader::Tests),
    ("linked_callee", Reader::Tests),
    ("mesh", Reader::Tests),
    ("optional_constant", Reader::Tests),
    ("visible_tables", Reader::Tests),
];

/// One step of the build: the files it makes in `OUT_DIR`, what makes them (the commands, as
/// recorded), and the sources they are made of.
struct Step {
    files: Vec<String>,
    commands: String,
    sources: Vec<PathBuf>,
}

/// Every step, in order.
fn steps(manifest: &Path) -> Vec<Step> {
    let gpu = manifest.join("src/gpu");
    let one = |name: &str, source: PathBuf, compile: &[&str]| Step {
        files: vec![format!("{name}.metallib")],
        commands: format!("{} | metallib", compile.join(" ")),
        sources: vec![source],
    };
    let mut steps = vec![one("shaders", gpu.join("shaders.metal"), &COMPILE)];
    for (name, _) in TEST_LIBRARIES {
        steps.push(one(name, gpu.join(format!("{name}.metal")), &COMPILE));
    }
    steps.push(one(
        "rounding_safe",
        gpu.join("rounding.metal"),
        &COMPILE_SAFE,
    ));
    steps.push(Step {
        files: vec!["ci_kernel.metallib".to_owned()],
        commands: format!("{} | {}", CI_KERNEL.join(" "), CI_KERNEL_LIBRARY.join(" ")),
        sources: vec![gpu.join("ci_kernel.metal")],
    });
    steps.push(Step {
        files: vec![
            "stitchable.metallib".to_owned(),
            "stitched.metallib".to_owned(),
        ],
        commands: format!(
            "{} | metallib | {} | stitch",
            COMPILE.join(" "),
            STITCH_TOOL.join(" ")
        ),
        sources: vec![
            manifest.join("../../guest/bundle/tests/stitchable.metal"),
            gpu.join("stitch.m"),
        ],
    });
    steps
}

/// The sha256 of a step's commands and sources, in hex: what `metallibs.toml` records of each of
/// its files.
fn digest(step: &Step) -> Result<String, String> {
    let mut hash = Sha256::new();
    hash.update(step.commands.as_bytes());
    for source in &step.sources {
        let bytes = std::fs::read(source).map_err(|e| format!("{}: {e}", source.display()))?;
        let name = source
            .file_name()
            .map(|n| n.as_encoded_bytes())
            .unwrap_or_default();
        hash.update([0]);
        hash.update(name);
        hash.update([0]);
        hash.update(&bytes);
    }
    Ok(hash.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// The record of a directory of metallibs: `metallibs.toml`'s name.
const RECORD: &str = "metallibs.toml";

/// The directory beside this file that holds the metallibs a Mac compiled, which a build takes
/// (module docs).
const COMMITTED: &str = "metallibs";

fn main() -> Result<(), String> {
    let manifest = PathBuf::from(var("CARGO_MANIFEST_DIR")?);
    let out = PathBuf::from(var("OUT_DIR")?);
    println!("cargo:rerun-if-env-changed=RVG_METALLIB_DIR");
    println!("cargo:rerun-if-env-changed=RVG_METALLIB_EXPORT");
    let steps = steps(&manifest);
    for source in steps.iter().flat_map(|s| &s.sources) {
        println!("cargo:rerun-if-changed={}", source.display());
    }
    write_record(&steps, &out.join(RECORD))?;
    let dir = std::env::var_os("RVG_METALLIB_DIR");
    if !cfg!(target_os = "macos") {
        let dir = dir.map_or_else(|| manifest.join(COMMITTED), PathBuf::from);
        return copy_checked(&steps, &dir, &out);
    }
    if dir.is_some() {
        println!(
            "cargo:warning=RVG_METALLIB_DIR is ignored on a Mac, which takes the committed \
             metallibs, or compiles its own where a source changed"
        );
    }
    if let Some(dir) = std::env::var_os("RVG_METALLIB_EXPORT") {
        compile(&manifest, &out, true)?;
        return export(&steps, &out, Path::new(&dir));
    }
    match copy_checked(&steps, &manifest.join(COMMITTED), &out) {
        Ok(()) => Ok(()),
        // A source changed since they were compiled: this Mac compiles its own.
        Err(_) => compile(&manifest, &out, false),
    }
}

/// Compiles the metallibs into `out` with Apple's tools (module docs), those the guest's test alone
/// reads ([`Reader::Guest`]) where `all`.
fn compile(manifest: &Path, out: &Path, all: bool) -> Result<(), String> {
    let source = manifest.join("src/gpu/shaders.metal");
    xcrun(&COMPILE, &source, &out.join("shaders.air"))?;
    xcrun(
        &["metallib"],
        &out.join("shaders.air"),
        &out.join("shaders.metallib"),
    )?;
    for (name, reader) in TEST_LIBRARIES {
        if reader == Reader::Guest && !all {
            continue;
        }
        let source = manifest.join(format!("src/gpu/{name}.metal"));
        let air = out.join(format!("{name}.air"));
        let metallib = out.join(format!("{name}.metallib"));
        xcrun(&COMPILE, &source, &air)?;
        xcrun(&["metallib"], &air, &metallib)?;
    }
    if all {
        // The same functions with fast math off.
        let source = manifest.join("src/gpu/rounding.metal");
        let (air, metallib) = (
            out.join("rounding_safe.air"),
            out.join("rounding_safe.metallib"),
        );
        xcrun(&COMPILE_SAFE, &source, &air)?;
        xcrun(&["metallib"], &air, &metallib)?;
        // The tests' Core Image kernel library.
        let source = manifest.join("src/gpu/ci_kernel.metal");
        let (air, metallib) = (out.join("ci_kernel.air"), out.join("ci_kernel.metallib"));
        xcrun_stdin(&CI_KERNEL, &source, &air)?;
        xcrun(&CI_KERNEL_LIBRARY, &air, &metallib)?;
    }
    stitched(manifest, out)
}

/// Compiles the shell tests' stitchable functions into `stitchable.metallib`, and writes into
/// `stitched.metallib` the library Metal's stitcher makes of its graph `fused` over them, as the
/// bytes Metal answers for it: what a guest sends of a stitched library, which only Metal's
/// stitcher makes. `src/gpu/stitch.m` stitches, on the CPU, on the Mac's default device.
fn stitched(manifest: &Path, out: &Path) -> Result<(), String> {
    let source = manifest.join("../../guest/bundle/tests/stitchable.metal");
    let (air, stitchable, stitched) = (
        out.join("stitchable.air"),
        out.join("stitchable.metallib"),
        out.join("stitched.metallib"),
    );
    xcrun(&COMPILE, &source, &air)?;
    xcrun(&["metallib"], &air, &stitchable)?;
    let tool = out.join("stitch");
    xcrun(&STITCH_TOOL, &manifest.join("src/gpu/stitch.m"), &tool)?;
    let mut cmd = Command::new(&tool);
    cmd.arg(&stitchable).arg(&stitched);
    let status = cmd.status().map_err(|e| format!("{cmd:?}: {e}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("{cmd:?}: {status}"))
    }
}

/// Copies the metallibs of every step from `dir` into `out`, once `dir`'s record names
/// each with the hash of this tree's commands and sources.
fn copy_checked(steps: &[Step], dir: &Path, out: &Path) -> Result<(), String> {
    let record_path = dir.join(RECORD);
    println!("cargo:rerun-if-changed={}", record_path.display());
    let text = std::fs::read_to_string(&record_path).map_err(|e| {
        format!(
            "{}: {e} (run `cargo xtask metallibs {}` on a Mac)",
            record_path.display(),
            dir.display()
        )
    })?;
    let record: BTreeMap<String, String> = text
        .lines()
        .filter_map(|line| {
            let (file, hash) = line.split_once(" = ")?;
            Some((
                file.trim_matches('"').to_owned(),
                hash.trim_matches('"').to_owned(),
            ))
        })
        .collect();
    for step in steps {
        let hash = digest(step)?;
        for file in &step.files {
            if record.get(file) != Some(&hash) {
                return Err(format!(
                    "{file} in {} was not built from this tree's sources: re-run `cargo xtask \
                     metallibs {}` on a Mac",
                    dir.display(),
                    dir.display()
                ));
            }
            let from = dir.join(file);
            println!("cargo:rerun-if-changed={}", from.display());
            std::fs::copy(&from, out.join(file)).map_err(|e| format!("{}: {e}", from.display()))?;
        }
    }
    Ok(())
}

/// Copies the metallibs of every step from `out` into `dir`, with the record of the hash
/// each was built from.
fn export(steps: &[Step], out: &Path, dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for step in steps {
        for file in &step.files {
            let from = out.join(file);
            std::fs::copy(&from, dir.join(file)).map_err(|e| format!("{}: {e}", from.display()))?;
        }
    }
    let record_path = dir.join(RECORD);
    write_record(steps, &record_path)?;
    println!("cargo:rerun-if-changed={}", record_path.display());
    Ok(())
}

/// Writes at `path` the record of every step's files: each with the hash of the commands
/// and sources it is built from.
fn write_record(steps: &[Step], path: &Path) -> Result<(), String> {
    let mut record = String::from(
        "# The metallibs beside this file and the sha256 of the commands and sources each was\n\
         # built from (cargo xtask metallibs; reims-vgpu-vulkan/build.rs).\n",
    );
    for step in steps {
        let hash = digest(step)?;
        for file in &step.files {
            record.push_str(&format!("\"{file}\" = \"{hash}\"\n"));
        }
    }
    std::fs::write(path, record).map_err(|e| format!("{}: {e}", path.display()))
}

/// What a build that compiles the metallibs, a Mac's, needs.
const NEEDS: &str = "a shader of this tree is newer than its committed metallib, and compiling it \
                     on a Mac takes Xcode's Metal toolchain (`xcodebuild -downloadComponent \
                     MetalToolchain`)";

/// The build script's environment variable `name`.
fn var(name: &str) -> Result<String, String> {
    std::env::var(name).map_err(|e| format!("{name}: {e}"))
}

/// Runs `xcrun -sdk macosx <tool...> -o <output>` with `input` its standard input, failing on a
/// non-zero exit.
fn xcrun_stdin(tool: &[&str], input: &Path, output: &Path) -> Result<(), String> {
    let stdin = std::fs::File::open(input).map_err(|e| format!("{}: {e}", input.display()))?;
    let mut cmd = Command::new("xcrun");
    cmd.args(["-sdk", "macosx"])
        .args(tool)
        .arg("-o")
        .arg(output)
        .stdin(stdin);
    let status = cmd
        .status()
        .map_err(|e| format!("{cmd:?}: {e} ({NEEDS})"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("{cmd:?}: {status} ({NEEDS})"))
    }
}

/// Runs `xcrun -sdk macosx <tool...> <input> -o <output>`, failing on a non-zero exit.
fn xcrun(tool: &[&str], input: &Path, output: &Path) -> Result<(), String> {
    let mut cmd = Command::new("xcrun");
    cmd.args(["-sdk", "macosx"])
        .args(tool)
        .arg(input)
        .arg("-o")
        .arg(output);
    let status = cmd
        .status()
        .map_err(|e| format!("{cmd:?}: {e} ({NEEDS})"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("{cmd:?}: {status} ({NEEDS})"))
    }
}
