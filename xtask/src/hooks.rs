//! `cargo xtask hooks`: no build of the video crate but its tests' and the `testkit` feature's has
//! the test-only delays (`reims_vgpu_video::video_delay`), whose hooks the arms and the sessions
//! call; and the build with them has them, so that the check sees them where they are.
//!
//! Every hook site is in the video crate (its arms' writes, VA-API's and NVDEC's, and the
//! paravirtual sessions' answers and releases), and the library calls none outside its tests, so
//! the video crate's own object code is where a hook's body would be. Its library is compiled for
//! Linux, which builds every site, from any host (no link: nothing of a C toolchain), as an
//! optimized object with no debug info, once with its default features and once with `testkit`.
//! The default object must name nothing of the module (no symbol or string with `video_delay`
//! in it) and hold no `RVG_VIDEO_SEED`, the variable the harness reads its seed from; the
//! `testkit` object must name the module, which shows the scan finds it there. An empty
//! `#[inline(always)]` hook leaves nothing behind; one that grew a body of its own leaves its
//! symbols, statics or strings.

use std::path::{Path, PathBuf};
use std::process::Command;

use crate::tools;
use crate::util::{Res, repo_root};

/// The target the object is compiled for: Linux's, where both arms build.
const TARGET: &str = "x86_64-unknown-linux-gnu";

/// The module's name, as every symbol of its items spells it.
const MODULE: &[u8] = b"video_delay";

/// The harness's seed variable.
const SEED_VARIABLE: &[u8] = b"RVG_VIDEO_SEED";

pub(crate) fn cmd_hooks(_args: &[String]) -> Res<bool> {
    let dir = tools::target_dir(&mut tools::System)?.join("xtask-hooks");
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let default = object(&dir, false)?;
    let with = object(&dir, true)?;
    let found = scan(&default);
    let mut ok = true;
    if !found.is_empty() {
        eprintln!(
            "error: hooks: the default build of reims-vgpu-video for {TARGET} holds {}",
            found.join(" and ")
        );
        ok = false;
    }
    if !contains(&with, MODULE) {
        eprintln!(
            "error: hooks: the testkit build of reims-vgpu-video for {TARGET} names no \
             video_delay: the scan finds nothing where the hooks are"
        );
        ok = false;
    }
    if ok {
        println!(
            "hooks: ok (the default build of reims-vgpu-video for {TARGET} has no video_delay \
             and no RVG_VIDEO_SEED; its testkit build has the module)"
        );
    }
    Ok(ok)
}

/// The video crate's library for [`TARGET`], optimized, with no debug info, as one object in
/// `dir`, with the `testkit` feature where `testkit`: its bytes.
fn object(dir: &Path, testkit: bool) -> Res<Vec<u8>> {
    let name = if testkit { "testkit.o" } else { "default.o" };
    // Cargo runs rustc again only where the crate or its flags changed, so an object of an
    // earlier run with the same sources is the one it would write: kept, not removed. Where it
    // is gone all the same, the crate's release build for the target is cleaned, and built again.
    let out: PathBuf = dir.join(name);
    rustc(&out, testkit)?;
    if !out.exists() {
        let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".into());
        let status = Command::new(cargo)
            .args([
                "clean",
                "-p",
                "reims-vgpu-video",
                "--release",
                "--target",
                TARGET,
            ])
            .current_dir(repo_root())
            .status()
            .map_err(|e| format!("cargo: {e}"))?;
        if !status.success() {
            return Err(format!("cargo clean ({name}) failed: {status}"));
        }
        rustc(&out, testkit)?;
    }
    std::fs::read(&out).map_err(|e| format!("{}: {e}", out.display()))
}

/// `cargo rustc` of the video crate's library for [`TARGET`], its object written to `out`.
fn rustc(out: &Path, testkit: bool) -> Res<()> {
    let name = out.display();
    let mut cmd = Command::new(std::env::var("CARGO").unwrap_or_else(|_| "cargo".into()));
    cmd.args([
        "rustc",
        "-p",
        "reims-vgpu-video",
        "--lib",
        "--release",
        "--target",
        TARGET,
    ]);
    if testkit {
        cmd.args(["--features", "testkit"]);
    }
    cmd.args([
        "--",
        "-C",
        "debuginfo=0",
        "-C",
        "codegen-units=1",
        "-C",
        "embed-bitcode=no",
    ])
    .arg(format!("--emit=obj={}", out.display()))
    .env("CARGO_INCREMENTAL", "0")
    .current_dir(repo_root());
    println!(
        "$ cargo rustc -p reims-vgpu-video --lib --release --target {TARGET}{} -- ... \
         --emit=obj={}",
        if testkit { " --features testkit" } else { "" },
        out.display()
    );
    let status = cmd.status().map_err(|e| format!("cargo: {e}"))?;
    if !status.success() {
        return Err(format!("cargo rustc ({name}) failed: {status}"));
    }
    Ok(())
}

/// What of the hooks `object` holds: the module's name, the seed variable.
fn scan(object: &[u8]) -> Vec<String> {
    let mut found = Vec::new();
    if contains(object, MODULE) {
        found.push("a symbol or string naming video_delay".to_owned());
    }
    if contains(object, SEED_VARIABLE) {
        found.push("the string RVG_VIDEO_SEED".to_owned());
    }
    found
}

/// Whether `needle` is in `haystack`.
fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The scan finds the module's symbols, mangled as rustc mangles them, and the seed's
    /// variable, and nothing in an object of neither.
    #[test]
    fn the_scan_finds_the_module_and_the_seed_variable() {
        let legacy = b"..._ZN16reims_vgpu_video11video_delay2on2at17h0123456789abcdefE...";
        let v0 = b"..._RNvNtNtCs1a_16reims_vgpu_video11video_delay2on2at...";
        assert_eq!(scan(legacy).len(), 1);
        assert_eq!(scan(v0).len(), 1);
        assert_eq!(scan(b"..RVG_VIDEO_SEED..").len(), 1);
        assert!(scan(b"_ZN16reims_vgpu_video8paravirt7decoder4emit17hE").is_empty());
    }
}
