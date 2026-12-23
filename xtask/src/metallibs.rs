//! `cargo xtask metallibs`: the Vulkan platform's metallibs, compiled on a Mac into the directory
//! the repository holds, `crates/reims-vgpu-vulkan/metallibs`. The runtime makes libraries of
//! metallibs, and only Xcode's Metal toolchain compiles Metal's language into them, so a build
//! copies these instead, once `reims-vgpu-vulkan/build.rs` has checked the directory's
//! `metallibs.toml` against the tree's sources.
//!
//! The command runs that build script with `RVG_METALLIB_EXPORT` set: it compiles every metallib,
//! those the guest's tests alone read among them, then copies each one and the record of what it
//! was built from into the directory.

use crate::util::{Res, repo_root};

/// `cargo xtask metallibs`.
pub fn cmd_metallibs(args: &[String]) -> Res<bool> {
    if !args.is_empty() {
        return Err("usage: cargo xtask metallibs".to_owned());
    }
    if !cfg!(target_os = "macos") {
        return Err("the metallibs are compiled with Xcode's Metal toolchain, on a Mac".to_owned());
    }
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned());
    println!("$ RVG_METALLIB_EXPORT=1 {cargo} check -p reims-vgpu-vulkan");
    let status = std::process::Command::new(cargo)
        .args(["check", "-p", "reims-vgpu-vulkan"])
        .env("RVG_METALLIB_EXPORT", "1")
        .current_dir(repo_root())
        .status()
        .map_err(|e| format!("cargo: {e}"))?;
    if status.success() {
        println!("metallibs: crates/reims-vgpu-vulkan/metallibs/metallibs.toml");
    }
    Ok(status.success())
}
