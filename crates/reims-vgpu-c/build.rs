//! On macOS: links the cdylib with the install name `@rpath/libreims_vgpu_c.dylib`.
//!
//! Without it the linker gives the dylib its output path as its install name (`LC_ID_DYLIB`), an
//! absolute path in the build directory, which a host linked to it records and dyld then loads,
//! whatever the host's rpaths. kache restores a cached link's output in another target directory
//! with the bytes it was first linked with, so the C harness of a new worktree linked to a dylib
//! that named the worktree it came from, and failed to load once that worktree was removed. With
//! `@rpath/` a host finds the dylib through its own rpaths, wherever the build ran. `cargo xtask
//! dist` names the dylib it installs `@rpath/libreims_vgpu.dylib` (`xtask/src/dist/macos.rs`).
//! Linux needs nothing: a cdylib built here has no soname, and a host linked to it records its
//! file name.
//!
//! On every host: stamps the library with the commit its tree is at (`src/build_stamp.rs`).

#[path = "src/build_stamp.rs"]
mod build_stamp;

/// The library's crates and the workspace's manifest, whose change the stamp is read again for
/// (`src/build_stamp.rs`): a tree changed since the last read is marked dirty.
const SOURCES: [&str; 8] = [
    "Cargo.toml",
    "crates/reims-vgpu",
    "crates/reims-vgpu-c",
    "crates/reims-vgpu-graphics",
    "crates/reims-vgpu-video",
    "crates/reims-vgpu-vulkan",
    "crates/reims-vgpu-window",
    "crates/reims-vgpu-wireless",
];

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    stamp();
    if std::env::var("CARGO_CFG_TARGET_OS").is_ok_and(|os| os == "macos") {
        println!("cargo:rustc-cdylib-link-arg=-Wl,-install_name,@rpath/libreims_vgpu_c.dylib");
    }
}

/// Stamps the library with the commit its tree is at (`src/build_stamp.rs`), as
/// `RVG_BUILD_STAMP`, read again where the checkout's HEAD or index moves or a source of the
/// library changes.
fn stamp() {
    let crate_dir =
        std::path::PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap_or_default());
    let root = crate_dir.join("../..");
    println!(
        "cargo:rustc-env=RVG_BUILD_STAMP={}",
        build_stamp::read(&root)
    );
    for file in build_stamp::git_files(&root) {
        println!("cargo:rerun-if-changed={}", file.display());
    }
    for source in SOURCES {
        let path = root.join(source);
        if path.exists() {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }
}
