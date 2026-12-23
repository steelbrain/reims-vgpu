//! On Linux: fails the build where the SDL3 it links was built without a piece the window needs
//! (`build/sdl_config.rs`), read from SDL's build configuration in the build tree sdl3-sys built
//! it in, which sdl3-sys's `links` metadata names (`DEP_SDL3_OUT_DIR`). SDL leaves out a video
//! driver or option, with no error, where the build host lacks its headers; the failure names each
//! piece missing, what the window lacks without it, and the packages that give it. Where SDL is
//! left unbuilt (`sdl-no-link`) there is no configuration, and nothing is checked.

#[path = "build/sdl_config.rs"]
mod sdl_config;

use std::path::{Path, PathBuf};

fn main() -> Result<(), String> {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=build/sdl_config.rs");
    match std::env::var("CARGO_CFG_TARGET_OS").as_deref() {
        Ok("linux") => sdl_has_what_the_window_needs(),
        _ => Ok(()),
    }
}

/// The failure where sdl3-sys names no build tree: SDL was not built from source.
const NO_SDL_OUT: &str = "sdl3-sys named no DEP_SDL3_OUT_DIR, so the window's build cannot read \
                          what SDL3 was built with: it needs SDL built from source (sdl3-sys's \
                          build-from-source)";

/// The failure where SDL's CMake cache names no build type, whose directory holds its
/// configuration.
const NO_BUILD_TYPE: &str = "SDL3's CMake cache names no CMAKE_BUILD_TYPE, so the window's build \
                             cannot find SDL's build configuration";

/// Fails a Linux build whose SDL lacks a piece of [`sdl_config::PIECES`] (the module doc).
fn sdl_has_what_the_window_needs() -> Result<(), String> {
    if std::env::var_os("CARGO_FEATURE_SDL_NO_LINK").is_some() {
        return Ok(());
    }
    println!("cargo:rerun-if-env-changed=DEP_SDL3_OUT_DIR");
    let Some(sdl_out) = std::env::var_os("DEP_SDL3_OUT_DIR") else {
        return Err(NO_SDL_OUT.to_owned());
    };
    let sdl_out = PathBuf::from(sdl_out);
    let cache = read(&sdl_out.join("build").join("CMakeCache.txt"))?;
    let Some(build_type) = sdl_config::build_type(&cache) else {
        return Err(NO_BUILD_TYPE.to_owned());
    };
    let config = sdl_config::config_path(&sdl_out, &build_type);
    // Run again where SDL is configured again, as after a `cargo clean -p sdl3-sys`.
    println!("cargo:rerun-if-changed={}", config.display());
    let missing = sdl_config::missing(&read(&config)?);
    if missing.is_empty() {
        return Ok(());
    }
    let out_dir = PathBuf::from(std::env::var_os("OUT_DIR").unwrap_or_default());
    let target = std::env::var("TARGET").unwrap_or_default();
    let clean = sdl_config::clean_command(&out_dir, &target);
    let kache = sdl_config::under_kache(std::env::var_os("RUSTC_WRAPPER").as_deref());
    Err(sdl_config::message(&missing, &clean, kache))
}

/// The text of SDL's file at `path`.
fn read(path: &Path) -> Result<String, String> {
    std::fs::read_to_string(path).map_err(|e| format!("cannot read SDL3's {}: {e}", path.display()))
}
