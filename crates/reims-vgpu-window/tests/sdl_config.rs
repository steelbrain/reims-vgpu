//! The check of SDL3's build configuration that the window's build script makes on Linux
//! (`build/sdl_config.rs`), over configuration headers written for these tests in the form SDL
//! 3.4.18's CMake writes `SDL_build_config.h` (`tests/fixtures/sdl-config`): an option compiled in
//! as `#define NAME VALUE`, one left out as `/* #undef NAME */`.

#[path = "../build/sdl_config.rs"]
mod sdl_config;

use sdl_config::{Piece, build_type, clean_command, config_path, message, missing, under_kache};
use std::ffi::OsStr;
use std::path::Path;

/// The names of `pieces`, in their order.
fn names(pieces: &[&Piece]) -> Vec<&'static str> {
    pieces.iter().map(|piece| piece.name).collect()
}

#[test]
fn a_build_with_every_piece_lacks_none() {
    let config = include_str!("fixtures/sdl-config/full.h");
    assert_eq!(names(&missing(config)), Vec::<&str>::new());
}

#[test]
fn a_build_without_wayland_lacks_the_wayland_driver_and_libdecor() {
    let config = include_str!("fixtures/sdl-config/no-wayland.h");
    assert_eq!(names(&missing(config)), ["the Wayland driver", "libdecor"]);
}

#[test]
fn a_build_without_x11_lacks_the_x11_driver_and_its_extensions() {
    let config = include_str!("fixtures/sdl-config/no-x11.h");
    assert_eq!(
        names(&missing(config)),
        ["the X11 driver", "Xcursor", "XInput2", "XRandR"]
    );
}

#[test]
fn a_build_without_xinput2_lacks_xinput2() {
    let config = include_str!("fixtures/sdl-config/no-xinput2.h");
    assert_eq!(names(&missing(config)), ["XInput2"]);
}

#[test]
fn a_build_without_libdecor_lacks_libdecor() {
    let config = include_str!("fixtures/sdl-config/no-libdecor.h");
    assert_eq!(names(&missing(config)), ["libdecor"]);
}

/// An extension's macro begins with its driver's name, and is not the driver's.
#[test]
fn an_extension_s_define_is_not_its_driver_s() {
    let config = "#define SDL_VIDEO_DRIVER_X11_XCURSOR 1\n\
                  #define SDL_VIDEO_DRIVER_X11_XINPUT2 1\n\
                  #define SDL_VIDEO_DRIVER_X11_XRANDR 1\n\
                  #define SDL_VIDEO_DRIVER_WAYLAND_DYNAMIC 1\n\
                  #define HAVE_LIBDECOR_H 1\n\
                  #define SDL_VIDEO_VULKAN 1\n";
    assert_eq!(
        names(&missing(config)),
        ["the X11 driver", "the Wayland driver"]
    );
}

#[test]
fn the_configuration_is_found_by_the_build_type_in_sdl_s_cmake_cache() {
    let cache = "# This is the CMakeCache file.\nCMAKE_BUILD_TYPE:STRING=RelWithDebInfo\n\
                 CMAKE_C_COMPILER:FILEPATH=/usr/bin/cc\n";
    let kind = build_type(cache);
    assert_eq!(kind.as_deref(), Some("relwithdebinfo"));
    assert_eq!(
        config_path(
            Path::new("/t/release/build/sdl3-sys-1/out"),
            "relwithdebinfo"
        ),
        Path::new(
            "/t/release/build/sdl3-sys-1/out/build/include-config-relwithdebinfo/build_config/\
             SDL_build_config.h"
        )
    );
    assert_eq!(build_type("CMAKE_C_COMPILER:FILEPATH=/usr/bin/cc\n"), None);
}

/// Cargo's build directory holds a build script's `OUT_DIR` at `build/<package>-<hash>/out`, or in
/// its newer layout at `build/<package>/<hash>/out` (the nightly Cargo of rust-toolchain.toml,
/// read from a build's target directory).
#[test]
fn the_clean_command_names_the_build_s_profile_and_its_named_target() {
    let target = "x86_64-unknown-linux-gnu";
    let out = |dir: &str| clean_command(Path::new(dir), target);
    assert_eq!(
        out("/w/target/debug/build/reims-vgpu-window-0a1b/out"),
        "cargo clean --profile dev -p sdl3-sys"
    );
    assert_eq!(
        out("/w/target/release/build/reims-vgpu-window-0a1b/out"),
        "cargo clean --profile release -p sdl3-sys"
    );
    assert_eq!(
        out("/w/target/x86_64-unknown-linux-gnu/debug/build/reims-vgpu-window-0a1b/out"),
        "cargo clean --profile dev --target x86_64-unknown-linux-gnu -p sdl3-sys"
    );
    assert_eq!(
        out("/w/target/release/build/reims-vgpu-window/0a1b2c3d/out"),
        "cargo clean --profile release -p sdl3-sys"
    );
    assert_eq!(
        out("/w/target/x86_64-unknown-linux-gnu/debug/build/reims-vgpu-window/0a1b2c3d/out"),
        "cargo clean --profile dev --target x86_64-unknown-linux-gnu -p sdl3-sys"
    );
    assert_eq!(
        out("/store/run/out"),
        "cargo clean -p sdl3-sys, with the build's --profile"
    );
}

#[test]
fn the_message_names_each_missing_piece_what_it_gives_and_how_sdl_builds_again() {
    let config = include_str!("fixtures/sdl-config/no-wayland.h");
    let clean = "cargo clean --profile release -p sdl3-sys";
    let text = message(&missing(config), clean, false);
    assert!(
        text.starts_with("SDL3 was built without the Wayland driver ("),
        "{text}"
    );
    for piece in missing(config) {
        assert!(
            text.contains(&format!("{} ({})", piece.name, piece.loss)),
            "{text}"
        );
    }
    assert!(text.contains("scripts/install-ctl.sh"), "{text}");
    assert!(
        text.ends_with(&format!("then build SDL again: {clean}.")),
        "{text}"
    );
    assert!(!text.contains("KACHE"), "{text}");
}

#[test]
fn under_kache_the_message_turns_its_build_script_cache_off() {
    assert!(under_kache(Some(OsStr::new("/home/u/.cargo/bin/kache"))));
    assert!(under_kache(Some(OsStr::new("kache"))));
    assert!(!under_kache(Some(OsStr::new("/usr/bin/sccache"))));
    assert!(!under_kache(None));
    let config = include_str!("fixtures/sdl-config/no-libdecor.h");
    let text = message(&missing(config), "cargo clean -p sdl3-sys", true);
    assert!(text.contains("KACHE_BUILD_SCRIPT_CACHE=0"), "{text}");
}
