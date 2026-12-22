//! What SDL3 must have compiled in for the window on Linux, read from SDL's build configuration,
//! `SDL_build_config.h`, which SDL 3.4.22's CMake writes into its build tree
//! (`include-config-<build type>/build_config/`, its `CMakeLists.txt`) and does not install.
//!
//! SDL builds a video driver or option where it finds its headers, and leaves it out, with no
//! error, where it does not (its `cmake/sdlchecks.cmake`): no X11 driver where
//! `X11/extensions/Xext.h` is missing, no Wayland driver where pkg-config finds no `xkbcommon`,
//! `wayland-client`, `wayland-egl`, `wayland-cursor` or `egl`, and no libdecor where it finds no
//! `libdecor-0`. A window built from such an SDL lacks what the piece gives, decided by the
//! headers its build host happened to have. So the window crate's build script (`build.rs`) reads
//! the configuration of the SDL it links on Linux and fails the build where any of [`PIECES`] is
//! missing, naming each and what the window loses without it. SDL's own CMake already stops on a
//! missing X11 extension where it builds the X11 driver; the extensions here are held all the
//! same, for an SDL that would leave one out. `tests/sdl_config.rs` holds the check over
//! configuration headers written for it.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

/// A piece of SDL3 the window needs on Linux.
pub struct Piece {
    /// The macro SDL's build configuration defines where the piece is compiled in.
    pub define: &'static str,
    /// The piece, as the build's failure names it.
    pub name: &'static str,
    /// What the window lacks where SDL was built without it (read from SDL 3.4.22's code and the
    /// window's).
    pub loss: &'static str,
}

/// The pieces the window needs, in the order the build's failure names them.
pub const PIECES: [Piece; 7] = [
    Piece {
        define: "SDL_VIDEO_DRIVER_X11",
        name: "the X11 driver",
        loss: "no window on an X11 desktop",
    },
    // SDL's color cursors on X11 are Xcursor images; without it, `X11_CreatePixmapCursor`'s
    // bitmap of two colours and a mask (`SDL_x11mouse.c`).
    Piece {
        define: "SDL_VIDEO_DRIVER_X11_XCURSOR",
        name: "Xcursor",
        loss: "on X11 the guest's cursor in two colours with hard edges",
    },
    // SDL's relative mode on X11 is XInput2's raw motion, and is refused without it
    // (`X11_SetRelativeMouseMode`), as the window's lock (`sdl_thread::sdl::apply_hold`).
    Piece {
        define: "SDL_VIDEO_DRIVER_X11_XINPUT2",
        name: "XInput2",
        loss: "no pointer lock on X11, so a game's mouse stops at the image's edge",
    },
    // Without XRandR, SDL lists the X screen as one display with no refresh rate
    // (`X11_InitModes_StdXlib`), which the window reads as 60 Hz (`screens::screen_refresh`).
    Piece {
        define: "SDL_VIDEO_DRIVER_X11_XRANDR",
        name: "XRandR",
        loss: "on X11 every monitor as one screen, offered at 60 Hz, not at its own rate",
    },
    Piece {
        define: "SDL_VIDEO_DRIVER_WAYLAND",
        name: "the Wayland driver",
        loss: "on a Wayland desktop the window only through XWayland",
    },
    // GNOME's and Weston's compositors draw no decorations of their own; SDL's Wayland driver
    // draws them through libdecor.
    Piece {
        define: "HAVE_LIBDECOR_H",
        name: "libdecor",
        loss: "no window decorations on GNOME and Weston",
    },
    // The window's image is drawn into a Vulkan swapchain of SDL's surface
    // (`SDL_Vulkan_CreateSurface`).
    Piece {
        define: "SDL_VIDEO_VULKAN",
        name: "Vulkan support",
        loss: "no window, as its image is drawn through a Vulkan surface",
    },
];

/// The pieces of [`PIECES`] that `config`, the text of an `SDL_build_config.h`, does not define.
pub fn missing(config: &str) -> Vec<&'static Piece> {
    let defined: Vec<&str> = config.lines().filter_map(defined_name).collect();
    PIECES
        .iter()
        .filter(|piece| !defined.contains(&piece.define))
        .collect()
}

/// The macro a `#define` line defines, or `None` for any other line: SDL writes an option it left
/// out as `/* #undef NAME */`.
fn defined_name(line: &str) -> Option<&str> {
    let rest = line.trim_start().strip_prefix('#')?.trim_start();
    let rest = rest.strip_prefix("define")?;
    if !rest.starts_with(char::is_whitespace) {
        return None;
    }
    rest.split_whitespace().next()
}

/// The build type SDL was configured with, from its CMake cache (`CMakeCache.txt`'s
/// `CMAKE_BUILD_TYPE` entry), lowercased as SDL names its configuration's directory
/// (`$<LOWER_CASE:$<CONFIG>>`).
pub fn build_type(cache: &str) -> Option<String> {
    cache.lines().find_map(|line| {
        let (_, value) = line.strip_prefix("CMAKE_BUILD_TYPE:")?.split_once('=')?;
        Some(value.trim().to_lowercase())
    })
}

/// Where SDL's build configuration is for `build_type`, under `sdl_out`, the directory sdl3-sys
/// built SDL in (its `links` metadata, `DEP_SDL3_OUT_DIR`), whose `build` the cmake crate
/// configures SDL in.
pub fn config_path(sdl_out: &Path, build_type: &str) -> PathBuf {
    sdl_out
        .join("build")
        .join(format!("include-config-{build_type}"))
        .join("build_config")
        .join("SDL_build_config.h")
}

/// The command that has the next build make SDL again, for a build script whose `OUT_DIR` is
/// `out_dir` and whose target is `target`: `cargo clean` of sdl3-sys in the build's profile (`dev`
/// for the `debug` directory), and for that target where the build named one. Cargo's build
/// directory holds an `OUT_DIR` at `<profile dir>/build/<package>-<hash>/out`, or in its newer
/// layout at `<profile dir>/build/<package>/<hash>/out`, under `<target dir>[/<target>]`. Where
/// `out_dir` is in neither layout, the profile is left to the reader.
pub fn clean_command(out_dir: &Path, target: &str) -> String {
    let build = out_dir
        .ancestors()
        .skip(2)
        .take(2)
        .find(|dir| dir.file_name() == Some(OsStr::new("build")));
    let profile_dir = build.and_then(Path::parent);
    let name = profile_dir.and_then(Path::file_name);
    let Some(profile) = name.and_then(OsStr::to_str) else {
        return "cargo clean -p sdl3-sys, with the build's --profile".to_owned();
    };
    let profile = if profile == "debug" { "dev" } else { profile };
    let above = profile_dir.and_then(Path::parent).and_then(Path::file_name);
    if above == Some(OsStr::new(target)) {
        format!("cargo clean --profile {profile} --target {target} -p sdl3-sys")
    } else {
        format!("cargo clean --profile {profile} -p sdl3-sys")
    }
}

/// Whether the build runs through kache, from the wrapper Cargo runs rustc through
/// (`RUSTC_WRAPPER`, which Cargo gives a build script).
pub fn under_kache(wrapper: Option<&OsStr>) -> bool {
    wrapper.map(Path::new).and_then(Path::file_stem) == Some(OsStr::new("kache"))
}

/// The build's failure for the `missing` pieces: each with what the window lacks without it, the
/// packages that give them, and how the next build makes SDL again (`clean`). Under kache
/// (`kache`), whose build-script cache keys SDL's build by no header of the host and would serve
/// the same build again, that build also turns the cache off.
pub fn message(missing: &[&Piece], clean: &str, kache: bool) -> String {
    let pieces: Vec<String> = missing
        .iter()
        .map(|piece| format!("{} ({})", piece.name, piece.loss))
        .collect();
    let mut text = format!(
        "SDL3 was built without {}. Install the X11, Wayland and libdecor development headers \
         that scripts/install-ctl.sh installs (its apt_pkgs, pacman_pkgs and dnf_pkgs lists), \
         then build SDL again: {clean}",
        pieces.join("; ")
    );
    if kache {
        text.push_str(
            ", and run that build with KACHE_BUILD_SCRIPT_CACHE=0, as kache's build-script cache \
             would serve SDL's earlier build again",
        );
    }
    text.push('.');
    text
}
