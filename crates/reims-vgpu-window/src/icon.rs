//! reims-vgpu's icon, which the host shows for the windows: in the Dock and ⌘Tab on macOS, on the
//! task bar on Linux and Windows. It is the mark on its navy plate as reims-vgpu.com draws it, the
//! plate's corners rounded as the site's favicon rounds them (a radius of 112 of 512) and
//! transparent outside them. One PNG per OS is in the library, decoded by the OS's window
//! library:
//! - on macOS, `reims-vgpu-macos-512.png`: 512 pixels square, the plate 412 pixels across and
//!   centred, where Apple's icon grid puts an app icon's (824 of 1024), so it is the size of the
//!   Dock's other icons. The application takes it as its icon image as it launches
//!   (`native/macos/app.rs`), which the Dock and ⌘Tab show, SDL's windows
//!   (`REIMS_VGPU_WINDOW_IMPL=sdl`) included; AppKit decodes it (`image`);
//! - on Linux and Windows, `reims-vgpu-256.png`: 256 pixels square, the plate filling it. Each
//!   SDL window takes it as its icon before it shows (`native/sdl_thread/sdl.rs`); SDL decodes it
//!   (`surface`, SDL's `SDL_LoadPNG_IO`).
//!
//! Both are derived from one source, beside this crate's manifest in `icon/`:
//! `reims-vgpu-icon-512.png`, the site's icon, the plate filling its 512 pixels. A new mark
//! replaces that file, and `python3 -I crates/reims-vgpu-window/icon/derive.py` derives both PNGs
//! again with their record, `icon/derived.sha256`, which
//! `tests::the_icons_are_the_ones_their_record_names` checks (`derive.py --check` derives them
//! again in memory and compares their pixels).

/// The icon's PNG on this OS (the module doc).
#[cfg(target_os = "macos")]
pub(crate) const PNG: &[u8] = include_bytes!("../icon/reims-vgpu-macos-512.png");
/// The icon's PNG on this OS (the module doc).
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub(crate) const PNG: &[u8] = include_bytes!("../icon/reims-vgpu-256.png");

/// The icon's width and height in pixels on this OS (the module doc).
#[cfg(test)]
const SIDE: usize = if cfg!(target_os = "macos") { 512 } else { 256 };

/// The icon, decoded by AppKit; `None` where AppKit cannot decode it.
#[cfg(target_os = "macos")]
pub(crate) fn image() -> Option<objc2::rc::Retained<objc2_app_kit::NSImage>> {
    use objc2::AnyThread;
    use objc2_app_kit::NSImage;
    use reims_vgpu_vulkan::os::msg;

    let data = msg::get("initWithBytes:length:", || {
        objc2_foundation::NSData::with_bytes(PNG)
    });
    msg::get("initWithData:", || {
        NSImage::initWithData(NSImage::alloc(), &data)
    })
}

/// The icon, decoded by SDL, as a surface the caller destroys; `None` where SDL cannot decode it,
/// SDL's error saying why.
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub(crate) fn surface() -> Option<std::ptr::NonNull<sdl3_sys::everything::SDL_Surface>> {
    use sdl3_sys::everything::{SDL_IOFromConstMem, SDL_LoadPNG_IO};

    // SAFETY: the stream reads the static PNG, which outlives it; SDL_LoadPNG_IO takes a null
    // stream (an error) and closes the stream it is given (`closeio`), and makes a surface of its
    // own, which nothing else holds.
    let surface =
        unsafe { SDL_LoadPNG_IO(SDL_IOFromConstMem(PNG.as_ptr().cast(), PNG.len()), true) };
    std::ptr::NonNull::new(surface)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use super::*;

    /// The icon decodes, with the decoder its OS's window library uses, to its size, transparent
    /// at its corner, outside the plate's rounding, and opaque at its centre
    #[test]
    fn the_icon_decodes_at_its_size() {
        let (size, corner, centre) = decoded();
        assert_eq!(size, (SIDE, SIDE));
        assert_eq!(corner, 0, "the corner's alpha");
        assert_eq!(centre, 255, "the centre's alpha");
    }

    /// The source, its derivation and the icons derived from it are the files their record,
    /// `icon/derived.sha256`, names: a source or `derive.py` changed without deriving again, or an
    /// icon changed by hand, fails here (the module doc)
    #[test]
    fn the_icons_are_the_ones_their_record_names() {
        use sha2::{Digest, Sha256};

        // Read at run time, as `features` reads it, so the test is one binary in every worktree.
        let dir = std::env::var_os("CARGO_MANIFEST_DIR")
            .map(std::path::PathBuf::from)
            .expect("CARGO_MANIFEST_DIR: run the tests with cargo or nextest")
            .join("icon");
        let record = std::fs::read_to_string(dir.join("derived.sha256")).unwrap();
        let mut named = Vec::new();
        for line in record.lines() {
            let (hash, file) = line.split_once("  ").expect("a line `<sha256>  <file>`");
            let bytes = std::fs::read(dir.join(file)).unwrap();
            let found: String = Sha256::digest(&bytes)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            assert_eq!(
                found, hash,
                "icon/{file} is not the file icon/derived.sha256 names: run python3 -I \
                 crates/reims-vgpu-window/icon/derive.py"
            );
            named.push(file);
        }
        assert_eq!(
            named,
            [
                "reims-vgpu-icon-512.png",
                "derive.py",
                "reims-vgpu-256.png",
                "reims-vgpu-macos-512.png",
            ]
        );
    }

    /// The decoded icon's size, and the alpha of its top-left pixel and of its centre's.
    #[cfg(target_os = "macos")]
    fn decoded() -> ((usize, usize), u8, u8) {
        use objc2_app_kit::NSBitmapImageRep;

        let image = image().expect("AppKit decodes the icon");
        let reps = image.representations();
        assert_eq!(reps.count(), 1, "the icon's one image");
        let rep = reps.objectAtIndex(0);
        let size = (rep.pixelsWide(), rep.pixelsHigh());
        let size = (
            usize::try_from(size.0).unwrap(),
            usize::try_from(size.1).unwrap(),
        );
        let data = objc2_foundation::NSData::with_bytes(PNG);
        let bitmap = NSBitmapImageRep::imageRepWithData(&data).expect("a bitmap of the icon");
        let alpha = |x: usize, y: usize| {
            let colour = bitmap
                .colorAtX_y(x.try_into().unwrap(), y.try_into().unwrap())
                .expect("a pixel's colour");
            // The component's 8 bits, as the PNG holds them.
            (colour.alphaComponent() * 255.0).round() as u8
        };
        (size, alpha(0, 0), alpha(size.0 / 2, size.1 / 2))
    }

    /// The decoded icon's size, and the alpha of its top-left pixel and of its centre's.
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    fn decoded() -> ((usize, usize), u8, u8) {
        use sdl3_sys::everything::{
            SDL_ConvertSurface, SDL_DestroySurface, SDL_PIXELFORMAT_RGBA32,
        };

        let loaded = surface().expect("SDL decodes the icon");
        // SAFETY: the surface SDL just made; the conversion makes another, read and destroyed
        // here with it.
        unsafe {
            let rgba = SDL_ConvertSurface(loaded.as_ptr(), SDL_PIXELFORMAT_RGBA32);
            SDL_DestroySurface(loaded.as_ptr());
            let s = rgba.as_ref().expect("the icon in RGBA");
            let size = (usize::try_from(s.w).unwrap(), usize::try_from(s.h).unwrap());
            let pitch = usize::try_from(s.pitch).unwrap();
            let pixels = std::slice::from_raw_parts(s.pixels.cast::<u8>(), pitch * size.1);
            let alpha = |x: usize, y: usize| pixels[y * pitch + x * 4 + 3];
            let found = (size, alpha(0, 0), alpha(size.0 / 2, size.1 / 2));
            SDL_DestroySurface(rgba);
            found
        }
    }
}
