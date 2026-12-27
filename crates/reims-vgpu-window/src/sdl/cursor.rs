//! The host's cursor over a window's image: the guest's glyph sized as the image shows it, or
//! hidden while the guest hides its own. UI thread only.
//!
//! The glyph's RGBA bytes are straight alpha, as the guest's glyph comes, so a guest's cursor
//! looks as it does on macOS and in QEMU's own displays; on Linux SDL's X11 driver premultiplies
//! them for Xcursor (`X11_CreateXCursorImage`), and on Wayland SDL takes the image at 100% scale
//! with an alternate at the screen's scale (`SDL_AddSurfaceAlternateImage`).
//!
//! **Windows hardware cursor plane.** SDL 3.4.22's `WIN_CreateCursor` routes every custom color
//! cursor through `WIN_CreateAnimatedCursorInternal`, packing it into a 1-frame RIFF `ACON`
//! animated cursor resource (`CreateIconFromResourceEx`, `jifRate = 1` [1/60 s]) which `win32k`
//! marks `CURSORF_ACON` and schedules on the animated cursor path, causing pointer stutter or DWM
//! software fallback alongside MPO / Direct Flip on high-refresh displays. On Windows this module
//! bypasses SDL's cursor creation and builds a true static Win32 `HCURSOR` via `CreateIconIndirect`
//! over a top-down 32×32 or 64×64 32-bit BGRA `BITMAPV5HEADER` DIB section and 1-bit monochrome
//! AND mask, strictly fitting every glyph within the 64×64 WDDM hardware cursor plane. Setting
//! `REIMS_VGPU_NATIVE_CURSOR=0` (or `CreateIconIndirect` failing) falls back cleanly to standard
//! SDL cursors. Each image is resampled by area ([`resample`]).

use sdl3_sys::everything::{
    SDL_AddSurfaceAlternateImage, SDL_CreateColorCursor, SDL_CreateSurface, SDL_Cursor,
    SDL_DestroyCursor, SDL_DestroySurface, SDL_PIXELFORMAT_RGBA32, SDL_Surface,
};

use crate::geometry;
use crate::handle::Glyph;

/// Maximum WDDM hardware cursor sprite plane dimensions on Windows (64×64 pixels).
#[cfg(any(target_os = "windows", test))]
const HW_CURSOR_SIZE: u32 = 64;

/// Minimum native hardware cursor plane dimensions on Windows (32×32 pixels, matching 100% DPI
/// `SM_CXCURSOR`/`SM_CYCURSOR`).
#[cfg(any(target_os = "windows", test))]
const HW_CURSOR_MIN_SIZE: u32 = 32;

/// Whether the Windows native static `HCURSOR` path (`CreateIconIndirect` + `WM_SETCURSOR`
/// bypass) is enabled (`REIMS_VGPU_NATIVE_CURSOR`, default ON; set to `0`/`false`/`off`/`no` to
/// fall back cleanly to SDL cursors).
#[cfg(target_os = "windows")]
pub(crate) fn native_cursor_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        native_cursor_enabled_from(std::env::var("REIMS_VGPU_NATIVE_CURSOR").ok().as_deref())
    })
}

/// Pure parser for `REIMS_VGPU_NATIVE_CURSOR`: defaults to `true`, disabled on
/// `0`/`false`/`off`/`no` (case-insensitive).
#[cfg(any(target_os = "windows", test))]
fn native_cursor_enabled_from(value: Option<&str>) -> bool {
    !value.is_some_and(|v| {
        let v = v.trim();
        v == "0"
            || v.eq_ignore_ascii_case("false")
            || v.eq_ignore_ascii_case("off")
            || v.eq_ignore_ascii_case("no")
    })
}

/// Chooses the square Win32 DIB plane side (`32` or `64`, always `<= HW_CURSOR_SIZE`) for a
/// fitted cursor of `placed` pixels given `GetSystemMetrics(SM_CXCURSOR)` / `SM_CYCURSOR`:
/// - At 100% DPI (`SM_CXCURSOR == 32`) with a glyph fitting in `32×32`, matches `32×32` 1:1.
/// - At 125%/150%/200%/250%+ DPI (`SM_CXCURSOR` = 40/48/64/80) or for larger HiDPI glyphs, uses
///   `64×64` (strictly clamped to the WDDM 64×64 hardware cursor plane).
#[cfg(any(target_os = "windows", test))]
fn hw_plane_side(placed: (u32, u32), sm_cx: i32, sm_cy: i32) -> u32 {
    let fits_32 = placed.0 <= HW_CURSOR_MIN_SIZE && placed.1 <= HW_CURSOR_MIN_SIZE;
    let system_is_32 = sm_cx > 0
        && sm_cy > 0
        && (sm_cx as u32) <= HW_CURSOR_MIN_SIZE
        && (sm_cy as u32) <= HW_CURSOR_MIN_SIZE;
    if fits_32 && system_is_32 {
        HW_CURSOR_MIN_SIZE
    } else {
        HW_CURSOR_SIZE
    }
}

/// A cursor built for the host OS, destroyed with this.
#[cfg(not(target_os = "windows"))]
#[derive(Debug)]
pub(crate) struct Cursor(*mut SDL_Cursor);

#[cfg(not(target_os = "windows"))]
impl Cursor {
    /// SDL's cursor.
    pub(crate) fn raw(&self) -> *mut SDL_Cursor {
        self.0
    }
}

#[cfg(not(target_os = "windows"))]
impl Drop for Cursor {
    fn drop(&mut self) {
        // SAFETY: the cursor is SDL's, made on the UI thread, where this runs; SDL falls back to
        // its default cursor where this one is set.
        unsafe { SDL_DestroyCursor(self.0) };
    }
}

/// A cursor built on Windows: prefers a static native Win32 hardware `HCURSOR` created via
/// `CreateIconIndirect` (destroyed via `DestroyIcon`), falling back transparently to a standard
/// `SDL_Cursor` when `REIMS_VGPU_NATIVE_CURSOR=0` or if `CreateIconIndirect` fails.
#[cfg(target_os = "windows")]
#[derive(Debug)]
pub(crate) enum Cursor {
    /// Static native Win32 hardware `HCURSOR`.
    Native(*mut std::ffi::c_void),
    /// Standard SDL cursor fallback.
    Sdl(*mut SDL_Cursor),
}

#[cfg(target_os = "windows")]
impl Cursor {
    /// The native Win32 `HCURSOR` handle as a non-zero integer for `WM_SETCURSOR`, when built via
    /// the native hardware-plane path.
    pub(crate) fn native_handle(&self) -> Option<usize> {
        match *self {
            Cursor::Native(h) if !h.is_null() => Some(h as usize),
            Cursor::Native(_) | Cursor::Sdl(_) => None,
        }
    }

    /// The SDL cursor pointer when built via the SDL fallback path.
    pub(crate) fn sdl_raw(&self) -> Option<*mut SDL_Cursor> {
        match *self {
            Cursor::Sdl(c) if !c.is_null() => Some(c),
            Cursor::Sdl(_) | Cursor::Native(_) => None,
        }
    }
}

#[cfg(target_os = "windows")]
impl Drop for Cursor {
    fn drop(&mut self) {
        match *self {
            Cursor::Native(h) => {
                if !h.is_null() {
                    // SAFETY: `h` was created by `CreateIconIndirect` and retired after the window
                    // switched away from it.
                    unsafe {
                        windows_sys::Win32::UI::WindowsAndMessaging::DestroyIcon(h);
                    }
                }
            }
            Cursor::Sdl(c) => {
                if !c.is_null() {
                    // SAFETY: `c` was created by `SDL_CreateColorCursor` on this UI thread.
                    unsafe { SDL_DestroyCursor(c) };
                }
            }
        }
    }
}

/// The cursor built from a glyph, and what it was built from.
#[derive(Debug)]
struct Built {
    /// The glyph.
    glyph: Glyph,
    /// Points per guest pixel.
    points_per_pixel: f64,
    /// The screen's pixels per point.
    density: f64,
    /// The cursor.
    cursor: Cursor,
}

/// The cursor built for one window, built again when the glyph or a scale changes.
#[derive(Debug, Default)]
pub(crate) struct CursorCache {
    /// The last cursor built from the guest's glyph.
    built: Option<Built>,
    /// Previous cursor held alive until the caller finishes switching the OS over to the new one
    /// ([`Self::drop_retired`]), guaranteeing zero dangling `HCURSOR` handles in `WM_SETCURSOR`.
    retired: Option<Cursor>,
}

impl CursorCache {
    /// The guest's `glyph` as a cursor drawn at `points_per_pixel` points per guest pixel, on a
    /// screen of `density` pixels per point; `None` (the host's arrow) before the guest has set
    /// a glyph, for one with no pixels, or where the OS makes none. An unchanged request answers
    /// the cursor it answered before. Any replaced cursor is staged in `retired` until
    /// [`Self::drop_retired`] is called.
    pub(crate) fn cursor(
        &mut self,
        glyph: Option<&Glyph>,
        points_per_pixel: f64,
        density: f64,
    ) -> Option<&Cursor> {
        let glyph = glyph?;
        let same = self.built.as_ref().is_some_and(|b| {
            b.points_per_pixel.to_bits() == points_per_pixel.to_bits()
                && b.density.to_bits() == density.to_bits()
                && b.glyph == *glyph
        });
        if !same {
            let next = build(glyph, points_per_pixel, density).map(|cursor| Built {
                glyph: glyph.clone(),
                points_per_pixel,
                density,
                cursor,
            });
            if let Some(old) = std::mem::replace(&mut self.built, next) {
                self.retired = Some(old.cursor);
            }
        }
        self.built.as_ref().map(|b| &b.cursor)
    }

    /// Destroys any previous cursor that was replaced by [`Self::cursor`], after the caller has
    /// installed the replacement handle on the window.
    pub(crate) fn drop_retired(&mut self) {
        self.retired = None;
    }
}

/// `glyph` as an SDL colour cursor drawn at `points_per_pixel` points per glyph pixel on a screen
/// of `density` (the module doc), or `None`.
fn build_sdl(glyph: &Glyph, points_per_pixel: f64, density: f64) -> Option<*mut SDL_Cursor> {
    let size = geometry::cursor_size(
        (glyph.width, glyph.height),
        glyph.hot_spot,
        points_per_pixel,
    );
    let (points, pixels) = images(size.size, density);
    let base = surface(glyph, points)?;
    if let Some(pixels) = pixels
        && let Some(alternate) = surface(glyph, pixels)
    {
        // SAFETY: both surfaces are live; SDL takes a reference to the alternate.
        unsafe {
            SDL_AddSurfaceAlternateImage(base, alternate);
            SDL_DestroySurface(alternate);
        }
    }
    let hot = |v: f64, extent: u32| (v.round() as i32).clamp(0, extent.saturating_sub(1) as i32);
    // SAFETY: `base` is a live RGBA surface; SDL copies what it needs into the cursor.
    let cursor = unsafe {
        let cursor = SDL_CreateColorCursor(
            base,
            hot(size.hot_spot.0, points.0),
            hot(size.hot_spot.1, points.1),
        );
        SDL_DestroySurface(base);
        cursor
    };
    (!cursor.is_null()).then_some(cursor)
}

/// `glyph` as a cursor drawn at `points_per_pixel` points per glyph pixel on a screen of
/// `density` (the module doc), or `None`.
#[cfg(not(target_os = "windows"))]
fn build(glyph: &Glyph, points_per_pixel: f64, density: f64) -> Option<Cursor> {
    build_sdl(glyph, points_per_pixel, density).map(Cursor)
}

/// Tight visible bottom-right extent `(width, height)` of `rgba` (`size.0` by `size.1`), keeping
/// at least `(hot.0 + 1, hot.1 + 1)` and `(1, 1)` inside the extent so trimming transparent
/// right/bottom padding never shifts the top-left origin or cuts off the hot spot.
#[cfg(any(target_os = "windows", test))]
fn visible_extent(rgba: &[u8], size: (u32, u32), hot: (u32, u32)) -> (u32, u32) {
    let (w, h) = (size.0 as usize, size.1 as usize);
    let mut max_x = hot.0.min(size.0.saturating_sub(1)) as usize;
    let mut max_y = hot.1.min(size.1.saturating_sub(1)) as usize;
    for y in 0..h {
        let row = y * w * 4;
        for x in 0..w {
            if rgba.get(row + x * 4 + 3).copied().unwrap_or(0) != 0 {
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
        }
    }
    (
        (max_x as u32 + 1).min(size.0).max(1),
        (max_y as u32 + 1).min(size.1).max(1),
    )
}

/// A glyph resampled and fitted strictly inside the 64×64 hardware cursor plane.
#[cfg(any(target_os = "windows", test))]
struct FittedCursor {
    rgba: Vec<u8>,
    size: (u32, u32),
    hot: (u32, u32),
}

/// Fits a resampled cursor `(rgba, size, hot_spot)` strictly inside a `HW_CURSOR_SIZE`×`HW_CURSOR_SIZE`
/// (64×64) hardware cursor plane:
/// - If already `<= 64×64`, returns it unchanged (1:1 pixel fidelity).
/// - If larger only due to transparent right/bottom padding, crops cleanly to the visible extent
///   (`<= 64×64`) keeping 1:1 pixel fidelity and exact hot spot.
/// - If visible pixels genuinely exceed 64 px, aspect-fits down into `<= 64×64` and scales the
///   hot spot proportionally.
#[cfg(any(target_os = "windows", test))]
fn fit_hardware_plane(
    glyph: &Glyph,
    size: (u32, u32),
    hot_spot: (f64, f64),
) -> Option<FittedCursor> {
    let clamp_hot =
        |v: f64, extent: u32| v.round().clamp(0.0, extent.saturating_sub(1) as f64) as u32;
    let pixels = resample(glyph, size)?;
    let hot = (clamp_hot(hot_spot.0, size.0), clamp_hot(hot_spot.1, size.1));
    if size.0 <= HW_CURSOR_SIZE && size.1 <= HW_CURSOR_SIZE {
        return Some(FittedCursor {
            rgba: pixels,
            size,
            hot,
        });
    }
    let vis = visible_extent(&pixels, size, hot);
    if vis.0 <= HW_CURSOR_SIZE && vis.1 <= HW_CURSOR_SIZE {
        let mut cropped = vec![0u8; (vis.0 as usize) * (vis.1 as usize) * 4];
        let src_row = (size.0 as usize) * 4;
        let dst_row = (vis.0 as usize) * 4;
        for y in 0..vis.1 as usize {
            cropped[y * dst_row..(y + 1) * dst_row]
                .copy_from_slice(&pixels[y * src_row..y * src_row + dst_row]);
        }
        return Some(FittedCursor {
            rgba: cropped,
            size: vis,
            hot,
        });
    }
    let scale = f64::from(HW_CURSOR_SIZE) / f64::from(vis.0.max(vis.1));
    let fit_w = ((f64::from(vis.0) * scale).round() as u32).clamp(1, HW_CURSOR_SIZE);
    let fit_h = ((f64::from(vis.1) * scale).round() as u32).clamp(1, HW_CURSOR_SIZE);
    // Resample from the cropped visible image so transparent outer margin doesn't shrink the glyph.
    let mut cropped = vec![0u8; (vis.0 as usize) * (vis.1 as usize) * 4];
    let src_row = (size.0 as usize) * 4;
    let dst_row = (vis.0 as usize) * 4;
    for y in 0..vis.1 as usize {
        cropped[y * dst_row..(y + 1) * dst_row]
            .copy_from_slice(&pixels[y * src_row..y * src_row + dst_row]);
    }
    let cropped_glyph = Glyph {
        width: vis.0,
        height: vis.1,
        hot_spot: (0, 0),
        rgba: cropped,
    };
    let fitted = resample(&cropped_glyph, (fit_w, fit_h))?;
    let fit_hot = (
        clamp_hot(hot_spot.0 * scale, fit_w),
        clamp_hot(hot_spot.1 * scale, fit_h),
    );
    Some(FittedCursor {
        rgba: fitted,
        size: (fit_w, fit_h),
        hot: fit_hot,
    })
}

/// Builds a cursor on Windows: prefers a static native Win32 hardware `HCURSOR` via
/// `CreateIconIndirect` (strictly clamped to `<= 64×64` respecting `GetSystemMetrics` cursor
/// dimensions across 100%/125%/150%/200%+ DPI), falling back cleanly to `SDL_CreateColorCursor`
/// when `REIMS_VGPU_NATIVE_CURSOR=0` or if Win32 cursor creation fails.
#[cfg(target_os = "windows")]
fn build(glyph: &Glyph, points_per_pixel: f64, density: f64) -> Option<Cursor> {
    if native_cursor_enabled() {
        if let Some(native) = build_native(glyph, points_per_pixel) {
            return Some(native);
        }
        static FALLBACK_LOGGED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
        FALLBACK_LOGGED.get_or_init(|| {
            log::info!(
                "window cursor: CreateIconIndirect failed; falling back cleanly to SDL cursor"
            );
        });
    } else {
        static DISABLED_LOGGED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
        DISABLED_LOGGED.get_or_init(|| {
            log::info!("window cursor: REIMS_VGPU_NATIVE_CURSOR=0; using standard SDL cursor path");
        });
    }
    build_sdl(glyph, points_per_pixel, density).map(Cursor::Sdl)
}

/// Builds a true static Win32 hardware `HCURSOR` via `CreateIconIndirect` (32×32 or 64×64 32-bit
/// BGRA top-down `BITMAPV5HEADER` DIB + 1-bit AND mask, `fIcon = FALSE`), completely bypassing
/// SDL3's `ACON` animated cursor wrapper.
#[cfg(target_os = "windows")]
fn build_native(glyph: &Glyph, points_per_pixel: f64) -> Option<Cursor> {
    use std::ptr::null_mut;
    use std::sync::OnceLock;
    use windows_sys::Win32::Foundation::FALSE;
    use windows_sys::Win32::Graphics::Gdi::{
        BI_BITFIELDS, BITMAPV5HEADER, CreateBitmap, CreateDIBSection, DIB_RGB_COLORS, DeleteObject,
        GetDC, ReleaseDC,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        CreateIconIndirect, GetSystemMetrics, ICONINFO, SM_CXCURSOR, SM_CYCURSOR,
    };

    let sized = geometry::cursor_size(
        (glyph.width, glyph.height),
        glyph.hot_spot,
        points_per_pixel,
    );
    let whole = |v: f64| v.round().max(1.0) as u32;
    let target = (whole(sized.size.0), whole(sized.size.1));
    let FittedCursor {
        rgba,
        size: placed,
        hot,
    } = fit_hardware_plane(glyph, target, sized.hot_spot)?;

    // SAFETY: standard Win32 metric queries; return 0 on headless/unavailable sessions.
    let (sm_cx, sm_cy) = unsafe { (GetSystemMetrics(SM_CXCURSOR), GetSystemMetrics(SM_CYCURSOR)) };
    let plane_u32 = hw_plane_side(placed, sm_cx, sm_cy);
    let plane = plane_u32 as usize;
    let side = plane_u32 as i32;
    // SAFETY: BITMAPV5HEADER is plain data; zeroing initializes all fields cleanly.
    let mut header: BITMAPV5HEADER = unsafe { std::mem::zeroed() };
    header.bV5Size = size_of::<BITMAPV5HEADER>() as u32;
    header.bV5Width = side;
    header.bV5Height = -side; // top-down DIB
    header.bV5Planes = 1;
    header.bV5BitCount = 32;
    header.bV5Compression = BI_BITFIELDS;
    header.bV5RedMask = 0x00FF_0000;
    header.bV5GreenMask = 0x0000_FF00;
    header.bV5BlueMask = 0x0000_00FF;
    header.bV5AlphaMask = 0xFF00_0000;

    let mut bits: *mut std::ffi::c_void = null_mut();
    // SAFETY: desktop DC used solely to create a 32-bit DIB section, released immediately.
    let hbm_color = unsafe {
        let hdc = GetDC(null_mut());
        let bmp = CreateDIBSection(
            hdc,
            (&raw const header).cast(),
            DIB_RGB_COLORS,
            &raw mut bits,
            null_mut(),
            0,
        );
        if !hdc.is_null() {
            ReleaseDC(null_mut(), hdc);
        }
        bmp
    };
    if hbm_color.is_null() || bits.is_null() {
        if !hbm_color.is_null() {
            // SAFETY: GDI object created above.
            unsafe { DeleteObject(hbm_color) };
        }
        return None;
    }

    // `plane×plane` 1-bpp monochrome AND mask (4 bytes/row at 32×32, 8 bytes/row at 64×64;
    // both WORD-aligned as required by `CreateBitmap`; 1 = transparent, 0 = opaque).
    let mask_row_bytes = plane / 8;
    let mut mask = vec![0xFFu8; plane * mask_row_bytes];

    // SAFETY: `bits` points to `plane * plane * 4` writable bytes allocated by `CreateDIBSection`.
    unsafe {
        let dst = std::slice::from_raw_parts_mut(bits.cast::<u8>(), plane * plane * 4);
        dst.fill(0);
        let pw = (placed.0 as usize).min(plane);
        let ph = (placed.1 as usize).min(plane);
        for y in 0..ph {
            for x in 0..pw {
                let src_at = (y * (placed.0 as usize) + x) * 4;
                let dst_at = (y * plane + x) * 4;
                let r = rgba[src_at];
                let g = rgba[src_at + 1];
                let b = rgba[src_at + 2];
                let a = rgba[src_at + 3];
                if a != 0 {
                    // Win32 CreateIconIndirect takes straight BGRA in the 32-bit color DIB.
                    dst[dst_at] = b;
                    dst[dst_at + 1] = g;
                    dst[dst_at + 2] = r;
                    dst[dst_at + 3] = a;
                    mask[y * mask_row_bytes + (x >> 3)] &= !(0x80u8 >> (x & 7));
                }
            }
        }
    }

    // SAFETY: `mask` has `plane * mask_row_bytes` bytes matching a `plane×plane` 1-bpp bitmap.
    let hbm_mask = unsafe { CreateBitmap(side, side, 1, 1, mask.as_ptr().cast()) };
    if hbm_mask.is_null() {
        // SAFETY: GDI object created above.
        unsafe { DeleteObject(hbm_color) };
        return None;
    }

    let info = ICONINFO {
        fIcon: FALSE,
        xHotspot: hot.0,
        yHotspot: hot.1,
        hbmMask: hbm_mask,
        hbmColor: hbm_color,
    };
    // SAFETY: `info` references live GDI bitmaps; `CreateIconIndirect` copies their data.
    let hcursor = unsafe { CreateIconIndirect(&raw const info) };
    // SAFETY: both temporary GDI bitmaps are no longer needed after `CreateIconIndirect`.
    unsafe {
        DeleteObject(hbm_color);
        DeleteObject(hbm_mask);
    }
    if hcursor.is_null() {
        return None;
    }

    static LOGGED: OnceLock<()> = OnceLock::new();
    LOGGED.get_or_init(|| {
        log::info!(
            "window cursor: native static Win32 HCURSOR via CreateIconIndirect \
             ({plane_u32}x{plane_u32} hardware plane, SM_CX/CYCURSOR={sm_cx}x{sm_cy}, \
             bypasses SDL3 ACON; first glyph {}x{} -> {}x{}, hot ({},{}))",
            glyph.width,
            glyph.height,
            placed.0,
            placed.1,
            hot.0,
            hot.1
        );
    });
    Some(Cursor::Native(hcursor))
}

/// The pixels of the images SDL takes for a cursor of `size` in SDL's sizes, on a window of
/// `density` pixels a unit of them (the module doc): the image at SDL's sizes, and where the
/// density is above 1 (points, on a screen above 100%) an alternate at the window's pixels; each
/// on whole pixels, at least 1 a side.
fn images(size: (f64, f64), density: f64) -> ((u32, u32), Option<(u32, u32)>) {
    let whole = |v: f64| v.round().max(1.0) as u32;
    let base = (whole(size.0), whole(size.1));
    let alternate = (density.is_finite() && density > 1.0)
        .then(|| (whole(size.0 * density), whole(size.1 * density)));
    (base, alternate)
}

/// An RGBA surface of `size` pixels holding `glyph` resampled to it, or `None` for a glyph with
/// no pixels, or where SDL makes no surface.
fn surface(glyph: &Glyph, size: (u32, u32)) -> Option<*mut SDL_Surface> {
    let pixels = resample(glyph, size)?;
    let (width, height) = (i32::try_from(size.0).ok()?, i32::try_from(size.1).ok()?);
    // SAFETY: a valid size and format.
    let surface = unsafe { SDL_CreateSurface(width, height, SDL_PIXELFORMAT_RGBA32) };
    if surface.is_null() {
        return None;
    }
    // SAFETY: the surface is SDL's new one, `height` rows of at least `width * 4` bytes, `pitch`
    // apart, which nothing else touches.
    unsafe {
        let s = &*surface;
        let pitch = usize::try_from(s.pitch).ok()?;
        let row = usize::try_from(size.0).ok()?.checked_mul(4)?;
        for (y, line) in pixels.chunks_exact(row).enumerate() {
            let at = s.pixels.cast::<u8>().add(y * pitch);
            std::ptr::copy_nonoverlapping(line.as_ptr(), at, row);
        }
    }
    Some(surface)
}

/// `glyph`'s pixels resampled to `size` by area: `size.1` rows of `size.0 * 4` RGBA bytes, each
/// pixel the average of the glyph's pixels under it, by how much of it each covers. A colour
/// counts by its alpha too, as the bytes are straight alpha: a clear pixel's colour is not seen.
/// A pixel the glyph's bytes do not cover is transparent. `None` for a glyph or a size with no
/// pixels.
pub(crate) fn resample(glyph: &Glyph, size: (u32, u32)) -> Option<Vec<u8>> {
    let (gw, gh) = (
        usize::try_from(glyph.width).ok()?,
        usize::try_from(glyph.height).ok()?,
    );
    let (w, h) = (usize::try_from(size.0).ok()?, usize::try_from(size.1).ok()?);
    if gw == 0 || gh == 0 || w == 0 || h == 0 {
        return None;
    }
    let average = |sum: u64, of: u64| u8::try_from((sum + of / 2) / of).unwrap_or(u8::MAX);
    let mut out = vec![0u8; w.checked_mul(h)?.checked_mul(4)?];
    for (y, row) in out.chunks_exact_mut(w * 4).enumerate() {
        for (x, px) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let mut colour = [0u64; 3];
            let mut alpha = 0;
            for (sy, high) in under(y, h, gh) {
                for (sx, wide) in under(x, w, gw) {
                    let at = (sy * gw + sx) * 4;
                    if let Some(&[r, g, b, a]) = glyph.rgba.get(at..at + 4) {
                        let weight = (high * wide) as u64 * u64::from(a);
                        alpha += weight;
                        for (sum, c) in colour.iter_mut().zip([r, g, b]) {
                            *sum += weight * u64::from(c);
                        }
                    }
                }
            }
            if alpha > 0 {
                let [r, g, b] = colour.map(|sum| average(sum, alpha));
                *px = [r, g, b, average(alpha, (gw * gh) as u64)];
            }
        }
    }
    Some(out)
}

/// The pixels of a side of `from` under pixel `at` of the same side drawn in `to` pixels, each
/// with how much of it is under that pixel, in `to`ths: `from` of them in all.
fn under(at: usize, to: usize, from: usize) -> impl Iterator<Item = (usize, usize)> {
    let (start, end) = (at * from, (at + 1) * from);
    (start / to..end.div_ceil(to)).map(move |s| (s, end.min((s + 1) * to) - start.max(s * to)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 2×2 glyph: red, green / blue, clear.
    fn glyph() -> Glyph {
        Glyph {
            width: 2,
            height: 2,
            hot_spot: (0, 0),
            rgba: vec![
                255, 0, 0, 255, 0, 255, 0, 255, //
                0, 0, 255, 255, 0, 0, 0, 0,
            ],
        }
    }

    /// At its own size the glyph is its own pixels; doubled, each pixel is a 2×2 block
    #[test]
    fn a_glyph_at_a_whole_scale_keeps_its_pixels() {
        assert_eq!(resample(&glyph(), (2, 2)), Some(glyph().rgba));
        let doubled = resample(&glyph(), (4, 4)).unwrap();
        let px = |x: usize, y: usize| &doubled[(y * 4 + x) * 4..(y * 4 + x) * 4 + 4];
        assert_eq!(px(0, 0), &[255, 0, 0, 255]);
        assert_eq!(px(1, 1), &[255, 0, 0, 255]);
        assert_eq!(px(2, 0), &[0, 255, 0, 255]);
        assert_eq!(px(0, 3), &[0, 0, 255, 255]);
        assert_eq!(px(3, 3), &[0, 0, 0, 0]);
    }

    /// Between whole scales each pixel is the average of the glyph under it, so no row or column
    /// of the glyph is dropped or drawn wider than the next
    #[test]
    fn a_glyph_between_whole_scales_is_averaged_by_area() {
        let row = |values: &[u8]| Glyph {
            width: u32::try_from(values.len()).unwrap(),
            height: 1,
            hot_spot: (0, 0),
            rgba: values.iter().flat_map(|&v| [v, v, v, 255]).collect(),
        };
        // Three pixels on two: each takes one end and half of the middle.
        let shrunk = resample(&row(&[0, 255, 0]), (2, 1));
        assert_eq!(shrunk, Some(row(&[85, 85]).rgba));
        // Two pixels on three: the middle one takes half of each.
        let stretched = resample(&row(&[0, 255]), (3, 1));
        assert_eq!(stretched, Some(row(&[0, 128, 255]).rgba));
        // Colours count by their alpha: the clear pixel thins the three others' average, and
        // does not darken it.
        assert_eq!(resample(&glyph(), (1, 1)), Some(vec![85, 85, 85, 191]));
        // Each side by its own scale: two columns doubled, and three rows on two.
        let grey = |values: &[u8]| values.iter().flat_map(|&v| [v, v, v, 255]).collect();
        let tall = Glyph {
            width: 2,
            height: 3,
            hot_spot: (0, 0),
            rgba: grey(&[0, 30, 90, 60, 180, 150]),
        };
        let sized = grey(&[30, 30, 40, 40, 150, 150, 120, 120]);
        assert_eq!(resample(&tall, (4, 2)), Some(sized));
    }

    /// SDL takes the guest's cursor at the size the image shows it, on every host: where SDL's
    /// sizes are pixels (Windows and X11, whose windows have a density of 1 at any scale), the
    /// image at the window's pixels alone, which SDL draws as it is (SDL is not told to scale
    /// cursors: `native::sdl_thread::ui`); where they are points (Wayland), the image in
    /// points and one at the screen's pixels, which SDL draws on a screen of that scale
    #[test]
    fn a_cursor_is_handed_sdl_at_the_guest_s_size_in_sdl_s_units() {
        // A 32 × 32 glyph of a guest of `guest` pixels shown on an image `width` wide in SDL's
        // sizes, on a window of `density` pixels a unit of them: the image SDL takes, and the
        // alternate.
        let handed = |width: f64, guest: (u16, u16), density: f64| {
            let image = geometry::Rect {
                width,
                ..geometry::Rect::default()
            };
            let per_pixel = geometry::cursor_points_per_pixel(image, guest);
            let size = geometry::cursor_size((32, 32), (0, 0), per_pixel).size;
            images(size, density)
        };
        // Windows at 150%: a guest of 2880 × 1620 on an image of 2880 pixels, a guest pixel a
        // screen pixel, hands SDL its glyph's 32 pixels, which SDL draws as they are, not at 48.
        assert_eq!(handed(2880.0, (2880, 1620), 1.0), ((32, 32), None));
        // Windows at 125%: a guest 1920 pixels wide on an image of 2400 pixels, 40.
        assert_eq!(handed(2400.0, (1920, 1080), 1.0), ((40, 40), None));
        // X11 the same way: a guest at a screen pixel a pixel, and one at two.
        assert_eq!(handed(2560.0, (2560, 1440), 1.0), ((32, 32), None));
        assert_eq!(handed(2560.0, (1280, 720), 1.0), ((64, 64), None));
        // Wayland at 2: a guest of 2880 × 1800 on an image of 1440 points, 16 points
        // and 32 pixels.
        assert_eq!(
            handed(1440.0, (2880, 1800), 2.0),
            ((16, 16), Some((32, 32)))
        );
        // Wayland at 2.1: 1829 points, 3841 pixels, over a guest 3840 pixels wide.
        assert_eq!(
            handed(1829.0, (3840, 2160), 3841.0 / 1829.0),
            ((15, 15), Some((32, 32)))
        );
        // Wayland at 1: a point a guest pixel.
        assert_eq!(handed(1440.0, (1440, 900), 1.0), ((32, 32), None));
        // No pixels to speak of, or no density known: one pixel a side, and no alternate.
        assert_eq!(images((0.2, f64::NAN), f64::NAN), ((1, 1), None));
    }

    /// A glyph short of its bytes is transparent where they run out; one with no pixels is none
    #[test]
    fn a_short_or_empty_glyph() {
        let mut short = glyph();
        short.rgba.truncate(8);
        let out = resample(&short, (2, 2)).unwrap();
        assert_eq!(&out[8..], &[0; 8]);
        let empty = Glyph::default();
        assert_eq!(resample(&empty, (2, 2)), None);
        assert_eq!(resample(&glyph(), (0, 2)), None);
    }

    /// Oversized glyphs with transparent margins crop 1:1 into 64×64; genuinely oversized glyphs
    /// aspect-fit cleanly inside 64×64 with scaled hot spot, and Windows creates a static HCURSOR.
    #[test]
    fn oversized_glyph_fits_strictly_within_64x64_hardware_plane() {
        // 80×80 glyph whose opaque pixels all lie inside 40×30 -> cropped 1:1 with exact hot spot.
        let mut padded = vec![0u8; 80 * 80 * 4];
        for y in 0..30 {
            for x in 0..40 {
                let at = (y * 80 + x) * 4;
                padded[at..at + 4].copy_from_slice(&[255, 255, 255, 255]);
            }
        }
        let g_padded = Glyph {
            width: 80,
            height: 80,
            hot_spot: (8, 6),
            rgba: padded,
        };
        let fitted = fit_hardware_plane(&g_padded, (80, 80), (8.0, 6.0)).unwrap();
        assert_eq!(fitted.size, (40, 30));
        assert_eq!(fitted.hot, (8, 6));
        assert_eq!(fitted.rgba.len(), 40 * 30 * 4);

        // 128×96 fully opaque glyph -> aspect-fitted to 64×48, hot spot halved.
        let g_big = Glyph {
            width: 128,
            height: 96,
            hot_spot: (32, 16),
            rgba: vec![255u8; 128 * 96 * 4],
        };
        let fitted = fit_hardware_plane(&g_big, (128, 96), (32.0, 16.0)).unwrap();
        assert_eq!(fitted.size, (64, 48));
        assert_eq!(fitted.hot, (16, 8));
        assert_eq!(fitted.rgba.len(), 64 * 48 * 4);

        #[cfg(target_os = "windows")]
        {
            let mut cache = CursorCache::default();
            let first = cache.cursor(Some(&g_padded), 1.0, 1.0);
            assert!(first.is_some());
            assert_ne!(first.and_then(Cursor::native_handle).unwrap_or(0), 0);
            let second = cache.cursor(Some(&g_big), 1.0, 1.0);
            assert!(second.is_some());
            assert!(cache.retired.is_some());
            cache.drop_retired();
            assert!(cache.retired.is_none());
        }
    }

    /// `REIMS_VGPU_NATIVE_CURSOR` kill-switch defaults ON and disables cleanly on
    /// `0`/`false`/`off`/`no` (case-insensitive), and `hw_plane_side` respects multi-DPI
    /// `SM_CXCURSOR`/`SM_CYCURSOR` while clamping strictly to `<= 64×64`.
    #[test]
    fn native_cursor_kill_switch_and_multi_dpi_plane_sizing() {
        assert!(native_cursor_enabled_from(None));
        assert!(native_cursor_enabled_from(Some("1")));
        assert!(native_cursor_enabled_from(Some("true")));
        assert!(native_cursor_enabled_from(Some("on")));
        for off in [
            "0", " 0 ", "false", "FALSE", "False", "off", "OFF", "no", "NO",
        ] {
            assert!(
                !native_cursor_enabled_from(Some(off)),
                "expected {off:?} to disable native Win32 cursor"
            );
        }

        // 100% DPI (SM_CXCURSOR=32): <=32 glyph uses 32×32; larger HiDPI glyph uses 64×64.
        assert_eq!(hw_plane_side((24, 24), 32, 32), 32);
        assert_eq!(hw_plane_side((32, 32), 32, 32), 32);
        assert_eq!(hw_plane_side((48, 48), 32, 32), 64);
        // 125% (40), 150% (48), 200% (64), 250% (80), and headless (0) all clamp strictly to 64.
        assert_eq!(hw_plane_side((40, 40), 40, 40), 64);
        assert_eq!(hw_plane_side((48, 48), 48, 48), 64);
        assert_eq!(hw_plane_side((64, 64), 64, 64), 64);
        assert_eq!(hw_plane_side((64, 64), 80, 80), 64);
        assert_eq!(hw_plane_side((24, 24), 0, 0), 64);
    }
}
