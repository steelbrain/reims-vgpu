//! Why the guest found a read-only pages block's pages not unchanging (`RGFX_SURFACE_PAGES_WHY_SHIFT`,
//! the module doc, "Unchanging pages"): a diagnostic, which the host counts by and does nothing
//! else with, the guest seeing nothing of it. The decoder counts each texture made over such a block
//! ([`note_texture`], [`TEXTURES_CODE`]), the first of each pixel format, size and why logged with
//! the bytes and page runs of the texture's range, and each such block of [`LARGE`] bytes or more
//! by its why, with its bytes ([`note_block`]): the host holds a copy of the whole block's length.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU16, Ordering};

use reims_vgpu_graphics::wire::{
    RGFX_PAGES_WHY_NOT_A_FILE, RGFX_PAGES_WHY_OTHER, RGFX_PAGES_WHY_REFUSED,
    RGFX_PAGES_WHY_SHADOWED, RGFX_PAGES_WHY_SPANS_REGIONS, RGFX_PAGES_WHY_UNSAID,
    RGFX_PAGES_WHY_WRITABLE_MAPPING, RGFX_PAGES_WHY_WRITABLE_MAX_PROTECTION,
    RGFX_PAGES_WHY_WRITABLE_VOLUME, RGFX_SURFACE_PAGES_WHY_MASK, RGFX_SURFACE_PAGES_WHY_SHIFT,
    RgfxTextureDescriptor,
};
use reims_vgpu_vulkan::core::sync::Mutex;

/// The why `flags`, a `SURFACE_PAGES`' [`reims_vgpu_graphics::wire::RgfxSurfacePagesCache::flags`],
/// carry: a value below 16.
pub(crate) fn of_flags(flags: u32) -> u8 {
    // At most 15, which the mask's four bits hold.
    ((flags & RGFX_SURFACE_PAGES_WHY_MASK) >> RGFX_SURFACE_PAGES_WHY_SHIFT) as u8
}

/// `why` in words, as the guest's `RGFX_PAGES_WHY_*` values name it.
pub(crate) fn name(why: u8) -> &'static str {
    match u32::from(why) {
        RGFX_PAGES_WHY_UNSAID => "unsaid",
        RGFX_PAGES_WHY_NOT_A_FILE => "not a file",
        RGFX_PAGES_WHY_SPANS_REGIONS => "spans regions",
        RGFX_PAGES_WHY_WRITABLE_MAPPING => "writable mapping",
        RGFX_PAGES_WHY_WRITABLE_MAX_PROTECTION => "writable max protection",
        RGFX_PAGES_WHY_SHADOWED => "shadowed",
        RGFX_PAGES_WHY_WRITABLE_VOLUME => "writable volume",
        RGFX_PAGES_WHY_OTHER => "other",
        RGFX_PAGES_WHY_REFUSED => "refused unchanging",
        _ => "of no name",
    }
}

/// The code of a texture made over a read-only pages block that is not unchanging, counted once
/// each; its block's why is in the line of its kind's first ([`note_texture`]).
pub(crate) const TEXTURES_CODE: &str = "read-only-pages-textures";

/// The bytes from which a read-only pages block that is not unchanging is counted by its why
/// ([`note_block`]).
pub(crate) const LARGE: u64 = 16 << 20;

/// The codes [`note_block`] counts a block of `why` under: how many, and their KiB.
pub(crate) fn large_codes(why: u8) -> (&'static str, &'static str) {
    macro_rules! codes {
        ($why:literal) => {
            (
                concat!("read-only-pages-large-", $why),
                concat!("read-only-pages-large-", $why, "-kib"),
            )
        };
    }
    match u32::from(why) {
        RGFX_PAGES_WHY_UNSAID => codes!("unsaid"),
        RGFX_PAGES_WHY_NOT_A_FILE => codes!("not-a-file"),
        RGFX_PAGES_WHY_SPANS_REGIONS => codes!("spans-regions"),
        RGFX_PAGES_WHY_WRITABLE_MAPPING => codes!("writable-mapping"),
        RGFX_PAGES_WHY_WRITABLE_MAX_PROTECTION => codes!("writable-max-protection"),
        RGFX_PAGES_WHY_SHADOWED => codes!("shadowed"),
        RGFX_PAGES_WHY_WRITABLE_VOLUME => codes!("writable-volume"),
        RGFX_PAGES_WHY_OTHER => codes!("other"),
        RGFX_PAGES_WHY_REFUSED => codes!("refused-unchanging"),
        _ => codes!("of-no-name"),
    }
}

/// The whys, a bit each, whose first large block [`note_block`] logged.
static BLOCKS_LOGGED: AtomicU16 = AtomicU16::new(0);

/// Counts a read-only pages block of `bytes` in `runs` page runs that is not unchanging, `why`
/// not, where it has [`LARGE`] bytes or more ([`large_codes`]), and logs it, the first of each
/// why at the info level, the others at the debug level.
pub(crate) fn note_block(why: u8, bytes: u64, runs: usize) {
    if bytes < LARGE {
        return;
    }
    let (blocks, kib) = large_codes(why);
    reims_vgpu_vulkan::answer::count_measure(blocks);
    // Whole guest pages.
    reims_vgpu_vulkan::answer::count_measure_by(kib, bytes / 1024);
    // A why is below 16 ([`of_flags`]).
    let bit = 1 << (why & 15);
    let level = match BLOCKS_LOGGED.fetch_or(bit, Ordering::Relaxed) & bit {
        0 => log::Level::Info,
        _ => log::Level::Debug,
    };
    log::log!(
        level,
        "a read-only pages block of {} KiB in {runs} page runs not unchanging (why {why}, {}): the \
         host reads it through a copy; those of {} KiB or more are counted as {blocks}, their KiB \
         as {kib}",
        bytes / 1024,
        name(why),
        LARGE / 1024
    );
}

/// The bytes of a texture's range over a read-only pages block that is not unchanging, and the
/// block's ([`super::SurfaceViews::read_only_range`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TextureRange {
    /// The block's why.
    pub(crate) why: u8,
    /// The bytes of the 4 KiB pages the range touches.
    pub(crate) bytes: u64,
    /// The block's page runs the range touches.
    pub(crate) runs: u64,
    /// The block's bytes.
    pub(crate) block_bytes: u64,
    /// The block's page runs.
    pub(crate) block_runs: u64,
}

/// How many pixel formats, sizes and whys of textures [`note_texture`] logs at most.
const TEXTURES_LOGGED_MOST: usize = 64;

/// The pixel formats, sizes and whys of the textures [`note_texture`] logged.
static TEXTURES_LOGGED: Mutex<BTreeSet<(u32, u32, u32, u8)>> = Mutex::new(BTreeSet::new());

/// Counts a texture of `desc` made over `range` of a read-only pages block that is not unchanging
/// ([`TEXTURES_CODE`]); the first of each pixel format, size and why is logged, of at most
/// [`TEXTURES_LOGGED_MOST`].
pub(crate) fn note_texture(desc: &RgfxTextureDescriptor, range: &TextureRange) {
    reims_vgpu_vulkan::answer::count_measure(TEXTURES_CODE);
    let key = (desc.pixel_format, desc.width, desc.height, range.why);
    let first = {
        let mut logged = TEXTURES_LOGGED.lock();
        logged.len() < TEXTURES_LOGGED_MOST && logged.insert(key)
    };
    if first {
        log::info!(
            "a {}x{} texture of pixel format {} over a read-only pages block not unchanging (why \
             {}, {}): {} KiB of its pages in {} page runs, of the block's {} KiB in {} runs; \
             counted as {TEXTURES_CODE}",
            desc.width,
            desc.height,
            desc.pixel_format,
            range.why,
            name(range.why),
            range.bytes.div_ceil(1024),
            range.runs,
            range.block_bytes.div_ceil(1024),
            range.block_runs
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A `SURFACE_PAGES`' flags carry their why in bits 8 to 11, apart from every flag; each of
    /// the guest's values has a name.
    #[test]
    fn the_why_is_the_flags_bits_8_to_11() {
        assert_eq!(of_flags(0), 0);
        assert_eq!(
            of_flags((RGFX_PAGES_WHY_SHADOWED << RGFX_SURFACE_PAGES_WHY_SHIFT) | 0xff),
            5
        );
        assert_eq!(of_flags(u32::MAX), 15);
        for why in 0..=RGFX_PAGES_WHY_REFUSED {
            assert_ne!(name(why as u8), "of no name", "why {why}");
        }
        assert_eq!(name(9), "of no name");
    }

    /// Each why has two codes of its own, its name's words.
    #[test]
    fn each_why_counts_large_blocks_under_codes_of_its_own() {
        let mut codes = BTreeSet::new();
        for why in 0..=9 {
            let (blocks, kib) = large_codes(why);
            let words = name(why).replace(' ', "-");
            assert_eq!(blocks, format!("read-only-pages-large-{words}"));
            assert_eq!(kib, format!("{blocks}-kib"));
            assert!(codes.insert(blocks) && codes.insert(kib), "why {why}");
        }
    }
}
