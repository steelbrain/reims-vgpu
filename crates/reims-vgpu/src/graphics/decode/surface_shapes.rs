//! `TEXTURE_FROM_IOSURFACE` over a device cache (`surface_cache::shapes`):
//! the guest's texture is a view, at the guest's resource index and in the guest's format, of
//! its shape's image, which the cache keeps for every texture of that shape over the surface.
//!
//! The usage the guest declares picks the shape's kind (`shapes`, "The shape"): a texture of
//! Metal's Unknown usage (0), `ShaderWrite` or `ShaderAtomic` takes storage, and views the storage
//! shape of its extent, made of the Unknown usage where the cache holds none; any other views the
//! storage shape of its extent where the cache holds one, else its plain shape, made of
//! `ShaderRead | RenderTarget` alone. A texture that takes storage over a video cache's plane
//! whole, declaring `ShaderWrite` and no use the plane's image lacks, views the plane's image
//! instead, where the cache holds no storage shape of its extent (`shapes`, "Plane shapes"; on
//! Unix hosts). A texture over a plain shape in a format neither the shape's nor its sRGB sibling,
//! a view of the plain image that rt refuses as Metal refuses one of a texture with no
//! `PixelFormatView` usage, takes the storage shape of its extent instead, counted
//! ([`shapes::FORMAT_STORAGE`], logged once); one over a plain shape that declares
//! `PixelFormatView` is counted too. So does a texture over a drawn plane shape (on Windows, a
//! video plane over a Direct3D 11 texture, which rt imports viewed in its own format and its sRGB
//! sibling alone) in any other format, counted by its formats ([`shapes::DRAWN_FORMAT_STORAGE`],
//! each pair's first logged): rt is never asked a view of a drawn plane it refuses (`shapes`,
//! "Plane shapes").
//!
//! A texture takes a shape where it is a 2D texture of one level, one slice and one sample in a
//! colour format of texels ([`shapes::texel_bytes`]) lying wholly inside the cache's buffer; any
//! other, and one whose image or view the platform does not make, lies over the buffer itself,
//! counted (`ShapeCounts::unshaped`). A two-plane XR10 texture that takes
//! its surface's alpha bytes ([`xr10_alpha`]) lies over that buffer too: a shape's blits
//! move only colour words. A render into it refreshes shapes over either plane. On the Vulkan
//! platform a blit of the format copies its colour words alone, and a render pass writes its
//! alpha plane as an attachment of its own (read from code at metal2vulkan 1d75f200c1:
//! `blit.rs`'s `buffer_copy`, whose one use of the second plane is the texel pitch, and
//! `pass.rs`'s `planes`).
//!
//! Every surface takes a device cache: no texture lies in place over a
//! surface's pages, but a shape's image that the platform makes in place over them where it may
//! (`shapes`, "In place"), of its kind's usage where the platform takes that there; a later
//! texture of the shape that the image does not take, its usage or its format, moves the shape
//! to an image of its kind's usage ([`widens`]). A `SURFACE_PAGES` that asks whether its block needs one is answered that it
//! does, and one that names its block uncached, or cached where the platform made no cache, is
//! refused ([`UNCACHED_COPIED`]), so the kext gives the surface a copy block. Runs that are not
//! the surface's bytes in whole guest pages, or that the host maps no part of, are refused too.

use reims_vgpu_graphics::wire::{RGFX_STATUS_REFUSED, RgfxTextureFromIOSurface};
use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::resource::{Buffer as _, Texture as _};
use reims_vgpu_vulkan::core::platform::types::{NsRange, PixelFormatInfo};
use reims_vgpu_vulkan::core::platform::values::TextureDesc;
use reims_vgpu_vulkan::core::sync::Mutex;
use reims_vgpu_vulkan::counted;
use reims_vgpu_vulkan::gpu::no_texture::{views_with_usage, views_without_usage};

use super::surface_cache::shapes::{
    self, DRAWN_FORMAT_STORAGE, FORMAT_STORAGE, ShapeCounts, ShapeKey, ShapeUse,
};
use super::surface_cache::{
    self, InPlaceAsk, InPlaceMaker, InPlaceRefusedAhead, STORAGE_PRIVATE, ShapeMaker,
};
use super::{GraphicsDecoder, ObjHandle, TEXTURE_USAGE_WRITES, texture_desc};

/// `MTLTextureType2D`.
const TEXTURE_TYPE_2D: u64 = 2;

/// `MTLTextureUsageShaderAtomic`.
const TEXTURE_USAGE_ATOMIC: u64 = 0x20;

/// `MTLTextureUsagePixelFormatView`.
const TEXTURE_USAGE_PIXEL_FORMAT_VIEW: u64 = 0x10;

/// A plain shape's image's usage: `MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget`
/// (`shapes`, "The shape").
const PLAIN_USAGE: u64 = 0x1 | 0x4;

/// The image of the shape `key` in `pixel_format`: the guest's format and size, Private, at no
/// index of the guest's; a storage shape's of Metal's Unknown usage, which takes every use and a
/// view in any format of the texel's size, a plain shape's `ShaderRead | RenderTarget` alone
/// (`shapes`, "The shape").
pub(super) fn shape_image_desc(pixel_format: u64, key: &ShapeKey) -> TextureDesc {
    TextureDesc {
        texture_type: TEXTURE_TYPE_2D,
        pixel_format,
        width: key.width,
        height: key.height,
        usage: if key.storage { 0 } else { PLAIN_USAGE },
        resource_options: Some(STORAGE_PRIVATE),
        ..TextureDesc::default()
    }
}

/// The counts' code of a texture in format `view` over a drawn plane shape of format `plane`
/// that took the storage shape of its extent ([`DRAWN_FORMAT_STORAGE`]), made once a pair and
/// kept for the process (the counts keep codes as `&'static str`), and whether the pair is met
/// for the first time: its line is logged the first time alone, the rest counted
/// (docs/conventions.md). The pairs are bounded: a shape's format is a colour format of texels
/// (`shapes::texel_bytes`).
fn drawn_format_code(plane: u64, view: u64) -> (&'static str, bool) {
    static CODES: Mutex<Vec<((u64, u64), &'static str)>> = Mutex::new(Vec::new());
    let mut codes = CODES.lock();
    if let Some(&(_, code)) = codes.iter().find(|(pair, _)| *pair == (plane, view)) {
        return (code, false);
    }
    let code = format!("{DRAWN_FORMAT_STORAGE}-{plane}-as-{view}");
    let code: &'static str = Box::leak(code.into_boxed_str());
    codes.push(((plane, view), code));
    (code, true)
}

/// The degradation code of a block refused as uncached, which the kext
/// gives a copy block instead (module doc).
pub(super) const UNCACHED_COPIED: &str = "rt-surface-uncached-copied";

impl<P: Platform> GraphicsDecoder<P> {
    /// Has each shape's image made by `maker` from now on (module doc),
    /// placed where `places` and its first fill is made with its make
    /// (`surface_cache::shapes`, "Placed images"), the shapes' clock the platform's, for their
    /// age rule (`surface_cache::shapes`, "The bound"): set once, at the device's make, before
    /// any surface is named.
    pub(crate) fn set_surface_shapes(&self, maker: ShapeMaker<P>, places: bool) {
        use reims_vgpu_vulkan::core::platform::os::clock::Clock as _;
        let platform = std::sync::Arc::clone(&self.platform);
        let now = std::sync::Arc::new(move || platform.clock().now_mono());
        self.surface_caches.set_shapes(maker, places, now);
    }

    /// Makes each new shape's image in place over its surface's pages where it may, by `maker`,
    /// from now on (`surface_cache::shapes`, "In place"), every import of the pages lying in the
    /// `memory` kind where the platform names it before the import
    /// (`ApiPlatform::pages_memory_kind`): set once, at the device's make, after
    /// [`Self::set_surface_shapes`] and before any surface is named.
    pub(crate) fn set_surface_in_place(
        &self,
        maker: InPlaceMaker<P>,
        memory: Option<&'static str>,
    ) {
        let region = std::sync::Arc::clone(&self.shared.region);
        self.surface_caches.set_in_place(maker, memory, region);
        let shared = std::sync::Arc::downgrade(&self.shared);
        (self.surface_caches).set_written_over(std::sync::Arc::new(move |runs| {
            (shared.upgrade()).is_some_and(|shared| shared.may_be_written(runs))
        }));
    }

    /// Asks `refused` ahead of each import of a surface's pages for an image in place
    /// (`surface_cache::shapes`, "In place"): set once, with [`Self::set_surface_in_place`].
    pub(crate) fn set_surface_refused_ahead(&self, refused: InPlaceRefusedAhead<P>) {
        self.surface_caches.set_refused_ahead(refused);
    }

    /// Whether the guest's driver took `SURFACE_HOLD`, as it starts
    /// (`reims_vgpu_graphics::Host::driver_ready`): where it did not, no shape is made in place
    /// by a make that copies the pages' bytes out and back (`surface_cache::shapes`, "The hold").
    pub(crate) fn set_surface_hold(&self, taken: bool) {
        self.surface_caches.set_hold(taken);
    }

    /// Whether the guest's driver took `SURFACE_HOLD` ([`Self::set_surface_hold`]).
    #[cfg(test)]
    pub(crate) fn surface_hold_taken(&self) -> bool {
        self.surface_caches.hold_taken()
    }

    /// Moves no image of a surface whose block `shown` names, by its region offset, as one a
    /// display holds (`surface_cache::shapes`, "A surface the display holds"): set once, as the
    /// device is made.
    pub(crate) fn set_surface_shown(&self, shown: super::surface_cache::ShownOver) {
        self.surface_caches.set_shown_over(shown);
    }

    /// Wakes the guest's CPU locks waiting on a cached surface's hold word through `wake`, given
    /// the block's region offset, once a make lowers it (`surface_cache::shapes`, "The hold"):
    /// set once, as the device is made.
    pub(crate) fn set_surface_hold_wake(&self, wake: super::surface_cache::HoldWake) {
        self.surface_caches.set_hold_wake(wake);
    }

    /// Runs the shapes' age rule on a timer of its own from now on, the platform's clock its
    /// time (`surface_cache::shapes`, "The bound"), so a guest that uses no surface gives back
    /// the shapes no texture references: set once, at the device's make, after
    /// [`Self::set_surface_shapes`] and before any surface is named.
    pub(crate) fn start_shape_age_timer(&self) {
        let platform = std::sync::Arc::clone(&self.platform);
        self.surface_caches.start_age_timer(platform);
    }

    /// Refuses the block at `block` as uncached (module doc): any device
    /// cache it had goes, as at a release, and so do its named pages, the refusal counted
    /// ([`UNCACHED_COPIED`]). [`RGFX_STATUS_REFUSED`].
    pub(super) fn refuse_uncached(&self, device: &P::Device, block: u64) -> u32 {
        self.uncache_surface(device, block);
        let old = (self.shared.surface_views.lock()).released(block);
        drop(old);
        self.surface_caches
            .count_shapes(|c| c.uncached_refused += 1);
        counted!(
            warn,
            UNCACHED_COPIED,
            "the IOSurface block at {block:#x}: named with no device cache, which every \
             surface takes; refused, the surface takes a copy block \
             ({UNCACHED_COPIED}; the rest are counted)"
        );
        RGFX_STATUS_REFUSED
    }

    /// The texture `m` asks, of the format `info` describes, as a view of its shape's image over
    /// the cache of the block at `block` (module doc), with the shape it holds a reference to.
    /// `None` where the texture takes no shape here, counted where the block has a cache.
    pub(super) fn shaped_surface_texture(
        &self,
        device: &P::Device,
        m: &RgfxTextureFromIOSurface,
        block: Option<u64>,
        info: &PixelFormatInfo,
        has_alpha_plane: bool,
    ) -> Option<(P::Texture, ShapeUse)> {
        let caches = &self.surface_caches;
        let block = block.filter(|&block| caches.has(block))?;
        let unshaped = |count: fn(&mut ShapeCounts)| {
            caches.count_shapes(|c| {
                count(c);
                c.unshaped += 1;
            });
            None
        };
        if has_alpha_plane {
            return unshaped(|_| {});
        }
        let Some(key) = self.surface_shape_key(m, info) else {
            return unshaped(|_| {});
        };
        // A plain texture of an extent the cache promoted takes its storage shape at once
        // (`shapes`, "Promotion").
        let key = match caches.promoted_at_make(block, &key) {
            true => key.as_storage(),
            false => key,
        };
        let d = &m.desc;
        let pixel_format = u64::from(d.pixel_format);
        let image = shape_image_desc(pixel_format, &key);
        // A texture that writes a video cache's plane whole views the plane (`shapes`, "Plane
        // shapes"); any other that takes storage, its storage shape. A new shape is made in place
        // over the pages where it may (`shapes`, "In place").
        let usage = u64::from(d.usage);
        let plane = match key.storage {
            true => caches.writable_plane(device, block, &key, usage),
            false => None,
        };
        let ask = InPlaceAsk {
            usage,
            generation: surface_cache::cpu_generation(&self.shared.region, block),
        };
        let held = plane.or_else(|| caches.shape(device, block, key, (&image, ask)));
        let Some(mut held) = held else {
            return unshaped(|_| {});
        };
        // An in-place image that does not take the texture's usage, or its format, moves to an
        // image of its kind's usage (`shapes`, "In place").
        if let Some(in_place) = caches.in_place_usage(block, &held.0)
            && widens(
                in_place,
                u64::from(d.usage),
                held.1.pixel_format(),
                pixel_format,
            )
        {
            let shape = held.0.clone_ref();
            drop(held);
            let Some(moved) = caches.widen(device, block, &shape, &image) else {
                return unshaped(|_| {});
            };
            held = moved;
        }
        let apart = if held.1.usage() == PLAIN_USAGE {
            !self.views_plain(m, held.1.pixel_format())
        } else {
            caches.drawn_plane(block, &held.0) && !self.views_drawn(m, held.1.pixel_format())
        };
        if apart {
            // A plain image, and a drawn plane's, is viewed in its own format and its sRGB
            // sibling alone: the texture takes the storage shape of its extent, made of the
            // Unknown usage where the cache holds none, which rule 1 keeps current with the
            // other (`shapes`, "The shape" and "Plane shapes").
            drop(held);
            let key = key.as_storage();
            let image = TextureDesc { usage: 0, ..image };
            // A storage shape serves every texture of its extent: the Unknown usage in place too.
            let ask = InPlaceAsk { usage: 0, ..ask };
            let Some(storage) = caches.shape(device, block, key, (&image, ask)) else {
                return unshaped(|_| {});
            };
            held = storage;
        }
        let (reference, image) = held;
        let swizzle = texture_desc(d, m.resource_id).swizzle;
        let one_of = NsRange::new(0, 1);
        // The view is the asking context's own, whichever made the image first.
        let program = self.program_of(m.obj_id);
        let by = program.on(device);
        let view = match swizzle {
            Some(swizzle) => image.new_swizzled_texture_subview_at_index_for(
                by,
                pixel_format,
                TEXTURE_TYPE_2D,
                one_of,
                one_of,
                swizzle,
                m.resource_id,
            ),
            None => image.new_texture_view_at_index_for(by, pixel_format, m.resource_id),
        };
        let Some(view) = view else {
            return unshaped(|c| c.views_refused += 1);
        };
        let shape = ShapeUse {
            block,
            writes: takes_storage(m),
            reference,
        };
        Some((view, shape))
    }

    /// Whether the plain shape of `shape_format` the texture `m` asks lies over takes it as a
    /// view: in `shape_format` or its sRGB sibling, as Metal views a texture with no
    /// `PixelFormatView` usage. One that declares `PixelFormatView` is counted
    /// ([`ShapeCounts::plain_format_views`]), and one in any other format, which takes the storage
    /// shape of its extent instead, is counted too ([`FORMAT_STORAGE`], logged once).
    fn views_plain(&self, m: &RgfxTextureFromIOSurface, shape_format: u64) -> bool {
        let caches = &self.surface_caches;
        if u64::from(m.desc.usage) & TEXTURE_USAGE_PIXEL_FORMAT_VIEW != 0 {
            caches.count_shapes(|c| c.plain_format_views += 1);
        }
        let pixel_format = u64::from(m.desc.pixel_format);
        if views_without_usage(shape_format, pixel_format) {
            return true;
        }
        caches.count_shapes(|c| c.format_storage += 1);
        counted!(
            info,
            FORMAT_STORAGE,
            "the texture {:#x} over plane {} of the IOSurface {}: in format {pixel_format}, \
             neither its plain shape's format {shape_format} nor its sRGB sibling, it takes \
             the storage shape of its extent ({FORMAT_STORAGE}; the rest are counted)",
            m.obj_id,
            m.plane,
            m.iosurface_id
        );
        false
    }

    /// Whether the drawn plane shape of `shape_format` the texture `m` asks lies over takes it as
    /// a view: in `shape_format` or its sRGB sibling, the formats rt's import of the plane's
    /// Direct3D 11 texture is viewed in (`shapes`, "Plane shapes"). One in any other format,
    /// which takes the storage shape of its extent instead, is counted by its formats
    /// ([`DRAWN_FORMAT_STORAGE`], each pair's first logged).
    fn views_drawn(&self, m: &RgfxTextureFromIOSurface, shape_format: u64) -> bool {
        let pixel_format = u64::from(m.desc.pixel_format);
        if views_without_usage(shape_format, pixel_format) {
            return true;
        }
        self.surface_caches
            .count_shapes(|c| c.drawn_format_storage += 1);
        let (code, first) = drawn_format_code(shape_format, pixel_format);
        reims_vgpu_vulkan::answer::count_kind(code);
        if first {
            log::info!(
                kind:% = code;
                "the texture {:#x} over plane {} of the IOSurface {}: in format {pixel_format}, \
                 neither its drawn video plane's format {shape_format} nor its sRGB sibling, the \
                 views rt imports the plane's Direct3D 11 texture with, it takes the storage \
                 shape of its extent, kept current with the plane by copies ({code}; the rest \
                 are counted)",
                m.obj_id, m.plane, m.iosurface_id
            );
        }
        false
    }

    /// The shape the texture `m` asks would take over its surface, of the format `info`
    /// describes (module doc): a 2D texture of one level, one slice and one sample in a colour
    /// format of texels, lying wholly inside its buffer at its place and pitch. `None` for any
    /// other.
    fn surface_shape_key(
        &self,
        m: &RgfxTextureFromIOSurface,
        info: &PixelFormatInfo,
    ) -> Option<ShapeKey> {
        let d = &m.desc;
        let one = |n: u32| n <= 1;
        let plain = u64::from(d.texture_type) == TEXTURE_TYPE_2D
            && one(d.mipmap_level_count)
            && one(d.array_length)
            && one(d.sample_count)
            && one(d.depth);
        let texel_bytes = shapes::texel_bytes(u64::from(d.pixel_format), info).filter(|_| plain)?;
        let key = ShapeKey {
            plane: u64::from(m.plane),
            offset: m.offset,
            bytes_per_row: m.bytes_per_row,
            width: u64::from(d.width),
            height: u64::from(d.height),
            texel_bytes,
            storage: takes_storage(m),
        };
        let length = match self.named(m.buffer_obj_id) {
            Some(ObjHandle::Buffer(buffer)) => buffer.length(),
            _ => 0,
        };
        let row = key.width.saturating_mul(texel_bytes);
        (key.span().end <= length && key.bytes_per_row >= row).then_some(key)
    }
}

/// Whether an image in place over a surface's pages of usage `image_usage` and format
/// `image_format` does not take a texture of usage `usage` in format `format` (`shapes`, "In
/// place"): the image is not of the Unknown usage, which takes every use, and the texture's is,
/// or holds a usage the image's lacks, or the image lacks `PixelFormatView` and the texture's
/// format is neither its own nor its sRGB sibling.
fn widens(image_usage: u64, usage: u64, image_format: u64, format: u64) -> bool {
    if image_usage == 0 {
        return false;
    }
    usage == 0
        || usage & !image_usage != 0
        || (image_usage & TEXTURE_USAGE_PIXEL_FORMAT_VIEW == 0
            && !views_without_usage(image_format, format))
}

/// Whether Metal views an image of format `image_format` made with `image_usage` as a texture in
/// format `format`, as a move in place makes each texture over a shape a view of its image in
/// place (`shapes`, "In place"): in the image's own format or its sRGB sibling whatever the
/// usage, and in another colour format of its texel's size where the usage is Unknown (0) or
/// holds `PixelFormatView`.
pub(super) fn takes_view(image_format: u64, image_usage: u64, format: u64) -> bool {
    let flagged = image_usage == 0 || image_usage & TEXTURE_USAGE_PIXEL_FORMAT_VIEW != 0;
    views_without_usage(image_format, format) || (flagged && views_with_usage(image_format, format))
}

/// The usage of the image in place of format `image_format` that a move makes for a shape whose
/// textures declared `usage` together and took `formats`, so that Metal views it as each of them,
/// as the move makes each texture a view of it (`shapes`, "In place"): `usage` where Metal does
/// ([`takes_view`]), else `usage` with `PixelFormatView` where Metal then does, a texture in
/// another colour format of the texel's size among them; `None` where Metal views no image of
/// that format so. Metal makes each texture over an IOSurface over its bytes in the format the
/// texture names, whatever its usage, and the views of one image in place stand for them.
pub(super) fn move_usage(image_format: u64, usage: u64, formats: &[u64]) -> Option<u64> {
    let takes = |usage: u64| (formats.iter()).all(|&f| takes_view(image_format, usage, f));
    if takes(usage) {
        return Some(usage);
    }
    let flagged = usage | TEXTURE_USAGE_PIXEL_FORMAT_VIEW;
    takes(flagged).then_some(flagged)
}

/// The bytes of plane 1 that a read or a render of a surface's `RGB10A8_2P_XR10` reaches.
/// Over plane 0 the platform makes both planes over the buffer, an alpha byte a texel
/// in the second. It takes 0x8 alone as ShaderRead. Storage textures, including those
/// of Unknown usage, keep their shapes as the runtime refuses them over the buffer.
pub(super) fn xr10_alpha(
    m: &RgfxTextureFromIOSurface,
    plane: &super::SurfacePlane,
) -> Option<std::ops::Range<u64>> {
    let usage = u64::from(m.desc.usage);
    if m.desc.pixel_format != 550
        || plane.plane != 0
        || takes_storage(m)
        || (usage != 8 && usage & PLAIN_USAGE == 0)
    {
        return None;
    }
    let facts = plane.facts?;
    let width = u64::from(m.desc.width);
    let pitch = facts.chroma_bytes_per_row;
    if facts.plane_count < 2 || width == 0 || pitch < width {
        return None;
    }
    let last = u64::from(m.desc.height.checked_sub(1)?);
    let start = facts.chroma_offset;
    let last_row = start.checked_add(pitch.checked_mul(last)?)?;
    Some(start..last_row.checked_add(width)?)
}

/// The two-plane `RGB10A8_2P_XR10` textures over plane 0 of a surface that were made
/// over its device cache's buffer itself with their alpha bytes ([`xr10_alpha`]), where a shape
/// would keep only the colour words (the module doc). Counted at each make; no degradation, a
/// record of how often a boot takes the path.
pub(super) const XR10_BOTH_PLANES: &str = "rt-surface-xr10-both-planes";

/// The views in their texture's own format that the platform made of a texture
/// [`XR10_BOTH_PLANES`] counts, or of a view of one. Counted at each make; no degradation, a
/// record. A view the platform refuses is not counted here, but under its refusal's code.
pub(super) const XR10_BOTH_PLANES_VIEWS: &str = "rt-surface-xr10-both-planes-views";

/// Whether the texture `m` asks takes storage (`shapes`, "The shape"), and so may be written
/// where it is bound: its usage is Unknown or holds `ShaderWrite` or `ShaderAtomic`.
fn takes_storage(m: &RgfxTextureFromIOSurface) -> bool {
    let usage = u64::from(m.desc.usage);
    usage == 0 || usage & (TEXTURE_USAGE_WRITES | TEXTURE_USAGE_ATOMIC) != 0
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    use reims_vgpu_graphics::wire::RGFX_STATUS_OK;
    use reims_vgpu_vulkan::core::testkit::FakePlatform;
    use reims_vgpu_vulkan::core::testkit::calllog::{Arg, Call};

    use reims_vgpu_graphics::ops::{RGFX_SURFACE_USE_WRITES, RgfxOpSurfaceUse};
    use reims_vgpu_vulkan::core::platform::Handle as _;
    use reims_vgpu_vulkan::core::platform::command::{CommandBuffer as _, CommandQueue as _};
    use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
    use reims_vgpu_vulkan::core::testkit::objects::{CompleteOn, World};

    #[cfg(unix)]
    use reims_vgpu_vulkan::core::platform::types::ClearColor;
    use reims_vgpu_vulkan::core::platform::types::MtlSize;
    #[cfg(unix)]
    use reims_vgpu_vulkan::core::platform::values::PagesPlane;
    use reims_vgpu_vulkan::core::sync::Mutex;

    use super::super::no_raise;
    use super::super::surface_cache::RELEASE_PACE_THREAD;
    use super::super::surface_cache::tests::{
        NO_REACH, blit_with, blits_with, buffer_bytes, cache_generation, cache_id, complete_one,
        complete_round, complete_staged, copies, counted, download, download_answered,
        encoder_message, encoder_with, eventually, fail_one, fail_staged, failed, idle_pieces,
        lock_while_read, pages_id, queues, ram_at, ram_bytes, reading, release, surface_texture,
        surface_texture_as, surface_textures, surfaces_message, use_flagged, use_surfaces, ways,
        write_buffer,
    };
    use super::super::surface_pages::tests::{BLOCK, HOLD_AT, Rig, rig};
    #[cfg(unix)]
    use super::super::video::{CacheImports, VideoAccess};
    use super::*;
    use crate::platform::ApiPlatform as _;
    use crate::platform::InPlaceRefused;
    use reims_vgpu_vulkan::core::testkit::Step;
    use reims_vgpu_vulkan::core::testkit::impls::resource::{RETARGET, TEXTURE_SLOT_WRITES};
    use reims_vgpu_vulkan::rt_platform::RestoreFence;

    /// A shape's image (`ApiPlatform::own_texture`).
    const IMAGE: &str = "newTextureWithDescriptor:";
    /// A guest texture as a view of its shape's image, at its resource index.
    const VIEW: &str = "newTextureViewWithPixelFormat:resourceIndex:";
    /// A shape's fill from its cache's buffer ([`shapes::fill`]).
    const FILL: &str = "copyFromBuffer:sourceOffset:sourceBytesPerRow:sourceBytesPerImage:\
                        sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:";

    /// A shape written back into its cache's buffer ([`shapes::write_back`]).
    const TO_BUFFER: &str = "copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:\
                             toBuffer:destinationOffset:destinationBytesPerRow:\
                             destinationBytesPerImage:";

    /// A copy between two textures: a promotion's of the plain image's bytes into the storage
    /// image.
    const TO_TEXTURE: &str = "copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:\
                              toTexture:destinationSlice:destinationLevel:destinationOrigin:";

    /// The (pixel format, usage) of each shape's image the rig's decoder made, in order.
    type Made = Arc<Mutex<Vec<(u64, u64)>>>;

    /// The rig's decoder makes shapes' images, each the platform's own texture, kept in the list
    /// returned, and its caches' buffers are deferred ([`Rig::over_buffers`]).
    fn take_shapes(r: &Rig) -> Made {
        let p = Arc::clone(&r.p);
        let made = Made::default();
        let kept = Arc::clone(&made);
        r.over_buffers(false);
        r.dec.set_surface_shapes(
            Arc::new(
                move |device: &<FakePlatform as Platform>::Device,
                      desc: &TextureDesc,
                      _placed: bool| {
                    kept.lock().push((desc.pixel_format, desc.usage));
                    p.own_texture(device, desc)
                },
            ),
            false,
        );
        made
    }

    /// Whether each image the rig's decoder made was asked placed, in order.
    type Placed = Arc<Mutex<Vec<bool>>>;

    /// [`shaped`]'s rig with a maker that places images ("Placed images"), the fake's own
    /// textures standing in for placed ones, and whether each make asked one placed.
    fn placing() -> (Rig, Placed) {
        let mut r = rig(8);
        let page = r.page;
        let placed = places(&r);
        r.dec.hold_resource_ids(0, 1);
        assert_eq!(
            r.pages_cached(BLOCK, &[(1, 2)], 2 * page, true),
            RGFX_STATUS_OK
        );
        queues(&mut r);
        assert_eq!(r.buffer(10, BLOCK, 2 * page), Ok(()));
        (r, placed)
    }

    /// [`placing`]'s rig over a deferred block of two pages (`surface_cache`'s module doc,
    /// "Deferred blocks"), as a surface the CPU has not locked for writing: no use fills its
    /// cache from its pages, which are not named, so its buffer holds no memory until a copy
    /// goes through it. Buffer 10 is the cache.
    fn placing_deferred() -> (Rig, Placed) {
        use reims_vgpu_graphics::wire::{RGFX_SURFACE_PAGES_CACHED, RGFX_SURFACE_PAGES_DEFERRED};
        let mut r = rig(8);
        let page = r.page;
        r.dec.set_deferred_budget(8 * page);
        let placed = places(&r);
        r.dec.hold_resource_ids(0, 1);
        let flags = RGFX_SURFACE_PAGES_CACHED | RGFX_SURFACE_PAGES_DEFERRED;
        let answer = r.pages_flagged(BLOCK, 0, &[], 2 * page, flags);
        assert_eq!(answer, RGFX_STATUS_OK);
        queues(&mut r);
        assert_eq!(r.buffer(10, BLOCK, 2 * page), Ok(()));
        (r, placed)
    }

    /// [`take_shapes`] with a maker that places images, the fake's own
    /// textures standing in for placed ones: whether each make asked one placed, in order.
    fn places(r: &Rig) -> Placed {
        let p = Arc::clone(&r.p);
        let placed = Placed::default();
        let kept = Arc::clone(&placed);
        r.over_buffers(false);
        r.dec.set_surface_shapes(
            Arc::new(
                move |device: &<FakePlatform as Platform>::Device,
                      desc: &TextureDesc,
                      asked: bool| {
                    kept.lock().push(asked);
                    p.own_texture(device, desc)
                },
            ),
            true,
        );
        placed
    }

    /// [`cached`]'s rig with shapes' images ([`take_shapes`]), its texture resource ids held, with
    /// buffer 10 over the block's two pages.
    fn shaped() -> Rig {
        shaped_made().0
    }

    /// [`shaped`], and the images its decoder makes ([`take_shapes`]).
    fn shaped_made() -> (Rig, Made) {
        let mut r = rig(8);
        let page = r.page;
        let made = take_shapes(&r);
        r.dec.hold_resource_ids(0, 1);
        assert_eq!(
            r.pages_cached(BLOCK, &[(1, 2)], 2 * page, true),
            RGFX_STATUS_OK
        );
        queues(&mut r);
        assert_eq!(r.buffer(10, BLOCK, 2 * page), Ok(()));
        (r, made)
    }

    /// The cache's buffer's memory made, as a copy through it makes it, so its fills go through
    /// it: a fill straight into the shapes goes past a buffer that holds none (`surface_cache`'s
    /// module doc, "Straight fills").
    fn buffer_made(r: &Rig) {
        let caches = r.dec.caches();
        let buffer = caches.buffer(BLOCK).unwrap();
        assert_eq!(
            r.dec.surface_caches.memory_of(None, buffer),
            surface_cache::MemoryOf::Made
        );
    }

    /// Texture `obj_id` over buffer 10, of `format` and `size`.
    fn texture(r: &mut Rig, obj_id: u64, format: u32, size: (u32, u32)) {
        let message = surface_texture(obj_id, 10, format, size);
        assert_eq!(r.dec.decode(&r.device, &message).unwrap(), Ok(()));
    }

    /// Two contexts' textures over one surface are views of one shape's image, which is the host's,
    /// each made for its own context's program
    #[test]
    fn a_shape_s_views_are_each_their_context_s_own() {
        use reims_vgpu_graphics::wire::RGFX_CONTEXT_OBJ_ID_SHIFT;
        use reims_vgpu_vulkan::core::testkit::owners::MadeFor;
        use zerocopy::FromBytes as _;
        let (mut r, made) = shaped_made();
        texture(&mut r, 30, 80, (32, 8));
        let obj = |n: u64| (2 << RGFX_CONTEXT_OBJ_ID_SHIFT) | n;
        r.dec.hold_resource_ids(2, 2);
        let page = r.page;
        assert_eq!(r.buffer(obj(10), BLOCK, 2 * page), Ok(()));
        let mark = r.p.call_log().mark();
        let mut message = surface_texture(obj(30), obj(10), 80, (32, 8));
        (RgfxTextureFromIOSurface::mut_from_bytes(&mut message).unwrap()).resource_id = 130;
        assert_eq!(r.dec.decode(&r.device, &message).unwrap(), Ok(()));
        let views: Vec<_> = (r.p.call_log().since(mark).iter())
            .filter(|c| c.sel == VIEW)
            .map(|c| c.obj)
            .collect();
        let [image] = views[..] else {
            panic!("one view: {views:?}");
        };
        assert_eq!(made.lock().len(), 1, "one image for both");
        assert_eq!(r.p.world().made_for(image), Some(MadeFor::Host));
        assert_ne!(r.dec.program_id(0), r.dec.program_id(2));
        assert_eq!(r.dec.misowned(), []);
    }

    /// A surface's colour words over buffer 10, with the alpha bytes of its second plane
    /// where given. Each plane is 32 by 8 texels at a 128-byte pitch.
    fn xr10(usage: u32, plane: u32, alpha: Option<(u64, u64)>) -> Vec<u8> {
        use super::super::surface_cache::tests::with_facts;
        use reims_vgpu_graphics::wire::{
            RGFX_SURFACE_FACTS_OFFSET, RGFX_YCBCR_MATRIX_NONE, RgfxSurfaceFacts,
        };
        use zerocopy::FromBytes as _;
        let mut message = surface_texture_as(30, 10, 550, (32, 8), (usage, 0));
        let m = RgfxTextureFromIOSurface::mut_from_bytes(&mut message).unwrap();
        m.plane = plane;
        m.offset = u64::from(plane) * 2048;
        if let Some(at) = alpha {
            message = with_facts(message, (32, 8), at);
            let tail = &mut message[RGFX_SURFACE_FACTS_OFFSET as usize..];
            let facts = RgfxSurfaceFacts::mut_from_bytes(tail).unwrap();
            facts.surface_pixel_format = u32::from_be_bytes(*b"b3a8");
            facts.ycbcr_matrix = RGFX_YCBCR_MATRIX_NONE;
        }
        message
    }

    /// The two-plane XR10 texture over plane zero of a surface lies over the buffer itself
    /// where the platform takes both planes. A shape's blits move the colour words alone.
    /// The platform is asked plane 0 with the surface's facts, which give it plane 1, the
    /// alpha bytes, at 2048 with a 128-byte pitch: a texture over plane 0 alone fails it.
    #[test]
    fn an_xr10_surface_takes_both_planes_where_a_shape_would_keep_only_colour() {
        use reims_vgpu_vulkan::core::platform::values::SurfaceFacts;
        let both = Some((2048, 128));
        // Plane 0 at 0, rows 128 apart, of a surface with planes, its alpha plane given.
        let asked = vec![
            Arg::U64(0),
            Arg::U64(0),
            Arg::U64(128),
            Arg::Bool(true),
            Arg::val(&Some(SurfaceFacts {
                pixel_format: u32::from_be_bytes(*b"b3a8"),
                plane_count: 2,
                width: 32,
                height: 8,
                chroma_offset: 2048,
                chroma_bytes_per_row: 128,
                ycbcr_matrix: None,
            })),
        ];
        for (usage, plane, alpha, over) in [
            (1, 0, both, true),
            (4, 0, both, true),
            (5, 0, both, true),
            (8, 0, both, true),
            (0x15, 0, both, true),
            (0x10005, 0, both, true),
            (0, 0, both, false),
            (2, 0, both, false),
            (3, 0, both, false),
            (7, 0, both, false),
            (0x25, 0, both, false),
            (5, 1, both, false),
            (5, 0, None, false),
            (5, 0, Some((2048, 16)), false),
            (5, 0, Some((1 << 30, 128)), false),
            (5, 0, Some((u64::MAX - 1, 128)), false),
            (5, 0, Some((2048, u64::MAX)), false),
        ] {
            let (mut r, made) = shaped_made();
            let mark = r.p.call_log().mark();
            let message = xr10(usage, plane, alpha);
            assert_eq!(r.dec.decode(&r.device, &message).unwrap(), Ok(()));
            let calls = r.p.call_log().since(mark);
            let label = (usage, plane, alpha);
            assert_eq!(made.lock().is_empty(), over, "{label:?}");
            assert_eq!(!surface_textures(&calls).is_empty(), over, "{label:?}");
            if over {
                let asked_of: Vec<_> = (calls.iter())
                    .filter(|c| c.sel == "newTextureWithDescriptor:iosurface:plane:")
                    .map(|c| c.args[1..].to_vec())
                    .collect();
                assert_eq!(asked_of, std::slice::from_ref(&asked), "{label:?}");
            }
        }
    }

    /// A clear of the two-plane texture reaches the colour and alpha shapes at the end of
    /// the encoder, leaving an image in the gap between the two alone. A blit moves only
    /// colour words.
    #[test]
    fn an_xr10_surface_clear_reaches_both_planes_and_a_blit_only_the_first() {
        use super::super::surface_cache::tests::encoder_begin;
        use reims_vgpu_graphics::ops::{
            RGFX_OP_ENCODER_BEGIN_RENDER, RgfxRenderPassColorAttachment, RgfxRenderPassDesc,
        };
        use zerocopy::{FromBytes as _, IntoBytes as _};

        let mut r = shaped();
        let cache = cache_id(&r);
        assert_eq!(
            r.dec
                .decode(&r.device, &xr10(5, 0, Some((2048, 128))))
                .unwrap(),
            Ok(())
        );
        let colour = texture_image(&mut r, 21, 80, (32, 8));
        let mut at = |id, offset, plane| {
            let mut message = surface_texture_as(id, 10, 10, (32, 8), (1, 0));
            let m = RgfxTextureFromIOSurface::mut_from_bytes(&mut message).unwrap();
            m.offset = offset;
            m.plane = plane;
            let mark = r.p.call_log().mark();
            assert_eq!(r.dec.decode(&r.device, &message).unwrap(), Ok(()));
            views(&r.p.call_log().since(mark))[0].0
        };
        let gap = at(22, 1024, 0);
        let alpha = at(23, 2048, 1);
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        complete_staged(&r);

        let pass = RgfxRenderPassDesc {
            color_count: 1,
            ..RgfxRenderPassDesc::default()
        };
        let attachment = RgfxRenderPassColorAttachment {
            texture_obj_id: 30,
            load_action: 2,  // Clear
            store_action: 1, // Store
            clear_color_bits: [0, 0, 0, 0.25f64.to_bits()],
            ..RgfxRenderPassColorAttachment::default()
        };
        let mut body = pass.as_bytes().to_vec();
        body.extend_from_slice(attachment.as_bytes());
        let message = encoder_begin(0x101, true, (RGFX_OP_ENCODER_BEGIN_RENDER, &body), &[]);
        let refreshed = |calls: &[Call]| {
            let mut list: Vec<_> = fills(calls)
                .into_iter()
                .filter(|f| [colour, gap, alpha].contains(&f.2))
                .collect();
            list.sort_unstable();
            list
        };
        let mark = r.p.call_log().mark();
        assert_eq!(r.dec.decode(&r.device, &message).unwrap(), Ok(()));
        assert_eq!(
            refreshed(&r.p.call_log().since(mark)),
            [(cache, 0, colour), (cache, 2048, alpha)]
        );
        complete_staged(&r);

        let mark = r.p.call_log().mark();
        write(&mut r, 0x102, 30, (32, 8));
        assert_eq!(refreshed(&r.p.call_log().since(mark)), [(cache, 0, colour)]);
    }

    /// Each two-plane XR10 texture made over the buffer with its alpha bytes
    /// is counted ([`XR10_BOTH_PLANES`]), usage 0x8 alone among them; one over plane 1, or of
    /// storage usage, which takes its shape, is not.
    #[test]
    fn an_xr10_surface_texture_over_both_planes_is_counted() {
        let both = Some((2048, 128));
        for (usage, plane, counted) in [(5, 0, 1), (8, 0, 1), (5, 1, 0), (3, 0, 0)] {
            let mut r = shaped();
            let before = crate::platform::counted(XR10_BOTH_PLANES);
            let message = xr10(usage, plane, both);
            assert_eq!(r.dec.decode(&r.device, &message).unwrap(), Ok(()));
            let now = crate::platform::counted(XR10_BOTH_PLANES);
            assert_eq!(now - before, counted, "{:?}", (usage, plane));
        }
    }

    /// A view in its own format of a two-plane XR10 texture over the buffer, and one of that
    /// view, are counted ([`XR10_BOTH_PLANES_VIEWS`]); a view in its own format of the
    /// texture's shape, where its storage usage took one, is not.
    #[test]
    fn an_xr10_surface_texture_s_own_format_views_are_counted() {
        use reims_vgpu_graphics::wire::{RGFX_CMD_TEXTURE_VIEW, RgfxMsgHeader, RgfxTextureView};
        use zerocopy::IntoBytes as _;
        let view = |obj_id: u64, parent_obj_id: u64, pixel_format: u32| RgfxTextureView {
            header: RgfxMsgHeader::of(RGFX_CMD_TEXTURE_VIEW, size_of::<RgfxTextureView>(), 0),
            obj_id,
            parent_obj_id,
            resource_id: 0x40 + obj_id,
            pixel_format,
            ..RgfxTextureView::default()
        };
        let both = Some((2048, 128));
        for (usage, views, counted) in [
            (5, [(31, 30, 550), (32, 31, 550)], 2),
            (3, [(31, 30, 550), (32, 31, 550)], 0),
        ] {
            let mut r = shaped();
            let message = xr10(usage, 0, both);
            assert_eq!(r.dec.decode(&r.device, &message).unwrap(), Ok(()));
            let before = crate::platform::counted(XR10_BOTH_PLANES_VIEWS);
            for (obj_id, parent, format) in views {
                let message = view(obj_id, parent, format);
                assert_eq!(r.dec.decode(&r.device, message.as_bytes()).unwrap(), Ok(()));
            }
            let now = crate::platform::counted(XR10_BOTH_PLANES_VIEWS);
            assert_eq!(now - before, counted, "usage {usage:#x}");
        }
    }

    /// [`texture`], and the image of its shape, which its view is of.
    fn texture_image(r: &mut Rig, obj_id: u64, format: u32, size: (u32, u32)) -> u64 {
        texture_as_image(r, obj_id, format, size, 1)
    }

    /// [`texture_image`] of a texture that declares `usage`.
    fn texture_as_image(
        r: &mut Rig,
        obj_id: u64,
        format: u32,
        size: (u32, u32),
        usage: u32,
    ) -> u64 {
        let mark = r.p.call_log().mark();
        let message = surface_texture_as(obj_id, 10, format, size, (usage, 0));
        assert_eq!(r.dec.decode(&r.device, &message).unwrap(), Ok(()));
        views(&r.p.call_log().since(mark))[0].0
    }

    /// The buffer over no surface that [`write`]'s blits copy from, as a guest's do: the bundle
    /// names no cache's buffer in a command.
    const SOURCE: u64 = 40;

    /// Command buffer `cb_obj_id` on queue 1, naming [`BLOCK`] written, that writes texture
    /// `obj_id` of `size` by a blit from buffer [`SOURCE`], made first where it is not.
    fn write(r: &mut Rig, cb_obj_id: u64, obj_id: u64, size: (u32, u32)) {
        source(r);
        blit_with(r, cb_obj_id, true, write_op(obj_id, size));
    }

    /// [`write`] by a blit from buffer `from`, which a test names the cache's buffer by.
    fn write_from(r: &mut Rig, cb_obj_id: u64, obj_id: u64, size: (u32, u32), from: u64) {
        blit_with(r, cb_obj_id, true, write_op_from(obj_id, size, from));
    }

    /// Buffer [`SOURCE`], a Shared one of 64 KiB, made where it is not.
    fn source(r: &mut Rig) {
        use reims_vgpu_graphics::wire::{RGFX_CMD_BUFFER_CREATE, RgfxBufferCreate, RgfxMsgHeader};
        use zerocopy::IntoBytes as _;
        if r.dec.object(SOURCE).is_some() {
            return;
        }
        let m = RgfxBufferCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_BUFFER_CREATE, size_of::<RgfxBufferCreate>(), 0),
            obj_id: SOURCE,
            length: 0x1_0000,
            ..RgfxBufferCreate::default()
        };
        assert_eq!(r.dec.decode(&r.device, m.as_bytes()).unwrap(), Ok(()));
    }

    /// A blit op that writes texture `obj_id` of `size` from buffer [`SOURCE`], which the test
    /// makes ([`source`]).
    fn write_op(obj_id: u64, size: (u32, u32)) -> (u16, Vec<u8>) {
        write_op_from(obj_id, size, SOURCE)
    }

    /// [`write_op`] from buffer `from`.
    fn write_op_from(obj_id: u64, size: (u32, u32), from: u64) -> (u16, Vec<u8>) {
        use reims_vgpu_graphics::ops::blit::{
            RGFX_OP_BLIT_COPY_BUFFER_TO_TEXTURE, RgfxBlitOpCopyBufferToTexture,
        };
        use zerocopy::IntoBytes as _;
        let (width, height) = (u64::from(size.0), u64::from(size.1));
        let m = RgfxBlitOpCopyBufferToTexture {
            source_buffer_obj_id: from,
            destination_texture_obj_id: obj_id,
            source_bytes_per_row: width * 4,
            source_bytes_per_image: width * height * 4,
            source_size_width: width,
            source_size_height: height,
            source_size_depth: 1,
            ..RgfxBlitOpCopyBufferToTexture::default()
        };
        (RGFX_OP_BLIT_COPY_BUFFER_TO_TEXTURE, m.as_bytes().to_vec())
    }

    /// The (source image, size) of each copy of a shape's write into its cache's buffer at an
    /// encoder's end in `calls`, and the (image, size) of each shape that took it from there, the
    /// guest's own copies into views left out ([`shapes::copy_overlaps`]).
    #[allow(clippy::type_complexity)] // the two lists the test reads
    fn overlaps(calls: &[Call], images: &[u64]) -> (Vec<(u64, Arg)>, Vec<(u64, Arg)>) {
        let id = |a: &Arg| a.as_obj().map_or(0, |o| o.0);
        let out = (calls.iter())
            .filter(|c| c.sel == TO_BUFFER)
            .map(|c| (id(&c.args[0]), c.args[4].clone()))
            .collect();
        let into = (calls.iter())
            .filter(|c| c.sel == FILL && images.contains(&id(&c.args[5])))
            .map(|c| (id(&c.args[5]), c.args[4].clone()))
            .collect();
        (out, into)
    }

    /// `width` by `height` texels, as the call log holds a copy's size.
    fn texels(width: u64, height: u64) -> Arg {
        Arg::val(&MtlSize::new(width, height, 1))
    }

    /// The (image, buffer, offset) of each shape written back in `calls`.
    fn written_back(calls: &[Call]) -> Vec<(u64, u64, u64)> {
        let id = |a: &Arg| a.as_obj().map_or(0, |o| o.0);
        (calls.iter())
            .filter(|c| c.sel == TO_BUFFER)
            .map(|c| {
                (
                    id(&c.args[0]),
                    id(&c.args[5]),
                    c.args[6].as_u64().unwrap_or(0),
                )
            })
            .collect()
    }

    /// Where the first call to `sel` is in `calls`.
    fn first(calls: &[Call], sel: &str) -> usize {
        calls.iter().position(|c| c.sel == sel).unwrap()
    }

    /// The guest destroys object `obj_id`.
    fn destroy(r: &mut Rig, obj_id: u64) {
        use reims_vgpu_graphics::wire::{
            RGFX_CMD_OBJECT_DESTROY, RgfxMsgHeader, RgfxObjectDestroy,
        };
        use zerocopy::IntoBytes as _;
        let destroy = RgfxObjectDestroy {
            header: RgfxMsgHeader::of(RGFX_CMD_OBJECT_DESTROY, size_of::<RgfxObjectDestroy>(), 0),
            obj_id,
        };
        assert_eq!(r.dec.decode(&r.device, destroy.as_bytes()).unwrap(), Ok(()));
    }

    /// The (image, pixel format, resource index) of each view in `calls`.
    fn views(calls: &[Call]) -> Vec<(u64, u64, u64)> {
        (calls.iter())
            .filter(|c| c.sel == VIEW)
            .map(|c| {
                let at = |i: usize| c.args[i].as_u64().unwrap_or(u64::MAX);
                (c.obj.0, at(0), at(1))
            })
            .collect()
    }

    /// The (buffer, offset, image) of each fill of a shape in `calls`.
    fn fills(calls: &[Call]) -> Vec<(u64, u64, u64)> {
        let id = |a: &Arg| a.as_obj().map_or(0, |o| o.0);
        (calls.iter())
            .filter(|c| c.sel == FILL)
            .map(|c| {
                (
                    id(&c.args[0]),
                    c.args[1].as_u64().unwrap_or(0),
                    id(&c.args[5]),
                )
            })
            .collect()
    }

    /// A texture over a cache is a view, at the guest's resource index and
    /// in the guest's format, of its shape's image, and no texture lies over the buffer: a second
    /// texture of the same shape, in its format or the format's sRGB sibling, is another view of
    /// the same image; one of another size has an image of its own, and so has one that takes
    /// storage, which promotes the plain one where the cache is idle
    /// ([`a_texture_that_takes_storage_over_a_plain_shape_of_an_idle_cache_promotes_it`]). Each
    /// holds its shape, and writes it where its usage lets a shader write
    #[test]
    fn a_texture_over_a_cache_is_a_view_of_its_shapes_image() {
        let mut r = shaped();
        let mark = r.p.call_log().mark();
        texture(&mut r, 21, 80, (32, 8));
        texture(&mut r, 22, 80, (32, 8));
        texture(&mut r, 23, 81, (32, 8));
        texture(&mut r, 24, 80, (16, 8));
        let message = surface_texture_as(25, 10, 80, (32, 8), (0x2, 0));
        assert_eq!(r.dec.decode(&r.device, &message).unwrap(), Ok(()));
        let calls = r.p.call_log().since(mark);
        assert!(surface_textures(&calls).is_empty(), "none over the buffer");
        assert_eq!(calls.iter().filter(|c| c.sel == IMAGE).count(), 3);
        let seen = views(&calls);
        let at = |n: u64| (seen[0].0, if n == 23 { 81 } else { 80 }, 0x40 + n);
        assert_eq!(seen.len(), 5);
        assert_eq!(seen[..3], [at(21), at(22), at(23)]);
        assert_ne!(seen[3].0, seen[0].0, "another shape, another image");
        assert_eq!((seen[3].1, seen[3].2), (80, 0x40 + 24));
        let others = [seen[0].0, seen[3].0];
        assert!(!others.contains(&seen[4].0), "storage's own image");
        assert_eq!((seen[4].1, seen[4].2), (80, 0x40 + 25));
        let counts = r.dec.caches().counts().shapes;
        assert_eq!((counts.made, counts.found, counts.unshaped), (3, 2, 0));
        assert_eq!(counts.made_bytes, 2 * 32 * 8 * 4 + 16 * 8 * 4);
        assert_eq!(counts.format_storage, 0);
        let shape = |n: u64| {
            let entry = r.dec.entry(n).unwrap();
            entry.shape.as_ref().map(|s| (s.block, s.writes))
        };
        assert_eq!(shape(21), Some((BLOCK, false)));
        assert_eq!(shape(25), Some((BLOCK, true)), "ShaderWrite writes");
    }

    /// Where the platform places shapes' images, a new shape of a cache no command buffer uses,
    /// filled from its pages once, takes a placed image, filled at its make before its view is
    /// answered, straight from the pages, as the buffer holds no memory, and keeps it; one made
    /// while a command buffer begun and not finished uses the cache takes the platform's own
    /// image, its fill asked of that buffer as before, counted (`rt-shape-unplaced-busy`). A
    /// platform that places none is asked for none
    #[test]
    fn a_placed_shape_is_filled_at_its_make_and_one_of_a_busy_cache_is_the_platforms_own() {
        let (mut r, placed) = placing();
        let pages = pages_id(&r);
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 2, false)]);
        complete_staged(&r);
        let mark = r.p.call_log().mark();
        let image = texture_image(&mut r, 21, 80, (32, 8));
        let calls = r.p.call_log().since(mark);
        assert_eq!(*placed.lock(), [true]);
        assert_eq!(fills(&calls), [(pages, 0, image)], "filled at its make");
        assert!(first(&calls, FILL) < first(&calls, VIEW), "before its view");
        let counts = r.dec.caches().counts().shapes;
        assert_eq!((counts.placed, counts.placed_bytes), (1, 32 * 8 * 4));
        assert_eq!((counts.made, counts.fills_made), (1, 1));
        assert_eq!((counts.unplaced_busy, counts.unplaced_unfilled), (0, 0));
        assert_eq!(texture_image(&mut r, 22, 80, (32, 8)), image, "its shape's");
        assert_eq!(*placed.lock(), [true], "found, not made");

        let queue = r.device.new_command_queue().unwrap();
        let cb = queue.command_buffer().unwrap();
        let (_, uses) = (r.dec.surface_caches)
            .before(&r.device, &cb, &reading(BLOCK, 0), &NO_REACH)
            .unwrap();
        let mark = r.p.call_log().mark();
        let own = texture_image(&mut r, 23, 80, (16, 4));
        let calls = r.p.call_log().since(mark);
        assert_ne!(own, image);
        assert_eq!(*placed.lock(), [true, false], "the platform's own");
        assert!(fills(&calls).is_empty(), "owed, as before");
        let counts = r.dec.caches().counts().shapes;
        assert_eq!((counts.placed, counts.unplaced_busy), (1, 1));
        assert_eq!(counts.made, 2);
        (r.dec.surface_caches)
            .finish(&r.device, 1, &cb, uses.unwrap(), || cb.commit())
            .unwrap();
        complete_staged(&r);

        let (mut r, made) = shaped_made();
        texture(&mut r, 21, 80, (32, 8));
        assert_eq!(made.lock().len(), 1);
        let counts = r.dec.caches().counts().shapes;
        assert_eq!(
            (counts.placed, counts.unplaced_busy),
            (0, 0),
            "asked for none"
        );
    }

    /// Zeros: a new shape of a cache whose buffer holds no memory yet, and no shape a write the
    /// buffer lacks, takes the platform's own image though the platform places images, counted
    /// (`rt-shape-unplaced-zeros`); the first use of the surface takes its fill as made, with no
    /// copy and the buffer's memory left unmade, counted (`rt-shape-zero-taken`), as the platform
    /// cleared its image and the buffer reads zero. A CPU lock, its pages named then, moves none
    /// of the shape's bytes: it holds the buffer's zeros. Once a shape holds a write, a new shape
    /// takes the buffer's bytes, the write copied into them first: placed and filled at its make,
    /// the buffer's memory made for that fill
    #[test]
    fn a_shape_over_a_buffer_with_no_memory_takes_its_zeros_with_no_copy() {
        use reims_vgpu_graphics::wire::{RGFX_SURFACE_PAGES_ATTACH, RGFX_SURFACE_PAGES_CACHED};
        use reims_vgpu_vulkan::core::testkit::impls::resource::MAKE_MEMORY;
        let (mut r, placed) = placing_deferred();
        let page = r.page;
        let cache = cache_id(&r);
        let image = texture_image(&mut r, 21, 80, (32, 8));
        assert_eq!(*placed.lock(), [false], "the platform's own");
        let counts = r.dec.caches().counts().shapes;
        assert_eq!((counts.placed, counts.unplaced_zeros), (0, 1));
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        assert!(fills(&r.p.call_log().since(mark)).is_empty(), "taken");
        assert_eq!(r.p.call_log().count(MAKE_MEMORY), 0, "left unmade");
        let counts = r.dec.caches().counts().shapes;
        assert_eq!(
            (counts.zero_taken, counts.zero_taken_bytes, counts.fills),
            (1, 32 * 8 * 4, 0)
        );

        let flags = RGFX_SURFACE_PAGES_CACHED | RGFX_SURFACE_PAGES_ATTACH;
        let attached = r.pages_flagged(BLOCK, 7, &[(1, 2)], 2 * page, flags);
        assert_eq!(attached, RGFX_STATUS_OK);
        let mark = r.p.call_log().mark();
        let downloaded = download(&r, BLOCK);
        complete_staged(&r);
        let calls = r.p.call_log().since(mark);
        assert!(downloaded.load(Ordering::SeqCst));
        assert!(written_back(&calls).is_empty(), "nothing written");
        assert!(fills(&calls).is_empty());

        write(&mut r, 0x101, 21, (32, 8));
        complete_staged(&r);
        let mark = r.p.call_log().mark();
        let new = texture_image(&mut r, 22, 80, (16, 4));
        assert_eq!(*placed.lock(), [false, true]);
        assert_eq!(fills(&r.p.call_log().since(mark)), [(cache, 0, new)]);
        assert_eq!(r.p.call_log().count(MAKE_MEMORY), 1, "its fill's");
        let counts = r.dec.caches().counts().shapes;
        assert_eq!(
            (counts.zero_taken, counts.unplaced_zeros, counts.placed),
            (1, 1, 1)
        );
        assert_ne!(new, image);
    }

    /// Zeros are looked at as a shape's fill is made, not at its make: where the cache's buffer
    /// takes its memory between the two (a copy through it made with the caches' lock let go of),
    /// the shape is filled from the buffer, with what that copy wrote, and nothing is taken
    #[test]
    fn a_shapes_zeros_are_looked_at_as_its_fill_is_made() {
        let (mut r, placed) = placing_deferred();
        let cache = cache_id(&r);
        let image = texture_image(&mut r, 21, 80, (32, 8));
        assert_eq!(*placed.lock(), [false], "zeros at its make");
        buffer_made(&r);
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        assert_eq!(fills(&r.p.call_log().since(mark)), [(cache, 0, image)]);
        let counts = r.dec.caches().counts().shapes;
        assert_eq!((counts.zero_taken, counts.fills), (0, 1));
    }

    /// A shape holding a write the buffer lacks keeps a new shape from zeros: a shape whose
    /// zeros were taken and that a shader then wrote is dirty, so a new shape of the cache, whose
    /// buffer holds no memory still, is placed and filled at its make, the dirty shape written
    /// back into the buffer first, the buffer's memory made before that copy
    #[test]
    fn a_new_shape_over_a_dirty_one_is_filled_though_the_buffer_held_no_memory() {
        use reims_vgpu_vulkan::core::testkit::impls::resource::MAKE_MEMORY;
        let (mut r, placed) = placing_deferred();
        let cache = cache_id(&r);
        compute_pipeline(&mut r, 31);
        let written = writable_image(&mut r, 25);
        computes(&mut r, 0x100, &[bind_pipeline(31), bind_texture(25, 0)]);
        complete_staged(&r);
        assert_eq!(r.p.call_log().count(MAKE_MEMORY), 0, "zeros taken");
        assert_eq!(r.dec.caches().counts().shapes.zero_taken, 1);

        let mark = r.p.call_log().mark();
        let new = texture_image(&mut r, 22, 80, (16, 4));
        let calls = r.p.call_log().since(mark);
        assert_eq!(*placed.lock(), [false, true]);
        assert_eq!(written_back(&calls), [(written, cache, 0)]);
        assert_eq!(fills(&calls), [(cache, 0, new)]);
        let back = first(&calls, TO_BUFFER);
        assert!(first(&calls, MAKE_MEMORY) < back, "made before");
        assert!(back < first(&calls, FILL), "written back first");
        let counts = r.dec.caches().counts().shapes;
        assert_eq!(
            (counts.zero_taken, counts.unplaced_zeros, counts.placed),
            (1, 1, 1)
        );
    }

    /// The usage a texture declares picks its shape's kind: one that declares Metal's Unknown
    /// usage (0), `ShaderWrite` or `ShaderAtomic` takes storage, its image made of the Unknown
    /// usage, and writes its shape where it is bound; any other takes a plain shape, its image
    /// made of `ShaderRead | RenderTarget` alone, and leaves it clean; each storage shape made
    /// over the plane while it holds the plain one is counted, whatever its extent. Over a plain
    /// shape a texture in the shape's format's sRGB sibling is a view of it, and one that declares
    /// `PixelFormatView` is counted; one in another format, a view of the plain image rt refuses,
    /// takes the storage shape of its extent, made of the Unknown usage beside the plain one,
    /// counted, and a later texture of the extent views that storage shape
    #[test]
    fn a_textures_declared_usage_picks_its_shapes_kind() {
        let (mut r, made) = shaped_made();
        let plain = texture_as_image(&mut r, 21, 80, (32, 8), 0x5);
        let mut storage = Vec::new();
        for (obj_id, usage, width) in [(22, 0x2, 16), (23, 0x20, 8), (24, 0, 24)] {
            storage.push(texture_as_image(&mut r, obj_id, 80, (width, 8), usage));
        }
        assert!(!storage.contains(&plain));
        assert_eq!(*made.lock(), [(80, 0x5), (80, 0), (80, 0), (80, 0)]);
        let writes = |r: &Rig, n: u64| r.dec.entry(n).unwrap().shape.as_ref().map(|s| s.writes);
        let seen = [21, 22, 23, 24].map(|n| writes(&r, n));
        assert_eq!(seen, [Some(false), Some(true), Some(true), Some(true)]);

        let sibling = texture_as_image(&mut r, 25, 81, (32, 8), 0x1);
        let format_view = texture_as_image(&mut r, 26, 80, (32, 8), 0x11);
        assert_eq!([sibling, format_view], [plain; 2]);
        assert_eq!(made.lock().len(), 4);
        let other_format = texture_as_image(&mut r, 27, 70, (32, 8), 0x5);
        assert!(![plain].iter().chain(&storage).any(|&i| i == other_format));
        assert_eq!(made.lock()[4..], [(70, 0)], "a storage shape of its extent");
        assert_eq!(writes(&r, 27), Some(false), "writes as its usage says");
        assert_eq!(texture_as_image(&mut r, 28, 80, (32, 8), 0x5), other_format);
        let counts = r.dec.caches().counts().shapes;
        assert_eq!((counts.made, counts.found), (5, 4));
        assert_eq!(counts.order_case, 4, "beside the plain one");
        let plain_counts = (counts.format_storage, counts.plain_format_views);
        assert_eq!(plain_counts, (1, 1));
        assert_eq!((counts.unshaped, counts.views_refused), (0, 0));
    }

    /// A texture over a plain shape in a format the plain image is not viewed in without
    /// `PixelFormatView` (`RGBA8Unorm` over a `BGRA8Unorm` plain shape), a view rt refuses, is a
    /// view of the storage shape of its extent, and nothing lies over the buffer: made beside the
    /// plain one, which it promotes where the cache is idle (`shapes`, "Promotion"), so the plain
    /// texture is a view of the storage image too, and a write through it is the other's with no
    /// copy, as a Mac's next encoder reads a write made through another texture over the same
    /// memory. Over the buffer, as before, it would have read the write only once a copy out of
    /// the cache wrote the plain shape back
    #[test]
    fn a_texture_in_a_format_its_plain_shape_is_not_viewed_in_takes_the_storage_shape() {
        let (mut r, made) = shaped_made();
        let mark = r.p.call_log().mark();
        let plain = texture_as_image(&mut r, 21, 80, (32, 8), 0x5);
        let other = texture_as_image(&mut r, 27, 70, (32, 8), 0x1);
        assert_ne!(other, plain);
        assert_eq!(*made.lock(), [(80, 0x5), (70, 0)]);
        let calls = r.p.call_log().since(mark);
        assert!(surface_textures(&calls).is_empty(), "none over the buffer");
        assert_eq!(retargets(&calls), [(handle(&r, 21).0, other, 0x40 + 21)]);
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        complete_staged(&r);

        let mark = r.p.call_log().mark();
        write(&mut r, 0x101, 21, (32, 8));
        let (out, into) = overlaps(&r.p.call_log().since(mark), &[plain, other]);
        assert!(out.is_empty() && into.is_empty(), "{out:?} {into:?}");
        complete_staged(&r);
        let counts = r.dec.caches().counts().shapes;
        assert_eq!((counts.format_storage, counts.order_case), (1, 1));
        assert_eq!((counts.promotions, counts.order_copies), (1, 0));
        assert_eq!((counts.unshaped, counts.views_refused), (0, 0));
    }

    /// A texture over a drawn plane shape (on Windows, a video plane over a Direct3D 11 texture,
    /// which rt imports viewed in its own format and its sRGB sibling alone) in the plane's
    /// format (`R8Unorm`) or its sRGB sibling is a view of the plane's image, a video plane, and
    /// counted as nothing. One in another format (`R8Uint`), a view rt would refuse, is a view of
    /// the storage shape of its extent, made of the Unknown usage beside the plane, counted by
    /// its formats; it is no video plane, and a later texture of the extent views that storage
    /// shape, as one over a plain shape does
    #[test]
    fn a_texture_over_a_drawn_plane_in_another_format_takes_the_storage_shape() {
        use reims_vgpu_vulkan::core::platform::Handle as _;
        let (mut r, made) = shaped_made();
        let info = PixelFormatInfo {
            block_bytes: 1,
            block_width: 1,
            block_height: 1,
            block_depth: 1,
            ..PixelFormatInfo::default()
        };
        (r.p.script()).always("MTLPixelFormatGetInfoForDevice()", Step::value(info));
        let desc = r.p.texture_descriptor(&TextureDesc {
            pixel_format: 10,
            width: 32,
            height: 8,
            usage: 0x1 | 0x4 | 0x10,
            ..TextureDesc::default()
        });
        let plane = (r.device.new_texture(&desc)).expect("the plane's image");
        let plane_id = plane.id().0;
        let key = ShapeKey {
            plane: 0,
            offset: 0,
            bytes_per_row: 128,
            width: 32,
            height: 8,
            texel_bytes: 1,
            storage: false,
        };
        r.dec.surface_caches.add_drawn_plane(BLOCK, key, plane);
        let code = format!("{DRAWN_FORMAT_STORAGE}-10-as-13");
        let was = counted(&code);

        let own = texture_as_image(&mut r, 21, 10, (32, 8), 0x5);
        let sibling = texture_as_image(&mut r, 22, 11, (32, 8), 0x1);
        assert_eq!([own, sibling], [plane_id; 2], "views of the plane");
        assert!(made.lock().is_empty(), "no image of their own");
        assert_eq!(r.dec.caches().counts().shapes.drawn_format_storage, 0);
        assert_eq!(counted(&code), was);

        let other = texture_as_image(&mut r, 23, 13, (32, 8), 0x5);
        assert_ne!(other, plane_id);
        assert_eq!(*made.lock(), [(13, 0)], "a storage shape of its extent");
        assert_eq!(texture_as_image(&mut r, 24, 10, (32, 8), 0x5), other);
        let counts = r.dec.caches().counts().shapes;
        assert_eq!((counts.drawn_format_storage, counts.format_storage), (1, 0));
        assert_eq!((counts.unshaped, counts.views_refused), (0, 0));
        assert_eq!(counted(&code) - was, 1, "counted by its formats");
    }

    /// The (view, image, resource index) of each guest texture the platform made a view of
    /// another image in `calls` (a promotion's retarget, `shapes`' "Promotion").
    fn retargets(calls: &[Call]) -> Vec<(u64, u64, u64)> {
        let id = |a: &Arg| a.as_obj().map_or(0, |o| o.0);
        (calls.iter())
            .filter(|c| c.sel == RETARGET)
            .map(|c| (c.obj.0, id(&c.args[0]), c.args[1].as_u64().unwrap_or(0)))
            .collect()
    }

    /// The (source, destination) image of each copy between two textures in `calls`.
    fn texture_copies(calls: &[Call]) -> Vec<(u64, u64)> {
        let id = |a: &Arg| a.as_obj().map_or(0, |o| o.0);
        (calls.iter())
            .filter(|c| c.sel == TO_TEXTURE)
            .map(|c| (id(&c.args[0]), id(&c.args[5])))
            .collect()
    }

    /// The platform's object of the guest's texture `obj_id`, and its resource index and
    /// `gpuResourceID`: what the guest names it by, in a command and in an argument buffer.
    fn handle(r: &Rig, obj_id: u64) -> (u64, u64, u64) {
        match r.dec.object(obj_id) {
            Some(ObjHandle::Texture(texture)) => (
                texture.id().0,
                texture.resource_index(),
                texture.gpu_resource_id(),
            ),
            _ => panic!("texture {obj_id:#x}"),
        }
    }

    /// A texture that takes storage over a plane with only a plain shape of its extent makes a
    /// storage shape beside it, counted, and where the cache is idle promotes the plain shape at
    /// once (`shapes`, "Promotion"): the plain texture is a view of the storage image from then
    /// on, at its own resource index, its object, index and `gpuResourceID` unchanged, and the
    /// plain shape goes, with no copy where neither holds bytes yet. The plane holds one image: a
    /// write through either texture copies nothing between shapes, and a later texture of the
    /// extent views the storage image, whatever it declares
    #[test]
    fn a_texture_that_takes_storage_over_a_plain_shape_of_an_idle_cache_promotes_it() {
        let (mut r, made) = shaped_made();
        let plain = texture_as_image(&mut r, 21, 80, (32, 8), 0x5);
        let named = handle(&r, 21);
        let mark = r.p.call_log().mark();
        let storage = texture_as_image(&mut r, 25, 80, (32, 8), 0x2);
        let calls = r.p.call_log().since(mark);
        assert_ne!(storage, plain);
        assert_eq!(*made.lock(), [(80, 0x5), (80, 0)]);
        assert_eq!(retargets(&calls), [(named.0, storage, 0x40 + 21)]);
        assert!(texture_copies(&calls).is_empty(), "neither holds bytes yet");
        assert_eq!(handle(&r, 21), named);
        let counts = r.dec.caches().counts().shapes;
        let asked = (counts.order_case, counts.promotions, counts.promotions_owed);
        assert_eq!(asked, (1, 1, 0));
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        complete_staged(&r);

        let mark = r.p.call_log().mark();
        write(&mut r, 0x101, 21, (32, 8));
        write(&mut r, 0x102, 25, (32, 8));
        let (out, into) = overlaps(&r.p.call_log().since(mark), &[plain, storage]);
        assert!(out.is_empty() && into.is_empty(), "{out:?} {into:?}");
        complete_staged(&r);

        assert_eq!(texture_as_image(&mut r, 26, 80, (32, 8), 0x5), storage);
        assert_eq!(texture_as_image(&mut r, 27, 70, (32, 8), 0x1), storage);
        let counts = r.dec.caches().counts().shapes;
        assert_eq!((counts.made, counts.found, counts.order_case), (2, 2, 1));
        assert_eq!((counts.order_copies, counts.overlap_copies), (0, 0));
        assert_eq!(counts.format_storage, 0, "any view of storage");
    }

    /// A promoted plain image stays, its bytes still the caches', while a texture made over it
    /// before the promotion lives, whose view keeps the image's memory (`shapes`' "Promotion"); a
    /// texture of its extent made after views the storage image and keeps nothing of it. The
    /// image goes, the caches' bytes falling by its own, at the first begin that uses the cache
    /// once that texture went, counted
    #[test]
    fn a_promoted_plain_image_is_counted_until_its_last_texture_from_before_goes() {
        use reims_vgpu_vulkan::core::platform::ObjId;
        let (mut r, _) = shaped_made();
        let plain = texture_as_image(&mut r, 21, 80, (32, 8), 0x5);
        let storage = texture_as_image(&mut r, 25, 80, (32, 8), 0x2);
        assert_eq!(r.dec.caches().counts().shapes.promotions, 1);
        assert_eq!(texture_as_image(&mut r, 26, 80, (32, 8), 0x5), storage);
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        let alive = |r: &Rig| r.p.world().find(ObjId(plain)).is_some();
        let held = r.dec.caches().live().cache_bytes;
        assert!(alive(&r), "texture 21's view keeps it");

        destroy(&mut r, 21);
        assert!(alive(&r));
        assert_eq!(r.dec.caches().live().cache_bytes, held, "until a begin");
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        assert!(!alive(&r), "let go of");
        let image = 32 * 8 * 4;
        assert_eq!(r.dec.caches().live().cache_bytes, held - image);
        let counts = r.dec.caches().counts().shapes;
        let gone = (counts.promoted_let_go, counts.promoted_let_go_bytes);
        assert_eq!(gone, (1, image));
    }

    /// A texture that takes storage over a plane whose plain shape of its extent a live texture
    /// references, while a write through the plain texture is in flight, leaves the promotion
    /// owed (condition 1, `shapes`' "Promotion"): the next begin that uses the cache, once the
    /// write has ended, promotes the plain shape before its walk, so the storage image takes the
    /// plain one's bytes, the write among them, by one copy between the two images, with nothing
    /// written back, and the plain texture is a view of it at its own resource index, its object,
    /// index and `gpuResourceID` unchanged. The plane holds one image from then on: a write
    /// through either texture copies nothing between shapes, and a download writes the storage
    /// image back
    #[test]
    fn a_plain_shape_written_in_flight_is_promoted_at_the_next_begin_after_its_write() {
        let (mut r, made) = shaped_made();
        r.dec.surface_caches.set_no_straight_downloads();
        let cache = cache_id(&r);
        let plain = texture_as_image(&mut r, 21, 80, (32, 8), 0x5);
        let named = handle(&r, 21);
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        write(&mut r, 0x101, 21, (32, 8));
        let storage = texture_as_image(&mut r, 25, 80, (32, 8), 0x2);
        assert_ne!(storage, plain);
        assert_eq!(*made.lock(), [(80, 0x5), (80, 0)]);
        let counts = r.dec.caches().counts().shapes;
        assert_eq!((counts.promotions, counts.promotions_owed), (0, 1));
        complete_staged(&r);

        let mark = r.p.call_log().mark();
        write(&mut r, 0x102, 21, (32, 8));
        write(&mut r, 0x103, 25, (32, 8));
        let calls = r.p.call_log().since(mark);
        assert_eq!(retargets(&calls), [(named.0, storage, 0x40 + 21)]);
        assert_eq!(texture_copies(&calls), [(plain, storage)], "the write");
        assert!(
            first(&calls, RETARGET) < first(&calls, FILL),
            "before its walk"
        );
        assert!(written_back(&calls).is_empty());
        let (out, into) = overlaps(&calls, &[plain, storage]);
        assert!(out.is_empty() && into.is_empty(), "{out:?} {into:?}");
        assert_eq!(handle(&r, 21), named);
        let counts = r.dec.caches().counts().shapes;
        assert_eq!((counts.order_copies, counts.overlap_copies), (0, 0));
        let promoted = (
            counts.promotions,
            counts.promotion_bytes,
            counts.promotion_waits,
        );
        assert_eq!(promoted, (1, 32 * 8 * 4, 0));
        complete_staged(&r);

        let mark = r.p.call_log().mark();
        let downloaded = download(&r, BLOCK);
        let calls = r.p.call_log().since(mark);
        assert_eq!(written_back(&calls), [(storage, cache, 0)]);
        complete_staged(&r);
        assert!(downloaded.load(Ordering::SeqCst));
        assert_eq!(texture_as_image(&mut r, 26, 80, (32, 8), 0x5), storage);
    }

    /// The selector of a CPU wait on a shared event's value.
    const WAIT_VALUE: &str = "waitUntilSignaledValue:timeoutMS:";

    /// Runs `walk` while a thread of its own, once one more thread than before waits on the
    /// world's clock, runs `then` on the world: a test's way to act while a begin waits on the
    /// CPU (`surface_cache::promote_at_begin`). A walk that does not wait leaves `then` unrun; one
    /// still waiting 5 s of real time after `then` is ended by the clock moved past
    /// `shapes::PROMOTION_WAIT`, so a wait the test did not expect fails it at its assertions
    /// rather than hanging it. Whether `then` ran.
    fn while_waiting(
        r: &mut Rig,
        then: impl FnOnce(&World) + Send,
        walk: impl FnOnce(&mut Rig),
    ) -> bool {
        let world = Arc::clone(r.p.world());
        let before = world.clock.waiters();
        let done = AtomicBool::new(false);
        let pause = std::time::Duration::from_millis(1);
        std::thread::scope(|scope| {
            let helper = scope.spawn(|| {
                while world.clock.waiters() <= before {
                    if done.load(Ordering::SeqCst) {
                        return false;
                    }
                    std::thread::sleep(pause);
                }
                then(&world);
                for _ in 0..5000 {
                    if done.load(Ordering::SeqCst) {
                        return true;
                    }
                    std::thread::sleep(pause);
                }
                world.clock.advance(shapes::PROMOTION_WAIT * 2);
                true
            });
            walk(r);
            done.store(true, Ordering::SeqCst);
            helper.join().unwrap()
        })
    }

    /// The bounds in milliseconds of the CPU waits on a shared event's value in `calls`.
    fn waits(calls: &[Call]) -> Vec<u64> {
        (calls.iter())
            .filter(|c| c.sel == WAIT_VALUE)
            .map(|c| c.args[1].as_u64().unwrap_or(0))
            .collect()
    }

    /// The rig of [`a_plain_shape_written_in_flight_is_promoted_at_the_next_begin_after_its_write`]
    /// up to the promotion it owes: texture 21 over a plain shape, written by command buffer
    /// 0x101, committed and not ended, when texture 25 takes the storage shape of its extent. The
    /// plain and storage images.
    fn owed_in_flight(r: &mut Rig) -> (u64, u64) {
        let plain = texture_as_image(r, 21, 80, (32, 8), 0x5);
        use_surfaces(r, 1, 0x100, &[(BLOCK, 0, false)]);
        complete_staged(r);
        write(r, 0x101, 21, (32, 8));
        let storage = texture_as_image(r, 25, 80, (32, 8), 0x2);
        let counts = r.dec.caches().counts().shapes;
        assert_eq!((counts.promotions, counts.promotions_owed), (0, 1));
        (plain, storage)
    }

    /// A begin that finds a promotion owed with only a committed user not ended waits for it on
    /// the CPU, at most `shapes::PROMOTION_WAIT`, with the caches' lock let go of (the user's end
    /// takes it), and once the user ends makes the promotion before its walk, counted with its
    /// time (`shapes`' "Promotion")
    #[test]
    fn a_begin_waits_for_an_owed_promotions_committed_user_and_promotes_once_it_ends() {
        let (mut r, _) = shaped_made();
        let (plain, storage) = owed_in_flight(&mut r);
        let named = handle(&r, 21);

        let mark = r.p.call_log().mark();
        let ended = |world: &World| {
            world.complete_all(CompleteOn::Detached);
        };
        let waited = while_waiting(&mut r, ended, |r| write(r, 0x102, 21, (32, 8)));
        let calls = r.p.call_log().since(mark);
        assert!(waited, "a CPU wait");
        assert_eq!(waits(&calls), [8], "one wait, at its bound");
        assert_eq!(retargets(&calls), [(named.0, storage, 0x40 + 21)]);
        assert_eq!(texture_copies(&calls), [(plain, storage)], "the write");
        assert!(
            first(&calls, RETARGET) < first(&calls, FILL),
            "before its walk"
        );
        let (out, into) = overlaps(&calls, &[plain, storage]);
        assert!(out.is_empty() && into.is_empty(), "{out:?} {into:?}");
        assert_eq!(handle(&r, 21), named);
        let counts = r.dec.caches().counts().shapes;
        let waited = (counts.promotion_waits, counts.promotion_waits_over);
        assert_eq!((counts.promotions, waited), (1, (1, 0)));
        assert_eq!((counts.order_copies, counts.overlap_copies), (0, 0));
    }

    /// A cache that is never idle at a begin (condition 3, `shapes`' "Promotion"): the first
    /// begin that finds the promotion owed waits for its user once, at most
    /// `shapes::PROMOTION_WAIT`, counted with its time, and past it encodes as before, rule 1
    /// copying between the two shapes; each later begin, its users still not ended, waits no
    /// more and copies as rule 1 does today; and the first begin that finds the cache idle makes
    /// the promotion, with no wait, counted with the time it was owed
    #[test]
    fn a_cache_never_idle_at_a_begin_waits_once_and_keeps_rule_1_until_it_is() {
        let (mut r, _) = shaped_made();
        let (plain, storage) = owed_in_flight(&mut r);
        let bound = shapes::PROMOTION_WAIT + std::time::Duration::from_millis(1);
        let bound_ns = u64::try_from(bound.as_nanos()).unwrap();

        let mark = r.p.call_log().mark();
        let past = |world: &World| world.clock.advance(bound);
        let waited = while_waiting(&mut r, past, |r| write(r, 0x102, 21, (32, 8)));
        let calls = r.p.call_log().since(mark);
        assert!(waited, "a CPU wait");
        assert_eq!(waits(&calls), [8]);
        assert!(retargets(&calls).is_empty(), "its user not ended");
        let (_, into) = overlaps(&calls, &[plain, storage]);
        assert_eq!(into.last(), Some(&(storage, texels(32, 8))), "rule 1's");
        let counts = r.dec.caches().counts().shapes;
        let waited = (counts.promotion_waits, counts.promotion_waits_over);
        assert_eq!((counts.promotions, waited), (0, (1, 1)));
        assert_eq!(
            (counts.promotion_wait_ns, counts.promotion_wait_most_ns),
            (bound_ns, bound_ns)
        );
        assert_eq!(counts.order_copies, 1);

        for (n, cb) in (0x103..0x106).enumerate() {
            let mark = r.p.call_log().mark();
            let waited = while_waiting(&mut r, |_| {}, |r| write(r, cb, 21, (32, 8)));
            let calls = r.p.call_log().since(mark);
            assert!(!waited && waits(&calls).is_empty(), "no wait again");
            assert!(retargets(&calls).is_empty());
            let (_, into) = overlaps(&calls, &[plain, storage]);
            assert_eq!(into.last(), Some(&(storage, texels(32, 8))), "rule 1's");
            let counts = r.dec.caches().counts().shapes;
            let order = u64::try_from(n).unwrap() + 2;
            assert_eq!((counts.promotion_waits, counts.order_copies), (1, order));
        }

        complete_staged(&r);
        r.p.world().clock.advance(bound);
        let mark = r.p.call_log().mark();
        write(&mut r, 0x106, 21, (32, 8));
        let calls = r.p.call_log().since(mark);
        assert!(waits(&calls).is_empty());
        assert_eq!(retargets(&calls).len(), 1, "made at the idle begin");
        let counts = r.dec.caches().counts().shapes;
        assert_eq!((counts.promotions, counts.promotion_waits), (1, 1));
        assert_eq!(counts.promotion_owed_ns, 2 * bound_ns, "owed from its ask");
        assert_eq!(counts.order_copies, 4, "none past the promotion");
    }

    /// The rig's block held by a display while the flag is set, as `HeldBlocks` tells.
    fn shown_while_set(r: &Rig) -> Arc<AtomicBool> {
        let shown = Arc::new(AtomicBool::new(true));
        let asked = Arc::clone(&shown);
        (r.dec).set_surface_shown(Arc::new(move |block| {
            block == BLOCK && asked.load(Ordering::SeqCst)
        }));
        shown
    }

    /// A promotion of a surface a display holds stays owed, the cache otherwise idle, so no view
    /// is retargeted under a draw of the display's: not at its ask, nor at a begin, which waits
    /// for nothing on the CPU, is counted, and keeps both shapes current by rule 1. The first
    /// begin once the display let go of it makes it (`shapes`, "A surface the display holds")
    #[test]
    fn a_promotion_of_a_surface_the_display_holds_waits_for_a_begin_past_the_hold() {
        let (mut r, _) = shaped_made();
        let plain = texture_as_image(&mut r, 21, 80, (32, 8), 0x5);
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        write(&mut r, 0x101, 21, (32, 8));
        r.p.world().complete_all(CompleteOn::Caller);

        let shown = shown_while_set(&r);
        let mark = r.p.call_log().mark();
        let storage = texture_as_image(&mut r, 25, 80, (32, 8), 0x2);
        assert_ne!(storage, plain);
        for (n, cb) in (0x102..0x105).enumerate() {
            let waited = while_waiting(&mut r, |_| {}, |r| write(r, cb, 21, (32, 8)));
            assert!(!waited, "no CPU wait for a draw");
            r.p.world().complete_all(CompleteOn::Caller);
            let counts = r.dec.caches().counts().shapes;
            let begins = u64::try_from(n).unwrap() + 1;
            assert_eq!((counts.promotions, counts.moves_shown), (0, begins));
        }
        let calls = r.p.call_log().since(mark);
        assert!(retargets(&calls).is_empty(), "no view moved under the hold");
        let (_, into) = overlaps(&calls, &[plain, storage]);
        assert_eq!(into.last(), Some(&(storage, texels(32, 8))), "rule 1's");

        shown.store(false, Ordering::SeqCst);
        let mark = r.p.call_log().mark();
        write(&mut r, 0x105, 21, (32, 8));
        assert_eq!(retargets(&r.p.call_log().since(mark)).len(), 1);
        let counts = r.dec.caches().counts().shapes;
        assert_eq!((counts.promotions, counts.moves_shown), (1, 3));
    }

    /// A present of a surface promoted with a copy still under way waits for the copy, which its
    /// draw would not, and for nothing once it has finished (`shapes`, "A surface the display
    /// holds")
    #[test]
    fn a_present_waits_for_the_copy_of_a_promotion_under_way() {
        let (mut r, _) = shaped_made();
        let plain = texture_as_image(&mut r, 21, 80, (32, 8), 0x5);
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        write(&mut r, 0x101, 21, (32, 8));
        r.p.world().complete_all(CompleteOn::Caller);
        let fill = |r: &Rig| {
            (r.dec.surface_caches.fill_now(&r.device, BLOCK, 0)).expect("no raise of the platform")
        };
        assert!(fill(&r).is_none(), "nothing under way");

        let mark = r.p.call_log().mark();
        let storage = texture_as_image(&mut r, 25, 80, (32, 8), 0x2);
        let calls = r.p.call_log().since(mark);
        assert_eq!(texture_copies(&calls), [(plain, storage)]);
        let wait = fill(&r).expect("the copy's wait");
        assert!(!wait.done());
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(wait.done());
        assert!(fill(&r).is_none(), "the copy has finished");
    }

    /// A copy between two textures: `newTextureViewWithPixelFormat:` of an image, the view a
    /// promotion's copy writes through where the two images' formats differ.
    const PROMOTION_VIEW: &str = "newTextureViewWithPixelFormat:";

    /// The (image, pixel format) of each view a promotion made of a storage image in `calls`.
    fn promotion_views(calls: &[Call]) -> Vec<(u64, u64)> {
        (calls.iter())
            .filter(|c| c.sel == PROMOTION_VIEW)
            .map(|c| (c.obj.0, c.args[0].as_u64().unwrap_or(0)))
            .collect()
    }

    /// A plain shape in one colour format promoted into a storage shape in another of its
    /// texel's size, as boot 85063's `R8Unorm` plain shape into an `R8Uint` storage one,
    /// takes the plain image's bytes, a write among them, by one copy within one pixel format:
    /// into a view of the storage image in the plain image's format, as Metal's copy between two
    /// textures is of one format (metal2vulkan-runtime refuses any other). Nothing is refused, the
    /// plain texture is a view of the storage image, and a write through either texture after
    /// copies nothing between shapes: no order copies. One pair a texel size, and an sRGB sibling
    #[test]
    fn a_promotion_between_two_formats_copies_within_one_through_a_view() {
        // (plain format, storage format, bytes a texel): R8Unorm and R8Uint, RG8Unorm and
        // R16Uint, BGRA8Unorm and R32Uint, BGRA8Unorm_sRGB and BGRA8Unorm, RGBA16Float and
        // RG32Uint, RGBA32Float and RGBA32Uint.
        let pairs = [
            (10, 13, 1),
            (30, 23, 2),
            (80, 53, 4),
            (81, 80, 4),
            (115, 103, 8),
            (125, 123, 16),
        ];
        for (plain_format, storage_format, bytes) in pairs {
            let (mut r, _) = shaped_made();
            let info = PixelFormatInfo {
                block_bytes: bytes,
                block_width: 1,
                block_height: 1,
                block_depth: 1,
                ..PixelFormatInfo::default()
            };
            (r.p.script()).always("MTLPixelFormatGetInfoForDevice()", Step::value(info));
            r.dec.surface_caches.set_no_straight_downloads();
            // As wide as the surface's 128-byte rows hold.
            let size = (32.min(128 / bytes as u32), 8);
            let plain = texture_as_image(&mut r, 21, plain_format, size, 0x5);
            let named = handle(&r, 21);
            use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
            complete_staged(&r);
            write(&mut r, 0x101, 21, size);
            let storage = texture_as_image(&mut r, 25, storage_format, size, 0x2);
            assert_ne!(storage, plain);
            complete_staged(&r);

            let mark = r.p.call_log().mark();
            write(&mut r, 0x102, 21, size);
            write(&mut r, 0x103, 25, size);
            let calls = r.p.call_log().since(mark);
            let pair = (plain_format, storage_format);
            assert_eq!(
                retargets(&calls),
                [(named.0, storage, 0x40 + 21)],
                "{pair:?}"
            );
            assert_eq!(
                promotion_views(&calls),
                [(storage, u64::from(plain_format))],
                "{pair:?}: a view of the storage image in the plain image's format"
            );
            let copies = texture_copies(&calls);
            assert_eq!(copies.len(), 1, "{pair:?}: {copies:?}");
            assert_eq!(copies[0].0, plain, "{pair:?}");
            assert_ne!(
                copies[0].1, storage,
                "{pair:?}: no copy between two formats"
            );
            let (out, into) = overlaps(&calls, &[plain, storage]);
            assert!(
                out.is_empty() && into.is_empty(),
                "{pair:?}: {out:?} {into:?}"
            );
            let counts = r.dec.caches().counts().shapes;
            let promoted = (counts.promotions, counts.promotions_refused);
            assert_eq!(promoted, (1, 0), "{pair:?}");
            assert_eq!(
                (counts.order_copies, counts.overlap_copies),
                (0, 0),
                "{pair:?}"
            );
            assert_eq!(
                counts.promotion_bytes,
                u64::from(size.0 * size.1) * bytes,
                "{pair:?}"
            );
            complete_staged(&r);
        }
    }

    /// Every pair of formats a promotion meets, a plain shape's and a storage shape's of one
    /// texel's size (the shapes table keys shapes by the texel's bytes, and holds colour formats
    /// alone: `shapes::texel_bytes`), has a copy within one format: into the storage image where
    /// the two are one, else into a view of it in the plain image's format, whether the storage
    /// image is of the Unknown usage, as one made is, or moved in place with the usage its move
    /// takes for its own textures and the plain shape's ([`move_usage`] of the formats
    /// `shapes::ShapeTable::view_formats` gives). No pair copies between two formats
    #[test]
    fn every_promotion_pair_copies_within_one_format() {
        use super::super::surface_cache::{PromotionTarget, promotion_target};
        let formats: Vec<u64> = (0..=700).filter(|&f| views_with_usage(f, f)).collect();
        let mut pairs = 0;
        for &storage in &formats {
            for &plain in &formats {
                // Formats Metal views as one another with `PixelFormatView`: colour formats of
                // one texel's size, the pairs a promotion meets.
                if !views_with_usage(storage, plain) {
                    continue;
                }
                pairs += 1;
                let want = match storage == plain {
                    true => PromotionTarget::Image,
                    false => PromotionTarget::View(plain),
                };
                assert_eq!(
                    promotion_target(plain, storage, 0),
                    want,
                    "{plain} into {storage}"
                );
                for usage in [0x1, 0x2, 0x3, 0x5, 0x7] {
                    let moved = move_usage(storage, usage, &[storage, plain]);
                    let moved = moved.unwrap_or_else(|| panic!("{plain} into {storage}: a move"));
                    let got = promotion_target(plain, storage, moved);
                    assert_eq!(got, want, "{plain} into {storage}, moved of {moved:#x}");
                }
            }
        }
        assert!(pairs > 100, "the colour formats' pairs: {pairs}");
        // A storage image moved in place for its own textures alone, with no `PixelFormatView`,
        // is viewed in no other format: the pair its move now takes the plain shape's formats for.
        assert_eq!(promotion_target(10, 13, 0x3), PromotionTarget::None);
        assert_eq!(
            promotion_target(81, 80, 0x3),
            PromotionTarget::View(81),
            "sRGB sibling"
        );
    }

    /// A promotion whose retarget the platform refuses leaves both shapes, counted: rule 1 keeps
    /// them current, a write through the plain shape reaching the storage shape at the end of
    /// its encoder, counted as a copy between the kinds
    #[test]
    fn a_refused_promotion_leaves_both_shapes() {
        let (mut r, _) = shaped_made();
        let plain = texture_as_image(&mut r, 21, 80, (32, 8), 0x5);
        r.p.script().push(RETARGET, Step::Nil);
        let storage = texture_as_image(&mut r, 25, 80, (32, 8), 0x2);
        let counts = r.dec.caches().counts().shapes;
        assert_eq!((counts.promotions, counts.promotions_refused), (0, 1));
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        complete_staged(&r);

        let mark = r.p.call_log().mark();
        write(&mut r, 0x101, 21, (32, 8));
        let (out, into) = overlaps(&r.p.call_log().since(mark), &[plain, storage]);
        assert_eq!(out, [(plain, texels(32, 8))]);
        assert_eq!(into, [(storage, texels(32, 8))]);
        let counts = r.dec.caches().counts().shapes;
        assert_eq!((counts.order_copies, counts.order_bytes), (1, 32 * 8 * 4));
    }

    /// A cache keeps the extents of its last `shapes::PROMOTED_KEPT` promotions (condition 3):
    /// past them the oldest goes. A plain texture of a kept extent whose storage shape went
    /// takes a storage shape at its make, counted, and one of the extent that went a plain shape
    /// as before
    #[test]
    fn a_cache_keeps_its_last_promoted_extents_and_a_plain_texture_of_one_takes_storage() {
        let (mut r, made) = shaped_made();
        let kept = u32::try_from(shapes::PROMOTED_KEPT).unwrap();
        for width in 1..=kept + 1 {
            let at = u64::from(width);
            texture_as_image(&mut r, 41 + at, 80, (width, 8), 0x5);
            texture_as_image(&mut r, 50 + at, 80, (width, 8), 0x2);
        }
        assert_eq!(
            r.dec.caches().counts().shapes.promotions,
            u64::from(kept + 1)
        );
        for width in 1..=kept + 1 {
            destroy(&mut r, 41 + u64::from(width));
            destroy(&mut r, 50 + u64::from(width));
        }
        // Each new shape sweeps the unreferenced ones past the bound: the storage shapes of the
        // first extents go.
        texture_as_image(&mut r, 60, 80, (32, 8), 0x5);
        made.lock().clear();

        texture_as_image(&mut r, 61, 80, (1, 8), 0x5);
        assert_eq!(*made.lock(), [(80, 0x5)], "the first extent's mark went");
        texture_as_image(&mut r, 62, 80, (2, 8), 0x5);
        assert_eq!(
            made.lock()[1..],
            [(80, 0)],
            "a kept mark: storage at its make"
        );
        assert_eq!(r.dec.caches().counts().shapes.promoted_at_make, 1);
    }

    /// A new shape owes its fill, which the next command buffer that names the block makes: the
    /// cache's first fill, its buffer holding no memory, copies every shape's bytes straight from
    /// the pages; a shape made later is filled alone in the next that names the block, straight
    /// too, with no copy into the buffer. Once the buffer holds memory, a newer generation fills
    /// the buffer from the pages and every shape from the buffer
    #[test]
    fn a_new_shape_takes_the_surfaces_bytes_before_its_first_use() {
        let mut r = shaped();
        let (cache, pages) = (cache_id(&r), pages_id(&r));
        texture(&mut r, 21, 80, (32, 8));
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 2, false)]);
        let calls = r.p.call_log().since(mark);
        assert!(copies(&calls).is_empty(), "straight into the shape");
        let first = fills(&calls);
        assert_eq!(first.len(), 1);
        assert_eq!((first[0].0, first[0].1), (pages, 0));
        // A second shape, filled alone.
        texture(&mut r, 22, 80, (16, 4));
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 2, false)]);
        let calls = r.p.call_log().since(mark);
        assert!(copies(&calls).is_empty(), "no copy into the buffer");
        let second = fills(&calls);
        assert_eq!(second.len(), 1);
        assert_ne!(second[0].0, cache, "from a piece of its own");
        assert_ne!(second[0].2, first[0].2, "the new shape's image");
        // Nothing owed: nothing filled.
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x102, &[(BLOCK, 2, false)]);
        assert!(fills(&r.p.call_log().since(mark)).is_empty());
        // The buffer's memory made, a newer generation: the buffer, then every shape from it.
        complete_staged(&r);
        buffer_made(&r);
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x103, &[(BLOCK, 3, false)]);
        let calls = r.p.call_log().since(mark);
        assert_eq!(ways(&calls, cache), ["in"]);
        let third = fills(&calls);
        assert_eq!(third.len(), 2);
        assert!(
            third.iter().all(|&(from, ..)| from == cache),
            "from the buffer"
        );
        let counts = r.dec.caches().counts().shapes;
        assert_eq!(counts.fills, 4);
        assert_eq!(counts.filled_bytes, 2 * (32 * 8 * 4 + 16 * 4 * 4));
        assert_eq!(counts.straight_fills, 2);
    }

    /// The bound: once a texture's shape is unreferenced it stays, up to four of the block's
    /// unreferenced shapes, the least recently used going first, counted with its bytes; a
    /// texture of a shape that went makes it again, counted, and a referenced shape never goes
    #[test]
    fn unreferenced_shapes_past_four_go_least_recently_used_first() {
        let mut r = shaped();
        texture(&mut r, 20, 80, (32, 8));
        for (n, width) in (1..=6).enumerate() {
            let obj_id = 21 + n as u64;
            texture(&mut r, obj_id, 80, (width, 8));
            destroy(&mut r, obj_id);
        }
        // Width 1 went at width 6's make, five unreferenced then.
        let counts = r.dec.caches().counts().shapes;
        assert_eq!((counts.made, counts.dropped), (7, 1));
        assert_eq!(counts.dropped_bytes, 8 * 4, "width 1's");
        // Width 1 again: made again, counted, and width 2 goes; width 6 is still held.
        texture(&mut r, 30, 80, (1, 8));
        texture(&mut r, 31, 80, (6, 8));
        let counts = r.dec.caches().counts().shapes;
        assert_eq!((counts.made, counts.again, counts.found), (8, 1, 1));
        assert_eq!(counts.dropped, 2, "the referenced one kept");
        assert_eq!(counts.dropped_bytes, (1 + 2) * 8 * 4);
        assert!(r.dec.entry(20).unwrap().shape.is_some());
    }

    /// The age rule: a shape no texture references, unused for [`shapes::UNREFERENCED_FOR`], goes
    /// at the next new shape of any block's cache, though the bound would keep it, counted with
    /// its bytes; one used within the period and a referenced one stay, and a texture of the
    /// shape that went makes it again, counted
    #[test]
    fn unreferenced_shapes_unused_for_the_period_go_at_any_new_shape() {
        let mut r = shaped();
        let page = r.page;
        texture(&mut r, 20, 80, (32, 8));
        texture(&mut r, 21, 80, (4, 8));
        destroy(&mut r, 21);
        let other = BLOCK + 0x10000;
        assert_eq!(r.pages_cached(other, &[(4, 1)], page, true), RGFX_STATUS_OK);
        assert_eq!(r.buffer(11, other, page), Ok(()));
        let half = shapes::UNREFERENCED_FOR / 2;
        r.p.virtual_clock().advance(half);
        texture(&mut r, 22, 80, (5, 8));
        destroy(&mut r, 22);
        r.p.virtual_clock()
            .advance(half + std::time::Duration::from_millis(1));
        assert_eq!(r.dec.caches().counts().shapes.dropped, 0);
        let message = surface_texture(30, 11, 80, (8, 8));
        assert_eq!(r.dec.decode(&r.device, &message).unwrap(), Ok(()));
        let counts = r.dec.caches().counts().shapes;
        assert_eq!(
            (counts.dropped, counts.aged),
            (1, 1),
            "width 4's, at the other's make"
        );
        assert_eq!(
            (counts.dropped_bytes, counts.aged_bytes),
            (4 * 8 * 4, 4 * 8 * 4)
        );
        texture(&mut r, 31, 80, (5, 8));
        texture(&mut r, 32, 80, (4, 8));
        let counts = r.dec.caches().counts().shapes;
        assert_eq!((counts.found, counts.again, counts.aged_again), (1, 1, 1));
        assert!(r.dec.entry(20).unwrap().shape.is_some());
    }

    /// The age rule at a use: with no new shape made, the first use of any shape a period after
    /// the rule's last pass takes out the shapes unused for the period, their bytes given back; a
    /// use within the period takes none out
    #[test]
    fn a_use_a_period_on_takes_out_the_aged_shapes() {
        let mut r = shaped();
        texture(&mut r, 20, 80, (32, 8));
        texture(&mut r, 21, 80, (4, 8));
        destroy(&mut r, 21);
        let row = 8 * 4;
        assert_eq!(r.dec.caches().live().cache_bytes, (32 + 4) * row);
        r.p.virtual_clock().advance(shapes::UNREFERENCED_FOR / 2);
        texture(&mut r, 22, 80, (32, 8));
        assert_eq!(r.dec.caches().counts().shapes.aged, 0, "within the period");
        r.p.virtual_clock().advance(shapes::UNREFERENCED_FOR);
        texture(&mut r, 23, 80, (32, 8));
        let counts = r.dec.caches().counts().shapes;
        assert_eq!((counts.made, counts.found), (2, 2), "no new shape");
        assert_eq!((counts.aged, counts.dropped), (1, 1));
        assert_eq!(counts.aged_bytes, 4 * row);
        assert_eq!(r.dec.caches().live().cache_bytes, 32 * row);
    }

    /// The age rule on its timer: a shape no texture references goes a period after its last
    /// texture went, with no use of any surface between, counted as the rule's and its bytes given
    /// back; the timer had no deadline while no shape waited, set one as the shape came to wait,
    /// ran one pass, at that age, and has none once no shape waits
    #[test]
    fn the_age_timer_takes_out_a_shape_a_period_on_with_no_use() {
        use std::time::Duration;
        let timer = |r: &Rig| r.dec.surface_caches.age_timer();
        // [`shaped`]'s rig, the timer started before its cache, as at the device's make.
        let mut r = rig(8);
        let page = r.page;
        take_shapes(&r);
        r.dec.start_shape_age_timer();
        r.dec.hold_resource_ids(0, 1);
        assert_eq!(
            r.pages_cached(BLOCK, &[(1, 2)], 2 * page, true),
            RGFX_STATUS_OK
        );
        queues(&mut r);
        assert_eq!(r.buffer(10, BLOCK, 2 * page), Ok(()));
        texture(&mut r, 20, 80, (32, 8));
        texture(&mut r, 21, 80, (4, 8));
        assert_eq!(timer(&r), Some((None, 0)), "no shape waits");
        let p = Arc::clone(&r.p);
        let clock = p.virtual_clock();
        let period = shapes::UNREFERENCED_FOR;
        let slack = super::super::surface_cache::AGE_SLACK;
        let due = clock.elapsed_nanos() + period.as_nanos() as u64 + slack;
        destroy(&mut r, 21);
        assert_eq!(
            timer(&r),
            Some((Some(due), 0)),
            "a period on, as width 4 waits"
        );
        clock.advance(period / 2);
        texture(&mut r, 22, 80, (32, 8));
        destroy(&mut r, 22);
        assert_eq!(timer(&r), Some((Some(due), 0)), "the deadline stays");
        clock.advance(period / 2 + Duration::from_millis(2));
        let row = 8 * 4;
        let mut looks = 0;
        while timer(&r) != Some((None, 1)) {
            looks += 1;
            assert!(
                looks < 20_000,
                "one pass within 20 s, no shape left waiting"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        let counts = r.dec.caches().counts().shapes;
        assert_eq!((counts.made, counts.found), (2, 1), "no new shape");
        assert_eq!((counts.aged, counts.dropped), (1, 1));
        assert_eq!(counts.aged_bytes, 4 * row);
        assert_eq!(r.dec.caches().live().cache_bytes, 32 * row);
    }

    /// Past the caches' budget the shapes no texture references are trimmed least recently used
    /// first, each giving its bytes back as it goes, so the trims stop once the caches fit: of
    /// three unreferenced shapes, the two oldest go, and the newest stays, found by its next
    /// texture
    #[test]
    fn the_budget_trims_shapes_only_until_the_caches_fit() {
        let mut r = shaped();
        for (n, width) in [4, 5, 6].into_iter().enumerate() {
            let obj_id = 21 + n as u64;
            texture(&mut r, obj_id, 80, (width, 8));
            destroy(&mut r, obj_id);
        }
        // 8 rows of 4-byte texels each; the buffer holds no memory.
        let row = 8 * 4;
        assert_eq!(r.dec.caches().live().cache_bytes, (4 + 5 + 6) * row);
        r.dec.set_cache_budget(500);
        texture(&mut r, 30, 80, (7, 8));
        let counts = r.dec.caches().counts().shapes;
        assert_eq!(counts.dropped, 2, "the two oldest");
        assert_eq!(counts.dropped_bytes, (4 + 5) * row);
        assert_eq!(r.dec.caches().live().cache_bytes, (6 + 7) * row);
        texture(&mut r, 31, 80, (6, 8));
        let counts = r.dec.caches().counts().shapes;
        assert_eq!((counts.found, counts.again), (1, 0), "the newest kept");
    }

    /// Where the host's video has none of the GPU's memory left, the device gives back every shape
    /// no texture references, whatever the caches' budget, and keeps the one a texture does; one
    /// given back is made again for its next texture.
    #[test]
    fn a_full_gpu_has_the_shapes_no_texture_references_given_back() {
        let mut r = shaped();
        texture(&mut r, 21, 80, (4, 8));
        texture(&mut r, 22, 80, (5, 8));
        destroy(&mut r, 22);
        texture(&mut r, 23, 80, (6, 8));
        destroy(&mut r, 23);
        // 8 rows of 4-byte texels each; the buffer holds no memory.
        let row = 8 * 4;
        assert_eq!(r.dec.caches().live().cache_bytes, (4 + 5 + 6) * row);
        let gives = r.dec.gives_back_memory();
        let said = gives();
        assert!(said.contains("surfaces' images let go of"), "{said}");
        assert_eq!(r.dec.caches().live().cache_bytes, 4 * row);
        assert_eq!(r.dec.caches().counts().shapes.dropped, 2);
        texture(&mut r, 24, 80, (5, 8));
        let counts = r.dec.caches().counts().shapes;
        assert_eq!((counts.made, counts.again), (4, 1), "made again");
        drop(r);
        assert_eq!(gives(), "the graphics device is gone");
    }

    /// How [`ahead`]'s images were made: on the thread that asked, or ahead of the ask; and what
    /// each make ahead waits for first, where the test holds them.
    #[derive(Default)]
    struct MadeAhead {
        asked: AtomicU64,
        ahead: AtomicU64,
        held: std::sync::RwLock<()>,
    }

    /// [`shaped`]'s rig, the images of shapes of more than 128 bytes made ahead, and how its
    /// images were made.
    fn ahead() -> (Rig, Arc<MadeAhead>) {
        let mut r = rig(8);
        let page = r.page;
        let made = Arc::new(MadeAhead::default());
        let (p, count) = (Arc::clone(&r.p), Arc::clone(&made));
        let asker = std::thread::current().id();
        r.over_buffers(false);
        r.dec.set_surface_shapes(
            Arc::new(
                move |device: &<FakePlatform as Platform>::Device,
                      desc: &TextureDesc,
                      _placed: bool| {
                    if std::thread::current().id() == asker {
                        count.asked.fetch_add(1, Ordering::SeqCst);
                    } else {
                        drop(count.held.read());
                        count.ahead.fetch_add(1, Ordering::SeqCst);
                    }
                    p.own_texture(device, desc)
                },
            ),
            false,
        );
        // An ask waits for its image's make however late a busy host runs the make's thread.
        let wait = 60_000_000_000;
        (r.dec.surface_caches).make_images_ahead_over(Arc::clone(&r.p), Arc::default(), 128, wait);
        r.dec.hold_resource_ids(0, 1);
        assert_eq!(
            r.pages_cached(BLOCK, &[(1, 2)], 2 * page, true),
            RGFX_STATUS_OK
        );
        queues(&mut r);
        assert_eq!(r.buffer(10, BLOCK, 2 * page), Ok(()));
        (r, made)
    }

    /// The message of a texture `obj_id` of 8 by 8 texels over the `nth` 1024 bytes of the block:
    /// a shape of its own, of the same image as every other's.
    fn nth_surface(obj_id: u64, nth: u64) -> Vec<u8> {
        use zerocopy::FromBytes as _;
        let mut message = surface_texture(obj_id, 10, 80, (8, 8));
        reims_vgpu_graphics::wire::RgfxTextureFromIOSurface::mut_from_bytes(&mut message)
            .unwrap()
            .offset = nth * 1024;
        message
    }

    /// Waits until no image made ahead is kept, their second over on the rig's clock.
    fn none_kept(r: &Rig) {
        let mut looks = 0;
        while r.dec.surface_caches.images_ahead() > 0 {
            looks += 1;
            assert!(looks < 20_000, "none kept past a second");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// An app's layer takes three surfaces: the first makes its image as it is asked for, the next
    /// two take images made ahead on another thread, and no more are made than the three. A
    /// fourth makes its own and has two more made, which go a second after, as no surface takes
    /// them; small images are made as they are asked for alone.
    #[test]
    fn a_layers_surfaces_after_its_first_take_images_made_ahead() {
        let (mut r, made) = ahead();
        let ask = |r: &mut Rig, nth| {
            let message = nth_surface(21 + nth, nth);
            assert_eq!(r.dec.decode(&r.device, &message).unwrap(), Ok(()));
        };
        let counts = || {
            (
                made.asked.load(Ordering::SeqCst),
                made.ahead.load(Ordering::SeqCst),
            )
        };
        ask(&mut r, 0);
        assert_eq!(r.dec.surface_caches.images_ahead(), 2);
        ask(&mut r, 1);
        ask(&mut r, 2);
        assert_eq!(counts(), (1, 2), "three surfaces, three makes");
        assert_eq!(r.dec.surface_caches.images_ahead(), 0);
        assert_eq!(r.dec.caches().counts().shapes.made, 3);

        ask(&mut r, 3);
        assert_eq!(r.dec.surface_caches.images_ahead(), 2);
        assert_eq!(counts(), (2, 4));
        (r.p.virtual_clock()).advance(std::time::Duration::from_millis(1001));
        none_kept(&r);

        texture(&mut r, 30, 80, (4, 8));
        assert_eq!(r.dec.surface_caches.images_ahead(), 0, "a small image");
        assert_eq!(counts(), (3, 4));
    }

    /// While a large surface's image is made ahead, however long it takes, a surface of another
    /// size is answered; one that takes that image waits for that make, and makes none beside it
    #[test]
    fn a_slow_make_ahead_holds_only_the_surfaces_that_take_it() {
        let (mut r, made) = ahead();
        let held = made.held.write().unwrap();
        assert_eq!(
            r.dec.decode(&r.device, &nth_surface(21, 0)).unwrap(),
            Ok(())
        );
        texture(&mut r, 30, 80, (7, 8));
        assert_eq!(made.ahead.load(Ordering::SeqCst), 0, "the make still held");
        drop(held);
        assert_eq!(
            r.dec.decode(&r.device, &nth_surface(22, 1)).unwrap(),
            Ok(())
        );
        assert_eq!(made.asked.load(Ordering::SeqCst), 2);
    }

    /// A large window being resized asks for an image of a new size at each step: of ten in a row,
    /// each makes its own, only the first has two made ahead, and no more than those two are kept.
    /// Once they went, the next size has its own made
    #[test]
    fn a_resized_window_has_two_images_made_ahead_and_no_more() {
        let (mut r, made) = ahead();
        let asked = |r: &mut Rig, n: u32| {
            texture(r, 40 + u64::from(n), 80, (8 + n, 8));
            r.dec.surface_caches.images_ahead()
        };
        let ahead = || made.ahead.load(Ordering::SeqCst);
        for n in 0..10 {
            assert_eq!(asked(&mut r, n), 2, "step {n}");
        }
        assert_eq!((made.asked.load(Ordering::SeqCst), ahead()), (10, 2));

        // The same with none of them made yet.
        (r.p.virtual_clock()).advance(std::time::Duration::from_millis(1001));
        none_kept(&r);
        let held = made.held.write().unwrap();
        for n in 10..20 {
            texture(&mut r, 40 + u64::from(n), 80, (8 + n, 8));
        }
        drop(held);
        assert_eq!(r.dec.surface_caches.images_ahead(), 2);
        assert_eq!((made.asked.load(Ordering::SeqCst), ahead()), (20, 4));
    }

    /// No image is made ahead where the two would be over an eighth of the caches' budget: the
    /// host has little memory to keep them in
    #[test]
    fn no_image_is_made_ahead_on_a_small_budget() {
        let (mut r, made) = ahead();
        // Two images of 8 by 8 texels of 4 bytes, eight times.
        for (nth, budget, ahead) in [(0, 4095, 0), (1, 4096, 2)] {
            r.dec.set_cache_budget(budget);
            let message = nth_surface(21 + nth, nth);
            assert_eq!(r.dec.decode(&r.device, &message).unwrap(), Ok(()));
            assert_eq!(r.dec.surface_caches.images_ahead(), ahead);
        }
        assert_eq!(made.asked.load(Ordering::SeqCst), 2);
    }

    /// The caches' budget follows what the GPU has free: read again on the age rule's timer while a
    /// shape waits for it, 10 s after it was last read and no earlier, it trims no shape where it
    /// grew past what they hold, and trims them again where it shrank
    #[test]
    fn the_caches_budget_is_read_again_while_shapes_wait() {
        use std::time::Duration;
        // [`shaped`]'s rig, the timer started before its cache, as at the device's make.
        let mut r = rig(8);
        let page = r.page;
        take_shapes(&r);
        r.dec.start_shape_age_timer();
        let (free, reads) = (Arc::new(AtomicU64::new(500)), Arc::new(AtomicU64::new(0)));
        r.dec.set_cache_budget(500);
        let (of, read) = (Arc::clone(&free), Arc::clone(&reads));
        r.dec.follow_cache_budget(move || {
            read.fetch_add(1, Ordering::SeqCst);
            of.load(Ordering::SeqCst)
        });
        r.dec.hold_resource_ids(0, 1);
        assert_eq!(
            r.pages_cached(BLOCK, &[(1, 2)], 2 * page, true),
            RGFX_STATUS_OK
        );
        queues(&mut r);
        assert_eq!(r.buffer(10, BLOCK, 2 * page), Ok(()));
        // The shapes the budget trimmed: those that went, but for the age rule's.
        let trimmed = |r: &Rig| {
            let counts = r.dec.caches().counts().shapes;
            counts.dropped - counts.aged
        };
        // The timer's next pass, which reads `bytes`.
        let read_again = |r: &Rig, bytes: u64| {
            free.store(bytes, Ordering::SeqCst);
            (r.p.virtual_clock()).advance(shapes::UNREFERENCED_FOR + Duration::from_millis(2));
            let mut looks = 0;
            while r.dec.caches().cache_budget() != Some(bytes) {
                looks += 1;
                assert!(looks < 20_000, "the budget read again within 20 s");
                std::thread::sleep(Duration::from_millis(1));
            }
        };

        // Shapes of 8 rows of 4-byte texels, 32 bytes a texel of width: two past the budget.
        texture(&mut r, 21, 80, (10, 8));
        destroy(&mut r, 21);
        texture(&mut r, 22, 80, (11, 8));
        assert_eq!(trimmed(&r), 1, "past the budget read at the start");

        destroy(&mut r, 22);
        read_again(&r, 4096);
        assert_eq!(reads.load(Ordering::SeqCst), 1);
        r.dec.read_cache_budget_again();
        assert_eq!(reads.load(Ordering::SeqCst), 1, "not due again yet");
        for (obj_id, width) in [(23, 12), (24, 13)] {
            texture(&mut r, obj_id, 80, (width, 8));
            destroy(&mut r, obj_id);
        }
        texture(&mut r, 25, 80, (14, 8));
        assert_eq!(trimmed(&r), 1, "none within the budget it grew to");

        read_again(&r, 500);
        texture(&mut r, 26, 80, (5, 8));
        destroy(&mut r, 26);
        texture(&mut r, 27, 80, (1, 8));
        assert_eq!(trimmed(&r), 2, "past the budget it shrank to");
    }

    /// A shape a command buffer writes is dirty from its finish: a download copies it into the
    /// cache's buffer, at its place there, before it copies the buffer into the pages (rule 3),
    /// the buffer holding the pages here, its memory made before the first fill ([`buffer_made`]),
    /// and once: the next download, nothing written since, writes nothing back. A release after a
    /// write writes it back before its copy
    #[test]
    fn a_download_or_release_writes_a_dirty_shape_back_before_its_copy() {
        let mut r = shaped();
        r.dec.surface_caches.set_no_straight_downloads();
        buffer_made(&r);
        let cache = cache_id(&r);
        let image = texture_image(&mut r, 21, 80, (32, 8));
        write(&mut r, 0x100, 21, (32, 8));
        complete_staged(&r);
        let mark = r.p.call_log().mark();
        let downloaded = download(&r, BLOCK);
        let calls = r.p.call_log().since(mark);
        assert_eq!(written_back(&calls), [(image, cache, 0)]);
        let back = first(&calls, TO_BUFFER);
        assert!(copies(&calls[..back]).is_empty(), "written back first");
        assert_eq!(
            copies(&calls[back..]).len(),
            1,
            "then the buffer into the pages"
        );
        complete_staged(&r);
        assert!(downloaded.load(Ordering::SeqCst));
        let counts = r.dec.caches().counts().shapes;
        assert_eq!(
            (counts.written_back, counts.written_back_bytes),
            (1, 32 * 8 * 4)
        );

        let mark = r.p.call_log().mark();
        let again = download(&r, BLOCK);
        let calls = r.p.call_log().since(mark);
        assert!(written_back(&calls).is_empty(), "clean");
        assert!(copies(&calls).is_empty(), "nothing written");
        complete_staged(&r);
        assert!(again.load(Ordering::SeqCst));

        let mut r = shaped();
        r.dec.surface_caches.set_no_straight_downloads();
        buffer_made(&r);
        let cache = cache_id(&r);
        let image = texture_image(&mut r, 21, 80, (32, 8));
        write(&mut r, 0x100, 21, (32, 8));
        complete_staged(&r);
        let mark = r.p.call_log().mark();
        let released = release(&r, BLOCK);
        let calls = r.p.call_log().since(mark);
        assert_eq!(written_back(&calls), [(image, cache, 0)]);
        let back = first(&calls, TO_BUFFER);
        assert!(copies(&calls[..back]).is_empty(), "written back first");
        assert_eq!(copies(&calls[back..]).len(), 1);
        complete_staged(&r);
        assert!(released.load(Ordering::SeqCst));
        assert_eq!(r.dec.caches().counts().shapes.written_back, 1);
    }

    /// A dirty shape whose write back into its cache's buffer the platform refuses stays dirty,
    /// and the download that asked it copies nothing into the pages, the buffer lacking the
    /// write: it is answered refused, counted under its own code, and the next download writes
    /// the shape back, copies the buffer into the pages and is answered done
    #[test]
    fn a_shape_whose_write_back_the_platform_refuses_stays_dirty() {
        let mut r = shaped();
        r.dec.surface_caches.set_no_straight_downloads();
        buffer_made(&r);
        let cache = cache_id(&r);
        let image = texture_image(&mut r, 21, 80, (32, 8));
        write(&mut r, 0x100, 21, (32, 8));
        complete_staged(&r);
        r.p.script().push(TO_BUFFER, Step::Nil);
        let before = counted("surface-copy-refused");
        let mark = r.p.call_log().mark();
        let (done, refused) = download_answered(&r, BLOCK);
        let calls = r.p.call_log().since(mark);
        assert!(copies(&calls).is_empty(), "nothing into the pages");
        complete_staged(&r);
        assert!(refused.load(Ordering::SeqCst), "refused");
        assert!(!done.load(Ordering::SeqCst), "never done");
        assert_eq!(counted("surface-copy-refused"), before + 1);
        assert_eq!(r.dec.caches().counts().shapes.written_back, 0);
        let mark = r.p.call_log().mark();
        let (done, refused) = download_answered(&r, BLOCK);
        let calls = r.p.call_log().since(mark);
        assert_eq!(written_back(&calls), [(image, cache, 0)]);
        assert_eq!(copies(&calls).len(), 1);
        complete_staged(&r);
        assert!(done.load(Ordering::SeqCst) && !refused.load(Ordering::SeqCst));
    }

    /// A download whose copy into the pages the platform makes no command buffer for, while a
    /// shape holds a write the pages lack, copies nothing: it is answered refused, not done over
    /// the pages' older bytes, counted, and the shape stays dirty, so the next download writes it
    /// back, copies the buffer into the pages and is answered done
    #[test]
    fn a_download_given_no_command_buffer_is_refused_while_a_shape_holds_a_write() {
        let mut r = shaped();
        r.dec.surface_caches.set_no_straight_downloads();
        let cache = cache_id(&r);
        let image = texture_image(&mut r, 21, 80, (32, 8));
        write(&mut r, 0x100, 21, (32, 8));
        complete_staged(&r);
        r.p.script().push("commandBuffer", Step::Nil);
        let before = counted("surface-copy-refused");
        let mark = r.p.call_log().mark();
        let (done, refused) = download_answered(&r, BLOCK);
        complete_staged(&r);
        assert_eq!(r.p.script().pending(), 0, "no command buffer");
        assert!(
            copies(&r.p.call_log().since(mark)).is_empty(),
            "nothing copied"
        );
        assert!(refused.load(Ordering::SeqCst), "refused");
        assert!(!done.load(Ordering::SeqCst), "never done");
        assert_eq!(counted("surface-copy-refused"), before + 1);
        let mark = r.p.call_log().mark();
        let (done, refused) = download_answered(&r, BLOCK);
        let calls = r.p.call_log().since(mark);
        assert_eq!(written_back(&calls), [(image, cache, 0)]);
        assert_eq!(ways(&calls, cache), ["in", "out"], "into the pages");
        complete_staged(&r);
        assert!(done.load(Ordering::SeqCst) && !refused.load(Ordering::SeqCst));
    }

    /// A download whose cache's buffer the platform refuses its memory, while a shape holds a
    /// write the pages lack (the cache's fills went straight into its shapes, and asked for
    /// none), copies nothing: it is answered refused, not done over the pages' older bytes,
    /// counted, and the next download, its memory made, writes the shape back and copies the
    /// buffer into the pages. One with no shape written is done, the pages holding all the cache
    /// holds ([`a_refused_cache_buffer_drops_the_command_naming_it_and_copies_nothing`])
    #[test]
    fn a_download_whose_buffer_memory_is_refused_is_refused_while_a_shape_holds_a_write() {
        use reims_vgpu_vulkan::core::testkit::impls::resource::MAKE_MEMORY;
        let mut r = shaped();
        r.dec.surface_caches.set_no_straight_downloads();
        let cache = cache_id(&r);
        let image = texture_image(&mut r, 21, 80, (32, 8));
        write(&mut r, 0x100, 21, (32, 8));
        complete_staged(&r);
        assert_eq!(r.p.call_log().count(MAKE_MEMORY), 0, "filled straight");
        r.p.script().always(MAKE_MEMORY, Step::value(false));
        let before = counted("surface-copy-refused");
        let mark = r.p.call_log().mark();
        let (done, refused) = download_answered(&r, BLOCK);
        complete_staged(&r);
        let calls = r.p.call_log().since(mark);
        assert!(calls.iter().any(|c| c.sel == MAKE_MEMORY), "asked");
        assert!(copies(&calls).is_empty(), "nothing copied");
        assert!(refused.load(Ordering::SeqCst), "refused");
        assert!(!done.load(Ordering::SeqCst), "never done");
        assert_eq!(counted("surface-copy-refused"), before + 1);
        r.p.script().clear();
        let mark = r.p.call_log().mark();
        let (done, refused) = download_answered(&r, BLOCK);
        let calls = r.p.call_log().since(mark);
        assert_eq!(written_back(&calls), [(image, cache, 0)]);
        assert_eq!(ways(&calls, cache), ["in", "out"], "into the pages");
        complete_staged(&r);
        assert!(done.load(Ordering::SeqCst) && !refused.load(Ordering::SeqCst));
    }

    /// A shape whose fill the platform refuses owes it still: the command buffer whose begin
    /// asked the fill fails with Metal's internal error, not OutOfMemory, as nothing ran short
    /// of memory; the next use that names the block fills it, and the refusal is counted under
    /// its own code
    #[test]
    fn a_shape_whose_fill_the_platform_refuses_owes_it_still() {
        use reims_vgpu_vulkan::core::testkit::impls::command::{FAIL_INTERNAL, FAIL_OUT_OF_MEMORY};
        let mut r = shaped();
        let pages = pages_id(&r);
        texture(&mut r, 21, 80, (32, 8));
        r.p.script().push(FILL, Step::Nil);
        let before = counted("surface-copy-refused");
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 2, false)]);
        assert_eq!(counted("surface-copy-refused"), before + 1);
        let calls = r.p.call_log().since(mark);
        let failed = |sel: &str| calls.iter().filter(|c| c.sel == sel).count();
        assert_eq!((failed(FAIL_INTERNAL), failed(FAIL_OUT_OF_MEMORY)), (1, 0));
        complete_staged(&r);
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 2, false)]);
        let filled = fills(&r.p.call_log().since(mark));
        assert_eq!(filled.len(), 1, "filled again");
        assert_eq!(filled[0].0, pages);
        assert_eq!(r.dec.caches().counts().shapes.fills, 1);
    }

    /// A use's fill of its cache from the pages that the platform makes no command buffer for is
    /// not made, as a fill it refused a command of: the command buffer whose begin asked it fails
    /// with Metal's internal error, where it went on over the cache's older bytes before; the
    /// cache keeps its older generation, so the next use that names the block fills it; counted
    #[test]
    fn a_fill_given_no_command_buffer_fails_its_buffer_and_is_made_at_the_next_use() {
        use reims_vgpu_vulkan::core::testkit::impls::command::{FAIL_INTERNAL, FAIL_OUT_OF_MEMORY};
        let mut r = shaped();
        let pages = pages_id(&r);
        texture(&mut r, 21, 80, (32, 8));
        // The use's own command buffer is made, then none for its fill.
        r.p.script().after("commandBuffer", 1, Step::Nil);
        let before = counted("surface-copy-refused");
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 2, false)]);
        assert_eq!(r.p.script().pending(), 0, "no command buffer for the fill");
        assert_eq!(counted("surface-copy-refused"), before + 1);
        let calls = r.p.call_log().since(mark);
        assert!(fills(&calls).is_empty(), "nothing filled");
        let failed = |sel: &str| calls.iter().filter(|c| c.sel == sel).count();
        assert_eq!((failed(FAIL_INTERNAL), failed(FAIL_OUT_OF_MEMORY)), (1, 0));
        complete_staged(&r);
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 2, false)]);
        let calls = r.p.call_log().since(mark);
        let filled = fills(&calls);
        assert_eq!(filled.len(), 1, "filled at the next use");
        assert_eq!(filled[0].0, pages);
        assert!(!calls.iter().any(|c| c.sel == FAIL_INTERNAL));
    }

    /// A fill of a cache's shapes whose command buffer ends in error is owed again: the command
    /// buffer that waited for it fails with Metal's internal error, where it completed over the
    /// shape's older texels before, and the next use of that generation fills the shape from the
    /// pages
    #[test]
    fn a_shapes_fill_that_ends_in_error_fails_its_buffer_and_is_owed_again() {
        let mut r = shaped();
        let pages = pages_id(&r);
        let image = texture_image(&mut r, 21, 80, (32, 8));
        let before = counted("surface-copy-refused");
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 2, false)]);
        assert_eq!(fills(&r.p.call_log().since(mark)).len(), 1, "a fill");
        fail_staged(&r);
        assert_eq!(failed(&r.p.call_log().since(mark)), (1, 0));
        assert_eq!(counted("surface-copy-refused"), before + 1);
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 2, false)]);
        let calls = r.p.call_log().since(mark);
        let filled = fills(&calls);
        assert_eq!(filled.len(), 1, "filled again");
        assert_eq!((filled[0].0, filled[0].2), (pages, image));
        assert_eq!(failed(&calls), (0, 0));
    }

    /// A new shape's fill that the platform makes no command buffer for is not made: the command
    /// buffer whose begin asked it fails with Metal's internal error, where it went on over the
    /// shape's zeros before, and the shape owes its fill still, which the next use makes; counted
    #[test]
    fn a_new_shapes_fill_given_no_command_buffer_fails_its_buffer_and_is_owed_still() {
        use reims_vgpu_vulkan::core::testkit::impls::command::{FAIL_INTERNAL, FAIL_OUT_OF_MEMORY};
        let mut r = shaped();
        texture(&mut r, 21, 80, (32, 8));
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 2, false)]);
        complete_staged(&r);
        let new = texture_image(&mut r, 22, 80, (16, 4));
        r.p.script().after("commandBuffer", 1, Step::Nil);
        let before = counted("surface-copy-refused");
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 2, false)]);
        assert_eq!(r.p.script().pending(), 0, "no command buffer for the fill");
        assert_eq!(counted("surface-copy-refused"), before + 1);
        let calls = r.p.call_log().since(mark);
        assert!(fills(&calls).is_empty(), "nothing filled");
        let failed = |sel: &str| calls.iter().filter(|c| c.sel == sel).count();
        assert_eq!((failed(FAIL_INTERNAL), failed(FAIL_OUT_OF_MEMORY)), (1, 0));
        complete_staged(&r);
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x102, &[(BLOCK, 2, false)]);
        let calls = r.p.call_log().since(mark);
        let filled = fills(&calls);
        assert_eq!(filled.len(), 1, "filled at the next use");
        assert_eq!(filled[0].2, new);
        assert!(!calls.iter().any(|c| c.sel == FAIL_INTERNAL));
    }

    /// A write through one shape whose copy into its plane's other shape the platform refuses
    /// fails its command buffer, as one whose buffer the platform refused its memory does, but
    /// with Metal's internal error, not OutOfMemory, as nothing ran short of memory; the other
    /// shape takes nothing of the buffer's older bytes, and the refusal is counted under its own
    /// code
    #[test]
    fn a_writes_copy_into_its_planes_other_shape_the_platform_refuses_fails_its_buffer() {
        use reims_vgpu_vulkan::core::testkit::impls::command::{FAIL_INTERNAL, FAIL_OUT_OF_MEMORY};
        let (mut r, _) = placing_deferred();
        let a = texture_image(&mut r, 21, 80, (32, 8));
        let b = texture_image(&mut r, 22, 80, (16, 4));
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        r.p.script().push(TO_BUFFER, Step::Nil);
        let before = counted("surface-copy-refused");
        let mark = r.p.call_log().mark();
        write(&mut r, 0x101, 21, (32, 8));
        complete_staged(&r);
        let calls = r.p.call_log().since(mark);
        assert!(calls.iter().any(|c| c.sel == TO_BUFFER), "asked");
        let (_, into) = overlaps(&calls, &[a, b]);
        assert!(into.is_empty(), "B takes nothing");
        let failed = |sel: &str| calls.iter().filter(|c| c.sel == sel).count();
        assert_eq!((failed(FAIL_INTERNAL), failed(FAIL_OUT_OF_MEMORY)), (1, 0));
        assert_eq!(counted("surface-copy-refused"), before + 1);
    }

    /// A blit encoder's write through one shape whose writers' fence update, at the encoder's
    /// end, the platform refuses fails its command buffer with Metal's internal error, not
    /// OutOfMemory: rule 1's copy after it could not wait for the write. Counted under its own
    /// code
    #[test]
    fn a_blit_writes_refused_fence_update_fails_its_buffer_internal() {
        use reims_vgpu_vulkan::core::testkit::impls::command::{FAIL_INTERNAL, FAIL_OUT_OF_MEMORY};
        let mut r = shaped();
        texture_image(&mut r, 21, 80, (32, 8));
        texture_image(&mut r, 22, 80, (16, 4));
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        r.p.script().push("updateFence:", Step::Nil);
        let before = counted("surface-fence-refused");
        let mark = r.p.call_log().mark();
        write(&mut r, 0x101, 21, (32, 8));
        complete_staged(&r);
        let calls = r.p.call_log().since(mark);
        assert!(calls.iter().any(|c| c.sel == "updateFence:"), "asked");
        let failed = |sel: &str| calls.iter().filter(|c| c.sel == sel).count();
        assert_eq!((failed(FAIL_INTERNAL), failed(FAIL_OUT_OF_MEMORY)), (1, 0));
        assert_eq!(counted("surface-fence-refused"), before + 1);
    }

    /// A compute encoder's write through one shape whose writers' fence update, at the encoder's
    /// end, the platform refuses fails its command buffer with Metal's internal error, as a blit
    /// encoder's does ([`a_blit_writes_refused_fence_update_fails_its_buffer_internal`])
    #[test]
    fn a_compute_writes_refused_fence_update_fails_its_buffer_internal() {
        use reims_vgpu_vulkan::core::testkit::impls::command::{FAIL_INTERNAL, FAIL_OUT_OF_MEMORY};
        let mut r = shaped();
        compute_pipeline(&mut r, 31);
        writable_image(&mut r, 25);
        texture_image(&mut r, 22, 80, (16, 4));
        complete_staged(&r);
        r.p.script().push("updateFence:", Step::Nil);
        let before = counted("surface-fence-refused");
        let mark = r.p.call_log().mark();
        computes(&mut r, 0x100, &[bind_pipeline(31), bind_texture(25, 0)]);
        complete_staged(&r);
        let calls = r.p.call_log().since(mark);
        assert!(calls.iter().any(|c| c.sel == "updateFence:"), "asked");
        let failed = |sel: &str| calls.iter().filter(|c| c.sel == sel).count();
        assert_eq!((failed(FAIL_INTERNAL), failed(FAIL_OUT_OF_MEMORY)), (1, 0));
        assert_eq!(counted("surface-fence-refused"), before + 1);
    }

    /// A buffer-to-buffer copy (`copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:`).
    const BUFFER_COPY: &str = "copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:";

    /// A cache's buffer is made deferred, its memory made at the first use
    /// that copies through it, once, before that copy: a texture over the cache, a view of its
    /// shape's image, makes none, nor does the cache's fill, which goes straight into the shape;
    /// the first copy through the buffer, a download's after a write, makes it, and nothing after
    /// makes it again
    #[test]
    fn a_shaped_cache_s_buffer_holds_its_memory_from_its_first_copy() {
        use reims_vgpu_vulkan::core::testkit::impls::command::FAIL_OUT_OF_MEMORY;
        use reims_vgpu_vulkan::core::testkit::impls::device::DEFERRED_BUFFER;
        use reims_vgpu_vulkan::core::testkit::impls::resource::MAKE_MEMORY;
        let mut r = shaped();
        r.dec.surface_caches.set_no_straight_downloads();
        let deferred = r.p.call_log().count(DEFERRED_BUFFER);
        assert_eq!(deferred, 1, "the cache's buffer, deferred");
        texture_image(&mut r, 21, 80, (32, 8));
        assert_eq!(
            r.p.call_log().count(MAKE_MEMORY),
            0,
            "no copy through it yet"
        );
        write(&mut r, 0x100, 21, (32, 8));
        complete_staged(&r);
        assert_eq!(r.p.call_log().count(MAKE_MEMORY), 0, "filled straight");

        let mark = r.p.call_log().mark();
        let downloaded = download(&r, BLOCK);
        complete_staged(&r);
        let calls = r.p.call_log().since(mark);
        let made = first(&calls, MAKE_MEMORY);
        assert!(
            !(calls[..made].iter()).any(|c| [BUFFER_COPY, FILL, TO_BUFFER].contains(&c.sel)),
            "made before the first copy"
        );
        assert!(!calls.iter().any(|c| c.sel == FAIL_OUT_OF_MEMORY));
        assert!(downloaded.load(Ordering::SeqCst));
        write(&mut r, 0x101, 21, (32, 8));
        complete_staged(&r);
        let downloaded = download(&r, BLOCK);
        complete_staged(&r);
        assert!(downloaded.load(Ordering::SeqCst));
        assert_eq!(r.p.call_log().count(MAKE_MEMORY), 1, "made once");
    }

    /// The caches' budget counts a shaped cache's buffer from its memory's make, not from the
    /// cache's: a cache whose buffer holds no memory counts its shapes alone, a fill straight into
    /// them adds nothing, and the first copy through the buffer, a new shape's fill after a
    /// write, which makes it, adds its bytes, the most the caches held among them. The counts of
    /// what the caches hold tell the buffers' made bytes beside all of theirs, the cache's own
    /// among the caches holding the most, and, of the made bytes, those of buffers copied through
    /// once since, by what made them: the fill's, until a newer generation's fill goes through it
    /// again
    #[test]
    fn the_caches_budget_counts_a_buffer_from_its_memorys_make() {
        let mut r = shaped();
        let page = r.page;
        let shape = 32 * 8 * 4;
        texture_image(&mut r, 21, 80, (32, 8));
        let live = r.dec.caches().live();
        assert_eq!((live.buffer_bytes, live.buffer_made_bytes), (2 * page, 0));
        assert_eq!(live.cache_bytes, shape, "the shape alone");
        assert_eq!(live.largest[0].held, shape);
        write(&mut r, 0x100, 21, (32, 8));
        complete_staged(&r);
        let live = r.dec.caches().live();
        let straight = (live.buffer_made_bytes, live.cache_bytes);
        assert_eq!(straight, (0, shape), "filled straight");

        let shapes = shape + 16 * 4 * 4;
        texture_image(&mut r, 22, 80, (16, 4));
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        let live = r.dec.caches().live();
        assert_eq!(
            live.buffer_made_bytes,
            2 * page,
            "the new shape's fill made it"
        );
        assert_eq!(live.cache_bytes, 2 * page + shapes);
        let largest = live.largest[0];
        assert_eq!(
            (largest.held, largest.buffer_made_bytes),
            (2 * page + shapes, 2 * page)
        );
        let once = (
            live.once_fill_bytes,
            live.once_download_bytes,
            live.once_other_bytes,
        );
        assert_eq!(
            once,
            (2 * page, 0, 0),
            "copied through once, made by its fill"
        );
        assert_eq!(r.dec.caches().counts().held_most, 2 * page + shapes);

        use_surfaces(&mut r, 1, 0x102, &[(BLOCK, 3, false)]);
        complete_staged(&r);
        let live = r.dec.caches().live();
        assert_eq!(live.buffer_made_bytes, 2 * page);
        assert_eq!(live.once_fill_bytes, 0, "copied through twice");
    }

    /// A buffer whose memory a download made, going through it, counts, once copied through, as
    /// the download's; one
    /// a command of the guest's made, which names the buffer itself, counts made with no copy of
    /// the caches' own through it, and is not among those copied through once
    #[test]
    fn the_buffers_copied_through_once_are_told_by_what_made_them() {
        use reims_vgpu_graphics::wire::{RGFX_SURFACE_PAGES_ATTACH, RGFX_SURFACE_PAGES_CACHED};
        let (mut r, _) = placing_deferred();
        r.dec.surface_caches.set_no_straight_downloads();
        let page = r.page;
        compute_pipeline(&mut r, 31);
        writable_image(&mut r, 25);
        computes(&mut r, 0x100, &[bind_pipeline(31), bind_texture(25, 0)]);
        complete_staged(&r);
        assert_eq!(r.dec.caches().live().buffer_made_bytes, 0, "zeros taken");
        let flags = RGFX_SURFACE_PAGES_CACHED | RGFX_SURFACE_PAGES_ATTACH;
        let attached = r.pages_flagged(BLOCK, 7, &[(1, 2)], 2 * page, flags);
        assert_eq!(attached, RGFX_STATUS_OK);
        let mark = r.p.call_log().mark();
        let downloaded = download(&r, BLOCK);
        complete_staged(&r);
        assert!(downloaded.load(Ordering::SeqCst));
        assert_eq!(
            written_back(&r.p.call_log().since(mark)).len(),
            1,
            "its write"
        );
        let live = r.dec.caches().live();
        assert_eq!(live.buffer_made_bytes, 2 * page);
        let once = (
            live.once_fill_bytes,
            live.once_download_bytes,
            live.once_other_bytes,
        );
        assert_eq!(once, (0, 2 * page, 0), "the download's");

        // A deferred block's cache, whose pages are not named, lacks none: the guest's blit that
        // names its buffer makes its memory (one that lacks the pages is dropped instead,
        // [`a_command_naming_a_buffer_that_lacks_the_pages_is_dropped_and_fails_its_buffer`]).
        let (mut r, _) = placing_deferred();
        texture_image(&mut r, 21, 80, (32, 8));
        write_from(&mut r, 0x100, 21, (32, 8), 10);
        complete_staged(&r);
        let live = r.dec.caches().live();
        assert_eq!(live.buffer_made_bytes, 2 * r.page);
        let once = (
            live.once_fill_bytes,
            live.once_download_bytes,
            live.once_other_bytes,
        );
        assert_eq!(once, (0, 0, 0), "named by the guest's blit");
    }

    /// Where the platform refuses a shaped cache's buffer its memory, nothing is copied through
    /// the buffer, and the command buffer whose begin's fill found it refused fails with Metal's
    /// `MTLCommandBufferErrorOutOfMemory`, once, not with the internal error a refused copy
    /// takes ([`a_shape_whose_fill_the_platform_refuses_owes_it_still`]): here a new shape's
    /// fill over a dirty shape, as
    /// the cache's first fill went straight into the shapes and asked for no memory. A command
    /// that names the buffer is dropped so too
    /// ([`a_refused_cache_buffer_drops_the_command_naming_it_and_copies_nothing`])
    #[test]
    fn a_shaped_cache_s_refused_memory_fails_its_command_buffer_out_of_memory() {
        use reims_vgpu_vulkan::core::testkit::impls::command::FAIL_OUT_OF_MEMORY;
        use reims_vgpu_vulkan::core::testkit::impls::resource::MAKE_MEMORY;
        let mut r = shaped();
        let cache = cache_id(&r);
        texture_image(&mut r, 21, 80, (32, 8));
        r.p.script().always(MAKE_MEMORY, Step::value(false));
        write(&mut r, 0x100, 21, (32, 8));
        complete_staged(&r);
        assert_eq!(r.p.call_log().count(MAKE_MEMORY), 0, "filled straight");
        assert_eq!(r.p.call_log().count(FAIL_OUT_OF_MEMORY), 0);
        texture_image(&mut r, 22, 80, (16, 4));
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        let calls = r.p.call_log().since(mark);
        assert!(calls.iter().any(|c| c.sel == MAKE_MEMORY), "asked");
        assert_eq!(
            calls.iter().filter(|c| c.sel == FAIL_OUT_OF_MEMORY).count(),
            1
        );
        let internal = reims_vgpu_vulkan::core::testkit::impls::command::FAIL_INTERNAL;
        assert!(
            !calls.iter().any(|c| c.sel == internal),
            "the memory's kind alone"
        );
        let id = |a: &Arg| a.as_obj().map_or(0, |o| o.0);
        let through = |c: &&Call| {
            [BUFFER_COPY, FILL, TO_BUFFER].contains(&c.sel) && c.args.iter().any(|a| id(a) == cache)
        };
        assert_eq!(
            calls.iter().find(through),
            None,
            "nothing through the buffer"
        );
    }

    /// Where the platform refuses a shaped cache's buffer its memory, a guest's command that names
    /// the buffer (a blit's fill of buffer 10, over the cache) is dropped, and its command buffer
    /// fails with Metal's `MTLCommandBufferErrorOutOfMemory`, once; a download of the cache then
    /// copies nothing through the buffer and is done: no work wrote its buffer, and no shape
    /// holds a write
    /// ([`a_download_whose_buffer_memory_is_refused_is_refused_while_a_shape_holds_a_write`]).
    /// The cache is a deferred block's, whose pages are not named, so its buffer lacks none of
    /// them: a command naming one that lacks them is dropped before its memory is asked
    /// ([`a_command_naming_a_buffer_that_lacks_the_pages_is_dropped_and_fails_its_buffer`]).
    /// Nothing ends the process
    #[test]
    fn a_refused_cache_buffer_drops_the_command_naming_it_and_copies_nothing() {
        use reims_vgpu_graphics::ops::blit::{RGFX_OP_BLIT_FILL_BUFFER, RgfxBlitOpFillBuffer};
        use reims_vgpu_vulkan::core::testkit::impls::command::FAIL_OUT_OF_MEMORY;
        use reims_vgpu_vulkan::core::testkit::impls::resource::MAKE_MEMORY;
        use zerocopy::IntoBytes as _;
        let (mut r, _) = placing_deferred();
        let cache = cache_id(&r);
        r.p.script().always(MAKE_MEMORY, Step::value(false));
        let fill = RgfxBlitOpFillBuffer {
            buffer_obj_id: 10,
            range_location: 0,
            range_length: 64,
            value: 7,
            ..RgfxBlitOpFillBuffer::default()
        };
        let mark = r.p.call_log().mark();
        blit_with(
            &mut r,
            0x100,
            true,
            (RGFX_OP_BLIT_FILL_BUFFER, fill.as_bytes().to_vec()),
        );
        complete_staged(&r);
        let calls = r.p.call_log().since(mark);
        assert!(calls.iter().any(|c| c.sel == MAKE_MEMORY), "asked");
        let failed = calls.iter().filter(|c| c.sel == FAIL_OUT_OF_MEMORY).count();
        assert_eq!(failed, 1);
        assert!(
            !calls.iter().any(|c| c.sel.starts_with("fillBuffer:")),
            "dropped"
        );

        let id = |a: &Arg| a.as_obj().map_or(0, |o| o.0);
        let through = |c: &&Call| {
            [BUFFER_COPY, FILL, TO_BUFFER].contains(&c.sel) && c.args.iter().any(|a| id(a) == cache)
        };
        let mark = r.p.call_log().mark();
        let downloaded = download(&r, BLOCK);
        complete_staged(&r);
        assert!(downloaded.load(Ordering::SeqCst), "done");
        let calls = r.p.call_log().since(mark);
        assert_eq!(
            calls.iter().find(through),
            None,
            "nothing through the buffer"
        );
        assert!(!calls.iter().any(|c| c.sel == FAIL_OUT_OF_MEMORY));
    }

    /// Where the platform refuses a shaped cache's buffer its memory, a write through one shape
    /// whose copy into the other shapes of its plane goes through the buffer (rule 1) fails its
    /// command buffer with `MTLCommandBufferErrorOutOfMemory`, once, and the other shape takes
    /// nothing: the cache's first use took its shapes' zeros, its buffer's memory left unmade
    /// ([`placing_deferred`]), so the write's copy is its first use
    #[test]
    fn a_refused_cache_buffer_fails_a_writes_copy_into_its_planes_other_shapes() {
        use reims_vgpu_vulkan::core::testkit::impls::command::FAIL_OUT_OF_MEMORY;
        use reims_vgpu_vulkan::core::testkit::impls::resource::MAKE_MEMORY;
        let (mut r, _) = placing_deferred();
        let a = texture_image(&mut r, 21, 80, (32, 8));
        let b = texture_image(&mut r, 22, 80, (16, 4));
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        r.p.script().always(MAKE_MEMORY, Step::value(false));
        let mark = r.p.call_log().mark();
        write(&mut r, 0x101, 21, (32, 8));
        complete_staged(&r);
        let calls = r.p.call_log().since(mark);
        assert!(calls.iter().any(|c| c.sel == MAKE_MEMORY), "asked");
        let (_, into) = overlaps(&calls, &[a, b]);
        assert!(into.is_empty(), "B takes nothing");
        let failed = calls.iter().filter(|c| c.sel == FAIL_OUT_OF_MEMORY).count();
        assert_eq!(failed, 1);
    }

    /// A new shape is filled from the buffer after the dirty shapes are written back into it, in
    /// one command buffer of the transfer queue, so it takes their writes (rule 2); the buffer,
    /// which the cache's first fill went past straight into the shapes, takes the pages before
    /// the writes go over them, its memory made then, counted. The shape written back is clean,
    /// so a download then copies the buffer, the write in it, into the pages alone
    #[test]
    fn a_new_shape_takes_a_dirty_shapes_writes() {
        use reims_vgpu_vulkan::core::testkit::impls::resource::MAKE_MEMORY;
        let mut r = shaped();
        let cache = cache_id(&r);
        let written = texture_image(&mut r, 21, 80, (32, 8));
        write(&mut r, 0x100, 21, (32, 8));
        complete_staged(&r);
        assert_eq!(r.p.call_log().count(MAKE_MEMORY), 0, "filled straight");
        let new = texture_image(&mut r, 22, 80, (16, 4));
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 0, false)]);
        let calls = r.p.call_log().since(mark);
        assert_eq!(ways(&calls, cache), ["in"], "the pages into the buffer");
        assert_eq!(written_back(&calls), [(written, cache, 0)]);
        assert_eq!(fills(&calls), [(cache, 0, new)]);
        let refill = first(&calls, BUFFER_COPY);
        assert!(first(&calls, MAKE_MEMORY) < refill, "made first");
        assert!(
            refill < first(&calls, TO_BUFFER),
            "the write over the pages"
        );
        assert!(
            first(&calls, TO_BUFFER) < first(&calls, FILL),
            "written back first"
        );
        let counts = r.dec.caches().counts();
        assert_eq!(
            (counts.shapes.fills_made, counts.shapes.written_back),
            (1, 1)
        );
        assert_eq!((counts.buffer_refills, counts.buffer_refills_named), (1, 0));
        complete_staged(&r);

        let mark = r.p.call_log().mark();
        let downloaded = download(&r, BLOCK);
        let calls = r.p.call_log().since(mark);
        assert!(written_back(&calls).is_empty(), "clean");
        assert_eq!(ways(&calls, cache), ["out"], "the buffer into the pages");
        complete_staged(&r);
        assert!(downloaded.load(Ordering::SeqCst));
    }

    /// Straight fills: a fill of a cache whose buffer holds no memory copies each shape's bytes
    /// straight from the view of the pages, one copy a shape, none into the buffer, and makes no
    /// memory, counted; a surface filled so and never copied through has made no buffer: a
    /// download with nothing written copies nothing, and a newer generation's fill goes straight
    /// again
    #[test]
    fn a_surface_filled_once_makes_no_buffer_and_its_shapes_take_the_pages_bytes() {
        use reims_vgpu_vulkan::core::testkit::impls::resource::MAKE_MEMORY;
        let mut r = shaped();
        let pages = pages_id(&r);
        let a = texture_image(&mut r, 21, 80, (32, 8));
        let b = texture_image(&mut r, 22, 80, (16, 4));
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 2, false)]);
        complete_staged(&r);
        let calls = r.p.call_log().since(mark);
        assert!(copies(&calls).is_empty(), "none into the buffer");
        assert_eq!(fills(&calls), [(pages, 0, a), (pages, 0, b)]);
        assert_eq!(r.p.call_log().count(MAKE_MEMORY), 0, "no memory made");
        assert_eq!(r.dec.caches().live().buffer_made_bytes, 0);
        let counts = r.dec.caches().counts();
        assert_eq!((counts.straight, counts.buffer_refills), (1, 0));
        let sh = counts.shapes;
        let straight = (
            sh.straight_fills,
            sh.straight_copies,
            sh.straight_split_rows,
        );
        assert_eq!(straight, (2, 2, 0));
        assert_eq!(sh.straight_bytes, 32 * 8 * 4 + 16 * 4 * 4);
        assert_eq!(sh.fills, 2);

        let mark = r.p.call_log().mark();
        let downloaded = download(&r, BLOCK);
        complete_staged(&r);
        assert!(downloaded.load(Ordering::SeqCst));
        assert!(
            copies(&r.p.call_log().since(mark)).is_empty(),
            "nothing written"
        );

        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 3, false)]);
        complete_staged(&r);
        let calls = r.p.call_log().since(mark);
        assert_eq!(
            fills(&calls),
            [(pages, 0, a), (pages, 0, b)],
            "straight again"
        );
        assert!(copies(&calls).is_empty());
        assert_eq!(r.p.call_log().count(MAKE_MEMORY), 0);
        assert_eq!(r.dec.caches().counts().straight, 2);
    }

    /// A download or a release of a cache whose fill went straight into its shapes, a shape
    /// written since, makes the buffer's memory and copies the pages into it first, then the
    /// shape's write over them, then the buffer into the pages, counted with the pages' bytes:
    /// the bytes beside the shape are the pages' own, not the zeros of the memory's make. Once
    /// the buffer holds the pages, the next copy through it takes none
    #[test]
    fn a_copy_through_a_buffer_its_fill_went_past_takes_the_pages_first() {
        use reims_vgpu_vulkan::core::testkit::impls::resource::MAKE_MEMORY;
        let written = || {
            let mut r = shaped();
            r.dec.surface_caches.set_no_straight_downloads();
            let image = texture_image(&mut r, 21, 80, (32, 8));
            write(&mut r, 0x100, 21, (32, 8));
            complete_staged(&r);
            assert_eq!(r.p.call_log().count(MAKE_MEMORY), 0, "filled straight");
            let ids = (cache_id(&r), image);
            (r, ids)
        };
        let takes_first = |calls: &[Call], (cache, image): (u64, u64)| {
            assert_eq!(ways(calls, cache), ["in", "out"]);
            assert_eq!(written_back(calls), [(image, cache, 0)]);
            let (made, refill) = (first(calls, MAKE_MEMORY), first(calls, BUFFER_COPY));
            assert!(made < refill, "made first");
            assert!(
                refill < first(calls, TO_BUFFER),
                "the pages, then the write"
            );
        };

        let (mut r, ids) = written();
        let mark = r.p.call_log().mark();
        let downloaded = download(&r, BLOCK);
        takes_first(&r.p.call_log().since(mark), ids);
        complete_staged(&r);
        assert!(downloaded.load(Ordering::SeqCst));
        let counts = r.dec.caches().counts();
        let refilled = (counts.buffer_refills, counts.buffer_refilled_bytes);
        assert_eq!(refilled, (1, 2 * r.page));
        let mark = r.p.call_log().mark();
        write(&mut r, 0x101, 21, (32, 8));
        complete_staged(&r);
        let downloaded = download(&r, BLOCK);
        let calls = r.p.call_log().since(mark);
        let (cache, image) = ids;
        assert_eq!(ways(&calls, cache), ["out"], "the download's alone");
        assert_eq!(written_back(&calls), [(image, cache, 0)]);
        complete_staged(&r);
        assert!(downloaded.load(Ordering::SeqCst));
        assert_eq!(r.dec.caches().counts().buffer_refills, 1);
        assert_eq!(r.p.call_log().count(MAKE_MEMORY), 1, "made once");

        let (r, ids) = written();
        let mark = r.p.call_log().mark();
        let released = release(&r, BLOCK);
        // The pieces it lacks are made first, on the pace's thread.
        assert!(eventually(|| {
            complete_staged(&r);
            released.load(Ordering::SeqCst)
        }));
        takes_first(&r.p.call_log().since(mark), ids);
        assert_eq!(r.dec.caches().counts().buffer_refills, 1);
    }

    /// A release whose copy goes through a buffer that holds no memory has it made on the
    /// releases' pace's thread, once, so the ring-0 thread that asked it waits for no make, though
    /// a kept piece is idle for each the copy takes: the pages' fill of the buffer, which lacks
    /// them, and the copy out
    #[test]
    fn a_releases_buffer_memory_is_made_off_its_ring() {
        use reims_vgpu_vulkan::core::testkit::impls::device::SCRATCH_BUFFER;
        use reims_vgpu_vulkan::core::testkit::impls::resource::MAKE_MEMORY;
        let mut r = shaped();
        r.dec.surface_caches.set_no_straight_downloads();
        texture_image(&mut r, 21, 80, (32, 8));
        write(&mut r, 0x100, 21, (32, 8));
        complete_staged(&r);
        assert_eq!(r.p.call_log().count(MAKE_MEMORY), 0, "filled straight");
        idle_pieces(&r, 2);
        let mark = r.p.call_log().mark();
        let released = release(&r, BLOCK);
        assert!(eventually(|| {
            complete_staged(&r);
            released.load(Ordering::SeqCst)
        }));
        let calls = r.p.call_log().since(mark);
        let made_by = |sel| -> Vec<Option<&str>> {
            (calls.iter().filter(|c| c.sel == sel))
                .map(|c| c.thread.as_deref())
                .collect()
        };
        assert_eq!(made_by(MAKE_MEMORY), [Some(RELEASE_PACE_THREAD)]);
        assert!(
            !made_by(SCRATCH_BUFFER).contains(&Some(RELEASE_PACE_THREAD)),
            "no piece lacked"
        );
    }

    /// A command that names a cache's buffer while it lacks the pages its shapes took, its
    /// memory not made, is dropped, where it read the zeros of the memory's make before: nothing
    /// can copy the pages into the buffer ahead of it inside its encoder. Its command buffer fails
    /// with Metal's internal error, and the buffer's memory stays unmade. It is counted
    /// (`rt-shape-lacking-named`), as the guest's bundle names no cache's buffer in a command;
    /// the buffer lacks the pages still, so the download that follows has it take them, and
    /// moves none of its bytes out, as no command wrote it
    #[test]
    fn a_command_naming_a_buffer_that_lacks_the_pages_is_dropped_and_fails_its_buffer() {
        use reims_vgpu_vulkan::core::testkit::impls::command::{FAIL_INTERNAL, FAIL_OUT_OF_MEMORY};
        use reims_vgpu_vulkan::core::testkit::impls::resource::MAKE_MEMORY;
        let mut r = shaped();
        let cache = cache_id(&r);
        texture_image(&mut r, 21, 80, (32, 8));
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        assert_eq!(r.p.call_log().count(MAKE_MEMORY), 0, "filled straight");
        let was = counted(shapes::LACKING_NAMED);
        let mark = r.p.call_log().mark();
        write_from(&mut r, 0x101, 21, (32, 8), 10);
        complete_staged(&r);
        let calls = r.p.call_log().since(mark);
        assert_eq!(
            r.p.call_log().count(MAKE_MEMORY),
            0,
            "no memory made for it"
        );
        let id = |a: &Arg| a.as_obj().map_or(0, |o| o.0);
        assert!(
            !(calls.iter()).any(|c| c.sel == FILL && id(&c.args[0]) == cache),
            "the command dropped"
        );
        let failed = |sel: &str| calls.iter().filter(|c| c.sel == sel).count();
        assert_eq!((failed(FAIL_INTERNAL), failed(FAIL_OUT_OF_MEMORY)), (1, 0));
        assert_eq!(r.dec.caches().counts().lacking_named, 1);
        assert_eq!(counted(shapes::LACKING_NAMED) - was, 1);

        let mark = r.p.call_log().mark();
        let downloaded = download(&r, BLOCK);
        let calls = r.p.call_log().since(mark);
        assert_eq!(ways(&calls, cache), ["in"], "nothing wrote it since");
        complete_staged(&r);
        assert!(downloaded.load(Ordering::SeqCst));
        assert_eq!(r.dec.caches().counts().buffer_refills, 1);
    }

    /// A straight download leaves a buffer whose memory is made without the shape's write the
    /// pages took (`surface_cache`'s module doc, "Straight downloads"): a command that names it
    /// then, with no fill asked to bring the pages, is dropped as one naming a buffer whose
    /// memory is not made is, where it read the buffer's older bytes before. Its command buffer
    /// fails with Metal's internal error, counted (`rt-shape-lacking-named`). The next download
    /// has the buffer take the pages, and moves none of its bytes out, as no command wrote it
    #[test]
    fn a_command_naming_a_made_buffer_a_straight_download_left_lacking_is_dropped() {
        use reims_vgpu_vulkan::core::testkit::impls::command::{FAIL_INTERNAL, FAIL_OUT_OF_MEMORY};
        let mut r = shaped();
        buffer_made(&r);
        let (cache, pages) = (cache_id(&r), pages_id(&r));
        let image = texture_image(&mut r, 25, 80, (32, 8));
        write(&mut r, 0x100, 25, (32, 8));
        complete_staged(&r);
        let mark = r.p.call_log().mark();
        let downloaded = download(&r, BLOCK);
        complete_staged(&r);
        assert!(downloaded.load(Ordering::SeqCst));
        let calls = r.p.call_log().since(mark);
        assert_eq!(written_back(&calls), [(image, pages, 0)], "straight");
        assert!(
            copies_out(&calls, cache).is_empty(),
            "none out of the buffer"
        );
        assert!(r.dec.caches().buffer(BLOCK).unwrap().memory_made());

        // The guest's blit from buffer 10 into the shape's texture: the shape is clean and owes
        // no fill, so the begin copies nothing into the buffer ahead of it.
        let was = counted(shapes::LACKING_NAMED);
        let mark = r.p.call_log().mark();
        write_from(&mut r, 0x101, 25, (32, 8), 10);
        complete_staged(&r);
        let calls = r.p.call_log().since(mark);
        let id = |a: &Arg| a.as_obj().map_or(0, |o| o.0);
        assert!(
            !(calls.iter()).any(|c| c.sel == FILL && id(&c.args[0]) == cache),
            "the command dropped"
        );
        let failed = |sel: &str| calls.iter().filter(|c| c.sel == sel).count();
        assert_eq!((failed(FAIL_INTERNAL), failed(FAIL_OUT_OF_MEMORY)), (1, 0));
        let counts = r.dec.caches().counts();
        assert_eq!(counts.lacking_named, 1);
        assert_eq!(counted(shapes::LACKING_NAMED) - was, 1);
        let mark = r.p.call_log().mark();
        let downloaded = download(&r, BLOCK);
        let calls = r.p.call_log().since(mark);
        assert_eq!(ways(&calls, cache), ["in"], "nothing wrote it since");
        complete_staged(&r);
        assert!(downloaded.load(Ordering::SeqCst));
        assert_eq!(r.dec.caches().counts().buffer_refills, 1);
    }

    /// A texture over a cache's buffer itself (`TEXTURE_FROM_BUFFER` of buffer 10) made while
    /// the buffer lacks the pages its shapes took makes the buffer's memory and copies the pages
    /// into it, so the texture reads the surface, counted among the buffers that took them for a
    /// texture or a video op; no command then reads the make's zeros
    #[test]
    fn a_texture_over_a_buffer_that_lacks_the_pages_takes_them_first() {
        use reims_vgpu_graphics::wire::{
            RGFX_CMD_TEXTURE_FROM_BUFFER, RgfxMsgHeader, RgfxTextureDescriptor,
            RgfxTextureFromBuffer,
        };
        use reims_vgpu_vulkan::core::testkit::impls::resource::MAKE_MEMORY;
        use zerocopy::IntoBytes as _;
        let mut r = shaped();
        let cache = cache_id(&r);
        texture_image(&mut r, 21, 80, (32, 8));
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        assert_eq!(r.p.call_log().count(MAKE_MEMORY), 0, "filled straight");
        let m = RgfxTextureFromBuffer {
            header: RgfxMsgHeader::of(
                RGFX_CMD_TEXTURE_FROM_BUFFER,
                size_of::<RgfxTextureFromBuffer>(),
                0,
            ),
            obj_id: 30,
            resource_id: 0x41,
            buffer_obj_id: 10,
            offset: 0,
            bytes_per_row: 64 * 4,
            desc: RgfxTextureDescriptor {
                pixel_format: 80,
                texture_type: 2,
                width: 64,
                height: 16,
                depth: 1,
                mipmap_level_count: 1,
                array_length: 1,
                sample_count: 1,
                usage: 1,
                ..RgfxTextureDescriptor::default()
            },
        };
        let mark = r.p.call_log().mark();
        assert_eq!(r.dec.decode(&r.device, m.as_bytes()).unwrap(), Ok(()));
        let calls = r.p.call_log().since(mark);
        assert_eq!(ways(&calls, cache), ["in"], "the pages into the buffer");
        assert!(
            first(&calls, MAKE_MEMORY) < first(&calls, BUFFER_COPY),
            "made first"
        );
        complete_staged(&r);
        let counts = r.dec.caches().counts();
        assert_eq!((counts.buffer_refills, counts.buffer_refills_named), (1, 1));
        assert_eq!(counts.lacking_named, 0);
    }

    /// Where the caches' copies are staged, a fill of a shape asked while a download of its
    /// cache circulates its pieces (`surface_cache`'s `Rounds`) waits on the GPU for the copy's
    /// own event at its last round's drain, which the host sets only once the pages hold every
    /// round, so the shapes' writes the fill takes back into the cache first reach none of the
    /// download's rounds; the download is answered as its last round lands
    #[test]
    fn a_shapes_fill_asked_while_a_download_circulates_waits_for_its_last_round() {
        const WAIT: &str = "encodeWaitForEvent:value:";
        const SIGNAL: &str = "encodeSignalEvent:value:";
        // The value of the copy's own event once its last round's bytes are in the pages.
        const DRAINED: u64 = 2;
        // As `shaped_staged`, in pieces of half a page; a blit over the cache's buffer makes the
        // download whole, four pieces' length, its memory made first so the blit reads the pages
        // ([`buffer_made`]).
        let mut r = rig(8);
        let page = r.page;
        r.dec.surface_caches.set_staging_piece(page / 2);
        take_shapes(&r);
        r.dec.hold_resource_ids(0, 1);
        assert_eq!(
            r.pages_cached(BLOCK, &[(1, 2)], 2 * page, true),
            RGFX_STATUS_OK
        );
        queues(&mut r);
        assert_eq!(r.buffer(10, BLOCK, 2 * page), Ok(()));
        let cache = cache_id(&r);
        writable_at(&mut r, 25, 0);
        buffer_made(&r);
        write_from(&mut r, 0x100, 25, (32, 8), 10);
        complete_staged(&r);

        let mark = r.p.call_log().mark();
        let done = download(&r, BLOCK);
        let rounds = r.p.world().committed();
        assert_eq!(rounds.len(), 2, "the download's first two rounds");
        // A shape of its own, not texture 25's, which owes its fill.
        let image = texture_image(&mut r, 21, 80, (16, 4));
        let own = (r.p.call_log().since(mark).iter())
            .find(|c| c.obj == rounds[1] && c.sel == SIGNAL)
            .and_then(|c| c.args[0].as_obj())
            .expect("the copy's own event");
        let held = r.p.world().find(own).expect("the copy's event");
        let own_now = || reims_vgpu_vulkan::core::testkit::objects::event_value(held.obj());

        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 2, 0x101, &[(BLOCK, 0, false)]);
        let calls = r.p.call_log().since(mark);
        assert_eq!(fills(&calls), [(cache, 0, image)], "the shape's fill");
        assert!(
            (calls.iter()).any(|c| c.sel == WAIT
                && c.args[0].as_obj() == Some(own)
                && c.args[1].as_u64() == Some(DRAINED)),
            "the fill waits for the download's last round"
        );
        let mut ended = 0;
        while let Some(&cb) = r.p.world().committed().first() {
            assert!(own_now() < DRAINED, "the fill still waits");
            complete_round(&r, cb);
            ended += 1;
            if done.load(Ordering::SeqCst) {
                break;
            }
        }
        assert!(ended > 2, "the download's rounds");
        assert_eq!(own_now(), DRAINED, "set once the last round landed");
        complete_staged(&r);
        assert!(done.load(Ordering::SeqCst));
    }

    /// A new shape's fill asked while a command buffer that uses the cache is begun and not
    /// finished is made at that buffer's finish, behind it, and writes back what it wrote first
    /// (rule 2), a reader asked meanwhile waiting for it on the GPU. A writer counted after the
    /// fill was asked, whose write follows the fill on the GPU, leaves its shape dirty past the
    /// fill, though it finished first: a download writes it back
    #[test]
    fn a_shapes_fill_behind_a_writer_takes_its_write_alone() {
        let mut r = shaped();
        let cache = cache_id(&r);
        let written = texture_image(&mut r, 21, 80, (32, 8));
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        let writes = [RgfxOpSurfaceUse {
            flags: RGFX_SURFACE_USE_WRITES,
            ..reading(BLOCK, 0)[0]
        }];
        let shape = |r: &Rig| {
            let entry = r.dec.entry(21).unwrap();
            (BLOCK, entry.shape.as_ref().unwrap().reference.clone_ref())
        };
        let (queue, other) = (
            r.device.new_command_queue().unwrap(),
            r.device.new_command_queue().unwrap(),
        );
        let writer = queue.command_buffer().unwrap();
        let (_, writer_uses) = (r.dec.surface_caches)
            .before(&r.device, &writer, &writes, &NO_REACH)
            .unwrap();
        let mut writer_uses = writer_uses.unwrap();
        writer_uses.saw_shapes_written([shape(&r)]);

        let new = texture_image(&mut r, 22, 80, (16, 4));
        let mark = r.p.call_log().mark();
        let reader = queue.command_buffer().unwrap();
        let (waits, reader_uses) = (r.dec.surface_caches)
            .before(&r.device, &reader, &reading(BLOCK, 0), &NO_REACH)
            .unwrap();
        assert!(waits, "the reader waits for the fill on the GPU");
        let calls = r.p.call_log().since(mark);
        assert!(
            written_back(&calls).is_empty() && fills(&calls).is_empty(),
            "deferred"
        );
        assert_eq!(r.dec.caches().counts().shapes.fills_deferred, 1);

        let later = other.command_buffer().unwrap();
        let (_, later_uses) = (r.dec.surface_caches)
            .before(&r.device, &later, &writes, &NO_REACH)
            .unwrap();
        let mut later_uses = later_uses.unwrap();
        later_uses.saw_shapes_written([shape(&r)]);
        (r.dec.surface_caches)
            .finish(&r.device, 2, &later, later_uses, || later.commit())
            .unwrap();
        let mark = r.p.call_log().mark();
        (r.dec.surface_caches)
            .finish(&r.device, 1, &writer, writer_uses, || writer.commit())
            .unwrap();
        let calls = r.p.call_log().since(mark);
        assert_eq!(
            written_back(&calls),
            [(written, cache, 0)],
            "the first's write"
        );
        assert_eq!(fills(&calls), [(cache, 0, new)]);
        assert!(
            first(&calls, TO_BUFFER) < first(&calls, FILL),
            "written back first"
        );
        drop(reader_uses);
        complete_staged(&r);

        let mark = r.p.call_log().mark();
        let downloaded = download(&r, BLOCK);
        let calls = r.p.call_log().since(mark);
        assert_eq!(
            written_back(&calls),
            [(written, cache, 0)],
            "the later's write"
        );
        assert_eq!(copies(&calls).len(), 1);
        complete_staged(&r);
        assert!(downloaded.load(Ordering::SeqCst));
        let counts = r.dec.caches().counts().shapes;
        let made = (
            counts.fills_deferred,
            counts.fills_made,
            counts.written_back,
        );
        assert_eq!(made, (1, 1, 2));
    }

    /// A shape written by a command buffer counted after a deferred fill was asked keeps its write
    /// until that fill is made, though the texture that wrote it goes and more unreferenced shapes
    /// than the bound keeps come after it, the least recently used going first: a download
    /// writes it back
    #[test]
    fn a_shape_written_behind_a_deferred_fill_keeps_its_write_past_the_bound() {
        let mut r = shaped();
        let written = texture_image(&mut r, 21, 80, (32, 8));
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        let writes = [RgfxOpSurfaceUse {
            flags: RGFX_SURFACE_USE_WRITES,
            ..reading(BLOCK, 0)[0]
        }];
        let queue = r.device.new_command_queue().unwrap();
        let other = r.device.new_command_queue().unwrap();
        // The first command buffer's walk goes on, so the new shape's fill waits for it.
        let first = queue.command_buffer().unwrap();
        let (_, first_uses) = (r.dec.surface_caches)
            .before(&r.device, &first, &writes, &NO_REACH)
            .unwrap();
        texture_image(&mut r, 22, 80, (16, 4));
        let reader = queue.command_buffer().unwrap();
        let (waits, reader_uses) = (r.dec.surface_caches)
            .before(&r.device, &reader, &reading(BLOCK, 0), &NO_REACH)
            .unwrap();
        assert!(waits, "the fill is deferred");

        // A later one writes the shape and is finished; then its texture goes, and six more
        // shapes come and go.
        let later = other.command_buffer().unwrap();
        let (_, later_uses) = (r.dec.surface_caches)
            .before(&r.device, &later, &writes, &NO_REACH)
            .unwrap();
        let mut later_uses = later_uses.unwrap();
        let shape = {
            let entry = r.dec.entry(21).unwrap();
            entry.shape.as_ref().unwrap().reference.clone_ref()
        };
        later_uses.saw_shapes_written([(BLOCK, shape)]);
        (r.dec.surface_caches)
            .finish(&r.device, 2, &later, later_uses, || later.commit())
            .unwrap();
        destroy(&mut r, 21);
        for (n, width) in (1..=6).enumerate() {
            let obj_id = 50 + n as u64;
            texture(&mut r, obj_id, 80, (width, 8));
            destroy(&mut r, obj_id);
        }

        (r.dec.surface_caches)
            .finish(&r.device, 1, &first, first_uses.unwrap(), || first.commit())
            .unwrap();
        drop(reader_uses);
        complete_staged(&r);
        let mark = r.p.call_log().mark();
        let downloaded = download(&r, BLOCK);
        let calls = r.p.call_log().since(mark);
        complete_staged(&r);
        assert!(downloaded.load(Ordering::SeqCst));
        let back = written_back(&calls);
        assert_eq!(
            back.iter().filter(|&&(image, ..)| image == written).count(),
            1,
            "the later's write goes into the pages: {back:?}"
        );
    }

    /// A write through one shape reaches the other shapes of its plane at the end of the encoder
    /// that wrote it, in the same command buffer (rule 1): the writer's encoder updates the
    /// writers' fence, and an encoder that waits for it copies the texels the other shapes share
    /// with the written one into the cache's buffer, then each other shape takes its share from
    /// there; the written shape alone is dirty, so a download writes it alone back. An unreferenced
    /// shape that holds no write of its own is dropped instead, and a plane with one shape copies
    /// nothing
    #[test]
    fn a_write_through_one_shape_reaches_its_planes_other_shapes() {
        let mut r = shaped();
        let cache = cache_id(&r);
        let a = texture_image(&mut r, 21, 80, (32, 8));
        let b = texture_image(&mut r, 22, 80, (16, 4));
        let gone = texture_image(&mut r, 23, 80, (8, 2));
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        destroy(&mut r, 23);
        complete_staged(&r);

        let mark = r.p.call_log().mark();
        write(&mut r, 0x101, 21, (32, 8));
        let calls = r.p.call_log().since(mark);
        let (out, into) = overlaps(&calls, &[a, b, gone]);
        assert_eq!(out, [(a, texels(16, 4))], "what B shares with A");
        assert_eq!(into, [(b, texels(16, 4))], "the dropped one takes nothing");
        let update = first(&calls, "updateFence:");
        let wait = first(&calls, "waitForFence:");
        assert!(update < wait && wait < first(&calls, TO_BUFFER));
        assert_eq!(written_back(&calls)[0].1, cache);
        let counts = r.dec.caches().counts().shapes;
        let rule_1 = (
            counts.overlap_copies,
            counts.overlap_bytes,
            counts.overlap_dropped,
        );
        assert_eq!(rule_1, (1, 16 * 4 * 4, 1));
        assert_eq!((counts.dropped, counts.unordered), (1, 0));
        complete_staged(&r);

        let mark = r.p.call_log().mark();
        let downloaded = download(&r, BLOCK);
        let calls = r.p.call_log().since(mark);
        assert_eq!(written_back(&calls), [(a, cache, 0)], "A alone is dirty");
        complete_staged(&r);
        assert!(downloaded.load(Ordering::SeqCst));

        // B's write reaches A, its texels at its own size; B alone is dirty then, so a download
        // writes B alone back.
        let mark = r.p.call_log().mark();
        write(&mut r, 0x102, 22, (16, 4));
        complete_staged(&r);
        let downloaded = download(&r, BLOCK);
        let calls = r.p.call_log().since(mark);
        let (out, into) = overlaps(&calls, &[a, b]);
        assert_eq!(into, [(a, texels(16, 4))]);
        assert_eq!(
            out,
            [(b, texels(16, 4)), (b, texels(16, 4))],
            "rule 1's, then the download's"
        );
        assert_eq!(written_back(&calls), [(b, cache, 0), (b, cache, 0)]);
        complete_staged(&r);
        assert!(downloaded.load(Ordering::SeqCst));

        // B unreferenced and clean: A's next write drops it, with no fence and no copy.
        destroy(&mut r, 22);
        let mark = r.p.call_log().mark();
        write(&mut r, 0x103, 21, (32, 8));
        let calls = r.p.call_log().since(mark);
        assert!(calls.iter().all(|c| c.sel != "updateFence:"), "no fence");
        let (out, into) = overlaps(&calls, &[a, b]);
        assert!(out.is_empty() && into.is_empty(), "{out:?} {into:?}");
        assert_eq!(r.dec.caches().counts().shapes.overlap_dropped, 2, "B too");
    }

    /// An unreferenced shape that holds a write of its own is not dropped at another shape's
    /// write: it takes the write, so the two agree where they overlap whichever is written back
    /// first
    #[test]
    fn an_unreferenced_dirty_shape_takes_another_shapes_write() {
        let mut r = shaped();
        let a = texture_image(&mut r, 21, 80, (32, 8));
        let b = texture_image(&mut r, 22, 80, (16, 4));
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        write(&mut r, 0x101, 22, (16, 4));
        complete_staged(&r);
        destroy(&mut r, 22);
        let mark = r.p.call_log().mark();
        write(&mut r, 0x102, 21, (32, 8));
        let (out, into) = overlaps(&r.p.call_log().since(mark), &[a, b]);
        assert_eq!(
            (out, into),
            (vec![(a, texels(16, 4))], vec![(b, texels(16, 4))])
        );
        let counts = r.dec.caches().counts().shapes;
        assert_eq!((counts.overlap_dropped, counts.dropped), (0, 0));
    }

    /// An encoder that may write two shapes of one plane is refused, counted: the shape the walk
    /// noted last is taken as the plane's write, and the other takes its texels
    #[test]
    fn two_shapes_of_one_plane_written_in_one_encoder_are_refused() {
        let mut r = shaped();
        let a = texture_image(&mut r, 21, 80, (32, 8));
        let b = texture_image(&mut r, 22, 80, (16, 4));
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        source(&mut r);
        let mark = r.p.call_log().mark();
        let ops = [write_op(22, (16, 4)), write_op(21, (32, 8))];
        blits_with(&mut r, 0x101, true, &ops);
        let (out, into) = overlaps(&r.p.call_log().since(mark), &[a, b]);
        assert_eq!(
            (out, into),
            (vec![(a, texels(16, 4))], vec![(b, texels(16, 4))])
        );
        assert_eq!(r.dec.caches().counts().shapes.unordered, 1);
        complete_staged(&r);
        let mark = r.p.call_log().mark();
        let downloaded = download(&r, BLOCK);
        let back = written_back(&r.p.call_log().since(mark));
        assert_eq!(back.len(), 2, "both written");
        complete_staged(&r);
        assert!(downloaded.load(Ordering::SeqCst));
    }

    /// A command buffer of render, compute or blit work on queue 1 whose use writes [`BLOCK`] and
    /// whose walk saw no shape written: its write is unseen, as through an argument buffer with
    /// no use named.
    fn writes_unseen(r: &mut Rig) {
        use super::super::surface_cache::Reach;
        let writes = [RgfxOpSurfaceUse {
            flags: RGFX_SURFACE_USE_WRITES,
            ..reading(BLOCK, 0)[0]
        }];
        let work = Reach {
            work: true,
            ..Reach::default()
        };
        let queue = r.device.new_command_queue().unwrap();
        let cb = queue.command_buffer().unwrap();
        let (_, uses) = (r.dec.surface_caches)
            .before(&r.device, &cb, &writes, &work)
            .unwrap();
        (r.dec.surface_caches)
            .finish(&r.device, 1, &cb, uses.unwrap(), || cb.commit())
            .unwrap();
        complete_staged(r);
    }

    /// A write a command buffer's walk did not see (through an argument buffer with no use named:
    /// a texture a residency set holds) of a block with one storage shape is taken as that
    /// shape's, as only a texture that takes storage is a shader's to write: it is dirty, so the
    /// next use copies it into the buffer, and the plain shape of another extent over its plane
    /// owes a fill, which that use makes from the buffer after it, so a texture over either reads
    /// the write (a plain shape of the storage shape's own extent is promoted into it, `shapes`'
    /// "Promotion"). Counted
    #[test]
    fn an_unseen_write_is_the_blocks_one_storage_shapes() {
        let mut r = shaped();
        let cache = cache_id(&r);
        let plain = texture_as_image(&mut r, 21, 80, (16, 8), 0x5);
        let storage = texture_as_image(&mut r, 25, 80, (32, 8), 0x2);
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        complete_staged(&r);

        writes_unseen(&mut r);
        let counts = r.dec.caches().counts().shapes;
        assert_eq!((counts.unseen_taken, counts.unseen), (1, 0));
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 0, false)]);
        let calls = r.p.call_log().since(mark);
        assert_eq!(written_back(&calls), [(storage, cache, 0)], "the write");
        assert_eq!(fills(&calls), [(cache, 0, plain)], "into the plain shape");
        let back = first(&calls, TO_BUFFER);
        let fill = (calls.iter())
            .position(|c| c.sel == FILL && fills(std::slice::from_ref(c))[0].2 == plain)
            .unwrap();
        assert!(back < fill, "the write first");
        complete_staged(&r);
    }

    /// An unseen write of a block with two storage shapes is no known shape's: counted, and no
    /// shape is marked for it, so the next use copies nothing; nor is one of a block with plain
    /// shapes alone
    #[test]
    fn an_unseen_write_of_two_storage_shapes_is_no_shapes() {
        let mut r = shaped();
        texture_as_image(&mut r, 21, 80, (32, 8), 0x2);
        texture_as_image(&mut r, 25, 80, (16, 8), 0x2);
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        writes_unseen(&mut r);
        let counts = r.dec.caches().counts().shapes;
        assert_eq!((counts.unseen_taken, counts.unseen), (0, 1));
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 0, false)]);
        let calls = r.p.call_log().since(mark);
        assert!(written_back(&calls).is_empty() && fills(&calls).is_empty());
        complete_staged(&r);

        let mut r = shaped();
        texture_as_image(&mut r, 21, 80, (32, 8), 0x5);
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        writes_unseen(&mut r);
        let counts = r.dec.caches().counts().shapes;
        assert_eq!((counts.unseen_taken, counts.unseen), (0, 1));
    }

    /// Texture [`texture`] `obj_id` of `size` in `Depth32Float`, which takes no shape: it lies over
    /// the cache's buffer itself (`shapes`, "Textures over the buffer").
    fn over_buffer(r: &mut Rig, obj_id: u64, size: (u32, u32)) {
        let before = r.dec.caches().counts().shapes.unshaped;
        texture(r, obj_id, 252, size);
        assert_eq!(r.dec.caches().counts().shapes.unshaped, before + 1);
    }

    /// While a texture over the cache's buffer itself lives, a write through a shape goes into
    /// the buffer whole at the end of its encoder, after the writers' fence, with no other shape
    /// of its plane to take it, so the next encoder reads it through that texture, as the Macs'
    /// next encoders read a write made through another texture over the same memory (Q37);
    /// counted. Once the texture is gone the write stays in the shape
    #[test]
    fn a_shapes_write_reaches_a_texture_over_the_buffer_at_its_encoders_end() {
        let mut r = shaped();
        let cache = cache_id(&r);
        let a = texture_image(&mut r, 21, 80, (32, 8));
        over_buffer(&mut r, 30, (32, 8));
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        complete_staged(&r);

        let mark = r.p.call_log().mark();
        write(&mut r, 0x101, 21, (16, 4));
        let calls = r.p.call_log().since(mark);
        let (out, into) = overlaps(&calls, &[a]);
        assert_eq!(out, [(a, texels(32, 8))], "the shape's whole extent");
        assert!(into.is_empty());
        assert_eq!(written_back(&calls), [(a, cache, 0)]);
        let update = first(&calls, "updateFence:");
        let wait = first(&calls, "waitForFence:");
        assert!(update < wait && wait < first(&calls, TO_BUFFER));
        assert_eq!(r.dec.caches().counts().shapes.unshaped_out, 1);
        complete_staged(&r);

        // Once the cache's buffer holds the pages (`!lacks`), an encoder's whole-extent copy into
        // the buffer leaves the shape clean relative to it so the next command buffer does not
        // write the same shape back again.
        use_surfaces(&mut r, 1, 0x102, &[(BLOCK, 0, false)]);
        r.p.world().complete_all(CompleteOn::Caller);

        write(&mut r, 0x103, 21, (16, 4));
        assert_eq!(r.dec.caches().counts().shapes.unshaped_out, 2);
        r.p.world().complete_all(CompleteOn::Caller);

        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x104, &[(BLOCK, 0, false)]);
        let calls = r.p.call_log().since(mark);
        assert!(
            written_back(&calls).is_empty(),
            "whole-out already synced the buffer; no duplicate write-back"
        );
        r.p.world().complete_all(CompleteOn::Caller);

        // The cache is still marked written, so a download copies the buffer into the pages
        // without copying the shape back again.
        let mark = r.p.call_log().mark();
        let downloaded = download(&r, BLOCK);
        let calls = r.p.call_log().since(mark);
        assert!(
            written_back(&calls).is_empty(),
            "still no duplicate write-back"
        );
        assert_eq!(copies(&calls).len(), 1, "buffer still copied out to pages");
        complete_staged(&r);
        assert!(downloaded.load(Ordering::SeqCst));

        destroy(&mut r, 30);
        let mark = r.p.call_log().mark();
        write(&mut r, 0x105, 21, (16, 4));
        let calls = r.p.call_log().since(mark);
        assert!(
            overlaps(&calls, &[a]).0.is_empty(),
            "no texture over the buffer"
        );
        assert_eq!(r.dec.caches().counts().shapes.unshaped_out, 2);
    }

    /// A storage shape stays dirty though its encoder's end copied its whole extent into the
    /// buffer: a shader may write it again in the command buffer through an argument buffer, which
    /// no walk sees, and the next copy into the buffer takes that write too.
    #[test]
    fn a_storage_shape_copied_whole_into_the_buffer_stays_dirty() {
        let mut r = shaped();
        let cache = cache_id(&r);
        let a = texture_as_image(&mut r, 21, 80, (32, 8), 0x2);
        over_buffer(&mut r, 30, (32, 8));
        // The first write's copy and the use after it leave the buffer with the pages' bytes: one
        // that lacks them keeps any shape dirty, a plain one too.
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        write(&mut r, 0x101, 21, (16, 4));
        complete_staged(&r);
        use_surfaces(&mut r, 1, 0x102, &[(BLOCK, 0, false)]);
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(!r.dec.caches().lacks(BLOCK));

        write(&mut r, 0x103, 21, (16, 4));
        assert_eq!(r.dec.caches().counts().shapes.unshaped_out, 2);
        r.p.world().complete_all(CompleteOn::Caller);

        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x104, &[(BLOCK, 0, false)]);
        let calls = r.p.call_log().since(mark);
        assert_eq!(written_back(&calls), [(a, cache, 0)]);
        r.p.world().complete_all(CompleteOn::Caller);
    }

    /// A rig whose cache's buffer holds its pages and has a texture over it, with a shape over
    /// texture 21, which a command buffer's encoder copies whole into the buffer as it writes it.
    fn shaped_in_buffer() -> Rig {
        let mut r = shaped_staged();
        texture_image(&mut r, 21, 80, (32, 8));
        over_buffer(&mut r, 30, (32, 8));
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        write(&mut r, 0x101, 21, (16, 4));
        complete_staged(&r);
        use_surfaces(&mut r, 1, 0x102, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        assert!(!r.dec.caches().lacks(BLOCK));
        r
    }

    /// A command buffer of a second queue writes the shape of [`shaped_in_buffer`] behind a copy
    /// of the cache that waits for one of a first queue, whose finish has the copy made: before
    /// the writer finishes, or, where `writer_first`, after. The copy is a fill for the writer's
    /// use, of a newer generation, or the download `before` asks once the first command buffer
    /// has begun. The bytes a staged download then copies out of the cache, each by (offset,
    /// length).
    fn written_behind_a_copy(
        writer_first: bool,
        generation: u64,
        before: impl FnOnce(&Rig),
    ) -> Vec<(u64, u64)> {
        let r = shaped_in_buffer();
        let cache = cache_id(&r);
        let queue = r.device.new_command_queue().unwrap();
        let other = r.device.new_command_queue().unwrap();
        let writes = |generation| {
            [RgfxOpSurfaceUse {
                flags: RGFX_SURFACE_USE_WRITES,
                ..reading(BLOCK, generation)[0]
            }]
        };
        let caches = &r.dec.surface_caches;
        let first = queue.command_buffer().unwrap();
        let (_, first_uses) = caches
            .before(&r.device, &first, &writes(0), &NO_REACH)
            .unwrap();
        before(&r);
        let writer = other.command_buffer().unwrap();
        let (waits, writer_uses) = caches
            .before(&r.device, &writer, &writes(generation), &NO_REACH)
            .unwrap();
        assert!(waits, "the writer's work follows the copy on the GPU");
        let mut writer_uses = writer_uses.unwrap();
        let shape = {
            let entry = r.dec.entry(21).unwrap();
            entry.shape.as_ref().unwrap().reference.clone_ref()
        };
        let written = [(BLOCK, shape.clone_ref())];
        let (failure, in_buffer) = caches.reconcile_shapes(&writer, &written, &[]);
        assert_eq!(failure, surface_cache::Failure::None);
        assert_eq!(in_buffer, [(BLOCK, shape.id())]);
        writer_uses.saw_shapes_written(written);
        writer_uses.saw_shapes_in_buffer(in_buffer);

        let mut finishes = [(1, first, first_uses.unwrap()), (2, writer, writer_uses)];
        if writer_first {
            finishes.reverse();
        }
        for (queue, cb, uses) in finishes {
            caches
                .finish(&r.device, queue, &cb, uses, || cb.commit())
                .unwrap();
            if !writer_first {
                complete_staged(&r);
            }
        }
        complete_staged(&r);

        let (back, out) = staged_download(&r, cache, 0x33);
        assert!(back.is_empty(), "the buffer has the shape's write already");
        let copied = out.iter().map(|&(_, from, _, length)| (from, length));
        copied.collect()
    }

    /// A shape's write that its encoder's end copied into the cache's buffer goes out with the
    /// next download, though a fill or a download asked before its command buffer was made during
    /// its walk, or after its finish, and emptied the record of what the buffer holds past the
    /// pages.
    #[test]
    fn a_copy_asked_before_a_writer_leaves_its_write_for_the_next_download() {
        let shape = [(0, 1024)];
        let download = |r: &Rig| {
            let done = download(r, BLOCK);
            assert!(!done.load(Ordering::SeqCst), "it waits for the first");
        };
        for writer_first in [false, true] {
            let fill = written_behind_a_copy(writer_first, 1, |_| ());
            assert_eq!(fill, shape, "a fill, the writer first: {writer_first}");
            let out = written_behind_a_copy(writer_first, 0, download);
            assert_eq!(out, shape, "a download, the writer first: {writer_first}");
        }
    }

    /// A download copies such a write out once: the next one finds nothing to copy.
    #[test]
    fn a_shapes_write_in_the_buffer_goes_out_once() {
        let mut r = shaped_in_buffer();
        let cache = cache_id(&r);
        staged_download(&r, cache, 0x22);
        write(&mut r, 0x103, 21, (16, 4));
        complete_staged(&r);
        let (back, out) = staged_download(&r, cache, 0x33);
        assert!(back.is_empty());
        let copied: Vec<_> = (out.iter()).map(|c| (c.1, c.3)).collect();
        assert_eq!(copied, [(0, 1024)], "the shape's bytes alone");
        assert_eq!(staged_download(&r, cache, 0x44), (vec![], vec![]));
    }

    /// While a texture over the cache's buffer itself lives, a command buffer that uses the cache
    /// has the dirty shapes copied into the buffer before it runs, as a video one does, so its
    /// reads through that texture see their writes: here a write no encoder's end copied, one the
    /// walk did not see, taken as the block's one storage shape's
    #[test]
    fn a_dirty_shape_goes_into_the_buffer_before_a_buffer_a_texture_lies_over() {
        let mut r = shaped();
        let cache = cache_id(&r);
        let a = texture_as_image(&mut r, 21, 80, (32, 8), 0x2);
        over_buffer(&mut r, 30, (32, 8));
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        writes_unseen(&mut r);
        assert_eq!(r.dec.caches().counts().shapes.unseen_taken, 1);

        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x102, &[(BLOCK, 0, false)]);
        let calls = r.p.call_log().since(mark);
        assert_eq!(written_back(&calls), [(a, cache, 0)]);
        complete_staged(&r);

        // Clean now: the next command buffer copies nothing.
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x103, &[(BLOCK, 0, false)]);
        let calls = r.p.call_log().since(mark);
        assert!(written_back(&calls).is_empty());
    }

    /// A write through a texture over the cache's buffer itself reaches the shapes over the bytes
    /// it covers at the end of its encoder, after the writers' fence: each a guest texture
    /// references takes the buffer's bytes there, counted, and an unreferenced one that holds no
    /// write of its own goes, so the next encoder reads the write through any texture over the
    /// plane (Q37). An encoder that only reads through it copies nothing
    #[test]
    fn a_write_through_a_texture_over_the_buffer_reaches_the_shapes_at_its_encoders_end() {
        let mut r = shaped();
        let cache = cache_id(&r);
        let a = texture_image(&mut r, 21, 80, (32, 8));
        let gone = texture_image(&mut r, 22, 80, (16, 4));
        over_buffer(&mut r, 30, (32, 8));
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        destroy(&mut r, 22);
        complete_staged(&r);

        let mark = r.p.call_log().mark();
        write(&mut r, 0x101, 30, (32, 8));
        let calls = r.p.call_log().since(mark);
        let filled: Vec<_> = (fills(&calls).into_iter())
            .filter(|f| [a, gone].contains(&f.2))
            .collect();
        assert_eq!(filled, [(cache, 0, a)]);
        let update = first(&calls, "updateFence:");
        let wait = first(&calls, "waitForFence:");
        let into_a = (calls.iter())
            .position(|c| c.sel == FILL && c.args[5].as_obj().is_some_and(|o| o.0 == a))
            .unwrap();
        assert!(update < wait && wait < into_a);
        let counts = r.dec.caches().counts().shapes;
        assert_eq!((counts.unshaped_in, counts.overlap_dropped), (1, 1));
        complete_staged(&r);

        // A read through it: a copy out of it into the source buffer.
        let mark = r.p.call_log().mark();
        blit_with(&mut r, 0x102, false, read_op(30, (32, 8)));
        let calls = r.p.call_log().since(mark);
        assert!(fills(&calls).iter().all(|f| f.2 != a));
        assert_eq!(r.dec.caches().counts().shapes.unshaped_in, 1);
    }

    /// A blit op that copies texture `obj_id` of `size` into buffer [`SOURCE`].
    fn read_op(obj_id: u64, size: (u32, u32)) -> (u16, Vec<u8>) {
        use reims_vgpu_graphics::ops::blit::{
            RGFX_OP_BLIT_COPY_TEXTURE_TO_BUFFER, RgfxBlitOpCopyTextureToBuffer,
        };
        use zerocopy::IntoBytes as _;
        let (width, height) = (u64::from(size.0), u64::from(size.1));
        let m = RgfxBlitOpCopyTextureToBuffer {
            source_texture_obj_id: obj_id,
            destination_buffer_obj_id: SOURCE,
            destination_bytes_per_row: width * 4,
            destination_bytes_per_image: width * height * 4,
            source_size_width: width,
            source_size_height: height,
            source_size_depth: 1,
            ..RgfxBlitOpCopyTextureToBuffer::default()
        };
        (RGFX_OP_BLIT_COPY_TEXTURE_TO_BUFFER, m.as_bytes().to_vec())
    }

    /// A command buffer whose work is video alone reads and writes the buffer, not the shapes'
    /// images: a dirty shape is copied into the buffer before it runs, and after it, where it may
    /// write the cache, every shape owes a fill, which the next command buffer that names the
    /// block makes, counted. A command buffer of other work that writes the cache unseen leaves
    /// the shapes as they were, counted.
    #[test]
    fn a_video_buffer_has_shapes_written_back_before_it_and_filled_after() {
        use super::super::surface_cache::Reach;
        let mut r = shaped();
        let cache = cache_id(&r);
        let image = texture_image(&mut r, 21, 80, (32, 8));
        write(&mut r, 0x100, 21, (32, 8));
        complete_staged(&r);
        let writes = [RgfxOpSurfaceUse {
            flags: RGFX_SURFACE_USE_WRITES,
            ..reading(BLOCK, 0)[0]
        }];
        let queue = r.device.new_command_queue().unwrap();
        let run = |r: &mut Rig, reach: &Reach| {
            let cb = queue.command_buffer().unwrap();
            let mark = r.p.call_log().mark();
            let (_, uses) = (r.dec.surface_caches)
                .before(&r.device, &cb, &writes, reach)
                .unwrap();
            let calls = r.p.call_log().since(mark);
            (r.dec.surface_caches)
                .finish(&r.device, 1, &cb, uses.unwrap(), || cb.commit())
                .unwrap();
            complete_staged(r);
            calls
        };
        let video = Reach {
            video: true,
            ..Reach::default()
        };
        let calls = run(&mut r, &video);
        assert_eq!(written_back(&calls), [(image, cache, 0)], "before it");
        assert!(fills(&calls).is_empty());
        let counts = r.dec.caches().counts().shapes;
        assert_eq!((counts.video_owed, counts.unseen), (1, 0));
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 0, false)]);
        let calls = r.p.call_log().since(mark);
        assert_eq!(
            fills(&calls),
            [(cache, 0, image)],
            "the picture into the shape"
        );
        assert!(written_back(&calls).is_empty());
        complete_staged(&r);

        let work = Reach {
            work: true,
            ..video
        };
        let calls = run(&mut r, &work);
        assert!(written_back(&calls).is_empty() && fills(&calls).is_empty());
        let counts = r.dec.caches().counts().shapes;
        assert_eq!((counts.video_owed, counts.unseen), (1, 1));
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x102, &[(BLOCK, 0, false)]);
        assert!(
            fills(&r.p.call_log().since(mark)).is_empty(),
            "nothing owed"
        );
    }

    /// A command buffer whose video op names a cache's buffer (`Reach::named`, a decode's or an
    /// encode's) while the buffer lacks the pages its shapes took makes the buffer's memory at
    /// its begin, the caches' lock let go of, and copies the pages into it before the op, counted
    /// among the buffers that took them for a texture or a video op: the op reads the surface,
    /// and no command reads the make's zeros
    #[test]
    fn a_video_op_naming_a_buffer_that_lacks_the_pages_takes_them_at_its_begin() {
        use super::super::surface_cache::Reach;
        use reims_vgpu_vulkan::core::testkit::impls::resource::MAKE_MEMORY;
        for encoded in [false, true] {
            let mut r = shaped();
            let cache = cache_id(&r);
            texture_image(&mut r, 21, 80, (32, 8));
            use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
            complete_staged(&r);
            assert_eq!(r.p.call_log().count(MAKE_MEMORY), 0, "filled straight");
            let reach = Reach {
                video: true,
                named: vec![(BLOCK, encoded)],
                ..Reach::default()
            };
            let queue = r.device.new_command_queue().unwrap();
            let cb = queue.command_buffer().unwrap();
            let mark = r.p.call_log().mark();
            let (_, uses) = (r.dec.surface_caches)
                .before(&r.device, &cb, &reading(BLOCK, 0), &reach)
                .unwrap();
            let calls = r.p.call_log().since(mark);
            assert_eq!(ways(&calls, cache), ["in"], "encoded {encoded}");
            assert!(
                first(&calls, MAKE_MEMORY) < first(&calls, BUFFER_COPY),
                "made first"
            );
            let counts = r.dec.caches().counts();
            assert_eq!((counts.buffer_refills, counts.buffer_refills_named), (1, 1));
            (r.dec.surface_caches)
                .finish(&r.device, 1, &cb, uses.unwrap(), || cb.commit())
                .unwrap();
            complete_staged(&r);
            assert_eq!(r.dec.caches().counts().lacking_named, 0);
            assert_eq!(r.p.call_log().count(MAKE_MEMORY), 1);
        }
    }

    /// NV12's planes as CoreVideo lays them in four pages, luma from 0x20 and chroma after its
    /// rows: as the kext lays them out, and as a decode writes them whole.
    #[cfg(unix)]
    fn nv12_planes() -> [PagesPlane; 2] {
        let luma = PagesPlane {
            offset: 0x20,
            bytes_per_row: 512,
            row_bytes: 480,
            rows: 16,
        };
        let chroma = PagesPlane {
            offset: 0x20 + 16 * 512,
            rows: 8,
            ..luma
        };
        [luma, chroma]
    }

    /// [`shaped`]'s rig over a cache made for the host's video, a dma-buf of [`nv12_planes`] in
    /// four pages, whose platform makes the planes' surface (`surface_cache::exported`): buffer
    /// 10 is the cache.
    #[cfg(unix)]
    fn video_shaped() -> Rig {
        video_shaped_made().0
    }

    /// [`nv12_planes`] as a `SURFACE_PAGES` lays them out.
    #[cfg(unix)]
    fn nv12_layout() -> reims_vgpu_graphics::wire::RgfxSurfacePagesLayout {
        use reims_vgpu_graphics::wire::{RgfxSurfacePagesLayout, RgfxSurfacePlaneLayout};
        let mut layout = RgfxSurfacePagesLayout {
            plane_count: 2,
            ..Default::default()
        };
        for (laid, plane) in layout.planes.iter_mut().zip(nv12_planes()) {
            *laid = RgfxSurfacePlaneLayout {
                offset: plane.offset,
                bytes_per_row: plane.bytes_per_row,
                row_bytes: plane.row_bytes,
                rows: plane.rows,
            };
        }
        layout
    }

    /// [`video_shaped`], and the images its decoder makes ([`take_shapes`]).
    #[cfg(unix)]
    fn video_shaped_made() -> (Rig, Made) {
        let layout = nv12_layout();
        let mut r = rig(16);
        let page = r.page;
        let made = take_shapes(&r);
        r.dec.set_unified_memory(true);
        r.dec.set_dma_buf_caches();
        let world = Arc::clone(r.p.world());
        world.give_exported_surfaces(true);
        r.dec.hold_resource_ids(0, 1);
        assert_eq!(
            r.pages_cached_laid_out(BLOCK, &[(1, 4)], 4 * page, Some(layout)),
            RGFX_STATUS_OK
        );
        queues(&mut r);
        assert_eq!(r.buffer(10, BLOCK, 4 * page), Ok(()));
        (r, made)
    }

    /// Another cache made for the host's video on [`video_shaped`]'s rig, of the same layout in
    /// pages 5 to 8, at `block`: buffer `buffer` is the cache.
    #[cfg(unix)]
    fn other_video_cache(r: &mut Rig, block: u64, buffer: u64) {
        let page = r.page;
        assert_eq!(
            r.pages_cached_laid_out(block, &[(5, 4)], 4 * page, Some(nv12_layout())),
            RGFX_STATUS_OK
        );
        assert_eq!(r.buffer(buffer, block, 4 * page), Ok(()));
    }

    /// Texture `obj_id` over buffer 10 that shows plane `plane` of [`nv12_planes`] whole
    /// ([`plane_texture_over`]).
    #[cfg(unix)]
    fn plane_texture(r: &mut Rig, obj_id: u64, plane: u32) -> u64 {
        plane_texture_over(r, obj_id, 10, plane)
    }

    /// Texture `obj_id` over buffer `buffer` that shows plane `plane` of [`nv12_planes`] whole,
    /// as a decode's luma (`R8Unorm`) or chroma (`RG8Unorm`) texture: the image of its shape.
    /// The rig's device describes every pixel format with the plane's texel bytes from then on,
    /// where the fake's own answer is four.
    #[cfg(unix)]
    fn plane_texture_over(r: &mut Rig, obj_id: u64, buffer: u64, plane: u32) -> u64 {
        plane_texture_with(r, obj_id, buffer, plane, false)
    }

    /// [`plane_texture_over`], its message carrying the surface's facts where `facts`, as a
    /// decoder's output's texture's does: a decode through it shows the plane whole
    /// (`video::whole_plane`).
    #[cfg(unix)]
    fn plane_texture_with(r: &mut Rig, obj_id: u64, buffer: u64, plane: u32, facts: bool) -> u64 {
        use super::super::surface_cache::tests::with_facts;
        use reims_vgpu_graphics::wire::RgfxTextureFromIOSurface;
        use reims_vgpu_vulkan::core::platform::types::PixelFormatInfo;
        use zerocopy::{FromBytes as _, IntoBytes as _};
        let texel = u64::from(plane + 1);
        let info = PixelFormatInfo {
            name: Some(["MTLPixelFormatR8Unorm", "MTLPixelFormatRG8Unorm"][plane as usize].into()),
            block_bytes: texel,
            block_width: 1,
            block_height: 1,
            block_depth: 1,
            ..PixelFormatInfo::default()
        };
        r.p.script().clear();
        (r.p.script()).always("MTLPixelFormatGetInfoForDevice()", Step::value(info));
        let laid = nv12_planes()[plane as usize];
        let width = laid.row_bytes / texel;
        let format = [10, 30][plane as usize];
        let size = (width as u32, laid.rows as u32);
        let bytes = surface_texture_as(obj_id, buffer, format, size, (1, 0));
        let mut m = RgfxTextureFromIOSurface::read_from_bytes(&bytes).unwrap();
        m.offset = laid.offset;
        m.bytes_per_row = laid.bytes_per_row;
        m.plane = plane;
        let mut message = m.as_bytes().to_vec();
        if facts {
            let [luma, chroma] = nv12_planes();
            let size = (luma.row_bytes as u32, luma.rows as u32);
            message = with_facts(message, size, (chroma.offset, chroma.bytes_per_row));
        }
        let mark = r.p.call_log().mark();
        assert_eq!(r.dec.decode(&r.device, &message).unwrap(), Ok(()));
        views(&r.p.call_log().since(mark))[0].0
    }

    /// The (buffer, image) of each fill of a shape in `calls`.
    #[cfg(unix)]
    fn filled_images(calls: &[Call]) -> Vec<(u64, u64)> {
        fills(calls).into_iter().map(|(b, _, i)| (b, i)).collect()
    }

    /// A render pass begun ([`shapes::fill_clears`]).
    #[cfg(unix)]
    const PASS: &str = "renderCommandEncoderWithDescriptor:";

    /// The argument of each render pass begun in `calls`: the pass.
    #[cfg(unix)]
    fn passes(calls: &[Call]) -> Vec<&Arg> {
        (calls.iter().filter(|c| c.sel == PASS))
            .map(|c| &c.args[0])
            .collect()
    }

    /// The pass that clears `r`'s image `id`, its one colour attachment, to zeros and stores it, as
    /// [`passes`] holds it: `MTLLoadActionClear`, `MTLStoreActionStore`, 0.0 in each channel.
    #[cfg(unix)]
    fn clears(r: &Rig, id: u64) -> Arg {
        use reims_vgpu_vulkan::core::platform::ObjId;
        use reims_vgpu_vulkan::core::platform::values::{AttachmentDesc, RenderPassDesc};
        use reims_vgpu_vulkan::core::testkit::objects::kind;
        let image = r.p.world().find(ObjId(id)).expect("a live object");
        let image = image.cast::<kind::Texture>().expect("a texture");
        let pass: RenderPassDesc<'_, FakePlatform> = RenderPassDesc::of_color(AttachmentDesc {
            load_action: 2,
            store_action: 1,
            clear: ClearColor {
                red: 0.0,
                green: 0.0,
                blue: 0.0,
                alpha: 0.0,
            },
            ..AttachmentDesc::color(&image)
        });
        Arg::val(&pass)
    }

    /// A video cache's planes (`surface_cache::exported`) owe their fill at their make, as any new
    /// shape does: the first texture over either, which makes them, encodes nothing, with no
    /// pass, copy, buffer or commit. A decode that takes the new cache's first fill as met takes
    /// the planes' fills as met too, counted, as its picture lands over them whole: its begin
    /// fills nothing, its op's wait on its thread for the cache's last fill finds none, and its
    /// planes' targets say the fills were taken (`SurfaceTarget::zeros`), for a picture that fails
    /// to land; once its picture is answered, a later decode's targets say none were. The cache's
    /// buffer's memory is never made
    #[cfg(unix)]
    #[test]
    fn a_decode_takes_a_new_video_caches_planes_fills_as_met() {
        use super::super::surface_cache::Reach;
        use reims_vgpu_vulkan::core::platform::os::clock::MonoTime;
        use reims_vgpu_vulkan::core::testkit::impls::device::EXPORTED_SURFACE_PLANE;
        let mut r = video_shaped();
        let cache = cache_id(&r);
        let mark = r.p.call_log().mark();
        let luma = plane_texture(&mut r, 21, 0);
        let calls = r.p.call_log().since(mark);
        let sels: Vec<&str> = calls.iter().map(|c| c.sel).collect();
        let surfaces = sels
            .iter()
            .filter(|&&s| s == EXPORTED_SURFACE_PLANE)
            .count();
        assert_eq!(surfaces, 2, "the surface's planes: {sels:?}");
        assert!(passes(&calls).is_empty(), "no clear: {sels:?}");
        assert!(fills(&calls).is_empty(), "no copy into them");
        assert!(
            !sels.contains(&"newBufferWithLength:options:"),
            "no buffer made: {sels:?}"
        );
        assert!(!sels.contains(&"commit"), "nothing committed: {sels:?}");
        let counts = r.dec.caches().counts().shapes;
        assert_eq!(
            (
                counts.plane_fills,
                counts.zero_cleared,
                counts.plane_fills_taken
            ),
            (0, 0, 0)
        );
        assert_eq!(counts.surfaces, 1, "a surface in place is kept");
        let mark = r.p.call_log().mark();
        let chroma = plane_texture(&mut r, 22, 1);
        assert_ne!(chroma, luma, "the chroma plane's image");
        assert!(fills(&r.p.call_log().since(mark)).is_empty());

        let queue = r.device.new_command_queue().unwrap();
        let cb = queue.command_buffer().unwrap();
        let decode = Reach {
            video: true,
            decoded: vec![(BLOCK, nv12_planes())],
            ..Reach::default()
        };
        let writes = [RgfxOpSurfaceUse {
            flags: RGFX_SURFACE_USE_WRITES,
            ..reading(BLOCK, 0)[0]
        }];
        let mark = r.p.call_log().mark();
        let (_, uses) = (r.dec.surface_caches)
            .before(&r.device, &cb, &writes, &decode)
            .unwrap();
        let calls = r.p.call_log().since(mark);
        assert!(fills(&calls).is_empty(), "none at the decode's begin");
        assert!(copies(&calls).is_empty(), "the decode takes the first fill");
        assert!(passes(&calls).is_empty(), "no clear at the decode's begin");
        let counts = r.dec.caches().counts().shapes;
        assert_eq!((counts.plane_fills_taken, counts.plane_fills), (2, 0));
        // The decode op, on its thread.
        let mut short = || true;
        let now = || MonoTime::from_nanos(0);
        assert!(
            r.dec
                .surface_caches
                .wait_filled(BLOCK, u64::MAX, &mut short, &now),
            "no fill to wait for"
        );
        assert_eq!(r.dec.caches().counts().shapes.video_fill_waits, 0);
        let targets = (r.dec.surface_caches.surface_targets(BLOCK)).expect("the planes");
        assert!(targets.iter().all(|t| t.zeros), "the fills taken");
        (r.dec.surface_caches)
            .decoded(Some(&r.device), BLOCK, true)
            .unwrap();
        (r.dec.surface_caches)
            .finish(&r.device, 1, &cb, uses.unwrap(), || cb.commit())
            .unwrap();
        complete_staged(&r);
        let targets = (r.dec.surface_caches.surface_targets(BLOCK)).expect("the planes");
        assert!(targets.iter().all(|t| !t.zeros), "a later decode's");
        let calls = r.p.call_log().since(0);
        assert_eq!(
            zeros_into(&calls, cache),
            0,
            "no zeros of the cache's buffer"
        );
        let memory = (r.dec.caches().buffer(BLOCK)).is_some_and(|b| b.memory_made());
        assert!(!memory, "the cache's buffer holds no memory");
        let counts = r.dec.caches().counts();
        assert_eq!(counts.decode_firsts, 1, "the decode took the first fill");
        assert_eq!(counts.shapes.plane_fills, 0, "none at a later use");
    }

    /// A video cache's surface the platform made in its copy form (`surface_cache::exported`),
    /// each plane its copy over a buffer of an exported block, is kept as one in place is: its
    /// planes are the cache's plane shapes, made of no image of the decoder's own, and a decode
    /// into them is given them, so the host's video writes the block. A second cache of the same
    /// description asks for a surface of its own
    #[cfg(unix)]
    #[test]
    fn a_video_caches_surface_in_the_copy_form_is_kept() {
        use reims_vgpu_vulkan::core::testkit::impls::device::EXPORTED_SURFACE_PLANE;
        const OTHER: u64 = BLOCK + 0x4000;
        let (mut r, made) = video_shaped_made();
        r.p.world().copy_exported_surfaces(true);
        let surface_planes = |calls: &[Call]| {
            (calls.iter())
                .filter(|c| c.sel == EXPORTED_SURFACE_PLANE)
                .count()
        };
        let mark = r.p.call_log().mark();
        let luma = plane_texture(&mut r, 21, 0);
        let chroma = plane_texture(&mut r, 22, 1);
        assert_eq!(
            surface_planes(&r.p.call_log().since(mark)),
            2,
            "the surface was made once"
        );
        assert_ne!(chroma, luma);
        assert!(made.lock().is_empty(), "no image of the decoder's own");
        assert!(
            r.dec.surface_caches.surface_targets(BLOCK).is_some(),
            "a decode lands in the surface's planes"
        );

        other_video_cache(&mut r, OTHER, 11);
        let mark = r.p.call_log().mark();
        plane_texture_over(&mut r, 23, 11, 0);
        assert_eq!(
            surface_planes(&r.p.call_log().since(mark)),
            2,
            "the second cache's surface was made"
        );
        assert!(made.lock().is_empty(), "no image of the decoder's own");
        let counts = r.dec.caches().counts().shapes;
        assert_eq!(
            (counts.surfaces, counts.planes_made, counts.surfaces_refused),
            (2, 4, 0)
        );
        assert!(r.dec.surface_caches.surface_targets(OTHER).is_some());
    }

    /// Where a frame lies that the guest lent the host's encoder of [`BLOCK`]'s surface, its planes
    /// at `planes` ([`super::super::surface_cache::Caches::lent_frame`]): the images it is read in,
    /// none where that is its pages.
    #[cfg(unix)]
    fn lent_in(r: &Rig, planes: [PagesPlane; 2]) -> Option<Vec<u64>> {
        let length = planes[1].end()?;
        lent_of(r, length, planes)
    }

    /// [`lent_in`], the guest naming the surface `length` bytes.
    #[cfg(unix)]
    fn lent_of(r: &Rig, length: u64, planes: [PagesPlane; 2]) -> Option<Vec<u64>> {
        lent_at(r, 1, length, planes)
    }

    /// [`lent_of`] a surface whose pages start at the guest's RAM's page `page`: [`BLOCK`]'s at 1.
    #[cfg(unix)]
    fn lent_at(r: &Rig, page: u64, length: u64, planes: [PagesPlane; 2]) -> Option<Vec<u64>> {
        lent_over(r, &[(page, length)], length, planes)
    }

    /// [`lent_of`] a surface in the runs `runs` of the guest's RAM, each from a page of it, and its
    /// bytes.
    #[cfg(unix)]
    fn lent_over(
        r: &Rig,
        runs: &[(u64, u64)],
        length: u64,
        planes: [PagesPlane; 2],
    ) -> Option<Vec<u64>> {
        use super::super::surface_cache::LentFrame;
        use super::super::surface_pages::tests::RAM;
        let runs: Vec<(u64, u64)> = (runs.iter())
            .map(|&(page, bytes)| (RAM + page * r.page, bytes))
            .collect();
        let frame = (r.dec.lent_views()).frame(BLOCK, (&runs, length), planes)?;
        Some(match frame {
            LentFrame::Pages => Vec::new(),
            LentFrame::Cache(planes) => planes.iter().map(|p| p.image.id().0).collect(),
        })
    }

    /// A frame the GPU wrote and the guest lends the host's encoder is read in the images of its
    /// planes, nothing copied for it, and the cache stays written: the next lock's download takes
    /// it into the pages. One that a fill from the pages is on its way into, or of a plane no shape
    /// holds whole, is not read there: the guest has the pages take it (`surface_cache`'s module
    /// doc, "Frames lent to the host's encoder").
    #[cfg(unix)]
    #[test]
    fn a_frame_lent_the_encoder_is_read_in_its_planes_images() {
        let mut r = video_shaped();
        let planes = nv12_planes();
        let images = [plane_texture(&mut r, 21, 0), plane_texture(&mut r, 22, 1)];
        write(&mut r, 0x100, 21, (480, 16));
        write(&mut r, 0x101, 22, (240, 8));
        complete_staged(&r);

        let mark = r.p.call_log().mark();
        assert_eq!(lent_in(&r, planes), Some(images.to_vec()));
        let [luma, chroma] = planes;
        for other in [
            PagesPlane {
                offset: chroma.offset + 512,
                ..chroma
            },
            PagesPlane {
                bytes_per_row: 1024,
                ..chroma
            },
            PagesPlane { rows: 9, ..chroma },
            PagesPlane {
                row_bytes: 512,
                ..chroma
            },
        ] {
            assert_eq!(lent_in(&r, [luma, other]), None, "{other:?}");
        }
        assert!(r.p.call_log().since(mark).is_empty(), "nothing copied");

        let mark = r.p.call_log().mark();
        let done = download(&r, BLOCK);
        let back: Vec<u64> = (written_back(&r.p.call_log().since(mark)).iter())
            .map(|w| w.0)
            .collect();
        assert_eq!(back, images, "both planes' writes go out");
        complete_staged(&r);
        assert!(done.load(Ordering::SeqCst));

        // The CPU writes the next frame, which a use fills the cache from.
        use_surfaces(&mut r, 1, 0x102, &[(BLOCK, 2, false)]);
        assert_eq!(lent_in(&r, planes), None, "not while it is filled");
        complete_staged(&r);
        assert_eq!(lent_in(&r, planes), Some(images.to_vec()));
    }

    /// The length a guest lends a surface by sizes the buffer its frame is copied into, and the
    /// planes say where in it: one longer than the cache, or a plane past it, is not read in the
    /// cache, though an image holds each plane.
    #[cfg(unix)]
    #[test]
    fn a_frame_lent_past_its_cache_is_not_read_there() {
        let mut r = video_shaped();
        let planes = nv12_planes();
        let images = [plane_texture(&mut r, 21, 0), plane_texture(&mut r, 22, 1)];
        write(&mut r, 0x100, 21, (480, 16));
        write(&mut r, 0x101, 22, (240, 8));
        complete_staged(&r);
        let (end, cache) = (planes[1].end().unwrap(), 4 * r.page);
        for (length, read) in [
            (end, true),
            (cache, true),
            (end - 1, false),
            (0, false),
            (cache + 1, false),
            (u64::MAX, false),
        ] {
            let lent = lent_of(&r, length, planes);
            assert_eq!(lent, read.then(|| images.to_vec()), "{length} bytes");
        }
    }

    /// A block that was let go of since the guest named it, and taken for another surface, holds that
    /// one's picture, which has other pages than the surface lent, though the first may be the same:
    /// it is not read for it. One of the same pages is, however many runs name them.
    #[cfg(unix)]
    #[test]
    fn a_frame_is_not_read_in_the_cache_of_another_surface() {
        let mut r = video_shaped();
        let planes = nv12_planes();
        let images = [plane_texture(&mut r, 21, 0), plane_texture(&mut r, 22, 1)];
        write(&mut r, 0x100, 21, (480, 16));
        write(&mut r, 0x101, 22, (240, 8));
        complete_staged(&r);
        let length = 4 * r.page;
        assert_eq!(lent_at(&r, 1, length, planes), Some(images.to_vec()));
        assert_eq!(lent_at(&r, 5, length, planes), None, "another surface's");
        let (one, two, three) = (r.page, 2 * r.page, 3 * r.page);
        let cases: [(&[(u64, u64)], bool); 7] = [
            (&[(1, one), (2, three)], true),
            (&[(1, one), (2, one), (3, one), (4, one)], true),
            // The same first page, and another later one.
            (&[(1, one), (6, three)], false),
            (&[(1, three), (5, one)], false),
            (&[(1, one), (3, one), (2, one), (4, one)], false),
            (&[(1, two), (4, one), (3, one)], false),
            // The same pages, but fewer than the surface's bytes.
            (&[(1, three)], false),
        ];
        for (runs, read) in cases {
            let lent = lent_over(&r, runs, length, planes);
            assert_eq!(lent, read.then(|| images.to_vec()), "{runs:?}");
        }
        let outside = r
            .dec
            .lent_views()
            .frame(BLOCK, (&[(0, length)], length), planes);
        assert!(outside.is_none(), "pages outside the guest's RAM");
        assert!((r.dec.lent_views().frame(BLOCK, (&[], length), planes)).is_none());
    }

    /// A frame the GPU wrote through an image in place over the pages is lent the host's encoder
    /// there, where it lies (`shapes`, "In place").
    #[cfg(unix)]
    #[test]
    fn a_frame_written_in_place_is_lent_in_its_pages() {
        let mut r = shaped_staged();
        in_place(&r, |_| None);
        writable_at(&mut r, 25, 0);
        shader_writes(&mut r, 0x100, 25);
        complete_staged(&r);
        // Planes in the surface's two pages, of whatever size the host's are.
        let luma = PagesPlane {
            offset: 0,
            bytes_per_row: 128,
            row_bytes: 128,
            rows: 8,
        };
        let chroma = PagesPlane {
            offset: 1024,
            rows: 4,
            ..luma
        };
        assert_eq!(lent_in(&r, [luma, chroma]), Some(Vec::new()));
    }

    /// The planes of a recording on an RTX 3090 (job 81235, a macOS 26.7.2 guest's screen
    /// recording, 2026-12-02): a 3648x2038 NV12 picture, its luma 3648x2038 `R8` and its chroma
    /// 1824x1019 `RG8`, each row 3648 bytes, the planes' rows allocated to 2048 and 1024, the
    /// chroma's from the luma's 2048th row.
    #[cfg(unix)]
    fn recording_planes() -> [PagesPlane; 2] {
        let luma = PagesPlane {
            offset: 0,
            bytes_per_row: 3648,
            row_bytes: 3648,
            rows: 2038,
        };
        let chroma = PagesPlane {
            offset: 3648 * 2048,
            rows: 1019,
            ..luma
        };
        [luma, chroma]
    }

    /// [`shaped`]'s rig over a cache made exportable for the host's video (NVDEC's and NVENC's,
    /// an opaque fd), laid out as [`recording_planes`], whose platform makes the planes' surface:
    /// buffer 10 is the cache; and the images its decoder makes ([`take_shapes`]).
    #[cfg(unix)]
    fn recording_shaped() -> (Rig, Made) {
        use reims_vgpu_graphics::wire::{
            RGFX_SURFACE_PAGES_CACHED, RgfxSurfacePagesLayout, RgfxSurfacePlaneLayout,
        };
        let mut layout = RgfxSurfacePagesLayout {
            plane_count: 2,
            ..Default::default()
        };
        for (laid, plane) in layout.planes.iter_mut().zip(recording_planes()) {
            *laid = RgfxSurfacePlaneLayout {
                offset: plane.offset,
                bytes_per_row: plane.bytes_per_row,
                row_bytes: plane.row_bytes,
                rows: plane.rows,
            };
        }
        let page = rig(1).page;
        let pages = (3648_u64 * (2048 + 1024)).div_ceil(page);
        let mut r = rig(pages + 1);
        let made = take_shapes(&r);
        r.dec.set_exportable_caches(CacheImports::Surfaces);
        r.p.world().give_exported_surfaces(true);
        r.dec.hold_resource_ids(0, 1);
        let flags = RGFX_SURFACE_PAGES_CACHED;
        let length = pages * page;
        let answer = r.pages_laid_out(BLOCK, 0, &[(1, pages)], length, flags, Some(layout));
        assert_eq!(answer, RGFX_STATUS_OK);
        queues(&mut r);
        assert_eq!(r.buffer(10, BLOCK, length), Ok(()));
        (r, made)
    }

    /// Texture `obj_id` over buffer 10 that shows plane `plane` of [`recording_planes`] whole in
    /// pixel format `format` (named `name`), declaring `usage`: the image its view is of. The
    /// rig's device describes every pixel format with the plane's texel bytes from then on.
    #[cfg(unix)]
    fn recording_texture(
        r: &mut Rig,
        obj_id: u64,
        plane: u32,
        format: (u32, &str),
        usage: u32,
    ) -> u64 {
        laid_texture(r, &recording_planes(), obj_id, plane, format, usage)
    }

    /// [`recording_texture`] over plane `plane` of `planes`, buffer 10's layout.
    #[cfg(unix)]
    fn laid_texture(
        r: &mut Rig,
        planes: &[PagesPlane; 2],
        obj_id: u64,
        plane: u32,
        (format, name): (u32, &str),
        usage: u32,
    ) -> u64 {
        use reims_vgpu_graphics::wire::RgfxTextureFromIOSurface;
        use reims_vgpu_vulkan::core::platform::types::PixelFormatInfo;
        use zerocopy::{FromBytes as _, IntoBytes as _};
        let texel = u64::from(plane + 1);
        let info = PixelFormatInfo {
            name: Some(name.into()),
            block_bytes: texel,
            block_width: 1,
            block_height: 1,
            block_depth: 1,
            ..PixelFormatInfo::default()
        };
        r.p.script().clear();
        (r.p.script()).always("MTLPixelFormatGetInfoForDevice()", Step::value(info));
        let laid = planes[plane as usize];
        let size = ((laid.row_bytes / texel) as u32, laid.rows as u32);
        let bytes = surface_texture_as(obj_id, 10, format, size, (usage, 0));
        let mut m = RgfxTextureFromIOSurface::read_from_bytes(&bytes).unwrap();
        m.offset = laid.offset;
        m.bytes_per_row = laid.bytes_per_row;
        m.plane = plane;
        let mark = r.p.call_log().mark();
        assert_eq!(r.dec.decode(&r.device, m.as_bytes()).unwrap(), Ok(()));
        views(&r.p.call_log().since(mark))[0].0
    }

    /// A video cache's surface's planes are asked writable (`ShaderRead | ShaderWrite |
    /// RenderTarget | PixelFormatView`), and a texture over a plane whole that writes it in a
    /// format of the plane's texel size, as a recording's colour conversion writes its NV12
    /// through `R8Uint` and `RG8Uint` textures, is a view of the plane's image, as a texture that
    /// only reads it is: the decoder makes no image of its own, so no shape lies beside the plane
    /// and no copy between two follows a write. A writer that comes before any reader makes the
    /// surface. A write through it leaves the plane dirty, so a download writes the plane back. A
    /// texture that declares `ShaderAtomic`, which the planes are not asked, takes the storage
    /// shape of its extent still
    #[cfg(unix)]
    #[test]
    fn a_write_texture_over_a_video_plane_is_a_view_of_the_plane() {
        use reims_vgpu_vulkan::core::testkit::impls::device::EXPORTED_SURFACE_PLANE;
        const R8_UNORM: (u32, &str) = (10, "MTLPixelFormatR8Unorm");
        const R8_UINT: (u32, &str) = (13, "MTLPixelFormatR8Uint");
        const RG8_UNORM: (u32, &str) = (30, "MTLPixelFormatRG8Unorm");
        const RG8_UINT: (u32, &str) = (33, "MTLPixelFormatRG8Uint");
        const RG8_SINT: (u32, &str) = (34, "MTLPixelFormatRG8Sint");
        let (mut r, made) = recording_shaped();
        let cache = cache_id(&r);

        // The writer first (`ShaderRead | ShaderWrite | RenderTarget`): the surface is made,
        // its planes asked writable.
        let mark = r.p.call_log().mark();
        let luma_writer = recording_texture(&mut r, 21, 0, R8_UINT, 0x7);
        let asked: Vec<Vec<u64>> = (r.p.call_log().since(mark).iter())
            .filter(|c| c.sel == EXPORTED_SURFACE_PLANE)
            .map(|c| c.args.iter().map(|a| a.as_u64().unwrap_or(0)).collect())
            .collect();
        assert_eq!(
            asked,
            [vec![10, 3648, 2038, 0x17], vec![30, 1824, 1019, 0x17]],
            "the planes, of R8Unorm and RG8Unorm, asked writable"
        );
        let luma = recording_texture(&mut r, 22, 0, R8_UNORM, 0x1);
        assert_eq!(luma_writer, luma, "the writer is a view of the luma plane");
        let chroma = recording_texture(&mut r, 23, 1, RG8_UNORM, 0x1);
        let chroma_writer = recording_texture(&mut r, 24, 1, RG8_UINT, 0x2);
        assert_eq!(
            chroma_writer, chroma,
            "the writer is a view of the chroma plane"
        );
        assert_ne!(chroma, luma);
        assert!(made.lock().is_empty(), "no image of the decoder's own");
        let counts = r.dec.caches().counts().shapes;
        assert_eq!(
            (counts.surfaces, counts.planes_made, counts.order_case),
            (1, 2, 0)
        );

        // A write through the luma writer lands in the plane: no copy into another shape.
        write(&mut r, 0x101, 21, (64, 16));
        let counts = r.dec.caches().counts().shapes;
        assert_eq!((counts.order_copies, counts.overlap_copies), (0, 0));
        complete_staged(&r);
        let mark = r.p.call_log().mark();
        let downloaded = download(&r, BLOCK);
        let calls = r.p.call_log().since(mark);
        assert_eq!(
            written_back(&calls),
            [(luma, cache, 0)],
            "the luma plane is dirty"
        );
        complete_staged(&r);
        assert!(downloaded.load(Ordering::SeqCst));

        // `ShaderWrite | ShaderAtomic`: the storage shape of the chroma plane's extent, of the
        // Unknown usage, beside the plane.
        let atomic = recording_texture(&mut r, 25, 1, RG8_SINT, 0x22);
        assert_ne!(atomic, chroma, "a storage shape's image");
        assert_eq!(
            made.lock().as_slice(),
            [(34, 0)],
            "the storage shape's image"
        );
        assert_eq!(r.dec.caches().counts().shapes.order_case, 1);
    }

    /// A write through a storage shape beside a video plane that no texture references and nothing
    /// wrote reaches the plane too, as a plane shape always takes its plane's writes: the
    /// writer's encoder updates the writers' fence, which the copy into the plane waits for
    /// (rule 1, [`a_write_through_one_shape_reaches_its_planes_other_shapes`])
    #[cfg(unix)]
    #[test]
    fn a_write_beside_an_idle_video_plane_updates_the_fence_its_copy_waits_for() {
        const R8_UINT: (u32, &str) = (13, "MTLPixelFormatR8Uint");
        const RG8_SINT: (u32, &str) = (34, "MTLPixelFormatRG8Sint");
        let (mut r, made) = recording_shaped();
        // The luma plane's writer makes the surface's planes; the chroma plane has no texture.
        recording_texture(&mut r, 21, 0, R8_UINT, 0x7);
        // `ShaderWrite | ShaderAtomic`: a storage shape of the chroma plane's extent beside it.
        recording_texture(&mut r, 25, 1, RG8_SINT, 0x22);
        assert_eq!(made.lock().len(), 1, "the storage shape's image");

        let mark = r.p.call_log().mark();
        write(&mut r, 0x101, 25, (16, 16));
        let calls = r.p.call_log().since(mark);
        let counts = r.dec.caches().counts().shapes;
        assert_eq!(counts.overlap_copies, 1, "the chroma plane takes the write");
        let update = first(&calls, "updateFence:");
        let wait = first(&calls, "waitForFence:");
        assert!(update < wait && wait < first(&calls, TO_BUFFER));
        r.p.world().complete_all(CompleteOn::Caller);
    }

    /// A texture that writes a dma-buf cache's plane whole, the route VA-API's caches take, is a
    /// view of the plane as an exportable cache's writer is
    /// ([`a_write_texture_over_a_video_plane_is_a_view_of_the_plane`]), whichever form the
    /// platform makes the surface in: in place, or its copy form, each plane its copy over a
    /// buffer of an exported block, as rt makes a dma-buf surface where the device holds no
    /// linear image of a plane's format for its usage. The writer comes first, asks the surface
    /// writable and views its plane, which a reader after it views too; a write through it copies
    /// into no other shape and leaves the plane dirty
    #[cfg(unix)]
    #[test]
    fn a_write_texture_over_a_dma_buf_plane_is_a_view_of_it_in_either_form() {
        use reims_vgpu_vulkan::core::testkit::impls::device::EXPORTED_SURFACE_PLANE;
        const R8_UINT: (u32, &str) = (13, "MTLPixelFormatR8Uint");
        for copied in [false, true] {
            let (mut r, made) = video_shaped_made();
            r.p.world().copy_exported_surfaces(copied);
            let cache = cache_id(&r);
            let mark = r.p.call_log().mark();
            let writer = laid_texture(&mut r, &nv12_planes(), 21, 0, R8_UINT, 0x2);
            let asked: Vec<u64> = (r.p.call_log().since(mark).iter())
                .filter(|c| c.sel == EXPORTED_SURFACE_PLANE)
                .map(|c| c.args[3].as_u64().unwrap_or(0))
                .collect();
            assert_eq!(
                asked,
                [0x17, 0x17],
                "copied {copied}: the planes asked writable"
            );
            let reader = plane_texture(&mut r, 22, 0);
            assert_eq!(
                writer, reader,
                "copied {copied}: the writer views the luma plane"
            );
            assert!(
                made.lock().is_empty(),
                "copied {copied}: no image of the decoder's own"
            );

            write(&mut r, 0x101, 21, (16, 16));
            let counts = r.dec.caches().counts().shapes;
            assert_eq!(
                (counts.planes_made, counts.order_case, counts.order_copies),
                (2, 0, 0),
                "copied {copied}"
            );
            complete_staged(&r);
            let mark = r.p.call_log().mark();
            let downloaded = download(&r, BLOCK);
            let calls = r.p.call_log().since(mark);
            let luma = nv12_planes()[0].offset;
            assert_eq!(
                written_back(&calls),
                [(writer, cache, luma)],
                "copied {copied}: the luma plane is dirty"
            );
            complete_staged(&r);
            assert!(downloaded.load(Ordering::SeqCst), "copied {copied}");
        }
    }

    /// Texture `obj_id` over buffer 10 that shows plane `plane` of [`recording_planes`] whole as
    /// a video encoder's source, its luma (`R8Unorm`) or its chroma (`RG8Unorm`), its message
    /// carrying the surface's facts, as the guest's video driver's does: an encode through it
    /// shows the plane whole (`video::whole_plane`). The rig's device describes every pixel format
    /// with the plane's texel bytes from then on.
    #[cfg(unix)]
    fn encode_texture(r: &mut Rig, obj_id: u64, plane: u32) {
        use super::super::surface_cache::tests::with_facts;
        use reims_vgpu_graphics::wire::RgfxTextureFromIOSurface;
        use reims_vgpu_vulkan::core::platform::types::PixelFormatInfo;
        use zerocopy::{FromBytes as _, IntoBytes as _};
        let texel = u64::from(plane + 1);
        let info = PixelFormatInfo {
            name: Some(["MTLPixelFormatR8Unorm", "MTLPixelFormatRG8Unorm"][plane as usize].into()),
            block_bytes: texel,
            block_width: 1,
            block_height: 1,
            block_depth: 1,
            ..PixelFormatInfo::default()
        };
        r.p.script().clear();
        (r.p.script()).always("MTLPixelFormatGetInfoForDevice()", Step::value(info));
        let [luma, chroma] = recording_planes();
        let laid = [luma, chroma][plane as usize];
        let size = ((laid.row_bytes / texel) as u32, laid.rows as u32);
        let bytes = surface_texture_as(obj_id, 10, [10, 30][plane as usize], size, (1, 0));
        let mut m = RgfxTextureFromIOSurface::read_from_bytes(&bytes).unwrap();
        m.offset = laid.offset;
        m.bytes_per_row = laid.bytes_per_row;
        m.plane = plane;
        let surface = (luma.row_bytes as u32, luma.rows as u32);
        let message = with_facts(
            m.as_bytes().to_vec(),
            surface,
            (chroma.offset, chroma.bytes_per_row),
        );
        assert_eq!(r.dec.decode(&r.device, &message).unwrap(), Ok(()));
    }

    /// The ids of the luma plane's image and the chroma's an encode of [`BLOCK`]'s planes reads
    /// ([`super::super::surface_cache::Caches::encode_planes`]), and those of its op's planes,
    /// through textures 31 and 32 ([`encode_texture`]), where it does; `None` each where it reads
    /// the cache's buffer.
    #[cfg(unix)]
    fn encode_images(r: &Rig) -> (Option<[u64; 2]>, Option<[u64; 2]>) {
        use reims_vgpu_vulkan::core::platform::Handle as _;
        let asked = (r.dec.surface_caches.encode_planes(BLOCK)).map(|i| i.map(|t| t.id().0));
        let (luma, chroma) = r.dec.video_planes(0, 31, 32, VideoAccess::Encode).unwrap();
        let op = match (luma.image, chroma.image) {
            (Some(luma), Some(chroma)) => Some([luma.id().0, chroma.id().0]),
            (None, None) => None,
            (luma, chroma) => panic!(
                "one plane's image alone: luma's {}, chroma's {}",
                luma.is_some(),
                chroma.is_some()
            ),
        };
        (asked, op)
    }

    /// A command buffer of encodes alone over a video cache whose writes the cache's buffer
    /// lacks are its planes' alone, as a recording's colour conversion leaves them each frame
    /// once the buffer took the pages, writes nothing back first: the encode reads the planes (`surface_cache::exported`, "Encodes"), so
    /// its op waits on the CPU for no fill of the cache. A shape beside the planes that holds a
    /// write the buffer lacks has it written back first, as before, and the encode reads the
    /// planes all the same
    #[cfg(unix)]
    #[test]
    fn an_encode_of_a_video_cache_whose_planes_alone_are_written_writes_nothing_back() {
        use super::super::surface_cache::Reach;
        const R8_UINT: (u32, &str) = (13, "MTLPixelFormatR8Uint");
        const RG8_UINT: (u32, &str) = (33, "MTLPixelFormatRG8Uint");
        const RG8_SINT: (u32, &str) = (34, "MTLPixelFormatRG8Sint");
        let (mut r, _made) = recording_shaped();
        let luma = recording_texture(&mut r, 21, 0, R8_UINT, 0x7);
        let chroma = recording_texture(&mut r, 22, 1, RG8_UINT, 0x7);
        encode_texture(&mut r, 31, 0);
        encode_texture(&mut r, 32, 1);
        write(&mut r, 0x101, 21, (64, 16));
        write(&mut r, 0x102, 22, (64, 16));
        complete_staged(&r);
        let queue = r.device.new_command_queue().unwrap();
        let encode = Reach {
            video: true,
            named: vec![(BLOCK, true)],
            ..Reach::default()
        };
        let run = |r: &mut Rig| {
            let cb = queue.command_buffer().unwrap();
            let mark = r.p.call_log().mark();
            let (_, uses) = (r.dec.surface_caches)
                .before(&r.device, &cb, &reading(BLOCK, 0), &encode)
                .unwrap();
            let calls = r.p.call_log().since(mark);
            (r.dec.surface_caches)
                .finish(&r.device, 1, &cb, uses.unwrap(), || cb.commit())
                .unwrap();
            complete_staged(r);
            calls
        };
        // The first video op over the cache's buffer has it take the pages, the planes' writes
        // with them (the module doc, "Straight fills"), once.
        let calls = run(&mut r);
        assert!(
            !written_back(&calls).is_empty(),
            "the buffer takes the pages"
        );
        // The next frame's colour conversion writes the planes again.
        write(&mut r, 0x104, 21, (64, 16));
        write(&mut r, 0x105, 22, (64, 16));
        complete_staged(&r);
        let calls = run(&mut r);
        assert!(
            written_back(&calls).is_empty(),
            "nothing written back first"
        );
        assert!(fills(&calls).is_empty(), "nothing filled");
        let planes = Some([luma, chroma]);
        assert_eq!(
            encode_images(&r),
            (planes, planes),
            "the encode reads the planes"
        );
        assert_eq!(r.dec.caches().counts().shapes.video_fill_waits, 0);

        // A storage shape beside the chroma plane, written: written back first.
        let atomic = recording_texture(&mut r, 25, 1, RG8_SINT, 0x22);
        write(&mut r, 0x103, 25, (16, 16));
        complete_staged(&r);
        let calls = run(&mut r);
        let back: Vec<u64> = written_back(&calls).iter().map(|w| w.0).collect();
        assert!(
            back.contains(&atomic),
            "the storage shape's write: {back:?}"
        );
        assert_eq!(
            encode_images(&r),
            (planes, planes),
            "the planes all the same"
        );
    }

    /// An encode over a video cache whose begin defers the cache's fill, as a command buffer
    /// still uses the cache and a shape beside the planes holds a write the buffer lacks, reads
    /// the cache's buffer, which the fill makes whole, and its op waits for that fill: the
    /// planes are read only where no fill of the cache is asked and not made
    /// (`surface_cache::exported`, "Encodes")
    #[cfg(unix)]
    #[test]
    fn an_encode_behind_a_deferred_fill_of_its_cache_waits_for_it_and_reads_the_buffer() {
        use super::super::surface_cache::Reach;
        const R8_UINT: (u32, &str) = (13, "MTLPixelFormatR8Uint");
        const RG8_UINT: (u32, &str) = (33, "MTLPixelFormatRG8Uint");
        const RG8_SINT: (u32, &str) = (34, "MTLPixelFormatRG8Sint");
        let (mut r, _made) = recording_shaped();
        recording_texture(&mut r, 21, 0, R8_UINT, 0x7);
        recording_texture(&mut r, 22, 1, RG8_UINT, 0x7);
        let atomic = recording_texture(&mut r, 25, 1, RG8_SINT, 0x22);
        write(&mut r, 0x101, 21, (64, 16));
        write(&mut r, 0x103, 25, (16, 16));
        complete_staged(&r);
        let queue = r.device.new_command_queue().unwrap();
        // A reader of the cache, begun and not finished.
        let reader = queue.command_buffer().unwrap();
        let (_, read) = (r.dec.surface_caches)
            .before(&r.device, &reader, &reading(BLOCK, 0), &NO_REACH)
            .unwrap();
        let encode = Reach {
            video: true,
            named: vec![(BLOCK, true)],
            ..Reach::default()
        };
        let cb = queue.command_buffer().unwrap();
        let mark = r.p.call_log().mark();
        let (_, uses) = (r.dec.surface_caches)
            .before(&r.device, &cb, &reading(BLOCK, 0), &encode)
            .unwrap();
        assert!(
            written_back(&r.p.call_log().since(mark)).is_empty(),
            "the write-back is deferred"
        );
        assert_eq!(r.dec.surface_caches.encode_planes(BLOCK).map(|_| ()), None);
        // The op, on its thread, with the reader not finished: the fill is not made.
        let mut short = || true;
        let now = || reims_vgpu_vulkan::core::platform::os::clock::MonoTime::from_nanos(0);
        assert!(
            !(r.dec.surface_caches).wait_filled(BLOCK, u64::MAX, &mut short, &now),
            "the op waits for the fill"
        );
        assert_eq!(r.dec.caches().counts().shapes.video_fill_waits, 1);
        let mark = r.p.call_log().mark();
        (r.dec.surface_caches)
            .finish(&r.device, 1, &reader, read.unwrap(), || reader.commit())
            .unwrap();
        let back: Vec<u64> = (written_back(&r.p.call_log().since(mark)).iter())
            .map(|w| w.0)
            .collect();
        assert!(
            back.contains(&atomic),
            "the fill, made at the reader's finish, writes the storage shape back: {back:?}"
        );
        (r.dec.surface_caches)
            .finish(&r.device, 2, &cb, uses.unwrap(), || cb.commit())
            .unwrap();
        complete_staged(&r);
    }

    /// A decode over a new video cache's planes waits for no fill of them: the decode takes the
    /// surface's first fill as met, the planes' among it, so its op's wait on its thread for the
    /// cache's last fill ends at once, and the hardware's picture lands over planes that took no
    /// zeros of the platform's, no clear and nothing of the pages; the host's video zeros what a
    /// picture smaller than them does not write (`video_host`'s module docs, "A short picture").
    /// Its command buffer leaves the planes owing nothing, so no use after it fills them. The
    /// cache's buffer's memory is never made
    #[cfg(unix)]
    #[test]
    fn a_decode_over_a_new_video_caches_planes_waits_for_no_fill() {
        use super::super::surface_cache::Reach;
        let mut r = video_shaped();
        let cache = cache_id(&r);
        plane_texture(&mut r, 21, 0);
        plane_texture(&mut r, 22, 1);
        let queue = r.device.new_command_queue().unwrap();
        let cb = queue.command_buffer().unwrap();
        let decode = Reach {
            video: true,
            decoded: vec![(BLOCK, nv12_planes())],
            ..Reach::default()
        };
        let writes = [RgfxOpSurfaceUse {
            flags: RGFX_SURFACE_USE_WRITES,
            ..reading(BLOCK, 0)[0]
        }];
        let (_, uses) = (r.dec.surface_caches)
            .before(&r.device, &cb, &writes, &decode)
            .unwrap();
        // The decode op, on its thread, with nothing completed.
        let mut short = || true;
        let now = || reims_vgpu_vulkan::core::platform::os::clock::MonoTime::from_nanos(0);
        assert!(
            r.dec
                .surface_caches
                .wait_filled(BLOCK, u64::MAX, &mut short, &now),
            "no fill of the planes: the wait ends at once"
        );
        assert_eq!(r.dec.caches().counts().shapes.video_fill_waits, 0);
        assert!(
            r.dec.surface_caches.surface_targets(BLOCK).is_some(),
            "the picture lands in the planes"
        );
        (r.dec.surface_caches)
            .finish(&r.device, 1, &cb, uses.unwrap(), || cb.commit())
            .unwrap();
        complete_staged(&r);
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 0, false)]);
        assert!(
            fills(&r.p.call_log().since(mark)).is_empty(),
            "the planes hold the picture, and the zeros beside it"
        );

        let calls = r.p.call_log().since(0);
        assert_eq!(
            zeros_into(&calls, cache),
            0,
            "no zeros of the cache's buffer"
        );
        assert!(passes(&calls).is_empty(), "no clear");
        let filled = filled_images(&calls);
        assert!(filled.is_empty(), "no copy into them: {filled:?}");
        let memory = (r.dec.caches().buffer(BLOCK)).is_some_and(|b| b.memory_made());
        assert!(!memory, "the cache's buffer holds no memory");
        let into_cache: Vec<_> = (copies(&calls).into_iter())
            .filter(|&(_, to)| to == cache)
            .collect();
        assert!(
            into_cache.is_empty(),
            "nothing of the pages: {into_cache:?}"
        );
        let counts = r.dec.caches().counts();
        assert_eq!(counts.decode_firsts, 1, "the decode took the first fill");
        assert_eq!(
            (
                counts.shapes.planes_landed,
                counts.shapes.plane_fills,
                counts.shapes.plane_fills_taken
            ),
            (1, 0, 2)
        );
    }

    /// A video command buffer that took a new video cache's planes' fills as met with the cache's
    /// first and landed no picture in them (its walk faulted before its decode op asked for the
    /// planes) leaves every shape owing a fill from the buffer, which holds its make's zeros and
    /// no memory: the next use fills the planes by a render pass for each that clears its image
    /// to zeros and stores it, the surface's own clears, with no copy and the buffer's memory left
    /// unmade (`shapes`, "Zeros")
    #[cfg(unix)]
    #[test]
    fn planes_no_picture_landed_in_take_their_zeros_from_clears() {
        use super::super::surface_cache::Reach;
        let mut r = video_shaped();
        let cache = cache_id(&r);
        let luma = plane_texture(&mut r, 21, 0);
        let chroma = plane_texture(&mut r, 22, 1);
        let queue = r.device.new_command_queue().unwrap();
        let cb = queue.command_buffer().unwrap();
        let decode = Reach {
            video: true,
            decoded: vec![(BLOCK, nv12_planes())],
            ..Reach::default()
        };
        let writes = [RgfxOpSurfaceUse {
            flags: RGFX_SURFACE_USE_WRITES,
            ..reading(BLOCK, 0)[0]
        }];
        let (_, uses) = (r.dec.surface_caches)
            .before(&r.device, &cb, &writes, &decode)
            .unwrap();
        (r.dec.surface_caches)
            .finish(&r.device, 1, &cb, uses.unwrap(), || cb.commit())
            .unwrap();
        complete_staged(&r);
        assert_eq!(r.dec.caches().counts().shapes.plane_fills, 0);
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        let calls = r.p.call_log().since(mark);
        assert_eq!(
            passes(&calls),
            [&clears(&r, luma), &clears(&r, chroma)],
            "each cleared"
        );
        let filled = filled_images(&calls);
        assert!(filled.is_empty(), "no copy into them: {filled:?}");
        assert_eq!(
            zeros_into(&calls, cache),
            0,
            "no zeros of the cache's buffer"
        );
        let memory = (r.dec.caches().buffer(BLOCK)).is_some_and(|b| b.memory_made());
        assert!(!memory, "the cache's buffer holds no memory");
        let counts = r.dec.caches().counts().shapes;
        assert_eq!((counts.plane_fills, counts.zero_cleared), (2, 2));
    }

    /// A video cache's planes made while a command buffer begun and not finished uses the cache
    /// owe their fill to its next use, as any planes do at their make: a use that is no decode
    /// fills them from the pages straight, as the cache's buffer, which lacks them, holds no
    /// memory (the module doc of `surface_cache`, "Straight fills")
    #[cfg(unix)]
    #[test]
    fn a_busy_video_caches_planes_owe_their_fill_to_its_next_use() {
        use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
        let mut r = video_shaped();
        let cache = cache_id(&r);
        let queue = r.device.new_command_queue().unwrap();
        let reader = queue.command_buffer().unwrap();
        let (_, uses) = (r.dec.surface_caches)
            .before(&r.device, &reader, &reading(BLOCK, 0), &NO_REACH)
            .unwrap();
        let mark = r.p.call_log().mark();
        let luma = plane_texture(&mut r, 21, 0);
        assert!(
            fills(&r.p.call_log().since(mark)).is_empty(),
            "none while a command buffer uses the cache"
        );
        assert_eq!(r.dec.caches().counts().shapes.plane_fills, 0);
        (r.dec.surface_caches)
            .finish(&r.device, 1, &reader, uses.unwrap(), || reader.commit())
            .unwrap();
        complete_staged(&r);
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 0, false)]);
        let filled = filled_images(&r.p.call_log().since(mark));
        assert_eq!(filled.len(), 2, "both planes at the next use: {filled:?}");
        assert!(
            filled
                .iter()
                .any(|&(from, image)| image == luma && from != cache),
            "into the plane from the pages: {filled:?}"
        );
        let memory = (r.dec.caches().buffer(BLOCK)).is_some_and(|b| b.memory_made());
        assert!(!memory, "the buffer's memory not made");
        let counts = r.dec.caches().counts().shapes;
        assert_eq!((counts.plane_fills, counts.plane_fills_taken), (2, 0));
    }

    /// Texture `obj_id` over buffer 10 that shows the top left quarter of [`nv12_planes`]' luma
    /// plane, as `R8Unorm`: no plane's whole extent, so a plain shape of its own. The image of its
    /// shape.
    #[cfg(unix)]
    fn quarter_luma_texture(r: &mut Rig, obj_id: u64) -> u64 {
        use reims_vgpu_graphics::wire::RgfxTextureFromIOSurface;
        use reims_vgpu_vulkan::core::platform::types::PixelFormatInfo;
        use zerocopy::{FromBytes as _, IntoBytes as _};
        let info = PixelFormatInfo {
            name: Some("MTLPixelFormatR8Unorm".into()),
            block_bytes: 1,
            block_width: 1,
            block_height: 1,
            block_depth: 1,
            ..PixelFormatInfo::default()
        };
        r.p.script().clear();
        (r.p.script()).always("MTLPixelFormatGetInfoForDevice()", Step::value(info));
        let luma = nv12_planes()[0];
        let size = ((luma.row_bytes / 2) as u32, (luma.rows / 2) as u32);
        let bytes = surface_texture_as(obj_id, 10, 10, size, (1, 0));
        let mut m = RgfxTextureFromIOSurface::read_from_bytes(&bytes).unwrap();
        m.offset = luma.offset;
        m.bytes_per_row = luma.bytes_per_row;
        let mark = r.p.call_log().mark();
        assert_eq!(r.dec.decode(&r.device, m.as_bytes()).unwrap(), Ok(()));
        views(&r.p.call_log().since(mark))[0].0
    }

    /// A plain shape made over a video cache while a decode into its planes, counted behind a
    /// deferred copy of the cache, waits there with its picture (`surface_cache`'s `Since`) takes
    /// no zeros as its fill: its reader, counted after the decode, is filled once that copy is
    /// made, from the buffer after the planes holding the picture were written back into it, and
    /// never takes the platform's cleared image as filled (`SurfaceCaches::take_zeros`)
    #[cfg(unix)]
    #[test]
    fn a_plain_shape_made_behind_a_decode_waiting_on_a_deferred_copy_takes_its_picture() {
        use super::super::surface_cache::Reach;
        let mut r = video_shaped();
        let cache = cache_id(&r);
        let luma = plane_texture(&mut r, 21, 0);
        let chroma = plane_texture(&mut r, 22, 1);
        let writes = [RgfxOpSurfaceUse {
            flags: RGFX_SURFACE_USE_WRITES,
            ..reading(BLOCK, 0)[0]
        }];
        // A writer holds the cache, and a download of it waits for it.
        let writer_queue = r.device.new_command_queue().unwrap();
        let writer = writer_queue.command_buffer().unwrap();
        let (_, writer_uses) = (r.dec.surface_caches)
            .before(&r.device, &writer, &writes, &NO_REACH)
            .unwrap();
        let downloaded = download(&r, BLOCK);
        assert!(!downloaded.load(Ordering::SeqCst), "behind the writer");
        // A decode into the planes, counted behind the download: what it wrote waits there.
        let decode_queue = r.device.new_command_queue().unwrap();
        let decode_cb = decode_queue.command_buffer().unwrap();
        let decode = Reach {
            video: true,
            decoded: vec![(BLOCK, nv12_planes())],
            ..Reach::default()
        };
        let (_, decode_uses) = (r.dec.surface_caches)
            .before(&r.device, &decode_cb, &writes, &decode)
            .unwrap();
        assert!(
            r.dec.surface_caches.surface_targets(BLOCK).is_some(),
            "the picture lands in the planes"
        );
        (r.dec.surface_caches)
            .decoded(Some(&r.device), BLOCK, true)
            .unwrap();
        (r.dec.surface_caches)
            .finish(&r.device, 2, &decode_cb, decode_uses.unwrap(), || {
                decode_cb.commit()
            })
            .unwrap();
        // A reader's plain shape over the luma plane, made now, and the reader, counted after the
        // decode.
        let plain = quarter_luma_texture(&mut r, 30);
        assert!(![luma, chroma].contains(&plain), "a plain shape's image");
        let reader_queue = r.device.new_command_queue().unwrap();
        let reader = reader_queue.command_buffer().unwrap();
        let (_, reader_uses) = (r.dec.surface_caches)
            .before(&r.device, &reader, &reading(BLOCK, 0), &NO_REACH)
            .unwrap();
        let counts = r.dec.caches().counts().shapes;
        assert_eq!(
            (
                counts.zero_taken,
                counts.planes_landed,
                counts.fills_deferred
            ),
            (0, 0, 1),
            "the decode's write waits in the download's record, and the reader's fill behind it"
        );
        // The writer ends: the download is made, the decode's write becomes the cache's, and the
        // reader's fill follows.
        let mark = r.p.call_log().mark();
        (r.dec.surface_caches)
            .finish(&r.device, 1, &writer, writer_uses.unwrap(), || {
                writer.commit()
            })
            .unwrap();
        let calls = r.p.call_log().since(mark);
        let counts = r.dec.caches().counts().shapes;
        assert_eq!(
            (
                counts.zero_taken,
                counts.zero_taken_bytes,
                counts.planes_landed
            ),
            (0, 0, 1),
            "no shape took the platform's cleared image as its fill"
        );
        let filled = fills(&calls);
        let into_plain: Vec<_> = (filled.iter())
            .filter(|&&(_, _, image)| image == plain)
            .collect();
        assert_eq!(
            into_plain.len(),
            1,
            "the plain shape filled once: {filled:?}"
        );
        assert_eq!(into_plain[0].0, cache, "from the cache's buffer");
        let back = written_back(&calls);
        assert!(
            back.iter()
                .any(|&(image, into, _)| image == luma && into == cache),
            "the luma plane, holding the picture, written back: {back:?}"
        );
        assert!(
            first(&calls, TO_BUFFER) < first(&calls, FILL),
            "written back before the fill"
        );
        (r.dec.surface_caches)
            .finish(&r.device, 3, &reader, reader_uses.unwrap(), || {
                reader.commit()
            })
            .unwrap();
        complete_staged(&r);
        assert!(downloaded.load(Ordering::SeqCst), "the download answered");
        assert_eq!(r.dec.caches().counts().shapes.zero_taken, 0);
    }

    /// A decode whose textures show a video cache's planes whole, where the cache has its
    /// surface, is given the surface's planes, which its picture lands in, and makes no memory of
    /// the cache's buffer, which the picture does not touch ("Deferred memory"). A decode whose
    /// picture lands in the buffer (its textures not showing the planes whole, or the cache having
    /// no surface) makes it, once, and zeros it for the host's video, which writes it with no
    /// work of the platform's, before its wait for the cache's fills (`SurfaceCaches`'s
    /// `zero_for_video`), and is counted, `video-landing-buffer`
    #[cfg(unix)]
    #[test]
    fn a_decode_into_a_caches_surface_makes_no_memory_of_its_buffer() {
        use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
        use reims_vgpu_vulkan::core::testkit::impls::resource::MAKE_MEMORY;
        let in_buffers = || crate::platform::counted("video-landing-buffer");
        // (the textures show the planes whole, the platform makes the surface): whether the
        // picture lands in the surface.
        for (whole, surfaces) in [(true, true), (false, true), (true, false)] {
            let case = format!("whole {whole}, surfaces {surfaces}");
            let mut r = video_shaped();
            let cache = cache_id(&r);
            r.p.world().give_exported_surfaces(surfaces);
            plane_texture_with(&mut r, 21, 10, 0, whole);
            plane_texture_with(&mut r, 22, 10, 1, whole);
            complete_staged(&r);
            // A fill's command buffer completes as it is committed, so a wait for it ends.
            r.p.world().set_auto_complete(Some(CompleteOn::Thread));
            let mark = r.p.call_log().mark();
            let before = in_buffers();
            let (luma, chroma) = r
                .dec
                .video_planes(0, 21, 22, VideoAccess::Decode { after_uses: false })
                .unwrap();
            let apart = whole && surfaces;
            assert_eq!(in_buffers() - before, u64::from(!apart), "{case}: counted");
            assert_eq!(
                (luma.surface.is_some(), chroma.surface.is_some()),
                (apart, apart),
                "{case}: the surface's planes"
            );
            drop((luma, chroma));
            let calls = r.p.call_log().since(mark);
            let made = calls.iter().filter(|c| c.sel == MAKE_MEMORY).count();
            assert_eq!(made, usize::from(!apart), "{case}: the buffer's memory");
            let zeroed = (
                zeros_into(&calls, cache),
                r.dec.caches().counts().shapes.video_zeroed,
            );
            let want = (usize::from(!apart), u64::from(!apart));
            assert_eq!(zeroed, want, "{case}: the video's zeros");
            let memory = r
                .dec
                .caches()
                .buffer(BLOCK)
                .is_some_and(|b| b.memory_made());
            assert_eq!(memory, !apart, "{case}: made");
        }
    }

    /// A cache whose surface's images would read other bytes than the host's video wrote
    /// ([`CacheImports::Buffers`]) asks the platform for no surface at the guest's textures over
    /// its planes whole, though the platform makes them, and a decode is given the cache's buffer,
    /// which a fill then copies into the guest's textures; one whose surface reads right asks one
    #[cfg(unix)]
    #[test]
    fn a_cache_for_its_buffer_alone_asks_no_surface() {
        use reims_vgpu_graphics::wire::RGFX_SURFACE_PAGES_CACHED;
        for (imports, in_surface) in [
            (CacheImports::Surfaces, true),
            (CacheImports::Buffers, false),
        ] {
            let mut r = rig(16);
            let page = r.page;
            let _made = take_shapes(&r);
            r.dec.set_exportable_caches(imports);
            r.p.world().give_exported_surfaces(true);
            r.dec.hold_resource_ids(0, 1);
            let layout = Some(nv12_layout());
            let flags = RGFX_SURFACE_PAGES_CACHED;
            let answer = r.pages_laid_out(BLOCK, 0, &[(1, 4)], 4 * page, flags, layout);
            assert_eq!(answer, RGFX_STATUS_OK);
            queues(&mut r);
            assert_eq!(r.buffer(10, BLOCK, 4 * page), Ok(()));
            plane_texture_with(&mut r, 21, 10, 0, true);
            plane_texture_with(&mut r, 22, 10, 1, true);
            complete_staged(&r);
            r.p.world().set_auto_complete(Some(CompleteOn::Thread));
            let (luma, chroma) = r
                .dec
                .video_planes(0, 21, 22, VideoAccess::Decode { after_uses: false })
                .unwrap();
            assert_eq!(
                (luma.surface.is_some(), chroma.surface.is_some()),
                (in_surface, in_surface),
                "{imports:?}"
            );
            assert!(
                luma.cache.is_some() && chroma.cache.is_some(),
                "{imports:?}: the memory CUDA imports"
            );
        }
    }

    /// The fills of the block's video cache's buffer with zeros in `calls`: its cache is `cache`.
    #[cfg(unix)]
    fn zeros_into(calls: &[Call], cache: u64) -> usize {
        let id = |a: &Arg| a.as_obj().map_or(0, |o| o.0);
        (calls.iter())
            .filter(|c| c.sel == "fillBuffer:range:value:" && id(&c.args[0]) == cache)
            .count()
    }

    /// A cache made for the host's video is a deferred buffer whose memory
    /// is made at its first use, exported then (a dma-buf for VA-API, an exportable buffer for
    /// NVDEC), with no zeros at its make (the module doc of `surface_cache`, "Deferred memory")
    #[cfg(unix)]
    #[test]
    fn a_cache_for_the_hosts_video_is_made_deferred() {
        use reims_vgpu_graphics::wire::RGFX_SURFACE_PAGES_CACHED;
        use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
        use reims_vgpu_vulkan::core::testkit::impls::device::{
            DEFERRED_DMA_BUF_BUFFER, DEFERRED_EXPORTABLE_BUFFER, DMA_BUF_BUFFER, EXPORTABLE_BUFFER,
        };
        for exportable in [false, true] {
            let mut r = rig(16);
            let page = r.page;
            let _made = take_shapes(&r);
            if exportable {
                r.dec.set_exportable_caches(CacheImports::Surfaces);
            } else {
                r.dec.set_dma_buf_caches();
            }
            let mark = r.p.call_log().mark();
            let flags = RGFX_SURFACE_PAGES_CACHED;
            let layout = Some(nv12_layout());
            assert_eq!(
                r.pages_laid_out(BLOCK, 0, &[(1, 4)], 4 * page, flags, layout),
                RGFX_STATUS_OK
            );
            let sels = r.p.call_log().sels_since(mark);
            let count = |sel: &str| sels.iter().filter(|&&s| s == sel).count();
            let (deferred, whole) = match exportable {
                true => (DEFERRED_EXPORTABLE_BUFFER, EXPORTABLE_BUFFER),
                false => (DEFERRED_DMA_BUF_BUFFER, DMA_BUF_BUFFER),
            };
            assert_eq!(
                (count(deferred), count(whole)),
                (1, 0),
                "exportable {exportable}: {sels:?}"
            );
            assert!(r.dec.caches().identity(BLOCK).is_some(), "given the video");
            let memory = r.dec.caches().buffer(BLOCK).map(|b| b.memory_made());
            assert_eq!(memory, Some(false), "exportable {exportable}: no memory");
            assert!(
                !sels.contains(&"fillBuffer:range:value:"),
                "no zeros: {sels:?}"
            );
        }
    }

    /// A decode whose picture lands in a video cache's buffer, whose memory is not made, makes
    /// it as its command buffer begins and fills it with zeros on the transfer queue, as the
    /// buffer's make did when it made the memory: the host's video writes the memory itself,
    /// ahead of the platform's own zeros of it (`SurfaceCaches::zero_for_video`). The decode's op
    /// waits for those zeros, counted; a second decode makes and zeros nothing
    #[cfg(unix)]
    #[test]
    fn a_decode_into_a_video_caches_buffer_makes_its_memory_and_zeros() {
        use super::super::surface_cache::Reach;
        use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
        use reims_vgpu_vulkan::core::testkit::impls::resource::MAKE_MEMORY;
        let r = video_shaped();
        let cache = cache_id(&r);
        assert_eq!(
            zeros_into(&r.p.call_log().since(0), cache),
            0,
            "none at its make"
        );
        let memory = |r: &Rig| (r.dec.caches().buffer(BLOCK)).is_some_and(|b| b.memory_made());
        assert!(!memory(&r));
        let queue = r.device.new_command_queue().unwrap();
        for (round, want) in [(1, 1), (0, 0)].into_iter().enumerate() {
            let cb = queue.command_buffer().unwrap();
            let decode = Reach {
                video: true,
                decoded: vec![(BLOCK, nv12_planes())],
                named: vec![(BLOCK, false)],
                ..Reach::default()
            };
            let writes = [RgfxOpSurfaceUse {
                flags: RGFX_SURFACE_USE_WRITES,
                ..reading(BLOCK, 0)[0]
            }];
            let mark = r.p.call_log().mark();
            let (_, uses) = (r.dec.surface_caches)
                .before(&r.device, &cb, &writes, &decode)
                .unwrap();
            let calls = r.p.call_log().since(mark);
            let made = calls.iter().filter(|c| c.sel == MAKE_MEMORY).count();
            assert_eq!(
                (made, zeros_into(&calls, cache)),
                want,
                "decode {round}: made, zeroed"
            );
            if round == 0 {
                assert!(
                    r.dec.surface_caches.surface_targets(BLOCK).is_none(),
                    "no surface: the picture lands in the buffer"
                );
                let mut short = || true;
                let now = || reims_vgpu_vulkan::core::platform::os::clock::MonoTime::from_nanos(0);
                assert!(
                    !r.dec
                        .surface_caches
                        .wait_filled(BLOCK, u64::MAX, &mut short, &now),
                    "the zeros not done: the decode's op waits"
                );
                assert_eq!(r.dec.caches().counts().shapes.video_fill_waits, 1);
            }
            complete_staged(&r);
            (r.dec.surface_caches)
                .finish(&r.device, 1, &cb, uses.unwrap(), || cb.commit())
                .unwrap();
            complete_staged(&r);
            assert!(memory(&r), "decode {round}: made");
        }
        assert_eq!(r.dec.caches().counts().shapes.video_zeroed, 1);
    }

    /// A video cache's buffer that holds no memory takes a fill from the pages straight into its
    /// shapes, as any deferred cache's does (the module doc of `surface_cache`, "Straight
    /// fills"), its memory left unmade. A decode whose picture lands in the buffer then makes the
    /// memory, zeros it, and fills it from the pages over the zeros, all before the decode's
    /// command buffer: the buffer the video writes holds the pages, as an eager cache's did
    #[cfg(unix)]
    #[test]
    fn a_video_caches_buffer_takes_the_pages_over_its_zeros_at_a_decode() {
        use super::super::surface_cache::Reach;
        use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
        let mut r = video_shaped();
        let cache = cache_id(&r);
        r.p.world().give_exported_surfaces(false);
        let luma = plane_texture(&mut r, 21, 0);
        complete_staged(&r);
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 1, false)]);
        complete_staged(&r);
        let calls = r.p.call_log().since(mark);
        let memory = |r: &Rig| (r.dec.caches().buffer(BLOCK)).is_some_and(|b| b.memory_made());
        assert!(!memory(&r), "the pages' fill went straight");
        let filled = filled_images(&calls);
        assert!(
            filled
                .iter()
                .any(|&(from, image)| image == luma && from != cache),
            "into the shape from the pages: {filled:?}"
        );
        assert_eq!(zeros_into(&calls, cache), 0);

        let queue = r.device.new_command_queue().unwrap();
        let cb = queue.command_buffer().unwrap();
        let decode = Reach {
            video: true,
            decoded: vec![(BLOCK, nv12_planes())],
            named: vec![(BLOCK, false)],
            ..Reach::default()
        };
        let writes = [RgfxOpSurfaceUse {
            flags: RGFX_SURFACE_USE_WRITES,
            ..reading(BLOCK, 1)[0]
        }];
        let mark = r.p.call_log().mark();
        let (_, uses) = (r.dec.surface_caches)
            .before(&r.device, &cb, &writes, &decode)
            .unwrap();
        let calls = r.p.call_log().since(mark);
        assert!(memory(&r), "made for the decode");
        let id = |a: &Arg| a.as_obj().map_or(0, |o| o.0);
        let zeros = (calls.iter())
            .position(|c| c.sel == "fillBuffer:range:value:" && id(&c.args[0]) == cache)
            .expect("the memory's zeros");
        let pages = (calls.iter())
            .position(|c| c.sel == COPY && id(&c.args[2]) == cache)
            .expect("the pages into the buffer");
        assert!(zeros < pages, "the pages over the zeros");
        (r.dec.surface_caches)
            .finish(&r.device, 1, &cb, uses.unwrap(), || cb.commit())
            .unwrap();
        complete_staged(&r);
        assert_eq!(r.dec.caches().counts().shapes.video_zeroed, 1);
    }

    /// Library 30 and compute pipeline `obj_id` of a function in it.
    fn compute_pipeline(r: &mut Rig, obj_id: u64) {
        use reims_vgpu_graphics::wire::{
            RGFX_CMD_COMPUTE_PIPELINE_CREATE, RGFX_CMD_LIBRARY_CREATE, RGFX_LIBRARY_BYTES_OFFSET,
            RgfxComputePipelineCreate, RgfxLibraryCreate, RgfxMsgHeader,
        };
        use zerocopy::IntoBytes as _;
        let air = [1u8, 2, 3, 4];
        let mut library = RgfxLibraryCreate {
            header: RgfxMsgHeader::of(
                RGFX_CMD_LIBRARY_CREATE,
                (RGFX_LIBRARY_BYTES_OFFSET as usize + air.len()).next_multiple_of(8),
                0,
            ),
            obj_id: 30,
            byte_length: air.len() as u64,
            ..RgfxLibraryCreate::default()
        }
        .as_bytes()
        .to_vec();
        library.extend_from_slice(&air);
        assert_eq!(r.dec.decode(&r.device, &library).unwrap(), Ok(()));
        let head = size_of::<RgfxComputePipelineCreate>() as u32;
        let name = b"cmain".as_slice();
        let total = (head as usize + name.len()).next_multiple_of(8);
        let mut pipeline = RgfxComputePipelineCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_COMPUTE_PIPELINE_CREATE, total, 1),
            obj_id,
            function_library_obj_id: 30,
            name_offset: head,
            name_len: name.len() as u32,
            ..RgfxComputePipelineCreate::default()
        }
        .as_bytes()
        .to_vec();
        pipeline.extend_from_slice(name);
        pipeline.resize(total, 0);
        assert_eq!(r.dec.decode(&r.device, &pipeline).unwrap(), Ok(()));
    }

    /// Texture `obj_id` over buffer 10, 32 by 8 BGRA8, whose usage lets a shader write it, and
    /// the image of its shape.
    fn writable_image(r: &mut Rig, obj_id: u64) -> u64 {
        let mark = r.p.call_log().mark();
        let message = surface_texture_as(obj_id, 10, 80, (32, 8), (0x2, 0));
        assert_eq!(r.dec.decode(&r.device, &message).unwrap(), Ok(()));
        views(&r.p.call_log().since(mark))[0].0
    }

    /// Command buffer `cb_obj_id` on queue 1, naming [`BLOCK`] written, of one compute encoder
    /// of `ops`.
    fn computes(r: &mut Rig, cb_obj_id: u64, ops: &[(u16, Vec<u8>)]) {
        use reims_vgpu_graphics::ops::RGFX_OP_ENCODER_BEGIN_COMPUTE;
        encoder_with(r, cb_obj_id, true, RGFX_OP_ENCODER_BEGIN_COMPUTE, ops);
    }

    /// A compute encoder's op that binds pipeline `obj_id`.
    fn bind_pipeline(obj_id: u64) -> (u16, Vec<u8>) {
        use reims_vgpu_graphics::ops::compute::{
            RGFX_OP_COMPUTE_SET_COMPUTE_PIPELINE_STATE, RgfxOpSetPipelineState,
        };
        use zerocopy::IntoBytes as _;
        let m = RgfxOpSetPipelineState {
            pipeline_obj_id: obj_id,
        };
        (
            RGFX_OP_COMPUTE_SET_COMPUTE_PIPELINE_STATE,
            m.as_bytes().to_vec(),
        )
    }

    /// A compute encoder's op that binds texture `obj_id` (0 for nil) at slot `index`.
    fn bind_texture(obj_id: u64, index: u64) -> (u16, Vec<u8>) {
        use reims_vgpu_graphics::ops::compute::{RGFX_OP_COMPUTE_SET_TEXTURE, RgfxOpSetTexture};
        use zerocopy::IntoBytes as _;
        let m = RgfxOpSetTexture {
            texture_obj_id: obj_id,
            index,
        };
        (RGFX_OP_COMPUTE_SET_TEXTURE, m.as_bytes().to_vec())
    }

    /// The slot each pipeline was asked whether its function may write in `calls`.
    fn slots_asked(calls: &[Call]) -> Vec<u64> {
        (calls.iter())
            .filter(|c| c.sel == TEXTURE_SLOT_WRITES)
            .map(|c| c.args[0].as_u64().unwrap_or(u64::MAX))
            .collect()
    }

    /// Whether a download after `ops` in a compute encoder writes back texture 25, a shape's view
    /// whose usage lets a shader write it, with the shapes' usage writes and slot reads counted;
    /// and the slots pipeline 31 was asked of, its answer scripted as `answer` where given.
    fn slot_run(
        answer: Option<Option<bool>>,
        ops: &[(u16, Vec<u8>)],
    ) -> ((bool, u64, u64), Vec<u64>) {
        let mut r = shaped();
        r.dec.surface_caches.set_no_straight_downloads();
        let cache = cache_id(&r);
        compute_pipeline(&mut r, 31);
        if let Some(answer) = answer {
            r.p.script()
                .always(TEXTURE_SLOT_WRITES, Step::value(answer));
        }
        let image = writable_image(&mut r, 25);
        let mark = r.p.call_log().mark();
        computes(&mut r, 0x100, ops);
        let asked = slots_asked(&r.p.call_log().since(mark));
        complete_staged(&r);
        let mark = r.p.call_log().mark();
        let downloaded = download(&r, BLOCK);
        let back = written_back(&r.p.call_log().since(mark));
        complete_staged(&r);
        assert!(downloaded.load(Ordering::SeqCst));
        let written = match back.as_slice() {
            [] => false,
            [only] => {
                assert_eq!(*only, (image, cache, 0));
                true
            }
            _ => panic!("written back more than once: {back:?}"),
        };
        let counts = r.dec.caches().counts().shapes;
        ((written, counts.usage_writes, counts.slot_reads), asked)
    }

    /// A texture whose usage lets a shader write it, bound at a slot that the encoder's pipeline
    /// only reads, leaves its shape clean: a slot bound before the pipeline is asked of once it
    /// is bound, one bound after as it is bound, and each is counted read as the encoder ends
    #[test]
    fn a_slot_its_pipeline_only_reads_leaves_its_shape_clean() {
        let ops = [bind_texture(25, 0), bind_pipeline(31), bind_texture(25, 1)];
        let (seen, asked) = slot_run(Some(Some(false)), &ops);
        assert_eq!(seen, (false, 0, 2));
        assert_eq!(asked, [0, 1]);
    }

    /// A slot that the encoder's pipeline may write writes its texture's shape, once the pipeline
    /// is bound after it; a texture bound at a slot and replaced there before any pipeline is
    /// counted read
    #[test]
    fn a_slot_its_pipeline_may_write_writes_its_shape() {
        let ops = [
            bind_texture(25, 1),
            bind_texture(0, 1),
            bind_texture(25, 0),
            bind_pipeline(31),
        ];
        let (seen, asked) = slot_run(Some(Some(true)), &ops);
        assert_eq!(seen, (true, 0, 1));
        assert_eq!(asked, [0]);
    }

    /// A pipeline that knows no slot's access leaves the texture's usage to decide: one that lets
    /// a shader write it writes its shape, counted; with no pipeline bound in the encoder, nothing
    /// writes it
    #[test]
    fn a_pipeline_that_knows_no_slots_access_leaves_the_usage_to_decide() {
        let (seen, asked) = slot_run(None, &[bind_pipeline(31), bind_texture(25, 0)]);
        assert_eq!(seen, (true, 1, 0));
        assert_eq!(asked, [0]);
        let (seen, asked) = slot_run(None, &[bind_texture(25, 0)]);
        assert_eq!(seen, (false, 0, 1));
        assert!(asked.is_empty());
    }

    /// Every surface takes a device cache: a block named uncached is refused, its pages not named,
    /// counted, so the kext gives it a copy block.
    #[test]
    fn every_surface_takes_a_device_cache() {
        let mut r = rig(16);
        let page = r.page;
        take_shapes(&r);
        assert_eq!(
            r.pages_cached(BLOCK, &[(1, 2)], 2 * page, true),
            RGFX_STATUS_OK
        );
        assert!(r.dec.caches().has(BLOCK));
        let second = BLOCK + 0x8000;
        assert_eq!(
            r.pages_cached(second, &[(3, 2)], 2 * page, false),
            RGFX_STATUS_REFUSED
        );
        assert!(r.dec.views_of_surfaces().by_runs(second).is_none());
        assert!(!r.dec.caches().has(second));
        assert_eq!(r.dec.caches().counts().shapes.uncached_refused, 1);
    }

    /// A copy of one buffer into another ([`super::super::surface_cache::Way`]'s parts).
    const COPY: &str = "copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:";

    /// The (destination, source offset, destination offset, size) of each copy out of `cache`
    /// into another buffer in `calls`.
    fn copies_out(calls: &[Call], cache: u64) -> Vec<(u64, u64, u64, u64)> {
        let id = |a: &Arg| a.as_obj().map_or(0, |o| o.0);
        (calls.iter())
            .filter(|c| c.sel == COPY && id(&c.args[0]) == cache)
            .map(|c| {
                let at = |i: usize| c.args[i].as_u64().unwrap_or(u64::MAX);
                (id(&c.args[2]), at(1), at(3), at(4))
            })
            .collect()
    }

    /// [`shaped`]'s rig with the caches' copies staged, its pages' bytes set first (from page 1,
    /// [`ram_bytes`]); pipeline 31's function writes every texture slot it is asked of.
    fn shaped_staged() -> Rig {
        shaped_staged_with(true)
    }

    /// [`shaped_staged`]'s rig, [`BLOCK`] named with room for its hold word before its runs, as
    /// the kexts lay a block in place out, where `hold_room`; else its runs right past its
    /// header's page, the guest's driver having taken the hold first, so the block has no word.
    fn shaped_staged_with(hold_room: bool) -> Rig {
        use super::super::surface_pages::tests::RAM;
        use reims_vgpu_graphics::wire::{RGFX_SURFACE_PAGES_CACHED, RgfxPageRun};
        let mut r = rig(8);
        let page = r.page;
        take_shapes(&r);
        r.dec.hold_resource_ids(0, 1);
        ram_bytes(&r, 1, 2 * page, Some(0x11));
        let named = if hold_room {
            r.pages_cached(BLOCK, &[(1, 2)], 2 * page, true)
        } else {
            r.dec.set_surface_hold(true);
            let runs = [RgfxPageRun {
                address: RAM + page,
                length: 2 * page,
            }];
            let flags = RGFX_SURFACE_PAGES_CACHED;
            r.pages_of_runs_at(BLOCK, BLOCK + 0x1000, 0, &runs, 2 * page, flags, None)
        };
        assert_eq!(named, RGFX_STATUS_OK);
        queues(&mut r);
        assert_eq!(r.buffer(10, BLOCK, 2 * page), Ok(()));
        compute_pipeline(&mut r, 31);
        r.p.script()
            .always(TEXTURE_SLOT_WRITES, Step::value(Some(true)));
        r
    }

    /// Texture `obj_id` over buffer 10 at byte `offset` of the surface, 32 by 8 BGRA8 at a pitch
    /// of 128 (1 KiB from `offset`), whose usage lets a shader write it, and the image of its
    /// shape.
    fn writable_at(r: &mut Rig, obj_id: u64, offset: u64) -> u64 {
        writable_pitched(r, obj_id, offset, 128)
    }

    /// [`writable_at`]'s texture at a pitch of `bytes_per_row`.
    fn writable_pitched(r: &mut Rig, obj_id: u64, offset: u64, bytes_per_row: u64) -> u64 {
        use reims_vgpu_graphics::wire::RgfxTextureFromIOSurface;
        use zerocopy::{FromBytes as _, IntoBytes as _};
        let message = surface_texture_as(obj_id, 10, 80, (32, 8), (0x2, 0));
        let mut m = RgfxTextureFromIOSurface::read_from_bytes(&message).unwrap();
        m.offset = offset;
        m.bytes_per_row = bytes_per_row;
        let mark = r.p.call_log().mark();
        assert_eq!(r.dec.decode(&r.device, m.as_bytes()).unwrap(), Ok(()));
        views(&r.p.call_log().since(mark))[0].0
    }

    /// Command buffer `cb_obj_id`, naming [`BLOCK`] written, whose compute encoder writes texture
    /// `obj_id` through a slot pipeline 31 writes.
    fn shader_writes(r: &mut Rig, cb_obj_id: u64, obj_id: u64) {
        computes(r, cb_obj_id, &[bind_pipeline(31), bind_texture(obj_id, 0)]);
    }

    /// A download of [`BLOCK`] in `r`, its staging buffer's bytes set to `value` before the
    /// GPU's copy is done, answered once the pages hold them: the shapes it wrote back, each by
    /// (image, buffer, offset), and its copies out of `cache` ([`copies_out`]).
    #[allow(clippy::type_complexity)] // the two lists the tests read
    fn staged_download(
        r: &Rig,
        cache: u64,
        value: u8,
    ) -> (Vec<(u64, u64, u64)>, Vec<(u64, u64, u64, u64)>) {
        let mark = r.p.call_log().mark();
        let done = download(r, BLOCK);
        let calls = r.p.call_log().since(mark);
        let out = copies_out(&calls, cache);
        if let Some(&(staging, ..)) = out.first() {
            buffer_bytes(r, staging, Some(value));
        }
        complete_staged(r);
        assert!(done.load(Ordering::SeqCst), "answered");
        (written_back(&calls), out)
    }

    /// A staged download moves only the bytes the host's copies wrote
    /// into the cache's buffer since its last copy out (the module doc of `surface_cache`,
    /// "Written ranges"): the shape written back, at its place, on the GPU and on the host's
    /// CPU. A shape written next outside the earlier one's bytes moves its own alone, so the
    /// bytes the guest's CPU wrote into the pages since, the earlier shape's among them, stay
    #[test]
    fn a_staged_download_moves_only_the_shapes_written_back() {
        let mut r = shaped_staged();
        r.dec.surface_caches.set_no_straight_downloads();
        let cache = cache_id(&r);
        let length = 2 * r.page;
        let first = writable_at(&mut r, 25, 0);
        let second = writable_at(&mut r, 26, 2048);
        let before = ram_bytes(&r, 1, length, None);

        shader_writes(&mut r, 0x100, 25);
        complete_staged(&r);
        let (back, out) = staged_download(&r, cache, 0xc3);
        assert_eq!(back, [(first, cache, 0)]);
        assert_eq!(out.len(), 1, "{out:?}");
        assert_eq!(
            (out[0].1, out[0].2, out[0].3),
            (0, 0, 1024),
            "the first shape's KiB alone"
        );
        let pages = ram_bytes(&r, 1, length, None);
        assert!(
            pages[..1024].iter().all(|&b| b == 0xc3),
            "the shape's bytes"
        );
        assert_eq!(
            pages[1024..],
            before[1024..],
            "the rest as the pages held them"
        );
        let counts = r.dec.caches().counts();
        assert_eq!(counts.narrowed, 1);
        assert_eq!(counts.unwritten_bytes, length - 1024);

        // The guest's CPU writes the pages, then the GPU the second shape alone.
        let poked = ram_bytes(&r, 1, length, Some(0x55));
        shader_writes(&mut r, 0x101, 26);
        complete_staged(&r);
        let (back, out) = staged_download(&r, cache, 0x3c);
        assert_eq!(back, [(second, cache, 2048)]);
        assert_eq!(out.len(), 1, "{out:?}");
        assert_eq!(
            (out[0].1, out[0].2, out[0].3),
            (2048, 0, 1024),
            "the second shape's KiB alone, at its piece's first byte"
        );
        let pages = ram_bytes(&r, 1, length, None);
        assert!(
            pages[2048..3072].iter().all(|&b| b == 0x3c),
            "the second shape's bytes"
        );
        assert_eq!(
            pages[..2048],
            poked[..2048],
            "the CPU's bytes over the first shape stay"
        );
        assert_eq!(pages[3072..], poked[3072..], "and past the second");
    }

    /// A download of a cache whose buffer holds nothing its pages lack but its dirty shapes'
    /// writes copies those shapes straight into the pages' view, each at its place and pitch:
    /// no write-back into the buffer, no copy out of it, and no memory made for it
    /// (`surface_cache`'s module doc, "Straight downloads"). The buffer then lacks the shape's
    /// write, so a fill through it takes the pages first
    #[test]
    fn a_download_copies_the_dirty_shapes_straight_into_the_pages() {
        let mut r = shaped();
        let (cache, pages) = (cache_id(&r), pages_id(&r));
        let image = texture_image(&mut r, 25, 80, (32, 8));
        write(&mut r, 0x100, 25, (32, 8));
        complete_staged(&r);

        let mark = r.p.call_log().mark();
        let done = download(&r, BLOCK);
        complete_staged(&r);
        assert!(done.load(Ordering::SeqCst), "answered");
        let calls = r.p.call_log().since(mark);
        assert!(
            copies_out(&calls, cache).is_empty(),
            "none out of the buffer"
        );
        assert_eq!(
            written_back(&calls),
            [(image, pages, 0)],
            "the shape straight into the view, at its place"
        );
        let counts = r.dec.caches().counts();
        assert_eq!(counts.shapes.written_back, 0, "none into the buffer");
        assert_eq!(counts.downloads, 1);
        assert_eq!(
            (counts.shapes.downloaded, counts.shapes.downloaded_bytes),
            (1, 32 * 8 * 4)
        );
        let made = r.dec.caches().buffer(BLOCK).unwrap().memory_made();
        assert!(!made, "no memory made for the buffer");

        // A fill through the buffer takes the pages first, the shape's write among them.
        buffer_made(&r);
        let new = texture_image(&mut r, 21, 80, (16, 4));
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 2, 0x101, &[(BLOCK, 0, false)]);
        let calls = r.p.call_log().since(mark);
        assert_eq!(
            ways(&calls, cache),
            ["in"],
            "the pages into the buffer first"
        );
        assert_eq!(fills(&calls), [(cache, 0, new)]);
        assert_eq!(r.dec.caches().counts().buffer_refills, 1);
    }

    /// A download goes through the buffer where the buffer may hold a byte the pages lack beyond
    /// the dirty shapes' writes: here after a blit from buffer 10, the buffer over the surface's
    /// pages, whose bytes the walk cannot tell. A release after a shape's write alone goes
    /// straight, the shape into the pages' view and nothing out of the buffer, as a download
    /// does (`surface_cache`'s module doc, "Straight downloads")
    #[test]
    fn a_download_after_a_write_over_the_buffer_goes_through_it() {
        let mut r = shaped();
        buffer_made(&r);
        let (cache, pages) = (cache_id(&r), pages_id(&r));
        let image = texture_image(&mut r, 25, 80, (32, 8));
        write_from(&mut r, 0x100, 25, (32, 8), 10);
        complete_staged(&r);
        let mark = r.p.call_log().mark();
        let done = download(&r, BLOCK);
        complete_staged(&r);
        assert!(done.load(Ordering::SeqCst), "answered");
        let calls = r.p.call_log().since(mark);
        assert_eq!(written_back(&calls), [(image, cache, 0)], "into the buffer");
        let out = copies_out(&calls, cache);
        assert_eq!(out.len(), 1, "{out:?}");
        assert_eq!(out[0].0, pages, "and the buffer into the pages");

        let mut r = shaped();
        let cache = cache_id(&r);
        let image = texture_image(&mut r, 25, 80, (32, 8));
        write(&mut r, 0x100, 25, (32, 8));
        complete_staged(&r);
        let mark = r.p.call_log().mark();
        let released = release(&r, BLOCK);
        assert!(
            eventually(|| {
                complete_staged(&r);
                released.load(Ordering::SeqCst)
            }),
            "answered"
        );
        let calls = r.p.call_log().since(mark);
        let straight = written_back(&calls);
        assert!(
            matches!(straight[..], [(from, to, 0)] if from == image && to != cache),
            "straight: {straight:?}"
        );
        assert!(
            copies_out(&calls, cache).is_empty(),
            "none out of the buffer"
        );
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!(
            (
                shapes.written_back,
                shapes.downloaded,
                shapes.downloaded_bytes
            ),
            (0, 1, 32 * 8 * 4)
        );
    }

    /// Where the caches' copies are staged, a download copies the dirty shapes straight into a
    /// staging piece at their place in the surface's bytes, and the host's CPU moves their rows
    /// alone into the pages: no write-back into the buffer, no copy out of it, and the bytes
    /// beside the rows as the pages hold them (`surface_cache`'s module doc, "Straight
    /// downloads")
    #[test]
    fn a_staged_download_copies_the_dirty_shapes_straight_into_its_piece() {
        let mut r = shaped_staged();
        let cache = cache_id(&r);
        let length = 2 * r.page;
        let first = writable_at(&mut r, 25, 0);
        writable_at(&mut r, 26, 2048);
        let before = ram_bytes(&r, 1, length, None);

        shader_writes(&mut r, 0x100, 25);
        complete_staged(&r);
        let mark = r.p.call_log().mark();
        let done = download(&r, BLOCK);
        let calls = r.p.call_log().since(mark);
        assert!(
            copies_out(&calls, cache).is_empty(),
            "none out of the buffer"
        );
        let back = written_back(&calls);
        assert_eq!(back.len(), 1, "{back:?}");
        let (image, piece, at) = back[0];
        assert_eq!(
            (image, at),
            (first, 0),
            "the shape at its place in the piece"
        );
        assert_ne!(piece, cache, "into a piece, not the buffer");
        buffer_bytes(&r, piece, Some(0xc3));
        complete_staged(&r);
        assert!(done.load(Ordering::SeqCst), "answered");
        let pages = ram_bytes(&r, 1, length, None);
        assert!(pages[..1024].iter().all(|&b| b == 0xc3), "the shape's rows");
        assert_eq!(
            pages[1024..],
            before[1024..],
            "the rest as the pages held them"
        );
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!((shapes.written_back, shapes.downloaded), (0, 1));
    }

    /// The parts a straight download copies of [`writable_at`]'s texture 25, 1 KiB at the
    /// surface's first byte, in `calls`: of each, the surface's byte it starts at, the image, the
    /// piece, the byte of the piece and its size in texels.
    fn parts_of_1k(calls: &[Call]) -> Vec<(u64, u64, u64, u64, Arg)> {
        use reims_vgpu_vulkan::core::platform::types::MtlOrigin;
        let at_byte = |origin: &Arg| {
            (0..8u64)
                .flat_map(|y| (0..32u64).map(move |x| (x, y)))
                .find(|&(x, y)| *origin == Arg::val(&MtlOrigin { x, y, z: 0 }))
                .map(|(x, y)| y * 128 + x * 4)
                .expect("a texel of the shape")
        };
        (calls.iter())
            .filter(|c| c.sel == TO_BUFFER)
            .map(|c| {
                let id = |i: usize| c.args[i].as_obj().map_or(0, |o| o.0);
                (
                    at_byte(&c.args[3]),
                    id(0),
                    id(5),
                    c.args[6].as_u64().unwrap_or(u64::MAX),
                    c.args[4].clone(),
                )
            })
            .collect()
    }

    /// [`shaped_staged`]'s rig in pieces of 208 bytes, a row and five eighths of its texture 25,
    /// which a shader wrote: its image.
    fn written_over_pieces(r: &mut Rig) -> u64 {
        r.dec.surface_caches.set_staging_piece(208);
        let image = writable_at(r, 25, 0);
        shader_writes(r, 0x100, 25);
        complete_staged(r);
        image
    }

    /// A straight download whose shapes' extent takes more pieces than a copy circulates goes in
    /// rounds, each out of the shape's image into its piece: whole rows in one run, and of a row
    /// that crosses a piece's end each part in its own round, split between texels. The pages
    /// then hold the shape's bytes, each at its place, and those beside it as they were, and no
    /// memory was made for the cache's buffer (`surface_cache`'s module doc, "Straight
    /// downloads")
    #[test]
    fn a_long_straight_download_goes_in_rounds_out_of_the_shapes_image() {
        use reims_vgpu_vulkan::core::num::ToUsize as _;
        let mut r = shaped_staged();
        let image = written_over_pieces(&mut r);
        let cache = cache_id(&r);
        let length = 2 * r.page;
        let before = ram_bytes(&r, 1, length, Some(0x5a));
        let texel_bytes: Vec<u8> = (0..1024u32).map(|at| (at * 7 % 253) as u8).collect();

        let mark = r.p.call_log().mark();
        let done = download(&r, BLOCK);
        // Each part's bytes into its piece as the GPU would copy them, a round at a time.
        let mut seen = 0;
        let mut rounds = 0;
        let mut into = Vec::new();
        while let Some(&round) = r.p.world().committed().first() {
            let parts = parts_of_1k(&r.p.call_log().since(mark));
            for &(from, _, piece, at, _) in &parts[seen..] {
                let end = (from - from % 208 + 208).min(1024);
                let bytes = &texel_bytes[from.to_usize()..end.to_usize()];
                write_buffer(&r, piece, at, bytes);
                into.push(piece);
            }
            seen = parts.len();
            assert!(!done.load(Ordering::SeqCst), "round {rounds}: not answered");
            complete_round(&r, round);
            rounds += 1;
        }
        assert_eq!(rounds, 5, "1 KiB in pieces of 208 bytes");
        assert!(done.load(Ordering::SeqCst), "answered");
        into.sort_unstable();
        into.dedup();
        assert_eq!(into.len(), 2, "two pieces circulate");
        let calls = r.p.call_log().since(mark);
        assert!(
            copies_out(&calls, cache).is_empty(),
            "none out of the buffer"
        );
        let parts = parts_of_1k(&calls);
        assert!(parts.iter().all(|p| p.1 == image), "out of the image");
        // (the surface's byte, the piece's, the texels) of each part, in the rounds' order.
        let got: Vec<(u64, u64, Arg)> = (parts.iter().map(|p| (p.0, p.3, p.4.clone()))).collect();
        assert_eq!(
            got,
            [
                (0, 0, texels(32, 1)),
                (128, 128, texels(20, 1)),
                (208, 0, texels(12, 1)),
                (256, 48, texels(32, 1)),
                (384, 176, texels(8, 1)),
                (416, 0, texels(24, 1)),
                (512, 96, texels(28, 1)),
                (624, 0, texels(4, 1)),
                (640, 16, texels(32, 1)),
                (768, 144, texels(16, 1)),
                (832, 0, texels(16, 1)),
                (896, 64, texels(32, 1)),
            ]
        );
        let pages = ram_bytes(&r, 1, length, None);
        assert_eq!(pages[..1024], texel_bytes[..], "the shape's bytes");
        assert_eq!(pages[1024..], before[1024..], "the rest as it was");
        let made = r.dec.caches().buffer(BLOCK).unwrap().memory_made();
        assert!(!made, "no memory made for the buffer");
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!((shapes.written_back, shapes.downloaded), (0, 1));
    }

    /// A promotion between the rounds of a long straight download leaves the plain image as the
    /// first round found it: nothing writes it, the texture made over it is a view of the storage
    /// image, and a command buffer that writes the surface waits for the last round. The later
    /// rounds copy out of the plain image, which stays until the download landed, though the
    /// texture made over it goes meanwhile (`surface_cache`'s `RoundsFrom`)
    #[test]
    fn a_promotion_between_a_long_downloads_rounds_leaves_its_image_unwritten() {
        use reims_vgpu_vulkan::core::platform::ObjId;
        let mut r = shaped_staged();
        r.dec.surface_caches.set_staging_piece(208);
        let plain = texture_as_image(&mut r, 21, 80, (32, 8), 0x5);
        write(&mut r, 0x100, 21, (32, 8));
        complete_staged(&r);
        let named = handle(&r, 21).0;
        let mark = r.p.call_log().mark();
        let done = download(&r, BLOCK);
        assert_eq!(r.p.world().committed().len(), 2, "two rounds in flight");
        let first = parts_of_1k(&r.p.call_log().since(mark)).len();

        let storage = texture_as_image(&mut r, 25, 80, (32, 8), 0x2);
        write(&mut r, 0x101, 21, (32, 8));
        destroy(&mut r, 21);
        use_surfaces(&mut r, 1, 0x102, &[(BLOCK, 0, false)]);
        let calls = r.p.call_log().since(mark);
        let moved = retargets(&calls);
        assert_eq!(moved.len(), 1, "{moved:?}");
        assert_eq!((moved[0].0, moved[0].1), (named, storage), "promoted");
        let alive = |r: &Rig| r.p.world().find(ObjId(plain)).is_some();
        assert!(alive(&r), "its later rounds read it");
        let own = (calls.iter())
            .find(|c| c.sel == "encodeSignalEvent:value:" && c.args[1].as_u64() == Some(1))
            .and_then(|c| c.args[0].as_obj())
            .expect("the copy's own event");
        assert!(
            (calls.iter()).any(|c| c.sel == "encodeWaitForEvent:value:"
                && c.args[0].as_obj() == Some(own)
                && c.args[1].as_u64() == Some(2)),
            "the writer waits for the last round"
        );

        complete_staged(&r);
        assert!(done.load(Ordering::SeqCst), "answered");
        let calls = r.p.call_log().since(mark);
        let parts = parts_of_1k(&calls);
        assert!(first < 12, "rounds left at the promotion");
        assert_eq!(parts.len(), 12);
        assert!(parts.iter().all(|p| p.1 == plain), "each out of the image");
        let written = (fills(&calls).iter().map(|f| f.2))
            .chain(texture_copies(&calls).iter().map(|c| c.1))
            .any(|into| into == plain);
        assert!(!written, "nothing into it");
        use_surfaces(&mut r, 1, 0x103, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        assert!(!alive(&r), "let go of at the first begin once it landed");
    }

    /// A shape is not moved in place over its pages while a download into them is on its way, as
    /// they lack the bytes of its later rounds: a begin between two rounds leaves it on its own
    /// image, which every round copies out of, and the first begin once the download landed moves
    /// it (`shapes`, "In place")
    #[test]
    fn a_shape_moves_in_place_only_once_a_long_download_landed() {
        let mut r = shaped_staged_deferred();
        r.dec.surface_caches.set_staging_piece(208);
        let made = in_place(&r, |_| None);
        let own = writable_at(&mut r, 25, 0);
        shader_writes(&mut r, 0x100, 25);
        complete_staged(&r);
        attach_pages(&mut r);
        let before = ram_bytes(&r, 1, 2 * r.page, None);
        let mark = r.p.call_log().mark();
        let done = download(&r, BLOCK);
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 0, false)]);
        assert!(!done.load(Ordering::SeqCst), "on its way");
        // An image over the pages would show the command buffer these bytes, not the shader's.
        let pages = ram_bytes(&r, 1, 2 * r.page, None);
        assert_eq!(pages, before, "the pages hold the old bytes");
        assert!(made.lock().is_empty(), "no image in place asked for");
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!(shapes.moved_in_place, 0, "the shape on its own image");
        complete_staged(&r);
        assert!(done.load(Ordering::SeqCst), "answered");
        let calls = r.p.call_log().since(mark);
        assert!(retargets(&calls).is_empty(), "not moved");
        let parts = parts_of_1k(&calls);
        assert_eq!(parts.len(), 12);
        assert!(parts.iter().all(|p| p.1 == own), "each out of its image");

        use_surfaces(&mut r, 1, 0x102, &[(BLOCK, 0, false)]);
        assert_eq!(made.lock().len(), 1, "moved once the pages hold its bytes");
        assert_eq!(r.dec.caches().counts().shapes.moved_in_place, 1);
        complete_staged(&r);
    }

    /// A long straight download the platform refuses a later round of is answered refused, and
    /// its shape is dirty again: the next download copies all of it
    /// (`surface_cache`'s module doc, "Refused copies")
    #[test]
    fn a_long_straight_download_refused_at_a_later_round_takes_its_shape_again() {
        let mut r = shaped_staged();
        written_over_pieces(&mut r);
        let (done, refused) = download_answered(&r, BLOCK);
        r.p.script().push(TO_BUFFER, Step::Nil);
        complete_staged(&r);
        assert!(refused.load(Ordering::SeqCst), "refused");
        assert!(!done.load(Ordering::SeqCst), "never done");

        let mark = r.p.call_log().mark();
        let (done, refused) = download_answered(&r, BLOCK);
        complete_staged(&r);
        assert!(done.load(Ordering::SeqCst) && !refused.load(Ordering::SeqCst));
        let parts = parts_of_1k(&r.p.call_log().since(mark));
        assert_eq!(parts.len(), 12, "every part again: {parts:?}");
    }

    /// Where the caches' copies are staged, a straight download whose copy's command buffer ends
    /// in error, as the Vulkan platform ends each once its device is lost, moves none of its
    /// piece's bytes into the pages and is answered refused; the dirty shape it took is dirty
    /// again, so the next download takes it straight into a piece again and lands its rows
    /// (`surface_cache`'s module doc, "Refused copies")
    #[test]
    fn a_straight_download_whose_copy_ends_in_error_takes_its_shape_again() {
        let mut r = shaped_staged();
        let length = 2 * r.page;
        let first = writable_at(&mut r, 25, 0);
        let before = ram_bytes(&r, 1, length, None);
        shader_writes(&mut r, 0x100, 25);
        complete_staged(&r);

        let mark = r.p.call_log().mark();
        let (done, refused) = download_answered(&r, BLOCK);
        let back = written_back(&r.p.call_log().since(mark));
        assert_eq!(back.len(), 1, "{back:?}");
        let (image, piece, at) = back[0];
        assert_eq!((image, at), (first, 0), "the shape, straight into a piece");
        buffer_bytes(&r, piece, Some(0xc3));
        fail_staged(&r);
        assert!(refused.load(Ordering::SeqCst), "refused");
        assert!(!done.load(Ordering::SeqCst), "never done");
        assert!(
            ram_bytes(&r, 1, length, None) == before,
            "the pages as they were"
        );

        let mark = r.p.call_log().mark();
        let (done, refused) = download_answered(&r, BLOCK);
        let back = written_back(&r.p.call_log().since(mark));
        assert_eq!(back.len(), 1, "{back:?}");
        let (image, piece, at) = back[0];
        assert_eq!(
            (image, at),
            (first, 0),
            "the shape again, straight into a piece"
        );
        buffer_bytes(&r, piece, Some(0xc3));
        complete_staged(&r);
        assert!(done.load(Ordering::SeqCst) && !refused.load(Ordering::SeqCst));
        let pages = ram_bytes(&r, 1, length, None);
        assert!(pages[..1024].iter().all(|&b| b == 0xc3), "the shape's rows");
        assert_eq!(
            pages[1024..],
            before[1024..],
            "the rest as the pages held them"
        );
    }

    /// A new shape over bytes a download still brings to the pages takes the shape's write, not
    /// the pages' older bytes, which the host's CPU reads while the download's copy is in flight:
    /// its fill goes through the cache's buffer, which takes the pages, then on the GPU the shape
    /// the download took, though its texture is gone and more unreferenced shapes than the bound
    /// keeps came after it; so do the shapes of two downloads in flight (`surface_cache`'s module
    /// doc, "Straight fills")
    #[test]
    fn a_shape_made_while_a_download_is_in_flight_takes_the_write_it_brings() {
        for downloads in 1..=2 {
            let mut r = shaped_staged();
            let cache = cache_id(&r);
            let one = writable_at(&mut r, 25, 0);
            let two = writable_at(&mut r, 26, 2048);
            use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
            complete_staged(&r);
            shader_writes(&mut r, 0x101, 25);
            complete_staged(&r);
            let mut done = vec![download(&r, BLOCK)];
            if downloads == 2 {
                shader_writes(&mut r, 0x102, 26);
                done.push(download(&r, BLOCK));
            }
            destroy(&mut r, 25);
            for (n, width) in (1..=6).enumerate() {
                let obj_id = 50 + n as u64;
                texture(&mut r, obj_id, 80, (width, 8));
                destroy(&mut r, obj_id);
            }
            assert!(!done.iter().any(|d| d.load(Ordering::SeqCst)), "in flight");

            let mark = r.p.call_log().mark();
            let new = writable_pitched(&mut r, 27, 0, 256);
            use_surfaces(&mut r, 1, 0x103, &[(BLOCK, 0, false)]);
            let calls = r.p.call_log().since(mark);
            let brought = [(one, cache, 0), (two, cache, 2048)];
            assert_eq!(written_back(&calls), brought[..downloads], "{downloads}");
            let filled = fills(&calls);
            assert!(filled.contains(&(cache, 0, new)), "{filled:?}");
            assert!(first(&calls, TO_BUFFER) < first(&calls, FILL));
            complete_staged(&r);
            assert!(done.iter().all(|d| d.load(Ordering::SeqCst)), "answered");
        }
    }

    /// A new shape over bytes a shape in place over the pages holds takes the write of a command
    /// buffer that has not ended through the cache's buffer too: the pages the host's CPU reads
    /// lack the write until the GPU makes it (`shapes`, "In place")
    #[test]
    fn a_shape_made_while_a_writer_in_place_runs_takes_its_write() {
        let mut r = shaped_staged();
        in_place(&r, |offset| (offset != 0).then_some("pitch"));
        let cache = cache_id(&r);
        let image = writable_at(&mut r, 25, 0);
        assert_eq!(r.dec.caches().counts().shapes.in_place, 1);
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        shader_writes(&mut r, 0x101, 25);
        let mark = r.p.call_log().mark();
        let new = writable_at(&mut r, 27, 512);
        use_surfaces(&mut r, 1, 0x102, &[(BLOCK, 0, false)]);
        let calls = r.p.call_log().since(mark);
        assert_eq!(written_back(&calls), [(image, cache, 0)]);
        assert_eq!(fills(&calls), [(cache, 512, new)]);
        assert!(first(&calls, TO_BUFFER) < first(&calls, FILL));
        complete_staged(&r);
    }

    /// A staged straight download's CPU copy takes a dirty shape's rows that lie at its pitch
    /// with no byte between them as one span, and the rows of a shape whose pitch leaves bytes
    /// between them each apart, those bytes as the pages hold them (`surface_cache`'s module doc,
    /// "Straight downloads")
    #[test]
    fn a_straight_download_copies_rows_at_their_pitch_as_one_span() {
        let mut r = shaped_staged();
        let length = 2 * r.page;
        writable_at(&mut r, 25, 0);
        writable_pitched(&mut r, 26, 2048, 256);
        let before = ram_bytes(&r, 1, length, None);

        shader_writes(&mut r, 0x100, 25);
        complete_staged(&r);
        let whole = 0..1024;
        assert_eq!(
            r.dec.surface_caches.straight_spans(BLOCK),
            Some(vec![whole.clone()]),
            "8 rows of 128 bytes at a pitch of 128: one span"
        );
        shader_writes(&mut r, 0x101, 26);
        complete_staged(&r);
        let apart: Vec<_> = (0..8)
            .map(|row| 2048 + row * 256..2048 + row * 256 + 128)
            .collect();
        assert_eq!(
            r.dec.surface_caches.straight_spans(BLOCK),
            Some([vec![whole], apart.clone()].concat()),
            "8 rows of 128 bytes at a pitch of 256: one span a row"
        );

        let cache = cache_id(&r);
        let mark = r.p.call_log().mark();
        let done = download(&r, BLOCK);
        let calls = r.p.call_log().since(mark);
        assert!(
            copies_out(&calls, cache).is_empty(),
            "none out of the buffer"
        );
        let back = written_back(&calls);
        assert_eq!(back.len(), 2, "{back:?}");
        assert!(
            back.iter()
                .all(|&(_, piece, _)| piece == back[0].1 && piece != cache)
        );
        buffer_bytes(&r, back[0].1, Some(0xc3));
        complete_staged(&r);
        assert!(done.load(Ordering::SeqCst), "answered");
        let pages = ram_bytes(&r, 1, length, None);
        for (at, (&now, &was)) in pages.iter().zip(&before).enumerate() {
            let at = at as u64;
            let moved = at < 1024 || apart.iter().any(|row| row.contains(&at));
            assert_eq!(now, if moved { 0xc3 } else { was }, "byte {at}");
        }
        assert_eq!(r.dec.caches().counts().shapes.downloaded, 2);
    }

    /// A command buffer that may write the block and names an object over the cache's buffer
    /// itself (here a blit from buffer 10, the buffer over the surface's pages) makes the next
    /// staged download move all of the surface's bytes, as the walk cannot tell what it wrote
    /// there; the one after, nothing but a shape written since, moves that shape's alone. The
    /// buffer holds its memory from before the first fill here ([`buffer_made`]): a command that
    /// names one that lacks the pages is dropped
    /// ([`a_command_naming_a_buffer_that_lacks_the_pages_is_dropped_and_fails_its_buffer`])
    #[test]
    fn a_writer_over_the_caches_buffer_makes_the_download_whole() {
        let mut r = shaped_staged();
        r.dec.surface_caches.set_no_straight_downloads();
        buffer_made(&r);
        let cache = cache_id(&r);
        let length = 2 * r.page;
        let first = writable_at(&mut r, 25, 0);

        write_from(&mut r, 0x100, 25, (32, 8), 10);
        complete_staged(&r);
        let (back, out) = staged_download(&r, cache, 0xc3);
        assert_eq!(back, [(first, cache, 0)]);
        assert_eq!(out.len(), 1, "{out:?}");
        assert_eq!((out[0].1, out[0].2, out[0].3), (0, 0, length), "whole");
        let pages = ram_bytes(&r, 1, length, None);
        assert!(pages.iter().all(|&b| b == 0xc3), "every byte");
        assert_eq!(r.dec.caches().counts().narrowed, 0);

        shader_writes(&mut r, 0x101, 25);
        complete_staged(&r);
        let (back, out) = staged_download(&r, cache, 0x3c);
        assert_eq!(back, [(first, cache, 0)]);
        assert_eq!(
            (out[0].1, out[0].2, out[0].3),
            (0, 0, 1024),
            "the shape's alone"
        );
    }

    /// `synchronizeTexture:slice:level:` of texture `obj_id`'s slice 0 and level 0, or, where
    /// `resource`, `synchronizeResource:` of it.
    fn sync_op(obj_id: u64, resource: bool) -> (u16, Vec<u8>) {
        use reims_vgpu_graphics::ops::blit::{
            RGFX_BLIT_RESOURCE_TEXTURE, RGFX_OP_BLIT_SYNCHRONIZE_RESOURCE,
            RGFX_OP_BLIT_SYNCHRONIZE_TEXTURE, RgfxBlitOpSynchronizeResource,
            RgfxBlitOpSynchronizeTexture,
        };
        use zerocopy::IntoBytes as _;
        match resource {
            true => {
                let m = RgfxBlitOpSynchronizeResource {
                    resource_obj_id: obj_id,
                    resource_kind: RGFX_BLIT_RESOURCE_TEXTURE,
                    reserved_0c: 0,
                };
                (RGFX_OP_BLIT_SYNCHRONIZE_RESOURCE, m.as_bytes().to_vec())
            }
            false => {
                let m = RgfxBlitOpSynchronizeTexture {
                    texture_obj_id: obj_id,
                    slice: 0,
                    level: 0,
                };
                (RGFX_OP_BLIT_SYNCHRONIZE_TEXTURE, m.as_bytes().to_vec())
            }
        }
    }

    /// The host's buffer of the guest's buffer [`SOURCE`].
    fn source_id(r: &Rig) -> u64 {
        match r.dec.object(SOURCE) {
            Some(ObjHandle::Buffer(buffer)) => Arg::obj(buffer).as_obj().unwrap().0,
            _ => panic!("buffer {SOURCE} made"),
        }
    }

    /// The guest's command buffer 0x100 that writes texture 21, 32 by 8 BGRA8 over the surface's
    /// first KiB, by a blit from [`SOURCE`], then synchronizes it (`resource`: by
    /// `synchronizeResource:`) in the same blit encoder: the calls from its begin to its commit,
    /// texture 21's image, and where in them the guest's write and its encoder's end are.
    fn write_and_sync(r: &mut Rig, resource: bool) -> (Vec<Call>, u64, usize, usize) {
        let image = texture_image(r, 21, 80, (32, 8));
        source(r);
        let from = source_id(r);
        let mark = r.p.call_log().mark();
        blits_with(
            r,
            0x100,
            true,
            &[write_op(21, (32, 8)), sync_op(21, resource)],
        );
        let calls = r.p.call_log().since(mark);
        let id = |a: &Arg| a.as_obj().map_or(0, |o| o.0);
        let write = (calls.iter())
            .position(|c| c.sel == FILL && id(&c.args[0]) == from)
            .expect("the guest's write");
        let end = (calls[write..].iter())
            .position(|c| c.sel == "endEncoding")
            .map(|at| write + at)
            .expect("its encoder's end");
        (calls, image, write, end)
    }

    /// A guest's `synchronizeTexture:slice:level:` of a texture over a surface, after the blit
    /// that wrote it in the same encoder, copies the write into the surface's pages there, as a
    /// Mac's does (`surface_cache`'s module doc, "Synchronized surfaces"): inside the guest's blit
    /// encoder, before its end and its command buffer's commit, the cache's buffer takes the pages
    /// first (the shape's fill went straight from them), then the texture's shape, then the
    /// buffer goes into the pages through a staging piece; no command buffer of the host's is made
    /// for it. Counted. The cache keeps its record: the shape is dirty at the buffer's finish, so
    /// the download after it copies the write again
    #[test]
    fn a_synchronize_copies_the_write_into_the_pages() {
        let mut r = shaped();
        let cache = cache_id(&r);
        let (calls, image, write, end) = write_and_sync(&mut r, false);
        let inside = &calls[write..end];
        assert_eq!(written_back(inside), [(image, cache, 0)], "the shape");
        assert_eq!(
            ways(inside, cache),
            ["in", "out"],
            "the pages into the buffer, then the buffer into the pages"
        );
        let commits = (calls[write..].iter())
            .filter(|c| c.sel == "commit")
            .count();
        assert_eq!(commits, 1, "the guest's alone");
        assert_eq!(r.dec.caches().counts().synchronized, 1);
        complete_staged(&r);

        let mark = r.p.call_log().mark();
        let downloaded = download(&r, BLOCK);
        complete_staged(&r);
        assert!(downloaded.load(Ordering::SeqCst));
        let calls = r.p.call_log().since(mark);
        assert_eq!(written_back(&calls), [(image, cache, 0)], "again");
        assert_eq!(ways(&calls, cache), ["out"]);
    }

    /// A guest's synchronize of a view of a texture over the cache's buffer itself, which no shape
    /// holds, copies the write into the surface's pages as one of the texture does: inside the
    /// guest's blit encoder, by `synchronizeResource:` and by `synchronizeTexture:slice:level:`
    #[test]
    fn a_synchronize_of_a_view_over_the_buffer_copies_the_write_into_the_pages() {
        use reims_vgpu_graphics::wire::{RGFX_CMD_TEXTURE_VIEW, RgfxMsgHeader, RgfxTextureView};
        use zerocopy::IntoBytes as _;
        let mut r = shaped();
        let cache = cache_id(&r);
        // The platform makes the buffer's memory as it makes a texture over it; the fake does not.
        // Without it the surface's first fill goes past the buffer, whose write is then none.
        buffer_made(&r);
        over_buffer(&mut r, 30, (32, 8));
        let view = RgfxTextureView {
            header: RgfxMsgHeader::of(RGFX_CMD_TEXTURE_VIEW, size_of::<RgfxTextureView>(), 0),
            obj_id: 31,
            parent_obj_id: 30,
            resource_id: 0x40 + 31,
            pixel_format: 252, // Depth32Float
            ..RgfxTextureView::default()
        };
        assert_eq!(r.dec.decode(&r.device, view.as_bytes()).unwrap(), Ok(()));
        source(&mut r);
        let from = source_id(&r);
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        complete_staged(&r);

        for (n, (obj_id, resource)) in (1u64..).zip([(30, false), (31, false), (31, true)]) {
            let mark = r.p.call_log().mark();
            let ops = [write_op(30, (32, 8)), sync_op(obj_id, resource)];
            blits_with(&mut r, 0x100 + n, true, &ops);
            let calls = r.p.call_log().since(mark);
            let of = format!("texture {obj_id}, resource {resource}");
            let id = |a: &Arg| a.as_obj().map_or(0, |o| o.0);
            let write = (calls.iter())
                .position(|c| c.sel == FILL && id(&c.args[0]) == from)
                .expect("the guest's write");
            let end = write + first(&calls[write..], "endEncoding");
            assert!(
                ways(&calls[write..end], cache).contains(&"out"),
                "the buffer into the pages, in the guest's encoder: {of}"
            );
            assert_eq!(r.dec.caches().counts().synchronized, n, "{of}");
            complete_staged(&r);
        }
    }

    /// A write through a texture over the cache's buffer itself, which no shape holds, is copied
    /// out again after a copy of it that ended in error: that download is answered refused, and
    /// the next one copies the buffer again before it is answered done (`surface_cache`'s module
    /// doc, "Refused copies")
    #[test]
    fn a_write_over_the_buffer_is_copied_again_after_a_copy_that_ended_in_error() {
        let mut r = shaped_staged();
        let cache = cache_id(&r);
        buffer_made(&r);
        over_buffer(&mut r, 30, (32, 8));
        source(&mut r);
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        blits_with(&mut r, 0x101, true, &[write_op(30, (32, 8))]);
        complete_staged(&r);

        let asked = |r: &Rig| {
            let mark = r.p.call_log().mark();
            let answers = download_answered(r, BLOCK);
            let calls = copies(&r.p.call_log().since(mark));
            let out = calls.iter().filter(|&&(from, _)| from == cache).count();
            (out, answers)
        };
        let (out, (done, refused)) = asked(&r);
        assert_eq!(out, 1, "the buffer, into a piece");
        fail_staged(&r);
        assert!(refused.load(Ordering::SeqCst) && !done.load(Ordering::SeqCst));

        let (out, (done, refused)) = asked(&r);
        assert_eq!(out, 1, "again");
        complete_staged(&r);
        assert!(done.load(Ordering::SeqCst) && !refused.load(Ordering::SeqCst));
    }

    /// The one command buffer in flight, a download's copy; then, `write` having encoded and the
    /// GPU having ended a write with it in flight still, the copy of a second download, that
    /// download's answers with it.
    #[allow(clippy::type_complexity)] // the two copies and the answers the tests read
    fn copy_behind(
        r: &mut Rig,
        write: impl FnOnce(&mut Rig),
    ) -> (
        [reims_vgpu_vulkan::core::platform::ObjId; 2],
        (Arc<AtomicBool>, Arc<AtomicBool>),
    ) {
        let first = r.p.world().committed();
        let [first] = first[..] else {
            panic!("one copy in flight: {first:?}");
        };
        let behind = |r: &Rig| {
            let mut ids = r.p.world().committed();
            ids.retain(|&id| id != first);
            ids
        };
        write(r);
        while let Some(&id) = behind(r).first() {
            complete_one(r, id);
            r.dec.caches().lands_out().flush();
        }
        let answers = download_answered(r, BLOCK);
        let second = behind(r);
        let [second] = second[..] else {
            panic!("one copy behind it: {second:?}");
        };
        ([first, second], answers)
    }

    /// A download made while the copy of the one before it is in flight moves only what was
    /// written since, so where that copy ends in error its own lands short too, though the GPU
    /// carried it out: it is answered refused, not done over pages that lack the first one's
    /// bytes, and the next download takes the shapes of both (`surface_cache`'s module doc,
    /// "Refused copies")
    #[test]
    fn a_download_behind_a_copy_that_ends_in_error_is_refused_and_both_are_copied_again() {
        let mut r = shaped_staged();
        let one = writable_at(&mut r, 25, 0);
        let two = writable_at(&mut r, 26, 2048);
        shader_writes(&mut r, 0x100, 25);
        complete_staged(&r);
        let asked = |r: &Rig| {
            let mark = r.p.call_log().mark();
            let answers = download_answered(r, BLOCK);
            let back = written_back(&r.p.call_log().since(mark));
            let mut images: Vec<u64> = back.iter().map(|&(image, _, _)| image).collect();
            images.sort_unstable();
            (images, answers)
        };
        let (images, (done, refused)) = asked(&r);
        assert_eq!(images, [one]);

        let mark = r.p.call_log().mark();
        let ([first, second], (done_too, refused_too)) =
            copy_behind(&mut r, |r| shader_writes(r, 0x101, 26));
        let back = written_back(&r.p.call_log().since(mark));
        assert!(back.iter().all(|&(image, _, _)| image == two), "{back:?}");
        fail_one(&r, first, 1);
        complete_one(&r, second);
        r.dec.caches().lands_out().flush();
        assert!(refused.load(Ordering::SeqCst) && !done.load(Ordering::SeqCst));
        assert!(refused_too.load(Ordering::SeqCst) && !done_too.load(Ordering::SeqCst));

        let (images, (done, refused)) = asked(&r);
        let mut both = [one, two];
        both.sort_unstable();
        assert_eq!(images, both, "the shapes of both");
        complete_staged(&r);
        assert!(done.load(Ordering::SeqCst) && !refused.load(Ordering::SeqCst));
    }

    /// The same for writes over the cache's buffer itself, which no shape holds, with the second
    /// copy's end seen first: its download waits for the first copy's, and the next download
    /// copies the buffer again
    #[test]
    fn a_download_behind_a_copy_in_flight_waits_for_it_and_is_refused_with_it() {
        let mut r = shaped_staged();
        let cache = cache_id(&r);
        buffer_made(&r);
        over_buffer(&mut r, 30, (32, 8));
        source(&mut r);
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        blits_with(&mut r, 0x101, true, &[write_op(30, (32, 8))]);
        complete_staged(&r);
        let (done, refused) = download_answered(&r, BLOCK);

        let ([first, second], (done_too, refused_too)) = copy_behind(&mut r, |r| {
            blits_with(r, 0x102, true, &[write_op(30, (32, 8))]);
        });
        complete_one(&r, second);
        r.dec.caches().lands_out().flush();
        let answered = [&done, &refused, &done_too, &refused_too];
        assert!(
            answered.iter().all(|a| !a.load(Ordering::SeqCst)),
            "none yet"
        );
        fail_one(&r, first, 1);
        r.dec.caches().lands_out().flush();
        assert!(refused.load(Ordering::SeqCst) && !done.load(Ordering::SeqCst));
        assert!(refused_too.load(Ordering::SeqCst) && !done_too.load(Ordering::SeqCst));

        let mark = r.p.call_log().mark();
        let (done, refused) = download_answered(&r, BLOCK);
        let calls = copies(&r.p.call_log().since(mark));
        let out = calls.iter().filter(|&&(from, _)| from == cache).count();
        assert_eq!(out, 1, "the buffer again");
        complete_staged(&r);
        assert!(done.load(Ordering::SeqCst) && !refused.load(Ordering::SeqCst));
    }

    /// A guest's `synchronizeTexture:slice:level:` of a texture over a surface whose cache's
    /// copies are staged copies the write into a staging piece inside the guest's blit encoder,
    /// and the host's CPU moves the piece's bytes into the pages once the command buffer
    /// completes, before its `CB_COMPLETE` is posted: a read of the pages as the completion is
    /// posted sees the write (here the piece's bytes, as the test sets them), and the pages'
    /// bytes beside the shape stay as the CPU wrote them
    #[test]
    fn a_synchronize_lands_a_staged_copy_before_the_completion_is_posted() {
        use super::super::surface_pages::tests::RAM;
        let mut r = shaped_staged();
        let cache = cache_id(&r);
        let length = 2 * r.page;
        let before = ram_bytes(&r, 1, length, None);
        let at = r.ram.host_addr(RAM + r.page).unwrap().as_ptr::<u8>() as usize;
        let seen: Arc<Mutex<Vec<Vec<u8>>>> = Arc::default();
        let sink = Arc::clone(&seen);
        r.dec.set_completion_sink(Arc::new(move |_| {
            // SAFETY: the rig's RAM, the surface's first KiB, which no work writes now: its copy
            // into the pages, which the post follows, is done.
            let pages = unsafe { std::slice::from_raw_parts(at as *const u8, 1024) };
            sink.lock().push(pages.to_vec());
        }));
        let (calls, _, write, end) = write_and_sync(&mut r, false);
        let out = copies_out(&calls[write..end], cache);
        assert_eq!(out.len(), 1, "the shape's KiB, into a piece: {out:?}");
        assert_eq!((out[0].1, out[0].3), (0, 1024));
        buffer_bytes(&r, out[0].0, Some(0xc3));
        assert_eq!(
            ram_bytes(&r, 1, length, None),
            before,
            "nothing before it completes"
        );
        assert!(seen.lock().is_empty());
        complete_staged(&r);
        let posted = seen.lock().clone();
        assert!(
            posted.iter().any(|pages| pages.iter().all(|&b| b == 0xc3)),
            "the write in the pages as the completion is posted"
        );
        let after = ram_bytes(&r, 1, length, None);
        assert!(after[..1024].iter().all(|&b| b == 0xc3));
        assert_eq!(after[1024..], before[1024..], "beside the shape: the CPU's");
        assert_eq!(r.dec.caches().counts().synchronized, 1);
    }

    /// A synchronize in the last encoder of a command buffer whose length and encoders would have
    /// it dealt to two threads (`split`, "Two threads at once") copies the write its first encoder
    /// made into the surface's pages, before the buffer's completion is posted: the buffer is
    /// walked whole, as a chunk walked on the helper would not have seen the write, nor its
    /// landing have reached the buffer's completion
    #[test]
    fn a_synchronize_in_a_long_buffer_lands_its_first_encoder_s_write() {
        use reims_vgpu_graphics::ops::{RGFX_OP_ENCODER_BEGIN_BLIT, RGFX_OP_ENCODER_END};
        let mut r = shaped_staged();
        let cache = cache_id(&r);
        texture_image(&mut r, 21, 80, (32, 8));
        source(&mut r);
        r.p.world().split_command_buffers();
        r.dec.set_context(Some(0));
        r.dec.set_deal_min_bytes(Some(0));
        r.dec.set_deal_chunk_bytes(Some(0));
        r.dec.set_helper_first(true);
        let mut ops = vec![write_op(21, (32, 8))];
        for _ in 0..7 {
            ops.push((RGFX_OP_ENCODER_END, Vec::new()));
            ops.push((RGFX_OP_ENCODER_BEGIN_BLIT, Vec::new()));
        }
        ops.push(sync_op(21, false));
        let mark = r.p.call_log().mark();
        blits_with(&mut r, 0x100, true, &ops);
        let out = copies_out(&r.p.call_log().since(mark), cache);
        assert_eq!(out.len(), 1, "the shape's KiB, into a piece: {out:?}");
        assert_eq!((out[0].1, out[0].3), (0, 1024));
        buffer_bytes(&r, out[0].0, Some(0xc3));
        complete_staged(&r);
        let pages = ram_bytes(&r, 1, 1024, None);
        assert!(
            pages.iter().all(|&b| b == 0xc3),
            "the write in the pages: {:x?}",
            &pages[..8]
        );
    }

    /// A command buffer on `queue` that runs `before` ahead of a blit encoder of `ops`, and
    /// `after` behind it, each an op of an event.
    fn blits_between(
        r: &mut Rig,
        (queue, cb_obj_id): (u64, u64),
        before: &[(u16, Vec<u8>)],
        ops: &[(u16, Vec<u8>)],
        after: &[(u16, Vec<u8>)],
    ) {
        use reims_vgpu_graphics::ops::{
            RGFX_OP_ENCODER_BEGIN_BLIT, RGFX_OP_ENCODER_END, RgfxCommandBuffer,
        };
        use zerocopy::{FromBytes as _, IntoBytes as _};
        let uses = encoder_message(cb_obj_id, true, RGFX_OP_ENCODER_BEGIN_BLIT, &[]);
        let head = size_of::<RgfxCommandBuffer>();
        let of = |ops: &[(u16, Vec<u8>)]| -> Vec<u8> {
            (ops.iter())
                .flat_map(|(tag, body)| super::super::cmdbuf::tests::op(*tag, body))
                .collect()
        };
        // The stream of a blit with no op: the uses, then an encoder's begin and its end.
        let begin = of(&[(RGFX_OP_ENCODER_BEGIN_BLIT, Vec::new())]);
        let end = of(&[(RGFX_OP_ENCODER_END, Vec::new())]);
        let at = uses.len() - begin.len() - end.len();
        assert_eq!(uses[at..], [begin.clone(), end.clone()].concat());
        let mut message = uses[..at].to_vec();
        for part in [of(before), begin, of(ops), end, of(after)] {
            message.extend_from_slice(&part);
        }
        let mut m = RgfxCommandBuffer::read_from_bytes(&message[..head]).unwrap();
        m.queue_obj_id = queue;
        m.op_bytes = (message.len() - head) as u64;
        m.header.size = message.len() as u32;
        message[..head].copy_from_slice(m.as_bytes());
        assert_eq!(r.dec.decode(&r.device, &message).unwrap(), Ok(()));
    }

    /// While a synchronize's staged copy is still to land, the guest hears neither of the shared
    /// event its command buffer signals behind it, nor of the end of a command buffer of another
    /// queue that waited for an event, whichever signalled it; one that waited for none is posted
    /// at once. Once the copy has landed the value goes first, then its command buffer's
    /// completion, then the other's (`surface_cache`'s module doc, "Synchronized surfaces").
    #[test]
    fn a_signal_and_a_waiter_s_completion_come_behind_a_synchronize_s_landing() {
        use reims_vgpu_graphics::ops::{RGFX_OP_SIGNAL_EVENT, RGFX_OP_WAIT_EVENT, RgfxOpEvent};
        use zerocopy::IntoBytes as _;
        let mut r = shaped_staged();
        super::super::cmdbuf::tests::create_events(&r.p, &mut r.dec, 0);
        texture_image(&mut r, 21, 80, (32, 8));
        source(&mut r);
        let posted: Arc<Mutex<Vec<(&str, u64)>>> = Arc::default();
        let sink = Arc::clone(&posted);
        r.dec
            .set_signal_sink(Arc::new(move |m| sink.lock().push(("signal", m.value))));
        let sink = Arc::clone(&posted);
        r.dec
            .set_completion_sink(Arc::new(move |m| sink.lock().push(("end", m.cb_obj_id))));
        let event = |tag, event_obj_id, value| {
            let op = RgfxOpEvent {
                event_obj_id,
                value,
            };
            (tag, op.as_bytes().to_vec())
        };
        let signals = [
            event(RGFX_OP_SIGNAL_EVENT, 6, 1),
            event(RGFX_OP_SIGNAL_EVENT, 7, 9),
        ];
        let writes = [write_op(21, (32, 8)), sync_op(21, false)];
        let lands_out = r.dec.caches().lands_out();
        lands_out.hold();
        blits_between(&mut r, (1, 0x100), &[], &writes, &signals);
        r.p.world().complete_all(CompleteOn::Caller);
        blits_between(&mut r, (2, 0x201), &[], &[], &[]);
        r.p.world().complete_all(CompleteOn::Caller);
        assert_eq!(*posted.lock(), [("end", 0x201)], "it waited for no event");
        blits_between(
            &mut r,
            (2, 0x202),
            &[event(RGFX_OP_WAIT_EVENT, 6, 1)],
            &[],
            &[],
        );
        r.p.world().complete_all(CompleteOn::Caller);
        assert_eq!(*posted.lock(), [("end", 0x201)], "the copy is yet to land");
        lands_out.release();
        lands_out.flush();
        assert_eq!(
            *posted.lock(),
            [
                ("end", 0x201),
                ("signal", 9),
                ("end", 0x100),
                ("end", 0x202)
            ]
        );
    }

    /// The platform may run the handlers of a command buffer that waited for another's event
    /// before those of that one, whose staged synchronize has then not begun to land: it begins
    /// ahead of them (`CommandBuffer::owes`), so the waiter's end is posted once the bytes are in
    /// the pages all the same, with the other's handlers yet to run.
    #[test]
    fn a_waiter_completed_before_a_synchronize_s_own_handlers_waits_for_its_landing() {
        use reims_vgpu_graphics::ops::{RGFX_OP_SIGNAL_EVENT, RGFX_OP_WAIT_EVENT, RgfxOpEvent};
        use zerocopy::IntoBytes as _;
        let mut r = shaped_staged();
        super::super::cmdbuf::tests::create_events(&r.p, &mut r.dec, 0);
        texture_image(&mut r, 21, 80, (32, 8));
        source(&mut r);
        let posted: Arc<Mutex<Vec<u64>>> = Arc::default();
        let sink = Arc::clone(&posted);
        r.dec
            .set_completion_sink(Arc::new(move |m| sink.lock().push(m.cb_obj_id)));
        let event = |tag| {
            let op = RgfxOpEvent {
                event_obj_id: 6,
                value: 1,
            };
            (tag, op.as_bytes().to_vec())
        };
        let before = r.p.world().committed();
        let writes = [write_op(21, (32, 8)), sync_op(21, false)];
        blits_between(
            &mut r,
            (1, 0x100),
            &[],
            &writes,
            &[event(RGFX_OP_SIGNAL_EVENT)],
        );
        let first: Vec<_> = (r.p.world().committed().into_iter())
            .filter(|id| !before.contains(id))
            .collect();
        blits_between(&mut r, (2, 0x202), &[event(RGFX_OP_WAIT_EVENT)], &[], &[]);
        let second: Vec<_> = (r.p.world().committed().into_iter())
            .filter(|id| !before.contains(id) && !first.contains(id))
            .collect();
        let lands_out = r.dec.caches().lands_out();
        lands_out.hold();
        // The GPU has passed the first's end, whose handlers are held.
        for &id in &first {
            r.p.world().pay_owed(id);
        }
        for &id in &second {
            complete_one(&r, id);
        }
        assert!(posted.lock().is_empty(), "the copy is yet to land");
        lands_out.release();
        lands_out.flush();
        assert_eq!(*posted.lock(), [0x202]);
        for &id in &first {
            complete_one(&r, id);
        }
        lands_out.flush();
        assert_eq!(*posted.lock(), [0x202, 0x100]);
    }

    /// A download's staged bytes go into the pages before those of a synchronize encoded after it,
    /// though the platform runs the synchronize's command buffer's handlers first, the download's
    /// being of the host's transfer queue: the download's landing is owed to those that complete
    /// behind it, so the newer write stays in the pages, and is there as the synchronize's
    /// completion is posted. With the download refused by its command buffer's error the
    /// synchronize lands alone, and with the download still on the GPU the synchronize waits for
    /// nothing of it: the guest may owe the GPU the event that lets it run
    #[test]
    fn a_synchronize_lands_over_a_download_before_it_whose_handlers_come_later() {
        #[derive(Clone, Copy, Debug, PartialEq)]
        enum Download {
            Ended,
            Failed,
            Running,
        }
        for ends in [Download::Ended, Download::Failed, Download::Running] {
            let mut r = shaped_staged();
            let cache = cache_id(&r);
            let posted: Arc<Mutex<Vec<u64>>> = Arc::default();
            let sink = Arc::clone(&posted);
            r.dec
                .set_completion_sink(Arc::new(move |m| sink.lock().push(m.cb_obj_id)));
            texture_image(&mut r, 21, 80, (32, 8));
            source(&mut r);
            blits_with(&mut r, 0x100, true, &[write_op(21, (32, 8))]);
            r.p.world().complete_all(CompleteOn::Caller);
            let mark = r.p.call_log().mark();
            let (done, refused) = download_answered(&r, BLOCK);
            let download = r.p.world().committed();
            assert_eq!(download.len(), 1, "{ends:?}");
            // Straight from the shape's image into a piece.
            let calls = r.p.call_log().since(mark);
            let out: Vec<_> = calls.iter().filter(|c| c.sel == TO_BUFFER).collect();
            assert_eq!(out.len(), 1, "{ends:?}: the shape's KiB: {out:?}");
            buffer_bytes(&r, out[0].args[5].as_obj().unwrap().0, Some(0x22));
            let mark = r.p.call_log().mark();
            blits_with(
                &mut r,
                0x101,
                true,
                &[write_op(21, (32, 8)), sync_op(21, false)],
            );
            let out = copies_out(&r.p.call_log().since(mark), cache);
            assert_eq!(out.len(), 1, "{ends:?}: the shape's KiB: {out:?}");
            buffer_bytes(&r, out[0].0, Some(0xc3));

            if ends == Download::Ended {
                // The GPU has passed its end, its handlers held.
                r.p.world().pay_owed(download[0]);
            }
            for id in r.p.world().committed() {
                if id != download[0] {
                    complete_one(&r, id);
                }
            }
            let lands_out = r.dec.caches().lands_out();
            lands_out.flush();
            assert_eq!(*posted.lock(), [0x100, 0x101], "{ends:?}: posted");
            let newer = |r: &Rig| ram_bytes(r, 1, 1024, None).iter().all(|&b| b == 0xc3);
            assert!(newer(&r), "{ends:?}: the synchronized write in the pages");
            assert!(!done.load(Ordering::SeqCst), "{ends:?}: not answered yet");
            match ends {
                Download::Ended => complete_one(&r, download[0]),
                Download::Failed => fail_one(&r, download[0], 1),
                Download::Running => continue,
            }
            lands_out.flush();
            assert_eq!(done.load(Ordering::SeqCst), ends == Download::Ended);
            assert_eq!(refused.load(Ordering::SeqCst), ends == Download::Failed);
            assert!(newer(&r), "{ends:?}: the older bytes not over the newer");
        }
    }

    /// A synchronize with no write since a download took the surface's copies what the download
    /// took by itself while that has not landed, so the write is in the pages as the synchronize's
    /// completion is posted though the download is still on the GPU, which may wait there for an
    /// event the guest signals only then; straight from the shape's image, with the buffer
    /// refilled first, and through the buffer. One behind a download that failed copies it too.
    /// Once the download landed, the pages hold the write and a synchronize copies nothing
    #[test]
    fn a_synchronize_behind_a_download_in_flight_copies_what_it_took() {
        #[derive(Clone, Copy, Debug, PartialEq)]
        enum Download {
            Running,
            Failed,
            Landed,
        }
        for straight in [true, false] {
            for ends in [Download::Running, Download::Failed, Download::Landed] {
                let of = format!("straight {straight}, {ends:?}");
                let mut r = shaped_staged();
                if !straight {
                    r.dec.surface_caches.set_no_straight_downloads();
                }
                let cache = cache_id(&r);
                let posted: Arc<Mutex<Vec<u64>>> = Arc::default();
                let sink = Arc::clone(&posted);
                r.dec
                    .set_completion_sink(Arc::new(move |m| sink.lock().push(m.cb_obj_id)));
                texture_image(&mut r, 21, 80, (32, 8));
                source(&mut r);
                blits_with(&mut r, 0x100, true, &[write_op(21, (32, 8))]);
                r.p.world().complete_all(CompleteOn::Caller);
                let (done, _) = download_answered(&r, BLOCK);
                let download = r.p.world().committed();
                assert_eq!(download.len(), 1, "{of}");
                let lands_out = r.dec.caches().lands_out();
                match ends {
                    Download::Running => {}
                    Download::Failed => fail_one(&r, download[0], 1),
                    Download::Landed => complete_one(&r, download[0]),
                }
                lands_out.flush();
                let mark = r.p.call_log().mark();
                blits_with(&mut r, 0x101, true, &[sync_op(21, false)]);
                let calls = r.p.call_log().since(mark);
                let (back, out) = (written_back(&calls), copies_out(&calls, cache));
                if ends == Download::Landed {
                    assert!(out.is_empty(), "{of}: the pages hold the write: {out:?}");
                    assert!(done.load(Ordering::SeqCst), "{of}");
                    continue;
                }
                assert_eq!(out.len(), 1, "{of}: the shape's KiB: {out:?}");
                assert_eq!((back.len(), out[0].3), (1, 1024), "{of}: {back:?}");
                buffer_bytes(&r, out[0].0, Some(0xc3));
                for id in r.p.world().committed() {
                    if id != download[0] {
                        complete_one(&r, id);
                    }
                }
                lands_out.flush();
                assert_eq!(*posted.lock(), [0x100, 0x101], "{of}: posted");
                let pages = ram_bytes(&r, 1, 1024, None);
                assert!(pages.iter().all(|&b| b == 0xc3), "{of}: in the pages");
                assert!(!done.load(Ordering::SeqCst), "{of}: not answered yet");
            }
        }
    }

    /// A command buffer whose synchronize's staged copy is still to land has left its queue's
    /// count as its completion handler ended, its `CB_COMPLETE` unposted: a save's read of the
    /// command buffers in flight ([`GraphicsDecoder::buffers_in_flight`]) answers none only once
    /// the copy has landed and the completion is posted, as a snapshot records neither
    #[test]
    #[allow(clippy::disallowed_methods)] // test scaffolding: the save's thread
    fn no_buffer_is_in_flight_only_once_its_staged_synchronize_has_landed() {
        let mut r = shaped_staged();
        let posted = Arc::new(AtomicU64::new(0));
        let sink = Arc::clone(&posted);
        r.dec.set_completion_sink(Arc::new(move |_| {
            sink.fetch_add(1, Ordering::SeqCst);
        }));
        write_and_sync(&mut r, false);
        let lands_out = r.dec.caches().lands_out();
        lands_out.hold();
        r.p.world().complete_all(CompleteOn::Caller);
        assert_eq!(posted.load(Ordering::SeqCst), 0, "its landing is held");
        let (dec, seen) = (r.dec.sibling(), Arc::clone(&posted));
        let saving = std::thread::spawn(move || {
            let buffers = dec.buffers_in_flight();
            (buffers, seen.load(Ordering::SeqCst))
        });
        std::thread::sleep(std::time::Duration::from_millis(100));
        lands_out.release();
        assert_eq!(saving.join().unwrap(), (0, 1));
    }

    /// A guest's `synchronizeTexture:slice:level:` of a texture over a surface whose cache's
    /// copies are staged, in a command buffer that ends in error, moves none of its staging
    /// piece's bytes into the pages: its `CB_COMPLETE` is posted with the pages as they were,
    /// which keep them (`surface_cache`'s module doc, "Synchronized surfaces")
    #[test]
    fn a_synchronize_whose_command_buffer_ends_in_error_lands_none_of_its_staged_copy() {
        use super::super::surface_pages::tests::RAM;
        let mut r = shaped_staged();
        let cache = cache_id(&r);
        let length = 2 * r.page;
        let before = ram_bytes(&r, 1, length, None);
        let at = r.ram.host_addr(RAM + r.page).unwrap().as_ptr::<u8>() as usize;
        let seen: Arc<Mutex<Vec<Vec<u8>>>> = Arc::default();
        let sink = Arc::clone(&seen);
        r.dec.set_completion_sink(Arc::new(move |_| {
            // SAFETY: the rig's RAM, the surface's first KiB, which no work writes now.
            let pages = unsafe { std::slice::from_raw_parts(at as *const u8, 1024) };
            sink.lock().push(pages.to_vec());
        }));
        let (calls, _, write, end) = write_and_sync(&mut r, false);
        let out = copies_out(&calls[write..end], cache);
        assert_eq!(out.len(), 1, "the shape's KiB, into a piece: {out:?}");
        buffer_bytes(&r, out[0].0, Some(0xc3));
        fail_staged(&r);
        let posted = seen.lock().clone();
        assert!(!posted.is_empty(), "its completion posted");
        assert!(
            posted.iter().all(|pages| pages[..] == before[..1024]),
            "the pages as they were as the completion is posted"
        );
        assert!(
            ram_bytes(&r, 1, length, None) == before,
            "the pages as they were"
        );
    }

    /// A guest's `synchronizeTexture:slice:level:` or `synchronizeResource:` of a texture whose
    /// shape lies in place over the surface's pages, after the blit that wrote it, copies nothing:
    /// the image is the pages, which hold the write already, so the cache's buffer takes neither
    /// the pages nor the shape, holds no memory, and no piece takes the shape's rows, whose bytes
    /// as of the synchronize would land over what the buffer's later work wrote through the
    /// image. The download that follows copies nothing either, the write counted as one the
    /// pages took. The rig's image in place is a buffer of the fake's own, not its RAM, so a
    /// landing would show in the pages (`shapes`, "In place")
    #[test]
    fn a_synchronize_of_a_shape_in_place_copies_nothing() {
        use reims_vgpu_vulkan::core::testkit::impls::resource::MAKE_MEMORY;
        for resource in [false, true] {
            let mut r = shaped_staged();
            let made = in_place(&r, |_| None);
            let cache = cache_id(&r);
            let length = 2 * r.page;
            let before = ram_bytes(&r, 1, length, None);
            let (calls, _, write, end) = write_and_sync(&mut r, resource);
            assert_eq!(made.lock().len(), 1, "its shape in place");
            let synced = &calls[write..end];
            let copied = copies(synced);
            assert!(copied.is_empty(), "no copy between buffers: {copied:?}");
            assert!(written_back(synced).is_empty(), "nor of the shape");
            complete_staged(&r);

            let (back, out) = staged_download(&r, cache, 0xc3);
            assert!(back.is_empty() && out.is_empty(), "{back:?} {out:?}");
            assert!(
                ram_bytes(&r, 1, length, None) == before,
                "no copy landed in the pages"
            );
            assert_eq!(r.p.call_log().count(MAKE_MEMORY), 0, "no memory made");
            let counts = r.dec.caches().counts();
            assert_eq!((counts.synchronized, counts.buffer_refills), (0, 0));
            let shapes = counts.shapes;
            assert_eq!(
                (
                    shapes.in_place_writes,
                    shapes.in_place_dirty,
                    shapes.written_back
                ),
                (1, 0, 0),
                "the pages took the write"
            );
        }
    }

    /// After a synchronize of a shape in place, which copies nothing, each reader of the cache's
    /// buffer still gets the write: a new shape over the same bytes that does not lie in place is
    /// filled from the pages as they are then, or, while the writer runs, from the buffer once
    /// the image went into it; a texture over the buffer itself has the buffer take the pages
    /// first; and a texture the image does not take gets the image's texels (`shapes`, "In
    /// place"). The test sets the pages' bytes for the GPU's write
    #[test]
    fn a_reader_of_the_buffer_after_a_synchronize_in_place_gets_the_write() {
        #[derive(Clone, Copy, Debug, PartialEq)]
        enum Reader {
            Shape,
            ShapeWhileItRuns,
            OverTheBuffer,
            Wider,
        }
        for reader in [
            Reader::Shape,
            Reader::ShapeWhileItRuns,
            Reader::OverTheBuffer,
            Reader::Wider,
        ] {
            let mut r = shaped_staged();
            in_place(&r, |offset| (offset != 0).then_some("pitch"));
            let cache = cache_id(&r);
            let length = 2 * r.page;
            let (_, image, ..) = write_and_sync(&mut r, false);
            assert_eq!(r.dec.caches().counts().shapes.in_place, 1);
            if reader != Reader::ShapeWhileItRuns {
                complete_staged(&r);
            }
            let pages = ram_bytes(&r, 1, length, Some(0x5a));
            let mark = r.p.call_log().mark();
            match reader {
                Reader::Shape | Reader::ShapeWhileItRuns => {
                    let new = writable_at(&mut r, 27, 512);
                    use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 0, false)]);
                    let calls = r.p.call_log().since(mark);
                    let filled = fills(&calls);
                    assert_eq!(filled.len(), 1, "{reader:?}: {filled:?}");
                    let (from, at, to) = filled[0];
                    assert_eq!(to, new, "{reader:?}");
                    if reader == Reader::Shape {
                        assert_ne!(from, cache, "straight from the pages");
                        assert_eq!(at, 0, "its bytes alone in the piece");
                        assert!(
                            buffer_bytes(&r, from, None)[..1024] == pages[512..1536],
                            "the pages as they are now"
                        );
                    } else {
                        assert_eq!((from, at), (cache, 512), "through the buffer");
                        assert_eq!(written_back(&calls), [(image, cache, 0)]);
                        assert!(first(&calls, TO_BUFFER) < first(&calls, FILL));
                    }
                }
                Reader::OverTheBuffer => {
                    over_buffer(&mut r, 30, (32, 8));
                    let calls = r.p.call_log().since(mark);
                    let into: Vec<u64> = (copies(&calls).into_iter())
                        .filter(|&(_, to)| to == cache)
                        .map(|(from, _)| from)
                        .collect();
                    assert_eq!(into.len(), 1, "the pages into the buffer: {into:?}");
                    assert!(
                        buffer_bytes(&r, into[0], None)[..1024] == pages[..1024],
                        "the pages as they are now"
                    );
                    assert_eq!(r.dec.caches().counts().buffer_refills, 1);
                }
                Reader::Wider => {
                    let wider = texture_as_image(&mut r, 28, 80, (32, 8), 0x5);
                    let calls = r.p.call_log().since(mark);
                    assert_eq!(texture_copies(&calls), [(image, wider)]);
                }
            }
            complete_staged(&r);
        }
    }

    /// A synchronize copies as before where another shape of the surface, not in place, holds a
    /// write the pages lack: written by the same encoder, by an earlier command buffer, or by
    /// this one while an earlier one's write through the shape in place still runs. The buffer
    /// takes the pages first, read by the host's CPU before the GPU wrote them, so the shape in
    /// place goes into the buffer over them with the other's write; the pages take the other
    /// shape's rows alone, then and at the next download (`shapes`, "In place")
    #[test]
    fn a_synchronize_beside_a_write_out_of_place_copies_the_shape_in_place_over_the_refill() {
        // What wrote the shape out of place, and whether the shape in place is dirty after.
        for (case, dirty) in [("the same", true), ("an earlier", true), ("this", false)] {
            let mut r = shaped_staged();
            in_place(&r, |offset| (offset != 0).then_some("pitch"));
            let cache = cache_id(&r);
            let length = 2 * r.page;
            let inside = writable_at(&mut r, 25, 0);
            let apart = writable_at(&mut r, 26, 2048);
            assert_eq!(r.dec.caches().counts().shapes.in_place, 1);
            use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
            complete_staged(&r);
            let before = ram_bytes(&r, 1, length, None);
            source(&mut r);
            let from = source_id(&r);
            let (write_in, write_apart) = (write_op(25, (32, 8)), write_op(26, (32, 8)));
            let ops = match case {
                "the same" => vec![write_in, write_apart, sync_op(25, false)],
                "an earlier" => {
                    blits_with(&mut r, 0x101, true, &[write_apart]);
                    complete_staged(&r);
                    vec![write_in, sync_op(25, false)]
                }
                _ => {
                    blits_with(&mut r, 0x101, true, &[write_in]);
                    vec![write_apart, sync_op(26, false)]
                }
            };
            let mark = r.p.call_log().mark();
            blits_with(&mut r, 0x102, true, &ops);
            let calls = r.p.call_log().since(mark);
            let id = |a: &Arg| a.as_obj().map_or(0, |o| o.0);
            let write = (calls.iter())
                .position(|c| c.sel == FILL && id(&c.args[0]) == from)
                .expect("the guest's write");
            let end = write + first(&calls[write..], "endEncoding");
            let synced = &calls[write..end];
            let refilled = (synced.iter())
                .position(|c| c.sel == COPY && id(&c.args[2]) == cache)
                .expect("the pages into the buffer");
            assert!(
                refilled < first(synced, TO_BUFFER),
                "{case}: the pages first"
            );
            let mut back = written_back(synced);
            back.sort_unstable();
            back.dedup();
            let mut both = [(inside, cache, 0), (apart, cache, 2048)];
            both.sort_unstable();
            assert_eq!(back, both, "{case}: both writes over them");
            // The GPU copies both shapes' rows into the piece; the CPU lands the other's alone.
            let out = copies_out(synced, cache);
            let others =
                |out: &[(u64, u64, u64, u64)]| out.iter().any(|c| (c.1, c.3) == (2048, 1024));
            assert!(others(&out), "{case}: the other's rows: {out:?}");
            for &(piece, ..) in &out {
                buffer_bytes(&r, piece, Some(0xc3));
            }
            complete_staged(&r);
            let holds = |value: u8| {
                let pages = ram_bytes(&r, 1, length, None);
                (pages.iter().zip(&before).enumerate()).all(|(at, (&now, &was))| {
                    now == if (2048..3072).contains(&at) {
                        value
                    } else {
                        was
                    }
                })
            };
            assert!(holds(0xc3), "{case}: the other's rows alone in the pages");
            assert_eq!(r.dec.caches().counts().synchronized, 1);

            let (mut back, out) = staged_download(&r, cache, 0x3c);
            back.sort_unstable();
            let brought = if dirty {
                both.to_vec()
            } else {
                vec![(apart, cache, 2048)]
            };
            assert_eq!(back, brought, "{case}: the download's");
            assert!(others(&out), "{case}: the other's rows again: {out:?}");
            assert!(holds(0x3c), "{case}: the other's rows alone again");
        }
    }

    /// A staged download after a writer that wrote nothing the host copied into the cache's
    /// buffer (the block's one shape plain, which no shader writes, so a writer whose walk saw
    /// it write no shape wrote none) moves nothing and makes no staging buffer, counted, and is
    /// answered; its buffer,
    /// which lacks the pages its shape's straight fill took, takes none of them, and makes no
    /// memory, so the next fill goes straight again. Nor does a release
    /// after another such writer
    #[test]
    fn a_staged_download_with_nothing_written_moves_nothing() {
        use reims_vgpu_vulkan::core::testkit::impls::resource::MAKE_MEMORY;
        let mut r = shaped_staged();
        let cache = cache_id(&r);
        let length = 2 * r.page;
        texture_as_image(&mut r, 25, 80, (32, 8), 0x1);
        let before = ram_bytes(&r, 1, length, None);
        // A writer of the block whose encoder binds no texture.
        computes(&mut r, 0x100, &[bind_pipeline(31)]);
        complete_staged(&r);
        assert_eq!(r.dec.caches().counts().shapes.straight_fills, 1);
        let mark = r.p.call_log().mark();
        let (back, out) = staged_download(&r, cache, 0xc3);
        assert!(back.is_empty() && out.is_empty(), "{back:?} {out:?}");
        let sels = r.p.call_log().sels_since(mark);
        assert!(
            !sels.contains(&reims_vgpu_vulkan::core::testkit::impls::device::SCRATCH_BUFFER),
            "no staging buffer made"
        );
        assert_eq!(ram_bytes(&r, 1, length, None), before);
        let counts = r.dec.caches().counts();
        assert_eq!((counts.narrowed, counts.narrowed_none), (1, 1));
        assert_eq!(
            counts.buffer_refills, 0,
            "nor a fill of the buffer that lacks the pages"
        );
        assert_eq!(r.p.call_log().count(MAKE_MEMORY), 0, "no memory made");
        assert_eq!(r.dec.caches().live().buffer_made_bytes, 0);

        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 3, false)]);
        complete_staged(&r);
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!(shapes.straight_fills, 2, "straight again");
        computes(&mut r, 0x102, &[bind_pipeline(31)]);
        complete_staged(&r);
        let released = release(&r, BLOCK);
        complete_staged(&r);
        assert!(released.load(Ordering::SeqCst));
        assert_eq!(r.p.call_log().count(MAKE_MEMORY), 0, "nor for the release");
    }

    /// Where the caches' copies are staged, a fill of a cache whose buffer holds no memory copies
    /// a shape's bytes straight from the pieces the host's CPU copied the pages into, none into
    /// the buffer: the shape's rows go in a run while they lie in one piece, and a row that
    /// crosses a piece's end goes in two parts split there, each at its own texels, counted. A
    /// later copy through the buffer takes the pages as they are then, not as the fill read
    /// them: bytes the guest's CPU wrote into the pages between the two, under no lock, reach the
    /// buffer, where a fill through the buffer kept the bytes it read (`surface_cache`'s module
    /// doc, "Straight fills")
    #[test]
    fn a_staged_straight_fill_splits_a_row_at_its_pieces_end() {
        use reims_vgpu_vulkan::core::platform::types::MtlOrigin;
        use reims_vgpu_vulkan::core::testkit::impls::resource::MAKE_MEMORY;
        let mut r = shaped_staged();
        r.dec.surface_caches.set_no_straight_downloads();
        const PIECE: u64 = 960;
        r.dec.surface_caches.set_staging_piece(PIECE);
        let cache = cache_id(&r);
        let length = 2 * r.page;
        // 32 by 8 at a pitch of 128 from byte 64, which its pieces are laid from: row 7, bytes 960
        // to 1088, crosses the first one's end, byte 1024.
        let image = writable_at(&mut r, 25, 64);
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 2, false)]);
        let calls = r.p.call_log().since(mark);
        complete_staged(&r);
        assert!(
            copies(&calls).iter().all(|&(_, to)| to != cache),
            "none into the buffer"
        );
        assert_eq!(r.p.call_log().count(MAKE_MEMORY), 0, "no memory made");
        let filled = fills(&calls);
        assert_eq!(filled.len(), 3, "{filled:?}");
        let (head, tail) = (filled[0].0, filled[2].0);
        assert_ne!(head, tail, "two pieces");
        assert_eq!(
            filled,
            [(head, 0, image), (head, 896, image), (tail, 0, image)]
        );
        let parts: Vec<(Arg, Arg)> = (calls.iter())
            .filter(|c| c.sel == FILL)
            .map(|c| (c.args[4].clone(), c.args[8].clone()))
            .collect();
        let origin = |x, y| Arg::val(&MtlOrigin { x, y, z: 0 });
        assert_eq!(
            parts,
            [
                (texels(32, 7), origin(0, 0)),
                (texels(16, 1), origin(0, 7)),
                (texels(16, 1), origin(16, 7))
            ]
        );
        let sh = r.dec.caches().counts().shapes;
        let straight = (
            sh.straight_fills,
            sh.straight_copies,
            sh.straight_split_rows,
        );
        assert_eq!(straight, (1, 3, 1));

        // The guest's CPU writes the pages with no lock, then a shader the shape.
        let poked = ram_bytes(&r, 1, length, Some(0x55));
        shader_writes(&mut r, 0x101, 25);
        complete_staged(&r);
        let mark = r.p.call_log().mark();
        let done = download(&r, BLOCK);
        let calls = r.p.call_log().since(mark);
        let into: Vec<u64> = (copies(&calls).into_iter())
            .filter(|&(_, to)| to == cache)
            .map(|(from, _)| from)
            .collect();
        assert_eq!(
            into.len() as u64,
            length.div_ceil(PIECE),
            "the pages into the buffer, by piece"
        );
        let held: Vec<u8> = (into.iter())
            .flat_map(|&piece| buffer_bytes(&r, piece, None)[..PIECE as usize].to_vec())
            .take(length as usize)
            .collect();
        assert!(held == poked, "the pages as they are now");
        assert_eq!(written_back(&calls), [(image, cache, 64)]);
        complete_staged(&r);
        assert!(done.load(Ordering::SeqCst), "answered");
        assert_eq!(r.dec.caches().counts().buffer_refills, 1);
    }

    /// Each make of an image in place over the pages the rig's decoder asked, as (usage, offset,
    /// pitch), in order ([`in_place`]).
    type InPlaceMade = Arc<Mutex<Vec<(u64, u64, u64)>>>;

    /// The rig's decoder makes each new shape's image in place over its pages where it may
    /// (`shapes`, "In place"), the fake's texture over the import's buffer standing in for one,
    /// or refuses a make at a byte of the surface for the why `refuse` answers there, a why that
    /// depends on the buffer or its place: each make asked, in order.
    fn in_place(r: &Rig, refuse: fn(u64) -> Option<&'static str>) -> InPlaceMade {
        in_place_of(r, None, move |offset, _| {
            refuse(offset).map(InPlaceRefused::of)
        })
    }

    /// [`in_place`]'s, every import of the pages lying in the `memory` kind of memory
    /// (`ApiPlatform::pages_memory_kind`), and a make at a byte of the surface of a descriptor
    /// refused as `refuse` answers there. The guest's driver took the hold (`shapes`, "The
    /// hold"); the fake copies no byte out and back, so runs no fence.
    fn in_place_of(
        r: &Rig,
        memory: Option<&'static str>,
        refuse: impl Fn(u64, &TextureDesc) -> Option<InPlaceRefused> + Send + Sync + 'static,
    ) -> InPlaceMade {
        let p = Arc::clone(&r.p);
        let made = InPlaceMade::default();
        let kept = Arc::clone(&made);
        r.dec.set_surface_hold(true);
        r.dec.set_surface_in_place(
            Arc::new(
                move |_: &<FakePlatform as Platform>::Device,
                      over: &<FakePlatform as Platform>::Buffer,
                      desc: &TextureDesc,
                      (offset, bytes_per_row): (u64, u64),
                      _: &mut dyn RestoreFence| {
                    kept.lock().push((desc.usage, offset, bytes_per_row));
                    if let Some(refused) = refuse(offset, desc) {
                        return Err(refused);
                    }
                    let descriptor = p.texture_descriptor(desc);
                    match over.new_texture(&descriptor, offset, bytes_per_row) {
                        Some(image) => Ok(image),
                        _ => Err(InPlaceRefused::of("fake")),
                    }
                },
            ),
            memory,
        );
        made
    }

    /// The rig's decoder asks, before each import of the pages for an image in place, the
    /// platform's answer `refuse` gives (`ApiPlatform::shape_image_refused`), of the surface's
    /// length, the byte of it, and the descriptor: each ask, as (length, offset, pitch), in order.
    fn refused_ahead(
        r: &Rig,
        refuse: impl Fn(u64, &TextureDesc) -> Option<InPlaceRefused> + Send + Sync + 'static,
    ) -> InPlaceMade {
        let asked = InPlaceMade::default();
        let kept = Arc::clone(&asked);
        r.dec.set_surface_refused_ahead(Arc::new(
            move |_: &<FakePlatform as Platform>::Device,
                  length: u64,
                  desc: &TextureDesc,
                  (offset, bytes_per_row): (u64, u64)| {
                kept.lock().push((length, offset, bytes_per_row));
                refuse(offset, desc)
            },
        ));
        asked
    }

    /// The rig's decoder makes each new shape's image in place over its pages as rt makes one
    /// over host memory's import on a device of one memory: the image made, the bytes under it
    /// copied out of the surface's pages (the rig's RAM from page 1), and those bytes copied back
    /// over the pages once the image is home (rt's restore, `rt-over-copies-host-memory-restore`;
    /// metal2vulkan-runtime's `Buffer::new_texture` docs: "A host write to those bytes from
    /// another thread while the make runs may be lost"). `window` runs between the copy out and
    /// the copy back: the seam a test parks the make in. The make runs its fence around the two
    /// copies as rt runs it (rt's `RestoreFence`): `before` ahead of the copy out, a refusal
    /// making nothing, and `after` once the bytes are back. The guest's driver took the hold
    /// (`shapes`, "The hold"). Each make asked, in order ([`in_place`]).
    fn in_place_restoring(r: &Rig, window: impl Fn() + Send + Sync + 'static) -> InPlaceMade {
        in_place_restoring_with(r, || {}, window)
    }

    /// [`in_place_restoring`]'s, `ahead` run as each make has its image and before its fence's
    /// `before`: where the guest's or the host's work meets the make between its decision and the
    /// hold.
    fn in_place_restoring_with(
        r: &Rig,
        ahead: impl Fn() + Send + Sync + 'static,
        window: impl Fn() + Send + Sync + 'static,
    ) -> InPlaceMade {
        in_place_restoring_in(r, None, ahead, window)
    }

    /// [`in_place_restoring_with`]'s, every import of the pages lying in the `memory` kind of
    /// memory (`ApiPlatform::pages_memory_kind`), where the caches know before the import that a
    /// make over it copies the pages' bytes out and back.
    fn in_place_restoring_in(
        r: &Rig,
        memory: Option<&'static str>,
        ahead: impl Fn() + Send + Sync + 'static,
        window: impl Fn() + Send + Sync + 'static,
    ) -> InPlaceMade {
        use super::super::surface_pages::tests::RAM;
        use reims_vgpu_vulkan::core::num::ToUsize as _;
        let p = Arc::clone(&r.p);
        let pages = r.ram.host_addr(RAM + r.page).unwrap().as_ptr::<u8>() as usize;
        let made = InPlaceMade::default();
        let kept = Arc::clone(&made);
        r.dec.set_surface_hold(true);
        r.dec.set_surface_in_place(
            Arc::new(
                move |_: &<FakePlatform as Platform>::Device,
                      over: &<FakePlatform as Platform>::Buffer,
                      desc: &TextureDesc,
                      (offset, bytes_per_row): (u64, u64),
                      fence: &mut dyn RestoreFence| {
                    kept.lock().push((desc.usage, offset, bytes_per_row));
                    let descriptor = p.texture_descriptor(desc);
                    let image = match over.new_texture(&descriptor, offset, bytes_per_row) {
                        Some(image) => image,
                        _ => return Err(InPlaceRefused::of("fake")),
                    };
                    ahead();
                    fence.before().map_err(InPlaceRefused::of)?;
                    let length = over.length().to_usize();
                    let start = offset.to_usize().min(length);
                    let end = (start + (desc.height * bytes_per_row).to_usize()).min(length);
                    // SAFETY: the surface's pages in the rig's RAM, as long as the import over
                    // them, which no work of the test's uses now.
                    let bytes = unsafe { std::slice::from_raw_parts(pages as *const u8, length) };
                    let saved = bytes[start..end].to_vec();
                    window();
                    // SAFETY: as above.
                    let bytes = unsafe { std::slice::from_raw_parts_mut(pages as *mut u8, length) };
                    bytes[start..end].copy_from_slice(&saved);
                    fence.after();
                    Ok(image)
                },
            ),
            memory,
        );
        made
    }

    /// The thread a guest's lock runs on ([`lock_and_write`]), until joined.
    type LockThread = Arc<Mutex<Option<std::thread::JoinHandle<()>>>>;

    /// Joins the guest's lock `thread` started ([`lock_and_write`]), where it was.
    fn join_lock(thread: &LockThread) {
        if let Some(thread) = thread.lock().take() {
            thread.join().expect("the guest's lock");
        }
    }

    /// Whether `done`, which a thread the make's window ([`in_place_restoring`]) started sets past
    /// its call, is set within the window: returns once it is, or once the thread's call waits
    /// for the make (`hold_begin_waits`), however late the thread comes.
    fn done_or_waits(caches: &super::super::Caches<FakePlatform>, done: &AtomicBool) -> bool {
        assert!(
            crate::graphics::tests::eventually(|| {
                done.load(Ordering::SeqCst) || caches.lock().counts().shapes.hold_begin_waits > 0
            }),
            "the thread neither went on nor waited"
        );
        done.load(Ordering::SeqCst)
    }

    /// The guest's read-write lock of the rig's surface, as the kext takes one of a surface its
    /// GPU wrote nothing of since its pages last took the cache, which asks the host nothing,
    /// where the guest's driver took the hold (`shapes`, "The hold"), on a thread of its own: the
    /// surface's CPU generation moved to `generation` in [`BLOCK`]'s header, a full fence, then,
    /// while the block's hold word ([`HOLD_AT`], in its hold page) is raised, `RGFX_SURFACE_HOLD_WAITED` set beside it and the
    /// word looked at again; then the first KiB of the surface (from page 1 of the rig's RAM)
    /// written with `value` by the CPU, and unlocked, which asks nothing either. The closure
    /// starts the lock and returns once it wrote, or waits on the hold: callable from the make's
    /// window ([`in_place_restoring`]). The thread, for [`join_lock`].
    #[allow(clippy::disallowed_methods)] // test scaffolding: the guest's lock on a thread of its own
    fn lock_and_write(
        r: &Rig,
        generation: u64,
        value: u8,
    ) -> (impl Fn() + Send + Sync + 'static, LockThread) {
        use super::super::surface_cache::CPU_GEN_OFFSET;
        use super::super::surface_pages::tests::RAM;
        use reims_vgpu_graphics::wire::{RGFX_SURFACE_HOLD_RAISED, RGFX_SURFACE_HOLD_WAITED};
        use std::sync::atomic::{AtomicU32, AtomicU64};
        let base = r.dec.region.base() as usize;
        let pages = r.ram.host_addr(RAM + r.page).unwrap().as_ptr::<u8>() as usize;
        let thread = LockThread::default();
        let started = Arc::clone(&thread);
        let wrote = Arc::new(AtomicBool::new(false));
        let start = move || {
            // SAFETY: the block's header and hold word in the rig's region, the header's u64 at
            // 16 and the word, which the host reads and writes atomically alone, as the guest
            // does.
            let (gen_at, hold_at) = unsafe {
                (
                    AtomicU64::from_ptr((base + (BLOCK + CPU_GEN_OFFSET) as usize) as *mut u64),
                    AtomicU32::from_ptr((base + HOLD_AT as usize) as *mut u32),
                )
            };
            let done = Arc::clone(&wrote);
            let lock = std::thread::spawn(move || {
                gen_at.store(generation, Ordering::SeqCst);
                std::sync::atomic::fence(Ordering::SeqCst);
                while hold_at.load(Ordering::SeqCst) & RGFX_SURFACE_HOLD_RAISED != 0 {
                    hold_at.fetch_or(RGFX_SURFACE_HOLD_WAITED, Ordering::SeqCst);
                    std::thread::sleep(std::time::Duration::from_micros(200));
                }
                // SAFETY: the rig's RAM, a KiB from page 1 of it, which no other work of the
                // test's uses now.
                unsafe { std::ptr::write_bytes(pages as *mut u8, value, 1024) };
                done.store(true, Ordering::SeqCst);
            });
            *started.lock() = Some(lock);
            let waits = || hold_at.load(Ordering::SeqCst) & RGFX_SURFACE_HOLD_WAITED != 0;
            let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
            while !wrote.load(Ordering::SeqCst) && !waits() {
                assert!(
                    std::time::Instant::now() < until,
                    "the guest's lock went nowhere"
                );
                std::thread::yield_now();
            }
        };
        (start, thread)
    }

    /// The imports of a surface's pages in `calls`: the platform's no-copy buffers over them,
    /// each a buffer of a descriptor that sets `noCopy`.
    fn imports(calls: &[Call]) -> usize {
        let no_copy = |c: &&Call| format!("{:?}", c.args).contains("no_copy: true");
        (calls.iter())
            .filter(|c| c.sel == "newBufferWithDescriptor:")
            .filter(no_copy)
            .count()
    }

    /// A refusal in place that holds for every buffer of the kind of memory every import of the
    /// pages lies in (on rt, a cause that rt's `Buffer::texture_copy_cause` names as the
    /// descriptor's and that kind's alone, here `host-memory`) is kept by the image's
    /// descriptor: a later make of the same descriptor, at another place, is refused for the
    /// same why with no import of the pages and nothing asked of the platform, counted by why
    /// and among the refusals so known. One of another descriptor still imports the pages and
    /// asks (`shapes`, "In place")
    #[test]
    fn a_descriptor_refused_for_its_kind_of_memory_imports_no_pages_again() {
        let mut r = shaped_staged();
        let host = InPlaceRefused {
            memory: Some("host-memory"),
            ..InPlaceRefused::of("host-memory")
        };
        let made = in_place_of(&r, Some("host-memory"), move |_, desc| {
            (desc.height == 8).then_some(host)
        });
        let code = "rt-shape-in-place-refused-host-memory";
        let (was, known_was) = (counted(code), counted(shapes::IN_PLACE_KNOWN_REFUSALS));
        let mark = r.p.call_log().mark();
        writable_at(&mut r, 25, 0);
        assert_eq!(imports(&r.p.call_log().since(mark)), 1, "the first imports");
        let mark = r.p.call_log().mark();
        writable_at(&mut r, 26, 2048);
        let calls = r.p.call_log().since(mark);
        assert_eq!(
            imports(&calls),
            0,
            "no import for the descriptor refused so"
        );
        assert_eq!(made.lock().len(), 1, "the platform asked once");
        assert_eq!(
            calls.iter().filter(|c| c.sel == IMAGE).count(),
            1,
            "the platform's own image"
        );
        assert_eq!(counted(code) - was, 2);
        assert_eq!(counted(shapes::IN_PLACE_KNOWN_REFUSALS) - known_was, 1);
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!(
            (
                shapes.in_place_refused,
                shapes.in_place_known,
                shapes.in_place
            ),
            (2, 1, 0)
        );

        // Another descriptor, 16 by 4, imports the pages and is made in place.
        complete_staged(&r);
        let mark = r.p.call_log().mark();
        texture_as_image(&mut r, 27, 80, (16, 4), 0x2);
        assert_eq!(imports(&r.p.call_log().since(mark)), 1, "asked");
        assert_eq!(made.lock().len(), 2);
        assert_eq!(r.dec.caches().counts().shapes.in_place, 1);
    }

    /// A refusal in place for the pitch, which holds for every buffer of the kind of memory every
    /// import of the pages lies in, is kept by the image's descriptor and its pitch: a later
    /// make of the same descriptor at that pitch, at another place, is refused for it with no
    /// import of the pages, and one at another pitch imports them and is made in place
    /// (`shapes`, "In place")
    #[test]
    fn a_descriptor_refused_for_its_pitch_imports_no_pages_again_at_that_pitch() {
        let mut r = shaped_staged();
        let made = in_place_of(&r, Some("host-memory"), |offset, _| {
            (offset < 4096).then_some(InPlaceRefused {
                memory: Some("host-memory"),
                bytes_per_row: Some(128),
                ..InPlaceRefused::of("pitch")
            })
        });
        let mark = r.p.call_log().mark();
        writable_pitched(&mut r, 25, 0, 128);
        assert_eq!(imports(&r.p.call_log().since(mark)), 1, "the first imports");
        complete_staged(&r);
        let mark = r.p.call_log().mark();
        writable_pitched(&mut r, 26, 2048, 128);
        assert_eq!(imports(&r.p.call_log().since(mark)), 0, "the pitch's again");
        assert_eq!(made.lock().len(), 1, "the platform asked once");
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!((shapes.in_place_refused, shapes.in_place_known), (2, 1));

        complete_staged(&r);
        let mark = r.p.call_log().mark();
        writable_pitched(&mut r, 27, 4096, 256);
        assert_eq!(imports(&r.p.call_log().since(mark)), 1, "another pitch");
        assert_eq!(made.lock().len(), 2);
        assert_eq!(r.dec.caches().counts().shapes.in_place, 1);
    }

    /// An image in place the platform refuses before the import has no page of its surface
    /// imported (an import made and freed unused is one no submission used), and nothing asked of
    /// the maker: the shape takes the platform's own image, refused for the platform's why. A
    /// refusal of the place (here `render-reach`) is asked again at the next make of the
    /// descriptor, which imports nothing either; one of the pitch is known from then on, with
    /// nothing asked; and a make the platform refuses nothing of imports the pages and is made
    /// in place (`shapes`, "In place")
    #[test]
    fn a_make_refused_ahead_of_the_import_imports_nothing() {
        let place = InPlaceRefused::of("render-reach");
        let pitch = InPlaceRefused {
            memory: Some("host-memory"),
            bytes_per_row: Some(128),
            ..InPlaceRefused::of("pitch")
        };
        // Each make asks for its shape's kind's usage, then for the texture's.
        for (refused, asks, known) in [(place, 4, 0), (pitch, 3, 1)] {
            let code = format!("rt-shape-in-place-refused-{}", refused.why);
            let was = counted(&code);
            let mut r = shaped_staged();
            let length = 2 * r.page;
            let made = in_place_of(&r, Some("host-memory"), |_, _| None);
            let asked = refused_ahead(&r, move |_, desc| (desc.height == 8).then_some(refused));
            let mark = r.p.call_log().mark();
            writable_at(&mut r, 25, 0);
            complete_staged(&r);
            writable_at(&mut r, 26, 2048);
            complete_staged(&r);
            let calls = r.p.call_log().since(mark);
            assert_eq!(imports(&calls), 0, "{refused:?}: no import");
            assert!(made.lock().is_empty(), "{refused:?}: no image asked");
            let images = calls.iter().filter(|c| c.sel == IMAGE).count();
            assert_eq!(images, 2, "{refused:?}: the platform's own images");
            assert_eq!(asked.lock()[0], (length, 0, 128), "{refused:?}");
            assert_eq!(asked.lock().len(), asks, "{refused:?}");
            assert_eq!(counted(&code) - was, 2, "{refused:?}: counted by its why");
            let shapes = r.dec.caches().counts().shapes;
            assert_eq!(
                (shapes.in_place_refused, shapes.in_place_known),
                (2, known),
                "{refused:?}"
            );

            let mark = r.p.call_log().mark();
            texture_as_image(&mut r, 27, 80, (16, 4), 0x2);
            assert_eq!(imports(&r.p.call_log().since(mark)), 1, "{refused:?}");
            assert_eq!(asked.lock().len(), asks + 2, "{refused:?}: asked first");
            assert_eq!(made.lock().len(), 1, "{refused:?}");
            assert_eq!(r.dec.caches().counts().shapes.in_place, 1, "{refused:?}");
        }
    }

    /// A move in place asks the platform before the import as a make does: one refused there
    /// imports no page and leaves the shape on its own image for good (`shapes`, "In place")
    #[test]
    fn a_move_refused_ahead_of_the_import_imports_nothing() {
        let mut r = shaped_staged_deferred();
        let made = in_place(&r, |_| None);
        let asked = refused_ahead(&r, |_, _| Some(InPlaceRefused::of("render-reach")));
        written_before_its_pages(&mut r);
        let mark = r.p.call_log().mark();
        for cb in [0x201, 0x202] {
            use_surfaces(&mut r, 1, cb, &[(BLOCK, 0, false)]);
            complete_staged(&r);
        }
        assert_eq!(imports(&r.p.call_log().since(mark)), 0);
        assert!(made.lock().is_empty());
        assert_eq!(asked.lock().len(), 1, "asked once: refused for good");
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!(
            (shapes.moved_in_place, shapes.moved_in_place_refused),
            (0, 1)
        );
    }

    /// Where every make in place copies the pages' bytes out and back, one asked while a
    /// command buffer in flight uses the surface is refused as `busy` before the pages are
    /// imported, as its hold would be refused after; the next begin once the buffer has finished
    /// imports them and moves the shape in place (`shapes`, "In place")
    #[test]
    fn a_make_over_a_busy_cache_imports_nothing() {
        let mut r = shaped_staged();
        let made = in_place_of(&r, Some("host-memory"), |_, _| None);
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 0, false)]);
        let code = "rt-shape-in-place-refused-busy";
        let was = counted(code);
        let mark = r.p.call_log().mark();
        writable_at(&mut r, 25, 0);
        assert_eq!(imports(&r.p.call_log().since(mark)), 0);
        assert!(made.lock().is_empty(), "no image asked");
        assert_eq!(counted(code) - was, 1);
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!((shapes.in_place, shapes.hold_busy), (0, 1));

        complete_staged(&r);
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x102, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        assert_eq!(imports(&r.p.call_log().since(mark)), 1, "at the move");
        assert_eq!(made.lock().len(), 1);
        assert_eq!(r.dec.caches().counts().shapes.moved_in_place, 1);
    }

    /// A make over pages a process holds a no-copy buffer over too, while a command buffer of
    /// that process's is committed and not completed, is refused as `busy` before the pages are
    /// imported, though the buffer names no surface: its shaders may write the pages through the
    /// first import, whose writes the second would undo. The begin after its end moves the shape
    /// in place. One over other pages, and one the process maps read-only, refuse nothing
    /// (`shapes`, "The hold")
    #[test]
    fn a_make_over_pages_a_no_copy_buffer_s_work_may_write_imports_nothing() {
        use reims_vgpu_graphics::wire::{RGFX_SURFACE_PAGES_PRIVATE, RGFX_SURFACE_PAGES_READ_ONLY};
        let over = BLOCK + 0x8000;
        let read_only = RGFX_SURFACE_PAGES_PRIVATE | RGFX_SURFACE_PAGES_READ_ONLY;
        // The surface's pages are 1 and 2.
        for (first, pages, flags, refuses) in [
            (2, 2, RGFX_SURFACE_PAGES_PRIVATE, true),
            (0, 4, RGFX_SURFACE_PAGES_PRIVATE, true),
            (3, 2, RGFX_SURFACE_PAGES_PRIVATE, false),
            (2, 2, read_only, false),
        ] {
            let case = format!("{pages} pages from page {first}, flags {flags:#x}");
            let mut r = shaped_staged();
            r.dec.set_view_imports(Arc::new(|_, _, _, _, then| {
                Some((0x1000_0000, then, crate::platform::fake_known_switch()))
            }));
            let made = in_place_of(&r, Some("host-memory"), |_, _| None);
            let named = r.pages_flagged(over, 0, &[(first, pages)], pages * r.page, flags);
            assert_eq!(named, RGFX_STATUS_OK, "{case}");
            assert_ne!(r.dec.pages_address(&r.device, over), 0, "{case}: imported");
            use_flagged(&mut r, 2, 0x101, &[]);
            assert_eq!(r.p.world().committed().len(), 1, "{case}: in flight");

            let mark = r.p.call_log().mark();
            writable_at(&mut r, 25, 0);
            let at_the_make = usize::from(!refuses);
            assert_eq!(imports(&r.p.call_log().since(mark)), at_the_make, "{case}");
            assert_eq!(made.lock().len(), at_the_make, "{case}");
            let shapes = r.dec.caches().counts().shapes;
            assert_eq!(shapes.hold_busy, u64::from(refuses), "{case}");

            complete_staged(&r);
            use_surfaces(&mut r, 1, 0x102, &[(BLOCK, 0, false)]);
            complete_staged(&r);
            assert_eq!(imports(&r.p.call_log().since(mark)), 1, "{case}: once");
            assert_eq!(made.lock().len(), 1, "{case}");
            let shapes = r.dec.caches().counts().shapes;
            assert_eq!(shapes.moved_in_place, u64::from(refuses), "{case}");
        }
    }

    /// A no-copy buffer's pages about to be imported, which a surface's image in place lies over
    /// too, wait for the command buffer that writes the image, though the buffer's process is not
    /// the writer's, and a begin that uses the surface then waits until the import is made. Past
    /// the bound the wait ends with the work in flight, counted. Pages that are none of the
    /// surface's, and those of a read-only block, whose import is a copy, wait for nothing
    /// (`surface_pages`, "An import over pages imported already")
    #[test]
    fn an_import_of_a_surface_s_pages_waits_for_its_writers() {
        use super::super::surface_pages::tests::RAM;
        use reims_vgpu_graphics::wire::{
            RGFX_SURFACE_PAGES_PRIVATE, RGFX_SURFACE_PAGES_READ_ONLY, RgfxPageRun, RgfxSurfacePages,
        };
        use std::time::Duration;
        let mut r = shaped_staged();
        r.dec.set_view_imports(Arc::new(|_, _, _, _, then| {
            Some((0x1000_0000, then, crate::platform::fake_known_switch()))
        }));
        in_place_of(&r, Some("host-memory"), |_, _| None);
        writable_at(&mut r, 25, 0);
        assert_eq!(r.dec.caches().counts().shapes.in_place, 1);
        let page = r.page;
        // The hold of an import of two pages from `first`; the surface's are 1 and 2.
        let hold = move |dec: &GraphicsDecoder<FakePlatform>, first: u64, flags: u32| {
            let pages = RgfxSurfacePages {
                context: 1,
                block_offset: BLOCK + 0x8000,
                block_size: 0x2000,
                length: 2 * page,
                run_count: 1,
                ..RgfxSurfacePages::default()
            };
            let runs = [RgfxPageRun {
                address: RAM + first * page,
                length: 2 * page,
            }];
            let over = dec.imports_anew(&pages, &runs, flags);
            over.map(|over| dec.hold_surface_writers(&over))
        };
        let read_only = RGFX_SURFACE_PAGES_PRIVATE | RGFX_SURFACE_PAGES_READ_ONLY;

        shader_writes(&mut r, 0x100, 25);
        assert!(hold(&r.dec, 3, RGFX_SURFACE_PAGES_PRIVATE).is_some());
        assert!(hold(&r.dec, 2, read_only).is_none());
        let code = "rt-pages-import-over-work";
        let was = counted(code);
        let short = Duration::from_millis(50);
        let long = Duration::from_secs(10);
        std::thread::scope(|scope| {
            let (held, holds) = std::sync::mpsc::channel();
            let (let_go, lets_go) = std::sync::mpsc::channel::<()>();
            let dec = r.dec.sibling();
            scope.spawn(move || {
                let hold = hold(&dec, 2, RGFX_SURFACE_PAGES_PRIVATE);
                held.send(hold.is_some()).unwrap();
                let _ = lets_go.recv_timeout(long);
                drop(hold);
            });
            assert!(holds.recv_timeout(short).is_err(), "it waits for the write");
            complete_staged(&r);
            assert_eq!(holds.recv_timeout(long), Ok(true), "the write ended");

            let caches = Arc::clone(&r.dec.surface_caches);
            let waits = move || caches.lock().counts().shapes.hold_begin_waits;
            scope.spawn(move || {
                assert!(
                    crate::graphics::tests::eventually(|| waits() == 1),
                    "the begin waits for the import"
                );
                let_go.send(()).unwrap();
            });
            use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 0, true)]);
        });
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!((shapes.hold_begin_waits, shapes.hold_begin_gave_up), (1, 0));
        assert_eq!(counted(code), was, "imported over no work");
        complete_staged(&r);

        shader_writes(&mut r, 0x102, 25);
        std::thread::scope(|scope| {
            let (held, holds) = std::sync::mpsc::channel();
            let dec = r.dec.sibling();
            scope.spawn(move || {
                let hold = hold(&dec, 2, RGFX_SURFACE_PAGES_PRIVATE);
                held.send(hold.is_some()).unwrap();
            });
            let past = (0..1000).any(|_| {
                r.p.world().clock.advance(super::super::IMPORT_WAIT / 4);
                holds.recv_timeout(Duration::from_millis(10)) == Ok(true)
            });
            assert!(past, "the wait ends at its bound");
        });
        assert_eq!(counted(code) - was, 1, "imported over the work");
        complete_staged(&r);
    }

    /// A refusal in place that depends on the buffer or its place (here `alignment`), and one
    /// over a buffer of another kind of memory than every import of the pages lies in (here
    /// `own`, as on rt a copy of pages whose pointer it refused), is not kept: a later make of
    /// the same descriptor imports the pages and asks the platform again (`shapes`, "In place")
    #[test]
    fn a_refusal_of_a_place_or_of_another_memory_is_asked_again() {
        let place = InPlaceRefused::of("alignment");
        let copy = InPlaceRefused {
            memory: Some("own"),
            ..InPlaceRefused::of("linear")
        };
        for refused in [place, copy] {
            let mut r = shaped_staged();
            let made = in_place_of(&r, Some("host-memory"), move |_, _| Some(refused));
            writable_at(&mut r, 25, 0);
            complete_staged(&r);
            let mark = r.p.call_log().mark();
            writable_at(&mut r, 26, 2048);
            let calls = r.p.call_log().since(mark);
            assert_eq!(imports(&calls), 1, "{refused:?}: imported again");
            assert_eq!(made.lock().len(), 2, "{refused:?}: asked again");
            let shapes = r.dec.caches().counts().shapes;
            assert_eq!((shapes.in_place_refused, shapes.in_place_known), (2, 0));
        }
    }

    /// Where the platform makes a shape's image in place over its pages, a new shape asks for one
    /// first, of the usage its texture declares, at its place and pitch, counted with no bytes of
    /// the caches' budget (`shapes`, "In place"). A shader's write through it is in the pages:
    /// the buffer lacks them after it, and the download that follows copies nothing, no
    /// write-back into the buffer, nothing straight into the pages and nothing out of the buffer
    #[test]
    fn a_shape_in_place_moves_nothing_at_its_download() {
        let mut r = shaped_staged();
        let made = in_place(&r, |_| None);
        let cache = cache_id(&r);
        writable_at(&mut r, 25, 0);
        assert_eq!(*made.lock(), [(0x2, 0, 128)]);
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!(
            (shapes.made, shapes.in_place, shapes.in_place_bytes),
            (1, 1, 32 * 8 * 4)
        );
        assert_eq!(shapes.made_bytes, 0, "no bytes of the budget");

        shader_writes(&mut r, 0x100, 25);
        complete_staged(&r);
        let mark = r.p.call_log().mark();
        let done = download(&r, BLOCK);
        let calls = r.p.call_log().since(mark);
        complete_staged(&r);
        assert!(done.load(Ordering::SeqCst), "answered");
        assert!(written_back(&calls).is_empty(), "no write-back");
        assert!(
            copies_out(&calls, cache).is_empty(),
            "nothing out of the buffer"
        );
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!(
            (
                shapes.in_place_writes,
                shapes.in_place_dirty,
                shapes.downloaded,
                shapes.written_back
            ),
            (1, 0, 0, 0)
        );
    }

    /// A download of a surface whose one shape lies in place, asked while a command buffer that
    /// wrote it runs, is answered as that one ends; asked after it, at once, with no command
    /// buffer of its own, which would wait behind the GPU's other work
    #[test]
    fn a_download_of_a_shape_in_place_waits_for_its_writers_alone() {
        let mut r = shaped_staged();
        in_place(&r, |_| None);
        writable_at(&mut r, 25, 0);
        shader_writes(&mut r, 0x100, 25);
        let done = download(&r, BLOCK);
        assert!(!done.load(Ordering::SeqCst), "its writer has not ended");
        complete_staged(&r);
        assert!(done.load(Ordering::SeqCst), "answered as it ended");

        shader_writes(&mut r, 0x101, 25);
        complete_staged(&r);
        let done = download(&r, BLOCK);
        assert!(done.load(Ordering::SeqCst), "answered at once");
        assert!(r.p.world().committed().is_empty(), "no command buffer");
        let done = download(&r, BLOCK);
        assert!(done.load(Ordering::SeqCst), "nothing written since");
        let counts = r.dec.caches().counts();
        assert_eq!((counts.downloads, counts.clean), (2, 1));
    }

    /// A download that copies nothing, asked inside a make in place over the surface's pages, has
    /// its command buffer all the same, which goes behind the make's: the pages' bytes are
    /// undefined inside the span, and a read-only lock waits for no hold (`shapes`, "The hold")
    #[test]
    fn a_download_inside_a_make_in_place_is_not_answered_at_once() {
        let mut r = shaped_staged();
        let sibling = Mutex::new(None);
        let (sibling, answered) = (Arc::new(sibling), Arc::new(AtomicBool::new(false)));
        let inside = Arc::new(AtomicBool::new(true));
        let (taken, set, seen) = (
            Arc::clone(&sibling),
            Arc::clone(&answered),
            Arc::clone(&inside),
        );
        let made = in_place_restoring(&r, move || {
            let next: Option<(GraphicsDecoder<FakePlatform>, _)> = taken.lock().take();
            let Some((dec, device)) = next else {
                return;
            };
            let set = Arc::clone(&set);
            let done = Arc::clone(&set);
            let answer = Box::new(move || set.store(true, Ordering::SeqCst));
            dec.surface_download(&device, BLOCK, answer, no_raise());
            seen.store(done.load(Ordering::SeqCst), Ordering::SeqCst);
        });
        writable_at(&mut r, 25, 0);
        shader_writes(&mut r, 0x100, 25);
        complete_staged(&r);
        *sibling.lock() = Some((r.dec.sibling(), r.device.clone_ref()));
        writable_at(&mut r, 26, 2048);
        assert_eq!(made.lock().len(), 2, "a second shape made in place");
        assert!(sibling.lock().is_none(), "the window ran");
        assert!(!inside.load(Ordering::SeqCst), "not inside the span");
        complete_staged(&r);
        assert!(answered.load(Ordering::SeqCst), "answered behind it");
    }

    /// A fill of the cache from its pages, at a use of a newer CPU generation, passes a shape in
    /// place over them by: its image holds them already (`shapes`, "In place")
    #[test]
    fn a_fill_from_the_pages_passes_a_shape_in_place_by() {
        let mut r = shaped_staged();
        let made = in_place(&r, |offset| (offset != 0).then_some("pitch"));
        let image = writable_at(&mut r, 25, 0);
        let other = writable_at(&mut r, 26, 2048);
        assert_eq!(made.lock().len(), 2);
        assert_eq!(r.dec.caches().counts().shapes.in_place, 1);
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 1, false)]);
        complete_staged(&r);
        let calls = r.p.call_log().since(mark);
        let filled: Vec<u64> = fills(&calls).into_iter().map(|(_, _, to)| to).collect();
        assert!(
            filled.contains(&other),
            "the other shape filled: {filled:?}"
        );
        assert!(
            !filled.contains(&image),
            "not the shape in place: {filled:?}"
        );
    }

    /// A fill reads of the surface's pages only the rows of the shapes it fills: none, with no
    /// piece taken, where every shape lies in place over them, and the other shape's alone where
    /// one does not. The cache is of the use's CPU generation either way (`surface_cache`,
    /// "Straight fills")
    #[test]
    fn a_fill_reads_no_page_of_a_shape_in_place() {
        let codes = [
            "rt-fills-cache-view",
            "rt-fills-cache-view-kib",
            "rt-staging-pieces",
        ];
        for (other, moved) in [(false, [0, 0, 0]), (true, [1, 1, 1])] {
            let mut r = shaped_staged();
            let _ = in_place(&r, |offset| (offset != 0).then_some("pitch"));
            writable_at(&mut r, 25, 0);
            if other {
                // 8 rows of 32 texels of 4 bytes, 1 KiB of the surface's two pages.
                writable_at(&mut r, 26, 2048);
            }
            use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
            complete_staged(&r);
            assert_eq!(r.dec.caches().counts().shapes.in_place, 1);
            ram_bytes(&r, 1, 2 * r.page, Some(0x42));
            let before = codes.map(counted);
            let mark = r.p.call_log().mark();
            use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 1, false)]);
            let calls = r.p.call_log().since(mark);
            complete_staged(&r);
            let after = codes.map(counted);
            let taken = [0, 1, 2].map(|i| after[i] - before[i]);
            assert_eq!(taken, moved, "another shape: {other}");
            assert_eq!(fills(&calls).len(), usize::from(other));
            assert_eq!(cache_generation(&r), Some(1), "another shape: {other}");
        }
    }

    /// A surface whose CPU generation a read-write lock moved takes no shape in place until a
    /// use carrying `RGFX_SURFACE_USE_REFILL` at that generation shows the lock's unlock came,
    /// counted by why: the begin of that use moves the shape so refused in place, and a later new
    /// shape lies in place at its make (`shapes`, "In place")
    #[test]
    fn an_unsettled_surface_takes_no_shape_in_place_until_its_unlock_shows() {
        use super::super::surface_cache::CPU_GEN_OFFSET;
        use reims_vgpu_graphics::ops::RGFX_SURFACE_USE_REFILL;
        let mut r = shaped_staged();
        let made = in_place(&r, |_| None);
        let code = "rt-shape-in-place-refused-unsettled";
        let was = counted(code);
        assert!(
            r.dec
                .region
                .write(BLOCK + CPU_GEN_OFFSET, &2u64.to_le_bytes())
        );
        writable_at(&mut r, 25, 0);
        assert!(made.lock().is_empty(), "no make asked");
        assert_eq!(counted(code) - was, 1);
        assert_eq!(r.dec.caches().counts().shapes.in_place_refused, 1);

        use_flagged(&mut r, 1, 0x100, &[(BLOCK, 2, RGFX_SURFACE_USE_REFILL)]);
        complete_staged(&r);
        assert_eq!(*made.lock(), [(0x2, 0, 128)], "moved at the unlock's begin");
        writable_at(&mut r, 26, 2048);
        assert_eq!(*made.lock(), [(0x2, 0, 128), (0x2, 2048, 128)]);
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!((shapes.moved_in_place, shapes.in_place), (1, 1));
    }

    /// The kext's refill record of the rig's surface written in [`BLOCK`]'s header: at the CPU
    /// generation `generation`, `owed` where a CPU lock may be held at it still, else settled, the
    /// surface's unlock seed 7 (the kext's `rgfxRefillWord`).
    fn note_refill(r: &Rig, generation: u64, owed: bool) {
        use super::super::surface_cache::REFILL_RECORD_OFFSET;
        let word = (generation << 34) | (u64::from(owed) << 32) | 7;
        let at = BLOCK + REFILL_RECORD_OFFSET;
        assert!(r.dec.region.write(at, &word.to_le_bytes()));
    }

    /// A surface the guest cached while a CPU held it locked for writing, a lock that moved no
    /// generation, has no page imported for a shape in place, neither at the shape's make nor at
    /// a begin, while its refill record tells of the lock: the make and the import copy or probe
    /// bytes the CPU may write. The shape is refused as `unsettled`, no try of its move spent, and
    /// moves in place at the first begin once a process saw the lock let go of (`shapes`, "In
    /// place")
    #[test]
    fn a_surface_cached_under_a_lock_moves_in_place_once_it_is_unlocked() {
        let mut r = shaped_staged();
        let made = in_place_of(&r, Some("host-memory"), |_, _| None);
        note_refill(&r, 0, true);
        let code = "rt-shape-in-place-refused-unsettled";
        let was = counted(code);
        let mark = r.p.call_log().mark();
        writable_at(&mut r, 25, 0);
        for cb in [0x101, 0x102] {
            use_surfaces(&mut r, 1, cb, &[(BLOCK, 0, false)]);
            complete_staged(&r);
        }
        assert_eq!(imports(&r.p.call_log().since(mark)), 0, "under the lock");
        assert!(made.lock().is_empty(), "no image asked");
        assert_eq!(counted(code) - was, 1);
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!((shapes.in_place, shapes.moved_in_place), (0, 0));
        assert_eq!(shapes.moved_in_place_raced, 0, "no try spent");

        note_refill(&r, 0, false);
        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x103, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        assert_eq!(imports(&r.p.call_log().since(mark)), 1, "at the move");
        assert_eq!(made.lock().len(), 1);
        assert_eq!(r.dec.caches().counts().shapes.moved_in_place, 1);
    }

    /// Of two CPU locks that hold a surface for writing at once, the first one's unlock has the
    /// next use carry `RGFX_SURFACE_USE_REFILL` while the second still writes, its refill record
    /// owed again: that use's begin moves no shape in place over the pages, and the first once
    /// the second is let go of does (`shapes`, "In place")
    #[test]
    fn a_surface_a_second_lock_holds_takes_no_shape_in_place_at_the_first_s_unlock() {
        use super::super::surface_cache::CPU_GEN_OFFSET;
        use reims_vgpu_graphics::ops::RGFX_SURFACE_USE_REFILL;
        let mut r = shaped_staged();
        let made = in_place_of(&r, Some("host-memory"), |_, _| None);
        note_refill(&r, 2, true);
        let at = BLOCK + CPU_GEN_OFFSET;
        assert!(r.dec.region.write(at, &2u64.to_le_bytes()));
        writable_at(&mut r, 25, 0);
        let mark = r.p.call_log().mark();
        use_flagged(&mut r, 1, 0x100, &[(BLOCK, 2, RGFX_SURFACE_USE_REFILL)]);
        complete_staged(&r);
        assert_eq!(imports(&r.p.call_log().since(mark)), 0, "one lock is held");
        assert!(made.lock().is_empty(), "no image asked");
        assert_eq!(r.dec.caches().counts().shapes.moved_in_place, 0);

        note_refill(&r, 2, false);
        use_flagged(&mut r, 1, 0x101, &[(BLOCK, 2, RGFX_SURFACE_USE_REFILL)]);
        complete_staged(&r);
        assert_eq!(*made.lock(), [(0x2, 0, 128)], "moved once both are let go");
        assert_eq!(r.dec.caches().counts().shapes.moved_in_place, 1);
    }

    /// Where the platform names no kind of memory before the import, the first make in place over
    /// a block finds only at its fence that it copies the pages' bytes out and back: the hold
    /// refuses it as `unsettled` where a CPU lock may be held, though the generation did not move,
    /// nothing copied out or back and the word lowered (`shapes`, "The hold")
    #[test]
    fn a_lock_held_since_before_the_hold_refuses_the_make_in_place() {
        let mut r = shaped_staged();
        note_refill(&r, 0, true);
        let windows = Arc::new(AtomicU64::new(0));
        let opened = Arc::clone(&windows);
        let made = in_place_restoring(&r, move || {
            opened.fetch_add(1, Ordering::SeqCst);
        });
        writable_at(&mut r, 25, 0);
        assert_eq!(made.lock().len(), 1, "asked");
        assert_eq!(windows.load(Ordering::SeqCst), 0, "nothing copied out");
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!(
            (shapes.in_place, shapes.hold_unsettled, shapes.hold_spans),
            (0, 1, 0)
        );
        assert_eq!(hold_word(&r), 0, "lowered");
    }

    /// A guest that makes a texture over a surface and then locks the surface, writes it and
    /// unlocks it keeps its write, though the host's make of the texture's shape in place over
    /// the pages, which the guest's call does not wait for, copies the bytes out and back as the
    /// guest locks: Metal touches no byte of a surface at a texture's make. The lock asks the
    /// host nothing, as the GPU wrote nothing of the surface since its pages last took the cache;
    /// it waits on the block's hold word, raised for the span, and writes once the bytes are back
    /// (`shapes`, "The hold")
    #[test]
    fn a_write_under_a_lock_inside_a_make_in_place_is_kept() {
        let mut r = shaped_staged();
        let (window, lock) = lock_and_write(&r, 1, 0x5a);
        let written = Arc::new(AtomicBool::new(false));
        let wrote = Arc::clone(&written);
        let made = in_place_restoring(&r, move || {
            window();
            wrote.store(true, Ordering::SeqCst);
        });
        let woken = Arc::new(Mutex::new(Vec::new()));
        let wakes = Arc::clone(&woken);
        r.dec
            .set_surface_hold_wake(Arc::new(move |block| wakes.lock().push(block)));
        writable_at(&mut r, 25, 0);
        join_lock(&lock);
        assert_eq!(*woken.lock(), [BLOCK], "the waiting lock woken");
        assert_eq!(*made.lock(), [(0x2, 0, 128)], "made in place");
        assert!(
            written.load(Ordering::SeqCst),
            "the guest locked inside the make"
        );
        let bytes = ram_bytes(&r, 1, 1024, None);
        let kept = bytes.iter().filter(|&&b| b == 0x5a).count();
        assert_eq!(kept, 1024, "the guest's write kept: {:x?}", &bytes[..8]);
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!(
            (shapes.in_place, shapes.hold_spans, shapes.hold_waited),
            (1, 1, 1),
            "made under the hold, which the lock waited on"
        );
        assert_eq!(hold_word(&r), 0, "lowered");
    }

    /// A guest that locks a surface, writes it and unlocks it while the host imports the
    /// surface's pages for a shape in place keeps its write whole, though the import writes the
    /// first byte of a page back as it found it before the write: the import is made under the
    /// hold, which the lock waits on, writing once it is made (`shapes`, "The hold")
    #[test]
    #[allow(clippy::disallowed_methods)] // test scaffolding: the import's write on its own thread
    fn a_write_under_a_lock_inside_the_import_is_kept() {
        use super::super::surface_pages::tests::RAM;
        use reims_vgpu_vulkan::core::testkit::HeldCall;
        let mut r = shaped_staged();
        in_place_restoring_in(&r, Some("host-memory"), || {}, || {});
        let (lock, locked) = lock_and_write(&r, 1, 0x5a);
        let pages = r.ram.host_addr(RAM + r.page).unwrap().as_ptr::<u8>() as usize;
        let import = HeldCall::new();
        r.p.script()
            .push("newBufferWithDescriptor:", Step::Hold(import.clone()));
        let driver = std::thread::spawn(move || {
            let imported = import.reached(std::time::Duration::from_secs(10));
            assert!(imported, "the pages are imported");
            // SAFETY: a byte of the rig's RAM, which the guest's lock alone writes now.
            let found = unsafe { std::ptr::read_volatile(pages as *const u8) };
            lock();
            // SAFETY: as above; the lock wrote by now, or waits on the hold.
            unsafe { std::ptr::write_volatile(pages as *mut u8, found) };
            import.open();
        });
        writable_at(&mut r, 25, 0);
        driver.join().expect("the import's write");
        join_lock(&locked);
        let bytes = ram_bytes(&r, 1, 1024, None);
        let kept = bytes.iter().filter(|&&b| b == 0x5a).count();
        assert_eq!(kept, 1024, "the guest's write kept: {:x?}", &bytes[..8]);
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!(
            (shapes.hold_imports, shapes.hold_unsettled, shapes.in_place),
            (1, 1, 0),
            "imported under the hold, the make refused as the lock moved the generation"
        );
        assert!(shapes.hold_waited > 0, "the lock waited on the import");
    }

    /// A read-write lock the guest took after the make was decided and before the pages' import
    /// refuses the make as `unsettled` with no page imported, as the hold is raised, and the
    /// generation read, ahead of the import (`shapes`, "The hold")
    #[test]
    fn a_lock_ahead_of_the_import_s_hold_imports_nothing() {
        use super::super::surface_cache::CPU_GEN_OFFSET;
        let mut r = shaped_staged();
        let made = in_place_of(&r, Some("host-memory"), |_, _| None);
        let region = Arc::clone(&r.dec.region);
        refused_ahead(&r, move |_, _| {
            assert!(region.write(BLOCK + CPU_GEN_OFFSET, &1u64.to_le_bytes()));
            None
        });
        let mark = r.p.call_log().mark();
        writable_at(&mut r, 25, 0);
        assert_eq!(imports(&r.p.call_log().since(mark)), 0);
        assert!(made.lock().is_empty(), "no image asked");
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!((shapes.hold_unsettled, shapes.hold_imports), (1, 0));
        assert_eq!(hold_word(&r), 0, "lowered");
    }

    /// An import over which the hold refused the image, a lock having moved the generation since,
    /// is kept by the cache: the shape's move at the begin that shows the unlock lies over it,
    /// with no second import, and no import is freed that no work used (`shapes`, "In place")
    #[test]
    fn an_import_the_hold_refused_over_is_taken_by_the_shape_s_move() {
        use super::super::surface_cache::CPU_GEN_OFFSET;
        use reims_vgpu_graphics::ops::RGFX_SURFACE_USE_REFILL;
        let mut r = shaped_staged();
        let region = Arc::clone(&r.dec.region);
        let lock = move || {
            assert!(region.write(BLOCK + CPU_GEN_OFFSET, &1u64.to_le_bytes()));
        };
        let made = in_place_restoring_in(&r, Some("host-memory"), lock, || {});
        let mark = r.p.call_log().mark();
        writable_at(&mut r, 25, 0);
        assert_eq!(imports(&r.p.call_log().since(mark)), 1, "at the make");
        assert_eq!(made.lock().len(), 1);
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!((shapes.in_place, shapes.hold_unsettled), (0, 1));

        let mark = r.p.call_log().mark();
        use_flagged(&mut r, 1, 0x101, &[(BLOCK, 1, RGFX_SURFACE_USE_REFILL)]);
        complete_staged(&r);
        assert_eq!(imports(&r.p.call_log().since(mark)), 0, "at the move");
        assert_eq!(made.lock().len(), 2);
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!((shapes.moved_in_place, shapes.hold_imports), (1, 1));
    }

    /// A read-write lock the guest took after the make was decided and before the hold was
    /// raised moved the surface's CPU generation, which the hold reads once raised: the make is
    /// refused as `unsettled`, nothing copied out or back, the word lowered, and the guest's
    /// write stays (`shapes`, "The hold")
    #[test]
    fn a_lock_ahead_of_the_hold_refuses_the_make_in_place() {
        use super::super::surface_cache::CPU_GEN_OFFSET;
        use super::super::surface_pages::tests::RAM;
        let mut r = shaped_staged();
        let region = Arc::clone(&r.dec.region);
        let pages = r.ram.host_addr(RAM + r.page).unwrap().as_ptr::<u8>() as usize;
        let windows = Arc::new(AtomicU64::new(0));
        let opened = Arc::clone(&windows);
        let made = in_place_restoring_with(
            &r,
            move || {
                assert!(region.write(BLOCK + CPU_GEN_OFFSET, &1u64.to_le_bytes()));
                // SAFETY: the rig's RAM, a KiB from page 1 of it, which no other work uses now.
                unsafe { std::ptr::write_bytes(pages as *mut u8, 0x5a, 1024) };
            },
            move || {
                opened.fetch_add(1, Ordering::SeqCst);
            },
        );
        let code = "rt-shape-in-place-refused-unsettled";
        let was = counted(code);
        writable_at(&mut r, 25, 0);
        assert_eq!(made.lock().len(), 1, "asked");
        assert_eq!(windows.load(Ordering::SeqCst), 0, "nothing copied out");
        assert_eq!(counted(code) - was, 1);
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!(
            (shapes.in_place, shapes.hold_unsettled, shapes.hold_spans),
            (0, 1, 0)
        );
        assert_eq!(hold_word(&r), 0, "lowered");
        let bytes = ram_bytes(&r, 1, 1024, None);
        assert!(bytes.iter().all(|&b| b == 0x5a), "the guest's write stays");
    }

    /// A begin of a command buffer that uses the surface, taken while a make in place copies its
    /// pages out and back, counts its use only once the bytes are back: its work never meets the
    /// make's copies. Counted, with its wait (`shapes`, "The hold")
    #[test]
    #[allow(clippy::disallowed_methods)] // test scaffolding: the begin on a thread of its own
    fn a_begin_inside_a_make_in_place_waits_for_its_span() {
        let mut r = shaped_staged();
        let sibling = Mutex::new(Some((r.dec.sibling(), r.device.clone_ref())));
        let inside = Arc::new(AtomicBool::new(false));
        let thread = LockThread::default();
        let (seen, started) = (Arc::clone(&inside), Arc::clone(&thread));
        let message = surfaces_message(1, 0x101, &[(BLOCK, 0, false)], false);
        let made = in_place_restoring(&r, move || {
            let Some((mut dec, device)) = sibling.lock().take() else {
                return;
            };
            let caches = Arc::clone(&dec.surface_caches);
            let message = message.clone();
            let begun = Arc::new(AtomicBool::new(false));
            let done = Arc::clone(&begun);
            *started.lock() = Some(std::thread::spawn(move || {
                assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
                done.store(true, Ordering::SeqCst);
            }));
            seen.store(done_or_waits(&caches, &begun), Ordering::SeqCst);
        });
        writable_at(&mut r, 25, 0);
        join_lock(&thread);
        assert_eq!(*made.lock(), [(0x2, 0, 128)], "made in place");
        assert!(
            !inside.load(Ordering::SeqCst),
            "the begin waited for the span"
        );
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!(
            (shapes.in_place, shapes.hold_spans, shapes.hold_begin_waits),
            (1, 1, 1)
        );
        assert_eq!(shapes.hold_begin_gave_up, 0);
        complete_staged(&r);
    }

    /// A `BLOCK_RELEASE` of the block, taken while a make in place copies its pages out and back,
    /// is answered only once the bytes are back, however long the make takes (here 5 s on the
    /// platform's clock): the guest takes the pages back at the answer, and the make's copy back
    /// would write the bytes it saved over what the guest then writes there. The thread that
    /// carries the release out goes on meanwhile. Counted as a begin's wait (`shapes`, "The hold")
    #[test]
    #[allow(clippy::disallowed_methods)] // test scaffolding: the release on a thread of its own
    fn a_release_inside_a_make_in_place_is_answered_after_its_span() {
        let mut r = shaped_staged();
        let sibling = Mutex::new(Some((r.dec.sibling(), r.device.clone_ref())));
        let inside = Arc::new(AtomicBool::new(true));
        let answered = Arc::new(AtomicBool::new(false));
        let thread = LockThread::default();
        let (seen, done, started) = (
            Arc::clone(&inside),
            Arc::clone(&answered),
            Arc::clone(&thread),
        );
        let world = Arc::clone(r.p.world());
        let made = in_place_restoring(&r, move || {
            let Some((dec, device)) = sibling.lock().take() else {
                return;
            };
            let caches = Arc::clone(&dec.surface_caches);
            let set = Arc::clone(&done);
            *started.lock() = Some(std::thread::spawn(move || {
                dec.block_released(
                    &device,
                    BLOCK,
                    0,
                    || (),
                    Box::new(move || set.store(true, Ordering::SeqCst)),
                    no_raise(),
                );
            }));
            done_or_waits(&caches, &done);
            world.clock.advance(std::time::Duration::from_secs(5));
            join_lock(&started);
            seen.store(done.load(Ordering::SeqCst), Ordering::SeqCst);
        });
        // `writable_at`'s create, whose texture the release, carried out inside the span, leaves
        // with no cache to lie in.
        let message = surface_texture_as(25, 10, 80, (32, 8), (0x2, 0));
        assert_eq!(r.dec.decode(&r.device, &message).unwrap(), Ok(()));
        assert!(
            !inside.load(Ordering::SeqCst),
            "the release's answer waited for the span"
        );
        assert_eq!(*made.lock(), [(0x2, 0, 128)], "made in place");
        assert!(answered.load(Ordering::SeqCst), "answered after it");
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!((shapes.hold_spans, shapes.hold_begin_waits), (1, 1));
        assert_eq!(shapes.hold_begin_gave_up, 0);
    }

    /// A `SURFACE_PAGES` that names the block's pages again, taken while a make in place copies
    /// them out and back, is begun only once the bytes are back: the guest takes the old pages
    /// back at its answer (`shapes`, "The hold")
    #[test]
    #[allow(clippy::disallowed_methods)] // test scaffolding: the naming on a thread of its own
    fn a_naming_of_the_pages_inside_a_make_in_place_waits_for_its_span() {
        let mut r = shaped_staged();
        let sibling = Mutex::new(Some(r.dec.sibling()));
        let inside = Arc::new(AtomicBool::new(true));
        let thread = LockThread::default();
        let (seen, started) = (Arc::clone(&inside), Arc::clone(&thread));
        let made = in_place_restoring(&r, move || {
            let Some(dec) = sibling.lock().take() else {
                return;
            };
            let caches = Arc::clone(&dec.surface_caches);
            let waited = Arc::new(AtomicBool::new(false));
            let done = Arc::clone(&waited);
            *started.lock() = Some(std::thread::spawn(move || {
                dec.wait_copies_into(BLOCK, &[]);
                done.store(true, Ordering::SeqCst);
            }));
            seen.store(done_or_waits(&caches, &waited), Ordering::SeqCst);
        });
        writable_at(&mut r, 25, 0);
        join_lock(&thread);
        assert_eq!(*made.lock(), [(0x2, 0, 128)], "made in place");
        assert!(
            !inside.load(Ordering::SeqCst),
            "the naming waited for the span"
        );
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!((shapes.hold_spans, shapes.hold_begin_waits), (1, 1));
        assert_eq!(shapes.hold_begin_gave_up, 0);
        complete_staged(&r);
    }

    /// A make in place's span is counted as the platform's time from the raise of the hold word
    /// to the fence's second call, and the fence's own time in its two calls apart: here the
    /// platform's copies take 7 ms on the shapes' clock and the fence none
    /// (`shapes`, "The hold")
    #[test]
    fn a_span_counts_the_platform_s_time_apart_from_the_fence_s() {
        let mut r = shaped_staged();
        let world = Arc::clone(r.p.world());
        let made = in_place_restoring(&r, move || {
            world.clock.advance(std::time::Duration::from_millis(7));
        });
        writable_at(&mut r, 25, 0);
        assert_eq!(*made.lock(), [(0x2, 0, 128)], "made in place");
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!(
            (
                shapes.hold_spans,
                shapes.hold_span_ns,
                shapes.hold_span_most_ns
            ),
            (1, 7_000_000, 7_000_000)
        );
        assert_eq!((shapes.hold_fence_ns, shapes.hold_fence_most_ns), (0, 0));
        complete_staged(&r);
    }

    /// A command buffer begun and not finished that uses the surface (whatever its work: a
    /// shader's, a copy's, a video op's that lands a picture there) refuses a make in place over
    /// the pages as `busy`, nothing copied out or back, as its work may meet the make's copies.
    /// The shape takes the platform's own image, and the next begin once the buffer has finished
    /// moves it in place (`shapes`, "The hold")
    #[test]
    fn a_command_buffer_in_flight_refuses_the_make_in_place_until_it_ends() {
        let mut r = shaped_staged();
        let made = in_place_restoring(&r, || {});
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 0, false)]);
        let code = "rt-shape-in-place-refused-busy";
        let was = counted(code);
        writable_at(&mut r, 25, 0);
        assert_eq!(made.lock().len(), 1, "asked");
        assert_eq!(counted(code) - was, 1);
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!(
            (shapes.in_place, shapes.hold_busy, shapes.hold_spans),
            (0, 1, 0)
        );
        assert_eq!(hold_word(&r), 0, "never raised");

        complete_staged(&r);
        use_surfaces(&mut r, 1, 0x102, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!(
            (shapes.moved_in_place, shapes.hold_spans),
            (1, 1),
            "moved once idle"
        );
    }

    /// A copy of the cache into the surface's pages in flight (a download of a shader's write)
    /// refuses a make in place over them as `busy`, before the platform is asked: the pages lack
    /// its bytes, and it would land between the copy out and the copy back of a make that copies
    /// the pages' bytes, which would lose it. Here the copy lands inside
    /// the make's span where the make goes on; refused, it lands after, and the pages keep it
    /// (`shapes`, "In place").
    #[test]
    fn a_copy_into_the_pages_in_flight_refuses_the_make_in_place() {
        let mut r = shaped_staged();
        r.dec.surface_caches.set_no_straight_downloads();
        let cache = cache_id(&r);
        writable_at(&mut r, 25, 0);
        writable_at(&mut r, 26, 2048);
        shader_writes(&mut r, 0x100, 25);
        complete_staged(&r);
        let mark = r.p.call_log().mark();
        let done = download(&r, BLOCK);
        let out = copies_out(&r.p.call_log().since(mark), cache);
        assert_eq!(out.len(), 1, "a staged copy out: {out:?}");
        buffer_bytes(&r, out[0].0, Some(0xc3));
        let p = Arc::clone(&r.p);
        let lands_out = r.dec.caches().lands_out();
        let made = in_place_restoring(&r, move || {
            for _ in 0..1000 {
                p.world().complete_all(CompleteOn::Caller);
                lands_out.flush();
                if p.world().committed().is_empty() {
                    return;
                }
            }
        });
        let code = "rt-shape-in-place-refused-busy";
        let was = counted(code);
        writable_pitched(&mut r, 27, 0, 256);
        assert!(made.lock().is_empty(), "not asked");
        assert_eq!(counted(code) - was, 1);
        assert_eq!(r.dec.caches().counts().shapes.in_place, 0);
        complete_staged(&r);
        assert!(done.load(Ordering::SeqCst), "answered");
        let bytes = ram_bytes(&r, 1, 2 * r.page, None);
        assert!(
            bytes[..1024].iter().all(|&b| b == 0xc3),
            "the copy's bytes: {:x?}",
            &bytes[..8]
        );
    }

    /// A command buffer that writes the cache, begun once a make in place over the pages was
    /// decided and ended before the make's fence, leaves the cache holding a write the pages
    /// lack: the fence refuses the make as `busy`, as a download inside the span would copy the
    /// write into the pages and the make's copy of the bytes back would undo it, while the host
    /// holds the pages as having it. Here the download lands inside the span where the make goes
    /// on; refused, it lands after, and the pages keep the write (`shapes`, "The hold").
    #[test]
    #[allow(clippy::disallowed_methods)] // test scaffolding: the sibling's begin on a thread of its own
    fn a_write_ended_ahead_of_the_hold_refuses_the_make_in_place() {
        use reims_vgpu_graphics::ops::RGFX_OP_ENCODER_BEGIN_COMPUTE;
        let mut r = shaped_staged();
        r.dec.surface_caches.set_no_straight_downloads();
        let cache = cache_id(&r);
        writable_at(&mut r, 25, 0);
        let sibling = Arc::new(Mutex::new(Some((r.dec.sibling(), r.device.clone_ref()))));
        let message = encoder_message(
            0x100,
            true,
            RGFX_OP_ENCODER_BEGIN_COMPUTE,
            &[bind_pipeline(31), bind_texture(25, 0)],
        );
        let (p, lands_out) = (Arc::clone(&r.p), r.dec.caches().lands_out());
        let land = move || {
            for _ in 0..1000 {
                p.world().complete_all(CompleteOn::Caller);
                lands_out.flush();
                if p.world().committed().is_empty() {
                    return;
                }
            }
        };
        let (begin_on, land_ahead) = (Arc::clone(&sibling), land.clone());
        let ahead = move || {
            let Some((mut dec, device)) = begin_on.lock().take() else {
                return;
            };
            let message = message.clone();
            let begin = std::thread::spawn(move || {
                assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
                (dec, device)
            });
            *begin_on.lock() = Some(begin.join().expect("the sibling's begin"));
            land_ahead();
        };
        let (download_on, p) = (Arc::clone(&sibling), Arc::clone(&r.p));
        let downloaded = Arc::new(AtomicBool::new(false));
        let inside = Arc::clone(&downloaded);
        let window = move || {
            let guard = download_on.lock();
            let Some((dec, device)) = guard.as_ref() else {
                return;
            };
            let mark = p.call_log().mark();
            let set = Arc::clone(&inside);
            dec.surface_download(
                device,
                BLOCK,
                Box::new(move || set.store(true, Ordering::SeqCst)),
                no_raise(),
            );
            if let Some(&(staging, ..)) = copies_out(&p.call_log().since(mark), cache).first() {
                fill_buffer(&p, staging, 0xc3);
            }
            drop(guard);
            land();
        };
        let made = in_place_restoring_with(&r, ahead, window);
        let code = "rt-shape-in-place-refused-busy";
        let was = counted(code);
        writable_pitched(&mut r, 27, 0, 256);
        assert_eq!(made.lock().len(), 1, "asked");
        if !downloaded.load(Ordering::SeqCst) {
            let mark = r.p.call_log().mark();
            let done = download(&r, BLOCK);
            let out = copies_out(&r.p.call_log().since(mark), cache);
            assert_eq!(out.len(), 1, "a staged copy out: {out:?}");
            buffer_bytes(&r, out[0].0, Some(0xc3));
            complete_staged(&r);
            assert!(done.load(Ordering::SeqCst), "answered");
        }
        complete_staged(&r);
        let bytes = ram_bytes(&r, 1, 2 * r.page, None);
        assert!(
            bytes[..1024].iter().all(|&b| b == 0xc3),
            "the write's bytes: {:x?}",
            &bytes[..8]
        );
        assert_eq!(counted(code) - was, 1);
        assert_eq!(r.dec.caches().counts().shapes.in_place, 0);
    }

    /// Fills the live Shared buffer `id`'s bytes with `value`, as the GPU's copy into it would.
    fn fill_buffer(p: &FakePlatform, id: u64, value: u8) {
        use reims_vgpu_vulkan::core::num::ToUsize as _;
        use reims_vgpu_vulkan::core::platform::ObjId;
        use reims_vgpu_vulkan::core::testkit::objects::kind;
        let buffer = (p.world().find(ObjId(id)))
            .and_then(|o| o.cast::<kind::Buffer>())
            .expect("a live buffer");
        let (contents, length) = (buffer.contents(), buffer.length());
        assert!(!contents.is_null(), "a Shared buffer");
        // SAFETY: a live Shared buffer's `length` bytes, which no work of the test's uses now.
        unsafe { std::ptr::write_bytes(contents.as_ptr::<u8>(), value, length.to_usize()) };
    }

    /// A guest's driver that did not take the hold (`SURFACE_HOLD`, a kext built before it) gets
    /// no shape made in place where the platform's makes copy the pages' bytes out and back: where
    /// every import of the pages lies in host memory the platform names before the import (rt off
    /// Linux), none is asked; where the kind is chosen at each import, the first make over a
    /// block's import runs its fence, which refuses it, and none is asked over that block after.
    /// Each shape takes the platform's own image, refused as `no-lock-hold`, for good
    /// (`shapes`, "The hold")
    #[test]
    fn a_driver_without_the_hold_gets_no_shape_made_in_place_where_makes_restore() {
        let code = "rt-shape-in-place-refused-no-lock-hold";

        // Every import in host memory named before it: none asked.
        let mut r = shaped_staged();
        let made = in_place_of(&r, Some("host-memory"), |_, _| None);
        r.dec.set_surface_hold(false);
        let was = counted(code);
        writable_at(&mut r, 25, 0);
        assert!(made.lock().is_empty(), "none asked");
        assert_eq!(counted(code) - was, 1);
        assert_eq!(r.dec.caches().counts().shapes.in_place, 0);
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        assert!(made.lock().is_empty(), "nor moved");

        // The kind chosen at each import: the first make's fence refuses it.
        let mut r = shaped_staged();
        let windows = Arc::new(AtomicU64::new(0));
        let opened = Arc::clone(&windows);
        let made = in_place_restoring(&r, move || {
            opened.fetch_add(1, Ordering::SeqCst);
        });
        r.dec.set_surface_hold(false);
        let was = counted(code);
        writable_at(&mut r, 25, 0);
        texture_as_image(&mut r, 26, 80, (16, 4), 0x2);
        assert_eq!(made.lock().len(), 1, "the first asked alone");
        assert_eq!(windows.load(Ordering::SeqCst), 0, "nothing copied out");
        assert_eq!(counted(code) - was, 2);
        assert_eq!(r.dec.caches().counts().shapes.in_place, 0);
        assert_eq!(hold_word(&r), 0, "never raised");
    }

    /// The hold word of [`BLOCK`], in its hold page ([`HOLD_AT`]; `shapes`, "The hold").
    fn hold_word(r: &Rig) -> u32 {
        word_at(r, HOLD_AT)
    }

    /// The `u32` at region offset `at` of the rig's region.
    fn word_at(r: &Rig, at: u64) -> u32 {
        let bytes = (r.dec.region.read(at, 4)).unwrap();
        u32::from_le_bytes(bytes.try_into().unwrap())
    }

    /// How a make in place leaves its span the first time ([`in_place_exiting`]).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum SpanExit {
        /// The make fails after its fence's `before`, calling no `after`.
        Failed,
        /// A panic unwinds through the make inside the span.
        Panicked,
    }

    /// The rig's decoder makes each new shape's image in place over its pages, the first make
    /// leaving its span as `exit` says once its fence's `before` returned `Ok` and `window` ran,
    /// with no `after`; each later make runs its fence around a span of its own as rt does
    /// ([`in_place_restoring`]). The guest's driver took the hold (`shapes`, "The hold"). Each make
    /// asked, in order.
    fn in_place_exiting(
        r: &Rig,
        exit: SpanExit,
        window: impl Fn() + Send + Sync + 'static,
    ) -> InPlaceMade {
        let p = Arc::clone(&r.p);
        let made = InPlaceMade::default();
        let kept = Arc::clone(&made);
        r.dec.set_surface_hold(true);
        r.dec.set_surface_in_place(
            Arc::new(
                move |_: &<FakePlatform as Platform>::Device,
                      over: &<FakePlatform as Platform>::Buffer,
                      desc: &TextureDesc,
                      (offset, bytes_per_row): (u64, u64),
                      fence: &mut dyn RestoreFence| {
                    let first = {
                        let mut made = kept.lock();
                        made.push((desc.usage, offset, bytes_per_row));
                        made.len() == 1
                    };
                    let descriptor = p.texture_descriptor(desc);
                    let image = match over.new_texture(&descriptor, offset, bytes_per_row) {
                        Some(image) => image,
                        _ => return Err(InPlaceRefused::of("fake")),
                    };
                    fence.before().map_err(InPlaceRefused::of)?;
                    if first {
                        window();
                        match exit {
                            SpanExit::Failed => return Err(InPlaceRefused::of("fake-failed")),
                            SpanExit::Panicked => panic!("a panic inside the make's span"),
                        }
                    }
                    fence.after();
                    Ok(image)
                },
            ),
            None,
        );
        made
    }

    /// Every exit of a make in place whose fence's `before` returned `Ok` lowers the block's hold
    /// word, at its place in the block's hold page, wakes the lock that waited on it and leaves
    /// the block unmarked, whatever the platform does on its way out: its own `after` (the other
    /// hold tests), a failure after `before` with no `after`, and a panic unwinding through the
    /// make inside the span. The next make's fence then finds the block free, and its span runs
    /// (`shapes`, "The hold")
    #[test]
    #[allow(clippy::disallowed_methods)] // test scaffolding: the make's panic caught here
    fn every_exit_of_a_make_in_place_lowers_the_hold_word() {
        use reims_vgpu_graphics::wire::{RGFX_SURFACE_HOLD_RAISED, RGFX_SURFACE_HOLD_WAITED};
        use std::panic::{AssertUnwindSafe, catch_unwind};
        for exit in [SpanExit::Failed, SpanExit::Panicked] {
            let mut r = shaped_staged();
            let region = Arc::clone(&r.dec.region);
            let raised = Arc::new(AtomicU64::new(0));
            let seen = Arc::clone(&raised);
            // Inside the span: the word raised at its place, and a lock waiting on it.
            let made = in_place_exiting(&r, exit, move || {
                let word = (region
                    .swap_u32(HOLD_AT, RGFX_SURFACE_HOLD_RAISED | RGFX_SURFACE_HOLD_WAITED))
                .unwrap_or(0);
                seen.store(u64::from(word), Ordering::SeqCst);
            });
            let woken = Arc::new(Mutex::new(Vec::new()));
            let wakes = Arc::clone(&woken);
            r.dec
                .set_surface_hold_wake(Arc::new(move |block| wakes.lock().push(block)));
            let ended = catch_unwind(AssertUnwindSafe(|| writable_at(&mut r, 25, 0)));
            assert_eq!(ended.is_err(), exit == SpanExit::Panicked, "{exit:?}");
            assert_eq!(
                raised.load(Ordering::SeqCst),
                u64::from(RGFX_SURFACE_HOLD_RAISED),
                "{exit:?}: raised at its place for the span"
            );
            assert_eq!(hold_word(&r), 0, "{exit:?}: lowered");
            assert_eq!(*woken.lock(), [BLOCK], "{exit:?}: the waiting lock woken");
            let shapes = r.dec.caches().counts().shapes;
            assert_eq!((shapes.in_place, shapes.hold_spans), (0, 1), "{exit:?}");
            // The block unmarked: the next make's span runs, its fence finding it free.
            writable_at(&mut r, 26, 2048);
            assert_eq!(made.lock().len(), 2, "{exit:?}: the next make asked");
            let shapes = r.dec.caches().counts().shapes;
            assert_eq!(
                (shapes.in_place, shapes.hold_spans, shapes.hold_busy),
                (1, 2, 0),
                "{exit:?}: made in place under the hold"
            );
            assert_eq!(hold_word(&r), 0, "{exit:?}: lowered again");
        }
    }

    /// A cached block named with no room for a hold word before its runs (its runs right past its
    /// header's page, as no kext of ours lays a block out) has none, though the guest's driver
    /// took the hold: counted (`rt-shape-hold-no-word`), and the make in place over its pages,
    /// which copies them out and back, is declined as `no-lock-hold`, its fence raising nothing,
    /// in the header or anywhere (`shapes`, "The hold")
    #[test]
    fn a_block_with_no_room_for_a_hold_word_gets_no_make_that_copies() {
        let no_word = "rt-shape-hold-no-word";
        let refused = "rt-shape-in-place-refused-no-lock-hold";
        let was = (counted(no_word), counted(refused));
        let mut r = shaped_staged_with(false);
        assert_eq!(counted(no_word) - was.0, 1, "counted at its naming");
        let windows = Arc::new(AtomicU64::new(0));
        let opened = Arc::clone(&windows);
        let made = in_place_restoring(&r, move || {
            opened.fetch_add(1, Ordering::SeqCst);
        });
        writable_at(&mut r, 25, 0);
        assert_eq!(made.lock().len(), 1, "asked");
        assert_eq!(windows.load(Ordering::SeqCst), 0, "nothing copied out");
        assert_eq!(counted(refused) - was.1, 1);
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!(
            (
                shapes.in_place,
                shapes.hold_spans,
                shapes.hold_no_word,
                shapes.hold_words
            ),
            (0, 0, 1, 0)
        );
        assert_eq!(
            word_at(&r, BLOCK),
            0,
            "nothing raised where the word would lie"
        );
        assert_eq!(word_at(&r, BLOCK + 8), 0, "nor at the header's old word");
    }

    /// A make the platform refuses leaves the shape on the platform's own image, as before,
    /// counted by the platform's why (`shapes`, "In place")
    #[test]
    fn a_refused_make_in_place_gives_the_shape_its_own_image() {
        let mut r = shaped_staged();
        let made = in_place(&r, |_| Some("pitch"));
        let code = "rt-shape-in-place-refused-pitch";
        let was = counted(code);
        let mark = r.p.call_log().mark();
        writable_at(&mut r, 25, 0);
        let calls = r.p.call_log().since(mark);
        assert_eq!(made.lock().len(), 1, "asked once");
        assert_eq!(
            calls.iter().filter(|c| c.sel == IMAGE).count(),
            1,
            "the platform's own image"
        );
        assert_eq!(counted(code) - was, 1);
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!(
            (shapes.in_place, shapes.in_place_refused, shapes.made),
            (0, 1, 1)
        );
    }

    /// A texture whose usage the in-place image of its shape lacks (a render target, over an
    /// image made of `ShaderRead` alone) moves the shape to an image of its kind's usage, the
    /// platform's own: the in-place image copied into it, the earlier texture's view made a view
    /// of it at its own index, and the new texture a view of it too, counted (`shapes`, "In
    /// place")
    #[test]
    fn a_texture_its_in_place_image_does_not_take_moves_the_shape() {
        let mut r = shaped_staged();
        let made = in_place(&r, |_| None);
        let first = texture_as_image(&mut r, 25, 80, (32, 8), 0x1);
        assert_eq!(*made.lock(), [(0x1, 0, 128)]);
        let mark = r.p.call_log().mark();
        let second = texture_as_image(&mut r, 26, 80, (32, 8), 0x5);
        let calls = r.p.call_log().since(mark);
        assert_ne!(second, first, "a new image");
        assert_eq!(texture_copies(&calls), [(first, second)]);
        let moved = retargets(&calls);
        assert_eq!(moved.len(), 1, "{moved:?}");
        assert_eq!(moved[0].1, second, "onto the new image");
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!((shapes.moved_widened, shapes.widened_unshaped), (1, 0));
        assert_eq!(made.lock().len(), 1, "no second make in place");
    }

    /// Where the platform tells before the import that it makes an image in place of the shape's
    /// kind's usage, a new shape's is made of that and the texture's own together (a storage
    /// shape's of Metal's Unknown, which takes every use), so later textures over the shape are
    /// views of it; where it refuses that one, of the texture's usage alone, as before (`shapes`,
    /// "In place")
    #[test]
    fn an_image_in_place_takes_every_use_of_its_shape_s_textures_where_the_platform_makes_one() {
        for (whole, first, storage) in [(true, 0x5, 0), (false, 0x1, 0x2)] {
            let mut r = shaped_staged();
            let made = in_place(&r, |_| None);
            refused_ahead(&r, move |_, desc| {
                let of_kind = matches!(desc.usage, 0 | 0x5);
                (of_kind && !whole).then(|| InPlaceRefused::of("linear-features"))
            });
            let image = texture_as_image(&mut r, 25, 80, (32, 8), 0x1);
            let written = texture_as_image(&mut r, 26, 80, (16, 8), 0x2);
            assert_eq!(*made.lock(), [(first, 0, 128), (storage, 0, 128)]);
            let drawn = texture_as_image(&mut r, 27, 80, (32, 8), 0x5);
            let read = texture_as_image(&mut r, 28, 80, (16, 8), 0x3);
            assert_eq!((drawn == image, read == written), (whole, whole));
            let widened = r.dec.caches().counts().shapes.moved_widened;
            assert_eq!(widened, if whole { 0 } else { 2 });
        }
    }

    /// A platform that cannot tell before the import whether it makes an image of the shape's
    /// kind's usage (rt on Linux), and refuses it over the import, is asked for one of the
    /// texture's usage alone over the same import, so the shape lies in place all the same; a why
    /// of the hold's, which no usage changes, is not asked about twice (`shapes`, "In place")
    #[test]
    fn a_usage_refused_over_the_import_falls_back_to_the_texture_s_own() {
        let mut r = shaped_staged();
        let made = in_place_of(&r, None, |_, desc| {
            (desc.usage == 0x5).then(|| InPlaceRefused::of("linear-features"))
        });
        refused_ahead(&r, |_, _| None);
        let mark = r.p.call_log().mark();
        texture_as_image(&mut r, 25, 80, (32, 8), 0x1);
        assert_eq!(*made.lock(), [(0x5, 0, 128), (0x1, 0, 128)]);
        assert_eq!(imports(&r.p.call_log().since(mark)), 1, "one import");
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!((shapes.in_place, shapes.in_place_refused), (1, 0));
        texture_as_image(&mut r, 26, 80, (32, 8), 0x5);
        let widened = r.dec.caches().counts().shapes.moved_widened;
        assert_eq!(widened, 1, "its image is of the texture's usage");

        let mut r = shaped_staged();
        let made = in_place(&r, |_| Some("busy"));
        refused_ahead(&r, |_, _| None);
        texture_as_image(&mut r, 25, 80, (32, 8), 0x1);
        assert_eq!(*made.lock(), [(0x5, 0, 128)], "asked once");
    }

    /// A shape in place of a surface a display holds is not moved for a texture its image does
    /// not take, which lies over the buffer instead, counted (`shapes`, "A surface the display
    /// holds")
    #[test]
    fn a_shown_surface_s_in_place_image_is_not_moved_for_a_texture_it_does_not_take() {
        let mut r = shaped_staged();
        let made = in_place(&r, |_| None);
        texture_as_image(&mut r, 25, 80, (32, 8), 0x1);
        assert_eq!(made.lock().len(), 1);
        shown_while_set(&r);
        let mark = r.p.call_log().mark();
        let over = surface_texture_as(26, 10, 80, (32, 8), (0x5, 0));
        assert_eq!(r.dec.decode(&r.device, &over).unwrap(), Ok(()));
        let calls = r.p.call_log().since(mark);
        assert!(retargets(&calls).is_empty() && texture_copies(&calls).is_empty());
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!((shapes.moved_widened, shapes.widened_unshaped), (0, 1));
    }

    /// A shape in place that owes a fill from the buffer, a write the buffer takes that its
    /// in-place image lacks (here an unseen write through the block's one storage shape, of
    /// another extent of the plane), moved to an image of its kind's usage by a texture its
    /// in-place image does not take, takes no copy of that image: the new image owes the fill,
    /// which the next use makes from the buffer once the write is in it, so a texture over the
    /// shape reads the write (`shapes`, "In place")
    #[test]
    fn a_shape_owing_a_fill_moved_off_its_in_place_image_still_owes_it() {
        let mut r = shaped_staged();
        let cache = cache_id(&r);
        let made = in_place_of(&r, None, |_, desc| {
            (desc.width == 32).then(|| InPlaceRefused::of("pitch"))
        });
        let plain = texture_as_image(&mut r, 21, 80, (16, 8), 0x1);
        let storage = texture_as_image(&mut r, 25, 80, (32, 8), 0x2);
        assert_eq!(made.lock().len(), 2, "both asked");
        assert_eq!(
            r.dec.caches().counts().shapes.in_place,
            1,
            "the plain shape in place"
        );
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        writes_unseen(&mut r);
        assert_eq!(
            r.dec.caches().counts().shapes.unseen_taken,
            1,
            "the storage shape's"
        );

        let mark = r.p.call_log().mark();
        let moved = texture_as_image(&mut r, 26, 80, (16, 8), 0x5);
        let calls = r.p.call_log().since(mark);
        assert_ne!(moved, plain, "a new image");
        assert_eq!(r.dec.caches().counts().shapes.moved_widened, 1);
        assert!(
            texture_copies(&calls).is_empty(),
            "no copy of the image that lacks the write"
        );

        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 0, false)]);
        let calls = r.p.call_log().since(mark);
        assert_eq!(written_back(&calls), [(storage, cache, 0)], "the write");
        let filled = fills(&calls);
        assert!(
            filled.contains(&(cache, 0, moved)),
            "into the moved shape: {filled:?}"
        );
        complete_staged(&r);
    }

    /// A copy of the cache into its pages leaves its shapes in place holding the buffer's bytes,
    /// as their images are the pages: one that owed a fill from the buffer (a write the buffer
    /// took, here an unseen write through the block's one storage shape) owes none after it, so
    /// no later use copies the buffer over the pages again, which would land over what the
    /// guest's CPU wrote there since (`shapes`, "In place"). The copy here goes through the
    /// buffer, straight downloads turned off, as one does where the cache cannot download
    /// straight
    #[test]
    fn a_copy_out_leaves_the_shapes_in_place_owing_no_fill() {
        let mut r = shaped_staged();
        r.dec.surface_caches.set_no_straight_downloads();
        let made = in_place_of(&r, None, |_, desc| {
            (desc.width == 32).then(|| InPlaceRefused::of("pitch"))
        });
        let plain = texture_as_image(&mut r, 21, 80, (16, 8), 0x1);
        texture_as_image(&mut r, 25, 80, (32, 8), 0x2);
        assert_eq!(made.lock().len(), 2, "both asked");
        assert_eq!(
            r.dec.caches().counts().shapes.in_place,
            1,
            "the plain shape in place"
        );
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        writes_unseen(&mut r);
        let downloaded = download(&r, BLOCK);
        complete_staged(&r);
        assert!(downloaded.load(Ordering::SeqCst), "answered");

        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 0, false)]);
        let calls = r.p.call_log().since(mark);
        let filled = fills(&calls);
        assert!(
            !filled.iter().any(|&(_, _, image)| image == plain),
            "no fill over the pages: {filled:?}"
        );
        complete_staged(&r);
    }

    /// [`shaped_staged`]'s rig over a deferred block of two pages (`surface_cache`'s module doc,
    /// "Deferred blocks"), a surface the CPU has not locked: its pages, whose bytes are set (from
    /// page 1), are not named until [`attach_pages`].
    fn shaped_staged_deferred() -> Rig {
        use reims_vgpu_graphics::wire::{RGFX_SURFACE_PAGES_CACHED, RGFX_SURFACE_PAGES_DEFERRED};
        let mut r = rig(8);
        let page = r.page;
        r.dec.set_deferred_budget(8 * page);
        take_shapes(&r);
        r.dec.hold_resource_ids(0, 1);
        ram_bytes(&r, 1, 2 * page, Some(0x11));
        let flags = RGFX_SURFACE_PAGES_CACHED | RGFX_SURFACE_PAGES_DEFERRED;
        assert_eq!(
            r.pages_flagged(BLOCK, 0, &[], 2 * page, flags),
            RGFX_STATUS_OK
        );
        queues(&mut r);
        assert_eq!(r.buffer(10, BLOCK, 2 * page), Ok(()));
        compute_pipeline(&mut r, 31);
        r.p.script()
            .always(TEXTURE_SLOT_WRITES, Step::value(Some(true)));
        r
    }

    /// The deferred block's pages named at the CPU's first lock, by their runs, pages 1 and 2.
    fn attach_pages(r: &mut Rig) {
        use reims_vgpu_graphics::wire::{RGFX_SURFACE_PAGES_ATTACH, RGFX_SURFACE_PAGES_CACHED};
        let page = r.page;
        let flags = RGFX_SURFACE_PAGES_CACHED | RGFX_SURFACE_PAGES_ATTACH;
        assert_eq!(
            r.pages_flagged(BLOCK, 7, &[(1, 2)], 2 * page, flags),
            RGFX_STATUS_OK
        );
    }

    /// [`shaped_staged_deferred`]'s texture 25 made before the pages are named, written by a
    /// shader; then the pages named and the write downloaded into them: the image of its shape,
    /// the platform's own.
    fn written_before_its_pages(r: &mut Rig) -> u64 {
        let own = writable_at(r, 25, 0);
        shader_writes(r, 0x100, 25);
        complete_staged(r);
        attach_pages(r);
        let done = download(r, BLOCK);
        complete_staged(r);
        assert!(done.load(Ordering::SeqCst), "answered");
        own
    }

    /// The first download of a fresh deferred surface, its pages named at the lock that asks it,
    /// copies the shape the GPU wrote straight into a staging piece and its rows alone into the
    /// pages, as any later one does: nothing goes through the cache's buffer, which read zero as
    /// the pages did and is never made (`SurfaceCaches::make_deferred`). A byte a writer that
    /// takes no lock put beside the rows before the download stays
    #[test]
    fn a_fresh_surfaces_first_download_goes_straight_into_its_pages() {
        let mut r = shaped_staged_deferred();
        let cache = cache_id(&r);
        let length = 2 * r.page;
        let own = writable_at(&mut r, 25, 0);
        shader_writes(&mut r, 0x100, 25);
        complete_staged(&r);
        attach_pages(&mut r);
        let before = ram_bytes(&r, 1, length, Some(0x5a));

        let mark = r.p.call_log().mark();
        let done = download(&r, BLOCK);
        let calls = r.p.call_log().since(mark);
        assert!(
            copies_out(&calls, cache).is_empty(),
            "none out of the buffer"
        );
        let back = written_back(&calls);
        assert_eq!(back.len(), 1, "{back:?}");
        let (image, piece, at) = back[0];
        assert_eq!((image, at), (own, 0), "the shape at its place in the piece");
        assert_ne!(piece, cache, "into a piece, not the buffer");
        buffer_bytes(&r, piece, Some(0xc3));
        complete_staged(&r);
        assert!(done.load(Ordering::SeqCst), "answered");
        let pages = ram_bytes(&r, 1, length, None);
        assert!(pages[..1024].iter().all(|&b| b == 0xc3), "the shape's rows");
        assert_eq!(pages[1024..], before[1024..], "the rest as it was");
        assert!(
            !r.dec.caches().buffer(BLOCK).unwrap().memory_made(),
            "no memory made for the buffer"
        );
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!((shapes.written_back, shapes.downloaded), (0, 1));
    }

    /// Where the guest's CPU wrote a fresh deferred surface under a read-write lock between its
    /// pages' naming and its first download, which moved the CPU's generation past the cache's,
    /// the pages are the newer: the download copies nothing over them, and the next use of the
    /// surface fills its shape from them
    #[test]
    fn a_fresh_surfaces_first_download_copies_nothing_over_a_newer_cpu_write() {
        use super::super::surface_cache::CPU_GEN_OFFSET;
        let mut r = shaped_staged_deferred();
        let length = 2 * r.page;
        let own = writable_at(&mut r, 25, 0);
        shader_writes(&mut r, 0x100, 25);
        complete_staged(&r);
        attach_pages(&mut r);
        let written = ram_bytes(&r, 1, length, Some(0x5a));
        assert!(
            r.dec
                .region
                .write(BLOCK + CPU_GEN_OFFSET, &1u64.to_le_bytes())
        );

        let mark = r.p.call_log().mark();
        let done = download(&r, BLOCK);
        complete_staged(&r);
        assert!(done.load(Ordering::SeqCst), "answered");
        let calls = r.p.call_log().since(mark);
        assert!(written_back(&calls).is_empty(), "no shape copied");
        assert_eq!(ram_bytes(&r, 1, length, None), written, "the CPU's bytes");

        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 1, false)]);
        let filled = fills(&r.p.call_log().since(mark));
        assert_eq!(filled.len(), 1, "{filled:?}");
        let (piece, at, image) = filled[0];
        assert_eq!(
            (at, image),
            (0, own),
            "the shape, from its rows' first byte"
        );
        let bytes = buffer_bytes(&r, piece, None);
        assert_eq!(bytes[..1024], written[..1024], "the CPU's write");
        complete_staged(&r);
    }

    /// The Vulkan platform's decoder over the test's own RAM, whose surfaces' shapes are the
    /// platform's images, as the device's are, with deferred blocks and queue 1, and what keeps
    /// the RAM's map.
    struct FreshOnVulkan {
        device: <reims_vgpu_vulkan::RtPlatform as Platform>::Device,
        ram: super::super::surface_pages::guest_ram::Ram,
        dec: GraphicsDecoder<reims_vgpu_vulkan::RtPlatform>,
        page: u64,
        _lease: Box<dyn std::any::Any + Send + Sync>,
    }

    /// A surface of one plane over a [`FreshOnVulkan`]'s: its Metal pixel format and that
    /// format's bytes a texel, its size in texels and its bytes a row.
    #[derive(Clone, Copy, Debug)]
    struct Plane {
        format: u32,
        texel: u64,
        size: (u32, u32),
        pitch: u64,
    }

    impl Plane {
        fn row(self) -> u64 {
            u64::from(self.size.0) * self.texel
        }

        fn rows(self) -> u64 {
            u64::from(self.size.1)
        }

        /// The byte the test writes at byte `at` of the plane's texels, laid out with no gap:
        /// never 0, and other than its neighbours'. Below 0x7c, so no half float is a NaN: some
        /// drivers copy a compressed float image as values, which changes the bits of a
        /// signalling NaN.
        fn byte(at: u64) -> u8 {
            1 + (at % 113) as u8
        }
    }

    impl FreshOnVulkan {
        /// The resource index of the surface's texture.
        const INDEX: u64 = 0x4b;

        /// One whose RAM holds `bytes` and no fewer.
        fn of_bytes(bytes: u64) -> Self {
            use reims_vgpu_graphics::wire::{
                RGFX_CMD_QUEUE_CREATE, RgfxMsgHeader, RgfxQueueCreate,
            };
            use zerocopy::IntoBytes as _;

            use super::super::surface_pages::tests::rt_pages_rig;
            let host = reims_vgpu_vulkan::RtPlatform::process().vm().page_size();
            let (platform, device, ram, lease, mut dec, page) = rt_pages_rig(bytes.div_ceil(host));
            dec.set_deferred_budget(bytes * 2);
            let images = platform;
            dec.set_surface_shapes(
                Arc::new(
                    move |device: &<reims_vgpu_vulkan::RtPlatform as Platform>::Device,
                          desc: &TextureDesc,
                          placed: bool| match placed {
                        true => images.placed_shape_image(device, desc),
                        false => images.shape_image(device, desc),
                    },
                ),
                reims_vgpu_vulkan::RtPlatform::PLACED_SHAPE_IMAGES,
            );
            dec.make_staging_pieces_ahead();
            dec.hold_resource_ids(0, 1);
            // The texture's index, the guest's to place a texture at, as the host reserves them
            // all.
            device.reserve_resource_indices(0, &[Self::INDEX]);
            let queue = RgfxQueueCreate {
                header: RgfxMsgHeader::of(RGFX_CMD_QUEUE_CREATE, size_of::<RgfxQueueCreate>(), 0),
                obj_id: 1,
                ..RgfxQueueCreate::default()
            };
            assert_eq!(dec.decode(&device, queue.as_bytes()).unwrap(), Ok(()));
            Self {
                device,
                ram,
                dec,
                page,
                _lease: lease,
            }
        }

        /// The bytes of the surface's pages for `plane`.
        fn length(&self, plane: Plane) -> u64 {
            (plane.pitch * plane.rows()).next_multiple_of(self.page)
        }

        /// The surface's `SURFACE_PAGES` at `block`: deferred, with no page named, or, at its
        /// first lock, its pages from byte `first` of the RAM.
        fn pages(&self, block: u64, plane: Plane, first: Option<u64>) {
            use reims_vgpu_graphics::wire::{
                RGFX_CMD_SURFACE_PAGES, RGFX_STATUS_OK, RGFX_SURFACE_PAGES_ATTACH,
                RGFX_SURFACE_PAGES_CACHED, RGFX_SURFACE_PAGES_DEFERRED, RgfxMsgHeader, RgfxPageRun,
                RgfxSurfacePages,
            };

            use super::super::surface_pages::guest_ram::RAM;
            let length = self.length(plane);
            let runs: Vec<RgfxPageRun> = (first.into_iter())
                .map(|at| RgfxPageRun {
                    address: RAM + at,
                    length,
                })
                .collect();
            let m = RgfxSurfacePages {
                header: RgfxMsgHeader::of(RGFX_CMD_SURFACE_PAGES, size_of::<RgfxSurfacePages>(), 0),
                context: 0,
                run_count: runs.len() as u32,
                block_offset: block,
                block_size: 0x2000,
                runs_offset: block + 0x1000,
                length,
            };
            let naming = match first {
                Some(_) => RGFX_SURFACE_PAGES_ATTACH,
                None => RGFX_SURFACE_PAGES_DEFERRED,
            };
            let flags = RGFX_SURFACE_PAGES_CACHED | naming;
            let status = self.dec.surface_pages(&self.device, &m, &runs, flags);
            assert_eq!(status, RGFX_STATUS_OK, "{plane:?}");
        }

        /// A fresh deferred surface at `block`, its texture written whole by a blit whose bytes
        /// are [`Plane::byte`]'s, then its pages named from byte `first` of the RAM; objects
        /// `id`, `id + 1` and `id + 2` its buffer, its texture and the blit's source.
        fn written(&mut self, block: u64, plane: Plane, first: u64, id: u64) {
            use reims_vgpu_graphics::ops::RGFX_OP_ENCODER_BEGIN_BLIT;
            use reims_vgpu_graphics::ops::blit::{
                RGFX_OP_BLIT_COPY_BUFFER_TO_TEXTURE, RgfxBlitOpCopyBufferToTexture,
            };
            use reims_vgpu_graphics::wire::{
                RGFX_CMD_BUFFER_CREATE, RGFX_CMD_BUFFER_OVER_SURFACE_PAGES, RgfxBufferCreate,
                RgfxBufferOverSurfacePages, RgfxMsgHeader, RgfxTextureFromIOSurface,
            };
            use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
            use zerocopy::{FromBytes as _, IntoBytes as _};

            use super::super::surface_cache::tests::encoder_begin_on;
            self.pages(block, plane, None);
            let over = RgfxBufferOverSurfacePages {
                header: RgfxMsgHeader::of(
                    RGFX_CMD_BUFFER_OVER_SURFACE_PAGES,
                    size_of::<RgfxBufferOverSurfacePages>(),
                    0,
                ),
                obj_id: id,
                block_offset: block,
                block_size: 0x1000,
                length: self.length(plane),
                options: 0,
                reserved_34: 0,
            };
            let texture = surface_texture_as(id + 1, id, plane.format, plane.size, (0x1, 0));
            let mut texture = RgfxTextureFromIOSurface::read_from_bytes(&texture).unwrap();
            texture.bytes_per_row = plane.pitch;
            texture.resource_id = Self::INDEX;
            let packed = plane.row() * plane.rows();
            let source = RgfxBufferCreate {
                header: RgfxMsgHeader::of(RGFX_CMD_BUFFER_CREATE, size_of::<RgfxBufferCreate>(), 0),
                obj_id: id + 2,
                length: packed,
                ..RgfxBufferCreate::default()
            };
            for message in [over.as_bytes(), texture.as_bytes(), source.as_bytes()] {
                assert_eq!(self.dec.decode(&self.device, message).unwrap(), Ok(()));
            }
            let Some(ObjHandle::Buffer(buffer)) = self.dec.object(id + 2) else {
                panic!("the blit's source");
            };
            let bytes: Vec<u8> = (0..packed).map(Plane::byte).collect();
            let into = buffer.contents().as_ptr::<u8>();
            // SAFETY: the Shared buffer holds `packed` bytes, and no command uses it yet.
            unsafe { into.copy_from_nonoverlapping(bytes.as_ptr(), bytes.len()) };
            let copy = RgfxBlitOpCopyBufferToTexture {
                source_buffer_obj_id: id + 2,
                destination_texture_obj_id: id + 1,
                source_bytes_per_row: plane.row(),
                source_bytes_per_image: packed,
                source_size_width: u64::from(plane.size.0),
                source_size_height: plane.rows(),
                source_size_depth: 1,
                ..RgfxBlitOpCopyBufferToTexture::default()
            };
            let copy = (
                RGFX_OP_BLIT_COPY_BUFFER_TO_TEXTURE,
                copy.as_bytes().to_vec(),
            );
            let begin = (RGFX_OP_ENCODER_BEGIN_BLIT, &[][..]);
            let message = encoder_begin_on(block, 0x100 + id, true, begin, &[copy]);
            assert_eq!(self.dec.decode(&self.device, &message).unwrap(), Ok(()));
            self.dec.end_message();
            self.pages(block, plane, Some(first));
        }

        /// The `SURFACE_DOWNLOAD` of the block at `block`, waited for: the time to its answer.
        fn downloaded(&self, block: u64) -> std::time::Duration {
            use reims_vgpu_vulkan::core::platform::os::clock::Clock as _;
            let (answer, answered) = std::sync::mpsc::channel();
            let refused = answer.clone();
            let now = || self.dec.platform.clock().now_mono();
            let begun = now();
            self.dec.surface_download(
                &self.device,
                block,
                Box::new(move || answer.send(true).expect("waited for")),
                Box::new(move |_| refused.send(false).expect("waited for")),
            );
            let done = answered.recv_timeout(std::time::Duration::from_secs(20));
            assert_eq!(done, Ok(true), "answered done");
            now().saturating_duration_since(begun)
        }

        /// The RAM's bytes from byte `first`, `length` of them.
        fn bytes(&mut self, first: u64, length: u64) -> &mut [u8] {
            use reims_vgpu_vulkan::core::num::ToUsize as _;
            let at = self.ram.at.wrapping_add(first.to_usize());
            // SAFETY: bytes of the test's own RAM, mapped while it lives, which no copy moves
            // while the test reads or writes them: each download was waited for.
            unsafe { std::slice::from_raw_parts_mut(at, length.to_usize()) }
        }
    }

    /// On the Vulkan platform the first download of a fresh deferred surface gives its pages the
    /// texels the GPU wrote, every row at its pitch, for rows narrower than the pitch and for
    /// whole ones, of 4 and of 8 bytes a texel, in one piece and in rounds of several, whose ends
    /// lie inside a row, and leaves as it was each byte between the rows
    /// and past the last, those a writer that takes no lock put there; no memory is made for the
    /// cache's buffer. As through the buffer, which every texel's bytes are the same as
    #[test]
    fn on_vulkan_a_fresh_surfaces_first_download_writes_its_rows_alone() {
        let plane = |format, texel, size, pitch| Plane {
            format,
            texel,
            size,
            pitch,
        };
        let planes = [
            plane(80, 4, (30, 9), 256),
            plane(80, 4, (1920, 1080), 7680),
            plane(115, 8, (500, 301), 4096),
            plane(115, 8, (3840, 2160), 30720),
            plane(80, 4, (2000, 2100), 8192),
        ];
        for plane in planes {
            for straight in [true, false] {
                let mut v = FreshOnVulkan::of_bytes(plane.pitch * plane.rows() + (1 << 20));
                if !straight {
                    v.dec.surface_caches.set_no_straight_downloads();
                }
                let length = v.length(plane);
                v.written(BLOCK, plane, v.page, 10);
                // A fresh surface's pages read zero; the test's RAM does not. The copy through the
                // buffer writes the bytes between the rows as zeros, none past the last.
                v.bytes(v.page, length)
                    .fill(if straight { 0xfe } else { 0 });
                v.downloaded(BLOCK);
                let made = v.dec.caches().buffer(BLOCK).unwrap().memory_made();
                assert_eq!(made, !straight, "{plane:?}: the buffer's memory");
                let pages = v.bytes(v.page, length).to_vec();
                let mut wrong = 0;
                for (at, &byte) in (0..).zip(&pages) {
                    let (row, x) = (at / plane.pitch, at % plane.pitch);
                    let expected = match row < plane.rows() && x < plane.row() {
                        true => Plane::byte(row * plane.row() + x),
                        false if straight => 0xfe,
                        false => 0,
                    };
                    wrong += u64::from(byte != expected);
                }
                assert_eq!(wrong, 0, "{plane:?}, straight {straight}: bytes");
            }
        }
    }

    /// What a fresh deferred surface's first download costs the lock that waits for it, straight
    /// into its pages against through its cache's buffer, whose memory it makes: the median and
    /// longest of eight, each of a surface of its own, taken in turn, after two of each for
    /// warmth. A 1920 x 1080 BGRA surface, and the 3840 x 2160 one of half floats the guest's
    /// video service converts a frame into
    #[test]
    #[ignore = "a measurement"]
    fn a_fresh_surfaces_first_download_costs_on_vulkan() {
        for (format, texel, size) in [(80, 4, (1920, 1080)), (115, 8, (3840, 2160))] {
            let plane = Plane {
                format,
                texel,
                size,
                pitch: u64::from(size.0) * texel,
            };
            let mut taken = [Vec::new(), Vec::new()];
            for round in 0..20u64 {
                let straight = round % 2 == 0;
                let mut v = FreshOnVulkan::of_bytes(plane.pitch * plane.rows() + (1 << 20));
                if !straight {
                    v.dec.surface_caches.set_no_straight_downloads();
                }
                let length = v.length(plane);
                // The guest's kernel zeroed the pages at their first touch.
                v.bytes(v.page, length).fill(0);
                v.written(BLOCK, plane, v.page, 10);
                // The write ends and the pieces are made before the lock.
                std::thread::sleep(std::time::Duration::from_millis(200));
                let time = v.downloaded(BLOCK);
                let made = v.dec.caches().buffer(BLOCK).unwrap().memory_made();
                if round >= 4 {
                    taken[usize::from(!straight)].push((time, made));
                }
            }
            for (way, mut times) in ["straight", "through the buffer"].iter().zip(taken) {
                times.sort_unstable();
                let made = times.iter().filter(|t| t.1).count();
                println!(
                    "{plane:?}: {way}: median {:?}, longest {:?}, memory made {made} of {}",
                    times[times.len() / 2].0,
                    times[times.len() - 1].0,
                    times.len()
                );
            }
        }
    }

    /// A deferred surface's shape made before the CPU's first lock named its pages takes the
    /// platform's own image, refused in place as `no-pages`. Once the pages are named and its
    /// write is downloaded into them, the next begin of a command buffer that uses the surface
    /// moves it in place with no copy: an image in place over the pages of its texture's usage,
    /// the texture's view made a view of it, counted. A write through it is then in the pages,
    /// and the download that follows copies nothing (`shapes`, "In place")
    #[test]
    fn a_deferred_surfaces_shape_moves_in_place_once_its_pages_hold_its_bytes() {
        let mut r = shaped_staged_deferred();
        let made = in_place(&r, |_| None);
        let cache = cache_id(&r);
        let code = "rt-shape-in-place-refused-no-pages";
        let was = counted(code);
        let own = written_before_its_pages(&mut r);
        assert!(made.lock().is_empty(), "no make asked before the pages");
        assert_eq!(counted(code) - was, 1);
        assert_eq!(r.dec.caches().counts().shapes.moved_in_place, 0);

        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        let calls = r.p.call_log().since(mark);
        assert_eq!(*made.lock(), [(0x2, 0, 128)], "of the texture's usage");
        let moved = retargets(&calls);
        assert_eq!(moved.len(), 1, "{moved:?}");
        assert_eq!(moved[0].0, handle(&r, 25).0, "texture 25's view");
        assert_ne!(moved[0].1, own, "onto an image of its own");
        assert!(texture_copies(&calls).is_empty(), "no copy");
        assert!(fills(&calls).is_empty(), "no fill");
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!(
            (shapes.moved_in_place, shapes.moved_in_place_bytes),
            (1, 32 * 8 * 4)
        );

        let downloaded = shapes.downloaded;
        shader_writes(&mut r, 0x102, 25);
        complete_staged(&r);
        let mark = r.p.call_log().mark();
        let done = download(&r, BLOCK);
        complete_staged(&r);
        let calls = r.p.call_log().since(mark);
        assert!(done.load(Ordering::SeqCst), "answered");
        assert!(written_back(&calls).is_empty(), "no write-back");
        assert!(
            copies_out(&calls, cache).is_empty(),
            "nothing out of the buffer"
        );
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!((shapes.in_place_writes, shapes.downloaded), (1, downloaded));
        assert_eq!(made.lock().len(), 1, "moved once");
    }

    /// [`shaped_staged_deferred`]'s rig on a platform whose every make in place copies the pages'
    /// bytes out and back in `took`, the shape of texture 25 made before the pages, written and
    /// downloaded, each command buffer of which took the GPU `copied`, no time given where 0, and
    /// texture 26's made in place at its make: what a make takes is known.
    fn moves_priced(took: std::time::Duration, copied: std::time::Duration) -> (Rig, InPlaceMade) {
        let mut r = shaped_staged_deferred();
        let p = Arc::clone(&r.p);
        let made = in_place_restoring_in(
            &r,
            Some("host-memory"),
            || {},
            move || p.virtual_clock().advance(took),
        );
        let complete = |r: &Rig| {
            if !copied.is_zero() {
                takes(r, copied);
            }
            complete_staged(r);
        };
        writable_at(&mut r, 25, 0);
        shader_writes(&mut r, 0x100, 25);
        complete(&r);
        attach_pages(&mut r);
        let done = download(&r, BLOCK);
        complete(&r);
        assert!(done.load(Ordering::SeqCst), "answered");
        writable_at(&mut r, 26, 2048);
        assert_eq!(*made.lock(), [(0x2, 2048, 128)], "a new shape's own make");
        (r, made)
    }

    /// Every command buffer of `r` committed and not completed takes the GPU `took`.
    fn takes(r: &Rig, took: std::time::Duration) {
        for id in r.p.world().committed() {
            let took = u64::try_from(took.as_nanos()).unwrap();
            assert!(r.p.world().set_gpu_times(id, 1_000, 1_000 + took));
        }
    }

    /// Where a make in place copies the pages' bytes out and back, so waits for the GPU's work
    /// before it, a shape the guest's GPU writes and its CPU reads each frame keeps its own image,
    /// copied out at each download, until the GPU has spent as long in those copies as a make
    /// takes: the next begin then moves it in place, and its later downloads copy nothing
    /// (`shapes`, "What a move costs")
    #[test]
    fn a_shape_moves_in_place_only_once_its_downloads_cost_what_a_make_does() {
        use std::time::Duration;
        let price = Duration::from_millis(5);
        let (mut r, made) = moves_priced(price, Duration::from_micros(1));
        let copied_out = |r: &Rig| {
            let shapes = r.dec.caches().counts().shapes;
            shapes.downloaded + shapes.written_back
        };
        let mut frames = 0;
        loop {
            shader_writes(&mut r, 0x200 + frames, 25);
            takes(&r, Duration::from_micros(1));
            complete_staged(&r);
            let counts = r.dec.caches().counts();
            let paid = Duration::from_nanos(counts.out_gpu_ns) >= price;
            let moved = counts.shapes.moved_in_place;
            assert_eq!(moved, u64::from(paid), "{} ns of copies", counts.out_gpu_ns);
            if paid {
                break;
            }
            let copied = copied_out(&r);
            let done = download(&r, BLOCK);
            takes(&r, Duration::from_millis(2));
            complete_staged(&r);
            assert!(done.load(Ordering::SeqCst), "answered");
            assert_eq!(copied_out(&r), copied + 1, "its own image copied out");
            frames += 1;
            assert!(frames < 10, "its downloads never cost a make");
        }
        assert!(frames > 1, "one download cost a make");
        assert_eq!(made.lock().len(), 2, "moved once");
        let copied = copied_out(&r);
        let done = download(&r, BLOCK);
        complete_staged(&r);
        assert!(done.load(Ordering::SeqCst), "answered");
        assert_eq!(copied_out(&r), copied, "written in the pages");
        assert_eq!(r.dec.caches().counts().shapes.in_place_writes, 1);
    }

    /// Has each look at the clock that times the CPU's part of a staged copy come a millisecond
    /// after the last.
    fn slow_looks(r: &Rig) {
        use reims_vgpu_vulkan::core::platform::os::clock::Clock as _;
        let p = Arc::clone(&r.p);
        r.dec.surface_caches.time_copies_by(Arc::new(move || {
            p.virtual_clock()
                .advance(std::time::Duration::from_millis(1));
            p.clock().now_mono()
        }));
    }

    /// The host's CPU's part of a staged download, which moves the copied bytes into the pages, is
    /// a cost of the shape's copies beside the GPU's: at a millisecond each, five downloads cost
    /// what a make in place of five takes (`shapes`, "What a move costs")
    #[test]
    fn a_shape_moves_in_place_once_the_cpu_s_part_of_its_downloads_costs_what_a_make_does() {
        use std::time::Duration;
        let ms = Duration::from_millis;
        let (mut r, _) = moves_priced(ms(5), Duration::from_micros(1));
        slow_looks(&r);
        for downloads in 0..=5 {
            shader_writes(&mut r, 0x200 + downloads, 25);
            takes(&r, Duration::from_micros(1));
            complete_staged(&r);
            let moved = r.dec.caches().counts().shapes.moved_in_place;
            assert_eq!(moved, u64::from(downloads == 5), "{downloads} downloads");
            let done = download(&r, BLOCK);
            takes(&r, Duration::from_micros(1));
            complete_staged(&r);
            assert!(done.load(Ordering::SeqCst), "answered");
        }
    }

    /// A shape whose copies the platform gives no GPU times moves in place at the first begin that
    /// may move it, whatever a make takes, as nothing says what its copies cost (`shapes`, "What a
    /// move costs")
    #[test]
    fn a_shape_whose_copies_have_no_gpu_times_moves_in_place_at_the_first_begin_that_may() {
        use std::time::Duration;
        for (copied, moves) in [(Duration::ZERO, 1), (Duration::from_micros(1), 0)] {
            let (mut r, made) = moves_priced(Duration::from_millis(5), copied);
            assert_eq!(r.dec.caches().counts().out_gpu_ns > 0, !copied.is_zero());
            use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 0, false)]);
            complete_staged(&r);
            let shapes = r.dec.caches().counts().shapes;
            assert_eq!(shapes.moved_in_place, moves, "a copy of {copied:?}");
            assert_eq!(made.lock().len() as u64, 1 + moves);
        }
    }

    /// A shape the guest's CPU writes each frame moves in place once its fills from the pages
    /// have cost the GPU as much as a make takes, and is filled no more; until then each begin
    /// that shows an unlock, where the shape may move, fills its own image (`shapes`, "What a move
    /// costs")
    #[test]
    fn a_shape_moves_in_place_only_once_its_fills_cost_what_a_make_does() {
        use reims_vgpu_graphics::ops::RGFX_SURFACE_USE_REFILL;
        use std::time::Duration;
        let price = Duration::from_millis(5);
        let (mut r, made) = moves_priced(price, Duration::from_micros(1));
        let mut frame = 0;
        loop {
            let before = r.dec.caches().counts();
            let paid = Duration::from_nanos(before.fill_gpu_ns) >= price;
            frame += 1;
            assert!(frame < 10, "its fills never cost a make");
            lock_at(&r, frame);
            ram_bytes(&r, 1, 1024, Some(0x20));
            let used = [(BLOCK, frame, RGFX_SURFACE_USE_REFILL)];
            use_flagged(&mut r, 1, 0x200 + frame, &used);
            takes(&r, Duration::from_millis(2));
            complete_staged(&r);
            let after = r.dec.caches().counts();
            assert_eq!(
                after.shapes.moved_in_place,
                u64::from(paid),
                "{} ns of fills",
                before.fill_gpu_ns
            );
            if paid {
                break;
            }
            assert!(after.fill_gpu_ns > before.fill_gpu_ns, "filled");
        }
        assert!(frame > 2, "one fill cost a make");
        assert_eq!(made.lock().len(), 2, "moved once");
    }

    /// The host's CPU's part of a fill, which reads the pages into the pieces the GPU copies from,
    /// is a cost of the shape's copies beside the GPU's: a shape the guest's CPU writes each frame
    /// moves in place though the GPU spent next to nothing in its fills (`shapes`, "What a move
    /// costs")
    #[test]
    fn a_shape_moves_in_place_once_the_cpu_s_part_of_its_fills_costs_what_a_make_does() {
        use reims_vgpu_graphics::ops::RGFX_SURFACE_USE_REFILL;
        use std::time::Duration;
        let price = Duration::from_millis(5);
        let (mut r, _) = moves_priced(price, Duration::from_micros(1));
        slow_looks(&r);
        let mut frame = 0;
        while r.dec.caches().counts().shapes.moved_in_place == 0 {
            frame += 1;
            assert!(frame < 10, "its fills never cost a make");
            lock_at(&r, frame);
            ram_bytes(&r, 1, 1024, Some(0x20));
            let used = [(BLOCK, frame, RGFX_SURFACE_USE_REFILL)];
            use_flagged(&mut r, 1, 0x200 + frame, &used);
            takes(&r, Duration::from_micros(1));
            complete_staged(&r);
        }
        assert!(frame > 2, "one fill cost a make");
        let gpu = Duration::from_nanos(r.dec.caches().counts().fill_gpu_ns);
        assert!(gpu < price / 10, "the GPU's part alone was {gpu:?}");
    }

    /// A guest that locks a surface, writes it and unlocks it while the begin of a command buffer
    /// that uses the surface moves its shape in place over the pages keeps its write, though the
    /// move's make copies the bytes out and back as the guest locks. The lock asks the host
    /// nothing, as the pages took the GPU's write before the move; it waits on the block's hold
    /// word, raised for the span, and writes once the bytes are back (`shapes`, "The hold")
    #[test]
    fn a_write_under_a_lock_inside_a_move_in_place_is_kept() {
        let mut r = shaped_staged_deferred();
        let (window, lock) = lock_and_write(&r, 1, 0x5a);
        let written = Arc::new(AtomicBool::new(false));
        let wrote = Arc::clone(&written);
        let made = in_place_restoring(&r, move || {
            window();
            wrote.store(true, Ordering::SeqCst);
        });
        written_before_its_pages(&mut r);
        assert!(made.lock().is_empty(), "no make asked before the pages");
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        join_lock(&lock);
        assert_eq!(*made.lock(), [(0x2, 0, 128)], "moved in place");
        assert!(
            written.load(Ordering::SeqCst),
            "the guest locked inside the move"
        );
        let bytes = ram_bytes(&r, 1, 1024, None);
        let kept = bytes.iter().filter(|&&b| b == 0x5a).count();
        assert_eq!(kept, 1024, "the guest's write kept: {:x?}", &bytes[..8]);
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!(
            (shapes.moved_in_place, shapes.hold_spans, shapes.hold_waited),
            (1, 1, 1),
            "moved under the hold, which the lock waited on"
        );
        assert_eq!(hold_word(&r), 0, "lowered");
    }

    /// A read-write CPU lock of [`BLOCK`]'s surface, as the kext takes one: the surface's CPU
    /// generation moved to `generation` in the block's header.
    fn lock_at(r: &Rig, generation: u64) {
        use super::super::surface_cache::CPU_GEN_OFFSET;
        let at = BLOCK + CPU_GEN_OFFSET;
        assert!(r.dec.region.write(at, &generation.to_le_bytes()));
    }

    /// A guest's write to the pages after the download that lets a shape move in place, under a
    /// read-write lock that moves the surface's CPU generation, holds the move until a use shows
    /// its unlock: the begin of a use at the new generation without `RGFX_SURFACE_USE_REFILL`,
    /// the lock maybe held still, moves nothing and fills the shape's own image from the pages,
    /// with the newer bytes. The begin of the use that carries the flag at that generation
    /// settles it and moves the shape there, its image in place over the pages that hold those
    /// bytes, with no copy and no fill of it (`shapes`, "In place")
    #[test]
    fn a_guest_write_after_the_download_moves_the_shape_at_the_begin_that_shows_its_unlock() {
        use reims_vgpu_graphics::ops::RGFX_SURFACE_USE_REFILL;
        let mut r = shaped_staged_deferred();
        let made = in_place(&r, |_| None);
        let page = r.page;
        let own = written_before_its_pages(&mut r);
        lock_at(&r, 1);
        ram_bytes(&r, 1, 2 * page, Some(0x22));

        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 1, false)]);
        complete_staged(&r);
        let calls = r.p.call_log().since(mark);
        assert!(made.lock().is_empty(), "no move before the unlock shows");
        assert!(retargets(&calls).is_empty());
        let filled: Vec<u64> = fills(&calls).into_iter().map(|(_, _, to)| to).collect();
        assert!(filled.contains(&own), "the newer bytes filled: {filled:?}");
        assert_eq!(r.dec.caches().counts().shapes.moved_in_place, 0);

        let mark = r.p.call_log().mark();
        use_flagged(&mut r, 1, 0x102, &[(BLOCK, 1, RGFX_SURFACE_USE_REFILL)]);
        complete_staged(&r);
        let calls = r.p.call_log().since(mark);
        assert_eq!(*made.lock(), [(0x2, 0, 128)], "moved at the unlock's begin");
        assert_eq!(retargets(&calls).len(), 1);
        assert!(texture_copies(&calls).is_empty(), "no copy");
        assert!(fills(&calls).is_empty(), "no fill");
        assert_eq!(r.dec.caches().counts().shapes.moved_in_place, 1);
    }

    /// A begin moves no shape of a surface a display holds in place, counted, and asks the
    /// platform for no image; the first past the hold does (`shapes`, "A surface the display
    /// holds")
    #[test]
    fn a_move_in_place_of_a_surface_the_display_holds_waits_for_a_begin_past_the_hold() {
        use reims_vgpu_graphics::ops::RGFX_SURFACE_USE_REFILL;
        let mut r = shaped_staged_deferred();
        let made = in_place(&r, |_| None);
        let page = r.page;
        written_before_its_pages(&mut r);
        lock_at(&r, 1);
        ram_bytes(&r, 1, 2 * page, Some(0x22));

        let shown = shown_while_set(&r);
        let mark = r.p.call_log().mark();
        use_flagged(&mut r, 1, 0x101, &[(BLOCK, 1, RGFX_SURFACE_USE_REFILL)]);
        complete_staged(&r);
        assert!(made.lock().is_empty(), "no image asked for");
        assert!(retargets(&r.p.call_log().since(mark)).is_empty());
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!((shapes.moved_in_place, shapes.moves_shown), (0, 1));

        shown.store(false, Ordering::SeqCst);
        let mark = r.p.call_log().mark();
        use_flagged(&mut r, 1, 0x102, &[(BLOCK, 1, RGFX_SURFACE_USE_REFILL)]);
        complete_staged(&r);
        assert_eq!(*made.lock(), [(0x2, 0, 128)]);
        assert_eq!(retargets(&r.p.call_log().since(mark)).len(), 1);
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!((shapes.moved_in_place, shapes.moves_shown), (1, 1));
    }

    /// A begin moves nothing of a block whose header holds a CPU generation other than its use's,
    /// though the use shows the unlock of the lock that moved its own: a read-write lock taken
    /// since, which the guest may hold still, writing the pages. The begin of the use that shows
    /// that lock's unlock, at the header's generation, moves the shape (`shapes`, "In place")
    #[test]
    fn a_lock_retaken_since_the_unlock_a_use_shows_holds_the_move_at_its_begin() {
        use reims_vgpu_graphics::ops::RGFX_SURFACE_USE_REFILL;
        let mut r = shaped_staged_deferred();
        let made = in_place(&r, |_| None);
        let page = r.page;
        written_before_its_pages(&mut r);
        lock_at(&r, 1);
        ram_bytes(&r, 1, 2 * page, Some(0x22));
        lock_at(&r, 2);

        for cb in [0x101, 0x102] {
            let mark = r.p.call_log().mark();
            use_flagged(&mut r, 1, cb, &[(BLOCK, 1, RGFX_SURFACE_USE_REFILL)]);
            complete_staged(&r);
            let calls = r.p.call_log().since(mark);
            assert!(made.lock().is_empty(), "no move while a lock may be held");
            assert!(retargets(&calls).is_empty());
        }
        assert_eq!(r.dec.caches().counts().shapes.moved_in_place, 0);

        let mark = r.p.call_log().mark();
        use_flagged(&mut r, 1, 0x103, &[(BLOCK, 2, RGFX_SURFACE_USE_REFILL)]);
        complete_staged(&r);
        let calls = r.p.call_log().since(mark);
        assert_eq!(*made.lock(), [(0x2, 0, 128)], "moved once its unlock shows");
        assert_eq!(retargets(&calls).len(), 1);
        assert_eq!(r.dec.caches().counts().shapes.moved_in_place, 1);
    }

    /// A surface the guest lends the host's video each frame, as its kext lends one: a
    /// read-write lock and its unlock, which move the generation with no write of the CPU's, the
    /// next use showing the unlock, then the guest's GPU write and the next lend's download. The
    /// shape made before the pages moves in place at the first such use's begin, and no later
    /// download copies anything out of the cache or counts a straight download (where the
    /// moves waited for a begin after the unlock's, every lend's lock moved the generation first,
    /// and a block downloaded every frame: 458 times in job 85387)
    #[test]
    fn a_surface_lent_each_frame_moves_in_place_at_the_first_use_that_shows_a_lend_s_unlock() {
        use reims_vgpu_graphics::ops::RGFX_SURFACE_USE_REFILL;
        let mut r = shaped_staged_deferred();
        let made = in_place(&r, |_| None);
        let cache = cache_id(&r);
        let code = "rt-shape-downloads-refused-no-pages";
        written_before_its_pages(&mut r);
        let (was, downloaded) = (counted(code), r.dec.caches().counts().shapes.downloaded);
        for frame in 1..=3u64 {
            lock_at(&r, frame);
            use_flagged(
                &mut r,
                1,
                0x100 + 2 * frame,
                &[(BLOCK, frame, RGFX_SURFACE_USE_REFILL)],
            );
            complete_staged(&r);
            assert_eq!(
                made.lock().len(),
                1,
                "frame {frame}: moved at frame 1's use, once"
            );
            shader_writes(&mut r, 0x101 + 2 * frame, 25);
            complete_staged(&r);
            let mark = r.p.call_log().mark();
            let done = download(&r, BLOCK);
            complete_staged(&r);
            let calls = r.p.call_log().since(mark);
            assert!(done.load(Ordering::SeqCst), "frame {frame}: answered");
            assert!(
                written_back(&calls).is_empty(),
                "frame {frame}: no write-back"
            );
            assert!(
                copies_out(&calls, cache).is_empty(),
                "frame {frame}: no copy out"
            );
        }
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!(shapes.moved_in_place, 1);
        assert_eq!((shapes.in_place_writes, shapes.downloaded), (3, downloaded));
        assert_eq!(counted(code) - was, 0, "no straight download");
    }

    /// The bytes of the in-place image `image`'s texels, `length` of them from its first: its
    /// buffer's from its offset, the pages' import ([`in_place`]); written with `with` first, as a
    /// GPU write through the image puts them, where given.
    fn image_bytes(r: &Rig, image: u64, length: usize, with: Option<u8>) -> Vec<u8> {
        use reims_vgpu_vulkan::core::num::ToUsize as _;
        use reims_vgpu_vulkan::core::platform::ObjId;
        use reims_vgpu_vulkan::core::testkit::objects::{TextureLies, TextureModel, kind};
        let texture = (r.p.world().find(ObjId(image)))
            .and_then(|o| o.cast::<kind::Texture>())
            .expect("a live image");
        let (parent, lies) = texture
            .with_model(|m: &TextureModel| (m.parent.as_ref().map(|p| p.clone_ref()), m.lies));
        let Some(TextureLies::OverBuffer { offset, .. }) = lies else {
            panic!("an image in place over a buffer: {lies:?}");
        };
        let buffer = (parent.and_then(|p| p.cast::<kind::Buffer>())).expect("over a buffer");
        let (contents, size) = (buffer.contents(), buffer.length());
        assert!(
            offset.to_usize() + length <= size.to_usize(),
            "within its buffer"
        );
        // SAFETY: `length` bytes of the live buffer's from `offset`, within it, which no work of
        // the test's uses now.
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(contents.as_ptr::<u8>().add(offset.to_usize()), length)
        };
        if let Some(value) = with {
            bytes.fill(value);
        }
        bytes.to_vec()
    }

    /// What a guest writes on the CPU under a lend's read-write lock, and unlocks, is what the
    /// shape's image reads once the begin of the use that shows the unlock moves it in place: the
    /// image lies over the pages that hold those bytes. A GPU write through the image after the
    /// move is in the pages, so the download that follows copies nothing, and the guest reads the
    /// GPU's bytes there (`shapes`, "In place")
    #[test]
    fn a_cpu_write_under_a_lend_is_what_the_moved_image_reads_and_a_gpu_write_is_in_the_pages() {
        use reims_vgpu_graphics::ops::RGFX_SURFACE_USE_REFILL;
        let mut r = shaped_staged_deferred();
        in_place(&r, |_| None);
        let cache = cache_id(&r);
        written_before_its_pages(&mut r);
        lock_at(&r, 1);
        let wrote = ram_bytes(&r, 1, 1024, Some(0x5c));

        let mark = r.p.call_log().mark();
        use_flagged(&mut r, 1, 0x101, &[(BLOCK, 1, RGFX_SURFACE_USE_REFILL)]);
        complete_staged(&r);
        let moved = retargets(&r.p.call_log().since(mark));
        assert_eq!(moved.len(), 1, "{moved:?}");
        let image = moved[0].1;
        // The fake's view of the pages takes the guest's RAM, and gives it its own writes, at
        // each sync of its memory, as a mapping of the same pages does at once.
        r.p.fake_vm().sync();
        assert_eq!(image_bytes(&r, image, 1024, None), wrote, "the CPU's bytes");

        shader_writes(&mut r, 0x102, 25);
        complete_staged(&r);
        image_bytes(&r, image, 1024, Some(0xa7));
        r.p.fake_vm().sync();
        let mark = r.p.call_log().mark();
        let done = download(&r, BLOCK);
        complete_staged(&r);
        let calls = r.p.call_log().since(mark);
        assert!(done.load(Ordering::SeqCst), "answered");
        assert!(written_back(&calls).is_empty(), "no write-back");
        assert!(copies_out(&calls, cache).is_empty(), "no copy out");
        let pages = ram_bytes(&r, 1, 1024, None);
        assert!(
            pages.iter().all(|&b| b == 0xa7),
            "the GPU's bytes: {:x?}",
            &pages[..8]
        );
    }

    /// A move in place the platform refuses leaves the shape on its own image for good, counted
    /// by the platform's why and not asked again at later begins; its later straight downloads
    /// are counted by that why (`shapes`, "In place")
    #[test]
    fn a_refused_move_in_place_leaves_the_shape_on_its_own_image() {
        let mut r = shaped_staged_deferred();
        let made = in_place(&r, |_| Some("linear-features"));
        let code = "rt-shape-moved-in-place-refused-linear-features";
        let downloads = "rt-shape-downloads-refused-linear-features";
        let (was, downloads_was) = (counted(code), counted(downloads));
        written_before_its_pages(&mut r);
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        assert_eq!(made.lock().len(), 1, "asked once");
        assert_eq!(counted(code) - was, 1);
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!(
            (shapes.moved_in_place, shapes.moved_in_place_refused),
            (0, 1)
        );

        shader_writes(&mut r, 0x102, 25);
        complete_staged(&r);
        let done = download(&r, BLOCK);
        complete_staged(&r);
        assert!(done.load(Ordering::SeqCst), "answered");
        use_surfaces(&mut r, 1, 0x103, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        assert_eq!(made.lock().len(), 1, "not asked again");
        assert_eq!(counted(downloads) - downloads_was, 1);
    }

    /// A move in place makes each texture over the shape a view of an image of the textures'
    /// usages together, which Metal views in another format only where that usage holds
    /// `PixelFormatView` (or is Unknown): in the image's own format and its sRGB sibling alone
    /// otherwise. Metal makes each texture over an IOSurface in its own format whatever its
    /// usage, so a `BGRA8Unorm` storage shape that an `R32Uint` texture of no `PixelFormatView`
    /// usage also took moves in place to an image of `PixelFormatView` beside the textures'
    /// `ShaderRead` and `ShaderWrite`, each texture's view made a view of it, with nothing
    /// declined; a later `R32Uint` texture over the shape is a view of that image, which takes
    /// it, and does not move the shape off it (`shapes`, "In place")
    #[test]
    fn a_move_takes_pixel_format_view_for_a_texture_in_another_format_of_its_texel_s_size() {
        let mut r = shaped_staged_deferred();
        let made = in_place(&r, |_| None);
        let code = "rt-shape-moved-in-place-refused-retarget";
        let was = counted(code);
        let own = written_before_its_pages(&mut r);
        let other = texture_as_image(&mut r, 26, 53, (32, 8), 0x1);
        assert_eq!(
            other, own,
            "the R32Uint texture is a view of the storage shape's image"
        );

        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        let calls = r.p.call_log().since(mark);
        assert_eq!(*made.lock(), [(0x13, 0, 128)], "PixelFormatView beside 0x3");
        assert_eq!(retargets(&calls).len(), 2, "both views");
        assert_eq!(counted(code) - was, 0);
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!(
            (shapes.moved_in_place, shapes.moved_in_place_refused),
            (1, 0)
        );

        let later = texture_as_image(&mut r, 27, 53, (32, 8), 0x1);
        assert_ne!(later, own, "a view of the image in place");
        assert_eq!(r.dec.caches().counts().shapes.moved_widened, 0);
    }

    /// The usage of a move's image keeps Metal's rules for views of a texture: the textures'
    /// usage where Metal views an image of it in each of their formats (its own, its sRGB
    /// sibling, or any where the usage is Unknown or holds `PixelFormatView`), that usage with
    /// `PixelFormatView` where a format is another uncompressed colour format of the texel's
    /// size, and none where one is of another size or no colour format (`shapes`, "In place")
    #[test]
    fn a_moves_image_takes_pixel_format_view_only_for_metals_views_of_its_texel_s_size() {
        // BGRA8Unorm, BGRA8Unorm_sRGB, R32Uint, RGBA8Unorm, RGBA16Float, Depth32Float.
        assert_eq!(move_usage(80, 0x3, &[80]), Some(0x3));
        assert_eq!(move_usage(80, 0x3, &[80, 81]), Some(0x3));
        assert_eq!(move_usage(80, 0x3, &[80, 53]), Some(0x13));
        assert_eq!(move_usage(80, 0x1, &[80, 81, 70]), Some(0x11));
        assert_eq!(move_usage(80, 0x13, &[80, 53]), Some(0x13));
        assert_eq!(move_usage(80, 0, &[80, 53]), Some(0));
        assert_eq!(move_usage(80, 0x3, &[80, 115]), None);
        assert_eq!(move_usage(80, 0x3, &[80, 252]), None);
        assert_eq!(move_usage(80, 0x3, &[80, 53, 115]), None);
    }

    /// The other side of Metal's rule a move in place keeps: a texture over the shape in the
    /// image's sRGB sibling, or in another format of its texel's size where a texture's usage
    /// brings `PixelFormatView` into the image's, is a view the image in place takes, and the
    /// shape moves there, each texture's view made a view of it (`shapes`, "In place")
    #[test]
    fn a_move_takes_a_texture_in_the_srgb_sibling_or_with_pixel_format_view() {
        for (format, usage, image_usage) in [(81, 0x1, 0x3), (53, 0x11, 0x13)] {
            let mut r = shaped_staged_deferred();
            let made = in_place(&r, |_| None);
            written_before_its_pages(&mut r);
            texture_as_image(&mut r, 26, format, (32, 8), usage);
            let mark = r.p.call_log().mark();
            use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 0, false)]);
            complete_staged(&r);
            let calls = r.p.call_log().since(mark);
            assert_eq!(*made.lock(), [(image_usage, 0, 128)], "format {format}");
            assert_eq!(retargets(&calls).len(), 2, "format {format}: both views");
            assert_eq!(r.dec.caches().counts().shapes.moved_in_place, 1);
        }
    }

    /// A texture made over a shape while a begin makes the shape's image in place, with the
    /// caches' lock let go of, may declare a usage no texture over the shape declared before:
    /// the image, made of the usages asked before, lacks it, and the texture's view, made a view
    /// of the image by the move, would be used as the image does not take. The move is raced,
    /// counted, and its image let go of with no retarget; the next begin moves the shape to an
    /// image of every usage asked (`shapes`, "In place")
    #[test]
    fn a_texture_of_a_new_usage_made_while_a_moves_image_is_made_races_the_move() {
        let mut r = shaped_staged_deferred();
        let made = InPlaceMade::default();
        let (kept, caches, p) = (
            Arc::clone(&made),
            Arc::clone(&r.dec.surface_caches),
            Arc::clone(&r.p),
        );
        let asked = AtomicBool::new(false);
        r.dec.set_surface_in_place(
            Arc::new(
                move |device: &<FakePlatform as Platform>::Device,
                      over: &<FakePlatform as Platform>::Buffer,
                      desc: &TextureDesc,
                      (offset, bytes_per_row): (u64, u64),
                      _: &mut dyn RestoreFence| {
                    kept.lock().push((desc.usage, offset, bytes_per_row));
                    // A guest texture over texture 25's storage shape, made meanwhile, declaring
                    // `ShaderRead` beside the `ShaderWrite` the image is made of: what its make
                    // records of the shape (`surface_cache`'s `Caches::shape`).
                    if !asked.swap(true, Ordering::SeqCst) {
                        let key = ShapeKey {
                            plane: 0,
                            offset: 0,
                            bytes_per_row: 128,
                            width: 32,
                            height: 8,
                            texel_bytes: 4,
                            storage: true,
                        };
                        let image = shape_image_desc(80, &key);
                        let ask = InPlaceAsk {
                            usage: 0x3,
                            generation: None,
                        };
                        let found = caches.shape(device, BLOCK, key, (&image, ask));
                        assert!(found.is_some(), "texture 25's shape");
                    }
                    let descriptor = p.texture_descriptor(desc);
                    match over.new_texture(&descriptor, offset, bytes_per_row) {
                        Some(image) => Ok(image),
                        _ => Err(InPlaceRefused::of("fake")),
                    }
                },
            ),
            None,
        );
        written_before_its_pages(&mut r);

        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        let calls = r.p.call_log().since(mark);
        assert_eq!(*made.lock(), [(0x2, 0, 128)], "of the usage asked before");
        assert!(retargets(&calls).is_empty(), "no view made a view of it");
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!((shapes.moved_in_place, shapes.moved_in_place_raced), (0, 1));

        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x102, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        let calls = r.p.call_log().since(mark);
        assert_eq!(
            *made.lock(),
            [(0x2, 0, 128), (0x3, 0, 128)],
            "then of both usages"
        );
        assert_eq!(retargets(&calls).len(), 1, "texture 25's view");
        assert_eq!(r.dec.caches().counts().shapes.moved_in_place, 1);
    }

    /// A move in place whose shape went while its image was made with the caches' lock let go
    /// of, and another of its key on another image took its identity (its tag's address), is
    /// raced: the move would make the views of the image it was asked for the image's, not those
    /// of the shape the table holds then. The window stands that shape in by giving the shape
    /// another image under its identity (`shapes`, "In place")
    #[test]
    fn a_move_in_place_whose_shape_is_another_meanwhile_is_raced() {
        let mut r = shaped_staged_deferred();
        let made = InPlaceMade::default();
        let shape = Arc::new(Mutex::new(None::<u64>));
        let (kept, caches, p, id, held) = (
            Arc::clone(&made),
            Arc::clone(&r.dec.surface_caches),
            Arc::clone(&r.p),
            Arc::clone(&shape),
            Mutex::new(Vec::new()),
        );
        r.dec.set_surface_in_place(
            Arc::new(
                move |device: &<FakePlatform as Platform>::Device,
                      over: &<FakePlatform as Platform>::Buffer,
                      desc: &TextureDesc,
                      (offset, bytes_per_row): (u64, u64),
                      _: &mut dyn RestoreFence| {
                    kept.lock().push((desc.usage, offset, bytes_per_row));
                    if let Some(id) = id.lock().take() {
                        let other = p.own_texture(device, desc).expect("another image");
                        let own = caches.replace_shape_image(BLOCK, id, other);
                        held.lock().push(own.expect("the moving shape"));
                    }
                    let descriptor = p.texture_descriptor(desc);
                    match over.new_texture(&descriptor, offset, bytes_per_row) {
                        Some(image) => Ok(image),
                        _ => Err(InPlaceRefused::of("fake")),
                    }
                },
            ),
            None,
        );
        written_before_its_pages(&mut r);
        let moving = r
            .dec
            .entry(25)
            .unwrap()
            .shape
            .as_ref()
            .unwrap()
            .reference
            .id();
        *shape.lock() = Some(moving);

        let mark = r.p.call_log().mark();
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        let calls = r.p.call_log().since(mark);
        assert_eq!(made.lock().len(), 1, "asked once");
        assert!(retargets(&calls).is_empty(), "no view made a view of it");
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!((shapes.moved_in_place, shapes.moved_in_place_raced), (0, 1));
    }

    /// A shape whose image is made in place with the caches' lock let go of, while the kext names
    /// the block again over other pages (a new surface there, its `SURFACE_PAGES` taken on another
    /// thread than the texture's make), lies in no cache: the block's new cache takes neither the
    /// image nor the import of the old pages it lies over, as where the block lost its cache
    /// meanwhile (`shapes`, "In place")
    #[test]
    fn a_make_in_place_over_a_block_named_again_meanwhile_keeps_nothing_of_it() {
        let mut r = shaped_staged();
        let page = r.page;
        let (into_window, in_window) = std::sync::mpsc::channel::<()>();
        let (go, gone) = std::sync::mpsc::channel::<()>();
        let (into_window, gone) = (Mutex::new(into_window), Mutex::new(gone));
        let p = Arc::clone(&r.p);
        r.dec.set_surface_in_place(
            Arc::new(
                move |_: &<FakePlatform as Platform>::Device,
                      over: &<FakePlatform as Platform>::Buffer,
                      desc: &TextureDesc,
                      (offset, bytes_per_row): (u64, u64),
                      _: &mut dyn RestoreFence| {
                    into_window.lock().send(()).unwrap();
                    gone.lock().recv().unwrap();
                    let descriptor = p.texture_descriptor(desc);
                    match over.new_texture(&descriptor, offset, bytes_per_row) {
                        Some(image) => Ok(image),
                        _ => Err(InPlaceRefused::of("fake")),
                    }
                },
            ),
            None,
        );
        let (caches, device) = (Arc::clone(&r.dec.surface_caches), r.device.clone_ref());
        std::thread::scope(|scope| {
            let made = scope.spawn(move || {
                let key = ShapeKey {
                    plane: 0,
                    offset: 0,
                    bytes_per_row: 128,
                    width: 32,
                    height: 8,
                    texel_bytes: 4,
                    storage: true,
                };
                let image = shape_image_desc(80, &key);
                let ask = InPlaceAsk {
                    usage: 0x2,
                    generation: Some(0),
                };
                let held = caches.shape(&device, BLOCK, key, (&image, ask));
                held.and_then(|(shape, _)| caches.in_place_usage(BLOCK, &shape))
            });
            in_window.recv().unwrap();
            assert_eq!(
                r.pages_cached(BLOCK, &[(3, 2)], 2 * page, true),
                RGFX_STATUS_OK,
                "named again over other pages"
            );
            go.send(()).unwrap();
            assert_eq!(
                made.join().unwrap(),
                None,
                "no shape in place over the old pages"
            );
        });
        assert_eq!(r.dec.caches().counts().shapes.in_place, 0);
    }

    /// The kext names a block again over other pages after a make in place was decided and before
    /// its hold: the guest has the old pages back, so the make's copy of them out and back would
    /// undo what the CPU writes there meanwhile, and a hold raised on the block's new surface keeps
    /// no such write out, though its CPU generation is the one the make was decided at. The make is
    /// refused as `busy`, nothing copied out or back, and the texture lies in no cache (`shapes`,
    /// "The hold")
    #[test]
    fn a_make_in_place_over_a_block_named_again_ahead_of_its_hold_copies_nothing() {
        let mut r = shaped_staged();
        let page = r.page;
        let (into_ahead, in_ahead) = std::sync::mpsc::channel::<()>();
        let (go, gone) = std::sync::mpsc::channel::<()>();
        let (into_ahead, gone) = (Mutex::new(into_ahead), Mutex::new(gone));
        let windows = Arc::new(AtomicU64::new(0));
        let opened = Arc::clone(&windows);
        let made = in_place_restoring_with(
            &r,
            move || {
                into_ahead.lock().send(()).unwrap();
                gone.lock().recv().unwrap();
            },
            move || {
                opened.fetch_add(1, Ordering::SeqCst);
            },
        );
        let (caches, device) = (Arc::clone(&r.dec.surface_caches), r.device.clone_ref());
        std::thread::scope(|scope| {
            let making = scope.spawn(move || {
                let key = ShapeKey {
                    plane: 0,
                    offset: 0,
                    bytes_per_row: 128,
                    width: 32,
                    height: 8,
                    texel_bytes: 4,
                    storage: true,
                };
                let image = shape_image_desc(80, &key);
                let ask = InPlaceAsk {
                    usage: 0x2,
                    generation: Some(0),
                };
                let held = caches.shape(&device, BLOCK, key, (&image, ask));
                held.is_some()
            });
            in_ahead.recv().unwrap();
            assert_eq!(
                r.pages_cached(BLOCK, &[(3, 2)], 2 * page, true),
                RGFX_STATUS_OK,
                "named again over other pages"
            );
            go.send(()).unwrap();
            assert!(!making.join().unwrap(), "in no cache");
        });
        assert_eq!(made.lock().len(), 1, "asked");
        assert_eq!(windows.load(Ordering::SeqCst), 0, "nothing copied out");
        let shapes = r.dec.caches().counts().shapes;
        assert_eq!(
            (shapes.in_place, shapes.hold_busy, shapes.hold_spans),
            (0, 1, 0)
        );
        assert_eq!(hold_word(&r), 0, "never raised");
    }

    /// A begin's move of a shape in place whose block the kext names again over other pages while
    /// the image is made, the caches' lock let go of, leaves the block's new cache without the
    /// import of the old pages: the next shape in place over the block lies over an import of the
    /// new ones (`shapes`, "In place")
    #[test]
    fn a_move_in_place_over_a_block_named_again_meanwhile_keeps_no_import_of_it() {
        let mut r = shaped_staged_deferred();
        let page = r.page;
        let (into_window, in_window) = std::sync::mpsc::channel::<()>();
        let (go, gone) = std::sync::mpsc::channel::<()>();
        let (into_window, gone) = (Mutex::new(into_window), Mutex::new(gone));
        let imports = Arc::new(Mutex::new(Vec::new()));
        let (p, seen) = (Arc::clone(&r.p), Arc::clone(&imports));
        r.dec.set_surface_in_place(
            Arc::new(
                move |_: &<FakePlatform as Platform>::Device,
                      over: &<FakePlatform as Platform>::Buffer,
                      desc: &TextureDesc,
                      (offset, bytes_per_row): (u64, u64),
                      _: &mut dyn RestoreFence| {
                    let moves = seen.lock().is_empty();
                    seen.lock().push(Arg::obj(over).as_obj().unwrap().0);
                    if moves {
                        into_window.lock().send(()).unwrap();
                        gone.lock().recv().unwrap();
                    }
                    let descriptor = p.texture_descriptor(desc);
                    match over.new_texture(&descriptor, offset, bytes_per_row) {
                        Some(image) => Ok(image),
                        _ => Err(InPlaceRefused::of("fake")),
                    }
                },
            ),
            None,
        );
        written_before_its_pages(&mut r);
        let (mut dec, device) = (r.dec.sibling(), r.device.clone_ref());
        let begin = surfaces_message(1, 0x101, &[(BLOCK, 0, false)], false);
        std::thread::scope(|scope| {
            let begun = scope.spawn(move || dec.decode(&device, &begin).unwrap());
            in_window.recv().unwrap();
            assert_eq!(
                r.pages_cached(BLOCK, &[(3, 2)], 2 * page, true),
                RGFX_STATUS_OK,
                "named again over other pages"
            );
            go.send(()).unwrap();
            assert_eq!(begun.join().unwrap(), Ok(()));
        });
        complete_staged(&r);
        assert_eq!(r.dec.caches().counts().shapes.moved_in_place, 0, "raced");

        let key = ShapeKey {
            plane: 0,
            offset: 0,
            bytes_per_row: 128,
            width: 32,
            height: 8,
            texel_bytes: 4,
            storage: true,
        };
        let ask = InPlaceAsk {
            usage: 0x2,
            generation: Some(0),
        };
        let image = shape_image_desc(80, &key);
        let caches = &r.dec.surface_caches;
        assert!(
            (caches.shape(&r.device, BLOCK, key, (&image, ask))).is_some(),
            "a shape over the new pages"
        );
        let imports = imports.lock();
        assert_eq!(imports.len(), 2, "both made in place");
        assert_ne!(imports[0], imports[1], "over the new pages");
    }

    /// A command buffer whose video ops name a cache's buffer readies it at its begin: its
    /// memory made, and the pages taken where it lacks them (`surface_cache`'s module doc,
    /// "Straight fills"). A write through a shape in place over the pages, by a command buffer of
    /// another queue begun and finished after that begin, leaves the buffer lacking the pages; a
    /// video op of the buffer begun before it, met after that finish, reads the buffer as its
    /// begin left it, as it reads one whose shape not in place such a write reached, and is not
    /// dropped (`surface_cache`'s `Caches::memory_of`)
    #[test]
    fn a_video_op_begun_before_a_write_in_place_finishes_is_not_dropped() {
        use super::super::surface_cache::{MemoryOf, Reach};
        let mut r = shaped_staged_deferred();
        in_place(&r, |_| None);
        written_before_its_pages(&mut r);
        use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        assert_eq!(r.dec.caches().counts().shapes.moved_in_place, 1);
        let caches = Arc::clone(&r.dec.surface_caches);
        let buffer = (r.dec.caches().buffer(BLOCK)).map(|b| b.clone_ref());
        let buffer = buffer.expect("the cache's buffer");

        // The video buffer's begin, on a queue of its own: an encode names the cache's buffer.
        let queue = r.device.new_command_queue().unwrap();
        let cb = queue.command_buffer().unwrap();
        let reach = Reach {
            video: true,
            named: vec![(BLOCK, true)],
            ..Reach::default()
        };
        let (_, uses) = caches
            .before(&r.device, &cb, &reading(BLOCK, 0), &reach)
            .unwrap();
        let begun = caches.memory_of(Some(BLOCK), &buffer);

        // The write through the shape in place, begun and finished on queue 1 meanwhile.
        let lacking = r.dec.caches().counts().lacking_named;
        shader_writes(&mut r, 0x102, 25);
        complete_staged(&r);
        let writes = r.dec.caches().counts().shapes.in_place_writes;
        let met = caches.memory_of(Some(BLOCK), &buffer);
        drop(uses);
        assert_eq!(
            (begun, met, writes),
            (MemoryOf::Made, MemoryOf::Made, 1),
            "the video op met after the write"
        );
        assert_eq!(
            r.dec.caches().counts().lacking_named,
            lacking,
            "none dropped"
        );
    }

    /// Where the caches' copies are staged, a new shape of a cache whose buffer lacks the pages
    /// fills straight from them through a piece the host's CPU reads them into, with the caches'
    /// lock let go of (`surface_cache`'s `OwedRead`): another thread takes the lock while the read
    /// is held
    #[test]
    fn a_staged_straight_fill_of_a_new_shape_reads_the_pages_with_the_lock_let_go_of() {
        let mut r = shaped_staged();
        texture(&mut r, 21, 80, (32, 8));
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 2, false)]);
        complete_staged(&r);
        texture(&mut r, 22, 80, (16, 4));
        let caches = Arc::clone(&r.dec.surface_caches);
        let (reached, free, ()) = lock_while_read(&caches, ram_at(&r, 1, 2), || {
            use_surfaces(&mut r, 1, 0x101, &[(BLOCK, 2, false)]);
        });
        complete_staged(&r);
        assert_eq!(
            (reached, free),
            (true, true),
            "(the new shape's fill read the pages, the lock was free meanwhile)"
        );
        assert_eq!(r.dec.caches().counts().shapes.straight_fills, 2);
    }

    /// Where the caches' copies are staged, a texture made over a cache's buffer that lacks the
    /// pages has the buffer take them through a piece the host's CPU reads them into, with the
    /// caches' lock let go of (`surface_cache`'s `OwedRead`): another thread takes the lock while
    /// the read is held
    #[test]
    fn a_staged_refill_for_a_texture_over_the_buffer_reads_the_pages_with_the_lock_let_go_of() {
        use reims_vgpu_graphics::wire::{
            RGFX_CMD_TEXTURE_FROM_BUFFER, RgfxMsgHeader, RgfxTextureDescriptor,
            RgfxTextureFromBuffer,
        };
        use zerocopy::IntoBytes as _;
        let mut r = shaped_staged();
        texture_image(&mut r, 21, 80, (32, 8));
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        let m = RgfxTextureFromBuffer {
            header: RgfxMsgHeader::of(
                RGFX_CMD_TEXTURE_FROM_BUFFER,
                size_of::<RgfxTextureFromBuffer>(),
                0,
            ),
            obj_id: 30,
            resource_id: 0x41,
            buffer_obj_id: 10,
            offset: 0,
            bytes_per_row: 64 * 4,
            desc: RgfxTextureDescriptor {
                pixel_format: 80,
                texture_type: 2,
                width: 64,
                height: 16,
                depth: 1,
                mipmap_level_count: 1,
                array_length: 1,
                sample_count: 1,
                usage: 1,
                ..RgfxTextureDescriptor::default()
            },
        };
        let caches = Arc::clone(&r.dec.surface_caches);
        let (reached, free, decoded) = lock_while_read(&caches, ram_at(&r, 1, 2), || {
            r.dec.decode(&r.device, m.as_bytes()).unwrap()
        });
        assert_eq!(decoded, Ok(()));
        complete_staged(&r);
        assert_eq!(
            (reached, free),
            (true, true),
            "(the buffer's refill read the pages, the lock was free meanwhile)"
        );
        let counts = r.dec.caches().counts();
        assert_eq!((counts.buffer_refills, counts.buffer_refills_named), (1, 1));
    }

    /// Where the caches' copies are staged, a download of a cache whose buffer lacks the pages,
    /// and whose shapes go into the buffer first, has the buffer take the pages through a piece
    /// the host's CPU reads them into, with the caches' lock let go of (`surface_cache`'s
    /// `OwedRead`): another thread takes the lock while the read is held
    #[test]
    fn a_staged_download_s_refill_reads_the_pages_with_the_lock_let_go_of() {
        let mut r = shaped_staged();
        r.dec.surface_caches.set_no_straight_downloads();
        writable_at(&mut r, 25, 64);
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 2, false)]);
        complete_staged(&r);
        shader_writes(&mut r, 0x101, 25);
        complete_staged(&r);
        let caches = Arc::clone(&r.dec.surface_caches);
        let (reached, free, done) =
            lock_while_read(&caches, ram_at(&r, 1, 2), || download(&r, BLOCK));
        complete_staged(&r);
        assert!(done.load(Ordering::SeqCst), "answered");
        assert_eq!(
            (reached, free),
            (true, true),
            "(the download's refill read the pages, the lock was free meanwhile)"
        );
        assert_eq!(r.dec.caches().counts().buffer_refills, 1);
    }

    /// Where the caches' copies are staged, a guest's synchronize of a texture over a cache whose
    /// buffer lacks the pages has the buffer take them, inside the guest's blit encoder, through a
    /// piece the host's CPU reads them into with the caches' lock let go of, before the guest's
    /// command buffer is committed (`surface_cache`'s `OwedRead`): another thread takes the lock
    /// while the read is held
    #[test]
    fn a_staged_synchronize_s_refill_reads_the_pages_with_the_lock_let_go_of() {
        let mut r = shaped_staged();
        texture_image(&mut r, 21, 80, (32, 8));
        use_surfaces(&mut r, 1, 0x100, &[(BLOCK, 0, false)]);
        complete_staged(&r);
        source(&mut r);
        let caches = Arc::clone(&r.dec.surface_caches);
        let (reached, free, ()) = lock_while_read(&caches, ram_at(&r, 1, 2), || {
            blits_with(
                &mut r,
                0x101,
                true,
                &[write_op(21, (32, 8)), sync_op(21, false)],
            );
        });
        complete_staged(&r);
        assert_eq!(
            (reached, free),
            (true, true),
            "(the synchronize's refill read the pages, the lock was free meanwhile)"
        );
        let counts = r.dec.caches().counts();
        assert_eq!((counts.synchronized, counts.buffer_refills), (1, 1));
    }
}
