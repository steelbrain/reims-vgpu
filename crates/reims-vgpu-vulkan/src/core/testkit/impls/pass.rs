//! Fake: the render passes the Vulkan platform makes no encoder of ([`the_platform_refuses`]),
//! whose `renderCommandEncoderWithDescriptor:` the fake answers nil, as the rt platform answers it
//! (`rt_platform/descriptor.rs`'s `rt_pass`, then metal2vulkan-runtime's pass and its attachments'
//! views). A texture the fake made with no texture model is no attachment here.
//!
//! - **Metal's values** (`rt_pass`): a load or store action, a depth or stencil resolve filter or
//!   a visibility result type no Metal enumeration has, and a level, slice, resolve level, resolve
//!   slice or resolve depth plane past 32 bits.
//! - **An attachment's texture**: one of a depth or stencil format as a colour attachment, one
//!   with no depth as the depth attachment, one with no stencil as the stencil attachment; one
//!   whose usage is set and holds no render target; a level, slice or plane past the texture's, or
//!   a view of a type the runtime renders none of (a 3D texture's plane of more than one layer, a
//!   type no attachment takes).
//! - **A resolve**: an action that resolves with no resolve texture; of an integer colour format;
//!   a stencil resolve filter of `DepthResolvedSample`; a resolve texture of one sample, of another
//!   format, of another size at its level, or of more than one sample's source; a resolve texture
//!   the runtime renders no view of; and `CustomSampleDepthStore`.
//! - **The pass**: a depth clear outside 0 to 1 where the depth attachment clears; depth and
//!   stencil attachments of different textures, levels or slices; attachments of different sample
//!   counts; and, with no attachment, no render target width, height or default raster sample
//!   count, which rt asks of such a pass.

use metal2vulkan::metal::PixelFormat;
use metal2vulkan::metal::format;
use metal2vulkan::pipeline::SampledType;
use metal2vulkan::vk::ImageAspectFlags;

use super::super::objects::{AnyHandle, Fk, Model, kind};
use super::descriptor::{AttachmentModel, PassModel};

/// `MTLTextureUsageRenderTarget`.
const RENDER_TARGET: u64 = 4;

/// Whether the Vulkan platform makes no render encoder of `pass` (the module's docs).
pub fn the_platform_refuses(pass: &Fk<kind::RenderPassDescriptor>) -> bool {
    pass.with_model(|m: &PassModel| refused(m))
}

/// What a pass's rules read of a texture.
#[derive(Clone, Copy)]
struct Tex {
    id: u64,
    texture_type: u64,
    pixel_format: u64,
    width: u64,
    height: u64,
    depth: u64,
    levels: u64,
    samples: u64,
    array_length: u64,
    usage: u64,
}

/// The texture `handle` names, where it is one of a texture model.
fn tex(handle: &Option<Option<AnyHandle>>) -> Option<Tex> {
    let Some(Some(h)) = handle else {
        return None;
    };
    let id = h.id().0;
    match &h.obj().state().model {
        Model::Texture(t) => {
            let d = &t.desc;
            Some(Tex {
                id,
                texture_type: d.texture_type,
                pixel_format: d.pixel_format,
                width: d.width,
                height: d.height,
                depth: d.depth,
                levels: d.mipmap_level_count.max(1),
                samples: d.sample_count.max(1),
                array_length: d.array_length.max(1),
                usage: d.usage,
            })
        }
        _ => None,
    }
}

fn pixel_format(raw: u64) -> Option<PixelFormat> {
    u32::try_from(raw)
        .ok()
        .and_then(|r| PixelFormat::try_from(r).ok())
}

/// Whether the format `raw` has `aspect`.
fn has(raw: u64, aspect: ImageAspectFlags) -> bool {
    pixel_format(raw)
        .and_then(format::aspects)
        .is_some_and(|a| a.contains(aspect))
}

fn depth_stencil(raw: u64) -> bool {
    pixel_format(raw).is_some_and(format::is_depth_stencil)
}

/// Whether the format `raw` samples as floats: a format with a resolve.
fn float(raw: u64) -> bool {
    let sampled = pixel_format(raw).and_then(format::sampled_type);
    matches!(sampled, Some(SampledType::Float))
}

/// The runtime's slices of `t`: a cube's six faces each, and one of a 3D texture.
fn slices(t: &Tex) -> u64 {
    match t.texture_type {
        5 | 6 => t.array_length * 6,
        7 => 1,
        _ => t.array_length,
    }
}

/// Whether the runtime renders no view of `t` at `level` and `slice` of `layers` layers, of the
/// 3D texture's `plane` where it is a colour attachment's: of a type no attachment takes or a 3D
/// one of more than one layer, or past the texture's levels, slices or planes.
fn no_view(t: &Tex, level: u64, slice: u64, plane: Option<u64>, layers: u64) -> bool {
    let plane = match (t.texture_type, plane) {
        (2 | 3 | 4 | 5 | 6 | 8, _) => None,
        (7, Some(plane)) if layers == 1 => Some(plane),
        _ => return true,
    };
    let s = slices(t);
    if level >= t.levels || slice >= s || s - slice < layers {
        return true;
    }
    plane.is_some_and(|p| p >= (t.depth >> level).max(1))
}

/// `t`'s width and height at `level`.
fn extent(t: &Tex, level: u64) -> (u64, u64) {
    let side = |v: u64| {
        v.checked_shr(u32::try_from(level).unwrap_or(u32::MAX))
            .unwrap_or(0)
            .max(1)
    };
    (side(t.width), side(t.height))
}

/// Which attachment point.
#[derive(Clone, Copy, PartialEq)]
enum Point {
    Color,
    Depth,
    Stencil,
}

/// Whether the runtime refuses attachment `a` at `point` of a pass of `layers` layers; its
/// texture, where it has one.
fn attachment(a: &AttachmentModel, point: Point, layers: u64) -> (bool, Option<Tex>) {
    let Some(t) = tex(&a.texture) else {
        return (false, None);
    };
    let level = a.level.unwrap_or(0);
    let slice = a.slice.unwrap_or(0);
    // Metal's defaults: a colour attachment's DontCare load and Store store, a depth or stencil
    // attachment's Clear load and DontCare store.
    let (load, store) = match point {
        Point::Color => (a.load_action.unwrap_or(0), a.store_action.unwrap_or(1)),
        _ => (a.load_action.unwrap_or(2), a.store_action.unwrap_or(0)),
    };
    let format = match point {
        Point::Color => depth_stencil(t.pixel_format),
        Point::Depth => !has(t.pixel_format, ImageAspectFlags::DEPTH),
        Point::Stencil => !has(t.pixel_format, ImageAspectFlags::STENCIL),
    };
    let usage = t.usage != 0 && t.usage & RENDER_TARGET == 0;
    let plane = (point == Point::Color).then(|| a.depth_plane.unwrap_or(0));
    let view = no_view(&t, level, slice, plane, layers);
    let named = matches!(a.resolve_texture, Some(Some(_)));
    // MultisampleResolve and StoreAndMultisampleResolve resolve; Unknown resolves where a resolve
    // texture is named.
    let resolves = matches!(store, 2 | 3);
    let resolving = (resolves || store == 4) && named;
    let resolve = resolving && resolve_refused(a, point, &t, level, layers);
    // A depth clear outside 0 to 1, where the depth attachment clears.
    let clear = a.clear_depth.unwrap_or(1.0);
    let clear = point == Point::Depth && load == 2 && !(0.0..=1.0).contains(&clear);
    let refused = format || usage || view || (resolves && !named) || resolve || store == 5 || clear;
    (refused, Some(t))
}

/// Whether the runtime refuses the resolve of attachment `a` at `point`, of texture `t` at
/// `level`, into its resolve texture.
fn resolve_refused(a: &AttachmentModel, point: Point, t: &Tex, level: u64, layers: u64) -> bool {
    if point == Point::Color && !float(t.pixel_format) {
        return true;
    }
    if point == Point::Stencil && a.stencil_resolve_filter.unwrap_or(0) == 1 {
        return true;
    }
    let Some(r) = tex(&a.resolve_texture) else {
        return false;
    };
    let resolve_level = a.resolve_level.unwrap_or(0);
    let resolve_slice = a.resolve_slice.unwrap_or(0);
    let renders = r.usage == 0 || r.usage & RENDER_TARGET != 0;
    let colour_2d = matches!(r.texture_type, 2 | 3 | 5 | 6) && !depth_stencil(r.pixel_format);
    t.samples == 1
        || r.samples != 1
        || r.pixel_format != t.pixel_format
        || !(renders || colour_2d)
        || no_view(&r, resolve_level, resolve_slice, None, layers)
        || extent(&r, resolve_level) != extent(t, level)
}

/// Whether `rt_pass` takes no pass of attachment `a`: an action no Metal enumeration has, or a
/// level, slice or resolve place past 32 bits.
fn metal_refuses(a: &AttachmentModel) -> bool {
    let wide = |v: Option<u64>| v.is_some_and(|v| u32::try_from(v).is_err());
    a.load_action.is_some_and(|v| v > 2)
        || a.store_action.is_some_and(|v| v > 5)
        || [
            a.level,
            a.slice,
            a.resolve_level,
            a.resolve_slice,
            a.resolve_depth_plane,
        ]
        .into_iter()
        .any(wide)
}

/// Whether the Vulkan platform makes no encoder of the pass `m` keeps (the module's docs).
fn refused(m: &PassModel) -> bool {
    let mut attachments = m.colors.values().chain([&m.depth, &m.stencil]);
    if attachments.any(metal_refuses)
        || m.depth.depth_resolve_filter.is_some_and(|v| v > 2)
        || m.stencil.stencil_resolve_filter.is_some_and(|v| v > 1)
        || m.visibility_result_type.is_some_and(|v| v > 1)
    {
        return true;
    }
    let layers = m.render_target_array_length.unwrap_or(0).max(1);
    let mut targets = Vec::new();
    for a in m.colors.values() {
        let (refused, t) = attachment(a, Point::Color, layers);
        if refused {
            return true;
        }
        targets.extend(t);
    }
    let (depth_refused, depth) = attachment(&m.depth, Point::Depth, layers);
    let (stencil_refused, stencil) = attachment(&m.stencil, Point::Stencil, layers);
    if depth_refused || stencil_refused {
        return true;
    }
    if let (Some(d), Some(s)) = (depth, stencil) {
        let place = |a: &AttachmentModel| (a.level.unwrap_or(0), a.slice.unwrap_or(0));
        if d.id != s.id || place(&m.depth) != place(&m.stencil) {
            return true;
        }
    }
    targets.extend(depth);
    targets.extend(stencil);
    match targets.first() {
        Some(first) => targets.iter().any(|t| t.samples != first.samples),
        None => {
            let width = m.render_target_width.unwrap_or(0);
            let height = m.render_target_height.unwrap_or(0);
            let samples = m.default_raster_sample_count.unwrap_or(0);
            width == 0 || height == 0 || samples == 0
        }
    }
}
