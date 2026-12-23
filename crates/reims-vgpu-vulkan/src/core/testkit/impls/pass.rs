//! Fake: the render passes the Vulkan platform makes no encoder of ([`the_platform_refuses`]),
//! whose `renderCommandEncoderWithDescriptor:` the fake answers nil, as the rt platform answers it
//! (`rt_platform/descriptor.rs`'s `rt_pass`, then metal2vulkan-runtime's pass and its attachments'
//! views). A texture the fake made with no texture model is no attachment here.
//!
//! - **Metal's values** (`rt_pass`): a load or store action, a depth or stencil resolve filter or
//!   a visibility result type no Metal enumeration has.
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

use super::super::objects::{Fk, Model, kind};
use super::super::platform::FakePlatform;
use crate::core::platform::Handle as _;
use crate::core::platform::values::{AttachmentDesc, RenderPassDesc};

/// `MTLTextureUsageRenderTarget`.
const RENDER_TARGET: u64 = 4;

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

/// What `h` is, where it is a texture of a texture model.
fn tex(h: &Fk<kind::Texture>) -> Option<Tex> {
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

/// Which attachment point; the depth attachment's with its clear.
#[derive(Clone, Copy, PartialEq)]
enum Point {
    Color,
    Depth(f64),
    Stencil,
}

/// An attachment of a pass, whatever it clears to.
type Attached<'a, C> = Option<AttachmentDesc<'a, FakePlatform, C>>;

/// Whether the platform refuses attachment `a` at `point` of a pass of `layers` layers; its
/// texture, where it has one.
fn attachment<C>(a: &Attached<'_, C>, point: Point, layers: u64) -> (bool, Option<Tex>) {
    let Some(a) = a else {
        return (false, None);
    };
    let filters = match point {
        Point::Color => 0,
        Point::Depth(_) => 2,
        Point::Stencil => 1,
    };
    // An action or a filter no Metal enumeration has.
    if a.load_action > 2 || a.store_action > 5 || a.resolve_filter > filters {
        return (true, None);
    }
    let Some(t) = tex(a.texture) else {
        return (false, None);
    };
    let (level, slice) = (u64::from(a.level), u64::from(a.slice));
    let format = match point {
        Point::Color => depth_stencil(t.pixel_format),
        Point::Depth(_) => !has(t.pixel_format, ImageAspectFlags::DEPTH),
        Point::Stencil => !has(t.pixel_format, ImageAspectFlags::STENCIL),
    };
    let usage = t.usage != 0 && t.usage & RENDER_TARGET == 0;
    let plane = (point == Point::Color).then_some(u64::from(a.depth_plane));
    let view = no_view(&t, level, slice, plane, layers);
    let named = a.resolve.is_some();
    // MultisampleResolve and StoreAndMultisampleResolve resolve; Unknown resolves where a resolve
    // texture is named.
    let resolves = matches!(a.store_action, 2 | 3);
    let resolving = (resolves || a.store_action == 4) && named;
    let resolve = resolving && resolve_refused(a, point, &t, level, layers);
    // A depth clear outside 0 to 1, where the depth attachment clears.
    let clear =
        matches!(point, Point::Depth(to) if a.load_action == 2 && !(0.0..=1.0).contains(&to));
    let refused = format
        || usage
        || view
        || (resolves && !named)
        || resolve
        || a.store_action == 5
        || clear;
    (refused, Some(t))
}

/// Whether the runtime refuses the resolve of attachment `a` at `point`, of texture `t` at
/// `level`, into its resolve texture.
fn resolve_refused<C>(
    a: &AttachmentDesc<'_, FakePlatform, C>,
    point: Point,
    t: &Tex,
    level: u64,
    layers: u64,
) -> bool {
    if point == Point::Color && !float(t.pixel_format) {
        return true;
    }
    if point == Point::Stencil && a.resolve_filter == 1 {
        return true;
    }
    let Some(into) = &a.resolve else {
        return false;
    };
    let Some(r) = tex(into.texture) else {
        return false;
    };
    let (resolve_level, resolve_slice) = (u64::from(into.level), u64::from(into.slice));
    let renders = r.usage == 0 || r.usage & RENDER_TARGET != 0;
    let colour_2d = matches!(r.texture_type, 2 | 3 | 5 | 6) && !depth_stencil(r.pixel_format);
    t.samples == 1
        || r.samples != 1
        || r.pixel_format != t.pixel_format
        || !(renders || colour_2d)
        || no_view(&r, resolve_level, resolve_slice, None, layers)
        || extent(&r, resolve_level) != extent(t, level)
}

/// Whether the Vulkan platform makes no render encoder of `pass` (the module's docs).
pub fn the_platform_refuses(pass: &RenderPassDesc<'_, FakePlatform>) -> bool {
    if pass.visibility_result_type > 1 {
        return true;
    }
    let layers = u64::from(pass.render_target_array_length).max(1);
    let clear = pass.depth.as_ref().map_or(1.0, |a| a.clear);
    let mut attachments: Vec<_> = (pass.colors.iter())
        .map(|a| attachment(a, Point::Color, layers))
        .collect();
    attachments.push(attachment(&pass.depth, Point::Depth(clear), layers));
    attachments.push(attachment(&pass.stencil, Point::Stencil, layers));
    if attachments.iter().any(|(refused, _)| *refused) {
        return true;
    }
    if let (Some(d), Some(s)) = (&pass.depth, &pass.stencil)
        && let (Some(depth), Some(stencil)) = (tex(d.texture), tex(s.texture))
        && (depth.id != stencil.id || (d.level, d.slice) != (s.level, s.slice))
    {
        return true;
    }
    let targets: Vec<Tex> = attachments.into_iter().filter_map(|(_, t)| t).collect();
    match targets.first() {
        Some(first) => targets.iter().any(|t| t.samples != first.samples),
        None => {
            pass.render_target_width == 0
                || pass.render_target_height == 0
                || pass.default_raster_sample_count == 0
        }
    }
}
