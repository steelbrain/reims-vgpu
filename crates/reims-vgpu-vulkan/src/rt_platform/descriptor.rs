//! The descriptors the rt platform reads and keeps: the texture descriptor, the render pass's and
//! the rasterization rate map's.
//!
//! - **The texture descriptor** keeps Metal's raw values as they are set ([`TextureDesc`]) and
//!   reads them back as Metal's descriptor reads them. A texture's creation is what turns them into
//!   rt's descriptor. Metal also ends the process at a `setPixelFormat:` of a format it makes no
//!   texture of. The rt platform keeps any value, so it is the texture's creation that refuses it.
//! - **A render pass** is a value ([`RenderPassDesc`]) its encoder's creation reads in place
//!   ([`RenderPassDesc::rt_pass`]). rt's pass has a field of each property but those below, and
//!   its defaults are Metal's. The render target array length is rt's: at 2 or more, rt's pass
//!   renders that many slices of each attachment and resolve texture from its own slice, loading,
//!   storing and resolving each (rt's docs). At the default raster sample count rt's pass with no
//!   attachment renders, refused at 0, Metal's default, as Metal refuses it (rt's docs). rt's
//!   command buffer keeps the visibility result buffer until it retires, and rt's pass writes the
//!   result of each `Boolean` or `Counting` mode its encoder sets at the mode's offset, every
//!   other byte staying as it was, in a pass of `Accumulate` as in one of `Reset`
//!   (`super::render`). An action, resolve filter or visibility result type Metal has none of is
//!   Metal's refusal, as Metal asserts at the encoder's creation; rt refuses an attachment with
//!   fewer slices from its own than the array length, and an array length past the device's
//!   layers.
//!   - **A colour attachment's depth plane** is rt's colour attachment's: rt's pass renders into
//!     that depth plane of a 3D texture's level, the level's other planes keeping their texels, and
//!     reads it of no other texture type, as Metal with its validation layer off ignores it there
//!     (rt's docs). rt refuses a plane past the level's depth. A depth or stencil attachment's
//!     plane goes to no rt attachment: rt's depth and stencil attachments take no plane, and a 3D
//!     texture as one is rt's gap.
//!   - **Read nowhere, changing nothing rt renders**: store action options (rt builds none).
//!   - **Unbuilt** ([`Unbuilt::RenderPass`]), counted, the pass rendering without them: sample
//!     positions. rt's pass renders its samples at Vulkan's standard locations, which are Metal's
//!     default positions of 1, 2 and 4 samples ([`METAL_DEFAULT_SAMPLE_POSITIONS`]), so positions
//!     equal to Metal's defaults of their count render as Metal's do and count nothing; ones that
//!     differ, and any of another count, whose defaults are not measured, are counted, the
//!     process's first line of the piece naming their count and each position
//!     ([`SamplePositions`]). No rasterization rate map is ever made to give a pass.
//! - **The rate map descriptor** is unbuilt ([`Unbuilt::RateMap`]): rt has no rate maps.

use crate::core::platform::Platform;
use crate::core::platform::command::PassMoved;
use crate::core::platform::descriptor::TextureDescriptor;
use crate::core::platform::rate_map::RateMapDescriptor;
use crate::core::platform::types::MtlSamplePosition;
use crate::core::platform::values::{AttachmentDesc, RenderPassDesc, TextureDesc};
use crate::core::raise::{OnFault, RaiseResult};
use metal2vulkan_runtime as rt;

use super::diag::{InBuffer, Point, Target};
use super::tiled::Tiled;
use super::unbuilt::{Unbuilt, refuse, refuse_with};
use super::{RtObj, RtPlatform, RtTexture};

/// `MTLTextureDescriptor`: its values.
pub struct TextureFields(TextureDesc);

impl TextureFields {
    /// A descriptor of `desc`'s values.
    pub fn new(desc: TextureDesc) -> TextureFields {
        TextureFields(desc)
    }

    /// The values.
    pub fn desc(&self) -> TextureDesc {
        self.0
    }
}

/// Apple's private texture usage 0x8, which Metal's texture drops.
const USAGE_0X8: u32 = 0x8;

/// rt's descriptor of a texture descriptor's values `d`: each raw value as rt's type of it, the
/// storage mode of bits 4 to 7 of the resource options (Shared where none were given), and each
/// channel from itself without a swizzle. A usage of 0x8 alone is `ShaderRead`: Metal makes a texture
/// of 0x8 alone as one of `ShaderRead` alone in every respect it shows, its heap size included,
/// and not as one of `Unknown` usage, which rt takes as every usage (measured on the M3 Max); the
/// texture answers the guest a usage of 0 all the same. The private values
/// (`resourceIndex` and `rotation`) have no field in rt's descriptor and are not sent.
///
/// Err: the first value rt's descriptor has no value of, named.
pub fn rt_texture_descriptor(d: &TextureDesc) -> Result<rt::TextureDescriptor, String> {
    let word = |what: &str, raw: u64| u32::try_from(raw).map_err(|_| format!("{what} {raw}"));
    let texture_type = word("texture type", d.texture_type)?;
    let texture_type = rt::TextureType::try_from(texture_type)
        .map_err(|_| format!("texture type {texture_type}"))?;
    let pixel_format = word("pixel format", d.pixel_format)?;
    let pixel_format = rt::PixelFormat::try_from(pixel_format)
        .map_err(|_| format!("pixel format {pixel_format}"))?;
    let (width, height) = (word("width", d.width)?, word("height", d.height)?);
    let mut out = rt::TextureDescriptor::new(texture_type, pixel_format, width, height);
    out.depth = word("depth", d.depth)?;
    out.mipmap_level_count = word("mipmap level count", d.mipmap_level_count)?;
    out.sample_count = word("sample count", d.sample_count)?;
    out.array_length = word("array length", d.array_length)?;
    let usage = match word("texture usage", d.usage)? {
        USAGE_0X8 => rt::TextureUsage::SHADER_READ.as_raw(),
        usage => usage,
    };
    out.usage =
        rt::TextureUsage::try_from(usage).map_err(|_| format!("texture usage {usage:#x}"))?;
    out.storage_mode = match (d.resource_options.unwrap_or(0) >> 4) & 0xf {
        0 => rt::StorageMode::Shared,
        1 => rt::StorageMode::Managed,
        2 => rt::StorageMode::Private,
        3 => rt::StorageMode::Memoryless,
        mode => return Err(format!("storage mode {mode}")),
    };
    if let Some(s) = d.swizzle {
        out.swizzle = crate::gpu::runtime_swizzle(s).ok_or_else(|| {
            let channels = [s.red, s.green, s.blue, s.alpha];
            format!("texture swizzle {channels:?}")
        })?;
    }
    Ok(out)
}

/// rt's storage mode `mode` as Metal numbers it (`MTLStorageMode`), the resource options' bits 4
/// to 7 that [`rt_texture_descriptor`] reads it from.
pub fn storage_number(mode: rt::StorageMode) -> u32 {
    match mode {
        rt::StorageMode::Shared => 0,
        rt::StorageMode::Managed => 1,
        rt::StorageMode::Private => 2,
        rt::StorageMode::Memoryless => 3,
    }
}

impl<P: Platform> TextureDescriptor<P> for RtObj<TextureFields> {
    /// Bits 4 to 7 of the resource options, as Metal's descriptor reads them: 0 where none were given.
    fn storage_mode(&self) -> u64 {
        (self.0.desc().resource_options.unwrap_or(0) >> 4) & 0xf
    }
    fn pixel_format(&self) -> u64 {
        self.0.desc().pixel_format
    }
    fn texture_type(&self) -> u64 {
        self.0.desc().texture_type
    }
}

/// rt's load and store actions of attachment `a`, which `what` names; `Err` names one Metal has
/// none of. `what` is written only into an `Err`.
fn actions<C>(
    a: &AttachmentDesc<'_, RtPlatform, C>,
    what: &dyn std::fmt::Display,
) -> Result<(rt::LoadAction, rt::StoreAction), String> {
    let load = match a.load_action {
        0 => rt::LoadAction::DontCare,
        1 => rt::LoadAction::Load,
        2 => rt::LoadAction::Clear,
        raw => return Err(format!("{what}'s load action {raw}")),
    };
    let store = match a.store_action {
        0 => rt::StoreAction::DontCare,
        1 => rt::StoreAction::Store,
        2 => rt::StoreAction::MultisampleResolve,
        3 => rt::StoreAction::StoreAndMultisampleResolve,
        4 => rt::StoreAction::Unknown,
        5 => rt::StoreAction::CustomSampleDepthStore,
        raw => return Err(format!("{what}'s store action {raw}")),
    };
    Ok((load, store))
}

/// Attachment `a`'s resolve texture, level, slice and depth plane, as rt's attachments take them.
fn resolve<C>(a: &AttachmentDesc<'_, RtPlatform, C>) -> (Option<rt::Texture>, u32, u32, u32) {
    a.resolve.as_ref().map_or((None, 0, 0, 0), |r| {
        (
            Some(r.texture.rt().clone()),
            r.level,
            r.slice,
            r.depth_plane,
        )
    })
}

/// An attachment of a pass, whatever it clears to.
struct Attached<'a> {
    point: Point,
    texture: &'a RtObj<RtTexture>,
    /// Its level and slice.
    at: [u32; 2],
    /// Its store action, Metal's raw value.
    store_action: u32,
    /// Its resolve texture, with the level and slice resolved into.
    resolve: Option<(&'a RtObj<RtTexture>, [u32; 2])>,
}

impl<'a> Attached<'a> {
    fn of<C>(point: Point, a: &AttachmentDesc<'a, RtPlatform, C>) -> Attached<'a> {
        Attached {
            point,
            texture: a.texture,
            at: [a.level, a.slice],
            store_action: a.store_action,
            resolve: (a.resolve.as_ref()).map(|r| (r.texture, [r.level, r.slice])),
        }
    }
}

impl RenderPassDesc<'_, RtPlatform> {
    /// The pass's attachments: the colours in index order, then depth, then stencil.
    fn attached(&self) -> impl Iterator<Item = Attached<'_>> {
        let colors = (self.colors.iter().enumerate())
            .filter_map(|(i, a)| Some(Attached::of(Point::Color(i), a.as_ref()?)));
        let depth = self.depth.iter().map(|a| Attached::of(Point::Depth, a));
        let stencil = (self.stencil.iter()).map(|a| Attached::of(Point::Stencil, a));
        colors.chain(depth).chain(stencil)
    }

    /// rt's descriptor of the pass (the module's docs). `Err` names the first value Metal takes no
    /// pass of: an action, resolve filter or visibility result type Metal has none of.
    pub fn rt_pass(&self) -> Result<rt::RenderPassDescriptor, String> {
        let mut out = rt::RenderPassDescriptor::default();
        for (index, (out, a)) in out
            .color_attachments
            .iter_mut()
            .zip(&self.colors)
            .enumerate()
        {
            let Some(a) = a else { continue };
            let (load_action, store_action) =
                actions(a, &format_args!("colour attachment {index}"))?;
            let (resolve_texture, resolve_level, resolve_slice, resolve_depth_plane) = resolve(a);
            let c = a.clear;
            *out = rt::RenderPassColorAttachmentDescriptor {
                texture: Some(a.texture.rt().clone()),
                level: a.level,
                slice: a.slice,
                depth_plane: a.depth_plane,
                load_action,
                store_action,
                clear_color: rt::ClearColor::new(c.red, c.green, c.blue, c.alpha),
                resolve_texture,
                resolve_level,
                resolve_slice,
                resolve_depth_plane,
            };
        }
        if let Some(a) = &self.depth {
            let what = "the depth attachment";
            let (load_action, store_action) = actions(a, &what)?;
            let (resolve_texture, resolve_level, resolve_slice, resolve_depth_plane) = resolve(a);
            out.depth_attachment = rt::RenderPassDepthAttachmentDescriptor {
                texture: Some(a.texture.rt().clone()),
                level: a.level,
                slice: a.slice,
                load_action,
                store_action,
                clear_depth: a.clear,
                resolve_texture,
                resolve_level,
                resolve_slice,
                resolve_depth_plane,
                depth_resolve_filter: match a.resolve_filter {
                    0 => rt::MultisampleDepthResolveFilter::Sample0,
                    1 => rt::MultisampleDepthResolveFilter::Min,
                    2 => rt::MultisampleDepthResolveFilter::Max,
                    raw => return Err(format!("{what}'s depth resolve filter {raw}")),
                },
            };
        }
        if let Some(a) = &self.stencil {
            let what = "the stencil attachment";
            let (load_action, store_action) = actions(a, &what)?;
            let (resolve_texture, resolve_level, resolve_slice, resolve_depth_plane) = resolve(a);
            out.stencil_attachment = rt::RenderPassStencilAttachmentDescriptor {
                texture: Some(a.texture.rt().clone()),
                level: a.level,
                slice: a.slice,
                load_action,
                store_action,
                clear_stencil: a.clear,
                resolve_texture,
                resolve_level,
                resolve_slice,
                resolve_depth_plane,
                stencil_resolve_filter: match a.resolve_filter {
                    0 => rt::MultisampleStencilResolveFilter::Sample0,
                    1 => rt::MultisampleStencilResolveFilter::DepthResolvedSample,
                    raw => return Err(format!("{what}'s stencil resolve filter {raw}")),
                },
            };
        }
        out.render_target_width = self.render_target_width;
        out.render_target_height = self.render_target_height;
        out.render_target_array_length = self.render_target_array_length;
        out.default_raster_sample_count = self.default_raster_sample_count;
        out.visibility_result_buffer = self.visibility_result_buffer.map(|b| b.rt().clone());
        out.visibility_result_type = match self.visibility_result_type {
            0 => rt::VisibilityResultType::Reset,
            1 => rt::VisibilityResultType::Accumulate,
            raw => return Err(format!("the visibility result type {raw}")),
        };
        Ok(out)
    }

    /// Counts the pass's sample positions ([`Unbuilt::RenderPass`]) where they differ from Metal's
    /// default positions of their count ([`metal_default_sample_positions`]), and at a count whose
    /// defaults are not measured: rt's pass keeps none, and renders its samples at Vulkan's
    /// standard locations, which rt requires of the device: Metal's default positions of 1, 2 and
    /// 4 samples. The process's first line of the piece names their count and each position
    /// ([`SamplePositions`]).
    pub fn count_sample_positions(&self) {
        let positions = &self.sample_positions[..];
        if !positions.is_empty() && !metal_default_sample_positions(positions) {
            let set = SamplePositions(positions);
            refuse_with(Unbuilt::RenderPass, "setSamplePositions:count:", &set);
        }
    }

    /// The pass's targets, each attachment of a texture: for what a command buffer notes of them
    /// and the first line of rt's refusals of a draw into the pass of a state of other formats
    /// (`super::render`).
    pub fn targets(&self) -> Vec<Target> {
        let one = |a: Attached<'_>| {
            let d = a.texture.rt().descriptor();
            Target {
                point: a.point,
                format: d.pixel_format,
                samples: d.sample_count,
                size: [d.width, d.height],
                level: a.at[0],
                // `MultisampleResolve` and `StoreAndMultisampleResolve`, and `Unknown`, which rt
                // resolves where a resolve texture is set.
                resolves: matches!(a.store_action, 2..=4) && a.resolve.is_some(),
                name: a.texture.named().name(),
                made: std::sync::Arc::clone(a.texture.made()),
            }
        };
        self.attached().map(one).collect()
    }

    /// The tiled textures the pass's attachments render, each attachment's (`super::tiled`).
    pub fn tiled(&self) -> Vec<std::sync::Arc<Tiled>> {
        (self.attached().filter_map(|a| a.texture.tiled().cloned())).collect()
    }

    /// Notes in `used` the copies the pass's attachments, their resolves and its visibility
    /// result buffer lie over ([`super::copied::Used`]), each in a use that can write it.
    pub fn note_copies(&self, used: &super::copied::Used) {
        if !super::copied::any() {
            return;
        }
        for a in self.attached() {
            for texture in [Some(a.texture), a.resolve.map(|r| r.0)]
                .into_iter()
                .flatten()
            {
                used.texture(texture, true);
            }
        }
        if let Some(buffer) = self.visibility_result_buffer {
            used.buffer(buffer);
        }
    }

    /// The object a recording names the pass by, `None` in a process that records none: its make,
    /// then a set of each part the pass gives, as Metal's descriptor takes them. The encoder's
    /// creation names it, and its release follows ([`RecordedPassDescriptor`]).
    pub fn recorded(&self) -> Option<RtObj<RecordedPassDescriptor>> {
        use crate::recorder::{rec_call, rec_done};
        if !crate::recorder::on() {
            return None;
        }
        let call = rec_call!("MTLRenderPassDescriptor.renderPassDescriptor", &());
        let pass = RtObj::new(RecordedPassDescriptor);
        rec_done!(call, pass);
        rec_done!(rec_call!("m2v.setPass", &pass, self), ());
        for (index, a) in (0u64..).zip(&self.colors) {
            if let Some(a) = a {
                rec_done!(rec_call!("m2v.setColorAttachment", &pass, index, a), ());
            }
        }
        if !self.sample_positions.is_empty() {
            let positions = &self.sample_positions[..];
            let call = rec_call!("setSamplePositions:count:", &pass, positions);
            rec_done!(call, ());
        }
        if let Some(a) = &self.depth {
            rec_done!(rec_call!("m2v.setDepthAttachment", &pass, a), ());
        }
        if let Some(a) = &self.stencil {
            rec_done!(rec_call!("m2v.setStencilAttachment", &pass, a), ());
        }
        Some(pass)
    }
}

/// What a cut of a pass of `targets` has the GPU move: each sample of an attachment's level, a
/// stencil attachment's in the depth attachment's texture as that one's; and what a resolve reads,
/// with the texels it writes. Worked out where a cut is due, not as each pass begins.
pub(super) fn moved(targets: &[Target]) -> PassMoved {
    let mut moved = PassMoved::default();
    for (at, t) in targets.iter().enumerate() {
        let side = |texels: u32| u64::from(texels.checked_shr(t.level).unwrap_or(0).max(1));
        let [width, height] = t.size.map(side);
        let texels = width * height * texel_bytes(t.format);
        let bytes = texels * u64::from(t.samples.max(1));
        let depth = at.checked_sub(1).map(|before| &targets[before]);
        let in_depth = t.point == Point::Stencil
            && depth.is_some_and(|d| {
                d.point == Point::Depth && std::sync::Arc::ptr_eq(&d.made, &t.made)
            });
        if !in_depth {
            moved.attachments += bytes;
        }
        if t.resolves {
            moved.resolves += bytes + texels;
        }
    }
    moved
}

/// The bytes of a texel of `format`, one a pass renders, by its `MTLPixelFormat`: 8 from
/// `RG32Uint` to `RGBA16Float` and of `Depth32Float_Stencil8`, 16 from `RGBA32Uint` on, else 4,
/// as the narrower ones' cost is no less.
fn texel_bytes(format: rt::PixelFormat) -> u64 {
    match format.as_raw() {
        103..=115 | 260 => 8,
        123..=125 => 16,
        _ => 4,
    }
}

/// `MTLRenderPassDescriptor` in a recording ([`RenderPassDesc::recorded`]): the platform keeps no
/// object of a pass, and a recording's calls name theirs by one.
pub struct RecordedPassDescriptor;

/// Metal's default sample positions of 1, 2 and 4 samples, as `getDefaultSamplePositions:count:`
/// answers them (measured on the M3 Max, macOS 27: `guest/bundle/tools/samplepos_probe.m`, which
/// compares the device's answers with these): Vulkan's standard locations of those counts, at
/// which rt's pass renders. No other count's defaults are measured.
const METAL_DEFAULT_SAMPLE_POSITIONS: [&[MtlSamplePosition]; 3] = [
    &[MtlSamplePosition { x: 0.5, y: 0.5 }],
    &[
        MtlSamplePosition { x: 0.75, y: 0.75 },
        MtlSamplePosition { x: 0.25, y: 0.25 },
    ],
    &[
        MtlSamplePosition { x: 0.375, y: 0.125 },
        MtlSamplePosition { x: 0.875, y: 0.375 },
        MtlSamplePosition { x: 0.125, y: 0.625 },
        MtlSamplePosition { x: 0.625, y: 0.875 },
    ],
];

/// Whether `positions` are Metal's default positions of their count, each `f32` equal
/// ([`METAL_DEFAULT_SAMPLE_POSITIONS`]): never at a count whose defaults are not measured.
fn metal_default_sample_positions(positions: &[MtlSamplePosition]) -> bool {
    METAL_DEFAULT_SAMPLE_POSITIONS.contains(&positions)
}

/// A set of sample positions as the line of a refusal names them: their count, then each
/// `(x, y)`, each coordinate in the shortest form that reads back as its `f32`, so two sets that
/// differ print differently.
struct SamplePositions<'a>(&'a [MtlSamplePosition]);

impl std::fmt::Display for SamplePositions<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "sample positions, count {}:", self.0.len())?;
        for p in self.0 {
            write!(f, " ({:?}, {:?})", p.x, p.y)?;
        }
        Ok(())
    }
}

/// `MTLRasterizationRateMapDescriptor`, unbuilt ([`Unbuilt::RateMap`]): no layer exists to set
/// on it, and it reads as one with none.
pub struct RateMapFields;

impl<P: Platform> RateMapDescriptor<P> for RtObj<RateMapFields> {
    fn set_layer(
        &self,
        on: OnFault,
        layer: &P::RateMapLayerDescriptor,
        layer_index: u64,
    ) -> RaiseResult<()> {
        let _ = (on, layer, layer_index);
        refuse(Unbuilt::RateMap, "setLayer:atIndex:");
        Ok(())
    }
    fn layer_count(&self) -> u64 {
        refuse(Unbuilt::RateMap, "layerCount");
        0
    }
    fn layer(
        &self,
        on: OnFault,
        layer_index: u64,
    ) -> RaiseResult<Option<P::RateMapLayerDescriptor>> {
        let _ = (on, layer_index);
        refuse(Unbuilt::RateMap, "layers");
        Ok(None)
    }
}

/// What a render pass asked of rt, for the process's first line of each kind of rt's refusals
/// of it (`super::unbuilt::refusal_detail`, at `renderCommandEncoderWithDescriptor:`), as
/// structure alone: each attachment, the depth and stencil attachments' store
/// actions, and the render target's width and height ([`RenderPassDesc::detail`]).
pub struct PassDetail {
    /// The attachments, colours in index order, then depth, then stencil.
    attachments: Vec<PassAttachment>,
    /// The depth and stencil attachments' store actions, whether or not each names a texture.
    stores: (rt::StoreAction, rt::StoreAction),
    /// `renderTargetWidth` and `renderTargetHeight`.
    size: [u32; 2],
}

/// An attachment of a [`PassDetail`].
struct PassAttachment {
    /// Which attachment it is.
    point: Point,
    /// Its texture.
    texture: AttachedTexture,
    /// The level and slice rendered.
    at: [u32; 2],
    /// Its load and store actions.
    actions: (rt::LoadAction, rt::StoreAction),
    /// Its resolve texture, with the level and slice resolved into, where it names one.
    resolve: Option<(AttachedTexture, [u32; 2])>,
    /// A depth attachment's clear depth.
    clear_depth: Option<f64>,
}

/// A texture an attachment names: its pixel format, type, sample count, size, usage and storage
/// mode, and how it was made (`super::diag::Made::made_as`: `drawable` for a window
/// swapchain's), with a texture over a buffer's bytes per row, offset in the buffer and the
/// buffer's length, as its make gave them (`super::diag::Made::in_buffer`).
struct AttachedTexture {
    /// Its pixel format.
    format: rt::PixelFormat,
    /// Its texture type.
    texture_type: rt::TextureType,
    /// Its sample count.
    samples: u32,
    /// Its width, height and depth.
    size: [u32; 3],
    /// Its usage, Metal's bits.
    usage: u32,
    /// Its storage mode.
    storage: rt::StorageMode,
    /// How it was made.
    made_as: &'static str,
    /// Where it lies in the buffer it was made over, where it was made over one.
    in_buffer: Option<InBuffer>,
}

impl AttachedTexture {
    /// The texture `t`, of rt's descriptor of it.
    fn of(t: &RtTexture) -> AttachedTexture {
        let d = t.rt().descriptor();
        AttachedTexture {
            format: d.pixel_format,
            texture_type: d.texture_type,
            samples: d.sample_count,
            size: [d.width, d.height, d.depth],
            usage: d.usage.as_raw(),
            storage: d.storage_mode,
            made_as: t.made().made_as(),
            in_buffer: t.made().in_buffer(),
        }
    }
}

impl RenderPassDesc<'_, RtPlatform> {
    /// The detail of rt's pass `pass`, which [`RenderPassDesc::rt_pass`] made of this one, for the
    /// process's first line of each kind of rt's refusals of it ([`PassDetail`]).
    pub fn detail(&self, pass: &rt::RenderPassDescriptor) -> PassDetail {
        let (d, s) = (&pass.depth_attachment, &pass.stencil_attachment);
        let one = |a: Attached<'_>| PassAttachment {
            actions: match a.point {
                Point::Color(i) => {
                    let c = &pass.color_attachments[i];
                    (c.load_action, c.store_action)
                }
                Point::Depth => (d.load_action, d.store_action),
                Point::Stencil => (s.load_action, s.store_action),
            },
            clear_depth: matches!(a.point, Point::Depth).then_some(d.clear_depth),
            point: a.point,
            texture: AttachedTexture::of(a.texture),
            at: a.at,
            resolve: a.resolve.map(|(t, at)| (AttachedTexture::of(t), at)),
        };
        PassDetail {
            attachments: self.attached().map(one).collect(),
            stores: (d.store_action, s.store_action),
            size: [pass.render_target_width, pass.render_target_height],
        }
    }
}

impl std::fmt::Display for AttachedTexture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let [width, height, depth] = self.size;
        write!(
            f,
            "{:?} {:?} {width}x{height}x{depth}, {} samples, usage {:#x}, storage {:?}, {}",
            self.format, self.texture_type, self.samples, self.usage, self.storage, self.made_as
        )?;
        if let Some(in_buffer) = self.in_buffer {
            write!(f, " ({in_buffer})")?;
        }
        Ok(())
    }
}

impl std::fmt::Display for PassAttachment {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.point {
            Point::Color(index) => write!(f, "colour {index}")?,
            Point::Depth => f.write_str("depth")?,
            Point::Stencil => f.write_str("stencil")?,
        }
        let ([level, slice], (load, store)) = (self.at, self.actions);
        write!(
            f,
            " {} at level {level} slice {slice}, load {load:?}, store {store:?}",
            self.texture
        )?;
        if let Some((texture, [level, slice])) = &self.resolve {
            write!(f, ", resolve into {texture} at level {level} slice {slice}")?;
        }
        if let Some(depth) = self.clear_depth {
            write!(f, ", clear depth {depth}")?;
        }
        Ok(())
    }
}

impl std::fmt::Display for PassDetail {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let ([width, height], (depth, stencil)) = (self.size, self.stores);
        write!(
            f,
            "a pass of {} attachments, render target {width}x{height}, depth store {depth:?}, \
             stencil store {stencil:?}",
            self.attachments.len()
        )?;
        for a in &self.attachments {
            write!(f, "; {a}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::answer::counted;

    /// A refused pass's detail names each attachment's format, type, size, sample count, usage,
    /// storage mode, how its texture was made, level, slice, load and store actions, its resolve
    /// texture so too and a depth attachment's clear depth; the depth and stencil store actions;
    /// and the render target's size.
    #[test]
    fn a_refused_pass_s_detail_names_each_attachment() {
        use rt::{LoadAction, PixelFormat, StoreAction, TextureType};
        let texture = |format, texture_type, samples| AttachedTexture {
            format,
            texture_type,
            samples,
            size: [64, 32, 1],
            usage: 0x4,
            storage: rt::StorageMode::Private,
            made_as: "ordinary",
            in_buffer: None,
        };
        let colour = PassAttachment {
            point: Point::Color(0),
            texture: texture(PixelFormat::BGRA8Unorm, TextureType::Type2DMultisample, 4),
            at: [0, 0],
            actions: (LoadAction::Clear, StoreAction::MultisampleResolve),
            resolve: Some((
                AttachedTexture {
                    usage: 0x5,
                    made_as: "drawable",
                    ..texture(PixelFormat::BGRA8Unorm, TextureType::Type2D, 1)
                },
                [1, 0],
            )),
            clear_depth: None,
        };
        let depth = PassAttachment {
            point: Point::Depth,
            texture: texture(PixelFormat::Depth32Float, TextureType::Type2D, 1),
            at: [0, 2],
            actions: (LoadAction::Clear, StoreAction::DontCare),
            resolve: None,
            clear_depth: Some(1.5),
        };
        let what = PassDetail {
            attachments: vec![colour, depth],
            stores: (StoreAction::DontCare, StoreAction::DontCare),
            size: [0, 0],
        };
        assert_eq!(
            what.to_string(),
            "a pass of 2 attachments, render target 0x0, depth store DontCare, stencil store \
             DontCare; colour 0 BGRA8Unorm Type2DMultisample 64x32x1, 4 samples, usage 0x4, \
             storage Private, ordinary at level 0 slice 0, load Clear, store MultisampleResolve, \
             resolve into BGRA8Unorm Type2D 64x32x1, 1 samples, usage 0x5, storage Private, \
             drawable at level 1 slice 0; depth Depth32Float Type2D 64x32x1, 1 samples, usage \
             0x4, storage Private, ordinary at level 0 slice 2, load Clear, store DontCare, clear \
             depth 1.5"
        );
        let none = PassDetail {
            attachments: Vec::new(),
            stores: (StoreAction::Store, StoreAction::MultisampleResolve),
            size: [16, 16],
        };
        assert_eq!(
            none.to_string(),
            "a pass of 0 attachments, render target 16x16, depth store Store, stencil store \
             MultisampleResolve"
        );
    }

    /// A refused pass's detail names where a texture over a buffer lies in it, as its make gave
    /// it: its bytes per row, its offset in the buffer and the buffer's length, after how it was
    /// made, a resolve texture's so too.
    #[test]
    fn a_refused_pass_s_detail_names_where_an_over_buffer_texture_lies() {
        use rt::{LoadAction, PixelFormat, StoreAction, TextureType};
        let colour = PassAttachment {
            point: Point::Color(0),
            texture: AttachedTexture {
                format: PixelFormat::BGRA8Unorm,
                texture_type: TextureType::Type2DMultisample,
                samples: 4,
                size: [640, 480, 1],
                usage: 0x4,
                storage: rt::StorageMode::Private,
                made_as: "ordinary",
                in_buffer: None,
            },
            at: [0, 0],
            actions: (LoadAction::Clear, StoreAction::MultisampleResolve),
            resolve: Some((
                AttachedTexture {
                    format: PixelFormat::BGRA8Unorm,
                    texture_type: TextureType::Type2D,
                    samples: 1,
                    size: [640, 480, 1],
                    usage: 0x5,
                    storage: rt::StorageMode::Managed,
                    made_as: "over-buffer",
                    in_buffer: Some(InBuffer {
                        bytes_per_row: 2560,
                        offset: 256,
                        buffer_length: 1_229_056,
                    }),
                },
                [0, 0],
            )),
            clear_depth: None,
        };
        let what = PassDetail {
            attachments: vec![colour],
            stores: (StoreAction::DontCare, StoreAction::DontCare),
            size: [640, 480],
        };
        assert_eq!(
            what.to_string(),
            "a pass of 1 attachments, render target 640x480, depth store DontCare, stencil store \
             DontCare; colour 0 BGRA8Unorm Type2DMultisample 640x480x1, 4 samples, usage 0x4, \
             storage Private, ordinary at level 0 slice 0, load Clear, store \
             MultisampleResolve, resolve into BGRA8Unorm Type2D 640x480x1, 1 samples, usage 0x5, \
             storage Managed, over-buffer (bytes per row 2560, offset 256, buffer length 1229056) \
             at level 0 slice 0"
        );
    }

    /// On the GPU the test holds: a texture made over a buffer
    /// (`newTextureWithDescriptor:offset:bytesPerRow:`) names, as an attachment of a refused pass,
    /// its bytes per row, its offset in the buffer and the buffer's length as its make gave them;
    /// a texture of its own names none.
    #[test]
    fn an_over_buffer_texture_names_where_it_lies_on_vulkan() {
        use crate::core::platform::device::GpuDevice as _;
        use crate::core::platform::resource::Buffer as _;
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let on = OnFault::Return;
        let buffer = device.new_buffer_of_length(on, 12288, 0);
        let buffer = buffer.expect("never a raise").expect("a buffer");
        let descriptor = platform.texture_descriptor(&TextureDesc {
            pixel_format: 80,
            width: 64,
            height: 4,
            usage: 0x1,
            ..TextureDesc::default()
        });
        let texture = buffer.new_texture(on, &descriptor, 4096, 256);
        let texture = texture
            .expect("never a raise")
            .expect("a texture over the buffer");
        let named = AttachedTexture::of(&texture).to_string();
        assert!(
            named.ends_with(", over-buffer (bytes per row 256, offset 4096, buffer length 12288)"),
            "{named}"
        );
        let own = device.new_texture(on, &descriptor);
        let own = own.expect("never a raise").expect("a texture");
        let named = AttachedTexture::of(&own).to_string();
        assert!(named.ends_with(", ordinary"), "{named}");
    }

    /// rt's descriptor takes each value as rt's type of it, the storage mode from the resource
    /// options, and names the first value it has no type of.
    #[test]
    fn rt_s_descriptor_takes_each_raw_value() {
        let d = rt_texture_descriptor(&TextureDesc::default()).unwrap();
        assert_eq!(d.texture_type, rt::TextureType::Type2D);
        assert_eq!(d.pixel_format, rt::PixelFormat::RGBA8Unorm);
        assert_eq!((d.width, d.height, d.depth), (1, 1, 1));
        assert_eq!(d.usage, rt::TextureUsage::SHADER_READ);
        assert_eq!(d.storage_mode, rt::StorageMode::Shared);
        let private = TextureDesc {
            pixel_format: 80,
            width: 64,
            height: 32,
            resource_options: Some(0x20),
            ..TextureDesc::default()
        };
        let d = rt_texture_descriptor(&private).unwrap();
        assert_eq!(d.pixel_format, rt::PixelFormat::BGRA8Unorm);
        assert_eq!(d.storage_mode, rt::StorageMode::Private);
        let wide = TextureDesc {
            width: 1 << 32,
            ..TextureDesc::default()
        };
        assert_eq!(
            rt_texture_descriptor(&wide),
            Err(format!("width {}", 1u64 << 32))
        );
        let typed = TextureDesc {
            texture_type: 99,
            ..TextureDesc::default()
        };
        assert_eq!(
            rt_texture_descriptor(&typed),
            Err("texture type 99".to_owned())
        );
        let stored = TextureDesc {
            resource_options: Some(0x70),
            ..TextureDesc::default()
        };
        assert_eq!(
            rt_texture_descriptor(&stored),
            Err("storage mode 7".to_owned())
        );
    }

    /// On the GPU the test holds: a pass of nothing given is rt's of Metal's defaults, and each
    /// value a pass gives reaches rt's descriptor, the resolves' among them, in its own attachment
    /// alone; an action, resolve filter or visibility result type Metal has none of is named.
    #[test]
    fn a_pass_reaches_rt_as_it_was_given_on_vulkan() {
        use crate::core::platform::device::GpuDevice as _;
        use crate::core::platform::types::ClearColor;
        use crate::core::platform::values::ResolveDesc;
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let on = OnFault::Return;
        let texture = || {
            let desc = platform.texture_descriptor(&TextureDesc::default());
            let made = device.new_texture(on, &desc);
            made.expect("never a raise").expect("a texture")
        };
        let (target, into) = (texture(), texture());
        let is = |held: &Option<rt::Texture>, t: &RtObj<RtTexture>| {
            let held = held.as_ref().expect("a texture");
            assert_eq!(held.gpu_resource_id(), t.rt().gpu_resource_id());
        };
        type Pass<'a> = RenderPassDesc<'a, RtPlatform>;

        let d = Pass::default().rt_pass().expect("rt's descriptor");
        let black = rt::ClearColor::new(0.0, 0.0, 0.0, 1.0);
        for c in &d.color_attachments {
            assert!(c.texture.is_none() && c.resolve_texture.is_none());
            let actions = (c.load_action, c.store_action);
            assert_eq!(actions, (rt::LoadAction::DontCare, rt::StoreAction::Store));
            assert_eq!(c.clear_color, black);
        }
        assert!(d.depth_attachment.texture.is_none());
        assert_eq!(d.depth_attachment.load_action, rt::LoadAction::Clear);
        assert_eq!(d.depth_attachment.clear_depth, 1.0);
        assert!(d.stencil_attachment.texture.is_none());
        assert_eq!(d.stencil_attachment.store_action, rt::StoreAction::DontCare);
        assert_eq!((d.render_target_width, d.render_target_height), (0, 0));
        assert_eq!(d.render_target_array_length, 0);
        assert_eq!(d.default_raster_sample_count, 0);
        assert!(d.visibility_result_buffer.is_none());

        // Each colour attachment, at Metal's defaults and as given, the others Metal's.
        for i in 0..rt::MAX_COLOR_ATTACHMENTS {
            let mut pass = Pass::default();
            pass.colors[i] = Some(AttachmentDesc::color(&target));
            let d = pass.rt_pass().expect("rt's descriptor");
            let c = &d.color_attachments[i];
            is(&c.texture, &target);
            assert_eq!((c.level, c.slice, c.depth_plane), (0, 0, 0));
            assert_eq!(c.load_action, rt::LoadAction::DontCare);
            assert_eq!(c.store_action, rt::StoreAction::Store);
            assert_eq!(c.clear_color, black);
            pass.colors[i] = Some(AttachmentDesc {
                level: 1,
                slice: 2,
                depth_plane: 6,
                load_action: 2,
                store_action: 0,
                clear: ClearColor {
                    red: 1.0,
                    alpha: 1.0,
                    ..ClearColor::default()
                },
                resolve: Some(ResolveDesc {
                    texture: &into,
                    level: 3,
                    slice: 4,
                    depth_plane: 5,
                }),
                ..AttachmentDesc::color(&target)
            });
            let d = pass.rt_pass().expect("rt's descriptor");
            for (k, c) in d.color_attachments.iter().enumerate() {
                assert_eq!(c.texture.is_some(), k == i, "attachment {k}, {i} given");
            }
            let c = &d.color_attachments[i];
            assert_eq!((c.level, c.slice, c.depth_plane), (1, 2, 6));
            assert_eq!(c.load_action, rt::LoadAction::Clear);
            assert_eq!(c.store_action, rt::StoreAction::DontCare);
            assert_eq!(c.clear_color, rt::ClearColor::new(1.0, 0.0, 0.0, 1.0));
            is(&c.resolve_texture, &into);
            let resolve = (c.resolve_level, c.resolve_slice, c.resolve_depth_plane);
            assert_eq!(resolve, (3, 4, 5));
            for (load_action, store_action, named) in
                [(7, 1, "load action 7"), (0, 9, "store action 9")]
            {
                pass.colors[i] = Some(AttachmentDesc {
                    load_action,
                    store_action,
                    ..AttachmentDesc::color(&target)
                });
                let named = format!("colour attachment {i}'s {named}");
                assert_eq!(pass.rt_pass().err(), Some(named));
            }
        }

        let resolve = || {
            Some(ResolveDesc {
                texture: &into,
                level: 4,
                slice: 3,
                depth_plane: 0,
            })
        };
        let pass = Pass {
            depth: Some(AttachmentDesc {
                load_action: 1,
                store_action: 4,
                clear: 0.5,
                resolve: resolve(),
                resolve_filter: 2,
                ..AttachmentDesc::depth(&target)
            }),
            stencil: Some(AttachmentDesc {
                level: 1,
                clear: 0x1ff,
                resolve: resolve(),
                resolve_filter: 1,
                ..AttachmentDesc::stencil(&target)
            }),
            render_target_width: 64,
            render_target_height: 32,
            render_target_array_length: 2,
            default_raster_sample_count: 4,
            visibility_result_type: 1,
            ..Pass::default()
        };
        let d = pass.rt_pass().expect("rt's descriptor");
        let z = &d.depth_attachment;
        is(&z.texture, &target);
        is(&z.resolve_texture, &into);
        assert_eq!(z.load_action, rt::LoadAction::Load);
        assert_eq!(z.store_action, rt::StoreAction::Unknown);
        assert_eq!(z.clear_depth, 0.5);
        assert_eq!((z.resolve_level, z.resolve_slice), (4, 3));
        let filter = rt::MultisampleDepthResolveFilter::Max;
        assert_eq!(z.depth_resolve_filter, filter);
        let s = &d.stencil_attachment;
        is(&s.texture, &target);
        is(&s.resolve_texture, &into);
        assert_eq!(s.load_action, rt::LoadAction::Clear);
        assert_eq!((s.level, s.clear_stencil), (1, 0x1ff));
        let filter = rt::MultisampleStencilResolveFilter::DepthResolvedSample;
        assert_eq!(s.stencil_resolve_filter, filter);
        assert_eq!((d.render_target_width, d.render_target_height), (64, 32));
        assert_eq!(d.render_target_array_length, 2);
        assert_eq!(d.default_raster_sample_count, 4);
        let kind = rt::VisibilityResultType::Accumulate;
        assert_eq!(d.visibility_result_type, kind);

        let depth = Pass {
            depth: Some(AttachmentDesc {
                resolve_filter: 3,
                ..AttachmentDesc::depth(&target)
            }),
            ..Pass::default()
        };
        let stencil = Pass {
            stencil: Some(AttachmentDesc {
                resolve_filter: 2,
                ..AttachmentDesc::stencil(&target)
            }),
            ..Pass::default()
        };
        let visibility = Pass {
            visibility_result_type: 2,
            ..Pass::default()
        };
        for (pass, named) in [
            (depth, "the depth attachment's depth resolve filter 3"),
            (stencil, "the stencil attachment's stencil resolve filter 2"),
            (visibility, "the visibility result type 2"),
        ] {
            assert_eq!(pass.rt_pass().err().as_deref(), Some(named));
        }
    }

    /// Counts a pass of `positions`, as its encoder's creation does.
    fn count(positions: &[MtlSamplePosition]) {
        let pass: RenderPassDesc<'_, RtPlatform> = RenderPassDesc {
            sample_positions: positions.to_vec(),
            ..RenderPassDesc::default()
        };
        pass.count_sample_positions();
    }

    /// `(x, y)` as Metal's `MTLSamplePositionMake` makes it.
    fn at(x: f32, y: f32) -> MtlSamplePosition {
        MtlSamplePosition { x, y }
    }

    /// Metal's default positions of 1, 2 and 4 samples (measured on the M3 Max, macOS 27,
    /// `guest/bundle/tools/samplepos_probe.m`) are what rt's pass renders at, so a set of them
    /// counts nothing; a set that differs from its count's defaults by one position counts, as
    /// does a set of their positions in another order, and a set of 8, whose defaults are not
    /// measured.
    #[test]
    fn sample_positions_count_only_where_they_differ_from_metal_s_defaults() {
        let code = Unbuilt::RenderPass.code();
        let before = counted(code);
        let one = [at(0.5, 0.5)];
        let two = [at(0.75, 0.75), at(0.25, 0.25)];
        let four = [
            at(0.375, 0.125),
            at(0.875, 0.375),
            at(0.125, 0.625),
            at(0.625, 0.875),
        ];
        for defaults in [&one[..], &two, &four] {
            count(defaults);
        }
        count(&[]);
        assert_eq!(counted(code), before);

        let mut moved = four;
        moved[3] = at(0.625, 0.75);
        count(&moved);
        assert_eq!(counted(code), before + 1);
        let swapped = [two[1], two[0]];
        count(&swapped);
        assert_eq!(counted(code), before + 2);
        let eight = [at(0.5, 0.5); 8];
        count(&eight);
        assert_eq!(counted(code), before + 3);
    }

    /// A set's line names its count and each position as the `f32` it is, so sets one ulp apart
    /// print apart.
    #[test]
    fn sample_positions_print_their_count_and_each_position() {
        let set = [at(0.125, 0.625), at(0.875, 0.375)];
        assert_eq!(
            SamplePositions(&set).to_string(),
            "sample positions, count 2: (0.125, 0.625) (0.875, 0.375)"
        );
        let half = SamplePositions(&[at(0.5, 0.5)]).to_string();
        assert_eq!(half, "sample positions, count 1: (0.5, 0.5)");
        let past_half = [at(f32::from_bits(0.5f32.to_bits() + 1), 0.5)];
        let past_half = SamplePositions(&past_half).to_string();
        assert_eq!(past_half, "sample positions, count 1: (0.50000006, 0.5)");
    }

    /// The process's first count of a render pass's unbuilt piece, from a set of sample positions
    /// that differs from Metal's defaults, writes the piece's line naming the set's count and each
    /// position; a set of Metal's defaults before it writes none, and a set after it none (in a
    /// child, whose stderr is its own).
    #[test]
    fn the_first_differing_sample_positions_name_their_count_and_positions() {
        use crate::core::testkit::child::said_by_a_child;
        let out = said_by_a_child(
            module_path!(),
            "the_first_differing_sample_positions_name_their_count_and_positions",
            || {
                let defaults = [at(0.75, 0.75), at(0.25, 0.25)];
                let left = [
                    at(0.125, 0.125),
                    at(0.375, 0.375),
                    at(0.125, 0.625),
                    at(0.375, 0.875),
                ];
                for set in [&defaults[..], &left, &[at(0.5, 0.25); 8]] {
                    count(set);
                }
            },
        );
        let Some(out) = out else { return };
        let lines: Vec<&str> = (out.lines())
            .filter(|l| l.contains("rt-unbuilt-render-pass"))
            .collect();
        // Each line starts with its time.
        let said = "reims-vgpu: setSamplePositions:count:: a render pass with \
                    sample positions of its own is not built on metal2vulkan-runtime; \
                    refused (rt-unbuilt-render-pass), the first of its kind: sample \
                    positions, count 4: (0.125, 0.125) (0.375, 0.375) (0.125, 0.625) \
                    (0.375, 0.875)";
        assert_eq!(lines.len(), 1, "{out}");
        assert!(lines.iter().all(|l| l.ends_with(said)), "{out}");
    }
}
