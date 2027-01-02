//! The rt platform's blit encoders ([`RtBlitEncoder`]): rt's, which records each copy into its
//! command buffer at once, ordered against every command before and after it.
//!
//! - **Copies** between buffers, between a buffer and a texture and between textures, buffer
//!   fills, mipmap generation, synchronizes of Managed resources and fences are rt's. A copy of
//!   whole slices and levels (`copyFromTexture:sourceSlice:sourceLevel:toTexture:...sliceCount:
//!   levelCount:`) is rt's one copy of them all, between two barriers. rt checks every slice and
//!   level before it records any, as Metal's validation stops the call whole, and slices of a
//!   texture onto its own each take what their source held before the call, as an Apple M3 Max
//!   leaves them. Each level has one size in both textures, as `MTLBlitCommandEncoder.h` asks:
//!   rt refuses two, counted under a code of their own ([`super::unbuilt::COPY_LEVEL_SIZES`]).
//! - **A plane's copy**: a copy between a buffer and a texture of the blit option of one plane
//!   (`MTLBlitOptionDepthFromDepthStencil`, `MTLBlitOptionStencilFromDepthStencil`) is rt's copy
//!   of that aspect alone, 4 bytes a texel of `Depth32Float_Stencil8`'s depth and 1 of a stencil.
//!   A copy into a 32-bit float depth is the device's copy into the depth aspect, under rt's
//!   static note `PrecisionNote::RestrictedDepthUpload`: a value within [0, 1] is kept exactly,
//!   except that a device may store a denormal or -0.0 as +0.0, and a value outside [0, 1] is the
//!   device's, where Metal keeps it. A colour's copy ignores a plane option, as Metal does without
//!   its validation layer. rt refuses a plane option of a depth or stencil format without its
//!   aspect, and no option of a format of depth and stencil both (`Gap::TextureBytes`), each
//!   counted (`rt-refused-gap`).
//! - **A multisample texture's copy** from or into a buffer is rt's own draw or kernel, for a
//!   colour, a stencil and a depth: sample `s` of texel `x` of the region is unit `x * n + s` of
//!   the buffer's row, `n` the texture's samples. So a row holds `n` units a texel
//!   ([`buffer_image_ranges`]). A copy into a 32-bit float depth keeps what one into a depth of
//!   one sample does, above. rt refuses a copy of a colour held in two planes, one into a depth or
//!   stencil made without `RenderTarget` usage, one out of either made without `ShaderRead` usage,
//!   and one out of a colour the device has no element left to read through (`Gap::TextureBytes`),
//!   each counted (`rt-refused-gap`).
//! - **`synchronizeTexture:slice:level:`** is rt's, of one slice of one level. A texture over a
//!   Managed buffer has one of each, so its bytes the host reads take the GPU's whole. One of a
//!   slice or a level the texture lacks records nothing, counted (`rt-refused-ours`).
//! - **Indirect command buffers** (`super::icb`): a reset of a range of commands
//!   (`resetCommandsInBuffer:withRange:`) is rt's, each command then drawing nothing, and so is a
//!   copy of a range from one buffer to another
//!   (`copyIndirectCommandBuffer:sourceRange:destination:destinationIndex:`); an optimize
//!   (`optimizeIndirectCommandBuffer:withRange:`) and a synchronize of one are rt's, which record
//!   nothing. A range past the buffer's commands is rt's refusal of Metal's
//!   (`Refusal::CommandRange`), counted (`rt-refused-metal`), and so is one past 32 bits.
//! - **A PVRTC texture's blocks** lie in the buffer row by row, with
//!   `MTLBlitOptionRowLinearPVRTC` and without it, as Metal copies them without its validation
//!   layer, which stops the copies without the option. Any other colour's copy ignores the option.
//!   rt refuses rows 0 bytes apart.
//! - **Unbuilt**: a copy between a buffer and a texture with more than one blit option
//!   ([`Unbuilt::Blit`]). It encodes nothing, counted.
//! - **Its names for a lost device's lines** (`super::fault`'s docs, "The command buffers in
//!   flight"): its kind, and, in a command buffer of the host's own, what its copies read and what
//!   its copies, fills and mipmap generations write, by the guest's ids and the host's roles; they
//!   join its command buffer's as it ends, or as it goes unended.
//!
//! A command rt refuses encodes nothing, counted under the refusal's kind ([`rt_refused`]), the
//! first texture copy of each kind naming its textures (with each one's usage, storage mode and how
//! it was made), its places, and what its two textures share ([`copy_texture`]); so does one
//! Metal's validation stops before rt (a nil argument, a value past rt's 32 bits, a command after
//! `endEncoding`), as Metal's refusal.

use std::ops::Range;

use metal2vulkan::metal::format;
use metal2vulkan_runtime as rt;

use crate::core::platform::Encoded;
use crate::core::platform::blit::{BlitCmd, BlitEncoder, ResourceRef};
use crate::core::platform::types::{MtlOrigin, MtlSize, NsRange};
use crate::core::sync::Mutex;
use crate::first_time;
use crate::recorder::recorded;

use super::command::{Kept, OpenMark};
use super::copied::{CHUNK, Used};
use super::diag::Use;
use super::fault::{EncoderKind, EncoderNames, Naming, Operands};
use super::unbuilt::{RtRefusal, Unbuilt, refuse, refused_as, rt_refused};
use super::{RtBuffer, RtObj, RtPlatform, RtTexture};

/// `id<MTLBlitCommandEncoder>` on metal2vulkan-runtime.
pub struct RtBlitEncoder {
    /// rt's encoder, until `endEncoding` ends it, and what it names.
    rt: Mutex<Open>,
    /// Its command buffer's mark of it open, until it ends.
    open: OpenMark,
    /// What its command buffer keeps: its uses of textures, for the boot diagnostics
    /// (`super::diag`) and its tiled textures' takes (`super::tiled`).
    kept: Kept,
}

/// A blit encoder's rt encoder, until `endEncoding` ends it, and what it names.
struct Open {
    /// rt's encoder.
    encoder: Option<rt::BlitCommandEncoder>,
    /// What it names, for a lost device's lines (`super::fault`'s docs, "The command buffers in
    /// flight"): in a command buffer of the host's own, what its copies read and what its copies,
    /// fills and mipmap generations write; it joins its command buffer's as it ends or goes.
    naming: Naming,
}

impl RtBlitEncoder {
    /// The encoder over rt's `encoder`, open as `open` marks it, its uses of textures noted in its
    /// command buffer's `kept`, naming its operands where `operands` (`super::fault`'s
    /// `Operands`).
    pub fn new(
        encoder: rt::BlitCommandEncoder,
        open: OpenMark,
        kept: Kept,
        operands: bool,
    ) -> RtBlitEncoder {
        let names = EncoderNames::new(EncoderKind::Blit).naming_operands(operands);
        RtBlitEncoder {
            rt: Mutex::new(Open {
                encoder: Some(encoder),
                naming: Naming::new(kept.encoded(), names),
            }),
            open,
            kept,
        }
    }

    /// A partial read of an in-place colour texture needs only the rows of its source.
    /// Keep the normal texture bookkeeping, replacing just the read of its entire backing
    /// range. Another use of the same copy still joins these ranges or widens them to all.
    fn note_blit_rows(
        &self,
        texture: &RtObj<RtTexture>,
        origin: MtlOrigin,
        extent: MtlSize,
    ) -> Option<()> {
        texture.copied()?;
        let d = texture.rt().descriptor();
        if d.storage_mode != rt::StorageMode::Shared
            || d.texture_type != rt::TextureType::Type2D
            || d.sample_count != 1
            || d.mipmap_level_count != 1
            || d.array_length != 1
            || d.depth != 1
            || origin.z != 0
            || extent.depth != 1
            || extent.width == 0
            || extent.height == 0
            || origin.x.checked_add(extent.width)? > u64::from(d.width)
            || origin.y.checked_add(extent.height)? > u64::from(d.height)
            || (extent.width == u64::from(d.width) && extent.height == u64::from(d.height))
            || format::aspects(d.pixel_format)? != metal2vulkan::vk::ImageAspectFlags::COLOR
            || format::block_extent(d.pixel_format).is_some()
        {
            return None;
        }
        let bytes = u64::from(format::byte_format(d.pixel_format)?.block()?.size);
        let (buffer, rows) = texture.read_rows()?;
        let pitch = rows.bytes_per_row;
        let x = origin.x.checked_mul(bytes)?;
        let row = extent.width.checked_mul(bytes)?;
        if row == 0 || x.checked_add(row)? > pitch {
            return None;
        }
        let at = rows
            .offset
            .checked_add(origin.y.checked_mul(pitch)?)?
            .checked_add(x)?;
        let end = at
            .checked_add((extent.height - 1).checked_mul(pitch)?)?
            .checked_add(row)?;
        if end > rows.buffer_length || end > texture.over()?.1.end {
            return None;
        }
        let ranges = buffer_image_ranges(d, size(extent).ok()?, layout(at, pitch, 0), NONE)?;
        self.kept.uses().add(texture, Use::Blitted);
        self.kept.takes().used(texture);
        self.kept.copies().buffer_ranges(&buffer, false, ranges);
        crate::answer::count_measure(super::copied::TEXTURE_ROWS_CODE);
        Some(())
    }

    /// Notes `cmd`'s textures in its command buffer's `kept`: its copies' as uses
    /// ([`Kept::used`]), and a mipmap generation's and a synchronize's as tiled textures' uses
    /// alone (`super::tiled`); and the copies these textures and synchronized buffers lie over
    /// ([`super::copied::Used`]).
    fn note_uses(&self, cmd: &BlitCmd<'_, RtPlatform>) {
        let (from, into) = match *cmd {
            BlitCmd::CopyBufferToTexture {
                destination_texture,
                ..
            } => (None, destination_texture),
            BlitCmd::CopyTextureToBuffer {
                source_texture: Some(texture),
                source_slice: 0,
                source_level: 0,
                source_origin,
                source_size,
                options: None | Some(0),
                ..
            } if self
                .note_blit_rows(texture, source_origin, source_size)
                .is_some() =>
            {
                (None, None)
            }
            BlitCmd::CopyTextureToBuffer { source_texture, .. } => (source_texture, None),
            // A distinct destination keeps its usual write tracking. With no copied
            // backing it cannot alias the source, even through another texture view.
            BlitCmd::CopyTextureRegion {
                source_texture,
                source_slice: 0,
                source_level: 0,
                source_origin,
                source_size,
                destination_texture,
                ..
            } if source_texture.copied().is_some()
                && destination_texture.copied().is_none()
                && destination_texture.rt().descriptor().pixel_format
                    == source_texture.rt().descriptor().pixel_format
                && self
                    .note_blit_rows(source_texture, source_origin, source_size)
                    .is_some() =>
            {
                (None, Some(destination_texture))
            }
            BlitCmd::CopyTextureRegion {
                source_texture,
                destination_texture,
                ..
            }
            | BlitCmd::CopyTextureSlices {
                source_texture,
                destination_texture,
                ..
            } => (Some(source_texture), Some(destination_texture)),
            BlitCmd::GenerateMipmaps {
                texture: Some(texture),
            } => {
                self.kept.takes().used(texture);
                self.kept.copies().texture(texture, true);
                (None, None)
            }
            BlitCmd::SynchronizeResource {
                resource: Some(ResourceRef::Texture(texture)),
            }
            | BlitCmd::SynchronizeTexture { texture, .. } => {
                self.kept.takes().used(texture);
                self.kept.copies().texture_synchronized(texture);
                (None, None)
            }
            BlitCmd::SynchronizeResource {
                resource: Some(ResourceRef::Buffer(buffer)),
            } => {
                self.kept.copies().buffer_synchronized(buffer);
                (None, None)
            }
            _ => (None, None),
        };
        if let Some(texture) = from {
            self.kept.used(texture, Use::Blitted);
        }
        if let Some(texture) = into {
            self.kept.used(texture, Use::BlittedInto);
        }
    }
}

/// Notes in `operands` what `cmd`, a command of an encoder of a command buffer of the host's own,
/// reads and writes, by name (`super::fault`'s docs, "The command buffers in flight"): a copy's
/// source and destination, a fill's buffer and a mipmap generation's texture, each named or not,
/// refused or not.
fn note_operands(operands: &mut Operands, cmd: &BlitCmd<'_, RtPlatform>) {
    let (reads, writes) = (&mut operands.reads, &mut operands.writes);
    match *cmd {
        BlitCmd::CopyBufferToTexture {
            source_buffer,
            destination_texture,
            ..
        } => {
            if let Some(buffer) = source_buffer {
                reads.add_named(buffer.named());
            }
            if let Some(texture) = destination_texture {
                writes.add_named(texture.named());
            }
        }
        BlitCmd::CopyBufferToBuffer {
            source_buffer,
            destination_buffer,
            ..
        } => {
            if let Some(buffer) = source_buffer {
                reads.add_named(buffer.named());
            }
            if let Some(buffer) = destination_buffer {
                writes.add_named(buffer.named());
            }
        }
        BlitCmd::CopyTextureToBuffer {
            source_texture,
            destination_buffer,
            ..
        } => {
            if let Some(texture) = source_texture {
                reads.add_named(texture.named());
            }
            if let Some(buffer) = destination_buffer {
                writes.add_named(buffer.named());
            }
        }
        BlitCmd::CopyTextureRegion {
            source_texture,
            destination_texture,
            ..
        }
        | BlitCmd::CopyTextureSlices {
            source_texture,
            destination_texture,
            ..
        } => {
            reads.add_named(source_texture.named());
            writes.add_named(destination_texture.named());
        }
        BlitCmd::FillBuffer { buffer, .. } => writes.add_named(buffer.named()),
        BlitCmd::GenerateMipmaps {
            texture: Some(texture),
        } => writes.add_named(texture.named()),
        _ => {}
    }
}

/// Why a command encodes nothing before rt sees it, or after: an encoder's ([`report`]).
pub(super) enum Stop {
    /// Metal's validation stops it: counted as Metal's refusal, with what it was.
    Metal(&'static str),
    /// An unbuilt piece.
    Unbuilt(Unbuilt),
    /// rt refused it.
    Rt(rt::Error),
    /// A dispatch its stage's fill skipped (`super::compute`), counted where it was skipped.
    Skipped,
}

impl Stop {
    /// What the encode of a blit or compute command it stopped answers: [`Encoded::DROPPED`] where
    /// the platform has not built the command, its stage's fill skipped it, or rt refused it with
    /// an error whose basis is not Metal's (`Error::basis`), as `generateMipmapsForTexture:` of a
    /// format rt makes no levels of (`Gap::MipmapFilter`): the guest's command buffer then fails
    /// (`Encoded`'s callers), rather than completing without the work. [`Encoded::REFUSED`]
    /// otherwise: for Metal's refusals; on a device quiesced, whose command buffers end so; and for
    /// what names nothing there is, and so leaves no work out: a buffer offset set on an empty
    /// slot, a copy of a level, slice or region past the texture's (but a copy between two textures
    /// that starts inside the destination and ends past its edge, which lands the texels inside it,
    /// as plain Metal does), and an indirect dispatch whose arguments run past their buffer.
    pub(super) fn answer(&self) -> Encoded {
        use rt::{Error, Refusal, RefusalBasis};
        let dropped = match self {
            Stop::Metal(_) => false,
            Stop::Unbuilt(_) | Stop::Skipped => true,
            Stop::Rt(Error::Quiesced | Error::Refused(Refusal::NoBufferAtIndex { .. })) => false,
            Stop::Rt(Error::Refused(Refusal::TextureRegion { .. })) => false,
            Stop::Rt(Error::Refused(Refusal::IndirectArgumentsPastEnd { .. })) => false,
            Stop::Rt(error) => !matches!(
                error.basis(),
                Some(RefusalBasis::MetalDocumented | RefusalBasis::MetalMeasured)
            ),
        };
        if dropped {
            Encoded::DROPPED
        } else {
            Encoded::REFUSED
        }
    }
}

impl From<rt::Error> for Stop {
    fn from(error: rt::Error) -> Stop {
        Stop::Rt(error)
    }
}

/// A nil argument Metal's validation stops.
pub(super) const NIL: Stop = Stop::Metal("a nil argument");

/// A value past rt's 32 bits, which no texture holds.
const WIDE: Stop = Stop::Metal("a slice, level, origin or size past 32 bits");

/// A byte range past the end of 64 bits.
const PAST: Stop = Stop::Metal("a range past 2^64");

/// `value` as rt's 32 bits.
fn narrow(value: u64) -> Result<u32, Stop> {
    u32::try_from(value).map_err(|_| WIDE)
}

/// A texture's slice, level and origin as rt's place.
fn place(slice: u64, level: u64, origin: MtlOrigin) -> Result<rt::TexturePlace, Stop> {
    Ok(rt::TexturePlace {
        slice: narrow(slice)?,
        level: narrow(level)?,
        origin: [narrow(origin.x)?, narrow(origin.y)?, narrow(origin.z)?],
    })
}

/// A region's size as rt's.
fn size(size: MtlSize) -> Result<[u32; 3], Stop> {
    Ok([
        narrow(size.width)?,
        narrow(size.height)?,
        narrow(size.depth)?,
    ])
}

/// A byte range as rt's; one past the end of 64 bits is Metal's refusal.
fn bytes(range: NsRange) -> Result<Range<u64>, Stop> {
    let end = (range.location.checked_add(range.length)).ok_or(PAST)?;
    Ok(range.location..end)
}

/// The buffer's layout of a copy between a buffer and a texture.
fn layout(offset: u64, bytes_per_row: u64, bytes_per_image: u64) -> rt::BufferLayout {
    rt::BufferLayout {
        offset,
        bytes_per_row,
        bytes_per_image,
    }
}

/// `MTLBlitOptionNone`, the option of the copies between a buffer and a texture without one.
const NONE: rt::BlitOption = rt::BlitOption::None;

/// `MTLBlitOptionDepthFromDepthStencil`.
const DEPTH_FROM_DEPTH_STENCIL: u64 = 1 << 0;

/// `MTLBlitOptionStencilFromDepthStencil`.
const STENCIL_FROM_DEPTH_STENCIL: u64 = 1 << 1;

/// `MTLBlitOptionRowLinearPVRTC`.
const ROW_LINEAR_PVRTC: u64 = 1 << 2;

/// rt's option of a copy between a buffer and a texture of `MTLBlitOption` `options`: none, one
/// plane of depth and stencil, or PVRTC's rows; [`Unbuilt::Blit`] for more than one.
fn blit_option(options: u64) -> Result<rt::BlitOption, Stop> {
    match options {
        0 => Ok(rt::BlitOption::None),
        DEPTH_FROM_DEPTH_STENCIL => Ok(rt::BlitOption::DepthFromDepthStencil),
        STENCIL_FROM_DEPTH_STENCIL => Ok(rt::BlitOption::StencilFromDepthStencil),
        ROW_LINEAR_PVRTC => Ok(rt::BlitOption::RowLinearPVRTC),
        _ => Err(Stop::Unbuilt(Unbuilt::Blit)),
    }
}

/// rt's copy of `slices` slices and `levels` levels of `source` from `from` (slice, level) into
/// `destination` from `to`, each level's whole extent, for `sel`. A copy rt refuses copies
/// nothing, names the two textures, the first slice and level of each, the counts and what the
/// two share in the process's first line of its kind ([`super::unbuilt::refusal_detail`]), and is
/// counted with the command ([`report`]).
fn copy_slices(
    e: &mut rt::BlitCommandEncoder,
    sel: &'static str,
    (source, from): (&RtTexture, (u32, u32)),
    (destination, to): (&RtTexture, (u32, u32)),
    (slices, levels): (u32, u32),
) -> Result<(), Stop> {
    // `count` from `first`, a range past every texture's end where the two pass a `u32`.
    let range = |first: u32, count: u32| {
        let first = first.min(u32::MAX - count);
        first..first + count
    };
    let (from_slices, from_levels) = (range(from.0, slices), range(from.1, levels));
    (e.copy_from_texture_slices_and_levels(
        source.rt(),
        from_slices,
        from_levels,
        destination.rt(),
        to.0,
        to.1,
    ))
    .map_err(|error| {
        let d = source.rt().descriptor();
        let extent = |of: u32| (of.checked_shr(from.1).unwrap_or(0)).max(1);
        let place = |(slice, level): (u32, u32)| rt::TexturePlace {
            slice,
            level,
            origin: [0; 3],
        };
        let what = CopyDetail {
            source: Copied::of(source, place(from)),
            size: [d.width, d.height, d.depth].map(extent),
            counts: Some((slices, levels)),
            destination: Copied::of(destination, place(to)),
            shared: Some(source.made().shared_with(destination.made())),
        };
        super::unbuilt::refusal_detail(sel, &error, Some(&what));
        Stop::Rt(error)
    })
}

/// rt's copy of `size` texels of `source` from `from` into `destination` at `to`, for `sel`. A
/// copy rt refuses names the two textures, the places and what the two share in the process's
/// first line of its kind ([`super::unbuilt::refusal_detail`]), and is counted with the command
/// ([`report`]).
fn copy_texture(
    e: &mut rt::BlitCommandEncoder,
    sel: &'static str,
    (source, from): (&RtTexture, rt::TexturePlace),
    size: [u32; 3],
    (destination, to): (&RtTexture, rt::TexturePlace),
) -> Result<(), Stop> {
    e.copy_from_texture(source.rt(), from, size, destination.rt(), to)
        .map_err(|error| {
            let what = CopyDetail {
                source: Copied::of(source, from),
                size,
                counts: None,
                destination: Copied::of(destination, to),
                shared: Some(source.made().shared_with(destination.made())),
            };
            super::unbuilt::refusal_detail(sel, &error, Some(&what));
            Stop::Rt(error)
        })
}

/// rt's copy of `size` texels between the buffer `buffer`, laid out as `lies`, and `texture` at
/// `place`, of the aspect `option` names, for `sel`: from the buffer into the texture where
/// `into` holds, else from the texture into the buffer. A copy rt refuses names its kind, the
/// texture and its place and the buffer's layout in the process's first line of its kind
/// ([`super::unbuilt::refusal_detail`]), and is counted with the command ([`report`]). A copy
/// into the buffer from a level past the first of a tiled texture, through a view of it too, is
/// counted ([`TILED_LEVEL_READS_CODE`]).
fn copy_bytes(
    e: &mut rt::BlitCommandEncoder,
    (sel, used): (&'static str, &Used),
    (buffer, lies): (&RtBuffer, rt::BufferLayout),
    size: [u32; 3],
    (texture, place): (&RtTexture, rt::TexturePlace),
    into: bool,
    option: rt::BlitOption,
) -> Result<(), Stop> {
    let copied = if into {
        e.copy_from_buffer_with_options(buffer.rt(), lies, size, texture.rt(), place, option)
    } else {
        e.copy_from_texture_to_buffer_with_options(
            texture.rt(),
            place,
            size,
            buffer.rt(),
            lies,
            option,
        )
    };
    copied.map_err(|error| {
        let (texture, buffer) = (Copied::of(texture, place), Copied::Buffer(lies));
        let (source, destination) = if into {
            (buffer, texture)
        } else {
            (texture, buffer)
        };
        let what = CopyDetail {
            source,
            size,
            counts: None,
            destination,
            shared: None,
        };
        super::unbuilt::refusal_detail(sel, &error, Some(&what));
        Stop::Rt(error)
    })?;
    if !into
        && let Some(first) = texture.made().tiled_level()
        && first.saturating_add(place.level) >= 1
    {
        tiled_level_read(sel, texture, first.saturating_add(place.level));
    }
    if buffer.copied().is_some() {
        match buffer_image_ranges(texture.rt().descriptor(), size, lies, option) {
            Some(ranges) => used.buffer_ranges(buffer, !into, ranges),
            None if into => used.buffer_read(buffer),
            None => used.buffer(buffer),
        }
    }
    Ok(())
}

/// The code of a blit's copy into a buffer from a level past the first of a tiled texture
/// (`super::buffer`'s docs, "Tiled textures"), through a view of it too, the level counted as
/// the texture's, counted per copy carried out. The guest's driver answers `getBytes:` of such a
/// level by such a copy, which reads the level's image, so the count bounds those reads from
/// above, an app's own copies counted too. The x86 Macs answer
/// that `getBytes:` apart (docs/graphics-kext/dgpu-oracle.md, Q11): the AMD makes the level from
/// the buffer's bytes as they lie, and the Intel 630 reads what its copy held, as the copy here
/// does. The process's first such copy logs a line with the texture's format and size and the
/// level.
pub const TILED_LEVEL_READS_CODE: &str = "rt-tiled-level-reads";

/// Counts a copy into a buffer from level `level` (past the first) of the tiled texture `texture`
/// is, or is a view of, for `sel` ([`TILED_LEVEL_READS_CODE`]); the process's first logs its line.
fn tiled_level_read(sel: &'static str, texture: &RtTexture, level: u32) {
    crate::answer::count_measure(TILED_LEVEL_READS_CODE);
    if first_time!() {
        let d = texture.rt().descriptor();
        log::warn!(
            "{sel}: a copy into a buffer from level {level} of a tiled texture of {:?}, {}x{}: the \
             guest's getBytes of a later level or an app's own copy, which the x86 Macs answer \
             apart ({TILED_LEVEL_READS_CODE}), counted from here",
            d.pixel_format,
            d.width,
            d.height,
        );
    }
}

/// Byte ranges covering exactly the chunks the accepted copy reaches: a texel is a unit of bytes a
/// sample, and a colour's is the whole texel whatever `option` names. Only the sync of a copy uses
/// these ranges. The blit itself retains the original offset, pitches and region.
fn buffer_image_ranges(
    desc: &rt::TextureDescriptor,
    [width, mut height, mut depth]: [u32; 3],
    layout: rt::BufferLayout,
    option: rt::BlitOption,
) -> Option<impl Iterator<Item = Range<u64>>> {
    use crate::core::num::ToU64 as _;

    if height == 0
        && matches!(
            desc.texture_type,
            rt::TextureType::Type1D | rt::TextureType::Type1DArray
        )
    {
        height = 1;
    }
    if depth == 0 && desc.texture_type != rt::TextureType::Type3D {
        depth = 1;
    }
    let format = desc.pixel_format;
    let bytes = match (option, format) {
        _ if format::aspects(format) == Some(metal2vulkan::vk::ImageAspectFlags::COLOR) => {
            format::byte_format(format)?.block()?.size
        }
        (rt::BlitOption::StencilFromDepthStencil, _) | (NONE, rt::PixelFormat::Stencil8) => 1,
        (NONE | rt::BlitOption::DepthFromDepthStencil, rt::PixelFormat::Depth16Unorm) => 2,
        (NONE | rt::BlitOption::DepthFromDepthStencil, rt::PixelFormat::Depth32Float)
        | (rt::BlitOption::DepthFromDepthStencil, rt::PixelFormat::Depth32FloatStencil8) => 4,
        _ => return None,
    };
    // At a compressed mip's edge, rt clips a whole block to the edge without changing the
    // number of blocks transferred.
    let [bw, bh] = format::block_extent(format).unwrap_or([1, 1]);
    let units = u64::from(width.div_ceil(bw)) * u64::from(desc.sample_count.max(1));
    let row = units * u64::from(bytes);
    let mut rows = u64::from(height.div_ceil(bh));
    let mut images = if row == 0 || rows == 0 {
        0
    } else {
        u64::from(depth)
    };
    // A gap shorter than one chunk cannot hide a whole untouched chunk, even after the
    // buffer's offset in its copy is added. Stop at the last row's end, before its padding.
    let chunk = CHUNK.to_u64();
    let mut run = row;
    if images > 0 && (rows == 1 || layout.bytes_per_row.saturating_sub(row) < chunk) {
        run = (rows - 1)
            .checked_mul(layout.bytes_per_row)?
            .checked_add(row)?;
        rows = 1;
        if images == 1 || layout.bytes_per_image.saturating_sub(run) < chunk {
            run = (images - 1)
                .checked_mul(layout.bytes_per_image)?
                .checked_add(run)?;
            images = 1;
        }
    }
    Some((0..images).flat_map(move |image| {
        (0..rows).map(move |row| {
            let start = layout.offset + image * layout.bytes_per_image + row * layout.bytes_per_row;
            start..start + run
        })
    }))
}

/// What a copy of texels asked of rt, for the process's first line of each kind of rt's refusals
/// of it ([`copy_texture`], [`copy_bytes`]), as structure alone: its kind (texture to texture,
/// buffer to texture, texture to buffer), each end, the size copied, and what a copy's two
/// textures share.
struct CopyDetail {
    /// What it copies from.
    source: Copied,
    /// The texels copied, `[width, height, depth]`.
    size: [u32; 3],
    /// How many slices and levels a copy of whole ones takes, its texels and places its first
    /// one's; `None` for a copy of one region.
    counts: Option<(u32, u32)>,
    /// What it copies into.
    destination: Copied,
    /// What the two textures of a texture to texture copy share (`super::diag::Made::shared_with`:
    /// `one texture`, `one image`, `one buffer`, `one surface plane`, `no image`); `None` for a
    /// copy between a buffer and a texture.
    shared: Option<&'static str>,
}

/// An end of a copy of texels ([`CopyDetail`]).
enum Copied {
    /// A texture and the place copied from or into.
    Texture(CopiedTexture, rt::TexturePlace),
    /// A buffer, laid out as the copy names it.
    Buffer(rt::BufferLayout),
}

impl Copied {
    /// `texture` at `place`.
    fn of(texture: &RtTexture, place: rt::TexturePlace) -> Copied {
        Copied::Texture(CopiedTexture::of(texture), place)
    }

    /// `texture` or `buffer`, as the copy's kind names the end.
    fn kind(&self) -> &'static str {
        match self {
            Copied::Texture(..) => "texture",
            Copied::Buffer(_) => "buffer",
        }
    }
}

impl std::fmt::Display for Copied {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Copied::Texture(texture, p) => {
                let [x, y, z] = p.origin;
                write!(
                    f,
                    "{texture} at slice {} level {} origin ({x}, {y}, {z})",
                    p.slice, p.level
                )
            }
            Copied::Buffer(lies) => write!(
                f,
                "a buffer at offset {}, {} bytes a row, {} bytes an image",
                lies.offset, lies.bytes_per_row, lies.bytes_per_image
            ),
        }
    }
}

/// A copied texture as rt made it: its pixel format, size, levels, array length, sample count,
/// texture type, usage and storage mode, Metal's numbers, and how it was made
/// (`super::diag::Made::made_as`).
struct CopiedTexture {
    format: u32,
    size: [u32; 3],
    levels: u32,
    array_length: u32,
    samples: u32,
    texture_type: u32,
    usage: u32,
    storage: u32,
    made_as: &'static str,
}

impl CopiedTexture {
    /// The texture `texture`, of rt's descriptor of it.
    fn of(texture: &RtTexture) -> CopiedTexture {
        let d = texture.rt().descriptor();
        CopiedTexture {
            format: d.pixel_format.as_raw(),
            size: [d.width, d.height, d.depth],
            levels: d.mipmap_level_count,
            array_length: d.array_length,
            samples: d.sample_count,
            texture_type: d.texture_type.as_raw(),
            usage: d.usage.as_raw(),
            storage: super::descriptor::storage_number(d.storage_mode),
            made_as: texture.made().made_as(),
        }
    }
}

impl std::fmt::Display for CopiedTexture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let [width, height, depth] = self.size;
        write!(
            f,
            "a texture of format {} {width}x{height}x{depth}, {} levels, array length {}, {} \
             samples, type {}, usage {:#x}, storage {}, {}",
            self.format,
            self.levels,
            self.array_length,
            self.samples,
            self.texture_type,
            self.usage,
            self.storage,
            self.made_as
        )
    }
}

impl std::fmt::Display for CopyDetail {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let [width, height, depth] = self.size;
        write!(
            f,
            "a {} to {} copy of {width}x{height}x{depth} texels",
            self.source.kind(),
            self.destination.kind()
        )?;
        if let Some((slices, levels)) = self.counts {
            write!(f, ", {slices} slices and {levels} levels,")?;
        }
        write!(f, " from {} into {}", self.source, self.destination)?;
        match self.shared {
            Some(shared) => write!(f, "; the two textures share {shared}"),
            None => Ok(()),
        }
    }
}

/// Encodes `cmd` into `e`, rt's open encoder (the module's docs); `EndEncoding` is the caller's.
fn encode(
    e: &mut rt::BlitCommandEncoder,
    cmd: BlitCmd<'_, RtPlatform>,
    used: &Used,
) -> Result<(), Stop> {
    let sel = cmd.selector();
    match cmd {
        BlitCmd::EndEncoding => {}
        // rt's, which records nothing: rt runs the encoder's commands after the queue's work
        // encoded before them, all stages after all stages (render.rs's arm says how).
        BlitCmd::BarrierAfterQueueStages { .. } => e.barrier_after_queue_stages(),
        BlitCmd::CopyBufferToTexture {
            source_buffer,
            source_offset,
            source_bytes_per_row,
            source_bytes_per_image,
            source_size,
            destination_texture,
            destination_slice,
            destination_level,
            destination_origin,
            options,
        } => {
            let (Some(source), Some(destination)) = (source_buffer, destination_texture) else {
                return Err(NIL);
            };
            let option = options.map_or(Ok(NONE), blit_option)?;
            let to = place(destination_slice, destination_level, destination_origin)?;
            let lies = layout(source_offset, source_bytes_per_row, source_bytes_per_image);
            let size = size(source_size)?;
            copy_bytes(
                e,
                (sel, used),
                (source, lies),
                size,
                (destination, to),
                true,
                option,
            )?;
        }
        BlitCmd::CopyBufferToBuffer {
            source_buffer,
            source_offset,
            destination_buffer,
            destination_offset,
            size,
        } => {
            let (Some(source), Some(destination)) = (source_buffer, destination_buffer) else {
                return Err(NIL);
            };
            let (from, to) = (
                (source.rt(), source_offset),
                (destination.rt(), destination_offset),
            );
            e.copy_from_buffer_to_buffer(from.0, from.1, to.0, to.1, size)?;
            if size != 0 {
                used.buffer_ranges(
                    source,
                    false,
                    std::iter::once(source_offset..source_offset + size),
                );
                used.buffer_ranges(
                    destination,
                    true,
                    std::iter::once(destination_offset..destination_offset + size),
                );
            }
        }
        BlitCmd::CopyTextureToBuffer {
            source_texture,
            source_slice,
            source_level,
            source_origin,
            source_size,
            destination_buffer,
            destination_offset,
            destination_bytes_per_row,
            destination_bytes_per_image,
            options,
        } => {
            let (Some(source), Some(destination)) = (source_texture, destination_buffer) else {
                return Err(NIL);
            };
            let option = options.map_or(Ok(NONE), blit_option)?;
            let from = place(source_slice, source_level, source_origin)?;
            let lies = layout(
                destination_offset,
                destination_bytes_per_row,
                destination_bytes_per_image,
            );
            let size = size(source_size)?;
            copy_bytes(
                e,
                (sel, used),
                (destination, lies),
                size,
                (source, from),
                false,
                option,
            )?;
        }
        BlitCmd::CopyTextureRegion {
            source_texture,
            source_slice,
            source_level,
            source_origin,
            source_size,
            destination_texture,
            destination_slice,
            destination_level,
            destination_origin,
        } => {
            let from = place(source_slice, source_level, source_origin)?;
            let to = place(destination_slice, destination_level, destination_origin)?;
            let (source, destination) = (source_texture, destination_texture);
            copy_texture(
                e,
                sel,
                (source, from),
                size(source_size)?,
                (destination, to),
            )?;
        }
        BlitCmd::CopyTextureSlices {
            source_texture,
            source_slice,
            source_level,
            destination_texture,
            destination_slice,
            destination_level,
            slice_count,
            level_count,
        } => {
            let from = (narrow(source_slice)?, narrow(source_level)?);
            let to = (narrow(destination_slice)?, narrow(destination_level)?);
            let counts = (narrow(slice_count)?, narrow(level_count)?);
            copy_slices(
                e,
                sel,
                (source_texture, from),
                (destination_texture, to),
                counts,
            )?;
        }
        BlitCmd::CopyIndirectCommandBuffer {
            source,
            source_range,
            destination,
            destination_index,
        } => super::icb::copy(
            e,
            (source.rt(), source_range),
            (destination.rt(), destination_index),
        )?,
        BlitCmd::OptimizeIndirectCommandBuffer {
            indirect_command_buffer,
            range,
        } => {
            let range = super::icb::commands(range)?;
            e.optimize_indirect_command_buffer(indirect_command_buffer.rt(), range)?;
        }
        BlitCmd::ResetCommandsInBuffer { buffer, range } => {
            e.reset_commands_in_buffer(buffer.rt(), super::icb::commands(range)?)?;
        }
        BlitCmd::FillBuffer {
            buffer,
            range,
            value,
        } => {
            let bytes = bytes(range)?;
            e.fill_buffer(buffer.rt(), bytes.clone(), value)?;
            used.buffer_ranges(buffer, true, std::iter::once(bytes));
        }
        BlitCmd::GenerateMipmaps { texture } => {
            e.generate_mipmaps(texture.ok_or(NIL)?.rt())?;
        }
        BlitCmd::SynchronizeResource { resource } => match resource {
            // Metal encodes nothing for nil.
            None => {}
            Some(ResourceRef::Buffer(buffer)) => {
                e.synchronize_resource(rt::Resource::Buffer(buffer.rt()))?;
            }
            Some(ResourceRef::Texture(texture)) => {
                e.synchronize_resource(rt::Resource::Texture(texture.rt()))?;
            }
            Some(ResourceRef::Icb(icb)) => {
                e.synchronize_resource(rt::Resource::IndirectCommandBuffer(icb.rt()))?;
            }
        },
        BlitCmd::SynchronizeTexture {
            texture,
            slice,
            level,
        } => {
            e.synchronize_texture(texture.rt(), narrow(slice)?, narrow(level)?)?;
        }
        BlitCmd::UpdateFence { fence } => e.update_fence(fence)?,
        BlitCmd::WaitForFence { fence } => e.wait_for_fence(fence)?,
    }
    Ok(())
}

#[cfg(test)]
thread_local! {
    /// Each command [`report`] counted on the thread, in order, and what stopped it: for a test of
    /// the order a run's refusals come in.
    pub(super) static REPORTED: std::cell::RefCell<Vec<(&'static str, String)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Counts the command `sel` that `stopped` stopped under its kind: Metal's refusal, the unbuilt
/// piece's code, or rt's refusal's kind (a texture's pixel format's own). Called for a refused
/// command alone: one rt records counts nothing.
#[cold]
pub(super) fn report(sel: &'static str, stopped: Stop) {
    #[cfg(test)]
    REPORTED.with_borrow_mut(|reported| {
        let why = match &stopped {
            Stop::Metal(what) => (*what).to_owned(),
            Stop::Unbuilt(_) => "unbuilt".to_owned(),
            Stop::Rt(error) => format!("{error:?}"),
            Stop::Skipped => "skipped".to_owned(),
        };
        reported.push((sel, why));
    });
    match stopped {
        Stop::Metal(what) => refused_as(sel, RtRefusal::Refused, &what),
        Stop::Unbuilt(piece) => refuse(piece, sel),
        Stop::Rt(error) => {
            rt_refused(sel, &error);
        }
        Stop::Skipped => {}
    }
}

impl BlitEncoder<RtPlatform> for RtObj<RtBlitEncoder> {
    /// rt's command (the module's docs); `endEncoding` ends rt's encoder. A command after it is
    /// Metal's refusal, counted. Answers whether rt recorded it: refused where it stopped, at
    /// Metal's refusal, an unbuilt piece or rt's own, each counted ([`report`]), as its stop
    /// answers ([`Stop::answer`]).
    fn encode(&self, cmd: BlitCmd<'_, RtPlatform>) -> Encoded {
        recorded!(crate::recorder::rec_call!(@cmd self, cmd), || -> Encoded {
            let sel = cmd.selector();
            let mut open = self.rt.lock();
            let ending = matches!(cmd, BlitCmd::EndEncoding);
            self.note_uses(&cmd);
            if let Some(operands) = (open.naming.names()).and_then(|n| n.operands.as_mut()) {
                note_operands(operands, &cmd);
            }
            let stopped = match open.encoder.as_mut() {
                Some(e) => encode(e, cmd, self.kept.copies()).err(),
                None => Some(Stop::Metal("a command after endEncoding")),
            };
            if ending && let Some(e) = open.encoder.take() {
                e.end_encoding();
                self.open.end();
                open.naming.end();
            }
            drop(open);
            let Some(stop) = stopped else {
                return Encoded::RECORDED;
            };
            self.kept.stopped(&stop);
            let answer = stop.answer();
            report(sel, stop);
            answer
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::answer::counted;
    use crate::core::num::{ToU64 as _, ToUsize as _};
    use crate::core::platform::Platform as _;
    use crate::core::platform::command::{CommandBuffer as _, CommandQueue as _};
    use crate::core::platform::device::GpuDevice as _;
    use crate::core::platform::resource::Buffer as _;
    use crate::core::platform::types::CommandBufferStatus;
    use crate::core::platform::values::TextureDesc;
    use crate::rt_platform::unbuilt::COPY_LEVEL_SIZES;
    use crate::rt_platform::{RtBuffer, RtQueue, RtTexture};

    /// [`buffer_image_ranges`]' ranges of a copy of `size` texels of a `texture_type` texture of
    /// `format`, with `option`, at `offset` in the buffer, rows `per_row` and images `per_image`
    /// apart, each as its start and end; `None` where it gives none.
    fn ranges_of(
        (texture_type, format): (rt::TextureType, rt::PixelFormat),
        size: [u32; 3],
        (offset, per_row, per_image): (u64, u64, u64),
        option: rt::BlitOption,
    ) -> Option<Vec<(u64, u64)>> {
        let desc = rt::TextureDescriptor::new(texture_type, format, 64, 64);
        let layout = rt::BufferLayout {
            offset,
            bytes_per_row: per_row,
            bytes_per_image: per_image,
        };
        let ranges = buffer_image_ranges(&desc, size, layout, option)?;
        Some(ranges.map(|bytes| (bytes.start, bytes.end)).collect())
    }

    /// A command the platform or rt stops for a reason that is not Metal's is answered as dropped,
    /// which fails a guest's command buffer: a piece not built, a dispatch its stage's fill
    /// skipped, a gap, a rule or a limit of rt's, the device's, a failed Vulkan call. Metal's own
    /// refusals are not, nor is a quiesced device's, or one of a command that names what is not
    /// there: an empty slot, a texture's level past its last, arguments past their buffer's end.
    #[test]
    fn a_command_stopped_for_no_reason_of_metal_s_is_dropped() {
        use rt::{Error, Gap, Limit, Refusal};
        let pixel_format = rt::PixelFormat::BGRA8UnormSRGB;
        let (level, slice) = (3, 0);
        for stop in [
            Stop::Unbuilt(Unbuilt::Blit),
            Stop::Skipped,
            Stop::Rt(Error::Unsupported(Gap::MipmapFilter {
                pixel_format,
                usage: rt::TextureUsage::SHADER_READ,
                texture_type: rt::TextureType::Type2D,
                size: [8, 8, 1],
                levels: 4,
            })),
            Stop::Rt(Error::Refused(Refusal::TextureBufferNotOverBuffer)),
            Stop::Rt(Error::Limit(Limit::BlockLen { len: 8, max: 4 })),
            Stop::Rt(Error::Vulkan {
                call: "vkCreateImageView",
                result: ash::vk::Result::ERROR_UNKNOWN,
            }),
        ] {
            assert_eq!(stop.answer(), Encoded::DROPPED);
        }
        for stop in [
            NIL,
            Stop::Rt(Error::Refused(Refusal::MipmapFormat { pixel_format })),
            Stop::Rt(Error::Refused(Refusal::EmptyBuffer)),
            Stop::Rt(Error::Refused(Refusal::NoBufferAtIndex { index: 0 })),
            Stop::Rt(Error::Refused(Refusal::TextureRegion { level, slice })),
            Stop::Rt(Error::Refused(Refusal::IndirectArgumentsPastEnd {
                offset: 8,
                length: 16,
                needed: 12,
            })),
            Stop::Rt(Error::Quiesced),
        ] {
            assert_eq!(stop.answer(), Encoded::REFUSED);
        }
    }

    /// A 1D copy of height 0 is one row, as Metal reads a 1D texture's height of 0 as 1; a 2D
    /// copy of height 0 copies nothing, and so reaches no byte.
    #[test]
    fn a_1d_copy_of_height_0_reaches_one_row() {
        let r8 = rt::PixelFormat::R8Unorm;
        for texture_type in [rt::TextureType::Type1D, rt::TextureType::Type1DArray] {
            let ranges = ranges_of((texture_type, r8), [16, 0, 1], (100, 0, 0), NONE);
            assert_eq!(ranges, Some(vec![(100, 116)]), "{texture_type:?}");
        }
        let ranges = ranges_of((rt::TextureType::Type2D, r8), [16, 0, 1], (100, 0, 0), NONE);
        assert_eq!(ranges, Some(vec![]));
    }

    /// Gaps inside a chunk need no separate ranges. A copy never reaches past its last row.
    #[test]
    fn a_3d_copy_joins_rows_and_images_over_small_gaps() {
        let rgba = (rt::TextureType::Type3D, rt::PixelFormat::RGBA8Unorm);
        // 4 texels of 4 bytes a row, 2 rows an image, 2 images.
        let padded = ranges_of(rgba, [4, 2, 2], (8, 32, 128), NONE);
        assert_eq!(padded, Some(vec![(8, 184)]));
        let images_padded = ranges_of(rgba, [4, 2, 2], (8, 16, 64), NONE);
        assert_eq!(images_padded, Some(vec![(8, 104)]));
        let dense = ranges_of(rgba, [4, 2, 2], (8, 16, 32), NONE);
        assert_eq!(dense, Some(vec![(8, 72)]));
        let no_depth = ranges_of(rgba, [4, 2, 0], (8, 16, 32), NONE);
        assert_eq!(
            no_depth,
            Some(vec![]),
            "a 3D copy of depth 0 copies nothing"
        );
    }

    #[test]
    fn a_whole_chunk_of_padding_separates_rows_and_images() {
        let r8 = (rt::TextureType::Type3D, rt::PixelFormat::R8Unorm);
        let chunk = CHUNK.to_u64();
        let at = chunk - 16;
        let pitch = chunk + 16;
        // The first row or image ends at a chunk boundary. Exactly one chunk fits the
        // gap at this pitch. One byte less leaves both sides of the gap consecutive.
        for (size, row, image) in [([16, 2, 1], pitch, 0), ([8, 2, 2], 8, pitch)] {
            let ranges = ranges_of(r8, size, (at, row, image), NONE);
            assert_eq!(ranges, Some(vec![(at, chunk), (2 * chunk, 2 * chunk + 16)]));
        }
        let joined = Some(vec![(at, 2 * chunk + 15)]);
        assert_eq!(ranges_of(r8, [16, 2, 1], (at, pitch - 1, 0), NONE), joined);
        assert_eq!(ranges_of(r8, [8, 2, 2], (at, 8, pitch - 1), NONE), joined);
    }

    /// A compressed format's copy reaches whole blocks: at a mip's edge, a region not a
    /// multiple of the block covers each block it reaches, rows of blocks `per_row` apart.
    #[test]
    fn a_compressed_copy_reaches_whole_blocks_at_an_edge() {
        let bc1 = (rt::TextureType::Type2D, rt::PixelFormat::BC1RGBA);
        // 6x6 texels: 2x2 blocks of 4x4 texels, 8 bytes each, 16 bytes a row of blocks.
        let padded = ranges_of(bc1, [6, 6, 1], (0, 64, 0), NONE);
        assert_eq!(padded, Some(vec![(0, 80)]));
        let dense = ranges_of(bc1, [6, 6, 1], (0, 16, 0), NONE);
        assert_eq!(dense, Some(vec![(0, 32)]));
        // A 2x2 level's one block.
        let edge = ranges_of(bc1, [2, 2, 1], (32, 8, 0), NONE);
        assert_eq!(edge, Some(vec![(32, 40)]));
    }

    /// A depth or stencil format's copy reaches its aspect's bytes a texel: 2 of `Depth16Unorm`,
    /// 4 of `Depth32Float`, 1 of `Stencil8`; of `Depth32Float_Stencil8`, 4 with the depth option
    /// and 1 with the stencil one. With no option, a format of depth and stencil both names no
    /// aspect, and gives no ranges: the copy is synced whole.
    #[test]
    fn a_depth_or_stencil_copy_reaches_its_aspect_s_bytes() {
        use rt::BlitOption::{DepthFromDepthStencil, StencilFromDepthStencil};
        use rt::PixelFormat::{Depth16Unorm, Depth32Float, Depth32FloatStencil8, Stencil8};
        let two_d = rt::TextureType::Type2D;
        // 4x2 texels, rows 64 bytes apart: each row's bytes, 4 texels' of the aspect.
        let rows = |bytes: u64| Some(vec![(0, 64 + 4 * bytes)]);
        for (format, option, bytes) in [
            (Depth16Unorm, NONE, 2),
            (Depth16Unorm, DepthFromDepthStencil, 2),
            (Depth32Float, NONE, 4),
            (Stencil8, NONE, 1),
            (Depth32FloatStencil8, DepthFromDepthStencil, 4),
            (Depth32FloatStencil8, StencilFromDepthStencil, 1),
        ] {
            let ranges = ranges_of((two_d, format), [4, 2, 1], (0, 64, 0), option);
            assert_eq!(ranges, rows(bytes), "{format:?} {option:?}");
        }
        let combined = ranges_of((two_d, Depth32FloatStencil8), [4, 2, 1], (0, 64, 0), NONE);
        assert_eq!(combined, None);
    }

    /// A multisample texture's copy reaches a unit of bytes for each sample of a texel, a colour's
    /// as a stencil's or a depth's; a colour's unit is its whole texel under a plane's option too.
    #[test]
    fn a_multisample_copy_reaches_every_sample_s_bytes() {
        use rt::BlitOption::{DepthFromDepthStencil, StencilFromDepthStencil};
        use rt::PixelFormat as Pf;
        let one = rt::TextureType::Type2D;
        let many = rt::TextureType::Type2DMultisample;
        for (format, option, unit) in [
            (Pf::Stencil8, NONE, 1),
            (Pf::Depth16Unorm, NONE, 2),
            (Pf::Depth32Float, NONE, 4),
            (Pf::Depth32FloatStencil8, DepthFromDepthStencil, 4),
            (Pf::Depth32FloatStencil8, StencilFromDepthStencil, 1),
            (Pf::R8Uint, NONE, 1),
            (Pf::RGBA8Unorm, NONE, 4),
            (Pf::RGBA8Unorm, DepthFromDepthStencil, 4),
            (Pf::RGBA8Unorm, StencilFromDepthStencil, 4),
        ] {
            for (texture_type, samples) in [(one, 1), (many, 2), (many, 4)] {
                let mut desc = rt::TextureDescriptor::new(texture_type, format, 64, 64);
                desc.sample_count = samples;
                let layout = rt::BufferLayout {
                    offset: 32,
                    bytes_per_row: 256,
                    bytes_per_image: 0,
                };
                // 8x2 texels: the first row's start to the second's end.
                let end = 32 + 256 + 8 * u64::from(samples) * unit;
                let ranges = buffer_image_ranges(&desc, [8, 2, 1], layout, option);
                let ranges: Vec<_> = ranges.expect("ranges").map(|r| (r.start, r.end)).collect();
                assert_eq!(ranges, [(32, end)], "{format:?}, {samples} samples");
            }
        }
    }

    /// Every refusal rt counted so far, under any `rt-refused-` or `rt-unbuilt-` code: what a
    /// command rt stopped counts ([`report`]).
    fn refusals() -> u64 {
        (crate::answer::counts().into_iter())
            .filter(|(c, _)| c.starts_with("rt-refused-") || c.starts_with("rt-unbuilt-"))
            .map(|(_, n)| n)
            .sum()
    }

    /// Sends `cmd` to `encoder`: its answer, which says refused exactly where rt counted a
    /// refusal for it.
    fn sent(encoder: &RtObj<RtBlitEncoder>, cmd: BlitCmd<'_, RtPlatform>) -> Encoded {
        let before = refusals();
        let answer = encoder.encode(cmd);
        let refused = refusals() - before;
        assert_eq!(
            answer.recorded(),
            refused == 0,
            "{answer:?}, with {refused} refusals counted"
        );
        answer
    }

    /// A refused copy's detail names its kind, the size copied, each texture's pixel format,
    /// size, levels, array length, sample count, texture type, usage and storage mode, as Metal
    /// numbers them, and how it was made, with its slice, level and origin, a buffer's layout,
    /// the counts of a copy of whole slices and levels, and what a copy's two textures share.
    #[test]
    fn a_refused_copy_s_detail_names_both_textures_and_places() {
        let texture = |format, samples, texture_type| CopiedTexture {
            format,
            size: [64, 32, 1],
            levels: 2,
            array_length: 1,
            samples,
            texture_type,
            usage: 0x5,
            storage: 2,
            made_as: "view",
        };
        let mut what = CopyDetail {
            source: Copied::Texture(
                texture(260, 4, 4),
                rt::TexturePlace {
                    slice: 0,
                    level: 0,
                    origin: [0, 0, 0],
                },
            ),
            size: [16, 8, 1],
            counts: None,
            destination: Copied::Texture(
                texture(260, 1, 2),
                rt::TexturePlace {
                    slice: 0,
                    level: 1,
                    origin: [4, 2, 0],
                },
            ),
            shared: Some("one image"),
        };
        assert_eq!(
            what.to_string(),
            "a texture to texture copy of 16x8x1 texels from a texture of format 260 64x32x1, 2 \
             levels, array length 1, 4 samples, type 4, usage 0x5, storage 2, view at slice 0 \
             level 0 origin (0, 0, 0) into a texture of format 260 64x32x1, 2 levels, array \
             length 1, 1 samples, type 2, usage 0x5, storage 2, view at slice 0 level 1 origin \
             (4, 2, 0); the two textures share one image"
        );
        what.counts = Some((6, 10));
        let told = what.to_string();
        let whole = "a texture to texture copy of 16x8x1 texels, 6 slices and 10 levels, from a \
                     texture of format 260 ";
        assert!(told.starts_with(whole), "{told}");
        let what = CopyDetail {
            source: Copied::Buffer(rt::BufferLayout {
                offset: 2,
                bytes_per_row: 128,
                bytes_per_image: 0,
            }),
            size: [64, 1, 1],
            counts: None,
            destination: Copied::Texture(texture(250, 1, 2), rt::TexturePlace::default()),
            shared: None,
        };
        assert_eq!(
            what.to_string(),
            "a buffer to texture copy of 64x1x1 texels from a buffer at offset 2, 128 bytes a \
             row, 0 bytes an image into a texture of format 250 64x32x1, 2 levels, array length \
             1, 1 samples, type 2, usage 0x5, storage 2, view at slice 0 level 0 origin (0, 0, 0)"
        );
    }

    /// Writes `bytes` at the start of the Shared `buffer`.
    fn write(buffer: &RtObj<RtBuffer>, bytes: &[u8]) {
        assert!(bytes.len().to_u64() <= buffer.length());
        // SAFETY: a Shared buffer's contents are mapped, at least `bytes` long.
        unsafe {
            let at = buffer.contents().as_ptr::<u8>();
            at.copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
        }
    }

    /// The first `length` bytes of the Shared or Managed `buffer`.
    fn read(buffer: &RtObj<RtBuffer>, length: usize) -> Vec<u8> {
        assert!(length.to_u64() <= buffer.length());
        // SAFETY: as `write`'s.
        unsafe { std::slice::from_raw_parts(buffer.contents().as_ptr::<u8>(), length) }.to_vec()
    }

    /// Encodes `cmds` into one blit encoder of a command buffer of `queue`, each answering
    /// refused exactly where rt counted its refusal ([`sent`]), ends it, commits the command
    /// buffer and waits for it: its status then.
    fn blit(queue: &RtObj<RtQueue>, cmds: Vec<BlitCmd<'_, RtPlatform>>) -> CommandBufferStatus {
        let made = queue.command_buffer();
        let made = made.expect("a command buffer");
        let encoder = made.blit_encoder();
        let encoder = encoder.expect("a blit encoder");
        for cmd in cmds {
            sent(&encoder, cmd).go_on();
        }
        assert_eq!(
            encoder.encode(BlitCmd::EndEncoding),
            crate::core::platform::Encoded::RECORDED
        );
        assert_eq!(made.commit(), Ok(()));
        made.wait_until_completed();
        made.status()
    }

    /// A copy of `extent` × `extent` texels between `buffer` at `offset`, rows tight, and the
    /// texture's `slice` and `level`: into the texture where `up`, else out of it.
    fn copy<'a>(
        up: bool,
        (buffer, offset): (&'a RtObj<RtBuffer>, u64),
        (texture, slice, level): (&'a RtObj<RtTexture>, u64, u64),
        extent: u64,
    ) -> BlitCmd<'a, RtPlatform> {
        let (row, size) = (4 * extent, MtlSize::new(extent, extent, 1));
        let origin = MtlOrigin::default();
        if up {
            BlitCmd::CopyBufferToTexture {
                source_buffer: Some(buffer),
                source_offset: offset,
                source_bytes_per_row: row,
                source_bytes_per_image: row * extent,
                source_size: size,
                destination_texture: Some(texture),
                destination_slice: slice,
                destination_level: level,
                destination_origin: origin,
                options: None,
            }
        } else {
            BlitCmd::CopyTextureToBuffer {
                source_texture: Some(texture),
                source_slice: slice,
                source_level: level,
                source_origin: origin,
                source_size: size,
                destination_buffer: Some(buffer),
                destination_offset: offset,
                destination_bytes_per_row: row,
                destination_bytes_per_image: row * extent,
                options: None,
            }
        }
    }

    /// A copy of `counts` slices and levels, whole, of `source` from `from` (slice, level) into
    /// `destination` from `to`.
    fn slices<'a>(
        (source, from): (&'a RtObj<RtTexture>, (u64, u64)),
        (destination, to): (&'a RtObj<RtTexture>, (u64, u64)),
        counts: (u64, u64),
    ) -> BlitCmd<'a, RtPlatform> {
        BlitCmd::CopyTextureSlices {
            source_texture: source,
            source_slice: from.0,
            source_level: from.1,
            destination_texture: destination,
            destination_slice: to.0,
            destination_level: to.1,
            slice_count: counts.0,
            level_count: counts.1,
        }
    }

    /// A copy of the 4 x 4 texels of level 0 and slice 0 of `texture`'s plane that `options` names
    /// between it and `buffer`, rows `row` bytes apart: into the texture where `up`, else out of
    /// it.
    fn plane<'a>(
        up: bool,
        buffer: &'a RtObj<RtBuffer>,
        texture: &'a RtObj<RtTexture>,
        (row, options): (u64, u64),
    ) -> BlitCmd<'a, RtPlatform> {
        let (size, origin) = (MtlSize::new(4, 4, 1), MtlOrigin::default());
        if up {
            BlitCmd::CopyBufferToTexture {
                source_buffer: Some(buffer),
                source_offset: 0,
                source_bytes_per_row: row,
                source_bytes_per_image: row * 4,
                source_size: size,
                destination_texture: Some(texture),
                destination_slice: 0,
                destination_level: 0,
                destination_origin: origin,
                options: Some(options),
            }
        } else {
            BlitCmd::CopyTextureToBuffer {
                source_texture: Some(texture),
                source_slice: 0,
                source_level: 0,
                source_origin: origin,
                source_size: size,
                destination_buffer: Some(buffer),
                destination_offset: 0,
                destination_bytes_per_row: row,
                destination_bytes_per_image: row * 4,
                options: Some(options),
            }
        }
    }

    /// Copies between a buffer and a `Depth32Float_Stencil8` texture of one plane's blit option
    /// move that plane alone: after a pass clears the depth to 0.25 and the stencil to 0x5a, the
    /// depth reads back as 0.25, 4 bytes a texel, and the stencil as 0x5a, 1 byte a texel; a
    /// stencil written from a buffer reads back as written, the depth unchanged. A copy of
    /// `MTLBlitOptionRowLinearPVRTC`, which names no plane of the two, is rt's gap, and one of both
    /// planes unbuilt, each counted and copying nothing.
    #[test]
    fn plane_copies_on_vulkan() {
        use crate::core::platform::render::{RenderCmd, RenderEncoder as _};
        use crate::core::platform::values::{AttachmentDesc, RenderPassDesc};
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let done = CommandBufferStatus::COMPLETED;
        let (gap, unbuilt) = (RtRefusal::Gap.code(), Unbuilt::Blit.code());
        let before = (counted(gap), counted(unbuilt));
        let buffer = |bytes: &[u8]| {
            let made = device.new_buffer_of_length(bytes.len().to_u64(), 0);
            let made = made.expect("a buffer");
            write(&made, bytes);
            made
        };
        // `Depth32Float_Stencil8`, render target usage, Private.
        let both = device.new_texture(&platform.texture_descriptor(&TextureDesc {
            pixel_format: 260,
            width: 4,
            height: 4,
            usage: 4,
            resource_options: Some(0x20),
            ..TextureDesc::default()
        }));
        let both = both.expect("a texture");
        let (depth, stencil) = (
            (16, DEPTH_FROM_DEPTH_STENCIL),
            (4, STENCIL_FROM_DEPTH_STENCIL),
        );

        // A pass that clears and stores both planes.
        let pass = RenderPassDesc {
            depth: Some(AttachmentDesc {
                store_action: 1,
                clear: 0.25,
                ..AttachmentDesc::depth(&both)
            }),
            stencil: Some(AttachmentDesc {
                store_action: 1,
                clear: 0x5a,
                ..AttachmentDesc::stencil(&both)
            }),
            ..RenderPassDesc::default()
        };
        let made = queue.command_buffer();
        let made = made.expect("a command buffer");
        let encoder = made.render_encoder(&pass);
        let encoder = encoder.expect("a render encoder");
        assert_eq!(
            encoder.encode(RenderCmd::EndEncoding),
            crate::core::platform::Encoded::RECORDED
        );
        assert_eq!(made.commit(), Ok(()));
        made.wait_until_completed();
        assert_eq!(made.status(), done);

        // Each plane out, into bytes no copy writes but its own.
        let quarter: Vec<u8> = (0..16).flat_map(|_| 0.25f32.to_le_bytes()).collect();
        let (depth_out, stencil_out) = (buffer(&[0xee; 64]), buffer(&[0xee; 16]));
        let cmds = vec![
            plane(false, &depth_out, &both, depth),
            plane(false, &stencil_out, &both, stencil),
        ];
        assert_eq!(blit(&queue, cmds), done);
        assert_eq!(read(&depth_out, 64), quarter);
        assert_eq!(read(&stencil_out, 16), [0x5a; 16]);

        // A stencil in, then both planes out again.
        let written: Vec<u8> = (0..16).map(|i| 0x10 + i * 0x0b).collect();
        let stencil_in = buffer(&written);
        let (depth_out, stencil_out) = (buffer(&[0xee; 64]), buffer(&[0xee; 16]));
        let cmds = vec![
            plane(true, &stencil_in, &both, stencil),
            plane(false, &depth_out, &both, depth),
            plane(false, &stencil_out, &both, stencil),
        ];
        assert_eq!(blit(&queue, cmds), done);
        assert_eq!(read(&depth_out, 64), quarter);
        assert_eq!(read(&stencil_out, 16), written);
        assert_eq!((counted(gap), counted(unbuilt)), before);

        // A depth in, the device's copy into the depth plane (a value within [0, 1] kept exactly
        // on every device); then PVRTC rows and both planes: not copied, counted.
        let half: Vec<u8> = (0..16).flat_map(|_| 0.5f32.to_le_bytes()).collect();
        let depth_in = buffer(&half);
        let (depth_out, stencil_out) = (buffer(&[0xee; 64]), buffer(&[0xee; 16]));
        let cmds = vec![
            plane(true, &depth_in, &both, depth),
            plane(true, &stencil_in, &both, (4, ROW_LINEAR_PVRTC)),
            plane(
                true,
                &stencil_in,
                &both,
                (4, DEPTH_FROM_DEPTH_STENCIL | STENCIL_FROM_DEPTH_STENCIL),
            ),
            plane(false, &depth_out, &both, depth),
            plane(false, &stencil_out, &both, stencil),
        ];
        assert_eq!(blit(&queue, cmds), done);
        assert_eq!(read(&depth_out, 64), half);
        assert_eq!(read(&stencil_out, 16), written);
        assert_eq!(
            (counted(gap), counted(unbuilt)),
            (before.0 + 1, before.1 + 1)
        );
    }

    /// A PVRTC texture's blocks go from a buffer into a level and out of it again row by row, with
    /// `MTLBlitOptionRowLinearPVRTC` and without it, whole levels and a part of one, in a format of
    /// 2 and one of 4 bits a texel. Nothing is refused.
    #[test]
    fn a_pvrtc_texture_s_blocks_copy_in_and_out_by_rows_on_vulkan() {
        const SIDE: u64 = 32;
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let done = CommandBufferStatus::COMPLETED;
        let before = refusals();
        // `PVRTC_RGB_2BPP`, of blocks of 8 x 4 texels, and `PVRTC_RGBA_4BPP_sRGB`, of 4 x 4.
        for (pixel_format, wide) in [(160, 8), (167, 4)] {
            let texture = device.new_texture(&platform.texture_descriptor(&TextureDesc {
                pixel_format,
                width: SIDE,
                height: SIDE,
                mipmap_level_count: 2,
                resource_options: Some(0x20),
                ..TextureDesc::default()
            }));
            let texture = texture.expect("a PVRTC texture");
            // Between `buffer` at 0, rows of blocks `row` bytes apart, and `size` texels at
            // `origin` of `level`.
            let moved = |up: bool,
                         buffer: &RtObj<RtBuffer>,
                         (level, origin, size): (u64, [u64; 2], [u64; 2]),
                         row: u64,
                         options: Option<u64>| {
                let origin = MtlOrigin {
                    x: origin[0],
                    y: origin[1],
                    z: 0,
                };
                let size = MtlSize::new(size[0], size[1], 1);
                let image = row * size.height / 4;
                let cmd = if up {
                    BlitCmd::CopyBufferToTexture {
                        source_buffer: Some(buffer),
                        source_offset: 0,
                        source_bytes_per_row: row,
                        source_bytes_per_image: image,
                        source_size: size,
                        destination_texture: Some(&texture),
                        destination_slice: 0,
                        destination_level: level,
                        destination_origin: origin,
                        options,
                    }
                } else {
                    BlitCmd::CopyTextureToBuffer {
                        source_texture: Some(&texture),
                        source_slice: 0,
                        source_level: level,
                        source_origin: origin,
                        source_size: size,
                        destination_buffer: Some(buffer),
                        destination_offset: 0,
                        destination_bytes_per_row: row,
                        destination_bytes_per_image: image,
                        options,
                    }
                };
                assert_eq!(blit(&queue, vec![cmd]), done);
            };
            let buffer = |bytes: &[u8]| {
                let made = device.new_buffer_of_length(bytes.len().to_u64(), 0);
                let made = made.expect("a buffer");
                write(&made, bytes);
                made
            };
            let linear = Some(ROW_LINEAR_PVRTC);
            for (level, side) in [(0, SIDE), (1, SIDE / 2)] {
                let row = side / wide * 8;
                let length = usize::try_from(row * side / 4).expect("a small level");
                let blocks: Vec<u8> = (0..length).map(|i| (i * 37 + 11) as u8).collect();
                let whole = (level, [0, 0], [side, side]);
                for (into, out) in [(linear, None), (None, linear)] {
                    moved(true, &buffer(&vec![0; length]), whole, row, None);
                    moved(true, &buffer(&blocks), whole, row, into);
                    let read_back = buffer(&vec![0xee; length]);
                    moved(false, &read_back, whole, row, out);
                    assert_eq!(
                        read(&read_back, length),
                        blocks,
                        "{pixel_format}, level {level}"
                    );
                }
            }
            // The two blocks from block (1, 2) of level 0 on, each in a row of its own.
            let part = (0, [wide, 8], [wide, 8]);
            let two: Vec<u8> = (0..16).map(|i| 0xa0 + i).collect();
            moved(true, &buffer(&two), part, 8, linear);
            let read_back = buffer(&[0xee; 16]);
            moved(false, &read_back, part, 8, linear);
            assert_eq!(read(&read_back, 16), two, "{pixel_format}, a part");
        }
        assert_eq!(refusals(), before);
    }

    /// A buffer's bytes go into the samples of a multisampled `R8Uint` texture and out of them, at
    /// 2 and 4 samples where the device makes the texture, as Chess copies a stencil through one: a
    /// kernel reads sample `s` of texel `x` of a row as byte `x * n + s` of the buffer's, and the
    /// copy out writes the bytes back between rows it leaves as they were. A plane's option moves
    /// the colour all the same, of a texture of one sample too. Nothing is refused.
    #[test]
    fn a_multisampled_colour_s_samples_copy_in_and_out_on_vulkan() {
        use crate::core::platform::compute::{ComputeCmd, ComputeEncoder as _};
        use crate::core::platform::resource::Library as _;
        const SAMPLES: &[u8] = include_bytes!("../../../../tests/shaders/compute_samples.metallib");
        const SIDE: usize = 4;
        /// The bytes between two rows of the buffers.
        const PAD: usize = 8;
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let done = CommandBufferStatus::COMPLETED;
        let library = device.new_library(SAMPLES).expect("a metallib");
        let function = library.expect("a library").new_function("read_samples");
        let function = function.expect("a function of the table");
        let state = device.new_compute_pipeline_state_for_function(Some(&function));
        let state = state.expect("a compute state").expect("a compute state");
        let before = refusals();
        let made: Vec<usize> = ([1usize, 2, 4].into_iter())
            .filter(|&n| {
                (device.rt()).supports_texture_sample_count(n.try_into().expect("a count"))
            })
            .collect();
        assert!(
            made.contains(&4),
            "every device makes textures of 4 samples: {made:?}"
        );
        for n in made {
            // `R8Uint`, `MTLTextureType2DMultisample` past one sample, `ShaderRead` and
            // `RenderTarget`, Private.
            let texture = device.new_texture(&platform.texture_descriptor(&TextureDesc {
                texture_type: if n > 1 { 4 } else { 2 },
                pixel_format: 13,
                width: SIDE.to_u64(),
                height: SIDE.to_u64(),
                sample_count: n.to_u64(),
                usage: 5,
                resource_options: Some(0x20),
                ..TextureDesc::default()
            }));
            let texture = texture.expect("a texture");
            let row = SIDE * n + PAD;
            for (seed, option) in [
                (3u8, 0),
                (90, DEPTH_FROM_DEPTH_STENCIL),
                (170, STENCIL_FROM_DEPTH_STENCIL),
            ] {
                let byte = |at: usize| seed.wrapping_add(at.to_le_bytes()[0].wrapping_mul(37));
                let given: Vec<u8> = (0..row * SIDE).map(byte).collect();
                let buffer = |bytes: &[u8]| {
                    let made = device.new_buffer_of_length(bytes.len().to_u64(), 0);
                    let made = made.expect("a buffer");
                    write(&made, bytes);
                    made
                };
                let (into, out) = (buffer(&given), buffer(&vec![0xee; row * SIDE]));
                let cmds = vec![
                    plane(true, &into, &texture, (row.to_u64(), option)),
                    plane(false, &out, &texture, (row.to_u64(), option)),
                ];
                assert_eq!(blit(&queue, cmds), done);
                let kept = |at: usize| if at % row < SIDE * n { given[at] } else { 0xee };
                let expected: Vec<u8> = (0..row * SIDE).map(kept).collect();
                assert_eq!(
                    read(&out, row * SIDE),
                    expected,
                    "{n} samples, option {option}"
                );
                if n == 1 {
                    continue;
                }
                let words = buffer(&vec![0; 4 * SIDE * SIDE * n]);
                let commands = queue.command_buffer().expect("a command buffer");
                let encoder = commands.compute_encoder().expect("a compute encoder");
                for cmd in [
                    ComputeCmd::SetComputePipelineState {
                        state: Some(&state),
                    },
                    ComputeCmd::SetTexture {
                        texture: Some(&texture),
                        index: 0,
                    },
                    ComputeCmd::SetBuffers {
                        buffers: &[Some(&words)],
                        offsets: &[0],
                        range: NsRange::new(0, 1),
                    },
                    ComputeCmd::DispatchThreads {
                        threads_per_grid: MtlSize::new(SIDE.to_u64(), SIDE.to_u64(), n.to_u64()),
                        threads_per_threadgroup: MtlSize::new(SIDE.to_u64(), 1, 1),
                    },
                    ComputeCmd::EndEncoding,
                ] {
                    assert_eq!(encoder.encode(cmd), Encoded::RECORDED);
                }
                assert_eq!(commands.commit(), Ok(()));
                commands.wait_until_completed();
                assert_eq!(commands.status(), done);
                let samples: Vec<u8> = (0..SIDE * SIDE * n)
                    .flat_map(|at| {
                        u32::from(given[at / (SIDE * n) * row + at % (SIDE * n)]).to_le_bytes()
                    })
                    .collect();
                assert_eq!(
                    read(&words, samples.len()),
                    samples,
                    "{n} samples, option {option}"
                );
            }
        }
        assert_eq!(refusals(), before);
    }

    /// The planes of a surface whose rows have no padding go into textures and out of them byte for
    /// byte, as the host fills and writes back the textures over its device cache (design.md,
    /// "Every surface cached"): a `420v` surface of 356 x 356, its rows 356 bytes apart, no
    /// multiple of 16.
    #[test]
    fn unpadded_planes_copy_in_and_out_on_vulkan() {
        const SIDE: u64 = 356;
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let luma = SIDE * SIDE;
        let length = luma + luma / 2;
        let bytes: Vec<u8> = (0..length)
            .map(|at| at.to_le_bytes()[0] ^ (at / SIDE).to_le_bytes()[0])
            .collect();
        let buffer = |bytes: &[u8]| {
            let made = device.new_buffer_of_length(length, 0).expect("a buffer");
            write(&made, bytes);
            made
        };
        let (cache, out) = (buffer(&bytes), buffer(&vec![0; length.to_usize()]));
        // `R8Unorm` over plane 0, `RG8Unorm` over plane 1: ShaderRead, Private.
        let planes = [(10, SIDE, 0), (30, SIDE / 2, luma)].map(|(format, side, offset)| {
            let made = device.new_texture(&platform.texture_descriptor(&TextureDesc {
                pixel_format: format,
                width: side,
                height: side,
                usage: 1,
                resource_options: Some(0x20),
                ..TextureDesc::default()
            }));
            (made.expect("a texture"), side, offset)
        });
        let mut cmds = Vec::new();
        for (texture, side, offset) in &planes {
            let (size, origin) = (MtlSize::new(*side, *side, 1), MtlOrigin::default());
            cmds.push(BlitCmd::CopyBufferToTexture {
                source_buffer: Some(&cache),
                source_offset: *offset,
                source_bytes_per_row: SIDE,
                source_bytes_per_image: SIDE * side,
                source_size: size,
                destination_texture: Some(texture),
                destination_slice: 0,
                destination_level: 0,
                destination_origin: origin,
                options: None,
            });
            cmds.push(BlitCmd::CopyTextureToBuffer {
                source_texture: Some(texture),
                source_slice: 0,
                source_level: 0,
                source_origin: origin,
                source_size: size,
                destination_buffer: Some(&out),
                destination_offset: *offset,
                destination_bytes_per_row: SIDE,
                destination_bytes_per_image: SIDE * side,
                options: None,
            });
        }
        assert_eq!(blit(&queue, cmds), CommandBufferStatus::COMPLETED);
        let back = read(&out, length.to_usize());
        let wrong = (back.iter().zip(&bytes)).position(|(b, a)| b != a);
        assert_eq!(wrong, None, "the first byte that differs");
    }

    /// Blits on the GPU the test holds: buffer fills, a pattern of one byte value among them,
    /// and copies, one at an offset and a size that are not multiples of 4, which Metal copies;
    /// a buffer to a texture and back, a region of it to another texture, through the plain and
    /// options forms; whole slices and levels of a 2D array, each level's whole extent; mipmaps;
    /// a Managed buffer filled on the GPU and synchronized, and a Managed texture's
    /// synchronizes; optimizes; fences between two encoders. Each encodes nothing, counted: a
    /// blit option of no plane, a nil argument, a second encoder while one is open and a command
    /// after `endEncoding`.
    #[test]
    fn blits_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let buffer = |length: u64, options: u64| {
            let made = device.new_buffer_of_length(length, options);
            made.expect("a buffer")
        };
        let texture = |desc: &TextureDesc| -> RtObj<RtTexture> {
            let made = device.new_texture(&platform.texture_descriptor(desc));
            made.expect("a texture")
        };
        let done = CommandBufferStatus::COMPLETED;
        let metal = RtRefusal::Refused.code();
        let unbuilt = Unbuilt::Blit.code();

        // Buffers.
        let (a, b) = (buffer(256, 0), buffer(256, 0));
        let cmds = vec![
            BlitCmd::FillBuffer {
                buffer: &a,
                range: NsRange::new(0, 256),
                value: 0x5a,
            },
            BlitCmd::CopyBufferToBuffer {
                source_buffer: Some(&a),
                source_offset: 0,
                destination_buffer: Some(&b),
                destination_offset: 16,
                size: 128,
            },
            BlitCmd::FillBuffer {
                buffer: &a,
                range: NsRange::new(0, 64),
                value: 0x11,
            },
        ];
        assert_eq!(blit(&queue, cmds), done);
        let mut copied = vec![0; 256];
        copied[16..144].fill(0x5a);
        assert_eq!(read(&b, 256), copied);
        let mut filled = vec![0x5a; 256];
        filled[..64].fill(0x11);
        assert_eq!(read(&a, 256), filled);

        // An offset and a size that are not multiples of 4: Metal copies them.
        let cmds = vec![BlitCmd::CopyBufferToBuffer {
            source_buffer: Some(&a),
            source_offset: 1,
            destination_buffer: Some(&b),
            destination_offset: 0,
            size: 3,
        }];
        assert_eq!(blit(&queue, cmds), done);
        copied[..3].fill(0x11);
        assert_eq!(read(&b, 256), copied);

        // A buffer to a texture and back; a region of it to another texture.
        let small = TextureDesc {
            width: 4,
            height: 4,
            resource_options: Some(0x20),
            ..TextureDesc::default()
        };
        let (t, u) = (texture(&small), texture(&small));
        let texels: Vec<u8> = (0..64).collect();
        let (up, down, corner) = (buffer(64, 0), buffer(64, 0), buffer(16, 0));
        write(&up, &texels);
        let cmds = vec![
            copy(true, (&up, 0), (&t, 0, 0), 4),
            copy(false, (&down, 0), (&t, 0, 0), 4),
            BlitCmd::CopyTextureRegion {
                source_texture: &t,
                source_slice: 0,
                source_level: 0,
                source_origin: MtlOrigin::new(1, 1, 0),
                source_size: MtlSize::new(2, 2, 1),
                destination_texture: &u,
                destination_slice: 0,
                destination_level: 0,
                destination_origin: MtlOrigin::default(),
            },
            BlitCmd::CopyTextureToBuffer {
                source_texture: Some(&u),
                source_slice: 0,
                source_level: 0,
                source_origin: MtlOrigin::default(),
                source_size: MtlSize::new(2, 2, 1),
                destination_buffer: Some(&corner),
                destination_offset: 0,
                destination_bytes_per_row: 8,
                destination_bytes_per_image: 16,
                options: Some(0),
            },
        ];
        assert_eq!(blit(&queue, cmds), done);
        assert_eq!(read(&down, 64), texels);
        let texel = |x: usize, y: usize| texels[(y * 4 + x) * 4..][..4].to_vec();
        let region = [texel(1, 1), texel(2, 1), texel(1, 2), texel(2, 2)].concat();
        assert_eq!(read(&corner, 16), region);

        // Whole slices and levels of a 2D array.
        let array = TextureDesc {
            texture_type: 3,
            array_length: 2,
            mipmap_level_count: 2,
            ..small
        };
        let (from, into) = (texture(&array), texture(&array));
        let places = [(0, 0, 4), (0, 1, 2), (1, 0, 4), (1, 1, 2)];
        let (staged, back) = (buffer(256, 0), buffer(256, 0));
        let mut bytes = vec![0; 256];
        for (at, &(slice, level, extent)) in places.iter().enumerate() {
            let value = u8::try_from(0x10 * slice + level + 1).expect("a byte");
            bytes[at * 64..][..(4 * extent * extent).to_usize()].fill(value);
        }
        write(&staged, &bytes);
        let mut cmds = Vec::new();
        for (at, &(slice, level, extent)) in places.iter().enumerate() {
            let offset = 64 * at.to_u64();
            cmds.push(copy(true, (&staged, offset), (&from, slice, level), extent));
        }
        cmds.push(slices((&from, (0, 0)), (&into, (0, 0)), (2, 2)));
        for (at, &(slice, level, extent)) in places.iter().enumerate() {
            let offset = 64 * at.to_u64();
            cmds.push(copy(false, (&back, offset), (&into, slice, level), extent));
        }
        assert_eq!(blit(&queue, cmds), done);
        assert_eq!(read(&back, 256), bytes);

        // Mipmaps of a level of one colour: every level that colour.
        let mipped = texture(&TextureDesc {
            mipmap_level_count: 3,
            ..small
        });
        let (grey, last) = (buffer(64, 0), buffer(4, 0));
        write(&grey, &[0x80; 64]);
        let cmds = vec![
            copy(true, (&grey, 0), (&mipped, 0, 0), 4),
            BlitCmd::GenerateMipmaps {
                texture: Some(&mipped),
            },
            copy(false, (&last, 0), (&mipped, 0, 2), 1),
        ];
        assert_eq!(blit(&queue, cmds), done);
        assert_eq!(read(&last, 4), [0x80; 4]);

        // Synchronizes, optimizes and invalidates.
        let managed = buffer(64, 0x10);
        let kept = texture(&TextureDesc {
            resource_options: Some(0x10),
            ..small
        });
        let before = counted(metal);
        let cmds = vec![
            BlitCmd::FillBuffer {
                buffer: &managed,
                range: NsRange::new(0, 64),
                value: 0x77,
            },
            BlitCmd::SynchronizeResource {
                resource: Some(ResourceRef::Buffer(&managed)),
            },
            BlitCmd::SynchronizeResource {
                resource: Some(ResourceRef::Texture(&kept)),
            },
            BlitCmd::SynchronizeTexture {
                texture: &kept,
                slice: 0,
                level: 0,
            },
            BlitCmd::SynchronizeResource { resource: None },
        ];
        assert_eq!(blit(&queue, cmds), done);
        assert_eq!(read(&managed, 64), [0x77; 64]);
        assert_eq!(counted(metal), before);

        // A slice and a level the texture lacks, rt's refusals, and a slice past rt's 32 bits,
        // Metal's; none fails the command buffer.
        let ours = counted(RtRefusal::Ours.code());
        let lacking =
            [(1, 0), (0, 1), (1 << 32, 0)].map(|(slice, level)| BlitCmd::SynchronizeTexture {
                texture: &kept,
                slice,
                level,
            });
        assert_eq!(blit(&queue, lacking.into()), done);
        assert_eq!(counted(RtRefusal::Ours.code()), ours + 2);
        assert_eq!(counted(metal), before + 1);

        // What encodes nothing: the bytes stay as they were.
        let before = [counted(metal), counted(unbuilt)];
        let cmds = vec![
            BlitCmd::CopyBufferToTexture {
                source_buffer: Some(&a),
                source_offset: 0,
                source_bytes_per_row: 16,
                source_bytes_per_image: 64,
                source_size: MtlSize::new(4, 4, 1),
                destination_texture: Some(&t),
                destination_slice: 0,
                destination_level: 0,
                destination_origin: MtlOrigin::default(),
                options: Some(DEPTH_FROM_DEPTH_STENCIL | STENCIL_FROM_DEPTH_STENCIL),
            },
            BlitCmd::CopyBufferToTexture {
                source_buffer: None,
                source_offset: 0,
                source_bytes_per_row: 16,
                source_bytes_per_image: 64,
                source_size: MtlSize::new(4, 4, 1),
                destination_texture: Some(&t),
                destination_slice: 0,
                destination_level: 0,
                destination_origin: MtlOrigin::default(),
                options: Some(0),
            },
            BlitCmd::GenerateMipmaps { texture: None },
            copy(false, (&down, 0), (&t, 0, 0), 4),
        ];
        assert_eq!(blit(&queue, cmds), done);
        assert_eq!((read(&a, 256), read(&b, 256)), (filled, copied));
        assert_eq!(read(&down, 64), texels);
        let after = [counted(metal), counted(unbuilt)];
        assert_eq!(after, [before[0] + 2, before[1] + 1]);

        // Fences between two encoders; a second encoder while one is open, and a command
        // after `endEncoding`.
        let fence = device.new_fence();
        let fence = fence.expect("a fence");
        let made = queue.command_buffer();
        let made = made.expect("a command buffer");
        let before = counted(metal);
        for cmd in [
            BlitCmd::UpdateFence { fence: &fence },
            BlitCmd::WaitForFence { fence: &fence },
        ] {
            let encoder = made.blit_encoder();
            let encoder = encoder.expect("a blit encoder");
            assert!(made.blit_encoder().is_none());
            assert_eq!(
                encoder.encode(cmd),
                crate::core::platform::Encoded::RECORDED
            );
            assert_eq!(
                encoder.encode(BlitCmd::EndEncoding),
                crate::core::platform::Encoded::RECORDED
            );
            // A command after `endEncoding`: Metal's refusal.
            assert_eq!(sent(&encoder, BlitCmd::EndEncoding), Encoded::REFUSED);
        }
        assert_eq!(counted(metal), before + 4);
        assert_eq!(made.commit(), Ok(()));
        made.wait_until_completed();
        assert_eq!(made.status(), done);
    }

    /// A copy of a mipmapped cube's six faces and ten levels into another takes at most two
    /// barriers, one before it and one after, where a copy of each level of each face took two
    /// of its own; every level of every face arrives.
    #[test]
    fn a_cube_s_faces_and_levels_copy_between_two_barriers_on_vulkan() {
        const FACES: u64 = 6;
        const LEVELS: u64 = 10;
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let buffer = |length: u64| {
            let made = device.new_buffer_of_length(length, 0);
            made.expect("a buffer")
        };
        let cube = || {
            let made = device.new_texture(&platform.texture_descriptor(&TextureDesc {
                texture_type: 5,
                width: 512,
                height: 512,
                mipmap_level_count: LEVELS,
                resource_options: Some(0x20),
                ..TextureDesc::default()
            }));
            made.expect("a cube")
        };
        let (from, into) = (cube(), cube());
        // Each level of each face, one colour of its own, at its offset in the buffers.
        let mut bytes = Vec::new();
        let mut places = Vec::new();
        for face in 0..FACES {
            for level in 0..LEVELS {
                let extent = 512_u64 >> level;
                places.push((bytes.len().to_u64(), face, level, extent));
                let value = u8::try_from(LEVELS * face + level + 1).expect("a byte");
                let end = bytes.len() + (4 * extent * extent).to_usize();
                bytes.resize(end, value);
            }
        }
        let (up, down) = (buffer(bytes.len().to_u64()), buffer(bytes.len().to_u64()));
        write(&up, &bytes);
        let done = CommandBufferStatus::COMPLETED;
        let filled = (places.iter())
            .map(|&(at, face, level, extent)| copy(true, (&up, at), (&from, face, level), extent));
        assert_eq!(blit(&queue, filled.collect()), done);

        let barriers = || device.rt().counters().metrics().blit_barriers;
        let before = barriers();
        let whole = slices((&from, (0, 0)), (&into, (0, 0)), (FACES, LEVELS));
        assert_eq!(blit(&queue, vec![whole]), done);
        let took = barriers() - before;
        assert!((1..=2).contains(&took), "{took} barriers");

        let read_back = (places.iter()).map(|&(at, face, level, extent)| {
            copy(false, (&down, at), (&into, face, level), extent)
        });
        assert_eq!(blit(&queue, read_back.collect()), done);
        assert!(
            read(&down, bytes.len()) == bytes,
            "a level of a face differs"
        );
    }

    /// A copy of whole slices and levels is one copy, as Metal's is. One that names a slice or a
    /// level past a texture's, or past a `u32`, is refused and copies none of those it could, as
    /// Metal's validation stops the call whole, and so is one that pairs levels of two sizes,
    /// counted under a code of its own. Slices of a texture onto its next ones each take
    /// what their source held before the call, as an Apple M3 Max leaves them, not what the call
    /// wrote there.
    #[test]
    fn a_copy_of_slices_is_whole_or_none_and_reads_before_it_writes_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let buffer = |length: u64| {
            let made = device.new_buffer_of_length(length, 0);
            made.expect("a buffer")
        };
        // An array of three slices of 4 x 4 texels and two levels.
        let array = || {
            let made = device.new_texture(&platform.texture_descriptor(&TextureDesc {
                texture_type: 3,
                width: 4,
                height: 4,
                array_length: 3,
                mipmap_level_count: 2,
                resource_options: Some(0x20),
                ..TextureDesc::default()
            }));
            made.expect("a texture")
        };
        let (from, into) = (array(), array());
        let (up, down) = (buffer(3 * 64), buffer(3 * 64));
        let first_levels = |up: bool, buffer, texture| -> Vec<_> {
            let slice = |s| copy(up, (buffer, 64 * s), (texture, s, 0), 4);
            (0..3).map(slice).collect()
        };
        let done = CommandBufferStatus::COMPLETED;
        write(&up, &[0x77; 3 * 64]);
        assert_eq!(blit(&queue, first_levels(true, &up, &into)), done);
        let texels = [[0x11; 64], [0x22; 64], [0x33; 64]].concat();
        write(&up, &texels);
        assert_eq!(blit(&queue, first_levels(true, &up, &from)), done);

        let refused = counted(RtRefusal::Ours.code());
        let past = vec![
            slices((&from, (0, 0)), (&into, (0, 0)), (3, 3)),
            slices((&from, (0, 0)), (&into, (1, 0)), (3, 1)),
            slices((&from, (0, 0)), (&into, (0, 0)), (1, u64::from(u32::MAX))),
            slices((&from, (u64::from(u32::MAX), 0)), (&into, (0, 0)), (1, 1)),
        ];
        let asked = past.len().to_u64();
        assert_eq!(blit(&queue, past), done);
        assert_eq!(counted(RtRefusal::Ours.code()), refused + asked);
        assert_eq!(blit(&queue, first_levels(false, &down, &into)), done);
        assert_eq!(read(&down, 3 * 64), [0x77; 3 * 64]);
        // Two levels of different sizes, 2 x 2 and 4 x 4 texels: refused under a code of its own.
        let sizes = counted(COPY_LEVEL_SIZES);
        let two_sizes = slices((&from, (0, 1)), (&into, (0, 0)), (3, 1));
        assert_eq!(blit(&queue, vec![two_sizes]), done);
        assert_eq!(counted(COPY_LEVEL_SIZES), sizes + 1);
        assert_eq!(counted(RtRefusal::Ours.code()), refused + asked);
        assert_eq!(blit(&queue, first_levels(false, &down, &into)), done);
        assert_eq!(read(&down, 3 * 64), [0x77; 3 * 64]);

        let onto_its_next = slices((&from, (0, 0)), (&from, (1, 0)), (2, 1));
        assert_eq!(blit(&queue, vec![onto_its_next]), done);
        assert_eq!(blit(&queue, first_levels(false, &down, &from)), done);
        let moved = [[0x11; 64], [0x11; 64], [0x22; 64]].concat();
        assert_eq!(read(&down, 3 * 64), moved);
    }

    /// A copy between two textures that starts inside the destination and ends past its edge lands
    /// the texels inside it and changes no other, as plain Metal does; macOS's viewer of High
    /// Performance Screen Sharing lays its last strip so. One past the source's edge is refused, and
    /// copies nothing.
    #[test]
    fn a_copy_past_the_destination_s_edge_lands_the_texels_inside_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let texture = || {
            let made = device.new_texture(&platform.texture_descriptor(&TextureDesc {
                width: 4,
                height: 4,
                resource_options: Some(0x20),
                ..TextureDesc::default()
            }));
            made.expect("a texture")
        };
        let (from, into) = (texture(), texture());
        let buffer = || device.new_buffer_of_length(64, 0).expect("a buffer");
        let (up, down) = (buffer(), buffer());
        let done = CommandBufferStatus::COMPLETED;
        let rows = |rows: [u8; 4]| rows.map(|row| [row; 16]).concat();
        write(&up, &rows([1, 2, 3, 4]));
        assert_eq!(
            blit(&queue, vec![copy(true, (&up, 0), (&from, 0, 0), 4)]),
            done
        );
        write(&up, &rows([0x77; 4]));
        assert_eq!(
            blit(&queue, vec![copy(true, (&up, 0), (&into, 0, 0), 4)]),
            done
        );

        // Three rows from row `at` of the one to row `to` of the other.
        let strip = |at: u64, to: u64| BlitCmd::CopyTextureRegion {
            source_texture: &from,
            source_slice: 0,
            source_level: 0,
            source_origin: MtlOrigin::new(0, at, 0),
            source_size: MtlSize::new(4, 3, 1),
            destination_texture: &into,
            destination_slice: 0,
            destination_level: 0,
            destination_origin: MtlOrigin::new(0, to, 0),
        };
        let refused = counted(RtRefusal::Ours.code());
        for (at, to, counts, left) in [(0, 2, 0, [0x77, 0x77, 1, 2]), (2, 0, 1, [0x77, 0x77, 1, 2])]
        {
            assert_eq!(blit(&queue, vec![strip(at, to)]), done);
            assert_eq!(counted(RtRefusal::Ours.code()), refused + counts);
            assert_eq!(
                blit(&queue, vec![copy(false, (&down, 0), (&into, 0, 0), 4)]),
                done
            );
            assert_eq!(read(&down, 64), rows(left), "from row {at} to row {to}");
        }
    }
}
