//! Fake: the `platform/blit.rs` traits over the fake models (architecture 13.2).
//!
//! Every blit command is ordered: each logs its selector and arguments (`fake::calllog`) and
//! consults the script (`fake::script`); see `fake::impls` for the outcome channels. A copy or
//! fill the Vulkan platform refuses for where it reaches (`outside`) is refused, recording
//! nothing, as the platform refuses it.

use std::ops::Range;

use super::super::calllog::Arg;
use super::super::objects::{AnyHandle, Fk, Model, TexDesc, TextureLies, kind};
use super::super::platform::FakePlatform;
use super::res_id;
use super::resource::{level_extent, slice_count, texel_unit};
use crate::core::platform::blit::*;
use crate::core::platform::types::{MtlOrigin, MtlSize};
use crate::core::platform::{Encoded, Handle as _, ObjId};
use crate::core::raise::{OnFault, RaiseResult};
use crate::core::testkit::script::{Policy, Step};

/// The name the fake logs and scripts [`BlitEncoder::copy_from_guest_ram`] under, with the runs
/// (each run's start and end, in order), the destination and its offset: no selector of Metal's
/// names it. It copies where the device copies the guest's RAM
/// ([`World::copy_guest_ram`](super::super::objects::World::copy_guest_ram)), unless a scripted
/// value says otherwise.
pub const GUEST_RAM_TO_BUFFER: &str = "copyFromGuestRam:toBuffer:destinationOffset: (no Metal)";

/// The name the fake logs and scripts [`BlitEncoder::copy_from_guest_ram_at`] under, with the
/// destination, each run's byte of it, in order, and the runs, as [`GUEST_RAM_TO_BUFFER`] logs
/// them.
pub const GUEST_RAM_RUNS_TO_BUFFER: &str = "copyFromGuestRamRuns:toBuffer: (no Metal)";

/// The name the fake logs and scripts [`BlitEncoder::copy_to_guest_ram`] under, with the source,
/// each run's byte of it, in order, and the runs, as [`GUEST_RAM_TO_BUFFER`] logs them.
pub const BUFFER_TO_GUEST_RAM: &str = "copyFromBuffer:toGuestRamRuns: (no Metal)";

/// The runs as the fake logs them: each run's start and end, in order.
fn runs_arg(runs: &[Range<u64>]) -> Arg {
    Arg::U64s(runs.iter().flat_map(|r| [r.start, r.end]).collect())
}

impl Fk<kind::BlitEncoder> {
    /// A blit command: logged, with the script's death or raise answered as [`Fk::act`] answers
    /// them; refused, recording nothing, where the script answers nil for it ([`Step::Nil`], the
    /// platform's refusal of the command), else recorded. A copy between indirect command
    /// buffers is the exception: refused unless the script answers a value ([`Step::Value`]), as
    /// the Vulkan platform refuses every one.
    fn blit_act(&self, policy: Policy, sel: &'static str, args: Vec<Arg>) -> RaiseResult<Encoded> {
        let step = self.call(sel, args);
        step.throws(policy, sel)?;
        Ok(if step.is_nil() {
            Encoded::REFUSED
        } else {
            Encoded::RECORDED
        })
    }
}

impl BlitEncoder<FakePlatform> for Fk<kind::BlitEncoder> {
    fn copy_from_guest_ram(
        &self,
        on: OnFault,
        runs: &[Range<u64>],
        destination: &<FakePlatform as crate::core::platform::Platform>::Buffer,
        destination_offset: u64,
    ) -> RaiseResult<bool> {
        let copies = self.world().copies_guest_ram();
        let args = vec![
            runs_arg(runs),
            Arg::obj(destination),
            Arg::U64(destination_offset),
        ];
        self.thr(Policy::On(on), GUEST_RAM_TO_BUFFER, args, || copies)
    }

    fn copy_from_guest_ram_at(
        &self,
        on: OnFault,
        runs: &[(u64, Range<u64>)],
        destination: &<FakePlatform as crate::core::platform::Platform>::Buffer,
    ) -> RaiseResult<bool> {
        let copies = self.world().copies_guest_ram();
        let (at, runs): (Vec<u64>, Vec<Range<u64>>) = runs.iter().cloned().unzip();
        let args = vec![Arg::obj(destination), Arg::U64s(at), runs_arg(&runs)];
        self.thr(Policy::On(on), GUEST_RAM_RUNS_TO_BUFFER, args, || copies)
    }

    fn copy_to_guest_ram(
        &self,
        on: OnFault,
        source: &<FakePlatform as crate::core::platform::Platform>::Buffer,
        runs: &[(u64, Range<u64>)],
    ) -> RaiseResult<bool> {
        let copies = self.world().copies_guest_ram();
        let (at, runs): (Vec<u64>, Vec<Range<u64>>) = runs.iter().cloned().unzip();
        let args = vec![Arg::obj(source), Arg::U64s(at), runs_arg(&runs)];
        self.thr(Policy::On(on), BUFFER_TO_GUEST_RAM, args, || copies)
    }

    /// Each command is logged, then answered as the script says ([`Self::blit_act`]).
    fn encode(&self, on: OnFault, cmd: BlitCmd<'_, FakePlatform>) -> RaiseResult<Encoded> {
        let sel = cmd.selector();
        // A copy or fill the Vulkan platform refuses for where it reaches is refused, once the
        // call is logged and its script answered.
        let outside = outside(&cmd);
        let encoded = match cmd {
            BlitCmd::BarrierAfterQueueStages {
                after_queue_stages,
                before_stages,
            } => self.blit_act(
                Policy::Caught,
                sel,
                vec![Arg::U64(after_queue_stages), Arg::U64(before_stages)],
            ),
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
            } => self.blit_act(
                Policy::Caught,
                sel,
                vec![
                    Arg::obj(source_buffer),
                    Arg::U64(source_offset),
                    Arg::U64(source_bytes_per_row),
                    Arg::U64(source_bytes_per_image),
                    Arg::val(&source_size),
                    Arg::obj(destination_texture),
                    Arg::U64(destination_slice),
                    Arg::U64(destination_level),
                    Arg::val(&destination_origin),
                ],
            ),
            BlitCmd::CopyBufferToTextureOptions {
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
            } => self.blit_act(
                Policy::Caught,
                sel,
                vec![
                    Arg::opt(source_buffer),
                    Arg::U64(source_offset),
                    Arg::U64(source_bytes_per_row),
                    Arg::U64(source_bytes_per_image),
                    Arg::val(&source_size),
                    Arg::opt(destination_texture),
                    Arg::U64(destination_slice),
                    Arg::U64(destination_level),
                    Arg::val(&destination_origin),
                    Arg::U64(options),
                ],
            ),
            BlitCmd::CopyBufferToBuffer {
                source_buffer,
                source_offset,
                destination_buffer,
                destination_offset,
                size,
            } => self.blit_act(
                Policy::Caught,
                sel,
                vec![
                    Arg::opt(source_buffer),
                    Arg::U64(source_offset),
                    Arg::opt(destination_buffer),
                    Arg::U64(destination_offset),
                    Arg::U64(size),
                ],
            ),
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
            } => self.blit_act(
                Policy::Caught,
                sel,
                vec![
                    Arg::obj(source_texture),
                    Arg::U64(source_slice),
                    Arg::U64(source_level),
                    Arg::val(&source_origin),
                    Arg::val(&source_size),
                    Arg::obj(destination_buffer),
                    Arg::U64(destination_offset),
                    Arg::U64(destination_bytes_per_row),
                    Arg::U64(destination_bytes_per_image),
                ],
            ),
            BlitCmd::CopyTextureToBufferOptions {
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
            } => self.blit_act(
                Policy::Caught,
                sel,
                vec![
                    Arg::opt(source_texture),
                    Arg::U64(source_slice),
                    Arg::U64(source_level),
                    Arg::val(&source_origin),
                    Arg::val(&source_size),
                    Arg::opt(destination_buffer),
                    Arg::U64(destination_offset),
                    Arg::U64(destination_bytes_per_row),
                    Arg::U64(destination_bytes_per_image),
                    Arg::U64(options),
                ],
            ),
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
            } => self.blit_act(
                Policy::Caught,
                sel,
                vec![
                    Arg::obj(source_texture),
                    Arg::U64(source_slice),
                    Arg::U64(source_level),
                    Arg::val(&source_origin),
                    Arg::val(&source_size),
                    Arg::obj(destination_texture),
                    Arg::U64(destination_slice),
                    Arg::U64(destination_level),
                    Arg::val(&destination_origin),
                ],
            ),
            BlitCmd::CopyTextureRegionOptions {
                source_texture,
                source_slice,
                source_level,
                source_origin,
                source_size,
                destination_texture,
                destination_slice,
                destination_level,
                destination_origin,
                options,
            } => self.blit_act(
                Policy::Caught,
                sel,
                vec![
                    Arg::obj(source_texture),
                    Arg::U64(source_slice),
                    Arg::U64(source_level),
                    Arg::val(&source_origin),
                    Arg::val(&source_size),
                    Arg::obj(destination_texture),
                    Arg::U64(destination_slice),
                    Arg::U64(destination_level),
                    Arg::val(&destination_origin),
                    Arg::U64(options),
                ],
            ),
            BlitCmd::CopyTextureSlices {
                source_texture,
                source_slice,
                source_level,
                destination_texture,
                destination_slice,
                destination_level,
                slice_count,
                level_count,
            } => self.blit_act(
                Policy::Caught,
                sel,
                vec![
                    Arg::obj(source_texture),
                    Arg::U64(source_slice),
                    Arg::U64(source_level),
                    Arg::obj(destination_texture),
                    Arg::U64(destination_slice),
                    Arg::U64(destination_level),
                    Arg::U64(slice_count),
                    Arg::U64(level_count),
                ],
            ),
            BlitCmd::CopyIndirectCommandBuffer {
                source,
                source_range,
                destination,
                destination_index,
            } => {
                // Refused, as the Vulkan platform refuses it (it builds no copy between indirect
                // command buffers, `rt-unbuilt-icb`), unless the script answers a value for it.
                let step = self.call(
                    sel,
                    vec![
                        Arg::obj(source),
                        Arg::val(&source_range),
                        Arg::obj(destination),
                        Arg::U64(destination_index),
                    ],
                );
                step.throws(Policy::Caught, sel)?;
                Ok(if matches!(step, Step::Value(_)) {
                    Encoded::RECORDED
                } else {
                    Encoded::REFUSED
                })
            }
            BlitCmd::EndEncoding => {
                // Ended whatever it answers, so its command buffer may make another encoder.
                let encoded = self.blit_act(Policy::On(on), sel, vec![]);
                super::encoders::with_encoder(self, |m| m.ended = true);
                encoded
            }
            BlitCmd::FillBufferPattern4 {
                buffer,
                range,
                pattern,
            } => self.blit_act(
                Policy::Caught,
                sel,
                vec![Arg::obj(buffer), Arg::val(&range), Arg::U32(pattern)],
            ),
            BlitCmd::FillBuffer {
                buffer,
                range,
                value,
            } => self.blit_act(
                Policy::Caught,
                sel,
                vec![Arg::obj(buffer), Arg::val(&range), Arg::U8(value)],
            ),
            BlitCmd::FillTexture {
                texture,
                level,
                slice,
                region,
                bytes,
            } => self.blit_act(
                Policy::Caught,
                sel,
                vec![
                    Arg::obj(texture),
                    Arg::U64(level),
                    Arg::U64(slice),
                    Arg::val(&region),
                    Arg::Ptr(bytes.ptr().addr()),
                    Arg::U64(bytes.len()),
                ],
            ),
            BlitCmd::FillTextureColor {
                texture,
                level,
                slice,
                region,
                color,
                pixel_format,
            } => self.blit_act(
                Policy::Caught,
                sel,
                vec![
                    Arg::obj(texture),
                    Arg::U64(level),
                    Arg::U64(slice),
                    Arg::val(&region),
                    Arg::val(&color),
                    Arg::U64(pixel_format),
                ],
            ),
            BlitCmd::GenerateMipmaps { texture } => {
                self.blit_act(Policy::Caught, sel, vec![Arg::opt(texture)])
            }
            BlitCmd::InvalidateCompressedTexture { texture } => {
                self.blit_act(Policy::Caught, sel, vec![Arg::obj(texture)])
            }
            BlitCmd::InvalidateCompressedTextureSlice {
                texture,
                slice,
                level,
            } => self.blit_act(
                Policy::Caught,
                sel,
                vec![Arg::obj(texture), Arg::U64(slice), Arg::U64(level)],
            ),
            BlitCmd::OptimizeForCpu { texture } => {
                self.blit_act(Policy::Caught, sel, vec![Arg::obj(texture)])
            }
            BlitCmd::OptimizeForCpuSlice {
                texture,
                slice,
                level,
            } => self.blit_act(
                Policy::Caught,
                sel,
                vec![Arg::obj(texture), Arg::U64(slice), Arg::U64(level)],
            ),
            BlitCmd::OptimizeForGpu { texture } => {
                self.blit_act(Policy::Caught, sel, vec![Arg::obj(texture)])
            }
            BlitCmd::OptimizeForGpuSlice {
                texture,
                slice,
                level,
            } => self.blit_act(
                Policy::Caught,
                sel,
                vec![Arg::obj(texture), Arg::U64(slice), Arg::U64(level)],
            ),
            BlitCmd::OptimizeIndirectCommandBuffer {
                indirect_command_buffer,
                range,
            } => self.blit_act(
                Policy::Caught,
                sel,
                vec![Arg::obj(indirect_command_buffer), Arg::val(&range)],
            ),
            BlitCmd::ResetCommandsInBuffer { buffer, range } => self.blit_act(
                Policy::Caught,
                sel,
                vec![Arg::obj(buffer), Arg::val(&range)],
            ),
            BlitCmd::SynchronizeResource { resource } => self.blit_act(
                Policy::Caught,
                sel,
                vec![Arg::Obj(resource.as_ref().map(res_id))],
            ),
            BlitCmd::SynchronizeTexture {
                texture,
                slice,
                level,
            } => self.blit_act(
                Policy::Caught,
                sel,
                vec![Arg::obj(texture), Arg::U64(slice), Arg::U64(level)],
            ),
            BlitCmd::UpdateFence { fence } => {
                self.blit_act(Policy::Caught, "updateFence:", vec![Arg::obj(fence)])
            }
            BlitCmd::WaitForFence { fence } => {
                self.blit_act(Policy::Caught, "waitForFence:", vec![Arg::obj(fence)])
            }
        }?;
        Ok(if outside { Encoded::REFUSED } else { encoded })
    }
}

/// Whether the Vulkan platform's runtime refuses `cmd` for where it reaches, by its checks of a
/// copy and a fill (metal2vulkan-runtime's `blit.rs`: `buffer_to_buffer`, `fill_range`,
/// `buffer_copy` and `texture_copy`; `texture.rs`: `place`), its texels sized as the runtime
/// sizes them ([`texel_unit`]): a range past a buffer, two ranges of one buffer whose bytes meet,
/// a fill of no bytes, a level, slice or region outside a texture or off its block grid, rows or
/// an offset in a buffer off its texels, rows or images closer than the region's, bytes past the
/// buffer, and a copy between a texture placed in a heap and memory it aliases ([`aliasing`],
/// [`bytes_copy`]). False where it reaches only what it names, and where a buffer or texture has
/// no model or a format the fake does not size.
fn outside(cmd: &BlitCmd<'_, FakePlatform>) -> bool {
    match *cmd {
        BlitCmd::CopyBufferToBuffer {
            source_buffer: Some(source),
            source_offset,
            destination_buffer: Some(destination),
            destination_offset,
            size,
        } => {
            let past = |b: &Fk<kind::Buffer>, at: u64| {
                (b.modelled_length())
                    .is_some_and(|len| at.checked_add(size).is_none_or(|end| end > len))
            };
            let meets = size != 0
                && source.id() == destination.id()
                && source_offset < destination_offset.saturating_add(size)
                && destination_offset < source_offset.saturating_add(size);
            past(source, source_offset) || past(destination, destination_offset) || meets
        }
        BlitCmd::FillBuffer { buffer, range, .. }
        | BlitCmd::FillBufferPattern4 { buffer, range, .. } => {
            buffer.modelled_length().is_some_and(|len| {
                range.length == 0
                    || (range.location.checked_add(range.length)).is_none_or(|end| end > len)
            })
        }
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
        } => bytes_copy(
            (destination_texture, destination_slice, destination_level),
            destination_origin,
            source_size,
            source_buffer,
            Some((source_offset, source_bytes_per_row, source_bytes_per_image)),
        ),
        BlitCmd::CopyBufferToTextureOptions {
            source_buffer: Some(buffer),
            source_offset,
            source_bytes_per_row,
            source_bytes_per_image,
            source_size,
            destination_texture: Some(texture),
            destination_slice,
            destination_level,
            destination_origin,
            options,
        } => bytes_copy(
            (texture, destination_slice, destination_level),
            destination_origin,
            source_size,
            buffer,
            (options == 0).then_some((source_offset, source_bytes_per_row, source_bytes_per_image)),
        ),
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
        } => bytes_copy(
            (source_texture, source_slice, source_level),
            source_origin,
            source_size,
            destination_buffer,
            Some((
                destination_offset,
                destination_bytes_per_row,
                destination_bytes_per_image,
            )),
        ),
        BlitCmd::CopyTextureToBufferOptions {
            source_texture: Some(texture),
            source_slice,
            source_level,
            source_origin,
            source_size,
            destination_buffer: Some(buffer),
            destination_offset,
            destination_bytes_per_row,
            destination_bytes_per_image,
            options,
        } => bytes_copy(
            (texture, source_slice, source_level),
            source_origin,
            source_size,
            buffer,
            (options == 0).then_some((
                destination_offset,
                destination_bytes_per_row,
                destination_bytes_per_image,
            )),
        ),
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
        }
        | BlitCmd::CopyTextureRegionOptions {
            source_texture,
            source_slice,
            source_level,
            source_origin,
            source_size,
            destination_texture,
            destination_slice,
            destination_level,
            destination_origin,
            options: 0,
        } => {
            let size = [source_size.width, source_size.height, source_size.depth];
            let off = |t: &Fk<kind::Texture>, slice: u64, level: u64, origin: MtlOrigin| {
                let origin = [origin.x, origin.y, origin.z];
                (t.modelled_desc()).is_some_and(|d| place(&d, slice, level, origin, size).is_err())
            };
            off(source_texture, source_slice, source_level, source_origin)
                || off(
                    destination_texture,
                    destination_slice,
                    destination_level,
                    destination_origin,
                )
                || aliasing(source_texture, destination_texture)
        }
        BlitCmd::CopyTextureSlices {
            source_texture,
            source_slice,
            source_level,
            destination_texture,
            destination_slice,
            destination_level,
            slice_count: slices,
            level_count: levels,
        } => {
            let (Some(s), Some(d)) = (
                source_texture.modelled_desc(),
                destination_texture.modelled_desc(),
            ) else {
                return false;
            };
            if slices == 0 || levels == 0 {
                return false;
            }
            let fits = |t: &TexDesc, slice: u64, level: u64| {
                slice
                    .checked_add(slices)
                    .is_some_and(|end| end <= slice_count(t))
                    && level
                        .checked_add(levels)
                        .is_some_and(|end| end <= t.mipmap_level_count)
            };
            if !fits(&s, source_slice, source_level)
                || !fits(&d, destination_slice, destination_level)
            {
                return true;
            }
            // Each level of each slice is copied whole: the source level's extent, from its
            // origin into the destination's level at its origin.
            (0..levels).any(|l| {
                let [width, height, depth] = level_extent(&s, source_level + l);
                let size = [width, height, if s.texture_type == 7 { depth } else { 1 }];
                let off = |t: &TexDesc, slice, level| place(t, slice, level, [0; 3], size).is_err();
                off(&s, source_slice, source_level + l)
                    || off(&d, destination_slice, destination_level + l)
            }) || aliasing(source_texture, destination_texture)
        }
        _ => false,
    }
}

/// Whether the Vulkan platform's runtime refuses a copy of `size` texels at `origin` of a level
/// and slice of a texture and a buffer's bytes laid out as `layout` (offset, bytes a row, bytes
/// an image; `None`, a plane's copy, whose texels the fake does not size), as its `buffer_copy`
/// finds it: the region outside the texture or off its block grid ([`place`]), rows or an offset
/// off a format of single texels' texels, rows or images closer than the region's, bytes past
/// the buffer, or a texture placed in a heap whose memory meets the region's bytes. A copy of no
/// texels reaches no bytes.
fn bytes_copy(
    (texture, slice, level): (&Fk<kind::Texture>, u64, u64),
    origin: MtlOrigin,
    size: MtlSize,
    buffer: &Fk<kind::Buffer>,
    layout: Option<(u64, u64, u64)>,
) -> bool {
    let Some(d) = texture.modelled_desc() else {
        return false;
    };
    let mut size = [size.width, size.height, size.depth];
    // A 1D texture's region is one row high, and any but a 3D texture's one image deep.
    if size[1] == 0 && matches!(d.texture_type, 0 | 1) {
        size[1] = 1;
    }
    if size[2] == 0 && d.texture_type != 7 {
        size[2] = 1;
    }
    let placed = match place(&d, slice, level, [origin.x, origin.y, origin.z], size) {
        Err(()) => return true,
        Ok(None) => return false,
        Ok(Some(placed)) => placed,
    };
    let (Some((offset, bytes_per_row, bytes_per_image)), Some(len), Some((bytes, [bw, bh], _))) =
        (layout, buffer.modelled_length(), texel_unit(d.pixel_format))
    else {
        return false;
    };
    let row = placed[0].div_ceil(bw).saturating_mul(bytes);
    let (rows, images) = (placed[1].div_ceil(bh), placed[2]);
    let single = [bw, bh] == [1, 1];
    if single
        && (!offset.is_multiple_of(bytes) || (rows > 1 && !bytes_per_row.is_multiple_of(bytes)))
    {
        return true;
    }
    let image = match rows {
        1 => Some(row),
        _ if bytes_per_row < row => return true,
        _ => (rows - 1)
            .checked_mul(bytes_per_row)
            .and_then(|span| span.checked_add(row)),
    };
    let span = match (images, image) {
        (_, None) => None,
        (1, image) => image,
        (_, Some(image)) if bytes_per_image < image => return true,
        (_, Some(image)) => (images - 1)
            .checked_mul(bytes_per_image)
            .and_then(|span| span.checked_add(image)),
    };
    let Some(span) = span.filter(|span| span.checked_add(offset).is_some_and(|end| end <= len))
    else {
        return true;
    };
    // A texture placed in a heap whose memory meets the region's bytes is an alias of them,
    // which Metal's validation stops (`Refusal::AliasingCopy`, counted as `rt-refused-metal`); a
    // texture in place over the buffer copies in slabs.
    let region = memory_of(&buffer.erase()).map(|(memory, base)| Bound {
        memory,
        start: base.saturating_add(offset),
        len: span,
        in_place: false,
    });
    let texture = bound(&root(texture));
    region
        .zip(texture)
        .is_some_and(|(region, texture)| !texture.in_place && texture.meets(region))
}

/// Whether the Vulkan platform's runtime refuses a copy between the textures `source` and
/// `destination` for memory they alias (metal2vulkan-runtime's `texture_copy`): two textures,
/// not one texture or a texture and its view, whose memory meets ([`Bound`]) where either is
/// placed in a heap. Of two textures placed in a heap, a whole level into a whole level is the
/// runtime's gap (`Gap::OverlappingCopy`, counted as `rt-refused-gap`); any other such copy is
/// Metal's refusal (`Refusal::AliasingCopy`, counted as `rt-refused-metal`). Two textures in
/// place over one buffer copy in slabs.
fn aliasing(source: &Fk<kind::Texture>, destination: &Fk<kind::Texture>) -> bool {
    let (s, d) = (root(source), root(destination));
    if s.id() == d.id() {
        return false;
    }
    match (bound(&s), bound(&d)) {
        (Some(a), Some(b)) => !(a.in_place && b.in_place) && a.meets(b),
        _ => false,
    }
}

/// A texture's memory that other resources may share, as the Vulkan platform's runtime finds it
/// (its `TextureObject::bound`): the memory it lies in (its heap's, its buffer's heap's, or its
/// buffer's own), its first byte there, how many bytes, and whether it lies in place over a
/// buffer. A placed texture's length is the fake's size of it
/// (`heapTextureSizeAndAlignWithDescriptor:`), and one in place over a buffer its rows'.
#[derive(Clone, Copy)]
struct Bound {
    memory: ObjId,
    start: u64,
    len: u64,
    in_place: bool,
}

impl Bound {
    /// Whether the two share a byte.
    fn meets(self, other: Bound) -> bool {
        self.memory == other.memory
            && self.start < other.start.saturating_add(other.len)
            && other.start < self.start.saturating_add(self.len)
    }
}

/// The texture `texture` is a view of, through its views; `texture` where it is no view.
fn root(texture: &Fk<kind::Texture>) -> AnyHandle {
    let mut at = texture.erase();
    loop {
        let parent = match &at.obj().state().model {
            Model::Texture(m) => m.parent.as_ref().map(AnyHandle::clone_ref),
            _ => None,
        };
        match parent {
            Some(p) if matches!(p.obj().state().model, Model::Texture(_)) => at = p,
            _ => return at,
        }
    }
}

/// Where `buffer`'s bytes lie: in its heap's memory from its offset there, else in its own from
/// its first byte.
fn memory_of(buffer: &AnyHandle) -> Option<(ObjId, u64)> {
    let (heap, address) = match &buffer.obj().state().model {
        Model::Buffer(m) => (m.heap.as_ref().map(AnyHandle::clone_ref), m.gpu_address),
        _ => return None,
    };
    let Some(heap) = heap else {
        return Some((buffer.id(), 0));
    };
    let base = match &heap.obj().state().model {
        Model::Heap(m) => m.gpu_address,
        _ => return None,
    };
    Some((heap.id(), address.wrapping_sub(base)))
}

/// The [`Bound`] of the texture `root` (a view's, its texture's, [`root`]): `None` for one
/// neither placed in a heap nor in place over a buffer, and for a texture buffer
/// (`MTLTextureTypeTextureBuffer`), whose texels the runtime copies as its buffer's bytes.
fn bound(root: &AnyHandle) -> Option<Bound> {
    let (desc, lies, parent) = match &root.obj().state().model {
        Model::Texture(m) => (m.desc, m.lies?, m.parent.as_ref()?.clone_ref()),
        _ => return None,
    };
    if desc.texture_type == 9 {
        return None;
    }
    match lies {
        TextureLies::InHeap { offset } => Some(Bound {
            memory: parent.id(),
            start: offset,
            len: super::device::heap_texture_fit(&desc).size,
            in_place: false,
        }),
        TextureLies::OverBuffer {
            offset,
            bytes_per_row,
        } => {
            let (memory, base) = memory_of(&parent)?;
            let rows = texel_unit(desc.pixel_format)
                .map_or(desc.height, |(_, [_, bh], _)| desc.height.div_ceil(bh));
            Some(Bound {
                memory,
                start: base.saturating_add(offset),
                len: rows.saturating_mul(bytes_per_row),
                in_place: true,
            })
        }
    }
}

/// Where a region of `size` texels at `origin` of level `level` and slice `slice` lies in a
/// texture of `d`, as the runtime's `place` finds it, its blocks sized as [`texel_unit`] sizes
/// them (one texel where the fake does not size its format): `Err` (`Refusal::TextureRegion`)
/// for a level or slice past the texture's, or a region past the level's extent or off its
/// block grid (whole blocks may end in a last block the edge cuts); else its size, clamped to
/// the level's edge, and `None` where it holds no texel.
fn place(
    d: &TexDesc,
    slice: u64,
    level: u64,
    origin: [u64; 3],
    size: [u64; 3],
) -> Result<Option<[u64; 3]>, ()> {
    if level >= d.mipmap_level_count || slice >= slice_count(d) {
        return Err(());
    }
    let [bw, bh] = texel_unit(d.pixel_format).map_or([1, 1], |(_, block, _)| block);
    let axes = (origin.into_iter().zip(size))
        .zip(level_extent(d, level))
        .zip([bw, bh, 1]);
    let mut placed = [0; 3];
    for (out, (((at, length), edge), grid)) in placed.iter_mut().zip(axes) {
        let end = at.checked_add(length).ok_or(())?;
        let whole = length.is_multiple_of(grid);
        let on_grid = at.is_multiple_of(grid) && (whole || end == edge);
        let rounded =
            whole && at < edge && (edge.checked_next_multiple_of(grid)).is_some_and(|r| end <= r);
        if (end > edge && !rounded) || !on_grid {
            return Err(());
        }
        *out = end.min(edge).saturating_sub(at);
    }
    Ok((!size.contains(&0)).then_some(placed))
}
