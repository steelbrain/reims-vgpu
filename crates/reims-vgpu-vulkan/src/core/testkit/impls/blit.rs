//! Fake: the `platform/blit.rs` traits over the fake models (architecture 13.2).
//!
//! Every blit command is ordered: each logs its selector and arguments (`testkit::calllog`) and
//! consults the script (`testkit::script`); see `testkit::impls` for the outcome channels. A copy
//! or fill the Vulkan platform refuses for where it reaches (`outside`) is refused, recording
//! nothing, as the platform refuses it.

use super::super::calllog::Arg;
use super::super::objects::{AnyHandle, Fk, Model, TexDesc, TextureLies, kind};
use super::super::platform::FakePlatform;
use super::encoders::scripted;
use super::res_id;
use super::resource::{level_extent, slice_count, texel_unit};
use crate::core::platform::blit::*;
use crate::core::platform::types::{MtlOrigin, MtlSize};
use crate::core::platform::{Encoded, Handle as _, ObjId};

impl Fk<kind::BlitEncoder> {
    /// A blit command: logged, with the script's death or raise answered as [`Fk::act`] answers
    /// them; refused, recording nothing, where the script answers nil for it ([`Step::Nil`], the
    /// platform's refusal of the command), as an [`Encoded`] the script answers with says, else
    /// recorded.
    ///
    /// [`Step::Nil`]: crate::core::testkit::Step::Nil
    fn blit_act(&self, sel: &'static str, args: Vec<Arg>) -> Encoded {
        let step = self.call(sel, args);
        step.getter(sel);
        scripted(&step)
    }
}

impl BlitEncoder<FakePlatform> for Fk<kind::BlitEncoder> {
    /// Each command is logged, then answered as the script says ([`Self::blit_act`]).
    fn encode(&self, cmd: BlitCmd<'_, FakePlatform>) -> Encoded {
        let sel = cmd.selector();
        // A copy or fill the Vulkan platform refuses for where it reaches is refused, once the
        // call is logged and its script answered.
        let outside = outside(&cmd);
        let encoded = match cmd {
            BlitCmd::BarrierAfterQueueStages {
                after_queue_stages,
                before_stages,
            } => self.blit_act(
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
                options,
            } => {
                let mut args = vec![
                    Arg::opt(source_buffer),
                    Arg::U64(source_offset),
                    Arg::U64(source_bytes_per_row),
                    Arg::U64(source_bytes_per_image),
                    Arg::val(&source_size),
                    Arg::opt(destination_texture),
                    Arg::U64(destination_slice),
                    Arg::U64(destination_level),
                    Arg::val(&destination_origin),
                ];
                args.extend(options.map(Arg::U64));
                self.blit_act(sel, args)
            }
            BlitCmd::CopyBufferToBuffer {
                source_buffer,
                source_offset,
                destination_buffer,
                destination_offset,
                size,
            } => self.blit_act(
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
                options,
            } => {
                let mut args = vec![
                    Arg::opt(source_texture),
                    Arg::U64(source_slice),
                    Arg::U64(source_level),
                    Arg::val(&source_origin),
                    Arg::val(&source_size),
                    Arg::opt(destination_buffer),
                    Arg::U64(destination_offset),
                    Arg::U64(destination_bytes_per_row),
                    Arg::U64(destination_bytes_per_image),
                ];
                args.extend(options.map(Arg::U64));
                self.blit_act(sel, args)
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
            } => self.blit_act(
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
            } => self.blit_act(
                sel,
                vec![
                    Arg::obj(source),
                    Arg::val(&source_range),
                    Arg::obj(destination),
                    Arg::U64(destination_index),
                ],
            ),
            BlitCmd::EndEncoding => {
                // Ended whatever it answers, so its command buffer may make another encoder.
                let encoded = self.blit_act(sel, vec![]);
                super::encoders::with_encoder(self, |m| m.ended = true);
                encoded
            }
            BlitCmd::FillBuffer {
                buffer,
                range,
                value,
            } => self.blit_act(
                sel,
                vec![Arg::obj(buffer), Arg::val(&range), Arg::U8(value)],
            ),
            BlitCmd::GenerateMipmaps { texture } => self.blit_act(sel, vec![Arg::opt(texture)]),
            BlitCmd::OptimizeIndirectCommandBuffer {
                indirect_command_buffer,
                range,
            } => self.blit_act(
                sel,
                vec![Arg::obj(indirect_command_buffer), Arg::val(&range)],
            ),
            BlitCmd::ResetCommandsInBuffer { buffer, range } => {
                self.blit_act(sel, vec![Arg::obj(buffer), Arg::val(&range)])
            }
            BlitCmd::SynchronizeResource { resource } => {
                self.blit_act(sel, vec![Arg::Obj(resource.as_ref().map(res_id))])
            }
            BlitCmd::SynchronizeTexture {
                texture,
                slice,
                level,
            } => self.blit_act(
                sel,
                vec![Arg::obj(texture), Arg::U64(slice), Arg::U64(level)],
            ),
            BlitCmd::UpdateFence { fence } => self.blit_act("updateFence:", vec![Arg::obj(fence)]),
            BlitCmd::WaitForFence { fence } => {
                self.blit_act("waitForFence:", vec![Arg::obj(fence)])
            }
        };
        if outside { Encoded::REFUSED } else { encoded }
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
        BlitCmd::FillBuffer { buffer, range, .. } => buffer.modelled_length().is_some_and(|len| {
            range.length == 0
                || (range.location.checked_add(range.length)).is_none_or(|end| end > len)
        }),
        BlitCmd::CopyBufferToTexture {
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
            matches!(options, None | Some(0)).then_some((
                source_offset,
                source_bytes_per_row,
                source_bytes_per_image,
            )),
        ),
        BlitCmd::CopyTextureToBuffer {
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
            matches!(options, None | Some(0)).then_some((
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
        } => {
            let size = [source_size.width, source_size.height, source_size.depth];
            let origin = [
                destination_origin.x,
                destination_origin.y,
                destination_origin.z,
            ];
            let size = (destination_texture.modelled_desc())
                .map_or(size, |d| landing(&d, destination_level, origin, size));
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
                || {
                    // The whole of both levels, which is a copy of entire texture surfaces.
                    let is_whole = |t: &Fk<kind::Texture>, level: u64, origin: MtlOrigin| {
                        (t.modelled_desc()).is_some_and(|d| {
                            [origin.x, origin.y, origin.z] == [0; 3]
                                && size == level_extent(&d, level)
                        })
                    };
                    let whole = is_whole(source_texture, source_level, source_origin)
                        && is_whole(destination_texture, destination_level, destination_origin);
                    aliasing(source_texture, destination_texture, whole)
                }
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
            }) || aliasing(source_texture, destination_texture, true)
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
/// placed in a heap, but `whole` levels between two placed in one. It is Metal's refusal
/// (`Refusal::AliasingCopy`, counted as `rt-refused-metal`). Two textures in place over one
/// buffer copy in slabs.
fn aliasing(source: &Fk<kind::Texture>, destination: &Fk<kind::Texture>, whole: bool) -> bool {
    let (s, d) = (root(source), root(destination));
    if s.id() == d.id() {
        return false;
    }
    match (bound(&s), bound(&d)) {
        (Some(a), Some(b)) => {
            let copied = (a.in_place && b.in_place) || (whole && !a.in_place && !b.in_place);
            !copied && a.meets(b)
        }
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

/// What a copy between two textures of `size` texels to `origin` of level `level` of a texture of
/// `d` copies, as the runtime's: along each axis, whole blocks that start inside the level and end
/// past its edge stop at the edge, the last block whole; `size` along any other.
fn landing(d: &TexDesc, level: u64, origin: [u64; 3], mut size: [u64; 3]) -> [u64; 3] {
    if level >= d.mipmap_level_count {
        return size;
    }
    let [bw, bh] = texel_unit(d.pixel_format).map_or([1, 1], |(_, block, _)| block);
    let edges = level_extent(d, level).into_iter().zip([bw, bh, 1]);
    for ((length, at), (edge, grid)) in size.iter_mut().zip(origin).zip(edges) {
        let inside = edge.next_multiple_of(grid).saturating_sub(at);
        if inside > 0 && length.is_multiple_of(grid) {
            *length = (*length).min(inside);
        }
    }
    size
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
