//! Fake: the `platform/resource.rs` traits over the fake models (architecture 13.2).
//!
//! The ordered calls (creators, labels, purgeable states, backing changes, the depth-stencil
//! state's raising getters) log their selector and arguments and consult the script; the free
//! getters read the models.

use std::sync::Arc;

use super::super::calllog::Arg;
use super::super::objects::{
    AnyHandle, FakeVariant, Fk, Kind, Model, Prepared, PreparedGrid, ResourceCommon, TexDesc,
    TextureLies, TextureModel, World, kind,
};
use super::super::platform::FakePlatform;
use super::{Backing, fatal, new_buffer, new_texture};
use crate::core::host::HostPtr;
use crate::core::num::{ToU64, ToUsize};
use crate::core::platform::compute::Dispatch;
use crate::core::platform::made_again::{self, ImportCapture};
use crate::core::platform::resource::*;
use crate::core::platform::stage::Site;
use crate::core::platform::texture_contents::{Contents, ContentsInfo};
use crate::core::platform::types::{MtlRegion, MtlSize, NsRange, Swizzle};
use crate::core::platform::values::SurfacePlane;
use crate::core::platform::{Handle as _, HostRange, ObjId, Platform};
use crate::core::raise::{OnFault, RaiseResult};
use crate::core::testkit::script::{Policy, Step};

/// `MTLHeapTypePlacement`.
const HEAP_TYPE_PLACEMENT: i64 = 1;
/// The CPU cache and storage modes of resource options, bits 0 to 7, which a heap's resources
/// share with it.
const HEAP_MODES: u64 = 0xff;
/// The alignment of a buffer's offset in a heap, in bytes, below which the Vulkan platform places
/// none (its `PLACEMENT_ALIGNMENT`).
const HEAP_BUFFER_ALIGNMENT: u64 = 256;

/// The bytes of a piece of a texture's contents, but for the last one's.
pub const CONTENTS_PIECE: usize = 0x1_0000;

/// The name the fake logs and scripts [`Buffer::make_memory`] of a deferred buffer whose memory
/// is not made under: no selector of Metal's names it.
pub const MAKE_MEMORY: &str = "makeMemory (deferred buffer)";

/// The name the fake logs and scripts [`Buffer::did_modify_range_only`] under: no selector of
/// Metal's names it.
pub const MODIFIED_ONLY: &str = "didModifyRange: (no other byte)";

/// The name the fake logs and scripts each view [`Texture::retarget_views`] moves under, on the
/// view, with the image it moves onto and its resource index: no selector of Metal's names it.
pub const RETARGET: &str = "retargetOnto:resourceIndex: (no Metal counterpart)";

impl Fk<kind::Buffer> {
    /// `f` of the buffer's model; the default of `T` for a buffer a test made with no model.
    fn buffer<T: Default>(&self, f: impl FnOnce(&super::super::objects::BufferModel) -> T) -> T {
        match &self.state().model {
            Model::Buffer(m) => f(m),
            _ => T::default(),
        }
    }

    /// Has the GPU have written the buffer's copy of its own ([`Buffer::gpu_wrote`]).
    pub fn set_gpu_wrote(&self) {
        if let Model::Buffer(m) = &mut self.state().model {
            m.gpu_wrote = true;
        }
    }

    /// Its length; `None` for a buffer a test made with no model, whose length nothing checks.
    pub(super) fn modelled_length(&self) -> Option<u64> {
        self.buffer(|m| Some(m.length))
    }

    /// Whether the Vulkan platform refuses a texture of `d` over the buffer's bytes from
    /// `offset`, rows `bytes_per_row` apart (metal2vulkan-runtime's `check_over` and
    /// `over_texel`, and where `tiled` its `Buffer::new_tiled_texture`; over more than one level,
    /// where `tiled`, the platform's `tiled::bad_layout`, as it makes a format the runtime makes
    /// no such levels of by its own take), its texels sized as the runtime sizes them
    /// ([`texel_unit`]): a shape or format it makes none over a buffer of (other than 2D of one
    /// level, sample and slice, or of more than one level where `tiled`, or a texture buffer; a
    /// block-compressed, depth or stencil format at any level count, the runtime's
    /// `Refusal::BufferTextureFormat`), rows or an offset off its texels, rows closer than a row,
    /// or texels past the buffer. False for a buffer of no model or a format the fake does not
    /// size. One refusal of the tiled form is not modelled: a buffer other than Shared or Managed
    /// with unified memory.
    fn over_refused(&self, d: &TexDesc, offset: u64, bytes_per_row: u64, tiled: bool) -> bool {
        let (Some(length), Some((texel, block, color))) =
            (self.modelled_length(), texel_unit(d.pixel_format))
        else {
            return false;
        };
        let past = |row: u64, rows: u64| {
            let end = (rows.max(1) - 1)
                .checked_mul(bytes_per_row)
                .and_then(|span| span.checked_add(row))
                .and_then(|span| span.checked_add(offset));
            end.is_none_or(|end| end > length)
        };
        if d.texture_type == TEXTURE_TYPE_BUFFER {
            let row = d.width.saturating_mul(texel);
            return bytes_per_row < row || past(row, 1);
        }
        let one = d.mipmap_level_count == 1 && d.sample_count == 1 && d.array_length == 1;
        let levels = tiled && d.mipmap_level_count > 1;
        if d.texture_type != TEXTURE_TYPE_2D || !(one || levels) || !color || block != [1, 1] {
            return true;
        }
        let row = d.width.div_ceil(block[0]).saturating_mul(texel);
        !bytes_per_row.is_multiple_of(texel)
            || bytes_per_row < row
            || !offset.is_multiple_of(texel)
            || past(row, d.height.div_ceil(block[1]))
    }
}

/// `MTLTextureType2D`.
const TEXTURE_TYPE_2D: u64 = 2;
/// `MTLTextureTypeTextureBuffer`.
const TEXTURE_TYPE_BUFFER: u64 = 9;

impl Fk<kind::Texture> {
    /// `f` of the texture's model; the default of `T` for a texture a test made with no model.
    fn texture<T: Default>(&self, f: impl FnOnce(&TextureModel) -> T) -> T {
        match &self.state().model {
            Model::Texture(m) => f(m),
            _ => T::default(),
        }
    }

    /// Has the texture hold `texels`, as the GPU's writes would leave it.
    pub fn set_texels(&self, texels: Vec<u8>) {
        self.with_model_mut(|m: &mut TextureModel| m.texels = Some(texels));
    }

    /// Has the platform refuse to give its contents.
    pub fn refuse_contents(&self) {
        self.with_model_mut(|m: &mut TextureModel| m.contents_refused = true);
    }

    /// The bytes it holds; `None` for one that holds nothing.
    pub fn texels(&self) -> Option<Vec<u8>> {
        self.texture(|m| m.texels.clone())
    }

    /// The name of the thread an import gave it its texels on.
    pub fn given_on(&self) -> Option<String> {
        self.texture(|m| m.given_on.clone())
    }

    /// Its contents' form: what it was made as.
    fn contents_form(&self) -> [u8; 64] {
        let d = self.view_desc();
        let words = [
            d.pixel_format,
            d.texture_type,
            d.width,
            d.height,
            d.depth,
            d.mipmap_level_count,
            d.array_length,
            d.sample_count,
        ];
        let mut form = [0; 64];
        for (bytes, word) in form.chunks_mut(8).zip(words) {
            bytes.copy_from_slice(&word.to_le_bytes());
        }
        form
    }

    /// The descriptor a view of this texture starts from.
    fn view_desc(&self) -> TexDesc {
        match &self.state().model {
            Model::Texture(m) => m.desc,
            _ => TexDesc::default(),
        }
    }

    /// Its descriptor; `None` for a texture a test made with no model, whose places nothing
    /// checks.
    pub(super) fn modelled_desc(&self) -> Option<TexDesc> {
        match &self.state().model {
            Model::Texture(m) => Some(m.desc),
            _ => None,
        }
    }

    /// Whether a view of `levels` and `slices` lies outside this texture, as the Vulkan
    /// platform's runtime refuses one (metal2vulkan-runtime's `Refusal::TextureViewRange`): an
    /// empty range of either, or one past the texture's levels or its slices ([`slice_count`]).
    /// False for a texture of no model.
    fn view_outside(&self, levels: NsRange, slices: NsRange) -> bool {
        let Some(d) = self.modelled_desc() else {
            return false;
        };
        let outside = |r: NsRange, count: u64| {
            r.length == 0
                || r.location
                    .checked_add(r.length)
                    .is_none_or(|end| end > count)
        };
        outside(levels, d.mipmap_level_count) || outside(slices, slice_count(&d))
    }
}

/// The extent of level `level` of a texture of `d`: its width, height and depth halved `level`
/// times, each at least 1.
pub(super) fn level_extent(d: &TexDesc, level: u64) -> [u64; 3] {
    let shift = u32::try_from(level).unwrap_or(u32::MAX);
    [d.width, d.height, d.depth].map(|e| e.checked_shr(shift).unwrap_or(0).max(1))
}

/// The Vulkan platform's texel block of `pixel_format` for copies and textures over a buffer,
/// from metal2vulkan's format tables as `rt_platform::blit` sizes one: its bytes (a colour
/// format's Vulkan format's block, 1 for `Stencil8`, 2 for `Depth16Unorm`, 4 for
/// `Depth32Float`), its extent in texels, and whether it is a colour format's. `None` for any
/// other format, whose bytes the fake does not size, and which nothing checks.
pub(super) fn texel_unit(pixel_format: u64) -> Option<(u64, [u64; 2], bool)> {
    use metal2vulkan::metal::{PixelFormat as P, format};
    let pf = P::try_from(u32::try_from(pixel_format).ok()?).ok()?;
    let color = format::aspects(pf) == Some(metal2vulkan::vk::ImageAspectFlags::COLOR);
    let bytes = match pf {
        P::Stencil8 => 1,
        P::Depth16Unorm => 2,
        P::Depth32Float => 4,
        _ if color => format::byte_format(pf)?.block()?.size,
        _ => return None,
    };
    let [width, height] = format::block_extent(pf).unwrap_or([1, 1]);
    let block = [u64::from(width.max(1)), u64::from(height.max(1))];
    Some((u64::from(bytes), block, color))
}

/// The slices of a texture of `d`, as the Vulkan platform's runtime counts them: each face of a
/// cube (`MTLTextureTypeCube`, `CubeArray`) one, a 3D texture's one, an array's each element.
pub(super) fn slice_count(d: &TexDesc) -> u64 {
    match d.texture_type {
        5 | 6 => d.array_length.saturating_mul(6),
        7 => 1,
        _ => d.array_length,
    }
}

impl GpuResource<FakePlatform> for Fk<kind::Buffer> {
    fn device(&self) -> Option<<FakePlatform as Platform>::Device> {
        self.device_handle()
    }

    fn resource_options(&self) -> u64 {
        self.buffer(|m| m.options)
    }

    fn set_label(&self, label: &str) -> RaiseResult<()> {
        self.act(
            Policy::Caught,
            "setLabel:",
            vec![Arg::Str(label.to_owned())],
        )?;
        let _ = self.with_common(|c| c.label = Some(label.to_owned()));
        Ok(())
    }

    fn set_purgeable_state(&self, state: u64) -> RaiseResult<u64> {
        self.thr(
            Policy::Caught,
            "setPurgeableState:",
            vec![Arg::U64(state)],
            || self.purgeable_swap(state),
        )
    }

    fn storage_mode(&self) -> u64 {
        self.buffer(|m| m.options.wrapping_shr(4) & 0xf)
    }
}

impl GpuResource<FakePlatform> for Fk<kind::Texture> {
    fn device(&self) -> Option<<FakePlatform as Platform>::Device> {
        self.device_handle()
    }

    fn resource_options(&self) -> u64 {
        self.texture(|m| m.desc.resource_options)
    }

    fn set_label(&self, label: &str) -> RaiseResult<()> {
        self.act(
            Policy::Caught,
            "setLabel:",
            vec![Arg::Str(label.to_owned())],
        )?;
        let _ = self.with_common(|c| c.label = Some(label.to_owned()));
        Ok(())
    }

    fn set_purgeable_state(&self, state: u64) -> RaiseResult<u64> {
        self.thr(
            Policy::Caught,
            "setPurgeableState:",
            vec![Arg::U64(state)],
            || self.purgeable_swap(state),
        )
    }

    fn storage_mode(&self) -> u64 {
        self.texture(|m| m.desc.storage_mode())
    }
}

impl Buffer<FakePlatform> for Fk<kind::Buffer> {
    fn contents(&self) -> HostPtr {
        self.buffer(|m| m.contents)
    }

    fn gpu_wrote(&self) -> bool {
        self.buffer(|m| m.gpu_wrote)
    }

    /// A dma-buf buffer's memory ([`GpuDevice::new_exportable_buffer_of_length`]
    /// on Linux): a new descriptor of the memfd its bytes are a shared mapping of, the whole of
    /// them its allocation, so that a write through a mapping of it lands in the bytes the
    /// device's work reads. `Err` for any other buffer, as the platform's default.
    ///
    /// [`GpuDevice::new_exportable_buffer_of_length`]: crate::core::platform::device::GpuDevice::new_exportable_buffer_of_length
    #[cfg(target_os = "linux")]
    fn export_dma_buf(&self) -> Result<ExportedMemory, String> {
        let (mem, length) = match &self.state().model {
            Model::Buffer(m) => (m.mem.clone(), m.length),
            _ => (None, 0),
        };
        let fd = (mem.as_ref())
            .and_then(|region| region.file())
            .ok_or_else(|| "the platform exports no buffer's memory as a dma-buf".to_owned())?;
        Ok(ExportedMemory {
            fd,
            allocation_size: mem.map_or(length, |region| region.len()),
            offset: 0,
            length,
            dedicated: true,
        })
    }

    fn did_modify_range(&self, on: OnFault, range: NsRange) -> RaiseResult<()> {
        self.act(Policy::On(on), "didModifyRange:", vec![Arg::val(&range)])
    }

    /// Logged as [`MODIFIED_ONLY`], apart from a `didModifyRange:`.
    fn did_modify_range_only(&self, on: OnFault, range: NsRange) -> RaiseResult<()> {
        self.act(Policy::On(on), MODIFIED_ONLY, vec![Arg::val(&range)])
    }

    fn gpu_address(&self) -> u64 {
        self.buffer(|m| m.gpu_address)
    }

    fn length(&self) -> u64 {
        self.buffer(|m| m.length)
    }

    /// Of a no-copy buffer, and of the heap over host memory it lies in, where the world gives
    /// one ([`World::give_import_captures`]).
    ///
    /// [`World::give_import_captures`]: crate::core::testkit::objects::World::give_import_captures
    fn import_capture(&self) -> Option<ImportCapture> {
        if let Some(heap) = self.buffer(|m| m.heap.as_ref().map(AnyHandle::clone_ref)) {
            return heap.cast::<kind::Heap>()?.import_capture();
        }
        let (no_copy, at, length) = self.buffer(|m| {
            let no_copy = m.mem.is_none() && !m.contents.is_null();
            (no_copy, m.gpu_address, m.length)
        });
        (no_copy.then(|| self.world().import_capture(at, length))).flatten()
    }

    /// A deferred buffer whose memory is not made logs [`MAKE_MEMORY`] and answers its scripted
    /// value, else `true`, its memory then made; any other answers `true`, unlogged.
    fn make_memory(&self, _made_for: MemoryFor) -> bool {
        if self.buffer(|m| m.deferred) != Some(false) {
            return true;
        }
        let made = self.get_logged(MAKE_MEMORY, vec![], || true);
        if made && let Model::Buffer(m) = &mut self.state().model {
            m.deferred = Some(true);
        }
        made
    }

    /// `false` for a deferred buffer whose memory is not made ([`Self::make_memory`]).
    fn memory_made(&self) -> bool {
        self.buffer(|m| m.deferred) != Some(false)
    }

    fn new_linear_texture(
        &self,
        descriptor: &<FakePlatform as Platform>::TextureDescriptor,
        offset: u64,
        bytes_per_row: u64,
        bytes_per_image: u64,
    ) -> RaiseResult<Option<<FakePlatform as Platform>::Texture>> {
        let desc = descriptor.desc();
        let parent = self.erase();
        let refused = self.over_refused(&desc, offset, bytes_per_row, false);
        self.make(
            Policy::Caught,
            "newLinearTextureWithDescriptor:offset:bytesPerRow:bytesPerImage:",
            vec![
                Arg::obj(descriptor),
                Arg::U64(offset),
                Arg::U64(bytes_per_row),
                Arg::U64(bytes_per_image),
            ],
            |w| (!refused).then(|| over(w, desc, parent, offset, bytes_per_row)),
        )
    }

    fn new_texture(
        &self,
        on: OnFault,
        descriptor: &<FakePlatform as Platform>::TextureDescriptor,
        offset: u64,
        bytes_per_row: u64,
    ) -> RaiseResult<Option<<FakePlatform as Platform>::Texture>> {
        let desc = descriptor.desc();
        let parent = self.erase();
        let refused = self.over_refused(&desc, offset, bytes_per_row, false);
        self.make(
            Policy::On(on),
            "newTextureWithDescriptor:offset:bytesPerRow:",
            vec![
                Arg::obj(descriptor),
                Arg::U64(offset),
                Arg::U64(bytes_per_row),
            ],
            |w| (!refused).then(|| over(w, desc, parent, offset, bytes_per_row)),
        )
    }

    /// The world's answer ([`World::answer_in_place`]), unlogged.
    ///
    /// [`World::answer_in_place`]: crate::core::testkit::objects::World::answer_in_place
    fn texture_lies_in_place(
        &self,
        _descriptor: &<FakePlatform as Platform>::TextureDescriptor,
        _offset: u64,
        _bytes_per_row: u64,
    ) -> Option<bool> {
        self.world().in_place_answer()
    }

    fn new_tiled_texture(
        &self,
        descriptor: &<FakePlatform as Platform>::TextureDescriptor,
        offset: u64,
        bytes_per_row: u64,
    ) -> RaiseResult<Option<<FakePlatform as Platform>::Texture>> {
        let desc = descriptor.desc();
        let parent = self.erase();
        let refused = self.over_refused(&desc, offset, bytes_per_row, true);
        self.make(
            Policy::Caught,
            "newTiledTextureWithDescriptor:offset:bytesPerRow:",
            vec![
                Arg::obj(descriptor),
                Arg::U64(offset),
                Arg::U64(bytes_per_row),
            ],
            |w| (!refused).then(|| over(w, desc, parent, offset, bytes_per_row)),
        )
    }

    /// Logged with the plane's index, offset and rows, whether the surface has planes, and its
    /// facts (`Arg::val` of the `Option`); a texture over the buffer, as `new_texture`'s.
    fn new_texture_over_surface_plane(
        &self,
        on: OnFault,
        descriptor: &<FakePlatform as Platform>::TextureDescriptor,
        plane: SurfacePlane,
    ) -> RaiseResult<Option<<FakePlatform as Platform>::Texture>> {
        let desc = descriptor.desc();
        let parent = self.erase();
        self.make(
            Policy::On(on),
            "newTextureWithDescriptor:iosurface:plane:",
            vec![
                Arg::obj(descriptor),
                Arg::U64(plane.plane),
                Arg::U64(plane.offset),
                Arg::U64(plane.bytes_per_row),
                Arg::Bool(plane.planar),
                Arg::val(&plane.facts),
            ],
            |w| Some(over(w, desc, parent, plane.offset, plane.bytes_per_row)),
        )
    }
}

/// A texture of `desc` in place over the buffer `parent`, from `offset`, rows `bytes_per_row`
/// apart ([`TextureLies::OverBuffer`]).
fn over(
    w: &Arc<World>,
    desc: TexDesc,
    parent: AnyHandle,
    offset: u64,
    bytes_per_row: u64,
) -> Fk<kind::Texture> {
    let texture = new_texture(w, desc, Some(parent), false);
    let lies = TextureLies::OverBuffer {
        offset,
        bytes_per_row,
    };
    texture.with_model_mut(|m: &mut TextureModel| m.lies = Some(lies));
    texture
}

impl Texture<FakePlatform> for Fk<kind::Texture> {
    fn array_length(&self) -> u64 {
        self.texture(|m| m.desc.array_length)
    }

    fn contents(&self) -> Result<Contents, String> {
        if self.texture(|m| m.contents_refused) {
            return Err("the fake refuses them".to_owned());
        }
        let anothers = self.texture(|m| {
            let parent = m.parent.as_ref().and_then(|p| p.cast::<kind::Texture>());
            parent.is_some() || matches!(m.lies, Some(TextureLies::OverBuffer { .. }))
        });
        if anothers {
            return Ok(Contents::Anothers);
        }
        let Some(texels) = self.texels() else {
            return Ok(Contents::Nothing);
        };
        Ok(Contents::Own(ContentsInfo {
            form: self.contents_form(),
            len: texels.len().to_u64(),
            pieces: u32::try_from(texels.len().div_ceil(CONTENTS_PIECE)).unwrap_or(u32::MAX),
            largest_piece: texels.len().min(CONTENTS_PIECE).to_u64(),
        }))
    }

    fn export_contents(&self, piece: u32, into: &mut [u8]) -> Result<u64, String> {
        let texels = self.texels().unwrap_or_default();
        let taken = (texels.chunks(CONTENTS_PIECE).nth(piece.to_usize())).ok_or("no such piece")?;
        let into = into.get_mut(..taken.len()).ok_or("no room for the piece")?;
        into.copy_from_slice(taken);
        Ok(taken.len().to_u64())
    }

    fn import_contents(&self, info: &ContentsInfo, piece: u32, from: &[u8]) -> Result<(), String> {
        if info.form != self.contents_form() {
            return Err("the texture is made otherwise".to_owned());
        }
        self.with_model_mut(|m: &mut TextureModel| {
            let texels = m.texels.get_or_insert_with(|| vec![0; info.len.to_usize()]);
            let given = (texels.chunks_mut(CONTENTS_PIECE).nth(piece.to_usize()))
                .filter(|given| given.len() == from.len())
                .ok_or("not the piece's length")?;
            given.copy_from_slice(from);
            m.given_on = std::thread::current().name().map(str::to_owned);
            Ok(())
        })
    }

    fn import_nothing(&self) -> Result<(), String> {
        self.with_model_mut(|m: &mut TextureModel| m.texels = None);
        Ok(())
    }

    fn depth(&self) -> u64 {
        self.texture(|m| m.desc.depth)
    }

    fn did_modify_data(&self) {
        fatal(self.act(Policy::Fatal, "didModifyData", vec![]));
    }

    fn gpu_resource_id(&self) -> u64 {
        self.gpu_resource_id_value()
    }

    fn height(&self) -> u64 {
        self.texture(|m| m.desc.height)
    }

    fn is_shareable(&self) -> bool {
        self.texture(|m| m.shareable)
    }

    fn mipmap_level_count(&self) -> u64 {
        self.texture(|m| m.desc.mipmap_level_count)
    }

    fn new_shared_texture_handle(
        &self,
    ) -> RaiseResult<Option<<FakePlatform as Platform>::SharedTextureHandle>> {
        let target = self.erase();
        self.make(Policy::Caught, "newSharedTextureHandle", vec![], |w| {
            Some(w.new_obj::<kind::SharedTextureHandle>(Model::Target(target)))
        })
    }

    fn new_texture_view(
        &self,
        pixel_format: u64,
    ) -> RaiseResult<Option<<FakePlatform as Platform>::Texture>> {
        let mut desc = self.view_desc();
        desc.pixel_format = pixel_format;
        desc.resource_index = None;
        desc.force_resource_index = false;
        let parent = self.erase();
        self.make(
            Policy::Caught,
            "newTextureViewWithPixelFormat:",
            vec![Arg::U64(pixel_format)],
            |w| Some(new_texture(w, desc, Some(parent), false)),
        )
    }

    fn new_texture_view_at_index(
        &self,
        pixel_format: u64,
        resource_index: u64,
    ) -> RaiseResult<Option<<FakePlatform as Platform>::Texture>> {
        let mut desc = self.view_desc();
        desc.pixel_format = pixel_format;
        desc.resource_index = Some(resource_index);
        desc.force_resource_index = true;
        let parent = self.erase();
        self.make(
            Policy::Caught,
            "newTextureViewWithPixelFormat:resourceIndex:",
            vec![Arg::U64(pixel_format), Arg::U64(resource_index)],
            |w| Some(new_texture(w, desc, Some(parent), false)),
        )
    }

    fn new_texture_subview(
        &self,
        pixel_format: u64,
        texture_type: u64,
        level_range: NsRange,
        slice_range: NsRange,
    ) -> RaiseResult<Option<<FakePlatform as Platform>::Texture>> {
        let outside = self.view_outside(level_range, slice_range);
        let mut desc = self.view_desc();
        desc.pixel_format = pixel_format;
        desc.texture_type = texture_type;
        desc.mipmap_level_count = level_range.length;
        desc.array_length = slice_range.length;
        desc.resource_index = None;
        desc.force_resource_index = false;
        let parent = self.erase();
        self.make(
            Policy::Caught,
            "newTextureViewWithPixelFormat:textureType:levels:slices:",
            vec![
                Arg::U64(pixel_format),
                Arg::U64(texture_type),
                Arg::val(&level_range),
                Arg::val(&slice_range),
            ],
            |w| (!outside).then(|| new_texture(w, desc, Some(parent), false)),
        )
    }

    fn new_swizzled_texture_subview(
        &self,
        pixel_format: u64,
        texture_type: u64,
        level_range: NsRange,
        slice_range: NsRange,
        swizzle: Swizzle,
    ) -> RaiseResult<Option<<FakePlatform as Platform>::Texture>> {
        let outside = self.view_outside(level_range, slice_range);
        let mut desc = self.view_desc();
        desc.pixel_format = pixel_format;
        desc.texture_type = texture_type;
        desc.mipmap_level_count = level_range.length;
        desc.array_length = slice_range.length;
        desc.swizzle = swizzle;
        desc.resource_index = None;
        desc.force_resource_index = false;
        let parent = self.erase();
        self.make(
            Policy::Caught,
            "newTextureViewWithPixelFormat:textureType:levels:slices:swizzle:",
            vec![
                Arg::U64(pixel_format),
                Arg::U64(texture_type),
                Arg::val(&level_range),
                Arg::val(&slice_range),
                Arg::val(&swizzle),
            ],
            |w| (!outside).then(|| new_texture(w, desc, Some(parent), false)),
        )
    }

    fn new_swizzled_texture_subview_at_index(
        &self,
        pixel_format: u64,
        texture_type: u64,
        levels: NsRange,
        slices: NsRange,
        swizzle: Swizzle,
        resource_index: u64,
    ) -> RaiseResult<Option<<FakePlatform as Platform>::Texture>> {
        let outside = self.view_outside(levels, slices);
        let mut desc = self.view_desc();
        desc.pixel_format = pixel_format;
        desc.texture_type = texture_type;
        desc.mipmap_level_count = levels.length;
        desc.array_length = slices.length;
        desc.swizzle = swizzle;
        desc.resource_index = Some(resource_index);
        desc.force_resource_index = true;
        let parent = self.erase();
        self.make(
            Policy::Caught,
            "newTextureViewWithPixelFormat:textureType:levels:slices:swizzle:resourceIndex:",
            vec![
                Arg::U64(pixel_format),
                Arg::U64(texture_type),
                Arg::val(&levels),
                Arg::val(&slices),
                Arg::val(&swizzle),
                Arg::U64(resource_index),
            ],
            |w| (!outside).then(|| new_texture(w, desc, Some(parent), false)),
        )
    }

    fn new_texture_subview_at_index(
        &self,
        pixel_format: u64,
        texture_type: u64,
        levels: NsRange,
        slices: NsRange,
        resource_index: u64,
    ) -> RaiseResult<Option<<FakePlatform as Platform>::Texture>> {
        let outside = self.view_outside(levels, slices);
        let mut desc = self.view_desc();
        desc.pixel_format = pixel_format;
        desc.texture_type = texture_type;
        desc.mipmap_level_count = levels.length;
        desc.array_length = slices.length;
        desc.resource_index = Some(resource_index);
        desc.force_resource_index = true;
        let parent = self.erase();
        self.make(
            Policy::Caught,
            "newTextureViewWithPixelFormat:textureType:levels:slices:resourceIndex:",
            vec![
                Arg::U64(pixel_format),
                Arg::U64(texture_type),
                Arg::val(&levels),
                Arg::val(&slices),
                Arg::U64(resource_index),
            ],
            |w| (!outside).then(|| new_texture(w, desc, Some(parent), false)),
        )
    }

    fn pixel_format(&self) -> u64 {
        self.texture(|m| m.desc.pixel_format)
    }

    fn protection_options(&self) -> u64 {
        self.texture(|m| m.desc.protection_options)
    }

    fn replace_region(
        &self,
        region: MtlRegion,
        level: u64,
        slice: u64,
        pixel_bytes: HostRange<'_>,
        bytes_per_row: u64,
        bytes_per_image: u64,
    ) -> RaiseResult<()> {
        self.act(
            Policy::Caught,
            "replaceRegion:mipmapLevel:slice:withBytes:bytesPerRow:bytesPerImage:",
            vec![
                Arg::val(&region),
                Arg::U64(level),
                Arg::U64(slice),
                Arg::Ptr(pixel_bytes.ptr().addr()),
                Arg::U64(bytes_per_row),
                Arg::U64(bytes_per_image),
            ],
        )
    }

    fn resource_index(&self) -> u64 {
        self.resource_index_value()
    }

    fn sample_count(&self) -> u64 {
        self.texture(|m| m.desc.sample_count)
    }

    fn texture_type(&self) -> u64 {
        self.texture(|m| m.desc.texture_type)
    }

    fn unique_identifier(&self) -> u64 {
        self.unique_id_value()
    }

    fn usage(&self) -> u64 {
        self.texture(|m| m.desc.usage)
    }

    fn width(&self) -> u64 {
        self.texture(|m| m.desc.width)
    }

    /// Each live texture made as a view of this one is made a view of `onto`, each logged on
    /// the view as [`RETARGET`] with `onto` and its resource index, in the order they were made;
    /// a view of one of them keeps viewing it. A view made of this one later is a view of `onto`
    /// ([`TextureModel::onto`]), and this one is retargeted once, as on the Vulkan platform. A
    /// scripted `Nil` at any view refuses it: no view moves, `None`.
    fn retarget_views(&self, onto: &<FakePlatform as Platform>::Texture) -> Option<u64> {
        if self.texture(|m| m.onto.is_some()) {
            return None;
        }
        let world = self.world();
        let me = self.id();
        let views: Vec<Fk<kind::Texture>> = (world.live(kind::Texture::CLASS).into_iter())
            .filter_map(|id| world.find(id)?.cast::<kind::Texture>())
            .filter(|view| view.texture(|m| m.parent.as_ref().map(|p| p.id())) == Some(me))
            .collect();
        let mut refused = false;
        for view in &views {
            let index = view.resource_index_value();
            let step = view.call(RETARGET, vec![Arg::obj(onto), Arg::U64(index)]);
            refused |= matches!(step, Step::Nil);
        }
        if refused {
            return None;
        }
        for view in &views {
            view.with_model_mut(|m: &mut TextureModel| m.parent = Some(onto.erase()));
        }
        self.with_model_mut(|m: &mut TextureModel| m.onto = Some(onto.id()));
        Some(crate::core::num::ToU64::to_u64(views.len()))
    }
}

impl Heap<FakePlatform> for Fk<kind::Heap> {
    fn gpu_address(&self) -> u64 {
        self.heap(|m| m.gpu_address)
    }

    /// Of a heap over host memory, where the world gives one
    /// ([`World::give_import_captures`]).
    ///
    /// [`World::give_import_captures`]: crate::core::testkit::objects::World::give_import_captures
    fn import_capture(&self) -> Option<ImportCapture> {
        let (over, at, size) = self.heap(|m| (m.over_host_memory, m.gpu_address, m.size));
        (over.then(|| self.world().import_capture(at, size))).flatten()
    }

    fn new_buffer_of_length(
        &self,
        length: u64,
        options: u64,
        offset: u64,
    ) -> RaiseResult<Option<<FakePlatform as Platform>::Buffer>> {
        let (base, gpu, size) = match &self.state().model {
            Model::Heap(m) => (m.mem.as_ref().map(|r| r.addr()), m.gpu_address, m.size),
            _ => (None, 0, 0),
        };
        // Placed as the Vulkan platform places one (its `misplaced`): in a placement heap, of
        // the heap's modes, at a multiple of 256 bytes; else nil.
        let misplaced = self.heap(|m| {
            m.heap_type != HEAP_TYPE_PLACEMENT
                || (options ^ m.options) & HEAP_MODES != 0
                || !offset.is_multiple_of(HEAP_BUFFER_ALIGNMENT)
        });
        let heap = self.erase();
        self.make(
            Policy::Caught,
            "newBufferWithLength:options:offset:",
            vec![Arg::U64(length), Arg::U64(options), Arg::U64(offset)],
            |w| {
                // A buffer past the heap's end is refused, nil, as the Vulkan platform refuses it.
                if misplaced || offset.checked_add(length).is_none_or(|end| end > size) {
                    return None;
                }
                let contents = base.map_or(HostPtr::NULL, |b| b.wrapping_add(offset));
                let b = new_buffer(
                    w,
                    length,
                    options,
                    Backing::At(contents),
                    Some(gpu.wrapping_add(offset)),
                )?;
                if let Model::Buffer(m) = &mut b.state().model {
                    m.heap = Some(heap);
                }
                Some(b)
            },
        )
    }

    fn new_texture(
        &self,
        descriptor: &<FakePlatform as Platform>::TextureDescriptor,
        offset: u64,
    ) -> RaiseResult<Option<<FakePlatform as Platform>::Texture>> {
        let desc = descriptor.desc();
        let parent = self.erase();
        // Placed as the Vulkan platform places one (metal2vulkan-runtime's `HeapTexturePlace`,
        // the platform's `misplaced`): in a placement heap, of the heap's modes where the
        // descriptor sets its options, inside the heap, at a multiple of its alignment, all its
        // bytes before the heap's end, by the fake's size and alignment
        // (`heapTextureSizeAndAlignWithDescriptor:`); else nil.
        let fit = super::device::heap_texture_fit(&desc);
        let asked = descriptor.options_if_set();
        let misplaced = self.heap(|m| {
            let past = offset.checked_add(fit.size).is_none_or(|end| end > m.size);
            let other_mode = asked.is_some_and(|asked| (asked ^ m.options) & HEAP_MODES != 0);
            m.heap_type != HEAP_TYPE_PLACEMENT
                || other_mode
                || offset >= m.size
                || past
                || !offset.is_multiple_of(fit.align)
        });
        self.make(
            Policy::Caught,
            "newTextureWithDescriptor:offset:",
            vec![Arg::obj(descriptor), Arg::U64(offset)],
            |w| {
                (!misplaced).then(|| {
                    let texture = new_texture(w, desc, Some(parent), false);
                    let lies = TextureLies::InHeap { offset };
                    texture.with_model_mut(|m: &mut TextureModel| m.lies = Some(lies));
                    texture
                })
            },
        )
    }

    fn resource_options(&self) -> u64 {
        self.heap(|m| m.options)
    }

    fn set_purgeable_state(&self, state: u64) -> RaiseResult<u64> {
        self.thr(
            Policy::Caught,
            "setPurgeableState:",
            vec![Arg::U64(state)],
            || self.purgeable_swap(state),
        )
    }

    fn storage_mode(&self) -> u64 {
        self.heap(|m| m.options.wrapping_shr(4) & 0xf)
    }
}

impl SamplerState for Fk<kind::SamplerState> {
    fn gpu_resource_id(&self) -> u64 {
        self.gpu_resource_id_value()
    }

    fn resource_index(&self) -> u64 {
        self.resource_index_value()
    }
}

impl DepthStencilState for Fk<kind::DepthStencilState> {
    fn gpu_resource_id(&self) -> RaiseResult<u64> {
        self.thr(Policy::Caught, "gpuResourceID", vec![], || {
            self.gpu_resource_id_value()
        })
    }

    fn resource_index(&self) -> RaiseResult<u64> {
        self.thr(Policy::Caught, "resourceIndex", vec![], || {
            self.resource_index_value()
        })
    }
}

/// Whether rt refuses a visible function table of `function_count` entries, by its length rule:
/// the table's words, its header and then four bytes an entry, pass `MAX_BUFFER_LENGTH`
/// (`Refusal::BufferTooLong`).
pub(super) fn rt_refuses_function_table(function_count: u64) -> bool {
    metal2vulkan::bind::function_table_entry_offset(0)
        .saturating_add(function_count.saturating_mul(4))
        > metal2vulkan_runtime::MAX_BUFFER_LENGTH
}

impl ComputePipeline<FakePlatform> for Fk<kind::ComputePipeline> {
    fn gpu_resource_id(&self) -> u64 {
        self.gpu_resource_id_value()
    }

    /// A new handle each ask; a script answers nil for a function the state does not link.
    fn function_handle(
        &self,
        function: &<FakePlatform as Platform>::Function,
    ) -> RaiseResult<Option<<FakePlatform as Platform>::FunctionHandle>> {
        self.make(
            Policy::Caught,
            "functionHandleWithFunction:",
            vec![Arg::obj(function)],
            |w| Some(w.new_obj(Model::None)),
        )
    }

    /// A table of `function_count` null entries, with a fresh `gpuResourceID`; nil where rt
    /// refuses the table (`rt_refuses_function_table`), as the Vulkan platform answers.
    fn new_visible_function_table(
        &self,
        function_count: u64,
    ) -> RaiseResult<Option<<FakePlatform as Platform>::VisibleFunctionTable>> {
        let refused = rt_refuses_function_table(function_count);
        self.make(
            Policy::Caught,
            "newVisibleFunctionTableWithDescriptor:",
            vec![Arg::U64(function_count)],
            |w| {
                if refused {
                    return None;
                }
                let mut common = super::common(w, None);
                if let Some(at) = made_again::take_place() {
                    common.gpu_resource_id = at;
                }
                Some(w.new_obj(Model::FunctionTable(
                    super::function_table::FunctionTableModel {
                        common,
                        count: function_count,
                        set: Default::default(),
                    },
                )))
            },
        )
    }

    /// Where rt makes the table: its header and four bytes an entry.
    fn visible_function_table_length(&self, function_count: u64) -> Option<u64> {
        let count = u32::try_from(function_count).ok()?;
        (!rt_refuses_function_table(function_count))
            .then(|| metal2vulkan::bind::function_table_entry_offset(count))
    }

    fn imageblock_memory_length(&self, imageblock_dimensions: MtlSize) -> RaiseResult<u64> {
        self.thr(
            Policy::Caught,
            "imageblockMemoryLengthForDimensions:",
            vec![Arg::val(&imageblock_dimensions)],
            Default::default,
        )
    }

    fn max_total_threads_per_threadgroup(&self) -> u64 {
        1024
    }

    fn resource_index(&self) -> u64 {
        self.resource_index_value()
    }

    fn static_threadgroup_memory_length(&self) -> u64 {
        self.with_model(|m: &PipelineModel| m.static_threadgroup_memory_length)
    }

    fn support_indirect_command_buffers(&self) -> bool {
        true
    }

    fn thread_execution_width(&self) -> u64 {
        32
    }

    fn unique_identifier(&self) -> u64 {
        self.unique_id_value()
    }

    /// Logged as [`TEXTURE_SLOT_WRITES`]; the script's answer, else none known.
    fn texture_slot_writes(&self, index: u64) -> Option<bool> {
        self.get_logged(TEXTURE_SLOT_WRITES, vec![Arg::U64(index)], || None)
    }

    /// Noted beside the call log
    /// ([`World::prepared`](super::super::objects::World::prepared)), and held where the test
    /// asked, then the script's step for [`PREPARE`]: a death dies here; it makes nothing. Where
    /// the test had it refuse for a stage
    /// ([`FakeStages::refuse_next_prepare`](crate::core::testkit::stages::FakeStages::refuse_next_prepare)),
    /// it hands the stage to the fills, and waits for nothing.
    fn prepare_dispatch(
        &self,
        dispatch: Dispatch,
        threads: MtlSize,
        lengths: &[(u64, u64)],
        imageblock: [u64; 2],
    ) {
        let world = self.world();
        world.note_prepared(prepared(self, dispatch, threads, lengths, imageblock));
        let class = <kind::ComputePipeline as Kind>::CLASS;
        let step = world.script.next_for(self.id(), class, PREPARE);
        step.getter(PREPARE);
        if let Some(stage) = world.stages().prepare_refusal() {
            let _ = world.stages().fills().fill(stage, Site::MakeAhead);
        }
    }

    /// The world's key of the dispatch
    /// ([`World::key_dispatches`](super::super::objects::World::key_dispatches)): by default one
    /// of the state and the dispatch's own, made where the test said so
    /// ([`World::variants_made`](super::super::objects::World::variants_made)). Not logged, as
    /// its make ahead is not.
    fn dispatch_variant(
        &self,
        dispatch: Dispatch,
        threads: MtlSize,
        lengths: &[(u64, u64)],
        imageblock: [u64; 2],
    ) -> Option<(FakeVariant, bool)> {
        self.world()
            .dispatch_variant(prepared(self, dispatch, threads, lengths, imageblock))
    }

    /// Noted beside the call log, then scripted as [`FINISH`] (this module's `finish`).
    fn finish(&self) -> Result<(), String> {
        finish(
            self.world(),
            self.id(),
            <kind::ComputePipeline as Kind>::CLASS,
        )
    }
}

/// The fake's name for [`ComputePipeline::prepare_dispatch`] in the script, which no selector of
/// Metal's is. A make ahead is not in the call log
/// ([`World::prepared`](super::super::objects::World::prepared)).
pub const PREPARE: &str = "prepareDispatch";

/// The fake's name for [`ComputePipeline::finish`] and [`RenderPipeline::finish`] in the script,
/// which no selector of Metal's is. A finish is not in the call log: it reaches nothing the
/// guest sees, and the device's compile threads make it at no fixed place among the logged
/// calls.
pub const FINISH: &str = "finishPipeline";

/// A pipeline state's finish, `state`'s of class `class`: noted with its thread's name
/// ([`World::finished`]), then the script's step for [`FINISH`]: a held step holds the thread
/// until the test lets it go, an error is the finish's failure, its description, and a death
/// dies here; else it succeeds.
fn finish(world: &World, state: ObjId, class: &'static str) -> Result<(), String> {
    world.note_finished(state);
    let step = world.script.next_for(state, class, FINISH);
    step.getter(FINISH);
    match step {
        Step::Error(error) => Err(error.description),
        _ => Ok(()),
    }
}

/// A dispatch of `state`, of `threads` threads a threadgroup with the threadgroup memory
/// `lengths` and the imageblock size `imageblock`, as the world notes its make ahead.
fn prepared(
    state: &Fk<kind::ComputePipeline>,
    dispatch: Dispatch,
    threads: MtlSize,
    lengths: &[(u64, u64)],
    [width, height]: [u64; 2],
) -> Prepared {
    let size = |s: MtlSize| (s.width, s.height, s.depth);
    let dispatch = match dispatch {
        Dispatch::Threads(s) => PreparedGrid::Threads(s.width, s.height, s.depth),
        Dispatch::Threadgroups(s) => PreparedGrid::Threadgroups(s.width, s.height, s.depth),
        Dispatch::ThreadgroupsIndirect => PreparedGrid::ThreadgroupsIndirect,
    };
    Prepared {
        state: state.id(),
        dispatch,
        threads: size(threads),
        lengths: lengths.to_vec(),
        imageblock: (width, height),
    }
}

/// The fake's name for [`ComputePipeline::texture_slot_writes`] and
/// [`RenderPipeline::texture_slot_writes`] in the call log and the script, which no selector of
/// Metal's is: a render pipeline's call takes its function's [`RenderFunction`] as its index in
/// the enum's order, then the slot.
pub const TEXTURE_SLOT_WRITES: &str = "textureSlotWrites";

impl RenderPipeline for Fk<kind::RenderPipeline> {
    fn gpu_resource_id(&self) -> u64 {
        self.gpu_resource_id_value()
    }

    fn imageblock_memory_length(&self, imageblock_dimensions: MtlSize) -> RaiseResult<u64> {
        self.thr(
            Policy::Caught,
            "imageblockMemoryLengthForDimensions:",
            vec![Arg::val(&imageblock_dimensions)],
            Default::default,
        )
    }

    fn imageblock_sample_length(&self) -> u64 {
        0
    }

    fn max_total_threads_per_threadgroup(&self) -> u64 {
        1024
    }

    fn max_total_threads_per_object_threadgroup(&self) -> u64 {
        self.with_model(|m: &PipelineModel| m.mesh.object_threads)
    }

    fn max_total_threads_per_mesh_threadgroup(&self) -> u64 {
        self.with_model(|m: &PipelineModel| m.mesh.mesh_threads)
    }

    fn object_thread_execution_width(&self) -> u64 {
        self.with_model(|m: &PipelineModel| m.mesh.object_width)
    }

    fn mesh_thread_execution_width(&self) -> u64 {
        self.with_model(|m: &PipelineModel| m.mesh.mesh_width)
    }

    fn max_total_threadgroups_per_mesh_grid(&self) -> u64 {
        self.with_model(|m: &PipelineModel| m.mesh.grid)
    }

    fn resource_index(&self) -> u64 {
        self.resource_index_value()
    }

    fn support_indirect_command_buffers(&self) -> bool {
        true
    }

    fn threadgroup_size_matches_tile_size(&self) -> bool {
        true
    }

    fn unique_identifier(&self) -> u64 {
        self.unique_id_value()
    }

    /// Logged as [`TEXTURE_SLOT_WRITES`]; the script's answer, else none known.
    fn texture_slot_writes(&self, function: RenderFunction, index: u64) -> Option<bool> {
        let function = match function {
            RenderFunction::Vertex => 0,
            RenderFunction::Fragment => 1,
            RenderFunction::Tile => 2,
            RenderFunction::Object => 3,
            RenderFunction::Mesh => 4,
        };
        let args = vec![Arg::U64(function), Arg::U64(index)];
        self.get_logged(TEXTURE_SLOT_WRITES, args, || None)
    }

    /// Noted beside the call log, then scripted as [`FINISH`] (this module's `finish`).
    fn finish(&self) -> Result<(), String> {
        finish(
            self.world(),
            self.id(),
            <kind::RenderPipeline as Kind>::CLASS,
        )
    }
}

impl Library<FakePlatform> for Fk<kind::Library> {
    fn function_names(&self) -> Vec<String> {
        match &self.state().model {
            Model::Names(names) | Model::Library { names, .. } => names.clone(),
            _ => Vec::new(),
        }
    }

    /// The bytes' first 32, with their length in the last 8: the fake hashes nothing.
    fn content_hash(&self) -> Option<[u8; 32]> {
        let bytes = self.bytes()?;
        let mut hash = [0; 32];
        for (to, from) in hash.iter_mut().zip(&bytes) {
            *to = *from;
        }
        hash[24..].copy_from_slice(&bytes.len().to_le_bytes());
        Some(hash)
    }

    fn bytes(&self) -> Option<Vec<u8>> {
        match &self.state().model {
            Model::Library { bytes, .. } => Some(bytes.to_vec()),
            _ => None,
        }
    }

    fn new_function(
        &self,
        on: OnFault,
        function_name: &str,
    ) -> RaiseResult<Option<<FakePlatform as Platform>::Function>> {
        let name = function_name.to_owned();
        self.make(
            Policy::On(on),
            "newFunctionWithName:",
            vec![Arg::Str(function_name.to_owned())],
            |w| Some(w.new_obj::<kind::Function>(Model::Names(vec![name]))),
        )
    }

    fn new_function_with_constants(
        &self,
        on: OnFault,
        function_name: &str,
        constants: &[crate::core::platform::resource::FunctionConstant],
    ) -> RaiseResult<Option<<FakePlatform as Platform>::Function>> {
        let name = function_name.to_owned();
        let mut args = vec![Arg::Str(function_name.to_owned())];
        for c in constants {
            args.push(Arg::U64(u64::from(c.index)));
            args.push(Arg::U64(u64::from(c.data_type)));
            args.push(Arg::Bytes(c.value.to_vec()));
        }
        self.make(
            Policy::On(on),
            "newFunctionWithName:constantValues:error:",
            args,
            |w| Some(w.new_obj::<kind::Function>(Model::Names(vec![name]))),
        )
    }

    fn new_function_with_options(
        &self,
        on: OnFault,
        function_name: &str,
        constants: &[crate::core::platform::resource::FunctionConstant],
        options: u64,
        specialized_name: Option<&str>,
    ) -> RaiseResult<Option<<FakePlatform as Platform>::Function>> {
        let name = specialized_name.unwrap_or(function_name).to_owned();
        let mut args = vec![
            Arg::Str(function_name.to_owned()),
            Arg::U64(options),
            Arg::Str(specialized_name.unwrap_or_default().to_owned()),
        ];
        for c in constants {
            args.push(Arg::U64(u64::from(c.index)));
            args.push(Arg::U64(u64::from(c.data_type)));
            args.push(Arg::Bytes(c.value.to_vec()));
        }
        self.make(
            Policy::On(on),
            "newFunctionWithDescriptor:error:",
            args,
            |w| Some(w.new_obj::<kind::Function>(Model::Names(vec![name]))),
        )
    }
}

impl Fk<kind::Texture> {
    /// Makes `protectionOptions` answer `options`.
    pub fn set_protection_options(&self, options: u64) {
        self.with_model_mut(|m: &mut TextureModel| m.desc.protection_options = options);
    }

    /// Makes `storageMode` answer `mode`: bits 4-7 of the resource options.
    pub fn set_storage_mode(&self, mode: u64) {
        self.with_model_mut(|m: &mut TextureModel| {
            let options = m.desc.resource_options;
            m.desc.resource_options = (options & !0xf0) | (mode.wrapping_shl(4) & 0xf0);
        });
    }
}

impl Fk<kind::Heap> {
    /// `f` of the heap's model; the default of `T` for a heap a test made with no model.
    fn heap<T: Default>(&self, f: impl FnOnce(&super::super::objects::HeapModel) -> T) -> T {
        match &self.state().model {
            Model::Heap(m) => f(m),
            _ => T::default(),
        }
    }
}

/// A compute or render pipeline state's model.
#[derive(Debug, Default)]
pub struct PipelineModel {
    /// Common resource state.
    pub common: ResourceCommon,
    /// A compute pipeline's `staticThreadgroupMemoryLength`.
    pub static_threadgroup_memory_length: u64,
    /// The name of the function a compute pipeline was made from by
    /// `newComputePipelineStateWithFunction:error:`, whose stand-in its dispatches run
    /// ([`crate::core::testkit::stand_in`]); `None` for any other pipeline.
    pub function: Option<String>,
    /// A mesh render pipeline's answers, in the order of [`MeshLimits`]'s fields (all 0 for any
    /// other pipeline).
    pub mesh: MeshLimits,
}

/// What a fake mesh render pipeline answers for its stages' limits.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct MeshLimits {
    /// `maxTotalThreadsPerObjectThreadgroup`.
    pub object_threads: u64,
    /// `maxTotalThreadsPerMeshThreadgroup`.
    pub mesh_threads: u64,
    /// `objectThreadExecutionWidth`.
    pub object_width: u64,
    /// `meshThreadExecutionWidth`.
    pub mesh_width: u64,
    /// `maxTotalThreadgroupsPerMeshGrid`.
    pub grid: u64,
}

impl Fk<kind::ComputePipeline> {
    /// Makes `staticThreadgroupMemoryLength` answer `length`.
    pub fn set_static_threadgroup_memory_length(&self, length: u64) {
        self.with_model_mut(|m: &mut PipelineModel| m.static_threadgroup_memory_length = length);
    }
}
