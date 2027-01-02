//! Platform traits for Metal resources and state objects: `GpuResource`, `Buffer`, `Texture`,
//! `Heap`, `SamplerState` (architecture 4.1's `StateObject`), `ComputePipeline`, `RenderPipeline`,
//! `Library`. The tables a compute pipeline state makes are `function_table`'s.
//!
//! Conventions (architecture 4.2): one method per selector core sends; each doc line is
//! `sel: <selector> [SPI]`. Integer widths
//! follow the runtime's encodings (D41), as `method_getTypeEncoding` reads them on the AGX
//! classes (macOS 26.7), where a declaration in the headers differs. A platform dies at a send Metal
//! raises at. A handle argument core can pass as nil is `Option<&P::X>`; one it never passes as nil
//! is `&P::X`.

use std::any::Any;
use std::sync::Arc;

use super::device::Owner;
use super::host_range::HostRange;
use super::made_again::ImportCapture;
use super::texture_contents::{Contents, ContentsInfo};
use super::types::{MtlRegion, MtlSize, NsRange, Swizzle};
use super::values::SurfacePlane;
use super::{Encoded, Handle, Platform};
use crate::core::host::HostPtr;

/// Architecture 4.1's name for the sampler state's bound (`type SamplerState: StateObject`).
pub use self::SamplerState as StateObject;

/// Pages of a guest's memory a texture is to read later
/// ([`new_tiled_texture_over_pages`](super::device::GpuDevice::new_tiled_texture_over_pages)):
/// nothing of them is mapped or imported until then.
pub struct HostPages {
    /// The runs of the guest's RAM that hold them, each its guest address and its length, whole
    /// pages, in the order the pages' bytes run.
    pub runs: Vec<(u64, u64)>,
    /// Their bytes.
    pub length: u64,
    /// What maps the pages of runs like these, of any number of `HostPages` it was given to, side
    /// by side.
    pub map: MapPages,
}

/// Maps the pages of the runs it is given, in their order, side by side; `None` where they cannot be
/// mapped. The same for every [`HostPages`] of a device.
pub type MapPages = Arc<dyn Fn(&[(u64, u64)]) -> Option<MappedPages> + Send + Sync>;

/// Pages of the guest's memory mapped side by side ([`MapPages`]).
pub struct MappedPages {
    /// Their first byte.
    pub first: HostPtr,
    /// Their bytes.
    pub length: u64,
    /// What keeps them mapped until it drops.
    pub hold: Box<dyn Any + Send>,
}

/// `MTLResource`: the selectors core sends to buffers and textures through the protocol they share.
pub trait GpuResource<P: Platform>: Handle {
    /// sel: device
    fn device(&self) -> Option<P::Device>;
    /// sel: resourceOptions
    fn resource_options(&self) -> u64;
    /// sel: setLabel:
    fn set_label(&self, label: &str);
    /// sel: storageMode
    fn storage_mode(&self) -> u64;
}

/// `MTLBuffer` (with `MTLBufferSPI`).
pub trait Buffer<P: Platform>: GpuResource<P> {
    /// sel: contents
    /// The buffer's CPU address; core reads and writes through it (never NULL-checked).
    fn contents(&self) -> HostPtr;
    /// No Metal counterpart: has the host map the pages of [`Self::contents`] now, so that no later
    /// read or write of them waits for the driver to: for a buffer nobody uses yet, while no other
    /// thread has the platform make memory. Changes no byte. Nothing by default, and nothing on a
    /// host whose mappings are whole from the start.
    fn map_pages(&self) {}
    /// sel: didModifyRange:
    fn did_modify_range(&self, range: NsRange);
    /// No Metal counterpart: `didModifyRange:` of a buffer no other byte of which changed since
    /// the last, which brings the range alone to its GPU copy. A `didModifyRange:` may bring more
    /// of a buffer the GPU wrote nothing of, as an AMD Mac's does.
    fn did_modify_range_only(&self, range: NsRange);
    /// No Metal counterpart: whether a command may have written the GPU's own copy of a `Managed`
    /// buffer, from which on a `didModifyRange:` brings the range alone. A buffer made again for a
    /// VM that comes back is a new one, which a use for writing has it be so again.
    fn gpu_wrote(&self) -> bool;
    /// sel: gpuAddress SPI
    fn gpu_address(&self) -> u64;
    /// sel: length
    fn length(&self) -> u64;
    /// sel: newTextureWithDescriptor:offset:bytesPerRow:
    fn new_texture_for(
        &self,
        by: Owner<'_, P>,
        descriptor: &P::TextureDescriptor,
        offset: u64,
        bytes_per_row: u64,
    ) -> Option<P::Texture>;
    /// [`Self::new_texture_for`] by [`Owner::Device`], a test's.
    #[cfg(any(test, feature = "testkit"))]
    fn new_texture(
        &self,
        descriptor: &P::TextureDescriptor,
        offset: u64,
        bytes_per_row: u64,
    ) -> Option<P::Texture> {
        self.new_texture_for(Owner::Device, descriptor, offset, bytes_per_row)
    }
    /// sel: newTiledTextureWithDescriptor:offset:bytesPerRow: SPI
    /// A 2D texture of one level or more over the buffer's bytes from `offset`, rows
    /// `bytes_per_row` apart: a copy of them, its other levels made from them, taken at its first
    /// use and again at the first after a `didModifyData` or a `replaceRegion:` of level 0.
    fn new_tiled_texture_for(
        &self,
        by: Owner<'_, P>,
        descriptor: &P::TextureDescriptor,
        offset: u64,
        bytes_per_row: u64,
    ) -> Option<P::Texture>;
    /// [`Self::new_tiled_texture_for`] by [`Owner::Device`], a test's.
    #[cfg(any(test, feature = "testkit"))]
    fn new_tiled_texture(
        &self,
        descriptor: &P::TextureDescriptor,
        offset: u64,
        bytes_per_row: u64,
    ) -> Option<P::Texture> {
        self.new_tiled_texture_for(Owner::Device, descriptor, offset, bytes_per_row)
    }
    /// sel: newTextureWithDescriptor:iosurface:plane: over the buffer — Metal's IOSurface
    /// creator, where the buffer stands for the surface: its first byte is the surface's base
    /// address, `plane` says where the asked plane lies in it, and the facts, where given, what
    /// the texture reads of the surface besides (plane 1 of a two-plane YCbCr or XR10 texture,
    /// the surface's range and matrix). The texture lies over the buffer's bytes, as one of
    /// `newTextureWithDescriptor:offset:bytesPerRow:` does. A platform that makes no such
    /// texture over a buffer answers as that creator answers.
    fn new_texture_over_surface_plane_for(
        &self,
        by: Owner<'_, P>,
        descriptor: &P::TextureDescriptor,
        plane: SurfacePlane,
    ) -> Option<P::Texture>;
    /// [`Self::new_texture_over_surface_plane_for`] by [`Owner::Device`], a test's.
    #[cfg(any(test, feature = "testkit"))]
    fn new_texture_over_surface_plane(
        &self,
        descriptor: &P::TextureDescriptor,
        plane: SurfacePlane,
    ) -> Option<P::Texture> {
        self.new_texture_over_surface_plane_for(Owner::Device, descriptor, plane)
    }
    /// No Metal counterpart: the buffer's memory as a new OS handle another API imports,
    /// with what the import names ([`ExportedMemory`]), where the buffer was made exportable
    /// ([`GpuDevice::new_exportable_buffer_of_length`](super::device::GpuDevice::new_exportable_buffer_of_length)).
    /// `Err` says why not: the default, and a buffer made as any other.
    fn export_memory(&self) -> Result<ExportedMemory, String> {
        Err("the platform exports no buffer's memory".to_owned())
    }
    /// No Metal counterpart: the buffer's memory as a new dma-buf of its allocation, with what an
    /// import names ([`ExportedMemory`], its `fd` a dma-buf), where the buffer was made so
    /// ([`GpuDevice::new_exportable_buffer_of_length`](super::device::GpuDevice::new_exportable_buffer_of_length)).
    /// `Err` says why not: the default, and a buffer made as any other.
    fn export_dma_buf(&self) -> Result<ExportedMemory, String> {
        Err("the platform exports no buffer's memory as a dma-buf".to_owned())
    }
    /// No Metal counterpart: says that another API wrote the buffer's exported memory
    /// ([`Buffer::export_memory`], [`Buffer::export_dma_buf`]) and that the caller waited for
    /// those writes (a CUDA stream's synchronize, VA-API's `vaSyncSurface`), so that the device's
    /// later reads of the buffer see them. Called once after each such write, while no command
    /// buffer that uses the buffer is in flight. `Ok` by default, for a platform whose devices
    /// need no acquire of memory another API wrote; `Err` says why the platform's device will not
    /// read the writes.
    fn external_write_done(&self) -> Result<(), String> {
        Ok(())
    }
    /// No Metal counterpart: makes the memory of a buffer made deferred
    /// ([`GpuDevice::new_deferred_buffer_of_length`](super::device::GpuDevice::new_deferred_buffer_of_length))
    /// where it is not made yet, once, as zeros: whether the buffer holds its memory, `false`
    /// where the platform refused it. The caller makes it so ahead of each use of the buffer that
    /// can answer a refusal: a copy it does not make, a command that names the buffer dropped and
    /// its command buffer failed ([`CommandBuffer::fail_out_of_memory`](super::command::CommandBuffer::fail_out_of_memory)).
    /// `true` by default, for every buffer of a platform that defers none. `made_for` is the use
    /// it is made for, which the platform's counts may name.
    fn make_memory(&self, made_for: MemoryFor) -> bool {
        let _ = made_for;
        true
    }
    /// No Metal counterpart: whether the buffer holds its memory: any but one made deferred whose
    /// memory is not made yet ([`Self::make_memory`]). `true` by default.
    fn memory_made(&self) -> bool {
        true
    }
    /// No Metal counterpart: the copy of host pages the buffer lies over, where the platform made
    /// it over one, which a command buffer that may reach the buffer through memory with no use
    /// naming it brings up to date ([`EscapedCopies`](super::command::EscapedCopies)). `None` by
    /// default, where the platform keeps no copy.
    fn escaped_copy(&self) -> Option<super::command::EscapedCopy> {
        None
    }
    /// No Metal counterpart: what takes the memory the platform made for host pages, in which the
    /// buffer lies, at its GPU address again in another process
    /// ([`made_again`](super::made_again)): its import of the pages or its copy of them. `None`
    /// for a buffer that lies in no such memory, and where the platform or its driver gives none
    /// back at its address, as by default.
    fn import_capture(&self) -> Option<ImportCapture> {
        None
    }
    /// No Metal counterpart: whether a texture of `descriptor`, of one level, over the buffer's
    /// bytes from `offset`, rows `bytes_per_row` apart, as [`Buffer::new_texture`] makes one,
    /// lies in place over them, reading and writing them as they lie: `Some(false)` where the
    /// platform makes it an image of its own, which it copies the bytes into and back. It makes
    /// nothing. `None` where the platform cannot tell, as by default. Asked after such a make, for
    /// the counts of textures over buffers (reims-vgpu's `graphics::decode::creator`), and before
    /// one, for a `Managed` texture whose copies the host picks (`graphics::decode::managed`).
    fn texture_lies_in_place(
        &self,
        descriptor: &P::TextureDescriptor,
        offset: u64,
        bytes_per_row: u64,
    ) -> Option<bool> {
        let _ = (descriptor, offset, bytes_per_row);
        None
    }
}

/// No Metal counterpart: the use a deferred buffer's memory is made ahead of
/// ([`Buffer::make_memory`]), which the platform's counts may name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryFor {
    /// A write one shape of a surface took, reconciled into the others through the buffer.
    Reconcile,
    /// A fill of the buffer from a surface's pages.
    Fill,
    /// A fill of a surface's shapes from the buffer.
    FillShapes,
    /// A copy of the buffer into a surface's pages.
    WriteBack,
    /// A surface's download.
    Download,
    /// A surface's release.
    Release,
    /// A command of the guest's that names the buffer itself.
    Command,
    /// A texture made over the buffer's bytes.
    Texture,
}

/// A buffer's memory, exported for another API to import: from [`Buffer::export_memory`], an
/// opaque file descriptor (Unix: `VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT`) or opaque Win32
/// NT handle (Windows: `VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT`) of its allocation,
/// which CUDA's `cuImportExternalMemory` takes with the allocation's size and whether it is
/// dedicated, and the buffer's place in it, which `cuExternalMemoryGetMappedBuffer` takes; from
/// [`Buffer::export_dma_buf`], a dma-buf of the allocation, which VA-API imports with the planes'
/// offsets in it (the buffer's own offset added). The buffer must outlive what the importer reads
/// or writes through it.
#[derive(Debug)]
pub struct ExportedMemory {
    /// A new file descriptor on Unix: an import that succeeds takes it, else dropping it closes it.
    #[cfg(unix)]
    pub fd: std::os::fd::OwnedFd,
    /// A new NT handle on Windows: the importer duplicates/retains its own reference and dropping
    /// this closes it.
    #[cfg(windows)]
    pub handle: std::os::windows::io::OwnedHandle,
    /// The allocation's bytes.
    pub allocation_size: u64,
    /// The buffer's first byte in the allocation.
    pub offset: u64,
    /// The buffer's bytes.
    pub length: u64,
    /// Whether the allocation is the buffer's dedicated one, which an import names so.
    pub dedicated: bool,
}

/// No Metal counterpart: the kind of handle an exported surface's memory is shared through
/// ([`GpuDevice::new_exported_surface`](super::device::GpuDevice::new_exported_surface)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurfaceHandle {
    /// An opaque handle (opaque fd on Unix, opaque Win32 NT handle on Windows), which CUDA
    /// imports (NVDEC's landing).
    Opaque,
    /// A dma-buf, which VA-API imports.
    DmaBuf,
}

/// No Metal counterpart: one plane of an exported surface: a 2D texture of one level, slice and
/// sample, of `pixel_format` (a colour format of one texel an element), `width` by `height`, of
/// Metal's `usage`, with `rows_below` rows of room below its own before the next plane's start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurfacePlaneDesc {
    /// The plane's `MTLPixelFormat`.
    pub pixel_format: u64,
    /// Its width in texels.
    pub width: u64,
    /// Its height in texels.
    pub height: u64,
    /// Its texture's `MTLTextureUsage`.
    pub usage: u64,
    /// Rows of room below its own, before the next plane's start.
    pub rows_below: u32,
}

/// No Metal counterpart: what
/// [`GpuDevice::new_exported_surface`](super::device::GpuDevice::new_exported_surface) makes: the
/// planes, in their order in memory, shared through `handle`, their one pitch a multiple of
/// `pitch_multiple` and each plane after the first starting on a multiple of `start_multiple`
/// (the other API's rules).
#[derive(Clone, Copy, Debug)]
pub struct SurfaceDesc<'a> {
    /// The handle the memory is shared through.
    pub handle: SurfaceHandle,
    /// What the planes' one pitch is a multiple of; at least 1.
    pub pitch_multiple: u64,
    /// What each plane's start after the first is a multiple of; at least 1.
    pub start_multiple: u64,
    /// The planes, in their order in memory.
    pub planes: &'a [SurfacePlaneDesc],
}

/// No Metal counterpart: where a plane of an exported surface lies in its memory, as the other
/// API imports it: its first byte, and the bytes from one of its rows to the next, the surface's
/// one pitch. Plane 0 lies at 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurfacePlaneLayout {
    /// The plane's first byte in the memory.
    pub offset: u64,
    /// Bytes from one of its rows to the next.
    pub row_pitch: u64,
}

/// No Metal counterpart: an exported surface's memory, which its planes' textures lie in
/// ([`ExportedSurface`]), and what another API does with it.
pub trait SurfaceMemory: Send + Sync {
    /// The memory as a new descriptor of the surface's handle, with what an import names: the
    /// whole allocation from its first byte ([`ExportedMemory::offset`] 0), and whether it is a
    /// dedicated allocation. `Err` says why not.
    fn export(&self) -> Result<ExportedMemory, String>;
    /// Says that another API wrote the memory and that the caller waited for those writes, as
    /// [`Buffer::external_write_done`] says of a buffer's: the device's later reads of the planes
    /// see them. `Err` says why the device will not.
    fn external_writes_done(&self) -> Result<(), String>;
    /// The kind of handle the memory is shared through.
    fn handle(&self) -> SurfaceHandle;
    /// Whether the planes' textures lie in the shared memory itself; else each is the
    /// platform's copy, which it moves the bytes into and back.
    fn in_place(&self) -> bool;
    /// Each plane's place in the memory, in the description's order.
    fn layout(&self) -> &[SurfacePlaneLayout];
}

/// No Metal counterpart: an exported surface
/// ([`GpuDevice::new_exported_surface`](super::device::GpuDevice::new_exported_surface)): each
/// plane's texture, in the description's order, made with no resource index of the guest's, and
/// the memory they lie in. The textures and the memory go together: a texture made as a view of
/// a plane's holds the memory.
pub struct ExportedSurface<P: Platform> {
    /// Each plane's texture, in the description's order.
    pub planes: Vec<P::Texture>,
    /// The memory they lie in.
    pub memory: std::sync::Arc<dyn SurfaceMemory>,
}

/// No Metal counterpart: one plane of a surface over Direct3D 11 textures that another API
/// writes ([`GpuDevice::import_d3d11_surface`](super::device::GpuDevice::import_d3d11_surface)).
/// The plane is the shared 2D texture `handle` names, of one level, slice and sample, and its
/// elements are `image_format`'s, and it was made with `bind_flags`. Its texture is of
/// `pixel_format`, `width` by `height`, with Metal's `usage`. The handle is borrowed for the
/// call: the caller may close it afterwards.
#[cfg(windows)]
#[derive(Clone, Copy, Debug)]
pub struct D3d11PlaneDesc<'a> {
    /// The NT handle the texture is shared through.
    pub handle: std::os::windows::io::BorrowedHandle<'a>,
    /// The `MTLPixelFormat` of the texture's elements: `R8Unorm` or `R16Unorm` for a luma
    /// plane, `R16Uint` or `R32Uint` for a chroma plane whose element is one packed pair.
    pub image_format: u64,
    /// The `MTLPixelFormat` of the plane's texture: `R8Unorm`, `RG8Unorm`, `R16Unorm` or
    /// `RG16Unorm`.
    pub pixel_format: u64,
    /// Its width in texels.
    pub width: u64,
    /// Its height in texels.
    pub height: u64,
    /// Its texture's `MTLTextureUsage`.
    pub usage: u64,
    /// The `BindFlags` (`D3D11_TEXTURE2D_DESC`) the Direct3D 11 texture was made with: the
    /// plane's image takes the uses they give and no other, so a texture usage they do not give
    /// is refused.
    pub bind_flags: u32,
}

/// No Metal counterpart: the memory of a surface over Direct3D 11 textures ([`ImportedSurface`]),
/// which another API writes.
#[cfg(windows)]
pub trait ImportedSurfaceMemory: Send + Sync {
    /// Says that the other API wrote the planes and waited for those writes to be done, so that
    /// the device's later reads of the planes see the writes.
    /// `Err` says why the device will not see them.
    fn external_writes_done(&self) -> Result<(), String>;
}

/// No Metal counterpart: a surface over Direct3D 11 textures
/// ([`GpuDevice::import_d3d11_surface`](super::device::GpuDevice::import_d3d11_surface)). It
/// holds each plane's texture, in the description's order, with no resource index of the guest's,
/// and the memory they lie in. The textures and the memory go together.
#[cfg(windows)]
pub struct ImportedSurface<P: Platform> {
    /// Each plane's texture, in the description's order.
    pub planes: Vec<P::Texture>,
    /// The memory they lie in.
    pub memory: std::sync::Arc<dyn ImportedSurfaceMemory>,
}

/// `MTLTexture` (with `MTLTextureSPI`).
pub trait Texture<P: Platform>: GpuResource<P> {
    /// sel: arrayLength
    fn array_length(&self) -> u64;

    /// Where the texture's contents are, for a save of the VM, as the work the GPU has done left
    /// them. It submits nothing and waits for nothing. Err: why no save can take them.
    fn contents(&self) -> Result<Contents, String> {
        Err("the platform saves no texture's contents".to_owned())
    }

    /// Writes piece `piece` of the texture's own contents ([`Contents::Own`]) into the start of
    /// `into`, and answers its length. Called with none of the GPU's work under way.
    fn export_contents(&self, _piece: u32, _into: &mut [u8]) -> Result<u64, String> {
        Err("the platform saves no texture's contents".to_owned())
    }

    /// Gives the texture piece `piece` of the contents `info`, whose bytes are `from`, of a
    /// texture made as it was. Called with none of the GPU's work under way.
    fn import_contents(
        &self,
        _info: &ContentsInfo,
        _piece: u32,
        _from: &[u8],
    ) -> Result<(), String> {
        Err("the platform gives no texture its contents back".to_owned())
    }

    /// Has the texture hold nothing, as one whose contents were [`Contents::Nothing`]. Called
    /// with none of the GPU's work under way.
    fn import_nothing(&self) -> Result<(), String> {
        Err("the platform gives no texture its contents back".to_owned())
    }

    /// sel: depth
    fn depth(&self) -> u64;
    /// sel: didModifyData SPI
    /// The bytes a texture over a buffer lies over changed: a tiled texture's next use takes them
    /// again. Side effect only, raising nothing.
    fn did_modify_data(&self);
    /// sel: gpuResourceID
    /// `MTLResourceID._impl` (runtime `{MTLResourceID=Q}`).
    fn gpu_resource_id(&self) -> u64;
    /// sel: height
    fn height(&self) -> u64;
    /// sel: mipmapLevelCount
    fn mipmap_level_count(&self) -> u64;
    /// sel: newTextureViewWithPixelFormat:
    fn new_texture_view_for(&self, by: Owner<'_, P>, pixel_format: u64) -> Option<P::Texture>;
    /// [`Self::new_texture_view_for`] by [`Owner::Device`], a test's.
    #[cfg(any(test, feature = "testkit"))]
    fn new_texture_view(&self, pixel_format: u64) -> Option<P::Texture> {
        self.new_texture_view_for(Owner::Device, pixel_format)
    }
    /// sel: newTextureViewWithPixelFormat:resourceIndex: SPI
    fn new_texture_view_at_index_for(
        &self,
        by: Owner<'_, P>,
        pixel_format: u64,
        resource_index: u64,
    ) -> Option<P::Texture>;
    /// [`Self::new_texture_view_at_index_for`] by [`Owner::Device`], a test's.
    #[cfg(any(test, feature = "testkit"))]
    fn new_texture_view_at_index(
        &self,
        pixel_format: u64,
        resource_index: u64,
    ) -> Option<P::Texture> {
        self.new_texture_view_at_index_for(Owner::Device, pixel_format, resource_index)
    }
    /// sel: newTextureViewWithPixelFormat:textureType:levels:slices:swizzle:resourceIndex: SPI
    #[expect(
        clippy::too_many_arguments,
        reason = "the SPI's own six, and who the view is for"
    )]
    fn new_swizzled_texture_subview_at_index_for(
        &self,
        by: Owner<'_, P>,
        pixel_format: u64,
        texture_type: u64,
        levels: NsRange,
        slices: NsRange,
        swizzle: Swizzle,
        resource_index: u64,
    ) -> Option<P::Texture>;
    /// [`Self::new_swizzled_texture_subview_at_index_for`] by [`Owner::Device`], a test's.
    #[cfg(any(test, feature = "testkit"))]
    fn new_swizzled_texture_subview_at_index(
        &self,
        pixel_format: u64,
        texture_type: u64,
        levels: NsRange,
        slices: NsRange,
        swizzle: Swizzle,
        resource_index: u64,
    ) -> Option<P::Texture> {
        self.new_swizzled_texture_subview_at_index_for(
            Owner::Device,
            pixel_format,
            texture_type,
            levels,
            slices,
            swizzle,
            resource_index,
        )
    }
    /// sel: newTextureViewWithPixelFormat:textureType:levels:slices:resourceIndex: SPI
    fn new_texture_subview_at_index_for(
        &self,
        by: Owner<'_, P>,
        pixel_format: u64,
        texture_type: u64,
        levels: NsRange,
        slices: NsRange,
        resource_index: u64,
    ) -> Option<P::Texture>;
    /// [`Self::new_texture_subview_at_index_for`] by [`Owner::Device`], a test's.
    #[cfg(any(test, feature = "testkit"))]
    fn new_texture_subview_at_index(
        &self,
        pixel_format: u64,
        texture_type: u64,
        levels: NsRange,
        slices: NsRange,
        resource_index: u64,
    ) -> Option<P::Texture> {
        self.new_texture_subview_at_index_for(
            Owner::Device,
            pixel_format,
            texture_type,
            levels,
            slices,
            resource_index,
        )
    }
    /// sel: pixelFormat
    fn pixel_format(&self) -> u64;
    /// sel: replaceRegion:mipmapLevel:slice:withBytes:bytesPerRow:bytesPerImage:
    /// `pixel_bytes` covers the bytes Metal copies out of the region (`bytes_per_row` and
    /// `bytes_per_image` as the caller computed them); only its pointer is sent. Metal copies
    /// synchronously and keeps no pointer. Whether the platform took the bytes: refused, the
    /// texture holds what it held.
    fn replace_region(
        &self,
        region: MtlRegion,
        level: u64,
        slice: u64,
        pixel_bytes: HostRange<'_>,
        bytes_per_row: u64,
        bytes_per_image: u64,
    ) -> Encoded;
    /// sel: resourceIndex SPI
    fn resource_index(&self) -> u64;
    /// sel: sampleCount
    fn sample_count(&self) -> u64;
    /// sel: textureType
    fn texture_type(&self) -> u64;
    /// sel: uniqueIdentifier SPI
    fn unique_identifier(&self) -> u64;
    /// sel: usage
    fn usage(&self) -> u64;
    /// sel: width
    fn width(&self) -> u64;
    /// No Metal counterpart: makes each live view of this texture, and each view of one, a view
    /// of `onto` instead, in its own pixel format, type, levels, slices and swizzle, at its own
    /// resource index, the view's object, `resourceIndex` and `gpuResourceID` unchanged
    /// (`reims_vgpu`'s promotion of an IOSurface plane's plain shape, whose views move onto its
    /// storage shape's image). The caller makes it where no work in flight reads a view, and
    /// only of an image the platform made for views. How many views it moved: `None` where the
    /// platform moves none, as by default, or refused one, every view then left as it was.
    fn retarget_views(&self, onto: &P::Texture) -> Option<u64> {
        let _ = onto;
        None
    }
}

/// `MTLHeap` (with `MTLHeapSPI`). Not an `MTLResource`: its purgeable state, storage mode and
/// options are its own selectors.
pub trait Heap<P: Platform>: Handle {
    /// sel: gpuAddress SPI
    fn gpu_address(&self) -> u64;
    /// sel: newBufferWithLength:options:offset:
    fn new_buffer_of_length(&self, length: u64, options: u64, offset: u64) -> Option<P::Buffer>;
    /// sel: newTextureWithDescriptor:offset:
    fn new_texture_for(
        &self,
        by: Owner<'_, P>,
        descriptor: &P::TextureDescriptor,
        offset: u64,
    ) -> Option<P::Texture>;
    /// [`Self::new_texture_for`] by [`Owner::Device`], a test's.
    #[cfg(any(test, feature = "testkit"))]
    fn new_texture(&self, descriptor: &P::TextureDescriptor, offset: u64) -> Option<P::Texture> {
        self.new_texture_for(Owner::Device, descriptor, offset)
    }
    /// sel: resourceOptions
    fn resource_options(&self) -> u64;
    /// sel: storageMode
    fn storage_mode(&self) -> u64;
    /// No Metal counterpart: what [`Buffer::import_capture`] answers, for the memory the heap lies
    /// in. `None` by default.
    fn import_capture(&self) -> Option<ImportCapture> {
        None
    }
}

/// `MTLSamplerState` (with `MTLSamplerStateSPI`).
pub trait SamplerState: Handle {
    /// sel: gpuResourceID
    /// `MTLResourceID._impl` (runtime `{MTLResourceID=Q}`).
    fn gpu_resource_id(&self) -> u64;
    /// sel: resourceIndex SPI
    fn resource_index(&self) -> u64;
}

/// `MTLComputePipelineState` (with `MTLComputePipelineStateSPI`).
pub trait ComputePipeline<P: Platform>: Handle {
    /// Whether every dispatch of this state is known to access memory only
    /// through bound buffers. An indirect address, argument buffer or
    /// resource ID rules it out, even for a read.
    fn bound_buffers_only(&self) -> bool {
        false
    }

    /// sel: gpuResourceID
    /// `MTLResourceID._impl` (runtime `{MTLResourceID=Q}`).
    fn gpu_resource_id(&self) -> u64;
    /// sel: functionHandleWithFunction:
    /// The handle of `function` among the functions the state's kernel links
    /// (`linkedFunctions.functions` and `binaryFunctions`), or `None` where Metal answers nil: a
    /// function it does not link, a private one, the kernel itself.
    fn function_handle(&self, function: &P::Function) -> Option<P::FunctionHandle>;
    /// sel: newVisibleFunctionTableWithDescriptor:
    /// A table of `function_count` null entries (the descriptor's `functionCount`), which takes the
    /// state's handles; `None` where the platform makes none.
    fn new_visible_function_table(&self, function_count: u64) -> Option<P::VisibleFunctionTable>;
    /// No Metal counterpart: the bytes a table of `function_count` entries takes in a Shared block
    /// of the host's, as
    /// [`GpuDevice::indirect_command_buffer_length`](super::device::GpuDevice::indirect_command_buffer_length)
    /// says of an indirect command buffer; `None` where the platform places none.
    fn visible_function_table_length(&self, _function_count: u64) -> Option<u64> {
        None
    }
    /// sel: maxTotalThreadsPerThreadgroup
    fn max_total_threads_per_threadgroup(&self) -> u64;
    /// sel: resourceIndex SPI
    fn resource_index(&self) -> u64;
    /// sel: staticThreadgroupMemoryLength
    fn static_threadgroup_memory_length(&self) -> u64;
    /// sel: supportIndirectCommandBuffers
    fn support_indirect_command_buffers(&self) -> bool;
    /// sel: threadExecutionWidth
    fn thread_execution_width(&self) -> u64;
    /// sel: uniqueIdentifier SPI
    fn unique_identifier(&self) -> u64;
    /// No Metal counterpart: whether the kernel may write the texture bound at texture slot
    /// `index` (`setTexture:atIndex:`), from the access its compiled interface states for the
    /// slot (it writes it, or reads and writes it), not the argument's `access::` qualifier:
    /// `Some(false)` where it only samples, reads or queries the slot's texture, or uses no such
    /// slot. `None` where the platform knows no slot's access, the default: the caller then goes
    /// by the texture's usage.
    fn texture_slot_writes(&self, _index: u64) -> Option<bool> {
        None
    }
    /// No Metal counterpart: the buffer slots (`setBuffer:offset:atIndex:`), a bit each, whose
    /// buffer's address the kernel may keep past its dispatch: it makes a number of the pointer,
    /// stores it, encodes it into a command, or hands it on where the platform does not follow it.
    /// A slot's bit is clear only where every use of its pointer is known to be an access or an
    /// address compare; a slot of 32 or more, which has no bit, is clear in every answer but the
    /// one of every bit set. The default, which knows nothing, has every bit set. The answer may
    /// take a look at the kernel's code, so it is asked where no guest's work waits for it.
    fn kept_addresses(&self) -> u32 {
        u32::MAX
    }
    /// No Metal counterpart: makes ahead, on the calling thread, what a dispatch of the state
    /// makes at its first use, so the dispatch finds it made: a platform whose pipeline depends
    /// on the dispatch's threadgroup size, threadgroup memory lengths, imageblock size or grid
    /// compiles it there. `dispatch` and `threads_per_threadgroup` are the dispatch's own
    /// arguments, `threadgroup_memory_lengths` what `setThreadgroupMemoryLength:atIndex:` set on
    /// its encoder before it, as (index, length) pairs, each index once, in the order first set,
    /// and `imageblock_size` what `setImageblockWidth:height:` set on it last, width then height,
    /// [`IMAGEBLOCK_UNSET`](super::compute::IMAGEBLOCK_UNSET) where it set none.
    ///
    /// It changes nothing the guest or the dispatch observes, and reports nothing: every result
    /// and error is the dispatch's own. A dispatch that needs what another thread is making here
    /// waits for that thread. What it makes is the pipeline
    /// [`dispatch_variant`](Self::dispatch_variant) names. The default makes nothing.
    fn prepare_dispatch(
        &self,
        _dispatch: super::compute::Dispatch,
        _threads_per_threadgroup: MtlSize,
        _threadgroup_memory_lengths: &[(u64, u64)],
        _imageblock_size: [u64; 2],
    ) {
    }
    /// No Metal counterpart: the key of the pipeline a dispatch of the state runs
    /// ([`Platform::DispatchVariant`]), for the arguments [`prepare_dispatch`](Self::prepare_dispatch)
    /// takes, and whether that pipeline is made: dispatches of equal keys, of this state or
    /// another of the device's, run one pipeline, so a caller that makes ahead once for each key
    /// it has not met makes each pipeline once, and none whose pipeline is made. `None` where
    /// [`prepare_dispatch`](Self::prepare_dispatch) makes nothing (the dispatch would refuse its
    /// arguments or record nothing), whatever was made before.
    ///
    /// The made flag is true only for a pipeline made: it may be false for one whose make ends
    /// after the read, never true for one not made. It makes nothing, and changes nothing the
    /// guest or the dispatch observes. The default is `None`, as its make ahead makes nothing.
    fn dispatch_variant(
        &self,
        _dispatch: super::compute::Dispatch,
        _threads_per_threadgroup: MtlSize,
        _threadgroup_memory_lengths: &[(u64, u64)],
        _imageblock_size: [u64; 2],
    ) -> Option<(P::DispatchVariant, bool)> {
        None
    }
    /// No Metal counterpart: the second step of the state's make, run once on the thread that
    /// made it (the device's [`new_compute_pipeline_state_full`], the first), before the state
    /// is stored for the guest's dispatches. The first step made the state and every answer the
    /// create's reply carries; this one makes what the platform left of it, the driver's
    /// pipeline where the platform defers its create. `Err` is the driver's failure, for the
    /// host's log: it changes no answer the state gave, and a dispatch of the state then makes
    /// what is left again at its encode, failing as an encode the platform refuses fails. A
    /// second call does nothing.
    ///
    /// [`new_compute_pipeline_state_full`]: super::device::GpuDevice::new_compute_pipeline_state_full
    fn finish(&self) -> Result<(), String>;
}

/// The function of a render pipeline a texture slot is bound for, as the render encoder's
/// `set{Vertex,Fragment,Tile,Object,Mesh}Texture:atIndex:` names it
/// ([`RenderPipeline::texture_slot_writes`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RenderFunction {
    /// The vertex function: `setVertexTexture:atIndex:`.
    Vertex,
    /// The fragment function: `setFragmentTexture:atIndex:`.
    Fragment,
    /// The tile function: `setTileTexture:atIndex:`.
    Tile,
    /// The object function: `setObjectTexture:atIndex:`.
    Object,
    /// The mesh function: `setMeshTexture:atIndex:`.
    Mesh,
}

/// `MTLRenderPipelineState` (with `MTLRenderPipelineStateSPI`).
pub trait RenderPipeline: Handle {
    /// sel: gpuResourceID
    /// `MTLResourceID._impl` (runtime `{MTLResourceID=Q}`).
    fn gpu_resource_id(&self) -> u64;
    /// sel: imageblockSampleLength
    fn imageblock_sample_length(&self) -> u64;
    /// sel: maxTotalThreadsPerThreadgroup
    fn max_total_threads_per_threadgroup(&self) -> u64;
    /// sel: maxTotalThreadsPerObjectThreadgroup — 0 for a pipeline with no object stage, as
    /// Metal answers.
    fn max_total_threads_per_object_threadgroup(&self) -> u64;
    /// sel: maxTotalThreadsPerMeshThreadgroup — 0 for a pipeline with no mesh stage.
    fn max_total_threads_per_mesh_threadgroup(&self) -> u64;
    /// sel: objectThreadExecutionWidth — 0 for a pipeline with no object stage.
    fn object_thread_execution_width(&self) -> u64;
    /// sel: meshThreadExecutionWidth — 0 for a pipeline with no mesh stage.
    fn mesh_thread_execution_width(&self) -> u64;
    /// sel: maxTotalThreadgroupsPerMeshGrid — 0 for a pipeline with no mesh stage.
    fn max_total_threadgroups_per_mesh_grid(&self) -> u64;
    /// sel: resourceIndex SPI
    fn resource_index(&self) -> u64;
    /// sel: supportIndirectCommandBuffers
    fn support_indirect_command_buffers(&self) -> bool;
    /// sel: threadgroupSizeMatchesTileSize
    fn threadgroup_size_matches_tile_size(&self) -> bool;
    /// sel: uniqueIdentifier SPI
    fn unique_identifier(&self) -> u64;
    /// No Metal counterpart: whether `function`'s stage of the pipeline may write the texture
    /// bound at its texture slot `index`, as
    /// [`ComputePipeline::texture_slot_writes`] answers a kernel's: `Some(false)` where it only
    /// samples, reads or queries the slot's texture, or uses no such slot; `None` where the
    /// platform knows no slot's access, the default.
    fn texture_slot_writes(&self, _function: RenderFunction, _index: u64) -> Option<bool> {
        None
    }
    /// No Metal counterpart: the buffer slots of `function`'s stage of the pipeline whose buffer's
    /// address it may keep past its draw, as [`ComputePipeline::kept_addresses`] answers a
    /// kernel's: every one where nothing is known, the default.
    fn kept_addresses(&self, _function: RenderFunction) -> u32 {
        u32::MAX
    }
    /// No Metal counterpart: the second step of the state's make, as
    /// [`ComputePipeline::finish`] is a compute state's, run once on the thread that made it
    /// before the state is stored for the guest's draws, or kept for the display's
    /// (`reims-vgpu`'s `graphics::sink`): `Err` is the driver's failure, for the host's log, and a draw
    /// of the state then makes what is left again at its encode, failing as an encode the
    /// platform refuses fails. A second call does nothing.
    fn finish(&self) -> Result<(), String>;
    /// No Metal counterpart: the state holds `held` for its own life, which a command buffer that
    /// sets it lengthens to its completion, and drops it as it goes. The first call's is held, and
    /// a later one's is not.
    fn hold(&self, held: Arc<dyn Any + Send + Sync>);
}

/// One function-constant value, keyed by its index (`setConstantValue:type:atIndex:`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FunctionConstant {
    /// The constant's index.
    pub index: u32,
    /// `MTLDataType` of the value.
    pub data_type: u32,
    /// The value's bytes, packed as its type's lanes are, from the first; the rest are zero.
    pub value: [u8; FunctionConstant::MAX_BYTES],
}

impl FunctionConstant {
    /// The widest value's bytes: a `long4`'s or `ulong4`'s.
    pub const MAX_BYTES: usize = 32;

    /// The packed size of a function constant of `MTLDataType` `data_type` (a `float3` is 12
    /// bytes): `None` for a type no function constant takes, which is a scalar or vector of
    /// `bool`, `char`, `uchar`, `short`, `ushort`, `int`, `uint`, `long`, `ulong`, `half` or
    /// `float` (Metal's compiler refuses the rest, `bfloat` among them).
    pub fn size_of(data_type: u32) -> Option<usize> {
        Self::lanes(data_type).map(|(lane, lanes)| lane.size() * lanes)
    }

    /// The lanes of a function constant of `MTLDataType` `data_type`: their scalar type, and how
    /// many (a `float3` has 3); `None` for a type no function constant takes ([`Self::size_of`]).
    pub fn lanes(data_type: u32) -> Option<(ConstantLane, usize)> {
        // `MTLDataType` raw values (Metal's MTLDataType.h): each family's scalar, then its two-,
        // three- and four-lane vectors, numbered in a row. The lanes' type, and the scalar's value.
        let (lane, scalar) = match data_type {
            3..=6 => (ConstantLane::Float, 3),
            16..=19 => (ConstantLane::Half, 16),
            29..=32 => (ConstantLane::Int, 29),
            33..=36 => (ConstantLane::UInt, 33),
            37..=40 => (ConstantLane::Short, 37),
            41..=44 => (ConstantLane::UShort, 41),
            45..=48 => (ConstantLane::Char, 45),
            49..=52 => (ConstantLane::UChar, 49),
            53..=56 => (ConstantLane::Bool, 53),
            81..=84 => (ConstantLane::Long, 81),
            85..=88 => (ConstantLane::ULong, 85),
            _ => return None,
        };
        Some((lane, usize::try_from(data_type - scalar + 1).ok()?))
    }

    /// The value's bytes, as many as `data_type` packs: `None` for a type no function constant
    /// takes ([`Self::size_of`]).
    pub fn bytes(&self) -> Option<&[u8]> {
        Self::size_of(self.data_type).and_then(|n| self.value.get(..n))
    }
}

/// The scalar type of a function constant's lanes ([`FunctionConstant::lanes`]), each named as
/// its `MTLDataType` is (`MTLDataTypeUInt`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConstantLane {
    /// `float`, 32 bits.
    Float,
    /// `half`, 16 bits.
    Half,
    /// `int`, 32 bits.
    Int,
    /// `uint`, 32 bits.
    UInt,
    /// `short`, 16 bits.
    Short,
    /// `ushort`, 16 bits.
    UShort,
    /// `char`, 8 bits.
    Char,
    /// `uchar`, 8 bits.
    UChar,
    /// `bool`, a byte.
    Bool,
    /// `long`, 64 bits.
    Long,
    /// `ulong`, 64 bits.
    ULong,
}

impl ConstantLane {
    /// A lane's size in bytes.
    pub fn size(self) -> usize {
        match self {
            ConstantLane::Char | ConstantLane::UChar | ConstantLane::Bool => 1,
            ConstantLane::Half | ConstantLane::Short | ConstantLane::UShort => 2,
            ConstantLane::Float | ConstantLane::Int | ConstantLane::UInt => 4,
            ConstantLane::Long | ConstantLane::ULong => 8,
        }
    }

    /// The name of its `MTLDataType` but the prefix (`UInt`); a vector's adds its lanes (`UInt2`).
    pub fn name(self) -> &'static str {
        match self {
            ConstantLane::Float => "Float",
            ConstantLane::Half => "Half",
            ConstantLane::Int => "Int",
            ConstantLane::UInt => "UInt",
            ConstantLane::Short => "Short",
            ConstantLane::UShort => "UShort",
            ConstantLane::Char => "Char",
            ConstantLane::UChar => "UChar",
            ConstantLane::Bool => "Bool",
            ConstantLane::Long => "Long",
            ConstantLane::ULong => "ULong",
        }
    }
}

/// `MTLLibrary`.
pub trait Library<P: Platform>: Handle {
    /// No Metal counterpart: the SHA-256 of [`bytes`](Self::bytes), which a platform knows without
    /// putting them together; `None` where the platform keeps no bytes of its libraries.
    fn content_hash(&self) -> Option<[u8; 32]> {
        None
    }
    /// No Metal counterpart: the `.metallib` the library was made from, byte for byte, which
    /// [`GpuDevice::new_library`](super::device::GpuDevice::new_library) makes the same library of
    /// in another process; `None` where the platform keeps none.
    fn bytes(&self) -> Option<Vec<u8>> {
        None
    }
    /// sel: newFunctionWithName:
    fn new_function(&self, function_name: &str) -> Option<P::Function>;
    /// sel: newFunctionWithName:constantValues:error:
    /// The function named `function_name`, specialised by `constants`, each keyed by its
    /// index. Nil for a name the library does not hold, or a specialisation the platform
    /// refuses. Reached with no handler.
    fn new_function_with_constants(
        &self,
        function_name: &str,
        constants: &[FunctionConstant],
    ) -> Option<P::Function>;
    /// sel: newFunctionWithDescriptor:error:
    /// The function named `function_name` made with `options` (`MTLFunctionOptions`, as
    /// `MTLFunctionDescriptor.options`) and, where given, `specialized_name`
    /// (`MTLFunctionDescriptor.specializedName`: the name the function answers, and a pipeline
    /// that links it resolves references to it by), specialised by `constants`, each keyed by its
    /// index; with none the descriptor's `constantValues` is nil. Nil for a name the library does
    /// not hold, or a function the platform refuses. Reached with no handler.
    fn new_function_with_options(
        &self,
        function_name: &str,
        constants: &[FunctionConstant],
        options: u64,
        specialized_name: Option<&str>,
    ) -> Option<P::Function>;
}

/// The chain of retargets ([`Texture::retarget_views`]) every platform keeps, run for a test of
/// each, so the fake platform cannot pass where the Vulkan platform fails: a view of `first`
/// moves to `second`; a view made of `first` after that is a view of `second`; a retarget of
/// `second` moves both on to `third`; and `first` is retargeted once. The three retargets'
/// counts, [`RETARGET_CHAIN`] where the platform keeps the chain, and the two views, for the
/// caller to read what they view.
#[cfg(test)]
pub(crate) fn retarget_chain<P: Platform>(
    first: &P::Texture,
    second: &P::Texture,
    third: &P::Texture,
) -> ([Option<u64>; 3], P::Texture, P::Texture) {
    let format = first.pixel_format();
    let view = || {
        let made = first.new_texture_view_at_index(format, 0);
        made.expect("a view of the first image")
    };
    let before = view();
    let moved = first.retarget_views(second);
    let after = view();
    let moved_on = second.retarget_views(third);
    let again = first.retarget_views(third);
    ([moved, moved_on, again], before, after)
}

/// [`retarget_chain`]'s counts where the platform keeps the chain: the view made before, then it
/// and the view made after, then none.
#[cfg(test)]
pub(crate) const RETARGET_CHAIN: [Option<u64>; 3] = [Some(1), Some(2), None];

#[cfg(test)]
mod tests {
    use super::FunctionConstant;

    /// The fake platform keeps the chain of retargets the Vulkan platform keeps on the GPU
    /// (`super::retarget_chain`, `rt_platform::texture`'s
    /// `retargets_chain_onto_the_last_image_on_vulkan`): a view retargeted onto an image moves on
    /// with that image's own retarget, and so does a view made of the first image after its
    /// retarget
    #[test]
    fn the_fake_platform_keeps_the_chain_of_retargets() {
        use crate::core::platform::Platform as _;
        use crate::core::platform::device::GpuDevice as _;
        use crate::core::platform::values::TextureDesc;
        use crate::core::testkit::FakePlatform;
        let p = FakePlatform::new();
        let device = p.device();
        let desc = TextureDesc {
            pixel_format: 70,
            width: 4,
            height: 4,
            ..TextureDesc::default()
        };
        let image = || {
            let made = device.new_texture(&p.texture_descriptor(&desc));
            made.expect("a texture")
        };
        let (first, second, third) = (image(), image(), image());
        let (counts, _, _) = super::retarget_chain::<FakePlatform>(&first, &second, &third);
        assert_eq!(counts, super::RETARGET_CHAIN);
    }

    /// A function constant's packed size follows its type's lanes, a `long4` the widest, and a
    /// type no function constant takes has none (the sizes Apple's compiler gives the `CNST` table
    /// of a library of such constants)
    #[test]
    fn a_function_constant_packs_its_lanes() {
        let sizes = [
            (53, 1),  // Bool
            (55, 3),  // Bool3
            (16, 2),  // Half
            (18, 6),  // Half3
            (3, 4),   // Float
            (5, 12),  // Float3
            (6, 16),  // Float4
            (32, 16), // Int4
            (85, 8),  // ULong
            (84, 32), // Long4
        ];
        for (data_type, size) in sizes {
            assert_eq!(
                FunctionConstant::size_of(data_type),
                Some(size),
                "{data_type}"
            );
        }
        for data_type in [0, 1, 7, 57, 60, 121] {
            assert_eq!(FunctionConstant::size_of(data_type), None, "{data_type}");
        }
        let mut c = FunctionConstant {
            index: 1,
            data_type: 5,
            value: [7; FunctionConstant::MAX_BYTES],
        };
        assert_eq!(c.bytes(), Some(&[7u8; 12][..]));
        c.data_type = 121; // BFloat
        assert_eq!(c.bytes(), None);
    }
}
