//! A video cache's planes in a surface the platform exports (`shapes`, "Plane shapes").
//!
//! A cache made for the host's video (exportable for NVDEC, a dma-buf for VA-API:
//! [`super::CacheMaker::make`]) of a surface of two planes, a 4:2:0 picture's luma and chroma,
//! takes a surface of the platform's at the first texture the guest makes over one of its planes'
//! whole extent, in a plain shape, or one that writes it ("Writes", below): each plane an image
//! of `R8Unorm` and `RG8Unorm` (8-bit samples) or `R16Unorm` and `RG16Unorm` (16-bit), of
//! `ShaderRead | ShaderWrite | RenderTarget | PixelFormatView`, so a guest texture over the plane
//! in another format of the texel's size (an `R8Uint`) is a view of it, in the memory the host's
//! video imports through the surface's handle (`GpuDevice::new_exported_surface`, on Unix hosts).
//! The platform decides the surface's form for that usage, in place or its copy form (below). The
//! planes are the cache's plane shapes, which the bound never drops. Each plane holds room for a
//! coded picture's rows below its own (a multiple of 64 luma rows, 32 chroma), for VA-API's
//! decodes into it; the pitch and each plane's start are multiples of 256, as VA-API's imports
//! and CUDA's copies take them.
//!
//! The surface's memory holds undefined bytes at its make, and the planes owe their fill from the
//! cache's buffer, as any new shape does. A decode that takes a new cache's first fill as met,
//! the buffer holding its make's zeros (`SurfaceCaches::take_decoded`), takes the plane shapes'
//! fills as met too ([`take_plane_fills`]): its picture lands over the planes whole, and the
//! host's video zeros what a picture short of them does not write (`video_host`'s module docs,
//! "A short picture"), so the planes read past the picture what the fill would have left them,
//! and the decode op, which waits on its thread for the cache's last fill as the host's video
//! writes the planes outside the platform's queues (`Caches::wait_filled`), finds none to wait
//! for. Where no picture lands, the zeros are made all the same: a decode that answers none, or
//! fails, makes the cache's fill, the planes' among it (`SurfaceCaches::decoded`), and a picture
//! that fails to land has the planes cleared by the session that failed it
//! (`SurfaceTarget::zeros`). Any other first use fills the planes as it fills any shape that
//! owes a fill, where the cache's buffer holds no memory yet (`super`'s "Deferred memory") by
//! clearing each plane to the zeros it would read, a render pass of its own with no source, so
//! the buffer's memory stays unmade (`shapes`, "Zeros"); every command buffer that uses the
//! cache after a fill waits for it on the GPU.
//!
//! **Measured** (2026-11-21, a macOS guest's video walk of 1080p H.264 and HEVC and 4K 10-bit
//! HEVC, job 66323 on a Radeon 780M over VA-API and job 66312 on an RTX 3090 over NVDEC),
//! while the planes took their fill at their make, a clear on the transfer queue that the first
//! decode op into each new surface waited for: each new 4K 10-bit surface's first op waited
//! for it, 14 of 14 on the 780M, 1.9 ms at the median and 2.6 ms at most (26.1 ms in all), and
//! 12 of 14 on the 3090, 0.23 ms and 0.32 ms; of the 1080p surfaces' first ops, 4 of 21 on the
//! 780M (0.78 ms at most) and 7 of 28 on the 3090 (0.89 ms).
//!
//! **Writes.** A guest texture over a plane whole that takes storage (`shapes`, "The shape")
//! while declaring `ShaderWrite` and no use the planes are not asked, no `ShaderAtomic` and not
//! the Unknown usage, is a view of the plane's image too (`Caches::writable_plane`), as a
//! recording's colour conversion writes its NV12 or P010 through `R8Uint` and `RG8Uint`, or
//! `R16Uint` and `RG16Uint`, textures; such a writer asks the surface where it comes first. So
//! no storage shape lies beside the plane, and no copy between two follows its write (rule 1):
//! the write leaves the plane shape dirty, as any write leaves its shape. A texture that
//! declares `ShaderAtomic` or the Unknown usage takes the storage shape of its extent, beside
//! the plane, as before, and so does any texture of that extent once the cache holds that
//! storage shape, which serves every texture of it. On Windows the drawn planes are asked no
//! write (`DRAWN_USAGE`): each lies over a Direct3D 11 texture bound `RENDER_TARGET |
//! SHADER_RESOURCE`, which rt imports with no storage use, so a texture that writes such a
//! plane takes the storage shape of its extent, which rule 1 keeps current with the plane by
//! copies, counted (`rt-shape-order-case`, `rt-shape-order-copies`; docs/video/bugs.md D31).
//!
//! **Encodes.** An encode whose luma and chroma textures show the planes whole reads the
//! surface's planes, the images (`Caches::encode_planes`), where the cache has its surface,
//! neither plane owes a fill or waits for one, and no guest texture over the cache's buffer
//! lives: rule 1 keeps the planes current with every shape of theirs at each encoder's end, so
//! they hold the frame. Its command buffer, of video alone, writes nothing back first where every
//! write the buffer lacks is a plane's (`SurfaceCaches::writes_back_planes_alone`) and its video
//! ops read the block by encodes alone (an encode names it and its use writes nothing): the
//! buffer stays without the planes' writes, which a later copy out of the cache writes back as
//! before, and the encode's op waits on the CPU for no fill of the cache. A write the buffer
//! lacks of another shape is written back first, as before, and the encode reads the planes all
//! the same. Elsewhere the encode reads the buffer, as on Windows, whose encodes read the buffer
//! until their cache has a surface over Direct3D 11 textures: the buffer then holds the newer
//! bytes, or takes them in the fill the op waits for. An encode of both planes whole whose cache
//! is made for the host's video over such textures and has no surface yet asks one once
//! (`Caches::encode_drawn_planes`), its planes owing that fill, so the frames until it is made
//! read the buffer as before.
//!
//! A decode whose luma and chroma textures show the planes whole is given the surface's planes
//! (`Caches::surface_targets`), and its picture lands there, by the hardware or by a copy into
//! the plane images: its command buffer leaves the plane shapes holding the picture and every
//! other shape owing a fill ([`owe_video`]). The cache's buffer stays a copy of its own, so the
//! plane shapes are dirty after such a write, and its copies out and the other shapes' fills take
//! the picture from them (rule 3); a command buffer of decodes alone into the surface writes
//! nothing back first, as it writes the planes whole.
//!
//! A platform that makes no such surface (the default, and one that exports no such memory)
//! answers `None`, counted, and the cache's shapes are made as any other's. A surface it makes in
//! its copy form (`SurfaceMemory::in_place` false), each plane its copy over a buffer of an
//! exported block, is kept as one in place is: the host's video writes the block, and its
//! acquire (`SurfaceMemory::external_writes_done`) is the change the platform copies each
//! plane in at, once, for the next command buffer that reads it; a command buffer that only
//! reads the planes copies nothing in. **Measured** (2026-11-21, an RX 550, whose driver holds no
//! dma-buf surface in place): with rt copying such planes in for every command buffer that
//! sampled them, a macOS guest's walk (63386) copied them 15,602 times, 107.15 GB, 2 a
//! present on a scrolling desktop; declining such surfaces instead sent every picture through
//! the cache's buffer and a fill of its shapes, 2,756 fills of 9,750 MiB a walk (66326).
//!
//! On Windows the surface's planes lie over two Direct3D 11 textures that the host's video draws
//! its pictures into (`graphics::drawn`), made at the ask and imported by the platform
//! (`GpuDevice::import_d3d11_surface`), each plane the size of its plane shape with no rows of
//! room below it: a decode's targets are then the planes' images and those textures
//! (`Caches::drawn_targets`). rt imports each texture with the uses its bind flags give
//! (`RENDER_TARGET | SHADER_RESOURCE`: copied, sampled and rendered into) and no view format but
//! the texture's element format, the plane image's and that one's sRGB sibling, so the planes
//! are drawn plane shapes: a guest texture over a plane in a format neither the image's nor its
//! sRGB sibling takes the storage shape of its extent instead of a view of the plane, counted
//! (`shapes`, "Plane shapes"). Where the textures are not made (a driver refuses the draws'
//! device's open of them, `OpenSharedResource1`, say), the ask makes no surface, counted as a
//! surface the platform made none of, and the plane shapes take images of their own, where each
//! picture lands by the CPU's copy (`graphics::vaapi`'s module doc, its third way). The first
//! such miss of each picture size and depth is logged with the call that refused and its HRESULT
//! (`DrawnAsk::make_for`). No other kind of textures is made in their place.
//!
//! The textures' bytes are undefined at their make, and the plane shapes owe a fill from the
//! buffer, as any new shape does. A decode that takes a new cache's first fill as met, the
//! buffer holding its make's zeros (`SurfaceCaches::take_decoded`), takes the plane shapes'
//! fills as met too ([`take_plane_fills`]), and its command buffer waits for no fill: the
//! textures owe zeros instead (`graphics::drawn`), which the picture's draw writes wherever it
//! does not write the picture, as that fill would have left them, so a picture smaller than its
//! planes leaves the texels past it zero, as the module doc of `super` says of a picture that
//! lands short of the planes. A fill of the plane shapes made since leaves the textures owing
//! nothing (`planes_filled`), and a command buffer whose decode answered nothing over them
//! has them cleared to zeros at its finish (`SurfaceCaches::undrawn`).
//!
//! **Measured** (2026-11-19, Intel UHD 630, a macOS guest's 4K H.264 and HEVC playback, its
//! pictures held and released), before the fills were taken: the boot made 1977 such surfaces,
//! each for a first fill a decode took as met, and its fills of the shapes alone filled 4808
//! shapes of 23608 MiB, nearly all of them those surfaces' 3954 plane shapes, in 2522 fills on
//! the transfer queue; the caches' fills took 2502 ms of the GPU's time, and a held picture's
//! decode op waited 5.0 to 11.5 ms for its planes (each pass's mean), which waited for that fill.
//!
//! Such a surface is made on the ring-0 thread that carries the guest's texture make out, which
//! the guest's next messages wait for, and a player that holds each picture it decoded takes a
//! new IOSurface, and so a new surface, for every picture. So each ask of a surface takes a spare
//! made ahead for the same ask, where one is kept, and hands the makes of the next ones over to a
//! thread of the spares' own, `reims-vgpu.graphics-drawn-spares-<i>` (`spares`,
//! `DrawnSpares`), which nothing waits for; an ask that finds none makes its surface itself, as
//! before. An ask keeps as many spares, kept and being made, as the guest had decodes in flight
//! at its last decode on the device's video (`Caches::saw_decodes_in_flight`), at least one
//! and at most `spares::MOST_SPARES` of every ask, by the plane shapes, their formats and the
//! device's recoveries it was made at, so none made before a recovery is taken after it.
//! An ask that finds none while the spares' thread is making its spare waits for that make
//! (`spares`). Counted: `video-drawn-spares-used`, the asks that took a spare;
//! `video-drawn-spares-missed`, those that made their own; `video-drawn-spares-waited`, those
//! that waited for a make, with `video-drawn-spares-wait-ns` their nanoseconds waited and
//! `video-drawn-spares-wait-max-ns` the longest wait; `video-drawn-spares-made`, the spares made;
//! and `video-drawn-spares-dropped`, those let go of untaken.
//!
//! A decode op over a cache made for the host's video that is given no surface, as one whose
//! textures do not show both planes whole, lands its picture in the cache's buffer, at the
//! IOSurface's own layout, which the host's video may decline to write in place: counted
//! (`video-landing-buffer`), the boot's first with a line.

use std::sync::Arc;

#[cfg(windows)]
use super::shapes::{DOWNLOAD_BYTES, DOWNLOADS};
use reims_vgpu_video::core::device_memory::MemoryLife;
use reims_vgpu_vulkan::core::platform::Handle as _;
use reims_vgpu_vulkan::core::platform::Platform;
#[cfg(windows)]
use reims_vgpu_vulkan::core::platform::blit::{BlitCmd, BlitEncoder as _};
#[cfg(windows)]
use reims_vgpu_vulkan::core::platform::command::{CommandBuffer as _, CommandQueue as _};
use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
#[cfg(windows)]
use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
#[cfg(windows)]
use reims_vgpu_vulkan::core::platform::resource::{
    D3d11PlaneDesc, ImportedSurface, ImportedSurfaceMemory,
};
use reims_vgpu_vulkan::core::platform::resource::{
    ExportedSurface, SurfaceDesc, SurfaceHandle, SurfaceMemory, SurfacePlaneDesc, Texture as _,
};
#[cfg(windows)]
use reims_vgpu_vulkan::core::platform::types::{CommandBufferStatus, MtlOrigin, MtlSize};
use reims_vgpu_vulkan::core::platform::values::PagesPlane;
use reims_vgpu_vulkan::core::raise::refusals;

#[cfg(windows)]
use parking_lot::RwLock;

#[cfg(windows)]
use super::super::super::drawn::{DrawnPlanes, DrawnTarget};
use super::super::TEXTURE_USAGE_WRITES;
use super::super::video::SurfaceTarget;
#[cfg(windows)]
use super::Now;
use super::shapes::{Again, Held, ShapeCounts, ShapeKey, ShapeRef, ShapeTable};
#[cfg(windows)]
use super::spares::{SpareCodes, Spares};
use super::{Caches, SurfaceCaches};

/// `MTLPixelFormatR8Unorm`, `RG8Unorm`, `R16Unorm` and `RG16Unorm`: a plane image's format, by
/// the bytes of a luma sample.
const PLANE_FORMATS: [(u64, [u64; 2]); 2] = [(1, [10, 30]), (2, [20, 60])];

/// `MTLPixelFormatR8Unorm`, `R16Uint`, `R16Unorm` and `R32Uint`: the element format of the
/// Direct3D 11 texture under a plane image on Windows (the module doc), by the bytes of a luma
/// sample, luma's then chroma's, whose element is one packed pair.
#[cfg(windows)]
const DRAWN_FORMATS: [(u64, [u64; 2]); 2] = [(1, [10, 23]), (2, [20, 53])];

/// A plane image's usage: `ShaderRead | ShaderWrite | RenderTarget | PixelFormatView`, so a
/// texture over a plane whole that writes it is a view of it (module doc, "Writes").
const PLANE_USAGE: u64 = 0x1 | 0x2 | 0x4 | 0x10;

/// A drawn plane image's usage, on Windows: `ShaderRead | RenderTarget | PixelFormatView`. Its
/// Direct3D 11 texture is bound `RENDER_TARGET | SHADER_RESOURCE`, with no
/// `UNORDERED_ACCESS`, which rt imports with no storage use, so no write is asked of it (module
/// doc, "Writes"; docs/video/bugs.md D31).
#[cfg(windows)]
const DRAWN_USAGE: u64 = 0x1 | 0x4 | 0x10;

/// Each plane's start after the first a multiple of this many bytes, and a dma-buf's pitch:
/// VA-API's imports of a surface's planes take them on 256. An exportable surface's pitch is a
/// multiple of 1 (its planes' texels alone): CUDA's copies take any pitch, and the platform makes
/// such a surface in place only at its driver's own pitch for the images. On an RTX 3090 that
/// pitch was off 256 for 1920 by 1080 NV12: at a pitch multiple of 256, a boot's first such
/// surface was made in the copy form for its first plane's pitch, and 60 of its 74 surfaces in
/// all (job 53703, 2026-11-19).
const PLANE_ALIGNMENT: u64 = 256;

/// The coded rows a plane holds: its rows rounded up to these, luma's and chroma's.
const CODED_ROWS: [u64; 2] = [64, 32];

/// How a cache made for the host's video shares its memory, as its make made it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum VideoMemory {
    /// Exportable, for CUDA to import (NVDEC's landing).
    Opaque,
    /// A dma-buf, for VA-API to decode into.
    DmaBuf,
    /// A buffer as any other's, whose surface's planes lie over Direct3D 11 textures that VA-API's
    /// pictures are drawn into (the module doc).
    #[cfg(windows)]
    Drawn,
}

impl VideoMemory {
    /// The kind a make answered: exportable, else a dma-buf; `None` for neither.
    pub(super) fn of(exportable: bool, dma_buf: bool) -> Option<Self> {
        match (exportable, dma_buf) {
            (true, _) => Some(Self::Opaque),
            (false, true) => Some(Self::DmaBuf),
            (false, false) => None,
        }
    }

    /// Whether the host's video writes the cache's memory itself, with no work of the platform's
    /// (CUDA's copies into an exportable cache, VA-API's decodes into a dma-buf), so that its make
    /// zeroes it ([`SurfaceCaches::zeros_of_new`]); a drawn cache's buffer is the platform's
    /// alone, the video's draws writing the Direct3D 11 textures under its planes.
    pub(super) fn written_outside(self) -> bool {
        match self {
            Self::Opaque | Self::DmaBuf => true,
            #[cfg(windows)]
            Self::Drawn => false,
        }
    }
}

/// The surface a cache took: an exported surface of the platform's, or on Windows a surface over
/// Direct3D 11 textures.
enum MadeSurface<P: Platform> {
    Exported(PlaneSurface<P>),
    #[cfg(windows)]
    Drawn(DrawnSurface<P>),
}

/// What a cache asks the platform for at its first plane texture.
enum PlaneAsk {
    Exported(SurfaceAsk),
    #[cfg(windows)]
    Drawn(DrawnAsk),
}

/// A cache's surface (module doc): what it may take, and what it took.
pub(super) struct CacheSurface<P: Platform> {
    /// Where the cache was made for the host's video with a surface of two planes: its memory's
    /// kind and the planes' layout in the surface's bytes.
    video: Option<(VideoMemory, [PagesPlane; 2])>,
    /// A surface was asked of the platform ([`Self::plane_keys_to_ask`]), once a cache.
    asked: bool,
    /// The surface made.
    made: Option<MadeSurface<P>>,
    /// A decode of the command buffer being walked was given the surface's planes
    /// (`Caches::surface_targets`); taken at its finish ([`take_landed`]).
    landed: bool,
    /// A decode given the planes answered no picture ([`skipped`]): the command buffer wrote
    /// nothing of the cache.
    skipped: bool,
}

impl<P: Platform> CacheSurface<P> {
    /// A cache's, made for the host's video as `video` says (`None` for any other cache), its
    /// surface laid out as `layout` where its ask gave it.
    pub(super) fn new(video: Option<VideoMemory>, layout: Option<&[PagesPlane]>) -> Self {
        let planes = layout.and_then(|planes| <[PagesPlane; 2]>::try_from(planes).ok());
        CacheSurface {
            video: video.zip(planes),
            asked: false,
            made: None,
            landed: false,
            skipped: false,
        }
    }

    /// Whether the cache has its surface.
    pub(super) fn is_made(&self) -> bool {
        self.made.is_some()
    }

    /// Whether a fill of the plane shape keyed `key` by a clear of its image fills it
    /// (`SurfaceCaches::fill_shapes`): a plane of the cache's exported surface. Planes over
    /// Direct3D 11 textures take no clear here, their draw clearing the textures.
    pub(super) fn takes_clear(&self, key: &ShapeKey) -> bool {
        matches!(&self.made, Some(MadeSurface::Exported(made)) if made.keys.contains(key))
    }

    /// Whether the host's video writes the cache's memory itself
    /// ([`VideoMemory::written_outside`]); `false` for a cache not made for it.
    pub(super) fn written_outside(&self) -> bool {
        self.video
            .is_some_and(|(memory, _)| memory.written_outside())
    }

    /// The plane shapes of the surface to ask where `key`, a shape the cache's `shapes` hold none
    /// of, is a plane shape of the cache's surface (module doc), and no shape of either plane is
    /// held: with the cache's memory's kind, the bytes of a luma sample and the planes' image
    /// formats. Asked once a cache; `None` otherwise.
    fn plane_keys_to_ask(
        &mut self,
        key: &ShapeKey,
        shapes: &ShapeTable<P::Texture>,
    ) -> Option<(VideoMemory, [ShapeKey; 2], u64, [u64; 2])> {
        if self.asked || key.storage {
            return None;
        }
        let (memory, layout) = self.video?;
        let luma_texel = match key.plane {
            0 => key.texel_bytes,
            1 if key.texel_bytes.is_multiple_of(2) => key.texel_bytes / 2,
            _ => return None,
        };
        let (_, formats) = PLANE_FORMATS.iter().find(|(t, _)| *t == luma_texel)?;
        let keys = plane_keys(&layout, luma_texel)?;
        if keys.get(usize::try_from(key.plane).ok()?) != Some(key) {
            return None;
        }
        if (shapes.iter()).any(|s| keys.iter().any(|k| s.key.same_plane(k))) {
            return None;
        }
        self.asked = true;
        Some((memory, keys, luma_texel, *formats))
    }
}

/// The plane shapes of the planes `layout` lays out, of `luma_texel`-byte luma samples: each
/// plane's whole extent at its place and pitch, plain; `None` where a plane's rows are no whole
/// texels, or the chroma plane is not half the luma's each way, rounded up.
fn plane_keys(layout: &[PagesPlane; 2], luma_texel: u64) -> Option<[ShapeKey; 2]> {
    let key = |plane: u64| {
        let laid = layout[usize::try_from(plane).ok()?];
        let texel = luma_texel.checked_mul(plane + 1)?;
        let whole = laid.row_bytes > 0 && laid.rows > 0 && laid.row_bytes.is_multiple_of(texel);
        whole.then_some(ShapeKey {
            plane,
            offset: laid.offset,
            bytes_per_row: laid.bytes_per_row,
            width: laid.row_bytes / texel,
            height: laid.rows,
            texel_bytes: texel,
            storage: false,
        })
    };
    let keys = [key(0)?, key(1)?];
    let half = |n: u64| n.div_ceil(2);
    let halved = keys[1].width == half(keys[0].width) && keys[1].height == half(keys[0].height);
    halved.then_some(keys)
}

/// A cache's surface made ([`Caches::plane_shape`]).
pub(super) struct PlaneSurface<P: Platform> {
    /// Each plane's image, luma's then chroma's: the cache's plane shapes'.
    planes: [P::Texture; 2],
    /// The memory they lie in.
    memory: Arc<dyn SurfaceMemory>,
    /// The surface's life: what the host's video makes of its memory (an import) is kept by its
    /// identity and goes as the cache does.
    life: MemoryLife,
    /// The rows each plane holds, its own and the room below them.
    rows: [u64; 2],
    /// Each plane's shape's key, luma's then chroma's.
    keys: [ShapeKey; 2],
}

/// What a surface is asked of ([`CacheSurface::plane_ask`]): its handle, each plane's description,
/// and the plane shapes they are.
pub(super) struct SurfaceAsk {
    handle: SurfaceHandle,
    planes: [SurfacePlaneDesc; 2],
    keys: [ShapeKey; 2],
}

impl SurfaceAsk {
    /// The description the platform makes the surface of: a dma-buf's pitch on
    /// [`PLANE_ALIGNMENT`], an exportable surface's on its texels alone.
    fn desc(&self) -> SurfaceDesc<'_> {
        SurfaceDesc {
            handle: self.handle,
            pitch_multiple: match self.handle {
                SurfaceHandle::DmaBuf => PLANE_ALIGNMENT,
                SurfaceHandle::Opaque => 1,
            },
            start_multiple: PLANE_ALIGNMENT,
            planes: &self.planes,
        }
    }
}

impl<P: Platform> CacheSurface<P> {
    /// The surface to ask where `key`, a shape the cache's `shapes` hold none of, is a plane
    /// shape of the cache's surface (module doc), and no shape of either plane is held: asked
    /// once a cache. `None` otherwise.
    fn plane_ask(&mut self, key: &ShapeKey, shapes: &ShapeTable<P::Texture>) -> Option<PlaneAsk> {
        let (memory, keys, luma_texel, formats) = self.plane_keys_to_ask(key, shapes)?;
        let handle = match memory {
            VideoMemory::Opaque => SurfaceHandle::Opaque,
            VideoMemory::DmaBuf => SurfaceHandle::DmaBuf,
            #[cfg(windows)]
            VideoMemory::Drawn => {
                let (_, elements) = DRAWN_FORMATS.iter().find(|(t, _)| *t == luma_texel)?;
                return Some(PlaneAsk::Drawn(DrawnAsk {
                    keys,
                    formats,
                    elements: *elements,
                    ten_bit: luma_texel == 2,
                }));
            }
        };
        let _ = luma_texel;
        let plane = |n: usize| {
            let key = keys[n];
            let rows = key.height.next_multiple_of(CODED_ROWS[n]);
            SurfacePlaneDesc {
                pixel_format: formats[n],
                width: key.width,
                height: key.height,
                usage: PLANE_USAGE,
                rows_below: u32::try_from(rows - key.height).unwrap_or(0),
            }
        };
        Some(PlaneAsk::Exported(SurfaceAsk {
            handle,
            planes: [plane(0), plane(1)],
            keys,
        }))
    }

    /// The targets of a decode into the surface's planes, where the cache has an exported
    /// surface: counted as landed for the command buffer being walked. `zeros`: the decode took
    /// the planes' fills as met ([`SurfaceTarget::zeros`]).
    fn targets(&mut self, zeros: bool) -> Option<[SurfaceTarget<P>; 2]> {
        let Some(MadeSurface::Exported(made)) = &self.made else {
            return None;
        };
        let layout = made.memory.layout();
        let identity = made.life.identity();
        let target = |n: usize| {
            let laid = layout.get(n)?;
            Some(SurfaceTarget {
                memory: Arc::clone(&made.memory),
                identity: identity.clone(),
                texture: made.planes[n].clone_ref(),
                offset: laid.offset,
                bytes_per_row: laid.row_pitch,
                rows: made.rows[n],
                zeros,
            })
        };
        let targets = [target(0)?, target(1)?];
        self.landed = true;
        self.skipped = false;
        Some(targets)
    }
}

/// A video command buffer wrote the cache whose shapes are `shapes` and surface `surface`
/// ([`super::SurfaceCaches::unseen_writes`]): where its decodes landed in the surface
/// (`landed`, [`take_landed`]), every shape but the planes owes a fill, the planes holding the
/// picture ([`ShapeTable::owe_but_planes`]); else every shape owes one, the buffer holding it
/// ([`ShapeTable::owe_all`]).
pub(super) fn owe_video<T>(shapes: &mut ShapeTable<T>, landed: bool, counts: &mut ShapeCounts) {
    if landed {
        shapes.owe_but_planes(counts);
    } else {
        shapes.owe_all(counts);
    }
}

/// Whether a decode of the command buffer just walked landed in `surface`, taken: `None` where
/// its decodes given the surface's planes answered no picture, so it wrote nothing of the cache
/// ([`skipped`]).
pub(super) fn take_landed<P: Platform>(surface: &mut CacheSurface<P>) -> Option<bool> {
    let landed = std::mem::take(&mut surface.landed);
    if std::mem::take(&mut surface.skipped) {
        return None;
    }
    Some(landed)
}

/// A decode into the cache whose surface is `surface` answered no picture (`picture` false):
/// where it was given the surface's planes, nothing landed there ([`take_landed`]).
pub(super) fn skipped<P: Platform>(surface: &mut CacheSurface<P>, picture: bool) {
    if !picture && surface.landed {
        surface.landed = false;
        surface.skipped = true;
    }
}

/// Whether a command buffer whose decodes write the planes of the cache whose surface is
/// `surface` whole (`decoded`) writes them into the surface: the plane shapes' writes the buffer
/// lacks are not copied into it first, as the picture replaces them (module doc).
pub(super) fn decodes_into<P: Platform>(surface: &CacheSurface<P>, decoded: bool) -> bool {
    decoded && surface.is_made()
}

/// A decode took the first fill of the cache whose surface is `surface` and shapes `shapes` as
/// met, the buffer holding its make's zeros ([`super::SurfaceCaches::take_decoded`]): where the
/// cache has its surface, the fills its plane shapes owe are taken as met too, as the picture
/// lands over them (module doc), and on Windows the Direct3D 11 textures under them owe zeros
/// instead; counted in `counts`.
pub(super) fn take_plane_fills<P: Platform>(
    surface: &CacheSurface<P>,
    shapes: &mut ShapeTable<P::Texture>,
    counts: &mut ShapeCounts,
) {
    if !surface.is_made() {
        return;
    }
    let taken = shapes.take_plane_fills();
    if taken == 0 {
        return;
    }
    #[cfg(windows)]
    if let Some(MadeSurface::Drawn(made)) = &surface.made {
        made.drawn.fill_taken();
    }
    counts.plane_fills_taken += taken;
}

/// A fill of the plane shapes of the cache whose surface is `surface` from its buffer was made:
/// where the planes lie over Direct3D 11 textures, they owe no zeros (module doc).
#[cfg(windows)]
pub(super) fn planes_filled<P: Platform>(surface: &CacheSurface<P>) {
    if let Some(MadeSurface::Drawn(made)) = &surface.made {
        made.drawn.filled();
    }
}

impl<P: Platform> Caches<P> {
    /// Whether the block at `block`'s cache was made for the host's video with the two planes a
    /// surface of it has: a decode into it that is given no surface lands
    /// in the buffer.
    pub(crate) fn made_for_video(&self, block: u64) -> bool {
        let state = self.state.lock();
        (state.by_block.get(&block)).is_some_and(|c| c.surface.video.is_some())
    }
}

impl<P: Platform> SurfaceCaches<P> {
    /// Whether an encode of the block at `block`'s cache reads its surface's planes (module doc,
    /// "Encodes"): the cache has its surface, neither plane shape owes a fill or waits for one
    /// asked and not made, and no guest texture over the cache's buffer itself lives, which
    /// writes the buffer rather than a shape.
    pub(super) fn encode_reads_planes(&self, block: u64) -> bool {
        let Some(cache) = self.by_block.get(&block) else {
            return false;
        };
        let Some(MadeSurface::Exported(made)) = cache.surface.made.as_ref() else {
            return false;
        };
        let current =
            |key: &ShapeKey| (cache.shapes.iter()).any(|s| s.plane && s.key == *key && !s.owed);
        made.keys.iter().all(current) && !self.fill_deferred(block) && !cache.unshaped_live()
    }

    /// Whether every write the block at `block`'s cache's buffer lacks is a plane shape's: each
    /// dirty shape, and each shape the deferred copies asked of it note dirty, is one of its
    /// surface's planes (module doc, "Encodes").
    pub(super) fn writes_back_planes_alone(&self, block: u64) -> bool {
        let Some(cache) = self.by_block.get(&block) else {
            return false;
        };
        (cache.shapes.iter()).all(|s| !s.dirty || s.plane)
            && (self.dirty_since(block).iter()).all(|&id| cache.shapes.plane_of(id).is_some())
    }

    /// [`Caches::writable_plane`]'s find, under the caches' lock, for a texture that takes
    /// storage of the shape `key` declaring `usage`: the plane shape of `key`'s extent of the
    /// block at `block`'s cache, where its image takes every use `usage` declares, used now: a
    /// reference to it and its image, counted found. `None` where the block has no cache, or its
    /// cache holds the storage shape of `key`'s extent, which serves every texture of it
    /// (`shapes`, "The shape"); `Some(None)` where it holds no such plane shape.
    fn find_writable_plane(
        &mut self,
        block: u64,
        key: &ShapeKey,
        usage: u64,
    ) -> Option<Option<Held<P::Texture>>> {
        let now = self.tick_shapes();
        let cache = self.by_block.get_mut(&block)?;
        if cache.shapes.holds(&key.as_storage()) {
            return None;
        }
        let takes = |image: &P::Texture| usage & !image.usage() == 0;
        let found = (cache.shapes.find_plane(&key.as_plain(), now, takes))
            .map(|(reference, shape)| (reference, shape.image.clone_ref()));
        self.counts.shapes.found += u64::from(found.is_some());
        Some(found)
    }

    /// [`Caches::plane_shape`]'s ask, under the caches' lock: the surface to ask of the block at
    /// `block`'s cache for the shape `key` ([`CacheSurface::plane_ask`]).
    fn plane_ask(&mut self, block: u64, key: &ShapeKey) -> Option<PlaneAsk> {
        let cache = self.by_block.get_mut(&block)?;
        cache.surface.plane_ask(key, &cache.shapes)
    }

    /// Adds `made`, the surface `ask` asked, to the block at `block`'s cache, its planes its
    /// plane shapes, each owing a fill from the buffer: a reference to the shape `key` and its
    /// image. Where the cache went, or holds a shape of either plane, since the ask, `made` is not
    /// taken. What goes (`made`'s where not taken, and the shapes past the bound), for the caller
    /// to let go of with the lock let go of.
    fn add_planes(
        &mut self,
        block: u64,
        key: &ShapeKey,
        ask: &SurfaceAsk,
        made: ExportedSurface<P>,
    ) -> (Option<Held<P::Texture>>, Gone<P>) {
        let ExportedSurface { planes, memory } = made;
        let rows = ask.planes.map(|p| p.height + u64::from(p.rows_below));
        let keys = ask.keys;
        let fits = memory.layout().len() == 2;
        let taken = |planes, memory| {
            MadeSurface::Exported(PlaneSurface {
                planes,
                memory,
                life: MemoryLife::new(),
                rows,
                keys,
            })
        };
        let insert = ShapeTable::insert_plane;
        self.take_planes(
            block,
            (key, &ask.keys),
            (planes, memory),
            fits,
            insert,
            taken,
        )
    }

    /// Adds the surface of `planes` in `memory`, its planes' keys `keys`, to the block at
    /// `block`'s cache, as `taken` holds it: its planes the cache's plane shapes, by `insert`,
    /// each owing a fill from the buffer, and a reference to the shape `key` and its image. Where
    /// the cache went, or holds a shape of either plane, since the surface's ask, or the memory
    /// does not fit it (`fits`), nothing is taken. What goes: the surface where not taken, and the
    /// shapes past the bound.
    fn take_planes<M>(
        &mut self,
        block: u64,
        (key, keys): (&ShapeKey, &[ShapeKey; 2]),
        (planes, memory): (Vec<P::Texture>, M),
        fits: bool,
        insert: InsertPlane<P>,
        taken: impl FnOnce([P::Texture; 2], M) -> MadeSurface<P>,
    ) -> (Option<Held<P::Texture>>, NotTaken<P, M>) {
        let Some(cache) = self.by_block.get_mut(&block) else {
            return (None, (planes, Some(memory)));
        };
        let wanted = cache.surface.asked && !cache.surface.is_made();
        let held = (cache.shapes.iter()).any(|s| keys.iter().any(|k| s.key.same_plane(k)));
        if !wanted || held || !fits {
            return (None, (planes, Some(memory)));
        }
        let Ok(images) = <[P::Texture; 2]>::try_from(planes) else {
            return (None, (Vec::new(), Some(memory)));
        };
        let now = super::tick(&mut self.shape_clock, self.shape_now.as_ref());
        let mut found = None;
        let mut bytes = 0;
        for (plane, image) in keys.iter().zip(&images) {
            let (reference, _) = insert(&mut cache.shapes, *plane, image.clone_ref(), true, now);
            if plane == key {
                found = Some((reference, image.clone_ref()));
            }
            bytes += plane.bytes();
        }
        cache.surface.made = Some(taken(images, memory));
        let counts = &mut self.counts.shapes;
        counts.made += 2;
        counts.made_bytes += bytes;
        counts.planes_made += 2;
        counts.surfaces += 1;
        let live = (self.by_block.values())
            .filter(|c| c.surface.is_made())
            .count();
        let counts = &mut self.counts.shapes;
        counts.surfaces_live_most = counts.surfaces_live_most.max(live.try_into().unwrap_or(0));
        self.hold_bytes(bytes);
        let gone = self.sweep_shapes(block);
        self.note_shape_bound();
        (found, (gone, None))
    }
}

/// Lets go of what the block at `block`'s new surface left ([`NotTaken`]), logged where a release
/// was refused.
fn let_go<T>(block: u64, gone: T) {
    if let Err(refusal) = refusals::refusing(move || drop(gone)) {
        log::warn!(
            kind:% = refusal;
            "the IOSurface block at {block:#x}'s video planes or shapes past their \
             bound were let go of, and a release was refused: {refusal}"
        );
    }
}

/// What [`SurfaceCaches::add_planes`] leaves to let go of: images, and a surface's memory not taken.
type Gone<P> = NotTaken<P, Arc<dyn SurfaceMemory>>;

/// What a surface of memory `M` a cache does not take, or its shapes past their bound, leave to
/// let go of ([`SurfaceCaches::take_planes`]).
type NotTaken<P, M> = (Vec<<P as Platform>::Texture>, Option<M>);

/// How a surface's plane goes into the table of shapes ([`ShapeTable::insert_plane`]).
type InsertPlane<P> = fn(
    &mut ShapeTable<<P as Platform>::Texture>,
    ShapeKey,
    <P as Platform>::Texture,
    bool,
    u64,
) -> (ShapeRef, Again);

/// What an encode's download of a cache's planes brought the CPU: the bytes of each plane,
/// a row every `row_bytes` from its first (`Caches::encode_planes_downloaded`).
#[cfg(windows)]
pub(crate) struct DownloadedPlanes {
    pub(crate) bytes: [Vec<u8>; 2],
}

impl<P: Platform> Caches<P> {
    /// The plane shape `key` of the block at `block`'s cache, where `key` asks its surface's
    /// (module doc): the surface made of both planes with the lock let go of (exported, or on
    /// Windows over Direct3D 11 textures where the cache's video arm draws there), its planes
    /// added as the cache's plane shapes, and a reference to `key`'s and its image. `None` where
    /// the cache takes no surface for `key`, or the platform made none (counted), for the caller
    /// to make the shape's image of its own.
    pub(super) fn plane_shape(
        &self,
        device: &P::Device,
        block: u64,
        key: &ShapeKey,
    ) -> Option<Held<P::Texture>> {
        let ask = self.state.lock().plane_ask(block, key)?;
        match ask {
            PlaneAsk::Exported(ask) => {
                let made = device.new_exported_surface(&ask.desc());
                let Some(made) = made.filter(|m| m.planes.len() == 2) else {
                    self.state.lock().counts.shapes.surfaces_refused += 1;
                    return None;
                };
                let (found, gone) = self.lock().add_planes(block, key, &ask, made);
                let_go(block, gone);
                found
            }
            #[cfg(windows)]
            PlaneAsk::Drawn(ask) => {
                let Some(draw) = self.drawn() else {
                    self.state.lock().counts.shapes.surfaces_refused += 1;
                    return None;
                };
                let spares = self.drawn_spares.get();
                let spare_ask = (ask.clone(), device.recoveries());
                let spare = spares.and_then(|spares| spares.take(&spare_ask));
                let Some((made, drawn)) = spare.or_else(|| ask.make_for::<P>(device, &draw, block))
                else {
                    self.state.lock().counts.shapes.surfaces_refused += 1;
                    return None;
                };
                if let Some(spares) = spares {
                    let (device, draw, next) = (device.clone_ref(), Arc::clone(&draw), ask.clone());
                    spares.want(spare_ask, move || next.make::<P>(&device, &draw).ok());
                }
                let (found, gone) =
                    (self.state.lock()).add_drawn_planes(block, key, &ask, made, drawn);
                let_go(block, gone);
                found
            }
        }
    }

    /// The planes of the block at `block`'s surface, luma's image and chroma's, where an encode of
    /// it reads them ([`SurfaceCaches::encode_reads_planes`]; module doc, "Encodes"): rule 1 keeps
    /// them current with every shape of their planes at each encoder's end, so they hold the frame
    /// whether the encode's begin wrote them back or not. `None` otherwise, for the encode to read
    /// the cache's buffer, which then holds the newer bytes, or takes them in the fill the op
    /// waits for.
    pub(crate) fn encode_planes(&self, block: u64) -> Option<[P::Texture; 2]> {
        let state = self.state.lock();
        let cache = state.by_block.get(&block)?;
        log::info!(
            "hardware video: encode planes ENTER block={block:#x} made={} reads_planes={} shapes={}",
            match cache.surface.made.as_ref() {
                Some(MadeSurface::Exported(_)) => "exported",
                #[cfg(windows)]
                Some(MadeSurface::Drawn(_)) => "drawn",
                None => "none",
            },
            state.encode_reads_planes(block),
            cache.shapes.iter().count()
        );
        if let Some(MadeSurface::Exported(made)) = cache.surface.made.as_ref() {
            if !state.encode_reads_planes(block) {
                return None;
            }
            return Some([made.planes[0].clone_ref(), made.planes[1].clone_ref()]);
        }
        // A cache whose picture is the platform's own image rather than an imported surface: a
        // video shape the platform would not make in place over the block's pages
        // (`rt-shape-in-place-refused-video`) keeps every plane in an image of its own, and the
        // guest's frame is there, not in the buffer. An encode of both planes whole reads those
        // images as it reads a surface's planes; a shape owing a fill has nothing current yet.
        if state.fill_deferred(block) || cache.unshaped_live() {
            log::info!(
                "hardware video: encode planes: no surface and no current shape for {block:#x} (fill_deferred={} unshaped_live={} shapes={})",
                state.fill_deferred(block),
                cache.unshaped_live(),
                cache.shapes.iter().count()
            );
            return None;
        }
        let image = |plane: u64| {
            cache
                .shapes
                .iter()
                .filter(|shape| shape.key.plane == plane && !shape.owed)
                // A cache may hold more than one shape over a plane: the video plane itself, whose
                // texels are the picture's samples, and a wider one the guest made for its display
                // (a BGRA texture of four bytes a texel over the same surface). The biggest is the
                // display's, and reading it as the plane's samples would hand the encoder a
                // picture of the wrong format, so only a plane format answers: one texel a luma
                // sample, two a chroma pair (`video_host::plane_texel_bytes`).
                .filter(|shape| {
                    super::super::super::video_host::plane_texel_bytes(shape.image.pixel_format())
                        .is_some()
                })
                .max_by_key(|shape| shape.bytes)
                .map(|shape| shape.image.clone_ref())
        };
        let planes = [image(0), image(1)];
        match planes {
            [Some(luma), Some(chroma)] => Some([luma, chroma]),
            [luma, chroma] => {
                log::info!(
                    "hardware video: encode planes: shapes={} luma={} chroma={} (made={} plane_keys={:?})",
                    cache.shapes.iter().count(),
                    luma.is_some(),
                    chroma.is_some(),
                    cache.surface.made.is_some(),
                    cache
                        .shapes
                        .iter()
                        .map(|s| (s.plane, s.key.plane, s.owed))
                        .collect::<Vec<_>>()
                );
                None
            }
        }
    }

    /// [`Self::encode_planes`]' download, for a cache whose pictures only the GPU reads: each plane
    /// shape's rows copied by the GPU into a host-visible buffer of the caches' own, and read there,
    /// which is where an encode of a device cache takes its source on Windows. This is the caches'
    /// own download machinery, as a write-back uses it: the copies' bytes counted as the caches'
    /// downloads (the copies line's "downloads of ... bytes"), recorded on a queue of the caches' own
    /// — not the encoder's, whose family lists no transfer bit (`video_encode`'s constraint 1) — and
    /// waited for before the CPU reads them.
    ///
    /// `planes` asks, per plane, the bytes of a row as the encoder reads them and the rows it reads.
    /// `None` where the cache has no shape of a plane format for a plane, or one owes a fill: nothing
    /// current is there to copy. `Err` where the platform refused a copy or its wait.
    ///
    /// Unlike [`ShapeTable::downloaded`], nothing is taken as written into the surface's pages: an
    /// encode only reads, so the shapes stay as they were and the cache's buffer still owes them
    /// (`super`'s module doc, "Straight downloads" is a write-back's rule, not a read's).
    #[cfg(windows)]
    pub(crate) fn encode_planes_downloaded(
        &self,
        device: &P::Device,
        block: u64,
        planes: [(u64, u64); 2],
    ) -> Result<Option<DownloadedPlanes>, String> {
        let lengths = planes.map(|(row_bytes, rows)| row_bytes.saturating_mul(rows));
        if lengths.contains(&0) {
            log::debug!("an encode download: a plane of no bytes ({lengths:?})");
            return Ok(None);
        }
        let (queue, [luma, chroma]) = {
            let mut download = self.encode_download.lock();
            (
                (download.queue(device))?.clone_ref(),
                download.buffers(device, lengths)?,
            )
        };
        let cb = (queue.command_buffer())
            .ok_or_else(|| "an encode download: no command buffer".to_owned())?;
        let blit =
            (cb.blit_encoder()).ok_or_else(|| "an encode download: no blit encoder".to_owned())?;
        {
            let mut state = self.state.lock();
            if state.fill_deferred(block) {
                log::debug!("an encode download: the block at {block:#x} owes a fill");
                return Ok(None);
            }
            let SurfaceCaches {
                by_block, counts, ..
            } = &mut *state;
            let Some(cache) = by_block.get(&block) else {
                log::debug!("an encode download: no cache at {block:#x}");
                return Ok(None);
            };
            if cache.unshaped_live() {
                log::debug!(
                    "an encode download: the block at {block:#x} has a live unshaped write"
                );
                return Ok(None);
            }
            // The plane shapes an encode reads: the plane's own of a plane format, owing no fill,
            // the biggest of them (a wider shape the guest displays is not the plane's samples).
            let pick = |plane: u64| {
                (cache.shapes.iter())
                    .filter(|shape| shape.key.plane == plane && !shape.owed)
                    .filter(|shape| {
                        super::super::super::video_host::plane_texel_bytes(
                            shape.image.pixel_format(),
                        )
                        .is_some()
                    })
                    .max_by_key(|shape| shape.bytes)
            };
            let (Some(from_luma), Some(from_chroma)) = (pick(0), pick(1)) else {
                return Err(format!(
                    "an encode download: no plane shape of a plane format for both planes \
                     (luma={} chroma={} shapes={})",
                    pick(0).is_some(),
                    pick(1).is_some(),
                    cache.shapes.iter().count()
                ));
            };
            for (n, (shape, buffer)) in [(from_luma, &luma), (from_chroma, &chroma)]
                .into_iter()
                .enumerate()
            {
                let (row_bytes, rows) = planes[n];
                let key = shape.key;
                // The rows as the encoder reads them: the shape's texels, as many as its row holds.
                let texels = key.width.min(row_bytes / key.texel_bytes.max(1));
                let rows = rows.min(key.height);
                if texels == 0 || rows == 0 {
                    return Err(format!(
                        "an encode download: a plane of no extent (texels {texels}, rows {rows}, \
                         row bytes {row_bytes}, shape {}x{} of {} bytes a texel)",
                        key.width, key.height, key.texel_bytes
                    ));
                }
                let copied = blit.encode(BlitCmd::CopyTextureToBuffer {
                    source_texture: Some(&shape.image),
                    source_slice: 0,
                    source_level: 0,
                    source_origin: MtlOrigin::default(),
                    source_size: MtlSize::new(texels, rows, 1),
                    destination_buffer: Some(buffer),
                    destination_offset: 0,
                    destination_bytes_per_row: row_bytes,
                    destination_bytes_per_image: row_bytes.saturating_mul(rows),
                    options: None,
                });
                if !copied.recorded() {
                    return Err("an encode download: the platform refused a copy".to_owned());
                }
                counts.shapes.downloaded += 1;
                counts.shapes.downloaded_bytes += shape.bytes;
                reims_vgpu_vulkan::answer::count_kind(DOWNLOADS);
                reims_vgpu_vulkan::answer::count_kind_by(DOWNLOAD_BYTES, shape.bytes);
            }
        }
        let ended = blit.encode(BlitCmd::EndEncoding);
        if !ended.recorded() {
            return Ok(None);
        }
        // A copy whose commit or wait failed may write its buffer still: the buffers go, so no
        // later frame stages a plane in them (`vulkan_video`'s `SourceDownload` parks one the
        // same way).
        if let Err(why) =
            (cb.commit()).map_err(|raise| format!("an encode download's commit: {raise}"))
        {
            self.encode_download.lock().planes = [None, None];
            return Err(why);
        }
        cb.wait_until_completed();
        if cb.status() != CommandBufferStatus::COMPLETED {
            self.encode_download.lock().planes = [None, None];
            return Err(format!(
                "an encode download's copy ended at status {}",
                cb.status().raw()
            ));
        }
        let mut out = [Vec::new(), Vec::new()];
        for (n, buffer) in [&luma, &chroma].into_iter().enumerate() {
            let length = usize::try_from(lengths[n]).unwrap_or(0);
            let mut bytes = vec![0_u8; length];
            // SAFETY: the platform keeps a Shared buffer's host memory readable (`buffers`), and the
            // wait returned with the copies completed, so the GPU's writes are there.
            let landed =
                unsafe { std::slice::from_raw_parts(buffer.contents().as_ptr::<u8>(), length) };
            bytes.copy_from_slice(landed);
            out[n] = bytes;
        }
        Ok(Some(DownloadedPlanes { bytes: out }))
    }

    /// The plane image a texture that takes storage, of the shape `key` over the block at
    /// `block`'s cache, views where it writes a plane of the cache's surface whole (module doc,
    /// "Writes"): where `usage`, the usage it declares, asks `ShaderWrite` and no use the planes
    /// are not asked ([`PLANE_USAGE`]: no `ShaderAtomic`, and not the Unknown usage), the plane
    /// shape of `key`'s extent, made with its surface where the cache asks it now
    /// ([`Self::plane_shape`]), where its image takes every use `usage` declares: a reference to
    /// it and its image. `None` otherwise, for the caller to take the storage shape of `key` as
    /// before: where the cache holds the storage shape of `key`'s extent,
    /// which serves every texture of it, where the plane image lacks `ShaderWrite` (such as
    /// Windows Direct3D 11 drawn planes), and where `key`'s extent is no plane's whole.
    pub(crate) fn writable_plane(
        &self,
        device: &P::Device,
        block: u64,
        key: &ShapeKey,
        usage: u64,
    ) -> Option<Held<P::Texture>> {
        let writes = usage & TEXTURE_USAGE_WRITES != 0 && usage & !PLANE_USAGE == 0;
        if !writes || self.shape_maker.get().is_none() {
            return None;
        }
        if let Some(found) = self.lock().find_writable_plane(block, key, usage)? {
            return Some(found);
        }
        let held = self.plane_shape(device, block, &key.as_plain())?;
        (usage & !held.1.usage() == 0).then_some(held)
    }

    /// The planes of the block at `block`'s surface (module doc), as the targets of a decode that
    /// shows them whole, where its cache has one: the command buffer being walked lands its
    /// picture there ([`owe_video`]). `None` where it has none.
    pub(crate) fn surface_targets(&self, block: u64) -> Option<[SurfaceTarget<P>; 2]> {
        let mut state = self.state.lock();
        let cache = state.by_block.get_mut(&block)?;
        let zeros = cache.zeros;
        cache.surface.targets(zeros)
    }
}

/// A cache's surface made over Direct3D 11 textures ([`Caches::plane_shape`], on Windows).
#[cfg(windows)]
pub(super) struct DrawnSurface<P: Platform> {
    /// Each plane's image, luma's then chroma's: the cache's plane shapes'.
    planes: [P::Texture; 2],
    /// The memory they lie in.
    memory: Arc<dyn ImportedSurfaceMemory>,
    /// The Direct3D 11 textures under them, and their draws.
    drawn: Arc<DrawnPlanes>,
    /// The surface's life: its identity goes as the cache does.
    life: MemoryLife,
}

/// What a surface over Direct3D 11 textures is asked of ([`CacheSurface::plane_ask`]): the
/// plane shapes, each plane's image format and its texture's element format, and whether its
/// samples are 16 bits.
#[cfg(windows)]
#[derive(Clone, PartialEq)]
pub(super) struct DrawnAsk {
    keys: [ShapeKey; 2],
    formats: [u64; 2],
    elements: [u64; 2],
    ten_bit: bool,
}

/// The picture sizes and depths (the luma plane's width and height, and whether its samples are
/// 16 bits) of the caches whose Direct3D 11 textures the process logged not made
/// ([`DrawnAsk::make_for`]), so that each is logged once, the first [`UNDRAWN_SIZES`] of them.
#[cfg(windows)]
static UNDRAWN_SAID: reims_vgpu_vulkan::core::sync::Mutex<Vec<(u64, u64, bool)>> =
    reims_vgpu_vulkan::core::sync::Mutex::new(Vec::new());

/// The most picture sizes and depths [`UNDRAWN_SAID`] logs: a guest that cycles through more
/// adds no lines past them.
#[cfg(windows)]
const UNDRAWN_SIZES: usize = 16;

/// The spare surfaces over Direct3D 11 textures made ahead (the module doc), by their ask and the
/// device's recoveries they were made at.
#[cfg(windows)]
pub(super) type DrawnSpares<P> = Spares<(DrawnAsk, u64), (ImportedSurface<P>, DrawnPlanes)>;

/// The kinds [`DrawnSpares`] count (the module doc). No degradation.
#[cfg(windows)]
static DRAWN_SPARE_CODES: SpareCodes = SpareCodes {
    used: "video-drawn-spares-used",
    missed: "video-drawn-spares-missed",
    waited: "video-drawn-spares-waited",
    wait_ns: "video-drawn-spares-wait-ns",
    wait_max_ns: "video-drawn-spares-wait-max-ns",
    made: "video-drawn-spares-made",
    dropped: "video-drawn-spares-dropped",
};

/// The spare surfaces made ahead for a device's caches (the module doc), each make under the
/// device's reset `gate` held shared, the asks' waits timed by `now`.
#[cfg(windows)]
pub(super) fn drawn_spares<P: Platform>(gate: Arc<RwLock<()>>, now: Now) -> DrawnSpares<P> {
    Spares::new(
        "reims-vgpu.graphics-drawn-spares",
        gate,
        &DRAWN_SPARE_CODES,
        now,
    )
}

/// Why [`DrawnAsk::make`] made no surface.
#[cfg(windows)]
enum Unmade {
    /// The textures were not made, and why.
    Textures(String),
    /// The platform made none, or the shapes are past a texture's size.
    None,
}

#[cfg(windows)]
impl DrawnAsk {
    /// The surface that `device` makes over new Direct3D 11 textures of the plane shapes' sizes,
    /// which `draw` makes, with those textures; why none was made where either makes none.
    fn make<P: Platform>(
        &self,
        device: &P::Device,
        draw: &Arc<reims_vgpu_video::vaapi::PlaneDraw>,
    ) -> Result<(ImportedSurface<P>, DrawnPlanes), Unmade> {
        let width = u32::try_from(self.keys[0].width).map_err(|_| Unmade::None)?;
        let height = u32::try_from(self.keys[0].height).map_err(|_| Unmade::None)?;
        let drawn =
            DrawnPlanes::new(draw, (width, height), self.ten_bit).map_err(Unmade::Textures)?;
        let targets = drawn.targets();
        let handles = [targets.luma_handle(), targets.chroma_handle()];
        let bind_flags = targets.bind_flags();
        let planes: [D3d11PlaneDesc<'_>; 2] = std::array::from_fn(|n| D3d11PlaneDesc {
            handle: handles[n],
            image_format: self.elements[n],
            pixel_format: self.formats[n],
            width: self.keys[n].width,
            height: self.keys[n].height,
            usage: DRAWN_USAGE,
            bind_flags: bind_flags[n],
        });
        (device.import_d3d11_surface(&planes))
            .filter(|made| made.planes.len() == 2)
            .map(|made| (made, drawn))
            .ok_or(Unmade::None)
    }

    /// [`Self::make`] for the block at `block`'s cache: `None` where no surface was made, the
    /// process's first miss of the textures of each picture size and depth logged with why (the
    /// call that refused and its HRESULT). The caller then keeps the plane
    /// shapes in images of their own, where each picture lands by the CPU's copy.
    fn make_for<P: Platform>(
        &self,
        device: &P::Device,
        draw: &Arc<reims_vgpu_video::vaapi::PlaneDraw>,
        block: u64,
    ) -> Option<(ImportedSurface<P>, DrawnPlanes)> {
        match self.make::<P>(device, draw) {
            Ok(made) => Some(made),
            Err(Unmade::Textures(why)) => {
                let (width, height) = (self.keys[0].width, self.keys[0].height);
                let size = (width, height, self.ten_bit);
                let first = {
                    let mut said = UNDRAWN_SAID.lock();
                    let first = !said.contains(&size) && said.len() < UNDRAWN_SIZES;
                    if first {
                        said.push(size);
                    }
                    first
                };
                if first {
                    let bits = if self.ten_bit { 10 } else { 8 };
                    log::warn!(
                        "the IOSurface block at {block:#x}: no Direct3D 11 textures for its \
                         {width}x{height} {bits}-bit video planes ({why}); they stay in images of \
                         their own, where each picture lands by the CPU's copy, counted as \
                         surfaces the platform made none of, as are later caches of that size \
                         and depth whose textures are not made, unlogged"
                    );
                }
                None
            }
            Err(Unmade::None) => None,
        }
    }
}

#[cfg(windows)]
impl<P: Platform> CacheSurface<P> {
    /// The targets of a decode into the surface's planes, where the cache has a drawn surface:
    /// counted as landed for the command buffer being walked.
    fn drawn_targets(&mut self) -> Option<[DrawnTarget<P>; 2]> {
        let Some(MadeSurface::Drawn(made)) = &self.made else {
            return None;
        };
        let identity = made.life.identity();
        let target = |n: usize| DrawnTarget {
            memory: Arc::clone(&made.memory),
            planes: Arc::clone(&made.drawn),
            identity: identity.clone(),
            texture: made.planes[n].clone_ref(),
        };
        let targets = [target(0), target(1)];
        self.landed = true;
        self.skipped = false;
        Some(targets)
    }
}

#[cfg(windows)]
impl<P: Platform> SurfaceCaches<P> {
    /// The Direct3D 11 textures under the planes of the blocks `counts` names whose caches still
    /// hold their make's zeros where a decode took their first fill as met
    /// ([`super::SurfaceCache::zeros`]) as a command buffer that used them finishes, and that
    /// owe zeros: no decode answered a picture over them, so none is drawn, and the caller
    /// clears them to the zeros a fill would have left before the buffer's commit, and says them
    /// written to the surface's memory, which each comes with (module doc).
    pub(super) fn undrawn(
        &self,
        counts: &[super::Count],
    ) -> Vec<(Arc<DrawnPlanes>, Arc<dyn ImportedSurfaceMemory>)> {
        (counts.iter())
            .filter_map(|count| {
                let cache = self.by_block.get(&count.block)?;
                let Some(MadeSurface::Drawn(made)) =
                    cache.surface.made.as_ref().filter(|_| cache.zeros)
                else {
                    return None;
                };
                (made.drawn.owes_zeros())
                    .then(|| (Arc::clone(&made.drawn), Arc::clone(&made.memory)))
            })
            .collect()
    }

    /// Adds `made`, the surface `ask` asked over the textures `drawn`, to the block at `block`'s
    /// cache, its planes its plane shapes, each owing a fill from the buffer: a reference to the
    /// shape `key` and its image. Where the cache went, or holds a shape of either plane, since
    /// the ask, `made` is not taken. What goes (`made` and `drawn` where not taken, and the shapes
    /// past the bound), for the caller to let go of with the lock let go of.
    fn add_drawn_planes(
        &mut self,
        block: u64,
        key: &ShapeKey,
        ask: &DrawnAsk,
        made: ImportedSurface<P>,
        drawn: DrawnPlanes,
    ) -> (Option<Held<P::Texture>>, DrawnGone<P>) {
        let ImportedSurface { planes, memory } = made;
        let taken = |planes, (memory, drawn)| {
            MadeSurface::Drawn(DrawnSurface {
                planes,
                memory,
                drawn: Arc::new(drawn),
                life: MemoryLife::new(),
            })
        };
        let insert = ShapeTable::insert_drawn_plane;
        let made = (planes, (memory, drawn));
        self.take_planes(block, (key, &ask.keys), made, true, insert, taken)
    }
}

/// What [`SurfaceCaches::add_drawn_planes`] lets go of: images, and a surface's memory and
/// textures not taken.
#[cfg(windows)]
type DrawnGone<P> = NotTaken<P, (Arc<dyn ImportedSurfaceMemory>, DrawnPlanes)>;

#[cfg(windows)]
impl<P: Platform> Caches<P> {
    /// The planes of the block at `block`'s surface over Direct3D 11 textures (module doc), as
    /// the targets of a decode that shows them whole, where its cache has one: the command
    /// buffer being walked lands its picture there ([`owe_video`]). `None` where it has none.
    pub(crate) fn drawn_targets(&self, block: u64) -> Option<[DrawnTarget<P>; 2]> {
        let mut state = self.state.lock();
        state.by_block.get_mut(&block)?.surface.drawn_targets()
    }

    /// Makes `in_flight`, the guest's decodes in flight on the device's video at its last decode,
    /// the spare surfaces an ask keeps (module doc), where the caches make spares.
    pub(crate) fn saw_decodes_in_flight(&self, in_flight: u64) {
        if let Some(spares) = self.drawn_spares.get() {
            spares.set_depth(in_flight);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// NV12's planes at 1920x1080, rows 2048 bytes apart, chroma from byte 0x220000.
    fn nv12() -> [PagesPlane; 2] {
        [
            PagesPlane {
                offset: 0,
                bytes_per_row: 2048,
                row_bytes: 1920,
                rows: 1080,
            },
            PagesPlane {
                offset: 0x22_0000,
                bytes_per_row: 2048,
                row_bytes: 1920,
                rows: 540,
            },
        ]
    }

    #[test]
    fn a_video_cache_s_plane_keys_are_its_planes_whole() {
        let keys = plane_keys(&nv12(), 1).expect("NV12's planes");
        assert_eq!(
            (keys[0].width, keys[0].height, keys[0].texel_bytes),
            (1920, 1080, 1)
        );
        assert_eq!(
            (keys[1].width, keys[1].height, keys[1].texel_bytes),
            (960, 540, 2)
        );
        assert_eq!((keys[1].offset, keys[1].bytes_per_row), (0x22_0000, 2048));
        assert!(!keys[0].storage && !keys[1].storage);
        // 16-bit samples: P010's planes of the same bytes are 960 pixels wide.
        let wide = plane_keys(&nv12(), 2).expect("16-bit planes");
        assert_eq!((wide[0].width, wide[1].width), (960, 480));
        // A chroma plane that is not half the luma's is no 4:2:0 picture's.
        let mut odd = nv12();
        odd[1].rows = 1080;
        assert!(plane_keys(&odd, 1).is_none());
    }

    #[test]
    fn a_landed_decode_leaves_the_planes_holding_it() {
        use reims_vgpu_vulkan::core::testkit::FakePlatform;

        let mut surface = CacheSurface::<FakePlatform>::new(Some(VideoMemory::DmaBuf), None);
        assert_eq!(take_landed(&mut surface), Some(false));
        surface.landed = true;
        assert_eq!(take_landed(&mut surface), Some(true));
        assert_eq!(take_landed(&mut surface), Some(false));
        // A decode given the planes that answered no picture wrote nothing of the cache.
        surface.landed = true;
        skipped(&mut surface, false);
        assert_eq!(take_landed(&mut surface), None);
        assert_eq!(take_landed(&mut surface), Some(false));
        // A cache with no surface takes none of it.
        assert!(!decodes_into(&surface, true));
    }

    #[test]
    fn an_exportable_surface_takes_any_pitch_and_a_dma_buf_256() {
        let planes = [0, 1].map(|n| SurfacePlaneDesc {
            pixel_format: [10, 30][n],
            width: 1920 >> n,
            height: 1080 >> n,
            usage: PLANE_USAGE,
            rows_below: 0,
        });
        let keys = plane_keys(&nv12(), 1).expect("NV12's planes");
        for (handle, pitch_multiple) in [(SurfaceHandle::Opaque, 1), (SurfaceHandle::DmaBuf, 256)] {
            let ask = SurfaceAsk {
                handle,
                planes,
                keys,
            };
            let desc = ask.desc();
            assert_eq!(desc.handle, handle);
            assert_eq!(
                (desc.pitch_multiple, desc.start_multiple),
                (pitch_multiple, 256),
                "{handle:?}"
            );
        }
    }

    #[test]
    fn plane_shape_makes_exported_planes_without_holding_cache_lock() {
        use super::super::super::surface_pages::tests::BLOCK;
        use super::super::tests::cached;

        let r = cached();
        let planes = [
            PagesPlane {
                offset: 0,
                bytes_per_row: 64,
                row_bytes: 64,
                rows: 48,
            },
            PagesPlane {
                offset: 64 * 48,
                bytes_per_row: 64,
                row_bytes: 64,
                rows: 24,
            },
        ];
        {
            let mut state = r.dec.surface_caches.lock();
            let cache = state.by_block.get_mut(&BLOCK).expect("the rig's cache");
            cache.surface = CacheSurface::new(Some(VideoMemory::Opaque), Some(&planes));
        }
        let luma_key = ShapeKey {
            plane: 0,
            offset: 0,
            bytes_per_row: 64,
            width: 64,
            height: 48,
            texel_bytes: 1,
            storage: false,
        };
        // Refused exported surface path (must not re-lock `self.state` while held).
        r.p.world().give_exported_surfaces(false);
        let refused = r
            .dec
            .surface_caches
            .plane_shape(&r.device, BLOCK, &luma_key);
        assert!(refused.is_none());
        assert_eq!(r.dec.caches().counts().shapes.surfaces_refused, 1);

        // Reset `asked` and exercise the accepted exported surface path.
        {
            let mut state = r.dec.surface_caches.lock();
            let cache = state.by_block.get_mut(&BLOCK).expect("the rig's cache");
            cache.surface = CacheSurface::new(Some(VideoMemory::Opaque), Some(&planes));
        }
        r.p.world().give_exported_surfaces(true);
        let made = r
            .dec
            .surface_caches
            .plane_shape(&r.device, BLOCK, &luma_key);
        assert!(made.is_some(), "exported surface planes created and cached");
        assert_eq!(r.dec.caches().counts().shapes.surfaces, 1);
    }
}

/// The rt platform's surfaces over the Direct3D 11 textures that reims-vgpu-video's plane draws
/// make, on the Windows host.
#[cfg(all(test, windows))]
mod rt_windows_tests {
    use reims_vgpu_vulkan::RtPlatform;

    use super::*;

    /// A video cache's planes over the plane draws' textures, of 8-bit and of 16-bit samples, are
    /// a surface the rt platform makes: two planes of the cache's plane formats, the luma's size
    /// and the chroma's half of it (the module doc).
    #[test]
    #[ignore = "needs Direct3D 11 on the rt device's GPU: run on the Windows host"]
    fn the_rt_platform_makes_a_surface_over_the_plane_draws_textures() {
        let platform = Arc::new(RtPlatform::new());
        crate::entry::run(|| {
            let device = platform.system_default_device().expect("an rt device");
            let runtime = crate::video::runtime::PlatformRuntime::of(&platform);
            let hold = crate::graphics::video_host::STALL_HOLD;
            let draw =
                reims_vgpu_video::vaapi::PlaneDraw::new(device.host_gpu().luid, runtime, hold)
                    .expect("the plane draws on the device's adapter");
            let draw = Arc::new(draw);
            let sizes: [(u64, u64); 2] = [(64, 48), (32, 24)];
            for ((texel, views), (_, elements)) in PLANE_FORMATS.iter().zip(&DRAWN_FORMATS) {
                let drawn = DrawnPlanes::new(&draw, (64, 48), *texel == 2).expect("the textures");
                let targets = drawn.targets();
                let handles = [targets.luma_handle(), targets.chroma_handle()];
                let bind_flags = targets.bind_flags();
                let planes: [D3d11PlaneDesc<'_>; 2] = std::array::from_fn(|n| D3d11PlaneDesc {
                    handle: handles[n],
                    image_format: elements[n],
                    pixel_format: views[n],
                    width: sizes[n].0,
                    height: sizes[n].1,
                    usage: DRAWN_USAGE,
                    bind_flags: bind_flags[n],
                });
                let made = device
                    .import_d3d11_surface(&planes)
                    .expect("a surface over the textures");
                assert_eq!(made.planes.len(), 2, "{texel}-byte samples");
                for (n, plane) in made.planes.iter().enumerate() {
                    let made_as = (plane.width(), plane.height(), plane.pixel_format());
                    let asked = (sizes[n].0, sizes[n].1, views[n]);
                    assert_eq!(made_as, asked, "plane {n} of {texel}-byte samples");
                }
            }
        });
    }
}

/// On Windows, a video cache's surface over the plane draws' Direct3D 11 textures in the caches'
/// rig: the plane shapes' fills a decode takes as met (the module doc).
#[cfg(test)]
#[cfg(windows)]
mod drawn_tests {
    use reims_vgpu_graphics::ops::{RGFX_SURFACE_USE_WRITES, RgfxOpSurfaceUse};
    use reims_vgpu_video::core::runtime::StdRuntime;
    use reims_vgpu_video::vaapi::PlaneDraw;
    use reims_vgpu_vulkan::core::platform::command::{CommandBuffer as _, CommandQueue as _};
    use reims_vgpu_vulkan::core::platform::values::TextureDesc;
    use reims_vgpu_vulkan::core::testkit::FakePlatform;

    use super::super::super::surface_pages::tests::{BLOCK, Rig};
    use super::super::Reach;
    use super::super::tests::cached;
    use super::*;

    /// The memory of the rig's surface: how many times its planes were said written.
    #[derive(Default)]
    struct Told {
        done: std::sync::atomic::AtomicUsize,
    }

    impl ImportedSurfaceMemory for Told {
        fn external_writes_done(&self) -> Result<(), String> {
            self.done.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(())
        }
    }

    impl Told {
        /// How many times the planes were said written.
        fn times(&self) -> usize {
            self.done.load(std::sync::atomic::Ordering::SeqCst)
        }
    }

    /// The planes of the rig's 64 by 48 NV12 surface in its pages: the luma's rows, then the
    /// chroma's.
    const PLANES: [PagesPlane; 2] = [
        PagesPlane {
            offset: 0,
            bytes_per_row: 64,
            row_bytes: 64,
            rows: 48,
        },
        PagesPlane {
            offset: 64 * 48,
            bytes_per_row: 64,
            row_bytes: 64,
            rows: 24,
        },
    ];

    /// The rig's cache made for the host's video, its surface's planes over the Direct3D 11
    /// textures `draw` makes, its plane shapes owing their fills from the buffer, as
    /// [`SurfaceCaches::add_drawn_planes`] leaves a new surface's: the textures, the CPU
    /// generation of the first fill the cache owes, and the surface's memory.
    fn drawn_cache(r: &Rig, draw: &Arc<PlaneDraw>) -> (Arc<DrawnPlanes>, u64, Arc<Told>) {
        let drawn = Arc::new(DrawnPlanes::new(draw, (64, 48), false).expect("the textures"));
        let images: [<FakePlatform as Platform>::Texture; 2] = std::array::from_fn(|n| {
            let desc = r.p.texture_descriptor(&TextureDesc {
                pixel_format: PLANE_FORMATS[0].1[n],
                width: 64 >> n,
                height: 48 >> n,
                usage: DRAWN_USAGE,
                ..TextureDesc::default()
            });
            (r.device.new_texture(&desc)).expect("a plane's image")
        });
        let key = |plane, offset, width, height, texel_bytes| ShapeKey {
            plane,
            offset,
            bytes_per_row: 64,
            width,
            height,
            texel_bytes,
            storage: false,
        };
        let keys = [key(0, 0, 64, 48, 1), key(1, 64 * 48, 32, 24, 2)];
        let mut state = r.dec.surface_caches.lock();
        let cache = state.by_block.get_mut(&BLOCK).expect("the rig's cache");
        let owed = cache.first_fill.expect("the cache owes its first fill");
        cache.surface = CacheSurface::new(Some(VideoMemory::Drawn), Some(&PLANES));
        cache.surface.asked = true;
        for (key, image) in keys.into_iter().zip(&images) {
            drop(
                cache
                    .shapes
                    .insert_drawn_plane(key, image.clone_ref(), true, 0),
            );
        }
        let memory = Arc::new(Told::default());
        cache.surface.made = Some(MadeSurface::Drawn(DrawnSurface {
            planes: images,
            memory: Arc::clone(&memory) as Arc<dyn ImportedSurfaceMemory>,
            drawn: Arc::clone(&drawn),
            life: MemoryLife::new(),
        }));
        (drawn, owed, memory)
    }

    /// The use of a decode that writes the rig's block at CPU generation `cpu_gen`.
    fn decodes(cpu_gen: u64) -> [RgfxOpSurfaceUse; 1] {
        [RgfxOpSurfaceUse {
            block_offset: BLOCK,
            cpu_gen,
            flags: RGFX_SURFACE_USE_WRITES,
            reserved_14: 0,
        }]
    }

    /// The reach of a command buffer of a decode alone that writes the rig's surface's planes
    /// whole.
    fn decoding() -> Reach {
        Reach {
            context: None,
            work: false,
            video: true,
            decoded: vec![(BLOCK, PLANES)],
            named: vec![(BLOCK, false)],
        }
    }

    /// The fills of a buffer or an image from a buffer that `r`'s platform was asked for since
    /// `mark`.
    fn fills_since(r: &Rig, mark: u64) -> usize {
        (r.p.call_log().since(mark).iter())
            .filter(|c| c.sel.starts_with("copyFromBuffer:"))
            .count()
    }

    /// A decode that writes the planes whole, into a new cache whose surface's planes lie over
    /// Direct3D 11 textures, takes the plane shapes' fills as met with the cache's first fill:
    /// its command buffer fills neither and waits for no fill, and the textures owe zeros
    /// instead, for the picture's draw to write. Nothing is filled at its finish either, its
    /// picture answered
    #[test]
    #[ignore = "needs Direct3D 11 on the default adapter: run on the Windows host"]
    fn a_decode_into_a_new_drawn_cache_fills_no_plane_shape_and_waits_for_none() {
        let r = cached();
        let hold = crate::graphics::video_host::STALL_HOLD;
        let draw =
            Arc::new(PlaneDraw::new(None, StdRuntime::shared(), hold).expect("the plane draws"));
        let (drawn, owed, _) = drawn_cache(&r, &draw);
        let queue = r.device.new_command_queue().unwrap();
        let cb = queue.command_buffer().unwrap();
        let caches = &r.dec.surface_caches;
        let mark = r.p.call_log().mark();
        let (waits, uses) = (caches.before(&r.device, &cb, &decodes(owed), &decoding())).unwrap();
        assert!(!waits, "no wait on the GPU");
        assert!(
            caches.lock().last_fill(BLOCK).is_none(),
            "no fill to wait for"
        );
        let counts = r.dec.caches().counts();
        assert_eq!(
            (counts.fills, counts.made_fills, counts.decode_firsts),
            (0, 0, 1)
        );
        let shapes = counts.shapes;
        assert_eq!(
            (shapes.fills, shapes.fills_made, shapes.plane_fills_taken),
            (0, 0, 2)
        );
        assert!(drawn.owes_zeros(), "the textures owe zeros");
        drop(caches.drawn_targets(BLOCK).expect("the decode's targets"));
        caches.decoded(Some(&r.device), BLOCK, true).unwrap();
        (caches.finish(&r.device, 7, &cb, uses.unwrap(), || cb.commit())).unwrap();
        assert_eq!(fills_since(&r, mark), 0, "nothing filled");
        assert!(drawn.owes_zeros(), "the picture's draw writes them");
    }

    /// A decode whose textures show the planes of a cache whose surface lies over Direct3D 11
    /// textures whole is given the surface's planes, which its picture is drawn into, and makes
    /// no memory of the cache's buffer, a deferred one whose memory is not made, as a Windows
    /// video cache's is (the module doc of `surface_cache`, "Deferred memory"). One whose
    /// textures do not show them whole lands its picture in the buffer, and makes it, once
    #[test]
    #[ignore = "needs Direct3D 11 on the default adapter: run on the Windows host"]
    fn a_decode_drawn_into_a_caches_surface_makes_no_memory_of_its_buffer() {
        use super::super::tests::{surface_texture_as, with_facts};
        use reims_vgpu_graphics::wire::RgfxTextureFromIOSurface;
        use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
        use reims_vgpu_vulkan::core::platform::types::PixelFormatInfo;
        use reims_vgpu_vulkan::core::testkit::Step;
        use reims_vgpu_vulkan::core::testkit::impls::resource::MAKE_MEMORY;
        use reims_vgpu_vulkan::core::testkit::objects::{CompleteOn, Model};
        use zerocopy::{FromBytes as _, IntoBytes as _};
        let hold = crate::graphics::video_host::STALL_HOLD;
        let draw =
            Arc::new(PlaneDraw::new(None, StdRuntime::shared(), hold).expect("the plane draws"));
        for whole in [true, false] {
            let mut r = cached();
            r.dec.hold_resource_ids(0, 1);
            let page = r.page;
            assert_eq!(r.buffer(10, BLOCK, 2 * page), Ok(()));
            // Textures 21 and 22 over buffer 10, each over its plane of [`PLANES`], as a decode's
            // luma (`R8Unorm`) and chroma (`RG8Unorm`) textures.
            for (obj_id, plane) in [(21, 0u32), (22, 1)] {
                let laid = PLANES[plane as usize];
                let texel = u64::from(plane + 1);
                let info = PixelFormatInfo {
                    block_bytes: texel,
                    block_width: 1,
                    block_height: 1,
                    block_depth: 1,
                    ..PixelFormatInfo::default()
                };
                r.p.script().clear();
                (r.p.script()).always("MTLPixelFormatGetInfoForDevice()", Step::value(info));
                let size = ((laid.row_bytes / texel) as u32, laid.rows as u32);
                let bytes = surface_texture_as(obj_id, 10, [10, 30][plane as usize], size, (1, 0));
                let mut m = RgfxTextureFromIOSurface::read_from_bytes(&bytes).unwrap();
                m.offset = laid.offset;
                m.bytes_per_row = laid.bytes_per_row;
                m.plane = plane;
                let mut message = m.as_bytes().to_vec();
                if whole {
                    let chroma = (PLANES[1].offset, PLANES[1].bytes_per_row);
                    message = with_facts(message, (64, 48), chroma);
                }
                assert_eq!(r.dec.decode(&r.device, &message).unwrap(), Ok(()));
            }
            drop(drawn_cache(&r, &draw));
            r.p.world().complete_all(CompleteOn::Caller);
            if let Some(buffer) = r.dec.caches().buffer(BLOCK)
                && let Model::Buffer(m) = &mut buffer.state().model
            {
                m.deferred = Some(false);
            }
            let mark = r.p.call_log().mark();
            let (luma, chroma) = r.dec.video_planes(0, 21, 22, true).unwrap();
            assert_eq!(
                (luma.drawn.is_some(), chroma.drawn.is_some()),
                (whole, whole),
                "whole {whole}: the surface's planes"
            );
            drop((luma, chroma));
            let calls = r.p.call_log().since(mark);
            let made = calls.iter().filter(|c| c.sel == MAKE_MEMORY).count();
            assert_eq!(
                made,
                usize::from(!whole),
                "whole {whole}: the buffer's memory"
            );
            let memory = r
                .dec
                .caches()
                .buffer(BLOCK)
                .is_some_and(|b| b.memory_made());
            assert_eq!(memory, !whole, "whole {whole}: made");
        }
    }

    /// Where such a decode answers nothing at all, its command buffer's finish clears the
    /// textures to the zeros they owe and says them written to the surface's memory, before the
    /// commit; where it answers no picture, the cache's first fill is made, which fills the plane
    /// shapes from the buffer, and nothing writes the textures: either way the textures owe
    /// nothing after the finish
    #[test]
    #[ignore = "needs Direct3D 11 on the default adapter: run on the Windows host"]
    fn a_drawn_cache_no_picture_lands_in_owes_nothing_after_the_finish() {
        let hold = crate::graphics::video_host::STALL_HOLD;
        let draw =
            Arc::new(PlaneDraw::new(None, StdRuntime::shared(), hold).expect("the plane draws"));
        for answer in [None, Some(false)] {
            let r = cached();
            let (drawn, owed, memory) = drawn_cache(&r, &draw);
            let queue = r.device.new_command_queue().unwrap();
            let cb = queue.command_buffer().unwrap();
            let caches = &r.dec.surface_caches;
            let (_, uses) = (caches.before(&r.device, &cb, &decodes(owed), &decoding())).unwrap();
            assert!(drawn.owes_zeros(), "{answer:?}: owed at the begin");
            drop(caches.drawn_targets(BLOCK).expect("the decode's targets"));
            if let Some(picture) = answer {
                caches.decoded(Some(&r.device), BLOCK, picture).unwrap();
            }
            let told = std::cell::Cell::new(None);
            let commit = || {
                told.set(Some(memory.times()));
                cb.commit()
            };
            (caches.finish(&r.device, 7, &cb, uses.unwrap(), commit)).unwrap();
            assert!(!drawn.owes_zeros(), "{answer:?}: owed after the finish");
            let cleared = usize::from(answer.is_none());
            assert_eq!(
                told.get(),
                Some(cleared),
                "{answer:?}: the planes said written before the commit"
            );
            let filled = r.dec.caches().counts().shapes.fills;
            let expected = if answer.is_some() { 2 } else { 0 };
            assert_eq!(filled, expected, "{answer:?}: the plane shapes filled");
        }
    }
}
