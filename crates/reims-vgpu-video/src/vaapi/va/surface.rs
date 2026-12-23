//! Decode surfaces: a pool of surfaces of one format and size, lent out
//! one at a time, and their readback into caller-provided planes. 8-bit
//! 4:2:0 is NV12, 10-bit 4:2:0 is P010 and 12-bit P012, each of two planes
//! read back as they are; the range extensions' 4:2:2 and 4:4:4 are packed
//! in one plane (YUY2, Y210, Y212; XYUV, Y410, Y412), whose frames are split
//! into two planes as they are read back
//! ([`SurfaceReadBack::copy_packed_to`]).
//!
//! A pool makes a surface only when one is asked of it and none is free
//! ([`SurfacePool::get`]), so it holds no more surfaces than were lent at
//! once: a decoder's pool starts with none (`Context::new_decoder`), and one
//! whose every picture is decoded into a target over the caller's memory
//! ([`SurfacePool::lend_target`]) makes none.
//!
//! A frame's wait for its decode, and the staged copy back's run after it,
//! end at one deadline (`super::wait`). Past it the pool is stalled: that
//! frame fails, each later frame of the pool, and each surface asked of it,
//! fails at once, and the pool, with its surfaces, its staged copy back's
//! memory and the decoder's context once the decoder lets it go
//! ([`end_context`]), is kept until the GPU is done with every one of its
//! surfaces. Once it is, the decoder makes another context and pool at the
//! stream's next picture that may start afresh
//! ([`SurfacePool::late_work_done`]).
//!
//! On Windows a pool's surfaces are Direct3D 12 textures of ours that the
//! driver takes as their resources (`shared_surfaces`, `super::d3d12`), so
//! that the plane draws can read what decodes into them; where the adapter's
//! device makes no such texture or the driver takes none, they are the
//! driver's own, as on Linux.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use crate::core::backend::Chroma;
use crate::core::runtime::MonoTime;
use crate::core::sync::{Mutex, MutexGuard};

use super::caps::{Config, Context, Entrypoint, Profile};
#[cfg(windows)]
use super::d3d12::{CopyError, SharedTexture};
use super::display::{Display, Error, Teardown, check};
use super::export::{self, SurfaceExport};
use super::ffi;
use super::image::{self, Image};
use super::readback::{self, Mappings, ReadbackTimes, ReadbackWay, Staging, copy_rect, copy_row};
use super::target::{Target, TargetFormat, TargetShape};
use super::vpp_ffi as vpp;
use super::wait::{self, Unfinished, Work};
use crate::video_delay::{self, Delay, Point};

#[cfg(test)]
mod lazy;
#[cfg(test)]
#[cfg(windows)]
mod shared;
#[cfg(test)]
mod stall;

/// The most surfaces a pool makes. A DPB holds 16 frames at most (A.3.1),
/// so the rest are the current picture and frames the caller holds; past
/// this many, a caller that never drops its frames gets an error rather
/// than exhausting video memory.
const MAX_SURFACES: usize = 48;

/// What a pool's surfaces hold: 4:2:0 in two planes, luma then
/// interleaved Cb/Cr, or 4:2:2 or 4:4:4 packed in one (va_fourcc.h's layouts).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum SurfaceFormat {
    /// 8-bit samples (`VA_FOURCC_NV12`).
    Nv12,
    /// 10-bit samples in the top bits of little-endian 16-bit words
    /// (`VA_FOURCC_P010`).
    P010,
    /// 12-bit samples in the top bits of little-endian 16-bit words, as P010
    /// (`VA_FOURCC_P012`). HEVC Main 12's.
    P012,
    /// 8-bit 4:2:2 in one plane, four bytes for two pixels: Y0, Cb, Y1, Cr,
    /// in that order in memory (`VA_FOURCC_YUY2`). HEVC Main 4:2:2 10's at 8
    /// bits.
    Yuy2,
    /// 10-bit 4:2:2 as YUY2, each sample in the top bits of a little-endian
    /// 16-bit word (`VA_FOURCC_Y210`). HEVC Main 4:2:2 10's.
    Y210,
    /// 12-bit 4:2:2 as Y210 (`VA_FOURCC_Y212`). HEVC Main 4:2:2 12's.
    Y212,
    /// 8-bit 4:4:4 in one plane, four bytes a pixel: Cr, Cb, Y and one
    /// unused, in that order in memory (`VA_FOURCC_XYUV`, ffmpeg's `VUYX`).
    /// HEVC Main 4:4:4's.
    Xyuv,
    /// 10-bit 4:4:4 in one plane, a little-endian 32-bit word a pixel: Cb in
    /// its bits 0 to 9, Y in 10 to 19, Cr in 20 to 29, and 2 of alpha
    /// (`VA_FOURCC_Y410`). HEVC Main 4:4:4 10's.
    Y410,
    /// 12-bit 4:4:4 in one plane, four little-endian 16-bit words a pixel,
    /// each sample in their top bits: Cb, Y, Cr and alpha, in that order in
    /// memory (`VA_FOURCC_Y412`). HEVC Main 4:4:4 12's.
    Y412,
}

impl SurfaceFormat {
    /// The render-target format a config and its surfaces are made with.
    pub(crate) fn rt_format(self) -> core::ffi::c_uint {
        match self {
            Self::Nv12 => ffi::VA_RT_FORMAT_YUV420,
            Self::P010 => ffi::VA_RT_FORMAT_YUV420_10,
            Self::P012 => ffi::VA_RT_FORMAT_YUV420_12,
            Self::Yuy2 => ffi::VA_RT_FORMAT_YUV422,
            Self::Y210 => ffi::VA_RT_FORMAT_YUV422_10,
            Self::Y212 => ffi::VA_RT_FORMAT_YUV422_12,
            Self::Xyuv => ffi::VA_RT_FORMAT_YUV444,
            Self::Y410 => ffi::VA_RT_FORMAT_YUV444_10,
            Self::Y412 => ffi::VA_RT_FORMAT_YUV444_12,
        }
    }

    pub(crate) fn fourcc(self) -> u32 {
        match self {
            Self::Nv12 => ffi::VA_FOURCC_NV12,
            Self::P010 => ffi::VA_FOURCC_P010,
            Self::P012 => ffi::VA_FOURCC_P012,
            Self::Yuy2 => ffi::VA_FOURCC_YUY2,
            Self::Y210 => ffi::VA_FOURCC_Y210,
            Self::Y212 => ffi::VA_FOURCC_Y212,
            Self::Xyuv => ffi::VA_FOURCC_XYUV,
            Self::Y410 => ffi::VA_FOURCC_Y410,
            Self::Y412 => ffi::VA_FOURCC_Y412,
        }
    }

    /// Bits a pixel takes, over its planes.
    pub(crate) fn bits_per_pixel(self) -> u32 {
        match self {
            Self::Nv12 => 12,
            Self::P010 | Self::P012 => 24,
            Self::Yuy2 => 16,
            Self::Y210 | Self::Y212 | Self::Xyuv | Self::Y410 => 32,
            Self::Y412 => 64,
        }
    }

    /// The bytes one sample takes as it is read back into two planes: one at 8 bits, two
    /// deeper.
    pub(crate) fn bytes_per_sample(self) -> usize {
        if self.bit_depth() == 8 { 1 } else { 2 }
    }

    /// The bytes a pixel takes in its first plane: a luma sample, or a packed pixel's.
    pub(crate) fn first_plane_bytes_per_pixel(self) -> usize {
        match self {
            Self::Nv12 => 1,
            Self::P010 | Self::P012 | Self::Yuy2 => 2,
            Self::Y210 | Self::Y212 | Self::Xyuv | Self::Y410 => 4,
            Self::Y412 => 8,
        }
    }

    /// Its planes: luma and chroma, or one of packed pixels.
    pub(crate) fn planes(self) -> u32 {
        match self {
            Self::Nv12 | Self::P010 | Self::P012 => 2,
            Self::Yuy2 | Self::Y210 | Self::Y212 | Self::Xyuv | Self::Y410 | Self::Y412 => 1,
        }
    }

    /// How its chroma is sampled.
    pub(crate) fn chroma(self) -> Chroma {
        match self {
            Self::Nv12 | Self::P010 | Self::P012 => Chroma::Yuv420,
            Self::Yuy2 | Self::Y210 | Self::Y212 => Chroma::Yuv422,
            Self::Xyuv | Self::Y410 | Self::Y412 => Chroma::Yuv444,
        }
    }

    /// The bits a sample holds.
    pub(crate) fn bit_depth(self) -> u8 {
        match self {
            Self::Nv12 | Self::Yuy2 | Self::Xyuv => 8,
            Self::P010 | Self::Y210 | Self::Y410 => 10,
            Self::P012 | Self::Y212 | Self::Y412 => 12,
        }
    }

    /// The FOURCC's name.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Nv12 => "NV12",
            Self::P010 => "P010",
            Self::P012 => "P012",
            Self::Yuy2 => "YUY2",
            Self::Y210 => "Y210",
            Self::Y212 => "Y212",
            Self::Xyuv => "XYUV",
            Self::Y410 => "Y410",
            Self::Y412 => "Y412",
        }
    }
}

/// A pool of surfaces of one format and coded size. On Windows a decoder's context holds its
/// pool too, and is kept with it once let go, for a decoder of its shape
/// (`Context::new_decoder`).
#[cfg_attr(windows, derive(Clone))]
pub(crate) struct SurfacePool {
    inner: Arc<PoolInner>,
}

struct PoolInner {
    display: Display,
    format: SurfaceFormat,
    /// The bits of the samples its surfaces hold: `format`'s depth, or fewer where a stream of
    /// fewer bits decodes into surfaces of a wider format ([`SurfacePool::new_of_depth`]).
    bits: u8,
    width: u32,
    height: u32,
    state: Mutex<PoolState>,
    readback: Mutex<Readback>,
    times: Mutex<ReadbackTimes>,
    /// The image [`Surface::copy_to`] copies through, made on first use:
    /// `None` until then, `Some(None)` where the driver makes none.
    #[cfg(unix)]
    copy_image: Mutex<Option<Option<Image>>>,
    /// The video-processing context [`Surface::copy_to`] copies a target through, made on first
    /// use: `None` until then, `Some(None)` where the driver makes none.
    processing: Mutex<Option<Option<Context>>>,
    /// The work the GPU did not finish by its deadline, once it has not
    /// (module docs).
    stalled: OnceLock<String>,
    /// Set once the GPU was found done with the stalled pool's work.
    late_work_done: AtomicBool,
    /// Each surface's export as dma-bufs, made at its first frame asked
    /// so ([`Surface::export`]) and kept while the pool lives.
    exports: Mutex<Vec<(ffi::VASurfaceID, Arc<SurfaceExport>)>>,
    /// On Windows, the shared texture each surface is, where the pool made
    /// it of one ([`shared_surfaces`]), kept while the pool lives and let
    /// go behind its surfaces' destruction.
    #[cfg(windows)]
    textures: Mutex<Vec<(ffi::VASurfaceID, Arc<SharedTexture>)>>,
}

#[derive(Debug, Default)]
struct PoolState {
    /// Every surface the pool made, lent or not.
    all: Vec<ffi::VASurfaceID>,
    free: Vec<ffi::VASurfaceID>,
}

impl PoolState {
    /// A surface to lend: the one freed last, where one is free; else one `make` makes, given
    /// how many the pool made before it, where that is fewer than [`MAX_SURFACES`]; else
    /// [`Error::OutOfSurfaces`]. A surface made is the pool's from then on; a make that fails
    /// leaves the pool as it was.
    fn take_or_make(
        &mut self,
        make: impl FnOnce(usize) -> Result<ffi::VASurfaceID, Error>,
    ) -> Result<ffi::VASurfaceID, Error> {
        if let Some(id) = self.free.pop() {
            return Ok(id);
        }
        if self.all.len() >= MAX_SURFACES {
            return Err(Error::OutOfSurfaces);
        }
        let id = make(self.all.len())?;
        self.all.push(id);
        Ok(id)
    }
}

/// How frames are read back (`super::readback`): staged through host
/// memory, through an image of the pool's format and size that
/// `vaGetImage` fills, or by `vaDeriveImage` where the driver cannot; each
/// made on first use.
enum Readback {
    Unknown,
    Staged(Staging),
    GetImage(Image),
    Derive,
    Mapped(Mappings),
}

impl Drop for PoolInner {
    fn drop(&mut self) {
        // The processing context goes before the surfaces it wrote into.
        drop(self.processing.get_mut().take());
        let mut all = std::mem::take(&mut self.state.get_mut().all);
        // The textures the surfaces are go after them.
        #[cfg(windows)]
        let textures = std::mem::take(self.textures.get_mut());
        if !all.is_empty() {
            let count = i32::try_from(all.len()).unwrap_or(0);
            // SAFETY: every surface was made by vaCreateSurfaces on this
            // display, and none is lent, since each lent Surface holds the
            // pool; destroyed once, here, behind every call on them.
            self.display
                .release_teardown(Teardown::Surfaces, move |raw| unsafe {
                    ffi::vaDestroySurfaces(raw, all.as_mut_ptr(), count);
                    #[cfg(windows)]
                    drop(textures);
                });
        }
    }
}

impl SurfacePool {
    /// A pool of surfaces of `format`, `width` by `height`, with `count` of them made now: none
    /// for a pool that makes each as it is asked for one ([`Self::get`]).
    pub(crate) fn new(
        display: &Display,
        format: SurfaceFormat,
        width: u32,
        height: u32,
        count: usize,
    ) -> Result<Self, Error> {
        Self::new_of_depth(display, format, format.bit_depth(), width, height, count)
    }

    /// [`Self::new`], its surfaces holding samples of `bits`, at most `format`'s depth, each at
    /// the top of the format's: HEVC Main 12's P012 surfaces holding a stream of 8 or 10 bits,
    /// where the driver's decoder makes those streams' render targets in P012 alone.
    pub(crate) fn new_of_depth(
        display: &Display,
        format: SurfaceFormat,
        bits: u8,
        width: u32,
        height: u32,
        count: usize,
    ) -> Result<Self, Error> {
        let inner = Arc::new(PoolInner {
            display: display.clone_ref(),
            format,
            bits: bits.min(format.bit_depth()),
            width,
            height,
            state: Mutex::new(PoolState::default()),
            readback: Mutex::new(Readback::Unknown),
            times: Mutex::new(ReadbackTimes::default()),
            #[cfg(unix)]
            copy_image: Mutex::new(None),
            processing: Mutex::new(None),
            stalled: OnceLock::new(),
            late_work_done: AtomicBool::new(false),
            exports: Mutex::new(Vec::new()),
            #[cfg(windows)]
            textures: Mutex::new(Vec::new()),
        });
        if count > 0 {
            #[cfg(unix)]
            let made = create_surfaces(display, format, width, height, count)?;
            #[cfg(windows)]
            let made = shared_surfaces(&inner, count)?;
            let mut state = inner.state.lock();
            state.all.extend(&made);
            state.free.extend(made.iter().rev());
        }
        Ok(Self { inner })
    }

    /// Every surface made so far, for a context's render targets.
    pub(crate) fn ids(&self) -> Vec<ffi::VASurfaceID> {
        self.inner.state.lock().all.clone()
    }

    /// How many surfaces the pool made, lent or not.
    #[cfg(test)]
    pub(crate) fn made(&self) -> usize {
        self.inner.state.lock().all.len()
    }

    /// A free surface, making one more when none is free (`PoolState::take_or_make`); none from
    /// a stalled pool.
    pub(crate) fn get(&self) -> Result<Surface, Error> {
        self.inner.stalled()?;
        let inner = &self.inner;
        let id = inner.state.lock().take_or_make(|made_before| {
            #[cfg(unix)]
            let _ = made_before;
            #[cfg(unix)]
            let made = create_surfaces(&inner.display, inner.format, inner.width, inner.height, 1)?;
            // On Windows, of the kind the pool's first surface is: shared where it could be made
            // so, else the driver's own (`shared_surfaces`).
            #[cfg(windows)]
            let made = if made_before == 0 || !inner.textures.lock().is_empty() {
                shared_surfaces(inner, 1)?
            } else {
                create_surfaces(&inner.display, inner.format, inner.width, inner.height, 1)?
            };
            Ok(made[0])
        })?;
        Ok(Surface {
            id,
            pool: self.inner.clone(),
            target: None,
        })
    }

    /// `target` lent as a surface of the pool, a decode's picture: `None` where it is not of the
    /// pool's display, format and size, or the pool is stalled.
    pub(crate) fn lend_target(&self, target: Target) -> Option<Surface> {
        let inner = &self.inner;
        let shape = target.shape();
        let fits = target.is_on(&inner.display)
            && TargetFormat::of(inner.format) == Some(shape.format)
            && shape.coded == (inner.width, inner.height)
            && inner.stalled().is_ok();
        fits.then(|| Surface {
            id: target.id(),
            pool: Arc::clone(inner),
            target: Some(target),
        })
    }

    /// The format and coded size of its surfaces, which a decode's target is asked for; `None`
    /// for a format no target is of.
    pub(crate) fn shape(&self) -> Option<TargetShape> {
        Some(TargetShape {
            format: TargetFormat::of(self.inner.format)?,
            coded: (self.inner.width, self.inner.height),
        })
    }

    /// Whether the pool stalled and the GPU was since found done with what it held: no picture
    /// comes from it again, but its decoder may make another.
    pub(crate) fn late_work_done(&self) -> bool {
        self.inner.late_work_done.load(Ordering::Acquire)
    }

    /// Whether the pool is stalled (module docs).
    #[cfg(windows)]
    pub(crate) fn is_stalled(&self) -> bool {
        self.inner.stalled.get().is_some()
    }

    /// Readies the pool to be kept with its decoder's context for a decoder of its shape
    /// (`Context`'s drop): `false`, with nothing done, where it is stalled, which no decoder is
    /// to decode into again; else `true`, its video-processing context let go first, which as a
    /// context living on the display would keep what is kept there from ever being destroyed
    /// (`Display::release_teardown`).
    #[cfg(windows)]
    pub(crate) fn ready_to_keep(&self) -> bool {
        if self.is_stalled() {
            return false;
        }
        let processing = self.inner.processing.lock().take();
        drop(processing);
        true
    }
}

/// Destroys `context`, which the surfaces of `pools` are decoded on, as its
/// decoder lets it go: now, or where one of the pools is stalled, once the
/// GPU is done with each of their surfaces (module docs).
pub(crate) fn end_context<'a>(
    context: Option<Context>,
    pools: impl IntoIterator<Item = &'a SurfacePool>,
) {
    let Some(context) = context else {
        return;
    };
    let pools: Vec<Arc<PoolInner>> = pools.into_iter().map(|p| Arc::clone(&p.inner)).collect();
    let Some(stalled) = pools.iter().find(|pool| pool.stalled.get().is_some()) else {
        return drop(context);
    };
    let display = stalled.display.clone_ref();
    let kept = Kept {
        _context: Some(context),
        pools,
        delay: Delay::none(),
    };
    wait::keep_work(&display, "a stalled decoder's context", Box::new(kept));
}

/// What makes a surface the probe's way, for tests: one surface of a format and size.
#[cfg(test)]
pub(crate) type MakeSurface =
    Box<dyn FnMut(&Display, SurfaceFormat, u32, u32) -> Result<ffi::VASurfaceID, Error>>;

#[cfg(test)]
thread_local! {
    /// What makes each surface a pool makes on this thread, for tests: where set, a surface over
    /// memory of the test's own (`super::target_probe`), in place of one the driver allocates.
    pub(crate) static MAKE_SURFACE: std::cell::RefCell<Option<MakeSurface>> =
        const { std::cell::RefCell::new(None) };

    /// The surfaces a decoder's pool made on this thread makes with its context, which are the
    /// context's render targets, for tests that compare such a pool with one that makes each
    /// surface as a picture needs one: none where unset, as for every decoder's pool
    /// ([`made_with_context`]).
    pub(crate) static UP_FRONT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The surfaces a decoder's pool makes with its context (`Context::new_decoder`): none, each
/// made as a picture needs one ([`SurfacePool::get`]); in tests, as many as `UP_FRONT` says.
pub(crate) fn made_with_context() -> usize {
    #[cfg(test)]
    {
        UP_FRONT.with(std::cell::Cell::get)
    }
    #[cfg(not(test))]
    {
        0
    }
}

fn create_surfaces(
    display: &Display,
    surface_format: SurfaceFormat,
    width: u32,
    height: u32,
    count: usize,
) -> Result<Vec<ffi::VASurfaceID>, Error> {
    #[cfg(test)]
    {
        let made = MAKE_SURFACE.with(|make| {
            (make.borrow_mut().as_mut()).map(|make| {
                (0..count)
                    .map(|_| make(display, surface_format, width, height))
                    .collect::<Result<Vec<_>, Error>>()
            })
        });
        if let Some(made) = made {
            return made;
        }
    }
    let mut ids = vec![ffi::VA_INVALID_SURFACE; count];
    let mut format = ffi::VASurfaceAttrib::zeroed();
    format.type_ = ffi::VASurfaceAttribPixelFormat;
    format.flags = ffi::VA_SURFACE_ATTRIB_SETTABLE;
    format.value.type_ = ffi::VAGenericValueTypeInteger;
    format.value.value.i = i32::from_ne_bytes(surface_format.fourcc().to_ne_bytes());
    let count = u32::try_from(count).unwrap_or(0);
    check(
        "vaCreateSurfaces",
        // SAFETY: `ids` holds `count` entries, and the one attribute is
        // valid.
        display.call(|raw| unsafe {
            ffi::vaCreateSurfaces(
                raw,
                surface_format.rt_format(),
                width,
                height,
                ids.as_mut_ptr(),
                count,
                &mut format,
                1,
            )
        })?,
    )?;
    Ok(ids)
}

/// `count` surfaces of `pool`'s format and size, on Windows: each a texture
/// of the display's Direct3D 12 device that the driver takes as its resource
/// (`super::d3d12`), so that the plane draws can read what decodes into it;
/// or, where the device makes no such texture or the driver takes none,
/// surfaces of the driver's own, as on Linux, with why at info once a process
/// (`kind`).
#[cfg(windows)]
fn shared_surfaces(pool: &PoolInner, count: usize) -> Result<Vec<ffi::VASurfaceID>, Error> {
    let display = &pool.display;
    let (format, width, height) = (pool.format, pool.width, pool.height);
    let own = |why: String| {
        log::info!(
            kind:% = why;
            "{} {width}x{height} surfaces are the driver's own, not shared: {why}",
            format.name()
        );
        create_surfaces(display, format, width, height, count)
    };
    let device = match display.d3d12() {
        Ok(device) => device,
        Err(why) => return own(format!("no Direct3D 12 device: {why}")),
    };
    let mut made = Vec::with_capacity(count);
    for _ in 0..count {
        let imported = device
            .shared_texture(format, width, height)
            .map_err(Error::Unsupported)
            .and_then(|texture| {
                Ok((
                    import_texture(display, format, width, height, &texture)?,
                    texture,
                ))
            });
        match imported {
            Ok((id, texture)) => {
                made.push(id);
                pool.textures.lock().push((id, Arc::new(texture)));
            }
            Err(error @ Error::Stalled(_)) => return Err(error),
            Err(why) if made.is_empty() => return own(format!("a shared texture: {why}")),
            Err(why) => return Err(why),
        }
    }
    Ok(made)
}

/// Whether the driver takes a Direct3D 12 resource as the surface of an
/// H.264 or HEVC decode (`VA_SURFACE_ATTRIB_MEM_TYPE_D3D12_RESOURCE` among
/// the memory types of H.264 High's or HEVC Main's decode surfaces), the one
/// way a pool hands it a texture ([`import_texture`]): `Err` where a decode's
/// surfaces list memory types without it, so that the display, and with it
/// the hardware's decodes, are refused. A driver that decodes neither is
/// refused by its caps, not here.
#[cfg(windows)]
pub(super) fn takes_resources(display: &Display) -> Result<(), Error> {
    let mut without = None;
    for profile in [Profile::H264_HIGH, Profile::HEVC_MAIN] {
        let Ok(surfaces) = display.surface_capabilities(profile, Entrypoint::VLD) else {
            continue;
        };
        let types = surfaces.memory_types.unwrap_or(0);
        if types & ffi::VA_SURFACE_ATTRIB_MEM_TYPE_D3D12_RESOURCE != 0 {
            return Ok(());
        }
        without = Some(types);
    }
    match without {
        Some(types) => Err(Error::Unsupported(format!(
            "a Direct3D 12 resource as a decode's surface: its memory types are {types:#010x}, \
             without VA_SURFACE_ATTRIB_MEM_TYPE_D3D12_RESOURCE"
        ))),
        None => Ok(()),
    }
}

/// A surface of `format`, `width` by `height`, that the driver makes over
/// `texture`'s resource (`VA_SURFACE_ATTRIB_MEM_TYPE_D3D12_RESOURCE`), never
/// by an NT handle, whose import adds a charge to the process's GPU memory
/// counters that never comes down (`super::d3d12`).
#[cfg(windows)]
fn import_texture(
    display: &Display,
    format: SurfaceFormat,
    width: u32,
    height: u32,
    texture: &SharedTexture,
) -> Result<ffi::VASurfaceID, Error> {
    let mut resources = [texture.raw_resource()];
    let mut attributes = [ffi::VASurfaceAttrib::zeroed(); 3];
    attributes[0].type_ = ffi::VASurfaceAttribPixelFormat;
    attributes[0].value.type_ = ffi::VAGenericValueTypeInteger;
    attributes[0].value.value.i = i32::from_ne_bytes(format.fourcc().to_ne_bytes());
    attributes[1].type_ = ffi::VASurfaceAttribMemoryType;
    attributes[1].value.type_ = ffi::VAGenericValueTypeInteger;
    attributes[1].value.value.i =
        i32::from_ne_bytes(ffi::VA_SURFACE_ATTRIB_MEM_TYPE_D3D12_RESOURCE.to_ne_bytes());
    attributes[2].type_ = ffi::VASurfaceAttribExternalBufferDescriptor;
    attributes[2].value.type_ = ffi::VAGenericValueTypePointer;
    attributes[2].value.value.p = resources.as_mut_ptr().cast();
    for attribute in &mut attributes {
        attribute.flags = ffi::VA_SURFACE_ATTRIB_SETTABLE;
    }
    let mut id = ffi::VA_INVALID_SURFACE;
    check(
        "vaCreateSurfaces",
        // SAFETY: `id` holds one entry; the attributes are valid, the
        // descriptor points at one resource of the adapter's Direct3D 12
        // device, the driver's own (`super::d3d12`), which the texture keeps
        // and the surface takes a reference of.
        display.call(|raw| unsafe {
            ffi::vaCreateSurfaces(
                raw,
                format.rt_format(),
                width,
                height,
                &mut id,
                1,
                attributes.as_mut_ptr(),
                3,
            )
        })?,
    )?;
    Ok(id)
}

/// A surface on loan from its pool, back in the pool when dropped; or a target over the caller's
/// memory a decode was handed ([`SurfacePool::lend_target`]), which it holds, as the pool's
/// surfaces are held, in the pool's name.
pub(crate) struct Surface {
    id: ffi::VASurfaceID,
    pool: Arc<PoolInner>,
    /// The target the surface is, where it is one.
    target: Option<Target>,
}

impl Drop for Surface {
    fn drop(&mut self) {
        match self.target.take() {
            None => self.pool.state.lock().free.push(self.id),
            // A target of a stalled pool is kept, with its memory, until the GPU is done with it.
            Some(target) if self.pool.stalled.get().is_some() => wait::keep(
                &self.pool.display,
                "a stalled decoder's target",
                vec![Work::Surface(self.id)],
                target,
            ),
            Some(_) => {}
        }
    }
}

/// A rectangle of a surface, in luma samples.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Rect {
    pub(crate) x: u32,
    pub(crate) y: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
}

/// A surface read back where the CPU reaches it ([`Surface::read_back`]),
/// kept there until dropped: the pool's way back, locked so that no other
/// frame's read back reuses its staging surface, image or mapping, and the
/// bytes it left the frame in.
pub(crate) struct SurfaceReadBack<'a> {
    surface: &'a Surface,
    _readback: MutexGuard<'a, Readback>,
    read: Read,
    wait: Duration,
    transfer: Duration,
}

/// Where a read back left a frame: `len` bytes from `bytes`, its planes
/// at their offsets and pitches, read no further than `bounds`, each row
/// with `copy`; and what undoes the read back once it is copied.
struct Read {
    bytes: *const u8,
    len: usize,
    planes: [(usize, usize); 2],
    bounds: (u32, u32),
    copy: fn(&mut [u8], &[u8]),
    release: Release,
}

/// What a read back leaves to undo as it drops.
enum Release {
    Nothing,
    /// The pool's image, its buffer mapped.
    Unmap(ffi::VABufferID),
    /// A derived image, its buffer mapped, to unmap; it is destroyed as
    /// it drops.
    Derived(Image),
    /// A read of a decode surface's own dma-buf, to end.
    #[cfg(unix)]
    EndRead(std::os::fd::RawFd),
}

/// Why a read back goes another way, from now on, or fails.
enum Fallback {
    /// The staged copy back failed: images from now on.
    Staged(Error),
    /// The driver reads no surface into an image: derived images.
    Derive,
    /// The staged copy back's run did not finish by its deadline: what, in
    /// words. The pool is stalled.
    Stalled(String),
}

impl SurfaceReadBack<'_> {
    /// Copies `rect` of the surface into planes of its format: `y` with
    /// `y_stride` bytes a row, and the interleaved chroma `uv` with
    /// `uv_stride`. The rectangle's position must be even. An odd width or
    /// height takes the chroma sample its last column or row shares, as
    /// CoreVideo's planes and ffmpeg's frames have it: `uv` holds
    /// `(width + 1) / 2` sample pairs a row, `(height + 1) / 2` rows. The
    /// CPU's copy alone.
    pub(crate) fn copy_planes_to(
        &self,
        rect: Rect,
        y: &mut [u8],
        y_stride: usize,
        uv: &mut [u8],
        uv_stride: usize,
    ) -> Result<(), Error> {
        let pool = &self.surface.pool;
        if pool.format.planes() != 2 {
            return Err(Error::Unsupported(format!(
                "copying {} pixels as they are into two planes",
                pool.format.name()
            )));
        }
        let [(luma_bytes, luma_rows), (chroma_bytes, chroma_rows)] =
            readback::plane_extents(pool.format, rect);
        self.check_planes(
            rect,
            (y.len(), y_stride, luma_rows, luma_bytes),
            (uv.len(), uv_stride, chroma_rows, chroma_bytes),
        )?;
        let started = pool.display.runtime().now();
        let destinations = [(y, y_stride), (uv, uv_stride)];
        copy_rect(
            self.bytes(),
            self.read.planes,
            pool.format,
            rect,
            destinations,
            self.read.copy,
        )?;
        self.count_copy(started);
        Ok(())
    }

    /// Copies `rect` of a packed surface into two planes, as CoreVideo's two-plane formats of
    /// its chroma format and depth lay them out (`readback::split_packed`): `y` with `y_stride`
    /// bytes a row, and `cbcr`, each pair's Cb then Cr, with `cbcr_stride`; `rect.height` rows
    /// each. The CPU's copy alone: each row is read whole with the way back's row copy, then
    /// split.
    pub(crate) fn copy_packed_to(
        &self,
        rect: Rect,
        (y, y_stride): (&mut [u8], usize),
        (cbcr, cbcr_stride): (&mut [u8], usize),
    ) -> Result<(), Error> {
        let pool = &self.surface.pool;
        if pool.format.planes() != 1 {
            return Err(Error::Unsupported(format!(
                "reading a {} frame back as packed pixels",
                pool.format.name()
            )));
        }
        let (width, rows) = (to_usize(rect.width), to_usize(rect.height));
        let sample = pool.format.bytes_per_sample();
        let pairs = readback::packed_pairs(pool.format, width);
        self.check_planes(
            rect,
            (y.len(), y_stride, rows, width.saturating_mul(sample)),
            (
                cbcr.len(),
                cbcr_stride,
                rows,
                pairs.saturating_mul(2 * sample),
            ),
        )?;
        let started = pool.display.runtime().now();
        readback::split_packed(
            self.bytes(),
            pool.format,
            self.read.planes[0],
            rect,
            [(y, y_stride), (cbcr, cbcr_stride)],
            self.read.copy,
        )?;
        self.count_copy(started);
        Ok(())
    }

    /// `Err` where a destination plane, given as its length, its stride, and the rows and the
    /// bytes a row of `rect` it is to hold, holds less, or where `rect` lies past what was read
    /// back.
    fn check_planes(
        &self,
        rect: Rect,
        luma: (usize, usize, usize, usize),
        chroma: (usize, usize, usize, usize),
    ) -> Result<(), Error> {
        // Whether a plane of `len` bytes holds `rows` rows of `bytes`,
        // `stride` apart.
        let holds = |(len, stride, rows, bytes): (usize, usize, usize, usize)| {
            stride >= bytes
                && stride
                    .checked_mul(rows.saturating_sub(1))
                    .and_then(|start| start.checked_add(bytes))
                    .is_some_and(|end| end <= len)
        };
        if !holds(luma) {
            return Err(Error::PlaneTooSmall("luma"));
        }
        if !holds(chroma) {
            return Err(Error::PlaneTooSmall("chroma"));
        }
        let bounds = self.read.bounds;
        let within = |at: u32, length: u32, bound: u32| {
            at.checked_add(length).is_some_and(|end| end <= bound)
        };
        if !within(rect.x, rect.width, bounds.0) || !within(rect.y, rect.height, bounds.1) {
            return Err(Error::Unsupported("a crop larger than its surface".into()));
        }
        Ok(())
    }

    /// The read back's bytes.
    fn bytes(&self) -> &[u8] {
        // SAFETY: the read back's `len` bytes, readable until it drops:
        // the staging surface's memory, held by the pool's way back, which
        // this keeps locked, or a mapping undone only as it drops.
        unsafe { core::slice::from_raw_parts(self.read.bytes, self.read.len) }
    }

    /// Counts a copy out of the read back, begun at `started`, in the pool's times.
    fn count_copy(&self, started: MonoTime) {
        let pool = &self.surface.pool;
        pool.times.lock().add(
            self.wait,
            self.transfer,
            pool.display.runtime().elapsed_since(started),
        );
    }
}

impl Drop for SurfaceReadBack<'_> {
    fn drop(&mut self) {
        let display = &self.surface.pool.display;
        match &self.read.release {
            Release::Nothing => {}
            // Mapped by the read back, unmapped once.
            Release::Unmap(buffer) => image::unmap_buffer(display, *buffer),
            // Mapped by the read back, unmapped once, before the image is
            // destroyed as the field drops after this.
            Release::Derived(image) => image::unmap_buffer(display, image.raw().buf),
            #[cfg(unix)]
            Release::EndRead(fd) => readback::end_read(*fd),
        }
    }
}

impl Surface {
    pub(crate) fn id(&self) -> ffi::VASurfaceID {
        self.id
    }

    /// The target over the caller's memory the surface is, where it is one.
    pub(crate) fn target(&self) -> Option<&Target> {
        self.target.as_ref()
    }

    /// What the surface holds.
    pub(crate) fn format(&self) -> SurfaceFormat {
        self.pool.format
    }

    /// The bits of the samples it holds, at the top of its format's: its format's depth, or
    /// fewer for a pool of a stream of fewer bits ([`SurfacePool::new_of_depth`]).
    pub(crate) fn bits(&self) -> u8 {
        self.pool.bits
    }

    /// Its width and height: its pool's, the decoded (coded) picture's.
    pub(crate) fn size(&self) -> (u32, u32) {
        (self.pool.width, self.pool.height)
    }

    /// The display it is on.
    pub(crate) fn display(&self) -> &Display {
        &self.pool.display
    }

    /// The surface as dma-bufs, for another device to read its planes (`super::export`):
    /// exported at its first ask and kept with its pool; none from a stalled pool.
    pub(crate) fn export(&self) -> Result<Arc<SurfaceExport>, Error> {
        self.pool.stalled()?;
        let mut exports = self.pool.exports.lock();
        if let Some((_, kept)) = exports.iter().find(|(id, _)| *id == self.id) {
            return Ok(Arc::clone(kept));
        }
        let made = Arc::new(export::export(self.display(), self.id, self.size())?);
        exports.push((self.id, Arc::clone(&made)));
        Ok(made)
    }

    /// Waits for the surface's decode to finish, until the deadline of the
    /// frame in hand (module docs).
    pub(crate) fn sync(&self) -> Result<(), Error> {
        self.sync_by(wait::current(self.display()))
    }

    /// Waits for the surface's decode to finish, until `deadline`: past it
    /// the pool is stalled, and a stalled pool's surfaces fail at once. A
    /// target's decode that may still be running is kept then
    /// ([`keep_stalled_target`]).
    pub(crate) fn sync_by(&self, deadline: MonoTime) -> Result<(), Error> {
        let (synced, decoding) = match self.pool.stalled() {
            Err(error) => (Err(error), Delay::none()),
            Ok(()) => {
                // A test's slow decode ([`Point::DecodeWait`]): none in any other build.
                let decoding = video_delay::at(Point::DecodeWait);
                let synced = wait::wait_for_delayed(
                    self.display(),
                    Work::Surface(self.id),
                    deadline,
                    "a decode in time",
                    decoding,
                );
                if let Err(Error::Stalled(what)) = &synced {
                    PoolInner::stall_delayed(&self.pool, what, decoding);
                }
                (synced, decoding)
            }
        };
        keep_stalled_target(self.target.as_ref(), &synced, |target| {
            let works = vec![Work::Surface(self.id)];
            let what = "a stalled decode into a target";
            wait::keep_delayed(self.display(), what, works, target, decoding);
        });
        synced
    }

    /// `result`, the surface's pool stalled first where it is
    /// [`Error::Stalled`]: work on the surface, or from it, the GPU did not
    /// finish by its deadline.
    pub(crate) fn stalled_if<T>(&self, result: Result<T, Error>) -> Result<T, Error> {
        if let Err(Error::Stalled(what)) = &result {
            PoolInner::stall(&self.pool, what);
        }
        result
    }

    /// Reads the surface back where the CPU reaches it: waits for its
    /// decode, then has the driver put it there by the pool's way back
    /// (`super::readback`), both until one deadline. Every driver call a
    /// copy needs is made here or as the result drops, so that its copies
    /// run on the CPU alone. The pool's way back stays locked until the
    /// result drops.
    pub(crate) fn read_back(&self) -> Result<SurfaceReadBack<'_>, Error> {
        let deadline = wait::current(self.display());
        let started = self.display().runtime().now();
        self.sync_by(deadline)?;
        let read = self.read_back_synced(self.display().runtime().elapsed_since(started), deadline);
        self.stalled_if(read)
    }

    /// [`Surface::read_back`] of a surface whose decode took `wait`, its
    /// way back's run waited for until `deadline`.
    fn read_back_synced(
        &self,
        wait: Duration,
        deadline: MonoTime,
    ) -> Result<SurfaceReadBack<'_>, Error> {
        let pool = &self.pool;
        let mut readback = pool.readback.lock();
        if matches!(*readback, Readback::Unknown) {
            *readback = pool.first_readback();
        }
        let started = pool.display.runtime().now();
        let read = match &mut *readback {
            Readback::Staged(staging) => match staging.stage(self.id, deadline) {
                Ok(()) => {
                    let (bytes, planes) = staging.bytes();
                    Ok(Read {
                        bytes: bytes.as_ptr(),
                        len: bytes.len(),
                        planes,
                        bounds: (pool.width, pool.height),
                        copy: copy_row,
                        release: Release::Nothing,
                    })
                }
                // The run may still write the staging memory: no other way
                // back reads the frame meanwhile.
                Err(Error::Stalled(what)) => Err(Fallback::Stalled(what)),
                Err(error) => Err(Fallback::Staged(error)),
            },
            Readback::Mapped(mappings) => {
                let mapped = mappings.begin_read(&pool.display, self.id)?;
                Ok(Read {
                    bytes: mapped.bytes.as_ptr(),
                    len: mapped.bytes.len(),
                    planes: mapped.planes,
                    bounds: (pool.width, pool.height),
                    copy: readback::copy_row_streaming,
                    #[cfg(unix)]
                    release: Release::EndRead(mapped.fd),
                    #[cfg(windows)]
                    release: Release::Nothing,
                })
            }
            // The region is the whole surface, which the image matches.
            Readback::GetImage(image) => match image.get_from(self.id, pool.width, pool.height) {
                Ok(()) => {
                    let raw = image.raw();
                    let mapped = map_image(&pool.display, pool.format, raw, false)?;
                    Ok(Read {
                        bytes: mapped.bytes,
                        len: mapped.len,
                        planes: mapped.planes,
                        bounds: (u32::from(raw.width), u32::from(raw.height)),
                        copy: copy_row,
                        release: Release::Unmap(raw.buf),
                    })
                }
                // The GPU did not finish the copy: no other way back reads
                // the frame meanwhile.
                Err(Error::Stalled(what)) => Err(Fallback::Stalled(what)),
                // The driver cannot read this surface into an image: derive
                // from now on, the image destroyed as the way back changes.
                Err(_) => Err(Fallback::Derive),
            },
            Readback::Derive | Readback::Unknown => {
                // The surface is synced; a failed map destroys the image as
                // it drops.
                let image = Image::derive(&pool.display, self.id)?;
                let raw = image.raw();
                let mapped = map_image(&pool.display, pool.format, raw, true)?;
                Ok(Read {
                    bytes: mapped.bytes,
                    len: mapped.len,
                    planes: mapped.planes,
                    bounds: (u32::from(raw.width), u32::from(raw.height)),
                    copy: copy_row,
                    release: Release::Derived(image),
                })
            }
        };
        let read = match read {
            Ok(read) => read,
            Err(Fallback::Staged(error)) => {
                log::warn!(
                    kind:% = error;
                    "the staged copy back failed, so this pool's frames come back through \
                     vaGetImage from now on: {error}"
                );
                *readback = pool.image_readback();
                drop(readback);
                return self.read_back_synced(wait, deadline);
            }
            Err(Fallback::Derive) => {
                *readback = Readback::Derive;
                drop(readback);
                return self.read_back_synced(wait, deadline);
            }
            Err(Fallback::Stalled(what)) => {
                drop(readback);
                return self.stalled_if(Err(Error::Stalled(what)));
            }
        };
        Ok(SurfaceReadBack {
            surface: self,
            _readback: readback,
            read,
            wait,
            transfer: pool.display.runtime().elapsed_since(started),
        })
    }

    /// What the pool's frames came back through so far, and how long it took.
    pub(crate) fn readback_times(&self) -> ReadbackTimes {
        *self.pool.times.lock()
    }
}

/// A stalled pool, or its decoder's context once the decoder has let it go
/// and the pools it decodes into, kept until the GPU is done with each of
/// the pools' surfaces (module docs): the context is destroyed first.
struct Kept {
    _context: Option<Context>,
    pools: Vec<Arc<PoolInner>>,
    /// Before which the work is not done: a test's slow decode ([`Point::DecodeWait`]).
    delay: Delay,
}

impl Unfinished for Kept {
    fn finished(&mut self) -> bool {
        if self.delay.holds() {
            return false;
        }
        let done = (self.pools.iter()).all(|pool| wait::all_done(&pool.display, &pool.works()));
        if done {
            for pool in &self.pools {
                pool.late_work_done.store(true, Ordering::Release);
            }
        }
        done
    }

    /// `false`: what the pools' work can still write is the pools' own surfaces
    /// ([`PoolInner::works`]): those each pool made (`PoolState::all`, by `vaCreateSurfaces`, of
    /// the driver's memory on Linux and of Direct3D 12 textures of ours on Windows,
    /// `shared_surfaces`) and its staged copy back's surface, which the work keeps with the
    /// pools, a stalled pool lending none again. Another device reads a surface only once its
    /// decode's sync returned (`Frame::export`, `Frame::texture`), which a stall's did not. What
    /// may write memory a caller lent is kept apart by the thread whose wait answered the stall,
    /// answering `true`: a decode into a target over the caller's memory
    /// ([`keep_stalled_target`]), and the video-processing runs into a guest buffer's or a device
    /// cache's import issued behind the decode (`super::zero_copy`'s `keep_runs_behind`).
    fn writes_lent(&self) -> bool {
        false
    }
}

/// Keeps the decode into a surface, by `keep`, where the surface is a target (`target`) over a
/// caller's memory, a device cache, and its sync answered [`Error::Stalled`]: past its own
/// deadline, or at once where an earlier frame stalled its pool, behind a decode the driver may
/// still be running. The decode may write the target once its picture failed, and the stalled
/// pool's own work, which writes only its surfaces, holds nothing for it (`Kept::writes_lent`).
/// The target is kept as it drops too (`Surface`'s drop), but its last holder may be the
/// decoder's DPB, which stores every HEVC picture as a reference (H.265 C.5.2.3) until a later
/// picture's reference picture set lets it go, so the drop can come on another thread, after
/// the landing that waits for it failed. So the sync's own thread keeps the decode, `keep`
/// handed a clone of the target to hold with it: the target's surface is destroyed only as the
/// target's last holder goes (`Imported`'s drop in `super::target`), and the kept decode asks
/// after that surface until the driver answers it done, a surface each ask's caller holds
/// (`wait::Work`). Kept holding nothing, the decode's next ask could name a destroyed surface
/// where the drop's keep was let go first: an error, which keeps the decode until the process
/// ends.
fn keep_stalled_target<T: Clone>(
    target: Option<&T>,
    synced: &Result<(), Error>,
    keep: impl FnOnce(Option<T>),
) {
    if target.is_some() && matches!(synced, Err(Error::Stalled(_))) {
        keep(target.cloned());
    }
}

impl PoolInner {
    /// `Err` where the pool is stalled (module docs).
    fn stalled(&self) -> Result<(), Error> {
        match self.stalled.get() {
            Some(what) => Err(Error::Stalled(format!(
                "{what}, of an earlier frame of the pool"
            ))),
            None => Ok(()),
        }
    }

    /// Stalls `pool`, the GPU not having finished `what` by its deadline,
    /// and keeps it until the GPU is done with each of its surfaces; a pool
    /// already stalled is kept already.
    fn stall(pool: &Arc<PoolInner>, what: &str) {
        Self::stall_delayed(pool, what, Delay::none());
    }

    /// [`Self::stall`], its work not done before `delay` has passed: a test's slow decode
    /// ([`Point::DecodeWait`]); none in any other build.
    fn stall_delayed(pool: &Arc<PoolInner>, what: &str, delay: Delay) {
        if pool.stalled.set(what.to_owned()).is_err() {
            return;
        }
        let kept = format!(
            "a stalled decoder's {} {}x{} surfaces",
            pool.format.name(),
            pool.width,
            pool.height
        );
        let work = Kept {
            _context: None,
            pools: vec![Arc::clone(pool)],
            delay,
        };
        wait::keep_work(&pool.display, kept, Box::new(work));
    }

    /// The work on the pool's surfaces the GPU may still be doing: on each
    /// surface it made, and on its staged copy back's. Asked on the thread
    /// that asks after kept work, which holds no lock of the pool's, so
    /// that a read back in hand, which holds the pool's way back, is waited
    /// for there.
    fn works(&self) -> Vec<Work> {
        let mut works: Vec<Work> = (self.state.lock().all.iter())
            .map(|&id| Work::Surface(id))
            .collect();
        if let Readback::Staged(staging) = &*self.readback.lock() {
            works.push(Work::Surface(staging.surface()));
        }
        works
    }

    /// The way the pool's frames come back, at its first readback: the one
    /// a check asked for (`readback::read_back_by`), or else staged through
    /// host memory, the fastest on the RX 7900 XTX and the Radeon 780M, or
    /// where that cannot be set up an image `vaGetImage` fills.
    fn first_readback(&self) -> Readback {
        match readback::asked() {
            Some(ReadbackWay::Mapped) => Readback::Mapped(Mappings::default()),
            Some(ReadbackWay::Derive) => Readback::Derive,
            Some(ReadbackWay::GetImage) => self.image_readback(),
            // The staged surface's planes are whole rows from its first byte at rows of 256
            // bytes, which a driver that writes rows of whole alignments alone takes too.
            // Each surface's first read-back says why it is not staged, at info once per
            // process (`kind`).
            None if let Err(why) = self.display.writes_imports(self.format) => {
                log::info!(
                    kind:% = why;
                    "no staged copy back for {} {}x{} frames, so they come back through \
                     vaGetImage: {why}",
                    self.format.name(),
                    self.width,
                    self.height
                );
                self.image_readback()
            }
            Some(ReadbackWay::Staged) | None => {
                match Staging::new(&self.display, self.format, self.width, self.height) {
                    Ok(staging) => Readback::Staged(staging),
                    Err(error) => {
                        log::info!(
                            kind:% = error;
                            "no staged copy back for {} {}x{} frames, so they come back \
                             through vaGetImage: {error}",
                            self.format.name(),
                            self.width,
                            self.height
                        );
                        self.image_readback()
                    }
                }
            }
        }
    }

    /// An image of the pool's format and size for `vaGetImage`, or a
    /// derived image where the driver makes none.
    fn image_readback(&self) -> Readback {
        match create_image(&self.display, self.format, self.width, self.height) {
            Ok(image) => Readback::GetImage(image),
            Err(_) => Readback::Derive,
        }
    }
}

impl Surface {
    /// Copies the whole surface into `to`, a surface of the same pool: on
    /// Linux through an image of the pool's format, `vaGetImage` then
    /// `vaPutImage`, and on Windows on the GPU, between the surfaces' shared
    /// textures. `false`, with nothing copied, where the driver makes no such
    /// image, or a surface is no shared texture.
    ///
    /// A target over the caller's memory is copied by one video-processing run instead, which
    /// reads it on the GPU: the driver's CPU map of an import may fault (`super::target`), and the
    /// caller may have written over the picture since (the copy then holds what the memory holds).
    pub(crate) fn copy_to(&self, to: &Surface) -> Result<bool, Error> {
        if !Arc::ptr_eq(&self.pool, &to.pool) {
            return Err(Error::Unsupported("a copy between pools".into()));
        }
        let copied = match self.target {
            Some(_) => self.copy_by_processing(to),
            None => self.copy_within_pool(to),
        };
        self.stalled_if(copied)
    }

    /// [`Surface::copy_to`] of a target, by a video-processing run on the pool's context for it,
    /// made at its first copy; `false` where the driver makes no such context.
    fn copy_by_processing(&self, to: &Surface) -> Result<bool, Error> {
        self.sync()?;
        let pool = &self.pool;
        let mut processing = pool.processing.lock();
        let context = match &mut *processing {
            Some(context) => context,
            None => {
                let made = Config::new(
                    &pool.display,
                    Profile::NONE,
                    Entrypoint::VIDEO_PROC,
                    &mut [],
                )
                .and_then(|config| {
                    Context::new(&pool.display, config, pool.width, pool.height, &mut [])
                });
                match made {
                    Ok(context) => processing.insert(Some(context)),
                    Err(Error::Stalled(what)) => return Err(Error::Stalled(what)),
                    Err(_) => processing.insert(None),
                }
            }
        };
        let Some(context) = context else {
            return Ok(false);
        };
        let (Ok(width), Ok(height)) = (u16::try_from(pool.width), u16::try_from(pool.height))
        else {
            return Ok(false);
        };
        let whole = vpp::VARectangle {
            x: 0,
            y: 0,
            width,
            height,
        };
        let mut params = vpp::VAProcPipelineParameterBuffer::zeroed();
        params.surface = self.id;
        params.surface_region = &whole;
        params.output_region = &whole;
        // The same standard and range both sides: a plain copy.
        params.surface_color_standard = vpp::VAProcColorStandardBT709;
        params.output_color_standard = vpp::VAProcColorStandardBT709;
        let buffer = super::buffer::Buffer::with_value(
            &pool.display,
            context.id,
            vpp::VAProcPipelineParameterBufferType,
            &params,
        )?;
        super::buffer::render_picture(&pool.display, context.id, to.id, &[&[&buffer]])?;
        drop(processing);
        to.sync()?;
        Ok(true)
    }

    /// [`Surface::copy_to`] of a surface of the same pool, on Windows: a copy
    /// of the surface's shared texture into `to`'s, on the GPU
    /// (`super::d3d12`), once its decode is done. `false`, with nothing
    /// copied, where either is not a shared texture.
    ///
    /// Not through an image, as on Linux: `vaon12`'s `vaPutImage` writes the
    /// luma wrong (measured on the UHD 630, Mesa 26.2.7, 2026-11-16: of a
    /// 1080p NV12 picture put and got back, 2065503 of the 2073600 luma
    /// samples differed, the chroma exact).
    #[cfg(windows)]
    fn copy_within_pool(&self, to: &Surface) -> Result<bool, Error> {
        let (Some(from_texture), Some(to_texture)) = (self.texture(), to.texture()) else {
            return Ok(false);
        };
        self.sync()?;
        let display = self.display();
        let deadline = wait::current(display);
        let left = deadline.saturating_duration_since(display.runtime().now());
        let device = display.d3d12().map_err(Error::Unsupported)?;
        match device.copy(&from_texture, &to_texture, left) {
            Ok(()) => Ok(true),
            Err(CopyError::Late(copy)) => {
                wait::keep_work(display, "a stand-in's texture copy", Box::new(copy));
                Err(Error::Stalled("a stand-in's texture copy in time".into()))
            }
            Err(CopyError::Failed(why, copy)) => {
                if let Some(copy) = copy {
                    wait::keep_work(display, "a failed stand-in's texture copy", Box::new(copy));
                }
                Err(Error::Unsupported(format!(
                    "a stand-in's texture copy: {why}"
                )))
            }
        }
    }

    /// The shared texture the surface is, on Windows, where its pool made it
    /// of one ([`shared_surfaces`]).
    #[cfg(windows)]
    pub(crate) fn texture(&self) -> Option<Arc<SharedTexture>> {
        let textures = self.pool.textures.lock();
        (textures.iter())
            .find(|(id, _)| *id == self.id)
            .map(|(_, texture)| Arc::clone(texture))
    }

    /// [`Surface::copy_to`] of a surface of the same pool.
    #[cfg(unix)]
    fn copy_within_pool(&self, to: &Surface) -> Result<bool, Error> {
        self.sync()?;
        let pool = &self.pool;
        let mut copy_image = pool.copy_image.lock();
        let image = match &mut *copy_image {
            Some(image) => image,
            None => match create_image(&pool.display, pool.format, pool.width, pool.height) {
                Ok(image) => copy_image.insert(Some(image)),
                Err(Error::Stalled(what)) => return Err(Error::Stalled(what)),
                Err(_) => copy_image.insert(None),
            },
        };
        let Some(image) = image else {
            return Ok(false);
        };
        // The region is the whole surface, which the image matches.
        image.get_from(self.id, pool.width, pool.height)?;
        image.put_into(to.id, pool.width, pool.height)?;
        Ok(true)
    }
}

fn create_image(
    display: &Display,
    surface_format: SurfaceFormat,
    width: u32,
    height: u32,
) -> Result<Image, Error> {
    let format = ffi::VAImageFormat {
        fourcc: surface_format.fourcc(),
        bits_per_pixel: surface_format.bits_per_pixel(),
        ..ffi::VAImageFormat::default()
    };
    Image::create(display, format, width, height)
}

/// Maps a filled image of `format`, `derived` or made by `vaCreateImage`
/// (`image::map_buffer`): its bytes, their length and its first two planes'
/// offsets and pitches (the second unused for a format of one), readable
/// until `vaUnmapBuffer` of its buffer.
fn map_image(
    display: &Display,
    format: SurfaceFormat,
    image: &ffi::VAImage,
    derived: bool,
) -> Result<MappedImage, Error> {
    if image.format.fourcc != format.fourcc() || image.num_planes < format.planes() {
        return Err(Error::Unsupported(format!(
            "reading back an image of {}",
            super::caps::Fourcc(image.format.fourcc)
        )));
    }
    let data = image::map_buffer(display, image.buf, derived)?;
    // A mapped image buffer is `data_size` readable bytes (va.h, VAImage),
    // until vaUnmapBuffer.
    let planes = [
        (to_usize(image.offsets[0]), to_usize(image.pitches[0])),
        (to_usize(image.offsets[1]), to_usize(image.pitches[1])),
    ];
    Ok(MappedImage {
        bytes: data.cast_const(),
        len: to_usize(image.data_size),
        planes,
    })
}

/// An image [`map_image`] mapped: `len` bytes from `bytes`, and its planes'
/// offsets and pitches.
struct MappedImage {
    bytes: *const u8,
    len: usize,
    planes: [(usize, usize); 2],
}

fn to_usize(value: u32) -> usize {
    usize::try_from(value).unwrap_or(usize::MAX)
}
