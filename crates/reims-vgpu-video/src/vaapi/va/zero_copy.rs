//! Zero copy on VA-API: a decoded frame written into the guest's buffer by
//! video-processing runs, with nothing for the CPU to copy
//! (`Frame::write_to_guest`).
//!
//! The buffer is imported once per mapping, place of its planes in it and
//! size of frame ([`Variant`]), in strips:
//! each strip an even number of the frame's rows, a dma-buf the host makes
//! of their luma rows' pages and their chroma rows' pages (core's
//! `DeviceMemory::dma_buf_of`; reims-vgpu's `os/linux/device_lend.rs`, a
//! udmabuf of the memfd behind the guest's RAM, the pages in the order the
//! bytes lie in), and a linear VA surface over it at the buffer's own
//! pitches (`DRM_PRIME_2`, one object of both planes: iHD takes no import
//! of an object a plane, `super::import_check`). The strips are as few as
//! udmabuf's limits allow: the whole buffer where it fits in one dma-buf,
//! else as many as the host's count of the pages' runs calls for against
//! its `list_limit` and `size_limit_mb`. A guest's buffer lies nearly one
//! run a page, so at the default limits (1,024 runs, and 64 MiB on Linux
//! 7.2, no byte limit from 7.3; `list_limit` binds first on both) a 1080p
//! NV12 buffer takes one strip and a 4K one three. Where the driver writes rows
//! of whole alignments alone, its luma plane at the dma-buf's first byte and
//! its chroma plane whole rows after it ([`ImportWrite::whole_rows`]), each
//! strip but the last is a multiple of the rows after which a luma row
//! starts a page again, and of twice those after which a chroma row does, so
//! that every strip's luma plane starts its dma-buf and its chroma plane a
//! page, as the buffer's do (`whole_rows_unit`). The import is kept by the mapping's identity
//! in core's [`DeviceImports`] until the mapping goes, and runs on the one
//! video-processing context of its frame's size ([`Contexts`]), which every
//! import of the size shares: made with the size's first import, and kept past
//! its last by the imports' table. The table keeps the contexts of the
//! [`KEPT_CONTEXTS`] sizes imported last, 4, at most that many at once beside
//! those imports hold: a size imported again moves to the back, and a size
//! imported past them pushes out the one imported longest ago, destroyed where
//! no import holds it. The table goes with the backend's imports, which the
//! VA-API arm holds, so as the arm is torn down. No time bounds it: the
//! decoder cache's idle epoch, which keeps decoders' contexts, is Windows'
//! alone, where no import is made (below). Four kept contexts, each run once,
//! freed none of the process's GPU memory as they went by radeonsi's fdinfo
//! (**measured** on the Radeon 780M, Mesa 26.2.6, 2026-12-03, job 83634),
//! and 7,244 KiB of i915's `drm-total-system0`, 28 KiB of it resident, by
//! iHD's: about 1.8 MiB a context (**measured** on the Iris Xe of a Core i9
//! 13900H, intel-media-driver 26.3.5, 2026-12-03, job 83635). A driver's
//! first run on a context costs it a few milliseconds its later
//! runs do not, and a guest's decoder makes a new pool of buffers for each
//! stream: measured on the Radeon 780M (radeonsi, Mesa 26.2.6, 2026-11-19, the
//! start of three streams in Safari), a new import's first run was issued in
//! 5.3 ms at the median on a context of its own, 43 of them, against 94 us on
//! its size's shared one; later runs took 81 and 88 us. A guest's previews
//! make one short session after another, each with buffers of its own, whose
//! imports go with it: with each size's context destroyed with its last
//! import, the one picture of each session of a 400x258 HEVC movie's
//! thumbnail ran on a new context, its run's `vaEndPicture` taking 4.83 to
//! 6.14 ms of the 5.54 to 6.83 ms from the frame's take to its signal, 12
//! sessions 80 ms to 5.3 s apart (**measured** on the Radeon 780M, Mesa
//! 26.2.6, 2026-12-03, job 83333). On Windows, which lends no dma-buf, no
//! import is made, and so no context.
//! Each frame is then one run a strip, from the decode surface's rows into
//! it, and their syncs: the staged copy back's run, into the guest's pages
//! instead of ours. The runs are issued right behind the frame's decode,
//! which is waited for after their issue and before theirs.
//!
//! What the driver takes is learned as its display opens (`super::import_check`): the least
//! alignment of rows and of planes from a dma-buf's first byte at which its imports of each
//! format are taken and written right, and whether only in rows of whole alignments. Buffers
//! whose rows or planes are not at it, or with such a driver whose rows of samples are not whole
//! alignments or whose planes are not a page's start and whole rows after it, are declined, each
//! frame then copied by the CPU, and so is every buffer of a format the driver writes no import
//! of. Measured on radeonsi, on the RX 7900 XTX and the Radeon 780M (Mesa 26.2.4, 2026-10-24),
//! with a probe of our own that checked each import byte for byte:
//! - rows of a multiple of 256 bytes, and planes that start 256 bytes apart from the dma-buf's
//!   first: rows of 1920 bytes, and a luma plane 64 bytes into a page, were refused
//!   (`VA_STATUS_ERROR_ALLOCATION_FAILED`); a chroma plane 256 bytes past a page took;
//! - an even size: at 641x361 every plane's samples past the first chroma pair came out wrong,
//!   at 8 and 10 bits, though nothing was written past the planes. Frames of an odd width or
//!   height are declined on every driver, as the strips here hold whole chroma rows;
//! - nothing else: in every case taken, every byte of the buffer that is not one of the frame's
//!   samples, row padding included, stayed as it was.
//!
//! Strips write what one run does, measured on the same GPUs (2026-10-25,
//! udmabuf at its stock limits): every frame of 21 test streams at 720p,
//! 1080p and 4K, 8 and 10 bits, matched its reference, written in up to
//! five strips, and the decoding threads used 0.4 to 1.4 ms of the CPU a 4K
//! frame, against 1.3 to 3.4 ms with the CPU copying. Each strip's run has
//! a cost of its own, so the strips are as few as the limits allow
//! (docs/video/vaapi.md, "What it saves").
//!
//! A driver whose runs answer success and write nothing, as NVIDIA's VA-API
//! driver's do (docs/video/bugs.md, U16), fails the display's check, and is
//! lent no guest buffer.
//!
//! A 4:4:4 frame, an XYUV surface's, is written the same way into a buffer of
//! one plane of its packed pixels ([`PackedTarget`], `Frame::write_4_4_4_to`),
//! where the display's check passed XYUV: each strip a dma-buf of its rows, and
//! a linear one-plane surface over it (`DRM_FORMAT_XYUV8888`). reims-vgpu's
//! VA-API arm writes so into a scratch of its runtime device's, whose GPU then
//! splits the pixels into the two planes of the guest's 4:4:4 surface.
//!
//! A frame's decode and its runs are waited for until one deadline
//! (`super::wait`). Runs past it may still write the guest's pages: the
//! frame fails as a malfunction, never declined to the CPU's copy, which
//! would write the buffer too, and the import is kept until the GPU is done
//! with each strip. So are runs behind a decode past it, whatever their own
//! wait answered ([`keep_runs_behind`]). The frame's pool is stalled with it
//! (`super::surface`). For the same reason, a frame whose run into a strip
//! fails to issue is declined only once the runs into the strips before it
//! are done, or fails with them past the deadline.

use std::collections::VecDeque;
#[cfg(unix)]
use std::os::fd::{AsFd, AsRawFd, OwnedFd};
use std::sync::{Arc, Weak};

use crate::core::backend::{Chroma, DeviceWrite};
use crate::core::device_memory::{DeviceImports, DeviceMemory, GuestTarget, TargetPlane};
#[cfg(unix)]
use crate::core::device_memory::{DmaBufError, SurfaceDmaBuf};
use crate::core::runtime::MonoTime;
use crate::core::sync::{Mutex, MutexGuard};
use crate::video_delay::{self, Delay, Point};

use super::caps::{Config, Context, Entrypoint, Profile};
use super::display::{Display, Error, check};
#[cfg(unix)]
use super::dma_buf::Import;
use super::ffi;
use super::frame::Frame;
use super::import_check::ImportWrite;
use super::surface::SurfaceFormat;
use super::vpp_ffi as vpp;
use super::wait::{self, Work};

/// The most imports a backend keeps at once: a guest's decoders use a few
/// pools of 10 to 30 buffers each, and each import is a VA surface a strip
/// (core's [`DeviceImports`] drops the one used longest ago past it).
const MOST_IMPORTS: usize = 96;

/// The most strips one buffer is imported in: an 8192x4352 P010 buffer, the
/// largest the decoders make, takes 17 or 18 at udmabuf's stock limits.
const MOST_STRIPS: usize = 64;

/// A backend's imports of guest buffers, shared by its sessions.
pub(crate) struct GuestImports {
    imports: DeviceImports<GuestImport, Variant>,
    contexts: Contexts,
}

/// The most frame sizes whose video-processing contexts the table keeps past
/// their last import (module docs): the sizes imported last, the one imported
/// longest ago pushed out past them.
const KEPT_CONTEXTS: usize = 4;

/// The video-processing contexts a backend's imports run on, one a frame size
/// (module docs): each import holds its size's, and the table keeps the
/// contexts of the [`KEPT_CONTEXTS`] sizes imported last, so that a context
/// outlives its size's last import until other sizes' imports push it out, or
/// the backend's imports go.
#[derive(Default)]
struct Contexts(Mutex<ContextTable>);

#[derive(Default)]
struct ContextTable {
    /// Each size's context, while an import or `kept` holds it.
    held: Vec<SizeContext>,
    /// The contexts of the sizes imported last, the last at the back.
    kept: VecDeque<Arc<SharedContext>>,
}

/// A frame size, and the context its imports hold.
type SizeContext = ((u32, u32), Weak<SharedContext>);

impl Contexts {
    /// The context of frames of `size`, kept as the size imported last: the
    /// one its imports or the table hold, or a new one where none holds one.
    fn of(&self, display: &Display, size: (u32, u32)) -> Result<Arc<SharedContext>, Error> {
        let (context, gone) = {
            let mut table = self.0.lock();
            table.held.retain(|(_, context)| context.strong_count() > 0);
            let held = (table.held.iter())
                .find(|(of, _)| *of == size)
                .and_then(|(_, context)| context.upgrade());
            let context = match held {
                Some(context) => context,
                None => {
                    let context = Arc::new(SharedContext::new(display, size)?);
                    table.held.push((size, Arc::downgrade(&context)));
                    context
                }
            };
            let gone = keep_last(&mut table.kept, &context, KEPT_CONTEXTS);
            (context, gone)
        };
        // A context pushed out that no import holds is destroyed here, past the
        // table's lock.
        drop(gone);
        Ok(context)
    }

    /// How many contexts imports or the table hold.
    #[cfg(test)]
    fn held(&self) -> usize {
        (self.0.lock().held.iter())
            .filter(|(_, context)| context.strong_count() > 0)
            .count()
    }
}

/// Puts `item` at the back of `kept`, once, and takes out the ones at the front
/// past `most`.
fn keep_last<T>(kept: &mut VecDeque<Arc<T>>, item: &Arc<T>, most: usize) -> Vec<Arc<T>> {
    kept.retain(|other| !Arc::ptr_eq(other, item));
    kept.push_back(Arc::clone(item));
    let over = kept.len().saturating_sub(most);
    kept.drain(..over).collect()
}

/// A video-processing context on no surface, which runs into any import of its
/// frame size.
struct SharedContext {
    /// The frame size it is for.
    size: (u32, u32),
    /// Held as an import's runs are issued: a context takes one picture at a
    /// time, and the imports sharing it may run at once.
    context: Mutex<Context>,
}

impl SharedContext {
    /// A context for frames of `size`.
    fn new(display: &Display, size: (u32, u32)) -> Result<Self, Error> {
        let context = Mutex::new(Self::made(display, size)?);
        Ok(Self { size, context })
    }

    fn made(display: &Display, (width, height): (u32, u32)) -> Result<Context, Error> {
        Config::new(display, Profile::NONE, Entrypoint::VIDEO_PROC, &mut [])
            .and_then(|config| Context::new(display, config, width, height, &mut []))
    }

    /// The context, for an import's runs to be issued on: another in its place where the driver
    /// lost it (`super::losses`), which the imports of guest buffers outlive.
    fn to_issue_on(&self, display: &Display) -> Result<MutexGuard<'_, Context>, Error> {
        let mut context = self.context.lock();
        if context.is_lost() {
            *context = Self::made(display, self.size)?;
        }
        Ok(context)
    }
}

/// What a buffer's import is made for besides its mapping: the frame's size
/// and format, and where the buffer's planes lie in the mapping, with their
/// pitches. One mapping may hold more than one buffer of a size, each with an
/// import of its own: macOS 26.7.2's HEIC decodes in Preview and Freeform
/// write the tiles of a grid image side by side into one surface, a buffer a
/// tile at the tile's offset (measured 2026-11-11, on the Iris Xe).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Variant {
    size: (u32, u32),
    format: SurfaceFormat,
    /// Each plane's offset in the mapping and its bytes from one row to the
    /// next: luma's, then chroma's, or a packed plane's and (0, 0).
    planes: [(usize, usize); 2],
}

impl Variant {
    /// The import `planes` take for `format` frames of `size`.
    fn of(planes: &ImportPlanes<'_>, format: SurfaceFormat, size: (u32, u32)) -> Self {
        let place = |plane: &TargetPlane| (plane.offset, plane.bytes_per_row);
        Self {
            size,
            format,
            planes: [
                place(&planes.first),
                planes.chroma.as_ref().map_or((0, 0), place),
            ],
        }
    }
}

/// A buffer a frame of a 4:4:4 stream is written into as its XYUV surface holds it
/// (`Frame::write_4_4_4_to`): one plane of packed pixels, four bytes each, Cr, Cb, Y and a byte
/// that holds nothing, in that order in memory, at its offset in its memory and its rows its
/// bytes a row apart, checked against the memory as [`GuestTarget`]'s planes are: each row holds
/// its pixels, and the last ends inside the memory.
pub struct PackedTarget<'a> {
    memory: &'a dyn DeviceMemory,
    plane: TargetPlane,
    width: u32,
    height: u32,
    padding_unobserved: bool,
}

impl std::fmt::Debug for PackedTarget<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PackedTarget")
            .field("identity", &self.memory.identity())
            .field("length", &self.memory.length())
            .field("width", &self.width)
            .field("height", &self.height)
            .field("plane", &self.plane)
            .field("padding_unobserved", &self.padding_unobserved)
            .finish()
    }
}

impl<'a> PackedTarget<'a> {
    /// The bytes of a pixel.
    pub const PIXEL_BYTES: usize = 4;

    /// `width` by `height` pixels at `offset` of `memory`, rows `bytes_per_row` apart, checked
    /// (type docs); `Err` says why not.
    pub fn new(
        memory: &'a dyn DeviceMemory,
        offset: usize,
        bytes_per_row: usize,
        (width, height): (u32, u32),
    ) -> Result<Self, String> {
        let row_bytes = usize::try_from(width)
            .ok()
            .and_then(|width| width.checked_mul(Self::PIXEL_BYTES))
            .ok_or("rows too long")?;
        if bytes_per_row < row_bytes {
            return Err(format!(
                "{bytes_per_row} bytes a row hold no {row_bytes} bytes of pixels"
            ));
        }
        let end = usize::try_from(height)
            .ok()
            .and_then(|height| bytes_per_row.checked_mul(height))
            .and_then(|bytes| bytes.checked_add(offset))
            .ok_or("past the address space")?;
        let length = memory.length();
        if end > length {
            return Err(format!("ends at {end}, past the memory's {length} bytes"));
        }
        Ok(Self {
            memory,
            plane: TargetPlane {
                offset,
                bytes_per_row,
                rows: height,
                row_bytes,
            },
            width,
            height,
            padding_unobserved: false,
        })
    }

    /// The same target, the bytes of each row past its pixels, up to its pitch, the host's and
    /// read by no one, as [`GuestTarget::with_padding_unobserved`] says of a guest target's.
    pub fn with_padding_unobserved(self) -> Self {
        Self {
            padding_unobserved: true,
            ..self
        }
    }

    /// Its width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Its height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Its plane.
    pub fn plane(&self) -> TargetPlane {
        self.plane
    }
}

/// What an import is made over: a buffer's memory, its size, and the planes of its frames'
/// format in it, a [`GuestTarget`]'s luma and interleaved chroma, or a [`PackedTarget`]'s one.
#[derive(Clone, Copy)]
pub(crate) struct ImportPlanes<'a> {
    memory: &'a dyn DeviceMemory,
    size: (u32, u32),
    /// Luma, or the packed pixels.
    first: TargetPlane,
    chroma: Option<TargetPlane>,
    /// Whether the bytes of its rows past their samples are the host's and read by no one
    /// ([`GuestTarget::with_padding_unobserved`]).
    padding_unobserved: bool,
}

impl<'a> From<&GuestTarget<'a>> for ImportPlanes<'a> {
    fn from(target: &GuestTarget<'a>) -> Self {
        let [luma, chroma] = target.planes();
        Self {
            memory: target.memory(),
            size: (target.width(), target.height()),
            first: luma,
            chroma: Some(chroma),
            padding_unobserved: target.padding_unobserved(),
        }
    }
}

impl<'a> From<&PackedTarget<'a>> for ImportPlanes<'a> {
    fn from(target: &PackedTarget<'a>) -> Self {
        Self {
            memory: target.memory,
            size: (target.width, target.height),
            first: target.plane,
            chroma: None,
            padding_unobserved: target.padding_unobserved,
        }
    }
}

impl ImportPlanes<'_> {
    /// Its planes, first to last.
    fn each(&self) -> impl Iterator<Item = &TargetPlane> {
        std::iter::once(&self.first).chain(self.chroma.as_ref())
    }
}

/// No imports yet, for a new backend on `display`.
pub(crate) fn imports(display: &Display) -> Arc<GuestImports> {
    Arc::new(GuestImports {
        imports: DeviceImports::new(display.runtime(), "vaapi", MOST_IMPORTS),
        contexts: Contexts::default(),
    })
}

/// A guest buffer imported for frames of one size and format: its rows in
/// strips, each a linear VA surface over a dma-buf of them, and the
/// video-processing context it runs on.
pub(crate) struct GuestImport {
    display: Display,
    /// Its size's ([`Contexts`]), or its own (the import check's); let go
    /// before the surfaces.
    context: Option<Arc<SharedContext>>,
    /// Top to bottom.
    strips: Vec<Strip>,
    /// One run at a time into it: a guest may lend one buffer to two
    /// sessions at once.
    running: Mutex<()>,
}

/// Some of a buffer's rows, imported: a linear VA surface over a dma-buf of
/// its luma rows and their chroma rows.
struct Strip {
    surface: ffi::VASurfaceID,
    /// Its first row, of the frame's, and its rows: both even.
    top: u32,
    rows: u32,
    /// The dma-buf of its rows, which the surface's buffer object holds too.
    #[cfg(unix)]
    dma_buf: OwnedFd,
}

impl Drop for GuestImport {
    fn drop(&mut self) {
        self.context.take();
        // No run into them is left, as every user holds this import. The
        // context, where other imports still hold it, may outlive them.
        destroy(&self.display, &self.strips);
    }
}

/// Why a buffer is copied by the CPU instead: core logs each reason once a
/// session, so each is the same for every buffer of a layout.
fn declined(why: impl Into<String>) -> DeviceWrite {
    DeviceWrite::Declined(why.into())
}

/// Writes `frame` into `target` by one video-processing run a strip (module
/// docs), the `size` of it from the frame's crop's first sample: the
/// buffer's whole size within the frame's coded picture, as its buffers hold
/// the coded rows and columns a decode writes in place
/// (`Frame::write_to_guest`). [`DeviceWrite::Declined`] where the driver
/// takes no such buffer, or the host lends no dma-buf of it; an `Err` where
/// the frame did not decode, or the GPU did not finish the frame by its
/// deadline. The runs are issued before the decode is waited for, so a frame
/// that did not decode leaves the buffer holding what they copied from its
/// decode surface. `decoded` is called once the decode is done, the runs
/// issued and not yet waited for (`Frame::write_to_guest_telling`).
pub(crate) fn write(
    frame: &Frame,
    target: &GuestTarget<'_>,
    imports: &GuestImports,
    size: (u32, u32),
    decoded_now: &mut dyn FnMut(),
) -> Result<DeviceWrite, Error> {
    let format = frame.surface.format();
    // The driver's 4:2:0 frames, NV12 and P010, into two planes; a 4:4:4 one, XYUV, is
    // written whole into a packed buffer alone (`write_packed`), and the range extensions'
    // others are read back.
    if !matches!(format, SurfaceFormat::Nv12 | SurfaceFormat::P010)
        || target.pixel_format().bytes_per_sample() != format.bytes_per_sample()
        || target.pixel_format().chroma() != Chroma::Yuv420
    {
        return Ok(declined(format!(
            "a {} buffer for {} frames",
            target.pixel_format().fourcc(),
            format.name()
        )));
    }
    write_planes(
        frame,
        ImportPlanes::from(target),
        imports,
        size,
        decoded_now,
    )
}

/// [`write()`] for a 4:4:4 frame, an XYUV surface's, into `target`, a buffer of its packed
/// pixels (`Frame::write_4_4_4_to`).
pub(crate) fn write_packed(
    frame: &Frame,
    target: &PackedTarget<'_>,
    imports: &GuestImports,
    size: (u32, u32),
    decoded_now: &mut dyn FnMut(),
) -> Result<DeviceWrite, Error> {
    let format = frame.surface.format();
    if format != SurfaceFormat::Xyuv {
        return Ok(declined(format!(
            "a buffer of packed 4:4:4 pixels for {} frames",
            format.name()
        )));
    }
    write_planes(
        frame,
        ImportPlanes::from(target),
        imports,
        size,
        decoded_now,
    )
}

/// Why `write`, the driver's, declines rows of `samples` bytes of samples into `target`'s
/// planes (a 4:2:0 frame's chroma rows as long as its luma's), or `None` where it writes them. A
/// driver that writes rows of whole alignments alone ([`ImportWrite::whole_rows`], iHD's) writes
/// a row whose samples are not whole alignments out to its next whole alignment, the bytes past
/// the samples zeroed (`super::import_check`'s module doc): into the row's padding, which in a
/// guest's buffer is the guest's to read. So only a target whose padding is the host's and read
/// by no one ([`GuestTarget::with_padding_unobserved`]) takes such rows, and only where each of
/// its planes' pitches holds a row so written.
fn rows_declined(write: ImportWrite, target: &ImportPlanes<'_>, samples: usize) -> Option<String> {
    let alignment = write.alignment;
    if !write.whole_rows || samples.is_multiple_of(alignment) {
        return None;
    }
    let written = samples.checked_next_multiple_of(alignment);
    let held = |plane: &TargetPlane| written.is_some_and(|written| written <= plane.bytes_per_row);
    if target.padding_unobserved && target.each().all(held) {
        return None;
    }
    Some(format!(
        "rows of {samples} bytes of samples: the driver writes rows of whole {alignment} bytes \
         alone"
    ))
}

/// A frame's write by video processing (`write_planes`), in its order: `run` issues the runs
/// right behind the frame's decode, before the decode is waited for, so that the GPU starts them
/// as it finishes the decode rather than once the CPU has heard of it, and calls the closure it
/// is given between their issue and their wait: `sync`, the wait for the decode, which tells
/// `decoded_now` where the decode is done (from then on the write is the GPU's work alone). The
/// runs' own wait, before the planes are read, is the one wait `va.h` asks for
/// (`vaExportSurfaceHandle`: "If the contents of the surface will be read, vaSyncSurface() must
/// be called before doing so"); it says nothing of a run on another context that reads a surface
/// whose decode is pending, and the drivers order such a run after the decode. radeonsi's winsys
/// schedules a submission after the earlier flushed ones on other rings that use a buffer of it
/// (`RADEON_USAGE_SYNCHRONIZED`, read from Mesa's code), and iHD's runs and radeonsi's read what
/// the decode wrote (`runs_issued_right_behind_a_decode_write_what_it_decoded`, on an Iris Xe and
/// a Radeon 780M). The decode's answer, and the runs': a decode that failed is still copied, and
/// its error is the frame's; where no run is issued, the decode is not waited for here.
fn runs_behind_the_decode<T>(
    sync: impl FnOnce() -> Result<(), Error>,
    run: impl FnOnce(&mut dyn FnMut()) -> T,
    decoded_now: &mut dyn FnMut(),
) -> (Result<(), Error>, T) {
    let mut sync = Some(sync);
    let mut decoded = Ok(());
    let ran = run(&mut || {
        if let Some(sync) = sync.take() {
            decoded = sync();
            if decoded.is_ok() {
                decoded_now();
            }
        }
    });
    (decoded, ran)
}

/// Keeps a frame's runs into its import, by `keep`, once, where they may still write the buffer
/// after the frame's write answers: where their own wait answered [`Error::Stalled`], and where
/// the decode's did, whatever theirs answered. The decode's answer comes between the runs' issue
/// and their wait ([`runs_behind_the_decode`]), and only once every run was issued
/// ([`GuestImport::run`]), so a decode that answered stalled has runs behind it; they read what
/// it writes, and the driver orders them after it. A run's wait made past the decode's deadline
/// asks once (`super::wait`), and its answer, done or an error, says nothing of runs the driver
/// may still start once the decode finishes: so they are kept as runs that stalled are, held
/// until the driver answers each strip done. A pool an earlier frame stalled answers the decode's
/// wait so at once (`Surface::sync_by`), keeping nothing for this frame's landing: its runs,
/// issued behind a decode the driver may still be running, are kept here too.
fn keep_runs_behind(decoded: &Result<(), Error>, ran: &Result<(), Error>, keep: impl FnOnce()) {
    let stalled = |answer: &Result<(), Error>| matches!(answer, Err(Error::Stalled(_)));
    if stalled(ran) || stalled(decoded) {
        keep();
    }
}

/// [`write()`] and [`write_packed`], once the buffer's format is the frame's.
fn write_planes(
    frame: &Frame,
    target: ImportPlanes<'_>,
    imports: &GuestImports,
    (width, height): (u32, u32),
    decoded_now: &mut dyn FnMut(),
) -> Result<DeviceWrite, Error> {
    let format = frame.surface.format();
    let display = frame.surface.display();
    let write = match display.writes_imports(format) {
        Ok(write) => write,
        Err(why) => {
            return Ok(declined(format!(
                "the driver's video processing writes no {} import right: {why}",
                format.name()
            )));
        }
    };
    if width % 2 != 0 || height % 2 != 0 {
        return Ok(declined(format!(
            "a frame of {width}x{height}: the strips hold whole chroma rows, and radeonsi's \
             video processing wrote an odd size wrongly"
        )));
    }
    if width == 0 || height == 0 {
        return Ok(declined("an empty frame"));
    }
    let alignment = write.alignment;
    if let Some(plane) = target
        .each()
        .find(|plane| plane.bytes_per_row % alignment != 0)
    {
        return Ok(declined(format!(
            "rows of {} bytes: the driver imports rows of a multiple of {alignment} bytes alone",
            plane.bytes_per_row
        )));
    }
    let samples = (usize::try_from(width).unwrap_or(usize::MAX))
        .saturating_mul(format.first_plane_bytes_per_pixel());
    if let Some(why) = rows_declined(write, &target, samples) {
        return Ok(declined(why));
    }
    let rect = frame.rect;
    let (Ok(x), Ok(y), Ok(w), Ok(_)) = (
        i16::try_from(rect.x),
        i16::try_from(rect.y),
        u16::try_from(width),
        u16::try_from(height),
    ) else {
        return Ok(declined("a frame too large for a video-processing region"));
    };
    // The import is of the frame's size and format and the buffer's planes:
    // one buffer given frames of another size gets another, and so does
    // another buffer in the same mapping.
    let memory = target.memory;
    let import = match imports.imports.get_or_make(
        &memory.identity(),
        Variant::of(&target, format, (width, height)),
        || {
            let contexts = Some(&imports.contexts);
            GuestImport::new(
                display,
                target,
                format,
                (width, height),
                write,
                None,
                contexts,
            )
        },
        || "the buffer's mapping went while it was held".to_owned(),
    ) {
        Ok(import) => import,
        Err(why) => return Ok(declined(why)),
    };
    // The runs go to the driver right behind the decode, and the decode is
    // waited for between their issue and their wait
    // ([`runs_behind_the_decode`]).
    let deadline = wait::current(display);
    let delay = video_delay::at(Point::WriteWait);
    let (decoded, ran) = runs_behind_the_decode(
        || frame.surface.sync_by(deadline),
        |issued: &mut dyn FnMut()| {
            // The deadline as it is once the decode is told done (`Frame::leave_out`).
            let due = || wait::current(display);
            import.run(frame.surface.id(), x, y, w, (&due, delay), issued)
        },
        decoded_now,
    );
    keep_runs_behind(&decoded, &ran, || {
        let works = import.works();
        let held = Arc::clone(&import);
        let what = "a stalled write into a guest buffer";
        wait::keep_delayed(display, what, works, held, delay);
    });
    // The decode: a failure here is the frame's, as a read back's would be,
    // whatever the runs behind it wrote.
    decoded?;
    match ran {
        Ok(()) => Ok(DeviceWrite::Written),
        Err(Error::Stalled(what)) => frame.surface.stalled_if(Err(Error::Stalled(what))),
        Err(error) => Ok(declined(format!(
            "the video processing run failed: {error}"
        ))),
    }
}

impl GuestImport {
    /// `target`'s buffer imported for `format` frames of `size`, as `write`
    /// says the driver takes it, in as few strips as udmabuf's limits allow
    /// (or in `forced`, a test's), running on its size's context of
    /// `contexts`, or, without them, on a context of its own made as those
    /// are (the import check's); `Err` says why not, for the log.
    fn new(
        display: &Display,
        target: ImportPlanes<'_>,
        format: SurfaceFormat,
        (width, height): (u32, u32),
        write: ImportWrite,
        forced: Option<usize>,
        contexts: Option<&Contexts>,
    ) -> Result<Self, String> {
        let mut count = forced.unwrap_or(1);
        let strips = loop {
            match strips(display, target, format, (width, height), count, write) {
                Ok(strips) => break strips,
                Err(Cut::Refused(why)) => return Err(why),
                Err(Cut::TooLarge { why, .. }) if forced.is_some() => {
                    return Err(format!("not in {count} strips: {why}"));
                }
                Err(Cut::TooLarge {
                    pieces,
                    bytes,
                    most_pieces,
                    most_bytes,
                    why,
                }) => {
                    // Each strip as many times smaller as its pages were past
                    // the limits, one more strip at the least.
                    let times = |had: u64, most: u64| {
                        (u64::try_from(count).unwrap_or(u64::MAX).saturating_mul(had))
                            .div_ceil(most.max(1))
                            .try_into()
                            .unwrap_or(usize::MAX)
                    };
                    let next = (count + 1)
                        .max(times(pieces, most_pieces))
                        .max(times(bytes, most_bytes));
                    let most = MOST_STRIPS.min(usize::try_from(height / 2).unwrap_or(usize::MAX));
                    if next > most {
                        return Err(format!(
                            "no dma-buf of the buffer in {MOST_STRIPS} strips or fewer: {why}"
                        ));
                    }
                    count = next;
                }
            }
        };
        let made = match contexts {
            Some(contexts) => contexts.of(display, (width, height)),
            None => SharedContext::new(display, (width, height)).map(Arc::new),
        };
        let context = match made {
            Ok(made) => made,
            Err(error) => {
                destroy(display, &strips);
                return Err(format!("no video processing into the buffer: {error}"));
            }
        };
        let places: Vec<String> = (target.each())
            .map(|plane| format!("at {} in rows of {}", plane.offset, plane.bytes_per_row))
            .collect();
        log::debug!(
            "a guest buffer imported for {} frames of {width}x{height} in {} strips, its planes \
             {} of its mapping",
            format.name(),
            strips.len(),
            places.join(" and "),
        );
        Ok(Self {
            display: display.clone_ref(),
            context: Some(context),
            strips,
            running: Mutex::new(()),
        })
    }

    /// The work on its strips the GPU may be doing.
    fn works(&self) -> Vec<Work> {
        (self.strips.iter())
            .map(|strip| Work::Surface(strip.surface))
            .collect()
    }

    /// One run from `source`'s region of `width` columns and the frame's
    /// rows at (`x`, `y`) into each strip, `between` once they are all
    /// issued, then a wait for their dma-bufs' fences and their syncs, or for
    /// `source`'s where that ends once it was read ([`Display::done_once_read`]), until
    /// `due`'s deadline, asked for after `between`, the runs done no earlier than `delay` (a
    /// test's, [`Point::WriteWait`]): then
    /// the frame is in the guest's pages. Where a run's issue
    /// fails, `between` is not called and the runs issued before it are
    /// waited for all the same, its error the answer once they are done, so
    /// that a frame declined to the CPU's copy has no run of its in flight
    /// (module docs). A run past the deadline answers [`Error::Stalled`]
    /// whatever else failed; a wait's other error is the answer once every
    /// run issued is waited for.
    fn run(
        &self,
        source: ffi::VASurfaceID,
        x: i16,
        y: i16,
        width: u16,
        (due, delay): (&dyn Fn() -> MonoTime, Delay),
        between: impl FnOnce(),
    ) -> Result<(), Error> {
        let Some(shared) = &self.context else {
            return Err(Error::Unsupported("an import with no context".into()));
        };
        let _running = self.running.lock();
        let context = shared.to_issue_on(&self.display)?;
        let mut failed = None;
        let mut issued = 0;
        for strip in &self.strips {
            let issued_now = self.issue(&context, strip, source, (x, y), width);
            #[cfg(test)]
            tests::note(if issued_now.is_ok() {
                "issued"
            } else {
                "refused"
            });
            if let Err(error) = issued_now {
                failed = Some(error);
                break;
            }
            issued += 1;
        }
        drop(context);
        let issued = &self.strips[..issued];
        if failed.is_none() {
            between();
        }
        let deadline = due();
        // On i915 the runs are done as the surface they read is, and that is what they are waited
        // for by: the import's own memory may be a Vulkan device's too, whose every submission
        // names all the memory it holds, used or not, so that it counts as busy while any of the
        // process's GPU work is queued (`docs/video/bugs.md`, B107).
        if self.display.done_once_read() && !issued.is_empty() {
            let what = "a write into a guest buffer in time";
            let read = Work::Surface(source);
            let ran = wait::wait_for_delayed(&self.display, read, deadline, what, delay);
            #[cfg(test)]
            (issued.iter()).for_each(|_| tests::note("waited"));
            return match (ran, failed) {
                (Err(Error::Stalled(what)), _) => Err(Error::Stalled(what)),
                (_, Some(failed)) => Err(failed),
                (ran, None) => ran,
            };
        }
        // The runs' fences, waited for with no lock of the driver's held,
        // so that the display's other calls go on meanwhile (`fence.rs`).
        #[cfg(unix)]
        super::fence::wait_for_writes(
            &**self.display.runtime(),
            deadline,
            (issued.iter()).map(|strip| strip.dma_buf.as_fd()),
        );
        for strip in issued {
            match wait::wait_for_delayed(
                &self.display,
                Work::Surface(strip.surface),
                deadline,
                "a write into a guest buffer in time",
                delay,
            ) {
                Ok(()) => {}
                Err(Error::Stalled(what)) => return Err(Error::Stalled(what)),
                Err(error) => {
                    failed.get_or_insert(error);
                }
            }
            #[cfg(test)]
            tests::note("waited");
        }
        failed.map_or(Ok(()), Err)
    }

    /// The run into `strip` from `source`'s region of `width` columns at
    /// (`x`, `y`) and the strip's rows, issued on `context`.
    fn issue(
        &self,
        context: &Context,
        strip: &Strip,
        source: ffi::VASurfaceID,
        (x, y): (i16, i16),
        width: u16,
    ) -> Result<(), Error> {
        #[cfg(test)]
        if let Some(error) = tests::refused_issue() {
            return Err(error);
        }
        let (Some(top), Ok(rows)) = (
            i16::try_from(strip.top)
                .ok()
                .and_then(|top| y.checked_add(top)),
            u16::try_from(strip.rows),
        ) else {
            return Err(Error::Unsupported(
                "a strip past a video-processing region".into(),
            ));
        };
        let from = vpp::VARectangle {
            x,
            y: top,
            width,
            height: rows,
        };
        let to = vpp::VARectangle {
            x: 0,
            y: 0,
            width,
            height: rows,
        };
        let mut params = vpp::VAProcPipelineParameterBuffer::zeroed();
        params.surface = source;
        params.surface_region = &from;
        params.output_region = &to;
        // The same standard and range both sides: a plain copy.
        params.surface_color_standard = vpp::VAProcColorStandardBT709;
        params.output_color_standard = vpp::VAProcColorStandardBT709;
        let buffer = super::buffer::Buffer::with_value(
            &self.display,
            context.id,
            vpp::VAProcPipelineParameterBufferType,
            &params,
        )?;
        super::buffer::render_picture(&self.display, context, strip.surface, &[&[&buffer]])
    }
}

/// The display's import check's run (`super::import_check`): `source`, from its first sample,
/// written into `target` as a frame of `source`'s format and `target`'s size is, imported as
/// `write` says (in `strips` strips where given), and waited for. `Err` says why not. A run past
/// its deadline keeps its import, and the pages under it, until the GPU is done with it.
pub(crate) fn trial(
    display: &Display,
    source: &super::surface::Surface,
    target: ImportPlanes<'_>,
    write: ImportWrite,
    strips: Option<usize>,
) -> Result<(), String> {
    let (width, height) = target.size;
    let format = source.format();
    let import = GuestImport::new(
        display,
        target,
        format,
        (width, height),
        write,
        strips,
        None,
    )?;
    let Ok(columns) = u16::try_from(width) else {
        return Err("a trial too wide for a video-processing region".to_owned());
    };
    let deadline = wait::deadline(display);
    match import.run(
        source.id(),
        0,
        0,
        columns,
        (&|| deadline, Delay::none()),
        || {},
    ) {
        Ok(()) => Ok(()),
        Err(Error::Stalled(what)) => {
            let works = import.works();
            wait::keep(display, "the import check's run", works, import);
            Err(format!("the run did not finish: {what}"))
        }
        Err(error) => Err(format!("the run failed: {error}")),
    }
}

/// Why a buffer was not cut into strips: its strips' pages are more than
/// one dma-buf holds, so that more strips may fit, or it is not to be had.
enum Cut {
    TooLarge {
        pieces: u64,
        bytes: u64,
        most_pieces: u64,
        most_bytes: u64,
        why: String,
    },
    Refused(String),
}

/// `target`'s rows imported in `count` strips for `format` frames of
/// `size` (module docs): each an even number of the frame's rows, a dma-buf
/// of their rows of each plane (luma and chroma, or packed pixels), and a
/// linear VA surface over it at the buffer's own pitches, as `write` says the
/// driver takes it.
#[cfg(unix)]
fn strips(
    display: &Display,
    target: ImportPlanes<'_>,
    format: SurfaceFormat,
    (width, height): (u32, u32),
    count: usize,
    write: ImportWrite,
) -> Result<Vec<Strip>, Cut> {
    let refused = |why: &str| Cut::Refused(why.to_owned());
    let memory = target.memory;
    let first = target.first;
    let count = u32::try_from(count).map_err(|_| refused("too many strips"))?;
    let unit = if write.whole_rows {
        whole_rows_unit(
            first.bytes_per_row,
            target.chroma.as_ref().map(|chroma| chroma.bytes_per_row),
        )
    } else {
        1
    };
    let mut made: Vec<Strip> = Vec::new();
    for (top, rows) in strip_rows(height, count, unit) {
        let range = |plane: &TargetPlane, top: u32, rows: u32| {
            let at = (plane.bytes_per_row)
                .checked_mul(usize::try_from(top).ok()?)?
                .checked_add(plane.offset)?;
            Some((
                at,
                plane
                    .bytes_per_row
                    .checked_mul(usize::try_from(rows).ok()?)?,
            ))
        };
        // A chroma plane's rows are half the luma's.
        let ranges: Option<Vec<(usize, usize)>> = std::iter::once(range(&first, top, rows))
            .chain((target.chroma.as_ref()).map(|chroma| range(chroma, top / 2, rows / 2)))
            .collect();
        let Some(ranges) = ranges else {
            destroy(display, &made);
            return Err(refused("a buffer past the address space"));
        };
        let strip = match memory.dma_buf_of(&ranges) {
            Ok(dma_buf) => Strip::new(
                display,
                format,
                (width, rows),
                top,
                dma_buf,
                (first, target.chroma),
                write,
            )
            .map_err(Cut::Refused),
            Err(DmaBufError::TooLarge {
                pieces,
                bytes,
                most_pieces,
                most_bytes,
                why,
            }) => Err(Cut::TooLarge {
                pieces,
                bytes,
                most_pieces,
                most_bytes,
                why: format!("no dma-buf of the buffer: {why}"),
            }),
            Err(DmaBufError::Refused(why)) => {
                Err(Cut::Refused(format!("no dma-buf of the buffer: {why}")))
            }
        };
        match strip {
            Ok(strip) => made.push(strip),
            Err(cut) => {
                destroy(display, &made);
                return Err(cut);
            }
        }
    }
    Ok(made)
}

/// The `height` rows of an even frame in `count` strips at most, top to
/// bottom, each its first row and its rows, both even, so that every strip
/// starts on a chroma row, and a multiple of `unit`; all but the last as
/// tall.
fn strip_rows(height: u32, count: u32, unit: u32) -> impl Iterator<Item = (u32, u32)> {
    let unit = unit.max(1).next_multiple_of(2);
    let each = height
        .div_ceil(count.max(1))
        .next_multiple_of(unit)
        .max(unit);
    (0..height)
        .step_by(usize::try_from(each).unwrap_or(usize::MAX))
        .map(move |top| (top, each.min(height - top)))
}

/// The rows a strip but the last is a multiple of where the driver writes rows of whole
/// alignments ([`ImportWrite::whole_rows`]), of a luma plane of `luma` bytes a row and a 4:2:0
/// chroma plane of `chroma` (or none): rows after which a luma row starts a page again, so that
/// each strip's luma plane starts a page, as the buffer's first does; and, with a chroma plane,
/// twice the rows after which a chroma row does, as a strip's chroma starts half its luma's rows
/// in, so that each strip's chroma plane starts a page too, as the buffer's does. A strip whose
/// chroma started inside a page would lie in its dma-buf that far past the luma's pages, not
/// whole rows after the luma, and the driver would write none of the frame: at rows of 3840, 16
/// luma rows start a page again but 8 chroma rows end half a page in.
fn whole_rows_unit(luma: usize, chroma: Option<usize>) -> u32 {
    let rows = |pitch: usize| PAGE / gcd(pitch, PAGE);
    let luma = rows(luma);
    let unit = chroma.map_or(luma, |chroma| {
        let chroma = 2 * rows(chroma);
        luma / gcd(luma, chroma) * chroma
    });
    u32::try_from(unit).unwrap_or(u32::MAX)
}

/// The greatest common divisor of `a` and `b`.
pub(super) fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a.max(1)
}

/// The bytes of a page, which a dma-buf's first byte starts.
pub(super) const PAGE: usize = 4096;

/// Destroys the strips' surfaces, made on `display` and used by nothing.
fn destroy(display: &Display, strips: &[Strip]) {
    for strip in strips {
        super::readback::destroy_surface(display, strip.surface);
    }
}

/// On Windows, which makes no dma-buf: no strip is had (the display lends no import there, so
/// [`write()`] declines before it asks).
#[cfg(windows)]
fn strips(
    _display: &Display,
    _target: ImportPlanes<'_>,
    _format: SurfaceFormat,
    _size: (u32, u32),
    _count: usize,
    _write: ImportWrite,
) -> Result<Vec<Strip>, Cut> {
    Err(Cut::Refused(
        "this host makes no dma-buf of a buffer".to_owned(),
    ))
}

#[cfg(unix)]
impl Strip {
    /// A linear VA surface of `size` over `dma_buf`, the strip's rows of its
    /// planes, luma then chroma or packed pixels alone, at their pitches, as
    /// `write` says the driver takes it: each plane at its alignment from the
    /// dma-buf's first byte, and the first plane at that byte where it says
    /// whole rows; `Err` says why not.
    #[allow(clippy::too_many_arguments)]
    fn new(
        display: &Display,
        format: SurfaceFormat,
        (width, rows): (u32, u32),
        top: u32,
        dma_buf: SurfaceDmaBuf,
        (luma, chroma): (TargetPlane, Option<TargetPlane>),
        write: ImportWrite,
    ) -> Result<Self, String> {
        let past = || "a buffer past 4 GiB".to_owned();
        let drm_format = match (format, chroma) {
            (SurfaceFormat::Nv12, Some(_)) => ffi::DRM_FORMAT_NV12,
            (SurfaceFormat::P010, Some(_)) => ffi::DRM_FORMAT_P010,
            (SurfaceFormat::Xyuv, None) => ffi::DRM_FORMAT_XYUV8888,
            (format, chroma) => {
                return Err(format!(
                    "no import of {} in {} planes",
                    format.name(),
                    1 + usize::from(chroma.is_some())
                ));
            }
        };
        let alignment = write.alignment;
        let planes = 1 + usize::from(chroma.is_some());
        let Some(offsets) = dma_buf.offsets.get(..planes) else {
            return Err("the host's dma-buf holds no planes".to_owned());
        };
        if offsets.iter().any(|at| at % alignment as u64 != 0) {
            let into: Vec<String> = (offsets.iter()).map(|at| (at % 4096).to_string()).collect();
            return Err(format!(
                "planes {} bytes into their first page: the driver imports planes {alignment} \
                 bytes apart alone",
                into.join(" and ")
            ));
        }
        let luma_at = offsets[0];
        if write.whole_rows && luma_at != 0 {
            return Err(format!(
                "a first plane {} bytes into its first page: the driver writes a first plane at \
                 a page's start alone, a chroma plane whole rows after it",
                luma_at % 4096
            ));
        }
        let chroma_at = offsets.get(1).copied().unwrap_or(0);
        let luma_pitch = luma.bytes_per_row as u64;
        if let Some(chroma) = chroma
            && write.whole_rows
            && (luma_pitch == 0
                || chroma.bytes_per_row != luma.bytes_per_row
                || !chroma_at.is_multiple_of(luma_pitch))
        {
            return Err(format!(
                "a chroma plane {chroma_at} bytes past the luma's first, at rows of {} bytes: the \
                 driver writes a luma plane at a page's start alone, its chroma plane whole rows \
                 after it",
                chroma.bytes_per_row
            ));
        }
        let (Ok(luma_at), Ok(chroma_at)) = (u32::try_from(luma_at), u32::try_from(chroma_at))
        else {
            return Err(past());
        };
        let pitch = |bytes: usize| u32::try_from(bytes).unwrap_or(u32::MAX);
        let chroma_pitch = chroma.map_or(0, |chroma| pitch(chroma.bytes_per_row));
        let laid = [
            (luma_at, pitch(luma.bytes_per_row)),
            (chroma_at, chroma_pitch),
        ];
        let import = Import {
            fourcc: format.fourcc(),
            rt_format: format.rt_format(),
            drm_format,
            size: (width, rows),
            fd: dma_buf.fd.as_raw_fd(),
            bytes: u32::try_from(dma_buf.size).map_err(|_| past())?,
            modifier: ffi::DRM_FORMAT_MOD_LINEAR,
            planes: &laid[..planes],
        };
        let (created, surface) = import
            .create(display)
            .map_err(|error| format!("no import of the buffer: {error}"))?;
        check("vaCreateSurfaces (a guest buffer)", created)
            .map_err(|error| format!("the driver refused the buffer: {error}"))?;
        Ok(Self {
            surface,
            top,
            rows,
            dma_buf: dma_buf.fd,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::*;
    use crate::core::device_wait::{KeptMark, Lingering, Unfinished, poll_until};
    use crate::core::runtime::{Runtime as _, StdRuntime};

    thread_local! {
        /// Set by a test: the issue of a strip's run, counted from 0 on its
        /// thread ([`RAN`]'s), that is refused.
        static REFUSED_ISSUE: Cell<Option<usize>> = const { Cell::new(None) };

        /// What [`GuestImport::run`] did on a test's thread, in order: each
        /// strip's run issued or refused, and each run waited for.
        static RAN: RefCell<Vec<&'static str>> = const { RefCell::new(Vec::new()) };
    }

    /// Notes `what` a run did, on this thread ([`RAN`]).
    pub(super) fn note(what: &'static str) {
        RAN.with_borrow_mut(|ran| ran.push(what));
    }

    /// The error of the issue about to be made, where it is the one this
    /// thread's test refuses ([`REFUSED_ISSUE`]).
    pub(super) fn refused_issue() -> Option<Error> {
        let at = RAN.with_borrow(|ran| ran.iter().filter(|&&what| what != "waited").count());
        (REFUSED_ISSUE.get() == Some(at))
            .then(|| Error::Unsupported(format!("a test refused the issue of run {at}")))
    }

    /// The table keeps the contexts of the sizes imported last, each once, the
    /// one imported longest ago pushed out past the most; the ones it keeps go
    /// as it goes.
    #[test]
    fn the_contexts_kept_are_the_sizes_imported_last_until_the_table_goes() {
        let sizes: Vec<Arc<(u32, u32)>> = (1..=6).map(|n| Arc::new((n * 16, n * 16))).collect();
        let mut kept = VecDeque::new();
        for size in &sizes[..4] {
            assert!(keep_last(&mut kept, size, KEPT_CONTEXTS).is_empty());
        }
        // The first size again: kept once, now the last imported.
        assert!(keep_last(&mut kept, &sizes[0], KEPT_CONTEXTS).is_empty());
        assert_eq!(kept.len(), KEPT_CONTEXTS);
        let gone = keep_last(&mut kept, &sizes[4], KEPT_CONTEXTS);
        assert_eq!(gone.len(), 1);
        assert!(
            Arc::ptr_eq(&gone[0], &sizes[1]),
            "the one imported longest ago"
        );
        let order: Vec<_> = kept.iter().map(|size| **size).collect();
        assert_eq!(order, [*sizes[2], *sizes[3], *sizes[0], *sizes[4]]);
        let weak = Arc::downgrade(&sizes[5]);
        assert!(keep_last(&mut kept, &sizes[5], KEPT_CONTEXTS).len() == 1);
        drop(sizes);
        assert!(weak.upgrade().is_some(), "kept past its last other holder");
        drop(kept);
        assert!(weak.upgrade().is_none(), "gone with the table");
    }

    /// Filled past its capacity, the table keeps no more than [`KEPT_CONTEXTS`]
    /// contexts: each size imported past them pushes out the one imported
    /// longest ago, and a size imported again moves to the back rather than
    /// taking a second place, as a list of the sizes in the order last imported
    /// has them.
    #[test]
    fn the_kept_contexts_never_grow_past_the_cap_and_the_oldest_goes() {
        let count = 3 * KEPT_CONTEXTS;
        let sizes: Vec<Arc<usize>> = (0..count).map(Arc::new).collect();
        // Each size in turn, every third followed by the first again.
        let order = (0..count).flat_map(|n| {
            let again = (n % 3 == 2).then_some(0);
            std::iter::once(n).chain(again)
        });
        let mut kept = VecDeque::new();
        let mut last: Vec<usize> = Vec::new();
        for (step, n) in order.enumerate() {
            let gone = keep_last(&mut kept, &sizes[n], KEPT_CONTEXTS);
            last.retain(|&other| other != n);
            last.push(n);
            let over = last.len().saturating_sub(KEPT_CONTEXTS);
            let want_gone: Vec<usize> = last.drain(..over).collect();
            assert!(
                kept.len() <= KEPT_CONTEXTS,
                "step {step}: {} kept",
                kept.len()
            );
            let gone: Vec<usize> = gone.iter().map(|size| **size).collect();
            assert_eq!(gone, want_gone, "step {step}: the ones gone");
            let held: Vec<usize> = kept.iter().map(|size| **size).collect();
            assert_eq!(
                held, last,
                "step {step}: the ones kept, the last at the back"
            );
        }
        assert_eq!(kept.len(), KEPT_CONTEXTS, "filled");
    }

    /// Strips cover the frame's rows once, top to bottom, each starting and
    /// ending on a chroma row, no more of them than asked for
    #[test]
    fn strips_cover_the_rows_once_on_chroma_rows() {
        for height in [2, 16, 360, 720, 1080, 2160, 4352] {
            for count in 1..=40 {
                for unit in [1, 2, 16, 32, 64] {
                    let strips: Vec<_> = strip_rows(height, count, unit).collect();
                    assert!(strips.len() <= count as usize, "{height} in {count}");
                    let mut next = 0;
                    for (top, rows) in strips {
                        assert_eq!(top, next);
                        assert!(
                            top % 2 == 0 && rows % 2 == 0 && rows > 0,
                            "{height} in {count}"
                        );
                        assert_eq!(top % unit, 0, "{height} in {count} of {unit}");
                        next = top + rows;
                    }
                    assert_eq!(next, height);
                }
            }
        }
        assert_eq!(
            strip_rows(2160, 7, 1).collect::<Vec<_>>(),
            [
                (0, 310),
                (310, 310),
                (620, 310),
                (930, 310),
                (1240, 310),
                (1550, 310),
                (1860, 300)
            ]
        );
    }

    /// With rows of whole alignments, a strip's luma rows start a page wherever the buffer's
    /// first does: its rows a multiple of those after which a row of `pitch` bytes starts one.
    #[test]
    fn strips_of_whole_rows_start_their_luma_rows_at_a_page() {
        for pitch in [1920, 2048, 2176, 3840, 3904, 7680, 1344] {
            let unit = u32::try_from(PAGE / gcd(pitch, PAGE)).unwrap();
            for count in 1..=8 {
                for (top, _) in strip_rows(2160, count, unit) {
                    assert_eq!(top as usize * pitch % PAGE, 0, "rows of {pitch} in {count}");
                }
            }
        }
        assert_eq!(gcd(3840, PAGE), 256);
        assert_eq!(gcd(1344, PAGE), 64);
    }

    /// A driver that writes rows of whole alignments alone (iHD's) is given rows of samples that
    /// are not whole alignments only in a target whose rows' padding no one reads, and only where
    /// each plane's pitch holds a row written out to its next alignment ([`rows_declined`]): a
    /// guest's buffer is declined them, the GPU copier's scratch and the XYUV route's take them.
    /// Rows of whole alignments, and a driver that writes any rows, go into either.
    #[test]
    fn rows_written_out_to_whole_alignments_go_only_into_padding_no_one_reads() {
        use crate::core::device_memory::{HostView, MemoryIdentity, MemoryLife};
        use crate::core::fourcc::FourCc;
        use crate::core::surfaces::{PlaneLayout, SurfaceError, SurfaceLayout};

        struct Bytes(MemoryLife, usize);
        impl DeviceMemory for Bytes {
            fn identity(&self) -> MemoryIdentity {
                self.0.identity()
            }
            fn length(&self) -> usize {
                self.1
            }

            fn pinnable_view(&self) -> Result<HostView, SurfaceError> {
                self.host_view()
            }
        }
        let memory = Bytes(MemoryLife::new(), 1 << 23);
        // A 1366x766 picture's 4:2:0 planes at one pitch, the chroma's whole rows after the
        // luma's, as the GPU copier lays out its scratch.
        let nv12 = |format: &[u8; 4], pitch: usize| SurfaceLayout {
            pixel_format: FourCc::new(*format),
            width: 1366,
            height: 766,
            planes: vec![
                PlaneLayout {
                    offset: 0,
                    bytes_per_row: pitch,
                    width: 1366,
                    height: 766,
                },
                PlaneLayout {
                    offset: pitch * 766,
                    bytes_per_row: pitch,
                    width: 683,
                    height: 383,
                },
            ],
            bytes_per_row: 0,
        };
        let target = |format: &[u8; 4], pitch: usize| {
            GuestTarget::new(&nv12(format, pitch), &memory).expect("a target")
        };
        let whole_rows = ImportWrite {
            alignment: 64,
            whole_rows: true,
        };
        let declined = |write: ImportWrite, target: &GuestTarget<'_>, samples: usize| {
            rows_declined(write, &ImportPlanes::from(target), samples)
        };
        let guests = "rows of 1366 bytes of samples: the driver writes rows of whole 64 bytes \
                      alone";

        // A guest's buffer: the padding is the guest's to read.
        assert_eq!(
            declined(whole_rows, &target(b"420v", 1536), 1366).as_deref(),
            Some(guests)
        );
        // The host's scratch at the GPU copier's pitch, the even width's bytes rounded up to 256:
        // rows written out to 1408 bytes fit, 8-bit and 10-bit.
        let scratch = target(b"420v", 1536).with_padding_unobserved();
        assert_eq!(declined(whole_rows, &scratch, 1366), None);
        let scratch_10 = target(b"x420", 3072).with_padding_unobserved();
        assert_eq!(declined(whole_rows, &scratch_10, 2732), None);
        // A pitch that holds the samples and not the row written out past them.
        let narrow = target(b"420v", 1376).with_padding_unobserved();
        assert_eq!(declined(whole_rows, &narrow, 1366).as_deref(), Some(guests));
        // Rows of whole alignments, and a driver that writes any rows: anywhere.
        assert_eq!(declined(whole_rows, &target(b"420v", 1536), 1344), None);
        assert_eq!(
            declined(ImportWrite::at(64), &target(b"420v", 1536), 1366),
            None
        );

        // XYUV's packed pixels, four bytes each: 5464 bytes a row, written out to 5504.
        let packed = |pitch: usize| PackedTarget::new(&memory, 0, pitch, (1366, 766)).expect("one");
        let packed_declined = |target: &PackedTarget<'_>| {
            rows_declined(whole_rows, &ImportPlanes::from(target), 1366 * 4)
        };
        assert!(packed_declined(&packed(5632)).is_some());
        assert_eq!(
            packed_declined(&packed(5632).with_padding_unobserved()),
            None
        );
        assert!(packed_declined(&packed(5480).with_padding_unobserved()).is_some());
    }

    /// Where the driver writes rows of whole alignments, every strip of a 4:2:0 frame starts its
    /// chroma plane's rows at a page as well as its luma's ([`whole_rows_unit`]), at the pitches
    /// a guest's buffers have, in any count of strips; at rows of 3840 that takes 32 rows, where
    /// the luma alone takes 16.
    #[test]
    fn strips_of_whole_rows_start_their_chroma_rows_at_a_page_too() {
        for pitch in [1920, 2048, 2176, 2560, 3840, 3904, 4096, 7680, 1344] {
            let unit = whole_rows_unit(pitch, Some(pitch));
            for count in 1..=8 {
                for height in [1080, 2160, 4320] {
                    for (top, rows) in strip_rows(height, count, unit) {
                        let what = format!("rows of {pitch} in {count} strips of {height}");
                        assert_eq!(top as usize * pitch % PAGE, 0, "{what}: luma at {top}");
                        assert_eq!(
                            top as usize / 2 * pitch % PAGE,
                            0,
                            "{what}: chroma at {top}"
                        );
                        assert_eq!(rows % 2, 0, "{what}: whole chroma rows");
                    }
                }
            }
        }
        assert_eq!(whole_rows_unit(3840, None), 16);
        assert_eq!(whole_rows_unit(3840, Some(3840)), 32);
        assert_eq!(whole_rows_unit(4096, Some(4096)), 2);
    }

    /// A frame's runs are issued right behind its decode ([`runs_behind_the_decode`]): the runs'
    /// issue, then the wait for the decode, then the word that the decode is done, then the runs'
    /// wait. A decode that failed is copied all the same, with no word, and its error is the
    /// frame's; where no run is issued, the decode is not waited for.
    #[test]
    fn a_frames_runs_are_issued_before_its_decode_is_waited_for() {
        use std::cell::RefCell;

        let calls = RefCell::new(Vec::new());
        let note = |what: &'static str| calls.borrow_mut().push(what);
        let run = |issued: &mut dyn FnMut()| {
            note("runs issued");
            issued();
            note("runs waited for");
            7
        };
        let mut told = || note("decoded now");
        let (decoded, ran) = runs_behind_the_decode(
            || {
                note("decode waited for");
                Ok(())
            },
            run,
            &mut told,
        );
        assert!(decoded.is_ok());
        assert_eq!(ran, 7);
        assert_eq!(
            *calls.borrow(),
            [
                "runs issued",
                "decode waited for",
                "decoded now",
                "runs waited for"
            ]
        );
        calls.borrow_mut().clear();
        let (decoded, ran) = runs_behind_the_decode(
            || {
                note("decode waited for");
                Err(Error::Unsupported("the decode failed".into()))
            },
            run,
            &mut told,
        );
        assert!(decoded.is_err());
        assert_eq!(ran, 7);
        assert_eq!(
            *calls.borrow(),
            ["runs issued", "decode waited for", "runs waited for"]
        );
        calls.borrow_mut().clear();
        let (decoded, ran) = runs_behind_the_decode(
            || {
                note("decode waited for");
                Ok(())
            },
            |_: &mut dyn FnMut()| {
                note("no run issued");
                8
            },
            &mut told,
        );
        assert!(decoded.is_ok());
        assert_eq!(ran, 8);
        assert_eq!(*calls.borrow(), ["no run issued"]);
    }

    /// Work a test keeps in place of a frame's import ([`keep_runs_behind`]): done once its flag
    /// is set, and, as the import's kept runs (`wait::keep_delayed`), work that may write what its
    /// keeper was lent.
    struct Runs(Arc<AtomicBool>);

    impl Unfinished for Runs {
        fn finished(&mut self) -> bool {
            self.0.load(Ordering::SeqCst)
        }
    }

    /// Waits up to 5 s of real time for `ready`.
    fn eventually(mut ready: impl FnMut() -> bool) -> bool {
        let real = StdRuntime;
        let deadline = real.deadline_in(std::time::Duration::from_secs(5));
        poll_until(&real, deadline, || ready().then_some(())).is_some()
    }

    /// The error of a run's wait the driver answered failed, not stalled.
    fn failed_wait() -> Result<(), Error> {
        Err(Error::Va {
            call: "vaSyncSurface2",
            // `VA_STATUS_ERROR_OPERATION_FAILED`.
            status: 0x01,
            message: "operation failed".into(),
        })
    }

    /// What a frame's write keeps on `lingering` of its runs, every one issued, under a mark taken
    /// before it, as a landing's: its decode's wait answering `decoded`, and its runs' `ran`.
    /// Answers the mark, how many times the runs were kept, and the flag that finishes them.
    fn written(
        lingering: &Lingering,
        decoded: Result<(), Error>,
        ran: Result<(), Error>,
    ) -> (KeptMark, usize, Arc<AtomicBool>) {
        let mark = KeptMark::here();
        let done = Arc::new(AtomicBool::new(false));
        let mut kept = 0;
        let (decoded, ran) = runs_behind_the_decode(
            || decoded,
            |issued: &mut dyn FnMut()| {
                issued();
                ran
            },
            &mut || {},
        );
        keep_runs_behind(&decoded, &ran, || {
            kept += 1;
            let runs = Box::new(Runs(Arc::clone(&done)));
            lingering.keep("a stalled write into a guest buffer", runs);
        });
        (mark, kept, done)
    }

    /// A frame's runs, issued behind a decode whose wait answered stalled, are kept once whatever
    /// their own wait answered: done, a plain error, or stalled too ([`keep_runs_behind`]); the
    /// landing's mark holds them until they are let go. A decode that answered, done or failed,
    /// with its runs done, keeps nothing.
    #[test]
    fn runs_issued_behind_a_stalled_decode_are_kept_whatever_their_wait_answers() {
        let runtime = StdRuntime::shared();
        let lingering = Lingering::new(&runtime);
        let answers = [
            ("done", Ok(())),
            ("a plain error", failed_wait()),
            (
                "stalled too",
                Err(Error::Stalled("a write into a guest buffer in time".into())),
            ),
        ];
        for (answered, ran) in answers {
            let decoded = Err(Error::Stalled("a decode in time".into()));
            let (mark, kept, done) = written(&lingering, decoded, ran);
            assert_eq!(kept, 1, "runs that answered {answered}: kept once");
            assert!(
                lingering.holds_since(mark),
                "runs that answered {answered}: held"
            );
            done.store(true, Ordering::SeqCst);
            assert!(
                eventually(|| !lingering.holds_since(mark)),
                "runs that answered {answered}: let go once done"
            );
        }
        for (case, decoded) in [
            ("a decode done", Ok(())),
            ("a failed decode", failed_wait()),
        ] {
            let (mark, kept, _) = written(&lingering, decoded, Ok(()));
            assert_eq!(kept, 0, "{case}, its runs done: nothing kept");
            assert!(!lingering.holds_since(mark), "{case}: nothing held");
        }
        assert!(eventually(|| lingering.count() == 0));
    }

    /// The mistake this pins: a frame whose pool an earlier frame had stalled answered its
    /// decode's wait at once (`Surface::sync_by`), and its runs, issued behind a decode the driver
    /// was given before the stall, were kept only where their own wait answered stalled. The pool
    /// was kept by the earlier frame, before this frame's landing took its mark, so the landing
    /// found nothing kept for it, held or not, and failed at once while those runs could still
    /// write the guest's buffer. They are kept now whatever their wait answered, and the
    /// landing's mark holds them until they are let go.
    #[test]
    fn runs_behind_a_decode_whose_pool_an_earlier_frame_stalled_are_kept() {
        let runtime = StdRuntime::shared();
        let lingering = Lingering::new(&runtime);
        // The earlier frame's stall keeps the pool, before the later frame's mark: held here,
        // so that only what the later frame keeps can hold its mark.
        let pool_done = Arc::new(AtomicBool::new(false));
        let pool = Box::new(Runs(Arc::clone(&pool_done)));
        lingering.keep("a stalled decoder's NV12 1920x1088 surfaces", pool);
        let earlier = "a decode in time, of an earlier frame of the pool";
        for (answered, ran) in [("done", Ok(())), ("a plain error", failed_wait())] {
            let decoded = Err(Error::Stalled(earlier.into()));
            let (mark, kept, done) = written(&lingering, decoded, ran);
            assert_eq!(kept, 1, "runs that answered {answered}: kept");
            assert!(
                lingering.holds_since(mark),
                "runs that answered {answered}: the later frame's landing is held"
            );
            done.store(true, Ordering::SeqCst);
            assert!(
                eventually(|| !lingering.holds_since(mark)),
                "runs that answered {answered}: let go once done"
            );
        }
        pool_done.store(true, Ordering::SeqCst);
        assert!(eventually(|| lingering.count() == 0));
    }

    /// A frame's runs, issued right behind its decode with no wait between them
    /// ([`write`]), write what the read back of the same frame copies once its
    /// decode is done: the driver orders a run that reads a surface after the
    /// decode that writes it. Each picture of a 4K H.264 stream with no
    /// reordering, written as soon as its decode is issued, into one target the
    /// earlier pictures' import is kept for, so that nothing comes between the
    /// two but the run's issue; at least one decode must still be running as its
    /// runs are issued, or the order went untested.
    #[test]
    #[cfg(unix)]
    #[ignore = "needs a VA-API driver that decodes H.264 at 4K, on its GPU: run on a VA-API host"]
    fn runs_issued_right_behind_a_decode_write_what_it_decoded() {
        use super::super::frame::{GuestWrites, PlaneRows};
        use super::super::import_check::TrialMemory;
        use super::super::teardown::{SIZE, Stream, display};
        use crate::core::fourcc::FourCc;
        use crate::core::surfaces::{PlaneLayout, SurfaceLayout};

        let display = display();
        let Some(stream) = Stream::new(&display) else {
            return;
        };
        let mut decoder = stream.decoder(&display);
        let writes = GuestWrites::new(&display);
        let (width, height) = (SIZE.0 as usize, SIZE.1 as usize);
        // Rows of 3840 bytes, a multiple of every alignment a driver's imports
        // take, and the chroma plane at a page, whole rows after the luma.
        let pitch = width;
        let chroma_at = pitch * height;
        let size = (chroma_at + pitch * height / 2).next_multiple_of(PAGE);
        let plane = |offset: usize, w: u32, h: u32| PlaneLayout {
            offset,
            bytes_per_row: pitch,
            width: w,
            height: h,
        };
        let layout = SurfaceLayout {
            pixel_format: FourCc::new(*b"420v"),
            width: SIZE.0,
            height: SIZE.1,
            planes: vec![
                plane(0, SIZE.0, SIZE.1),
                plane(chroma_at, SIZE.0 / 2, SIZE.1 / 2),
            ],
            bytes_per_row: 0,
        };
        let memory = TrialMemory::new(size).expect("the target's memory");
        let target = GuestTarget::new(&layout, &memory).expect("a target");
        let (mut written, mut running) = (0, 0);
        let mut check = |id: usize, frame: &Frame| {
            if Work::Surface(frame.surface.id())
                .ask_now(&display)
                .is_none()
            {
                running += 1;
            }
            match frame.write_to_guest(&target, &writes).expect("the write") {
                DeviceWrite::Written => {}
                DeviceWrite::Declined(why) => panic!("picture {id} declined: {why}"),
            }
            let mut luma = vec![0; pitch * height];
            let mut chroma = vec![0; pitch * height / 2];
            (frame.read_back().expect("a read back"))
                .copy_into(
                    PlaneRows {
                        bytes: &mut luma,
                        bytes_per_row: pitch,
                        rows: height,
                        row_bytes: width,
                    },
                    PlaneRows {
                        bytes: &mut chroma,
                        bytes_per_row: pitch,
                        rows: height / 2,
                        row_bytes: width,
                    },
                )
                .expect("the CPU's copy");
            let held = memory.memory.lock();
            let bytes = held.bytes();
            let first = ((0..luma.len()).find(|&i| bytes[i] != luma[i]))
                .map(|i| ("luma", i))
                .or_else(|| {
                    ((0..chroma.len()).find(|&i| bytes[chroma_at + i] != chroma[i]))
                        .map(|i| ("chroma", i))
                });
            assert_eq!(
                first, None,
                "picture {id}: the run's byte differs from the read back's"
            );
            written += 1;
        };
        for (id, sample) in stream.samples.iter().enumerate() {
            memory.memory.lock().bytes_mut().fill(0xa5);
            let frames = decoder
                .decode(sample, u64::try_from(id).expect("an id"))
                .expect("a decode");
            for frame in &frames {
                check(id, frame);
            }
        }
        for frame in &decoder.flush().expect("a flush") {
            check(stream.samples.len(), frame);
        }
        assert_eq!(written, stream.samples.len(), "every picture written");
        assert!(
            running > 0,
            "no decode was still running as its runs were issued"
        );
        eprintln!("{written} pictures written, {running} of them behind a decode still running");
    }

    /// The imports of one frame size run on one context, made on no surface,
    /// which is kept past the last of them for the size's next import, until as
    /// many other sizes as are kept push it out, and another size's on another:
    /// each import's run writes what its frame decoded, on a kept context as
    /// well. Prints the process's GPU memory, as the driver's fdinfo counts
    /// it, as the kept contexts were made and as they went.
    #[test]
    #[cfg(unix)]
    #[ignore = "needs a VA-API driver that decodes H.264 at 4K, on its GPU: run on a VA-API host"]
    fn the_imports_of_a_size_share_a_context_that_goes_with_the_last() {
        use super::super::frame::PlaneRows;
        use super::super::import_check::TrialMemory;
        use super::super::teardown::{SIZE, Stream, display};
        use crate::core::fourcc::FourCc;
        use crate::core::surfaces::{PlaneLayout, SurfaceLayout};

        let display = display();
        let Some(stream) = Stream::new(&display) else {
            return;
        };
        let mut decoder = stream.decoder(&display);
        let mut frames = Vec::new();
        for (id, sample) in stream.samples.iter().enumerate() {
            frames = decoder
                .decode(sample, u64::try_from(id).expect("an id"))
                .expect("a decode");
            if !frames.is_empty() {
                break;
            }
        }
        let frame = frames.first().expect("a decoded frame");
        let format = frame.surface.format();
        let write = display.writes_imports(format).expect("imports written");
        // The frame's samples, read back by the CPU: rows of the frame's width.
        let (width, height) = (SIZE.0 as usize, SIZE.1 as usize);
        let mut luma = vec![0; width * height];
        let mut chroma = vec![0; width * height / 2];
        (frame.read_back().expect("a read back"))
            .copy_into(
                PlaneRows {
                    bytes: &mut luma,
                    bytes_per_row: width,
                    rows: height,
                    row_bytes: width,
                },
                PlaneRows {
                    bytes: &mut chroma,
                    bytes_per_row: width,
                    rows: height / 2,
                    row_bytes: width,
                },
            )
            .expect("the CPU's copy");
        // Buffers of rows of 3840 bytes, a multiple of every alignment a
        // driver's imports take, their chroma plane at a page, whole rows after
        // the luma: of the frame's size, or of 2048x1152 from its first sample.
        let pitch = width;
        let buffer = |(w, h): (u32, u32)| {
            let chroma_at = pitch * h as usize;
            let plane = |offset: usize, w: u32, h: u32| PlaneLayout {
                offset,
                bytes_per_row: pitch,
                width: w,
                height: h,
            };
            let layout = SurfaceLayout {
                pixel_format: FourCc::new(*b"420v"),
                width: w,
                height: h,
                planes: vec![plane(0, w, h), plane(chroma_at, w / 2, h / 2)],
                bytes_per_row: 0,
            };
            let size = (chroma_at + pitch * h as usize / 2).next_multiple_of(PAGE);
            (layout, TrialMemory::new(size).expect("a buffer's memory"))
        };
        let contexts = Contexts::default();
        let import = |(layout, memory): &(SurfaceLayout, TrialMemory)| {
            let target = GuestTarget::new(layout, memory).expect("a target");
            let size = (layout.width, layout.height);
            GuestImport::new(
                &display,
                ImportPlanes::from(&target),
                format,
                size,
                write,
                None,
                Some(&contexts),
            )
            .expect("an import")
        };
        // Its run from the frame's first sample, and its bytes against the
        // read back's.
        let check = |what: &str,
                     import: &GuestImport,
                     (layout, memory): &(SurfaceLayout, TrialMemory)| {
            memory.memory.lock().bytes_mut().fill(0xa5);
            let (x, y) = (
                i16::try_from(frame.rect.x).expect("x"),
                i16::try_from(frame.rect.y).expect("y"),
            );
            let columns = u16::try_from(layout.width).expect("columns");
            let deadline = wait::deadline(&display);
            (import.run(
                frame.surface.id(),
                x,
                y,
                columns,
                (&|| deadline, Delay::none()),
                || {},
            ))
            .unwrap_or_else(|error| panic!("{what}: the run: {error}"));
            let (w, h) = (layout.width as usize, layout.height as usize);
            let chroma_at = pitch * h;
            let held = memory.memory.lock();
            let bytes = held.bytes();
            let first = (0..h)
                .flat_map(|row| (0..w).map(move |column| (row, column)))
                .find(|&(row, column)| bytes[row * pitch + column] != luma[row * width + column])
                .map(|at| ("luma", at))
                .or_else(|| {
                    (0..h / 2)
                        .flat_map(|row| (0..w).map(move |column| (row, column)))
                        .find(|&(row, column)| {
                            bytes[chroma_at + row * pitch + column] != chroma[row * width + column]
                        })
                        .map(|at| ("chroma", at))
                });
            assert_eq!(
                first, None,
                "{what}: the run's byte differs from the read back's"
            );
        };
        let (a, b, c) = (buffer(SIZE), buffer(SIZE), buffer((2048, 1152)));
        let (ia, ib) = (import(&a), import(&b));
        let shared = |one: &GuestImport, other: &GuestImport| {
            Arc::ptr_eq(
                one.context.as_ref().expect("a context"),
                other.context.as_ref().expect("a context"),
            )
        };
        assert!(shared(&ia, &ib), "two imports of a size share its context");
        assert_eq!(contexts.held(), 1);
        let ic = import(&c);
        assert!(!shared(&ia, &ic), "another size runs on another context");
        assert_eq!(contexts.held(), 2);
        check("the first import", &ia, &a);
        check("the second import of its size", &ib, &b);
        check("the other size's import", &ic, &c);
        let first = Arc::clone(ia.context.as_ref().expect("a context"));
        drop((ia, ib));
        assert_eq!(
            contexts.held(),
            2,
            "the size's context kept past its last import"
        );
        let again = import(&a);
        assert!(
            Arc::ptr_eq(again.context.as_ref().expect("a context"), &first),
            "the size's next import takes its kept context"
        );
        check("an import on the size's kept context", &again, &a);
        // Its run meets a reset of the GPU (`super::losses`), and the next runs on another context.
        super::super::losses::tests::lose_at_the_next_picture();
        let columns = u16::try_from(frame.rect.width).expect("columns");
        let due = || wait::deadline(&display);
        let met = again.run(
            frame.surface.id(),
            0,
            0,
            columns,
            (&due, Delay::none()),
            || {},
        );
        assert!(matches!(met, Err(Error::Va { .. })), "{met:?}");
        check("an import whose context was lost", &again, &a);
        drop((again, first));
        let before = drm_memory();
        // Imports of as many other sizes as are kept push the size's context out.
        let others: Vec<_> = (1..=KEPT_CONTEXTS)
            .map(|n| buffer((1024 + 64 * n as u32, 576)))
            .collect();
        let imported: Vec<_> = others.iter().map(&import).collect();
        for (import, buffer) in imported.iter().zip(&others) {
            check("another size's import", import, buffer);
        }
        assert_eq!(
            contexts.held(),
            KEPT_CONTEXTS + 1,
            "the other size's import still holds its own, and the first size's went"
        );
        drop(imported);
        assert_eq!(
            contexts.held(),
            KEPT_CONTEXTS + 1,
            "the sizes imported last, and the other size's held by its import"
        );
        // What the process's GPU memory grew by, as the driver's fdinfo counts it, with the four
        // sizes' contexts kept, each run once, and their imports gone; what it fell by as the
        // table went, and the four kept contexts with it, the other size's still held by its
        // import; and what it fell by as that import and its context went.
        let kept = drm_memory();
        drop(contexts);
        let table_gone = drm_memory();
        drop(ic);
        let none = drm_memory();
        for (key, bytes) in &kept {
            let at = |memory: &std::collections::BTreeMap<String, u64>| {
                i128::from(memory.get(key).copied().unwrap_or(0))
            };
            eprintln!(
                "{KEPT_CONTEXTS} kept contexts: {key} grew {} KiB, fell {} KiB as they went, then \
                 {} KiB as the other size's import and context went",
                i128::from(*bytes) - at(&before),
                i128::from(*bytes) - at(&table_gone),
                at(&table_gone) - at(&none)
            );
        }
    }

    /// The process's GPU memory as each DRM client's fdinfo counts it, in KiB by key
    /// (`drm-total-*`, `drm-resident-*`), each client once.
    #[cfg(unix)]
    fn drm_memory() -> std::collections::BTreeMap<String, u64> {
        let mut clients = std::collections::BTreeSet::new();
        let mut sums = std::collections::BTreeMap::new();
        for entry in std::fs::read_dir("/proc/self/fdinfo")
            .into_iter()
            .flatten()
            .flatten()
        {
            let Ok(info) = std::fs::read_to_string(entry.path()) else {
                continue;
            };
            let field = |name: &str| {
                info.lines()
                    .find_map(|line| line.strip_prefix(name))
                    .map(|value| value.trim().to_owned())
            };
            let Some(client) = field("drm-client-id:") else {
                continue;
            };
            if !clients.insert(client) {
                continue;
            }
            for line in info.lines() {
                let Some((key, value)) = line.split_once(':') else {
                    continue;
                };
                if !(key.starts_with("drm-total-") || key.starts_with("drm-resident-")) {
                    continue;
                }
                let kib = value
                    .trim()
                    .strip_suffix(" KiB")
                    .and_then(|n| n.parse::<u64>().ok());
                if let Some(kib) = kib {
                    *sums.entry(key.to_owned()).or_insert(0) += kib;
                }
            }
        }
        sums
    }

    /// A frame whose run into its second strip fails to issue is declined to
    /// the CPU's copy only once the run into its first, issued before it, is
    /// done ([`GuestImport::run`]): that run's wait comes before the decline,
    /// which gives the issue's error, and the decode is not told done.
    #[test]
    #[cfg(unix)]
    #[ignore = "needs a VA-API driver that decodes H.264 at 4K, on its GPU: run on a VA-API host"]
    fn a_run_that_fails_to_issue_is_declined_once_the_runs_before_it_are_done() {
        use super::super::import_check::TrialMemory;
        use super::super::teardown::{SIZE, Stream, display};
        use crate::core::fourcc::FourCc;
        use crate::core::surfaces::{PlaneLayout, SurfaceLayout};

        let display = display();
        let Some(stream) = Stream::new(&display) else {
            return;
        };
        let mut decoder = stream.decoder(&display);
        let mut frames = Vec::new();
        for (id, sample) in stream.samples.iter().enumerate() {
            frames = decoder
                .decode(sample, u64::try_from(id).expect("an id"))
                .expect("a decode");
            if !frames.is_empty() {
                break;
            }
        }
        let frame = frames.first().expect("a decoded frame");
        let format = frame.surface.format();
        let import_write = display.writes_imports(format).expect("imports written");
        // Rows of 3840 bytes, a multiple of every alignment a driver's imports
        // take, and the chroma plane at a page, whole rows after the luma.
        let pitch = SIZE.0 as usize;
        let chroma_at = pitch * SIZE.1 as usize;
        let plane = |offset: usize, w: u32, h: u32| PlaneLayout {
            offset,
            bytes_per_row: pitch,
            width: w,
            height: h,
        };
        let layout = SurfaceLayout {
            pixel_format: FourCc::new(*b"420v"),
            width: SIZE.0,
            height: SIZE.1,
            planes: vec![
                plane(0, SIZE.0, SIZE.1),
                plane(chroma_at, SIZE.0 / 2, SIZE.1 / 2),
            ],
            bytes_per_row: 0,
        };
        let size = (chroma_at + pitch * SIZE.1 as usize / 2).next_multiple_of(PAGE);
        let memory = TrialMemory::new(size).expect("the target's memory");
        let target = GuestTarget::new(&layout, &memory).expect("a target");
        // The buffer's import in two strips, made before the write asks for it.
        let imports = imports(&display);
        let planes = ImportPlanes::from(&target);
        let import = (imports.imports.get_or_make(
            &memory.identity(),
            Variant::of(&planes, format, SIZE),
            || {
                let contexts = Some(&imports.contexts);
                GuestImport::new(
                    &display,
                    planes,
                    format,
                    SIZE,
                    import_write,
                    Some(2),
                    contexts,
                )
            },
            || "the buffer's mapping went".to_owned(),
        ))
        .expect("an import in two strips");
        assert_eq!(import.strips.len(), 2, "strips");
        let first = Work::Surface(import.strips[0].surface);
        drop(import);
        REFUSED_ISSUE.set(Some(1));
        RAN.with_borrow_mut(Vec::clear);
        let mut told = false;
        let wrote = write(frame, &target, &imports, SIZE, &mut || told = true);
        let done = first.ask_now(&display);
        REFUSED_ISSUE.set(None);
        match wrote.expect("an answer") {
            DeviceWrite::Declined(why) => assert!(
                why.contains("a test refused the issue of run 1"),
                "declined: {why}"
            ),
            DeviceWrite::Written => panic!("written, its second strip's run refused"),
        }
        assert_eq!(
            RAN.with_borrow(Vec::clone),
            ["issued", "refused", "waited"],
            "the first strip's run waited for before the decline"
        );
        assert_eq!(
            done,
            Some(ffi::VA_STATUS_SUCCESS),
            "the first strip's run done at the decline"
        );
        assert!(!told, "the decode told done with a run refused");
    }
}
