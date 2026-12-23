//! A decode session's pictures copied by the runtime device's GPU into their outputs' device
//! caches, on Linux ([`ScratchCopier`], the copier of `fill::DeviceFills`: the second way a
//! picture lands, in `super`'s module doc), where the driver's video processing declined to
//! write the picture into its cache in place: radeonsi imports no plane off a multiple of 256
//! bytes of its memory, as CoreVideo lays its planes 32 bytes into their surface, and the RX 550's
//! imports no rows narrower than its own pitch (`docs/video/devices.md`, "Output layouts"). And
//! a VideoToolbox decoder's 4:2:0 pictures copied so into the surface an arm64 guest lent
//! ([`GpuCopier::copy_into_lent`], `VaGuestDecoder`), where the driver declined to write the
//! surface in place: iHD writes no rows that are not whole 64 bytes, a 1366-wide picture's
//! among them, nor a plane off its dma-buf's first byte.
//!
//! - **A surface the guest lent** is written through a Shared buffer of the device's over its
//!   pages, its first byte the surface's (`GuestOutput::buffer_on_ask`, which `vt` makes), made
//!   once a picture of the surface needs it and kept with the surface's view. Its planes take the rows the CPU's copy writes into
//!   them (`VaGuestDecoder`'s third way, `ReadBack::copy_into`): each plane's crop, the chroma's
//!   of its pairs, and no coded row below it ([`lent_planes`]). Each picture copied so is counted
//!   as a VideoToolbox picture the GPU copied (`vt::GPU_COPIED`, with its KiB,
//!   `vt::GPU_COPIED_KIB`), and the decoder logs why the driver declined it once a reason.
//! - **The scratch** is a buffer of the session's in a dma-buf block of its own
//!   (`new_dma_buf_buffer_of_length_padding_unobserved`), the platform's, made at the session's
//!   first picture and made again for a picture of another size: the picture's luma plane from
//!   its first byte and its chroma plane right after the luma's rows, the crop's and the coded
//!   rows below it that the output's luma plane holds as far as the decoded picture has them, at
//!   one pitch, the even width's bytes rounded up to 256 (`TARGET_ALIGNMENT`), as the arm's
//!   dma-buf caches lie where the driver writes them in place. Its rows' bytes past the crop's
//!   samples are read by no one (`GuestTarget::with_padding_unobserved`), so a driver that writes
//!   rows of whole alignments alone (iHD's) writes a row whose samples are not, a 1366-wide
//!   picture's, out to its next alignment there, inside the pitch, where a guest's buffer or
//!   cache declines it. It is made as zeros, waited for, before the driver first writes it, so
//!   that the platform's fill of a new buffer's zeros, ahead of its next command buffer, comes
//!   before that write. No guest message names it and no guest maps it: it holds what the driver
//!   wrote of the session's last picture, and the host reads nothing of it but the rows the
//!   kernel copies.
//! - **A picture** is written into the scratch by its source ([`ScratchSource`]): VA-API's by the
//!   driver's video processing (the VA crate's `Frame::write_to_guest`, as the first way writes a
//!   cache, through the scratch's memory as [`CacheBytes`]; the video harness's fake arm's by its
//!   device, through the same memory), acquired (`Buffer::external_write_done`), then copied by
//!   the platform library's `videoEncodeFill` kernel (`shaders.metal`, `fill`'s) on a queue of
//!   the copier's own: one dispatch a plane, a thread a 32-bit word, each word a plain copy but
//!   the last of a row that ends inside it, a plane with no margin (`unit` 0): that word takes the
//!   row's bytes and keeps the others, by an atomic AND and OR (an NV12 picture 1366 or 854 wide,
//!   whose rows are 2 bytes past a word). Each plane's rows of the crop the CPU's copy writes
//!   (`ReadBack::copy_into`), and below them the coded rows the plane holds that the scratch
//!   has, as the CPU's copy of a coded picture writes them (`ReadBack::copy_coded_into`), are
//!   copied into the plane's cache at its own first byte and pitch, and nothing else of the
//!   cache; then the copy is waited for. A picture is copied so only where that crop fills the
//!   planes' rows, every byte of them that the CPU's copy and its staging's copy into the cache
//!   write, a blit of each row's bytes: so the cache holds the same bytes either way.
//! - **Refusals** ([`DeviceWrite::Declined`]) come before anything is written into the cache, and
//!   the picture is copied by the CPU: an x86-64 guest's plane in its pages or in its cache's
//!   surface, a lent surface of other than two planes or with no buffer over it, a
//!   crop that does not fill the planes' rows, a first byte or pitch off a 32-bit word, a last
//!   row whose last word ends past the buffer, the driver's video processing's decline of the
//!   scratch, a submission refused.
//!   The device's or the driver's refusal to make the scratch, and the device's of the kernel's
//!   pipeline, are not tried again in the session. The platform's refusal of a command of the
//!   scratch's zero fill (`gather::zero_fill`) declines that picture alone: no scratch is kept,
//!   and the next picture's copy makes one again.
//! - **A copy that failed once submitted** fails its picture, with no copy of the CPU's into the
//!   planes the GPU may write still. Where its wait returned and it ended in an error, the GPU is
//!   done with it: the next picture's copy takes its scratch and arguments again; on the rt
//!   platform a lost device ends a copy so. Where its wait failed, or returned with the copy
//!   unfinished (on the rt platform none fails, and only a wait rt refuses returns so:
//!   `video_host::OutOfUse`), the GPU may run it still, reading the scratch and the kernel's
//!   arguments, and writing the picture's planes. The copy is kept on `Lingering` until its
//!   command buffer ends, as the driver's work past its deadline is, so that a picture's failure
//!   waits for it as for that work: a VideoToolbox decode's answer, and its surface's return to
//!   the guest (`vt`'s `answered_once_written`), and a landing's failure and its decode's signal
//!   (`video_host`'s `hold_stalled_landing`), each up to its hold, the process dying past it. Its
//!   scratch and arguments are kept out of use while the session lives, and the next picture's
//!   copy makes new ones. One copy's are kept at most: at a second such copy, the session's GPU
//!   copies end, that copy's scratch and arguments kept where they lie, the ending counted
//!   ([`ENDED_CODE`]) and logged once a kind, and the session's later pictures are declined, so
//!   the CPU copies them. A GPU that keeps failing so holds two scratches a session, not one more
//!   a picture.
//!
//! Each picture copied into caches is counted ([`COPIED_CODE`]), with the KiB of its planes' rows
//! copied ([`COPIED_KIB_CODE`]): a GPU pass a picture that a Mac, whose decoder writes the guest's
//! surface, does not make. Each session logs at its end how many pictures went this way, and the
//! time from the driver's write to the copy's end.

use std::sync::Arc;
use std::time::Duration;

use reims_vgpu_video::core::backend::DeviceWrite;
use reims_vgpu_video::core::device_memory::{GuestTarget, MemoryLife};
use reims_vgpu_video::core::device_wait::{Lingering, Unfinished};
use reims_vgpu_video::core::runtime::Runtime;
use reims_vgpu_video::core::surfaces::{PlaneLayout, SurfaceLayout};
use reims_vgpu_video::vaapi::{Frame, GuestWrites, TARGET_ALIGNMENT};
use reims_vgpu_vulkan::core::num::ToU64 as _;
use reims_vgpu_vulkan::core::platform::Handle as _;
use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::command::{CommandBuffer as _, CommandQueue as _};
use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
use reims_vgpu_vulkan::core::platform::types::CommandBufferStatus;
use reims_vgpu_vulkan::core::raise::OnFault;
use reims_vgpu_vulkan::core::sync::Mutex;

use super::super::gather::{Unzeroed, zero_fill};
use super::super::video_host::{BackendError, OutOfUse, OutputPlane};
use super::super::vt::{GPU_COPIED, GPU_COPIED_KIB};
use super::fill::{
    ARGUMENTS_APART, FillPlane, Pipeline, PlaneFill, Planes, Source, TILING_LINEAR, encode_planes,
};
use super::{CacheBytes, CacheMemory, CacheOf, GpuCopier, NAME, Place, STORAGE_PRIVATE};

/// The code of a picture the GPU copied from the scratch into its output's caches (the module
/// doc), counted per picture. One GPU pass a picture that a Mac does not make.
pub(crate) const COPIED_CODE: &str = "video-pictures-gpu-copied";

/// The code of the KiB of the planes' rows the GPU copied (the module doc), counted per picture.
/// One GPU pass a picture that a Mac does not make.
pub(crate) const COPIED_KIB_CODE: &str = "video-gpu-copied-kib";

/// The code of a session whose GPU copies ended at a second copy whose wait failed (the module
/// doc), counted per session. A failure path.
pub(crate) const ENDED_CODE: &str = "video-gpu-copies-ended";

/// How the scratch of a picture lies (module doc): its even width and height, the bytes of a
/// sample, the pitch of both planes, the chroma plane's first byte, and the bytes of both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ScratchLayout {
    width: u64,
    height: u64,
    sample: u64,
    pitch: u64,
    chroma_at: u64,
    length: u64,
}

impl ScratchLayout {
    /// The scratch of a picture of `width` by `height` at `bit_depth`; `Err` says why there is
    /// none.
    fn of(width: u32, height: u32, bit_depth: u32) -> Result<Self, String> {
        let sample = match bit_depth {
            8 => 1,
            10 => 2,
            depth => return Err(format!("a {depth}-bit picture")),
        };
        if width == 0 || height == 0 {
            return Err("an empty picture".to_owned());
        }
        let (width, height) = (u64::from(width), u64::from(height));
        let (width, height) = (width.next_multiple_of(2), height.next_multiple_of(2));
        let pitch = (width * sample).next_multiple_of(TARGET_ALIGNMENT);
        let chroma_at = pitch * height;
        Ok(Self {
            width,
            height,
            sample,
            pitch,
            chroma_at,
            length: chroma_at + pitch * (height / 2),
        })
    }

    /// The layout the driver's video processing writes the picture in, of `bit_depth`
    /// (`in_place_layout`): its even width and height, each plane at its first byte and pitch.
    fn surface(&self, bit_depth: u32) -> Result<SurfaceLayout, String> {
        let row_bytes = self.width * self.sample;
        let place = |offset: u64, width: u64, height: u64| Place {
            offset,
            bytes_per_row: self.pitch,
            row_bytes,
            width,
            height,
            rows_held: height,
        };
        super::in_place_layout(
            place(0, self.width, self.height),
            place(self.chroma_at, self.width / 2, self.height / 2),
            bit_depth,
        )
    }
}

/// The dispatches that copy a picture of `size` (its crop's luma samples), lying in a scratch
/// laid out as `scratch`, into `outputs`, its luma and chroma planes (module doc): each plane's
/// rows of the crop the CPU's copy writes, and below them the coded rows the scratch holds, as
/// many as the plane holds ([`Source::rows_held`]), bound from the scratch's plane and the output
/// plane's first bytes, with no margin, so that a row's last word keeps the bytes past the row.
/// `Err` says why none is made: a crop that does not fill the planes' rows, a plane's first byte
/// or pitch off a word, or a last row whose last word ends past the plane's buffer.
fn plane_copies(
    scratch: ScratchLayout,
    (width, height): (u64, u64),
    outputs: [Source; 2],
) -> Result<[PlaneFill; 2], String> {
    let [luma, chroma] = outputs;
    let sample = scratch.sample;
    // The CPU's copy's crop into these planes (the VA crate's `ReadBack::copy_into`): the
    // columns each plane's rows hold, a chroma row a pair for every two, and the rows each
    // holds, a chroma row for every two.
    let fit = |plane: Source| plane.row_bytes.min(plane.bytes_per_row) / sample;
    let width = width.min(fit(luma)).min((fit(chroma) & !1).max(1));
    let height = height.min(luma.height).min(chroma.height.saturating_mul(2));
    let crop = [
        (width * sample, height),
        (width.div_ceil(2) * 2 * sample, height.div_ceil(2)),
    ];
    if width > scratch.width || height > scratch.height {
        return Err(format!(
            "a crop of {width}x{height} past its scratch's {}x{}",
            scratch.width, scratch.height
        ));
    }
    let narrow = |v: u64, what: &str| u32::try_from(v).map_err(|_| format!("{what} of {v}"));
    let plane = |output: Source,
                 (row_bytes, rows): (u64, u64),
                 (from, scratch_rows): (u64, u64),
                 which: &str|
     -> Result<PlaneFill, String> {
        if row_bytes != output.row_bytes || rows != output.height || rows == 0 {
            return Err(format!(
                "a crop of {width}x{height} whose {which} rows, {rows} of {row_bytes} bytes, do \
                 not fill its plane's {} of {}",
                output.height, output.row_bytes
            ));
        }
        // The coded rows below the crop that the scratch and the plane both hold.
        let rows = output.rows_held.min(scratch_rows).max(rows);
        if !output.offset.is_multiple_of(4) || !output.bytes_per_row.is_multiple_of(4) {
            return Err(format!(
                "a {which} plane at byte {} of rows {} apart: not on words",
                output.offset, output.bytes_per_row
            ));
        }
        // The kernel writes whole words: a row's last, which may hold bytes past the row, lies in
        // the buffer.
        let end = (rows - 1)
            .checked_mul(output.bytes_per_row)
            .and_then(|last| {
                (output.offset.checked_add(last)?).checked_add(row_bytes.next_multiple_of(4))
            });
        if !end.is_some_and(|end| end <= output.length) {
            return Err(format!(
                "a {which} plane whose rows' last word ends past its buffer of {}",
                output.length
            ));
        }
        Ok(PlaneFill {
            bound: from,
            at: output.offset,
            plane: FillPlane {
                first: 0,
                source_pitch: narrow(scratch.pitch, "a pitch")?,
                row_bytes: narrow(row_bytes, "a row's bytes")?,
                rows: narrow(rows, "rows")?,
                unit: 0,
                coded_words: narrow(row_bytes.div_ceil(4), "a row's words")?,
                coded_rows: narrow(rows, "rows")?,
                pitch_words: narrow(output.bytes_per_row / 4, "a pitch's words")?,
                tiling: TILING_LINEAR,
            },
        })
    };
    Ok([
        plane(luma, crop[0], (0, scratch.height), "luma")?,
        plane(
            chroma,
            crop[1],
            (scratch.chroma_at, scratch.height / 2),
            "chroma",
        )?,
    ])
}

/// The KiB of a copy's planes' rows.
fn copied_kib(fills: &[PlaneFill; 2]) -> u64 {
    let bytes: u64 = (fills.iter())
        .map(|fill| u64::from(fill.plane.row_bytes) * u64::from(fill.plane.rows))
        .sum();
    bytes >> 10
}

/// A picture as the copier takes it (module doc): its size, depth and crop, and its write into
/// the scratch, which VA-API's driver's video processing makes ([`GpuCopier`]'s copies), and in
/// the video harness the fake arm's device.
pub(crate) trait ScratchSource {
    /// Bits a sample: 8 or 10, as the copier takes them.
    fn bit_depth(&self) -> u32;
    /// The crop's first column and row in the coded picture.
    fn crop_origin(&self) -> (u32, u32);
    /// The coded picture's width and height.
    fn coded_size(&self) -> (u32, u32);
    /// The crop's width.
    fn width(&self) -> u32;
    /// The crop's height.
    fn height(&self) -> u32;
    /// Writes the picture into `scratch`, laid out as the driver's video processing writes one
    /// (`in_place_layout`), once its decode is done, and returns once it is there;
    /// [`DeviceWrite::Declined`] with why, nothing written. `Err` where its decode failed.
    fn write_into(&self, scratch: &GuestTarget<'_>) -> Result<DeviceWrite, BackendError>;
}

/// A VA-API picture as the copier takes it: the frame, written by the driver's video processing,
/// the driver's writes of the video's memory through `imports`.
struct VaSource<'a> {
    frame: &'a Frame,
    imports: &'a GuestWrites,
}

impl ScratchSource for VaSource<'_> {
    fn bit_depth(&self) -> u32 {
        self.frame.bit_depth()
    }

    fn crop_origin(&self) -> (u32, u32) {
        self.frame.crop_origin()
    }

    fn coded_size(&self) -> (u32, u32) {
        self.frame.coded_size()
    }

    fn width(&self) -> u32 {
        self.frame.width()
    }

    fn height(&self) -> u32 {
        self.frame.height()
    }

    fn write_into(&self, scratch: &GuestTarget<'_>) -> Result<DeviceWrite, BackendError> {
        Ok(self.frame.write_to_guest(scratch, self.imports)?)
    }
}

/// A session's scratch (module doc).
struct Scratch<P: Platform> {
    layout: ScratchLayout,
    buffer: P::Buffer,
    /// Its memory as the driver's video processing writes it, by `life`'s identity, so that the
    /// display's import of it goes as the scratch does.
    bytes: CacheBytes<P>,
    /// The life of `bytes`' identity, held while the scratch is.
    _life: MemoryLife,
}

/// One decode session's GPU copies of its pictures into their outputs' device caches, or into
/// the surfaces an arm64 guest lent (module doc).
pub(crate) struct ScratchCopier<P: Platform> {
    pipeline: Arc<Pipeline<P>>,
    queue: Option<P::CommandQueue>,
    /// The kernel's arguments, the luma plane's and the chroma's, which the CPU writes before each
    /// copy: the last copy was waited for or ended in an error, or its wait failed and its
    /// arguments were taken out of use (module doc).
    arguments: Option<P::Buffer>,
    scratch: Option<Scratch<P>>,
    /// Why no scratch or pipeline is made, once one was refused: the session's later pictures are
    /// declined with it, and no make is tried again.
    refused: Option<String>,
    /// The scratch and the kernel's arguments of a copy whose wait failed, which the GPU may read
    /// still, and why the session's GPU copies ended, at a second such copy (module doc).
    out_of_use: OutOfUse<Parked<P>>,
    /// Pictures copied, and the time from the driver's write to the copy's wait's end.
    copied: u64,
    /// The clock the copies are timed on: the video's runtime's.
    runtime: Arc<dyn Runtime>,
    total: Duration,
    longest: Duration,
    /// The waits the test fails, each once its copy is done (`fail_next_wait`).
    #[cfg(test)]
    fail_waits: usize,
    /// The copies the test fails, each once it is done, as one that ended in an error
    /// (`fail_next_copy`).
    #[cfg(test)]
    fail_copies: usize,
}

/// What a copy whose wait failed leaves out of use (module doc): its scratch and the kernel's
/// arguments.
type Parked<P> = (Option<Scratch<P>>, Option<<P as Platform>::Buffer>);

/// A copy whose wait failed, kept on `Lingering` until its command buffer ends (module doc): the
/// GPU may write its planes until then.
struct Unended<P: Platform>(P::CommandBuffer);

impl<P: Platform> Unfinished for Unended<P> {
    fn finished(&mut self) -> bool {
        self.0.status().raw() >= CommandBufferStatus::COMPLETED.raw()
    }
}

/// A copy that failed once submitted ([`ScratchCopier::write`]), with why.
enum Failed {
    /// Its wait failed: the GPU may run it still.
    Wait(String),
    /// Its wait returned, and it ended in an error: the GPU is done with it.
    Copy(String),
}

impl<P: Platform> ScratchCopier<P> {
    /// A session's copier on `device`, its kernel's pipeline made at its first copy, timed on
    /// `runtime`'s clock: the video harness's.
    #[cfg(test)]
    pub(crate) fn on(device: &P::Device, runtime: Arc<dyn Runtime>) -> Self {
        Self::new(Arc::new(Pipeline::new(device)), runtime)
    }

    /// A session's copier on `pipeline`'s device, timed on `runtime`'s clock.
    pub(super) fn new(pipeline: Arc<Pipeline<P>>, runtime: Arc<dyn Runtime>) -> Self {
        Self {
            pipeline,
            queue: None,
            arguments: None,
            scratch: None,
            refused: None,
            out_of_use: OutOfUse::new(),
            copied: 0,
            runtime,
            total: Duration::ZERO,
            longest: Duration::ZERO,
            #[cfg(test)]
            fail_waits: 0,
            #[cfg(test)]
            fail_copies: 0,
        }
    }

    /// Fails the next copy's wait, once its copy is done, as a failed wait would: the test's
    /// stand-in for a wait the platform answers with an error, its copy perhaps still running.
    #[cfg(test)]
    fn fail_next_wait(&mut self) {
        self.fail_waits += 1;
    }

    /// Fails the next copy, once it is done, as one whose wait returned and which ended in an
    /// error would: the test's stand-in for a copy the GPU failed and is done with.
    #[cfg(test)]
    fn fail_next_copy(&mut self) {
        self.fail_copies += 1;
    }

    /// Why the session's later pictures are declined, where they are: the device or the driver
    /// refused a make, or the session's GPU copies ended (module doc).
    fn declines(&self) -> Option<String> {
        if let Some(why) = &self.refused {
            return Some(why.clone());
        }
        let ended = self.out_of_use.ended()?;
        Some(format!("the GPU's copies ended: {ended}"))
    }

    /// Keeps the scratch and the kernel's arguments of a copy whose wait failed, `why`, out of use
    /// while the session lives, the next picture's copy making new ones; at a second such copy,
    /// the session's GPU copies end instead, these kept where they lie, the ending counted
    /// ([`ENDED_CODE`]) and logged once a kind (module doc).
    fn park(&mut self, why: &str) {
        if self.out_of_use.ended().is_some() {
            return;
        }
        let mut slot = Some((self.scratch.take(), self.arguments.take()));
        if let Err(ended) = self.out_of_use.park(&mut slot, why) {
            if let Some((scratch, arguments)) = slot {
                (self.scratch, self.arguments) = (scratch, arguments);
            }
            reims_vgpu_vulkan::answer::count_kind(ENDED_CODE);
            log::warn!(
                kind:% = ENDED_CODE;
                "hardware video: {NAME}: a second GPU copy of a picture from its scratch whose \
                 wait failed: the session's later pictures are copied by the CPU ({ENDED_CODE}; \
                 the rest are counted): {ended}"
            );
        }
    }
}

impl<P: Platform> GpuCopier<P> for ScratchCopier<P> {
    fn copy(
        &mut self,
        frame: &Frame,
        imports: &GuestWrites,
        luma: &OutputPlane<P>,
        chroma: &OutputPlane<P>,
    ) -> Result<DeviceWrite, BackendError> {
        self.copy_picture(&VaSource { frame, imports }, luma, chroma)
    }

    fn copy_into_lent<'s>(
        &mut self,
        frame: &Frame,
        imports: &GuestWrites,
        surface_layout: (&SurfaceLayout, u64),
        surface: &dyn Fn() -> Result<&'s P::Buffer, String>,
    ) -> Result<DeviceWrite, BackendError> {
        self.copy_picture_into_lent(&VaSource { frame, imports }, surface_layout, surface)
    }
}

impl<P: Platform> ScratchCopier<P> {
    /// [`GpuCopier::copy`] of `frame`, a picture of any source: written into the scratch by its
    /// source, then copied by the GPU into `luma` and `chroma`, and waited for (module doc).
    pub(crate) fn copy_picture(
        &mut self,
        frame: &dyn ScratchSource,
        luma: &OutputPlane<P>,
        chroma: &OutputPlane<P>,
    ) -> Result<DeviceWrite, BackendError> {
        let declined = |why: &str| Ok(DeviceWrite::Declined(why.to_owned()));
        if luma.in_surface() || chroma.in_surface() {
            return declined("a plane in its cache's surface");
        }
        if !luma.cached || !chroma.cached {
            return declined("a plane in the guest's pages");
        }
        let plan = match Plan::of(frame, [Source::of(luma), Source::of(chroma)]) {
            Ok(plan) => plan,
            Err(why) => return declined(&why),
        };
        match self.run(&plan, frame, [&luma.buffer, &chroma.buffer])? {
            Ok(kib) => {
                reims_vgpu_vulkan::answer::count_kind(COPIED_CODE);
                reims_vgpu_vulkan::answer::count_measure_by(COPIED_KIB_CODE, kib);
                Ok(DeviceWrite::Written)
            }
            Err(why) => declined(&why),
        }
    }

    /// [`GpuCopier::copy_into_lent`] of `frame`, a picture of any source: written into the
    /// scratch by its source, then copied by the GPU into the surface the guest lent, through the
    /// buffer over its pages `surface` makes, and waited for (module doc).
    pub(crate) fn copy_picture_into_lent<'s>(
        &mut self,
        frame: &dyn ScratchSource,
        (layout, length): (&SurfaceLayout, u64),
        surface: &dyn Fn() -> Result<&'s P::Buffer, String>,
    ) -> Result<DeviceWrite, BackendError> {
        let declined = |why: &str| Ok(DeviceWrite::Declined(why.to_owned()));
        let plan = match (lent_planes(layout, length, frame.bit_depth()))
            .and_then(|outputs| Plan::of(frame, outputs))
        {
            Ok(plan) => plan,
            Err(why) => return declined(&why),
        };
        if let Some(why) = self.declines() {
            return declined(&why);
        }
        let surface = match surface() {
            Ok(surface) => surface,
            Err(why) => return declined(&format!("no buffer over the surface: {why}")),
        };
        if surface.length() < length {
            return declined(&format!(
                "a buffer of {} bytes over a surface of {length}",
                surface.length()
            ));
        }
        match self.run(&plan, frame, [surface, surface])? {
            Ok(kib) => {
                reims_vgpu_vulkan::answer::count_kind(GPU_COPIED);
                reims_vgpu_vulkan::answer::count_measure_by(GPU_COPIED_KIB, kib);
                Ok(DeviceWrite::Written)
            }
            Err(why) => declined(&why),
        }
    }
}

/// The planes of a surface the guest lent, laid out as `layout` in a buffer of `length` bytes
/// over its pages from its first byte, as the GPU's copy writes them (module doc): what the
/// CPU's copy writes of a picture into it (`VaGuestDecoder`'s), each plane's rows of its width's
/// samples, a chroma row's of its pairs, of `bit_depth`, and no rows below them. `Err` where it is
/// not of two planes.
fn lent_planes(layout: &SurfaceLayout, length: u64, bit_depth: u32) -> Result<[Source; 2], String> {
    let [luma, chroma] = layout.planes[..] else {
        return Err(format!("a surface of {} planes", layout.planes.len()));
    };
    let sample = if bit_depth > 8 { 2 } else { 1 };
    let source = |plane: PlaneLayout, per_column: u64| Source {
        length,
        offset: plane.offset.to_u64(),
        bytes_per_row: plane.bytes_per_row.to_u64(),
        row_bytes: u64::from(plane.width) * per_column,
        height: u64::from(plane.height),
        rows_held: u64::from(plane.height),
    };
    Ok([source(luma, sample), source(chroma, 2 * sample)])
}

/// What a picture's copy takes (module doc): its scratch's layout, the dispatches that copy it
/// into its output's planes, and the layout the driver's video processing writes the scratch in.
struct Plan {
    layout: ScratchLayout,
    fills: [PlaneFill; 2],
    surface: SurfaceLayout,
}

impl Plan {
    /// The copy of `frame` into the planes `outputs`, the luma's and the chroma's: its scratch
    /// takes the picture's crop, and the coded rows below it that the luma plane holds, as far as
    /// the decoded picture has them. `Err` says why there is none.
    fn of(frame: &dyn ScratchSource, outputs: [Source; 2]) -> Result<Self, String> {
        let bit_depth = frame.bit_depth();
        let (_, crop_y) = frame.crop_origin();
        let coded = frame.coded_size().1.saturating_sub(crop_y);
        let held = u32::try_from(outputs[0].rows_held).unwrap_or(u32::MAX);
        let rows = held.min(coded).max(frame.height());
        let layout = ScratchLayout::of(frame.width(), rows, bit_depth)?;
        let size = (u64::from(frame.width()), u64::from(frame.height()));
        let fills = plane_copies(layout, size, outputs)?;
        let surface = layout.surface(bit_depth)?;
        Ok(Self {
            layout,
            fills,
            surface,
        })
    }
}

impl<P: Platform> ScratchCopier<P> {
    /// Copies `frame` as `plan` says into `destinations`, the luma plane's buffer and the
    /// chroma's (module doc): its source writes it into the scratch (VA-API's driver's video
    /// processing), and the kernel copies it from there, waited for. `Ok(Ok)` with the KiB of the
    /// planes' rows copied once it is there, the copy counted in the session's line; `Ok(Err)`
    /// says why nothing was written into the planes; `Err` where the decode failed, or the copy
    /// failed once submitted.
    fn run(
        &mut self,
        plan: &Plan,
        frame: &dyn ScratchSource,
        destinations: [&P::Buffer; 2],
    ) -> Result<Result<u64, String>, BackendError> {
        if let Some(why) = self.declines() {
            return Ok(Err(why));
        }
        let pipeline = match self.pipeline.get() {
            Ok(pipeline) => pipeline,
            Err(why) => return Ok(Err(self.refused.insert(why).clone())),
        };
        match self.scratch_for(plan.layout) {
            Ok(None) => {}
            Ok(Some(refused)) => return Ok(Err(refused)),
            Err(why) => return Ok(Err(self.refused.insert(why).clone())),
        }
        let Some(scratch) = self.scratch.as_ref() else {
            return Ok(Err("no scratch".to_owned()));
        };
        let start = self.runtime.now();
        // The scratch's rows past the crop's samples are read by no one (module doc).
        let target = GuestTarget::new(&plan.surface, &scratch.bytes);
        let written = match target.map(GuestTarget::with_padding_unobserved) {
            Ok(target) => frame.write_into(&target)?,
            Err(why) => return Ok(Err(format!("the scratch's target: {why}"))),
        };
        if let DeviceWrite::Declined(why) = written {
            return Ok(Err(format!(
                "the driver's video processing into its scratch: {why}"
            )));
        }
        if let Err(why) = scratch.buffer.external_write_done() {
            let why = format!("the scratch's acquire: {why}");
            return Ok(Err(self.refused.insert(why).clone()));
        }
        let source = scratch.buffer.clone_ref();
        match self.copy_from(&pipeline, &source, destinations, &plan.fills)? {
            None => {
                let took = self.runtime.elapsed_since(start);
                self.copied += 1;
                self.total += took;
                self.longest = self.longest.max(took);
                Ok(Ok(copied_kib(&plan.fills)))
            }
            Some(why) => Ok(Err(why)),
        }
    }

    /// Makes the session's scratch for a picture laid out as `layout`, where it has none of that
    /// layout (module doc): `Ok(Some)` says why the platform refused its zeros, none kept, for the
    /// next picture's ask to make one again; `Err` says why none is made.
    fn scratch_for(&mut self, layout: ScratchLayout) -> Result<Option<String>, String> {
        if self.scratch.as_ref().is_some_and(|s| s.layout == layout) {
            return Ok(None);
        }
        self.scratch = None;
        let device = &self.pipeline.device;
        let made = device.new_dma_buf_buffer_of_length_padding_unobserved(
            OnFault::Return,
            layout.length,
            STORAGE_PRIVATE,
            Some(0),
        );
        let buffer = match made {
            Ok(Some(buffer)) => buffer,
            Ok(None) => return Err("the device makes no scratch of a dma-buf".to_owned()),
            Err(raise) => return Err(format!("a scratch of a dma-buf's make: {raise}")),
        };
        let exported = buffer.export_dma_buf()?;
        if exported.offset % TARGET_ALIGNMENT != 0 {
            return Err(format!(
                "a scratch at byte {} of its dma-buf, not on {TARGET_ALIGNMENT}",
                exported.offset
            ));
        }
        match self.zero(&buffer, layout.length) {
            Ok(()) => {}
            Err(Unzeroed::Refused(why)) => return Ok(Some(format!("the scratch's {why}"))),
            Err(Unzeroed::Failed(why)) => return Err(format!("the scratch's {why}")),
        }
        let life = MemoryLife::new();
        let bytes = CacheBytes {
            memory: Arc::new(CacheMemory {
                dma_buf: exported.fd,
                size: exported.allocation_size,
                offset: exported.offset,
                cache: CacheOf::Buffer(buffer.clone_ref()),
                last: Mutex::new(None),
            }),
            identity: life.identity(),
        };
        self.scratch = Some(Scratch {
            layout,
            buffer,
            bytes,
            _life: life,
        });
        Ok(None)
    }

    /// The copier's queue, made at its first use; `None` where the device makes none.
    fn queue(&mut self) -> Option<&P::CommandQueue> {
        if self.queue.is_none() {
            let queue = self.pipeline.device.new_command_queue()?;
            queue.set_label("reims-vgpu.graphics-video-gpu-copy");
            self.queue = Some(queue);
        }
        self.queue.as_ref()
    }

    /// Fills `length` bytes of a new scratch, `buffer`, with zeros and waits for it (module doc):
    /// `Err` says why not ([`zero_fill`]).
    fn zero(&mut self, buffer: &P::Buffer, length: u64) -> Result<(), Unzeroed> {
        let queue =
            (self.queue()).ok_or_else(|| Unzeroed::Failed("no command queue".to_owned()))?;
        zero_fill::<P>(queue, buffer, length)
    }

    /// [`Self::write`]: `Err` is a copy that failed once submitted, which fails its picture, its
    /// scratch and the kernel's arguments kept out of use where its wait failed (module doc).
    fn copy_from(
        &mut self,
        pipeline: &P::ComputePipeline,
        source: &P::Buffer,
        destinations: [&P::Buffer; 2],
        fills: &[PlaneFill; 2],
    ) -> Result<Option<String>, BackendError> {
        match self.write(pipeline, source, destinations, fills) {
            Ok(written) => Ok(written),
            // The GPU is done with the copy: the next takes its scratch and arguments again.
            Err(Failed::Copy(why)) => Err(why.into()),
            Err(Failed::Wait(why)) => {
                self.park(&why);
                Err(why.into())
            }
        }
    }

    /// Copies `fills` from `source`, the scratch, into `destinations`, the luma plane's buffer and
    /// the chroma's, by the kernel's `pipeline`, and waits for it, on the copier's queue. `Some`
    /// says why nothing was submitted; `Err` is a copy that failed once submitted ([`Failed`]).
    fn write(
        &mut self,
        pipeline: &P::ComputePipeline,
        source: &P::Buffer,
        destinations: [&P::Buffer; 2],
        fills: &[PlaneFill; 2],
    ) -> Result<Option<String>, Failed> {
        if self.arguments.is_none() {
            let device = &self.pipeline.device;
            let made = device.new_buffer_of_length(OnFault::Return, 2 * ARGUMENTS_APART, 0);
            match made {
                Ok(Some(buffer)) => self.arguments = Some(buffer),
                Ok(None) => return Ok(Some("no buffer for the kernel's arguments".to_owned())),
                Err(raise) => return Ok(Some(format!("the arguments' buffer: {raise}"))),
            }
        }
        if self.queue().is_none() {
            return Ok(Some("no command queue".to_owned()));
        }
        let (Some(queue), Some(arguments)) = (self.queue.as_ref(), self.arguments.as_ref()) else {
            return Ok(Some("no command queue".to_owned()));
        };
        let cb = match queue.command_buffer(OnFault::Return) {
            Ok(Some(cb)) => cb,
            Ok(None) => return Ok(Some("no command buffer".to_owned())),
            Err(raise) => return Ok(Some(format!("its command buffer: {raise}"))),
        };
        let planes = Planes {
            pipeline,
            arguments,
            destinations,
            sources: [source, source],
        };
        if let Some(why) = encode_planes::<P>(&cb, &planes, fills) {
            return Ok(Some(why));
        }
        if let Err(raise) = cb.commit(OnFault::Return) {
            return Ok(Some(format!("its commit: {raise}")));
        }
        let failed = match cb.wait_until_completed(OnFault::Return) {
            Err(raise) => Some(Failed::Wait(format!("its wait: {raise}"))),
            Ok(()) => match cb.status() {
                CommandBufferStatus::COMPLETED => self.failed_by_test(),
                CommandBufferStatus::ERROR => {
                    let error = cb.error().map(|e| format!("{e:?}")).unwrap_or_default();
                    Some(Failed::Copy(format!("the copy failed {error}")))
                }
                // The wait returned before the copy finished (module doc): the GPU may run it
                // still, as where the wait failed.
                status => Some(Failed::Wait(format!(
                    "its wait returned with the copy unfinished, at status {}",
                    status.raw()
                ))),
            },
        };
        let what = "the GPU's copy of a picture from its scratch into its caches";
        match failed {
            Some(Failed::Wait(why)) => {
                // The GPU may run it still, writing the planes: kept until it ends (module doc).
                let why = format!("{what}: {why}");
                Lingering::process(&self.runtime).keep(why.clone(), Box::new(Unended::<P>(cb)));
                Err(Failed::Wait(why))
            }
            Some(Failed::Copy(why)) => Err(Failed::Copy(format!("{what}: {why}"))),
            None => Ok(None),
        }
    }

    /// The failure the test asked for (`fail_next_wait`, `fail_next_copy`, in a test), if any.
    fn failed_by_test(&mut self) -> Option<Failed> {
        #[cfg(test)]
        if self.fail_waits > 0 {
            self.fail_waits -= 1;
            return Some(Failed::Wait("its wait: a wait the test failed".to_owned()));
        }
        #[cfg(test)]
        if self.fail_copies > 0 {
            self.fail_copies -= 1;
            return Some(Failed::Copy(
                "the copy failed: a copy the test failed".to_owned(),
            ));
        }
        None
    }
}

impl<P: Platform> Drop for ScratchCopier<P> {
    fn drop(&mut self) {
        if self.copied == 0 {
            return;
        }
        let ms = |d: Duration| d.as_secs_f64() * 1e3;
        let mean = self.total / u32::try_from(self.copied).unwrap_or(u32::MAX);
        log::info!(
            "hardware video: {NAME}: a decode session's pictures copied by the GPU into their \
             outputs from a scratch the driver's video processing wrote: {}, {:.3} ms each \
             from the driver's write to the copy's end, {:.3} ms at most",
            self.copied,
            ms(mean),
            ms(self.longest)
        );
    }
}

#[cfg(test)]
mod tests;
