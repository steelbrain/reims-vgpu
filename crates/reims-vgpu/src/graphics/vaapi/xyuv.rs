//! A VideoToolbox decoder's 4:4:4 pictures, which the driver decodes into XYUV surfaces of packed
//! pixels, written by the runtime device's GPU into the two planes of the surface the guest lent,
//! on Linux ([`XyuvGathers`]), as NVDEC's are (`super::super::gather`): where the display's import
//! check passed XYUV (the VA crate's `ImportWrites::xyuv`), and else read back and split by the
//! CPU, as before (`super::VaGuestDecoder`).
//!
//! - **The scratch** is a buffer of the decoder's in a dma-buf block of its own
//!   (`new_dma_buf_buffer_of_length_padding_unobserved`), made at its first 4:4:4 picture and made
//!   again, as large as both, for a larger one: a picture's pixels from its first byte, four bytes
//!   each, in rows of the even width's bytes rounded up to 256 (`TARGET_ALIGNMENT`), so that a
//!   driver that writes an import's rows of whole alignments alone, from the dma-buf's first byte
//!   (iHD's, docs/video/bugs.md U26), takes it: its rows' bytes past the crop's pixels are read by
//!   no one (`PackedTarget::with_padding_unobserved`), so such a driver writes a row whose pixels
//!   are not whole alignments out to its next one there, inside the pitch. It is made as zeros,
//!   waited for, before the driver first writes it, as `gpu_copy`'s scratch is. No guest message
//!   names it and no guest maps it.
//! - **A picture** is written into the scratch by the driver's video processing
//!   (`Frame::write_4_4_4_to`), its crop's even width and height from the crop's first pixel,
//!   through the scratch's memory as [`CacheBytes`]; acquired (`Buffer::external_write_done`);
//!   then `videoGather444` writes the crop's samples into the surface's two planes through the
//!   Shared buffer over its pages that VideoToolbox's decoder hands for a 4:4:4 surface
//!   (`super::super::vt`), and is waited for: the rows and bytes that the CPU's split of the read
//!   back writes (`ReadBack::copy_packed_into`), and nothing else of the surface.
//! - **Refusals** come before anything is written into the surface, and the picture is then read
//!   back and split by the CPU, the reason logged once a decoder: no buffer over the surface, a
//!   crop the kernel does not write (`gather::gathers`), the driver's decline of the scratch
//!   (an odd size past the decoded picture), a pass whose command the platform refused, and the
//!   platform's refusal of a command of a new scratch's zero fill (`gather::zero_fill`), which
//!   keeps no scratch, for the next picture to make one again. The device's refusal to make the
//!   scratch, or to acquire it, ends the route for the decoder ([`Gathered::Ended`],
//!   [`XyuvGathers::takes_pictures`]), whose later 4:4:4 surfaces are then handed with no buffer
//!   over them.
//! - **A pass that fails once submitted** fails the picture ([`Gathered::Failed`]), with no split
//!   of the CPU's into the surface the GPU may write still. Where its wait returned and it ended
//!   in an error, the GPU is done with it, and the next picture takes the same scratch
//!   (`gather::Ungathered::Failed`). Where its wait failed, its scratch, which the GPU may read
//!   still, is kept out of use while the decoder lives, the next picture making another
//!   (`gather::Ungathered::Running`). So is the scratch of a driver's write that stalled past
//!   its deadline, which the driver may finish still (the VA crate's `Error::Stalled`); a write
//!   that failed otherwise has stopped, and the next picture takes its scratch.
//! - **One scratch at most is kept out of use** (`video_host::OutOfUse`): at a second pass whose
//!   wait failed, or a second stalled write, the route ends for the decoder as at the scratch's
//!   refusal, its picture failing all the same, and its later 4:4:4 surfaces handed with no
//!   buffer over them, for the CPU's split: counted as [`ENDED_CODE`].
//!
//! Each picture written so is counted (`video-pictures-gpu-gathered`, the gatherer's), and each
//! decoder logs at its end how many went so, and the time from the driver's write to the pass's
//! end.

use std::sync::Arc;
use std::time::Duration;

use reims_vgpu_video::core::backend::DeviceWrite;
use reims_vgpu_video::core::device_memory::{MemoryLife, TargetPlane};
use reims_vgpu_video::core::runtime::Runtime;
use reims_vgpu_video::vaapi::{
    Error as VaError, Frame, GuestWrites, ImportWrites, PackedTarget, TARGET_ALIGNMENT,
};
use reims_vgpu_vulkan::core::platform::Handle as _;
use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
use reims_vgpu_vulkan::core::raise::OnFault;
use reims_vgpu_vulkan::core::sync::Mutex;

use super::super::gather::{GatherPipeline, Gatherer, Planar, Ungathered, Unzeroed, gathers};
use super::super::video_host::OutOfUse;
use super::{CacheBytes, CacheMemory, CacheOf, NAME, STORAGE_PRIVATE};

/// The code of a VideoToolbox decoder whose 4:4:4 writes by the GPU ended at a second scratch
/// kept out of use (module doc): a second pass whose wait failed (none on the rt platform:
/// `video_host::OutOfUse`), or a second driver's write that stalled. A failure path: counted,
/// its first logged (docs/conventions.md, "Each degradation is logged once per boot, then
/// counted").
pub(crate) const ENDED_CODE: &str = "video-xyuv-gathers-ended";

/// A decoder's route for its 4:4:4 pictures by the GPU, where the display's import check passed
/// XYUV (module doc): the trial's own answer decides. `Err` says why there is none, for the log of
/// the CPU's splits.
pub(super) fn route<P: Platform>(
    writes: &ImportWrites,
    pipeline: &Arc<GatherPipeline<P>>,
    runtime: &Arc<dyn Runtime>,
) -> Result<XyuvGathers<P>, String> {
    match writes.xyuv() {
        Ok(_) => Ok(XyuvGathers::new(Arc::clone(pipeline), Arc::clone(runtime))),
        Err(why) => Err(format!(
            "the driver's video processing writes no XYUV import right: {why}"
        )),
    }
}

/// What became of a picture offered to [`XyuvGathers::land`].
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Gathered {
    /// Written into the surface.
    Written,
    /// Not written, with why: the CPU splits it, and the route takes the next.
    Declined(String),
    /// Not written, with why, nor any later picture of the decoder: the device refused the
    /// scratch.
    Ended(String),
    /// Not written, with why: the pass failed once submitted, and the GPU may write the surface
    /// still (module doc). The picture fails, with no split of the CPU's; at a second pass whose
    /// wait failed, the route ends too ([`XyuvGathers::takes_pictures`]).
    Failed(String),
}

impl Gathered {
    /// `Ok(Ok)` where the picture was written; `Ok(Err)` says why not, for the log of the CPU's
    /// split; `Err` says why the picture fails.
    pub(super) fn written(self) -> Result<Result<(), String>, String> {
        match self {
            Self::Written => Ok(Ok(())),
            Self::Declined(why) => Ok(Err(why)),
            Self::Ended(why) => Ok(Err(format!("the GPU's writes ended: {why}"))),
            Self::Failed(why) => Err(format!(
                "the GPU's write of a 4:4:4 picture into its surface: {why}"
            )),
        }
    }
}

/// How a scratch of a picture of an even `width` by `height` lies (module doc): its bytes from one
/// row to the next, and its rows.
fn scratch_shape((width, height): (u32, u32)) -> (u64, u64) {
    let row = u64::from(width) * PackedTarget::PIXEL_BYTES as u64;
    (row.next_multiple_of(TARGET_ALIGNMENT), u64::from(height))
}

/// A decoder's scratch (module doc).
struct Scratch<P: Platform> {
    pitch: u64,
    rows: u64,
    buffer: P::Buffer,
    /// Its memory as the driver's video processing writes it, by `life`'s identity, so that the
    /// display's import of it goes as the scratch does.
    bytes: CacheBytes<P>,
    _life: MemoryLife,
}

/// One decoder's GPU writes of its 4:4:4 pictures (module doc).
pub(super) struct XyuvGathers<P: Platform> {
    gatherer: Gatherer<P>,
    scratch: Option<Scratch<P>>,
    /// The scratch of a picture whose driver's write stalled, which the driver may write still,
    /// or whose pass's wait failed, which the GPU may read still, kept out of use while the
    /// decoder lives; and why the route ended ([`Gathered::Ended`]), after which it takes no
    /// picture: at the scratch's refusal, or at a second such picture (module doc).
    out_of_use: OutOfUse<Scratch<P>>,
    /// Pictures written, and the time from the driver's write to the pass's end, on `runtime`'s
    /// clock (the video's runtime's).
    gathered: u64,
    runtime: Arc<dyn Runtime>,
    total: Duration,
    longest: Duration,
}

/// Counts a decoder's XYUV route ended for `why`, a second 4:4:4 picture whose write may run
/// still ([`ENDED_CODE`]): the first of each kind of `why` logged, the rest at debug
/// (docs/conventions.md).
fn route_ended(why: &str) {
    reims_vgpu_vulkan::answer::count_kind(ENDED_CODE);
    log::warn!(
        kind:% = why;
        "hardware video: {NAME}: a second 4:4:4 picture whose write may run still: a VideoToolbox \
         decoder's 4:4:4 pictures are split by the CPU from now on ({ENDED_CODE}; the rest are \
         counted): {why}"
    );
}

impl<P: Platform> XyuvGathers<P> {
    /// A decoder's route on `pipeline`'s device, timed on `runtime`'s clock: nothing is made
    /// before its first picture.
    fn new(pipeline: Arc<GatherPipeline<P>>, runtime: Arc<dyn Runtime>) -> Self {
        Self {
            gatherer: Gatherer::new(pipeline),
            scratch: None,
            out_of_use: OutOfUse::new(),
            gathered: 0,
            runtime,
            total: Duration::ZERO,
            longest: Duration::ZERO,
        }
    }

    /// Whether it takes the decoder's 4:4:4 pictures: until the device refuses its scratch
    /// ([`Gathered::Ended`]), or a second scratch would be kept out of use (module doc).
    pub(super) fn takes_pictures(&self) -> bool {
        self.out_of_use.ended().is_none()
    }

    /// Writes `frame`, a 4:4:4 one, into `planes`, the luma and chroma planes of the surface
    /// `surface` lies over from its first byte, by the GPU (module doc). The `Err` is the frame's,
    /// as `Frame::write_4_4_4_to`'s: a decode that failed, or a write past its deadline.
    pub(super) fn land(
        &mut self,
        frame: &Frame,
        imports: &GuestWrites,
        planes: &[TargetPlane; 2],
        surface: Option<&P::Buffer>,
    ) -> Result<Gathered, VaError> {
        let declined = |why: &str| Ok(Gathered::Declined(why.to_owned()));
        if let Some(why) = self.out_of_use.ended() {
            return Ok(Gathered::Declined(format!("the GPU's writes ended: {why}")));
        }
        let Some(surface) = surface else {
            return declined("no buffer of the device's over the surface");
        };
        if !frame.is_xyuv() {
            return declined("a picture of no XYUV surface");
        }
        let crop = (frame.width(), frame.height());
        let even = (crop.0.next_multiple_of(2), crop.1.next_multiple_of(2));
        match self.scratch_for(even) {
            Ok(None) => {}
            Ok(Some(refused)) => return Ok(Gathered::Declined(refused)),
            Err(why) => return Ok(self.end(why)),
        }
        let Some(scratch) = self.scratch.as_ref() else {
            return declined("no scratch");
        };
        let length = scratch.pitch * scratch.rows;
        let passes = match gathers(
            Planar::xyuv(scratch.pitch, length),
            crop,
            planes,
            surface.length(),
        ) {
            Ok(passes) => passes,
            Err(why) => return Ok(Gathered::Declined(why)),
        };
        let start = self.runtime.now();
        let Ok(pitch) = usize::try_from(scratch.pitch) else {
            return declined("a scratch past the address space");
        };
        // The scratch's rows past the crop's pixels are read by no one.
        let target = match PackedTarget::new(&scratch.bytes, 0, pitch, even) {
            Ok(target) => target.with_padding_unobserved(),
            Err(why) => return Ok(Gathered::Declined(format!("the scratch's target: {why}"))),
        };
        match frame.write_4_4_4_to(&target, imports) {
            Ok(DeviceWrite::Written) => {}
            Ok(DeviceWrite::Declined(why)) => {
                return Ok(Gathered::Declined(format!(
                    "the driver's video processing into its scratch: {why}"
                )));
            }
            Err(error) => {
                // A write past its deadline may still write the scratch; one that failed
                // otherwise has stopped (`super::work_ended`).
                if matches!(error, VaError::Stalled(_)) {
                    self.park(&error.to_string(), false);
                }
                return Err(error);
            }
        }
        if let Err(why) = scratch.buffer.external_write_done() {
            return Ok(self.end(format!("the scratch's acquire: {why}")));
        }
        let source = scratch.buffer.clone_ref();
        match self.gatherer.gather(&source, surface, &passes) {
            Ok(()) => {}
            Err(Ungathered::Declined(why)) => return Ok(Gathered::Declined(why)),
            // The GPU is done with the pass: the next picture takes the scratch.
            Err(Ungathered::Failed(why)) => return Ok(Gathered::Failed(why)),
            Err(Ungathered::Running(why)) => {
                self.park(&why, false);
                return Ok(Gathered::Failed(why));
            }
            Err(Ungathered::Ended(why)) => {
                self.park(&why, true);
                return Ok(Gathered::Failed(why));
            }
        }
        let took = self.runtime.elapsed_since(start);
        self.gathered += 1;
        self.total += took;
        self.longest = self.longest.max(took);
        Ok(Gathered::Written)
    }

    /// Keeps the scratch out of use for `why`, a pass whose wait failed or a driver's write that
    /// stalled, either perhaps running still; or, where one is kept already or the gatherer
    /// `ended`, ends the route, the scratch kept where it lies (module doc), counted
    /// ([`route_ended`]). An ended route keeps and ends nothing more.
    fn park(&mut self, why: &str, ended: bool) {
        if self.out_of_use.ended().is_some() {
            return;
        }
        let parked = match ended {
            true => Err(self.out_of_use.end(why.to_owned()).to_owned()),
            false => self.out_of_use.park(&mut self.scratch, why),
        };
        if let Err(why) = parked {
            route_ended(&why);
        }
    }

    /// Ends the route, for `why` ([`Gathered::Ended`]): its scratches are kept while it lives.
    fn end(&mut self, why: String) -> Gathered {
        Gathered::Ended(self.out_of_use.end(why).to_owned())
    }

    /// Makes the decoder's scratch for a picture of an even `size`, where it has none as large
    /// (module doc): `Ok(Some)` says why the platform refused its zeros, none kept, for the next
    /// picture's ask to make one again; `Err` says why none is made.
    fn scratch_for(&mut self, size: (u32, u32)) -> Result<Option<String>, String> {
        let (pitch, rows) = scratch_shape(size);
        if (self.scratch.as_ref()).is_some_and(|s| s.pitch >= pitch && s.rows >= rows) {
            return Ok(None);
        }
        let (pitch, rows) = match self.scratch.take() {
            Some(kept) => (kept.pitch.max(pitch), kept.rows.max(rows)),
            None => (pitch, rows),
        };
        let length = pitch.checked_mul(rows).ok_or("a scratch past 2^64 bytes")?;
        let made = self
            .gatherer
            .device()
            .new_dma_buf_buffer_of_length_padding_unobserved(
                OnFault::Return,
                length,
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
        match self.gatherer.zero(&buffer, length) {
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
            pitch,
            rows,
            buffer,
            bytes,
            _life: life,
        });
        Ok(None)
    }
}

impl<P: Platform> Drop for XyuvGathers<P> {
    fn drop(&mut self) {
        if self.gathered == 0 {
            return;
        }
        let ms = |d: Duration| d.as_secs_f64() * 1e3;
        log::info!(
            "hardware video: {NAME}: a VideoToolbox session's 4:4:4 pictures written by the GPU \
             into their surfaces' two planes: {}, {:.3} ms each on average from the driver's \
             write to the pass's end, {:.3} ms the longest",
            self.gathered,
            ms(self.total) / self.gathered as f64,
            ms(self.longest)
        );
    }
}

#[cfg(test)]
mod tests;
