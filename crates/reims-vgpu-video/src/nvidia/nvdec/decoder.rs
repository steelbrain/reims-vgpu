//! One NVDEC decoder: its handle on the GPU, the decode surfaces pictures
//! are decoded into, and the copy of a decoded picture into host memory:
//! into the decoder's staging memory first, with every call into the
//! driver, then by the CPU into the caller's planes
//! ([`Picture::read_back`]).
//!
//! A [`Picture`] holds one decode surface, by its index, until it is
//! dropped: the codec crate's DPB keeps its references so, and a decoded
//! frame keeps its picture until it is copied. A stand-in for a lost frame
//! holds the same surface as the picture it stands in from
//! ([`Picture::stand_in`]), which is free once both have gone. A picture keeps its
//! decoder's handle alive, so a frame can be copied after its decoder was
//! replaced. Calls on one handle are made one at a time, under its lock,
//! with the GPU's context pushed: the decoder is made without NVDEC's
//! context lock (`vidLock`). Its one output surface ([`OUTPUT_SURFACES`]) is
//! held by a picture's copy from its map to its unmap ([`Inner::mapping`]),
//! with the handle's lock taken for each call alone, so the decoder's next
//! picture goes to NVDEC while the copy runs; the picture being copied keeps
//! its decode surface, which no later decode takes before its unmap
//! (`docs/video/nvidia.md`, "The binding": NVIDIA's NVDEC programming guide
//! 13.0, sections 4.2.2, 4.2.4 and 4.4).
//!
//! **A decoder is kept once its last user goes**, for the next decoder of
//! its shape to take instead of making one ([`Decoder::new`]). Making one
//! costs NVDEC's capabilities query and `cuvidCreateDecoder`: 46-103 ms a
//! 4K HEVC session on the RTX 5080 Laptop GPU, and 2.2 s once beside two
//! running decoders, where a guest's player makes a session for each clip
//! and for each probe of a stream's format. A 4K HEVC decoder made alone
//! takes 29-36 ms whether it has 1, 8 or 20 surfaces, so the cost is the
//! session's, not its surfaces'. On an RTX 3090 (driver 620.70.06), a new
//! decoder's `cuvidCreateDecoder` took 14 ms for 1080p H.264 and 20-26 ms
//! for 4K H.264 and HEVC, 41-50 ms beside two running decoders or a busy
//! loop on each of 16 CPUs, and a session's first decode on a kept decoder
//! 0.05-0.26 ms, 2.0 ms at most beside them (**measured**, 2026-11-14).
//! The capabilities are asked once per GPU, codec, chroma format and bit
//! depth, and kept
//! (`super::decode_capabilities`). A kept decoder keeps its
//! handle, its surfaces, its stream and its GPU's context, and nothing of
//! its pictures:
//! NVDEC's decoder holds no stream state between pictures (each
//! `cuvidDecodePicture` names its references), and the decoder that takes
//! it starts with every surface free. One taken has the same codec, chroma
//! format and bit depth, surfaces enough, and the asked size, or for 4:2:0 at
//! 8 or 10 bits a size at least the asked one's on each side, with any
//! surfaces but for VP9 (`takes_larger`, `adds_surfaces`): one of the asked
//! size first, then a larger one; of each, one with surfaces enough before one
//! short of them, then the smallest, then the one whose surfaces are nearest
//! the asked. It is taken on the GPU it was made on, by its context. It is
//! reconfigured, before its first decode, to the asked size where it was last
//! set to another, and to the asked surfaces where it has fewer
//! ([`Made::fit`]), which NVDEC's header documents (`dynlink_nvcuvid.h` of
//! ffnvcodec-headers 13.1.15.0, lines 505-507: "use cuvidReconfigureDecoder()
//! to increase the decode surfaces if needed"); one whose reconfiguration
//! NVDEC refuses is destroyed, and one made. A 400x258
//! H.264 stream decoded on a kept 1920x1088 decoder left at that size,
//! reconfigured only to map each picture, read back other pictures than on a
//! decoder made for it, the first of them different from run to run
//! (**measured** on an RTX 3090, driver 620.70.06, 2026-12-03, job 83368).
//! Its pictures are then decoded into its larger surfaces at the asked size,
//! and into the surfaces added. So a session of a new size after a larger one
//! of its format makes no decoder, nor a VP9 one where the kept one has
//! surfaces enough. One that makes one pays
//! `cuvidCreateDecoder`: 43.3 ms of the 43.4 ms a guest's 400x258 HEVC
//! thumbnail took in its first session's first decode call, against 0.09-0.10
//! ms in the sessions after it that took its decoder kept (**measured** on an
//! RTX 3090, driver 620.70.06, 2026-12-03, job 83275). A kept 1920x1088
//! H.264 or HEVC decoder taken for 400x264, its reconfiguration included, took
//! 0.08-0.09 ms, against 18-25 ms for one made in the same process
//! (**measured**, the same GPU and driver, job 83382). Raised from 2
//! surfaces to as many as a stream asks, a kept 1024x1024 decoder decoded
//! H.264, HEVC Main and Main 10 and AV1 streams, each picture held until no
//! surface was free, to the pictures of a decoder made for them, and was
//! taken for 400x272 with 8 surfaces in 3.9-4.1 ms, its reconfiguration
//! included, against 11.6-12.7 ms for one made (**measured**, the same GPU and
//! driver, job 83708); a VP9 one did not decode its stream's second sample
//! (`adds_surfaces`). In a guest's boot, a thumbnail's first session, 25.8 s
//! after the GPU's last work, took a kept 1024x1024 HEVC decoder of 5 surfaces
//! and raised it to 8 in 11.7 ms, against 42.8-43.4 ms of `cuvidCreateDecoder`
//! in boots that made it, but its first picture's map then took 31.6 ms,
//! against under 1 ms after a make; a later session of that boot, 26.7 s after
//! the last work, on a kept decoder with nothing reconfigured, took 30.4 ms to
//! land its first picture (**measured**, the same GPU and driver,
//! jobs 83913, 83275, 83451): after such an idle, a session
//! that made no decoder paid about 30 ms at its first picture's landing, and
//! one that made its decoder under 1 ms there. In a process working the GPU
//! with no such idle, a 400x258 HEVC stream's first picture, from its
//! decoder's start through its decode and read-back, took 7.1-7.4 ms on a kept
//! 1024x1024 decoder raised from 5 surfaces, 6.9-7.2 ms on one with surfaces
//! enough and 14.1-15.0 ms on one made (**measured**, the same GPU and driver,
//! a probe, job 83971).
//! A decoder whose work missed its deadline is destroyed, never kept. The
//! kept decoders hold at most [`KEPT_BYTES`] of decode surfaces between
//! them, the one kept longest destroyed first past it, and the rest stay until
//! their GPU's idle context is let go (`crate::nvidia::on_demand`): a kept
//! decoder costs its memory, and holds its GPU's context open.
//! A run of short streams has a few more made ahead, which are kept with them
//! ([`reserve`]).
//!
//! **Its waits are bounded** (`crate::nvidia::wait`). A picture's decode is asked
//! after with `cuvidGetDecodeStatus` until it is no longer in progress,
//! before the map, which then finds it done; the map's post-processing and
//! the copies run on the decoder's own stream, which is asked after with
//! `cuStreamQuery`. A picture's waits share one deadline
//! (`crate::nvidia::wait::Deadline`). Past it the picture fails as stalled
//! ([`Error::Stalled`], the guest's malfunction),
//! and so does every later call on the decoder; the picture's surface, the
//! mapped frame, the decoder's handle and the memory its copies write
//! (the staging memory, or the guest's buffer, its registration and its
//! hold) are kept until the GPU is done ([`UnfinishedPicture`]). Once it is,
//! the session makes another decoder at the stream's next picture that may
//! start afresh ([`Decoder::late_work_done`]).
//!
//! The copies into pageable staging memory, where `cuMemHostAlloc` gives
//! no page-locked memory, return only once the GPU is done: a
//! `cuMemcpy2DAsync` into pageable memory returns once the copy is done
//! ([`copy_plane`]). They are made on the decoder's call thread
//! (`crate::nvidia::wait`'s `Calls`), their answer waited for until the
//! deadline, with the decoder's lock held for them. Past the deadline such
//! a call goes on on the thread, and the decoder fails every later call at
//! once, so nothing the call holds is touched until it has returned: the
//! decoder's handle, its stream and the mapped frame, and the staging
//! memory the copies write, are kept with it ([`wait::Unreturned`],
//! [`UnfinishedPicture`]). `cuvidDecodePicture` returns as soon as the
//! picture is queued (H.264 and HEVC on the RTX 5080 Laptop GPU), and is
//! made on the caller's thread.

use std::any::Any;
use std::ffi::{c_int, c_ulong, c_ulonglong, c_void};
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use crate::core::runtime::{Answer, Unanswered};
use crate::core::sync::Mutex;

use super::ffi::{self, CUvideodecoder, Zeroed};
use super::{ChromaFormat, Nvdec, NvdecCodec, SurfaceFormat, decode_capabilities};
use crate::nvidia::cuda::ffi::{CU_MEMORYTYPE_DEVICE, CU_MEMORYTYPE_HOST, CUDA_MEMCPY2D, CUstream};
use crate::nvidia::cuda::{Gpu, Pinned, Stream};
use crate::nvidia::error::Error;
use crate::nvidia::on_demand::GpuSource;
use crate::nvidia::room::made_in_room;
use crate::nvidia::wait::{self, Calls, Unfinished};
use crate::video_delay::{self, Delay, Point};

/// The synchronous HEVC path pays for a stream wait on each picture.
/// Up to a padded 1080p frame, waking on a short copy on Windows saves
/// a timer interval. H.264 already pipelines its pictures. Keep its
/// cheaper polling path and the existing path for larger transfers.
/// Use the current mapping, which may be smaller than a kept decoder.
#[cfg(windows)]
fn notify_copy(spec: &DecoderSpec, (width, height): (u32, u32)) -> bool {
    spec.codec == NvdecCodec::Hevc
        && spec.chroma == ChromaFormat::Yuv420
        && matches!(spec.bit_depth, 8 | 10)
        && u64::from(width) * u64::from(height) <= 1920 * 1088
}

/// The call thread's name (ours).
const CALL_THREAD_NAME: &str = "reims-vgpu-video.nvdec-calls";

/// NVDEC's limit on decode surfaces (`ulNumDecodeSurfaces`), as the SDK's
/// samples and ffmpeg hold it.
pub(crate) const MAX_SURFACES: u32 = 32;

/// Surfaces beyond the references and the picture being decoded, so that
/// a frame the session still holds does not stall the next decode.
pub(crate) const SPARE_SURFACES: usize = 2;

/// The decoder's output surfaces (`ulNumOutputSurfaces`): how many of its
/// pictures may be mapped at once. A picture is mapped only while it is
/// copied, one at a time ([`Inner::mapping`]).
const OUTPUT_SURFACES: c_ulong = 1;

/// `pictures` surfaces as a [`DecoderSpec`] counts them, up to
/// [`MAX_SURFACES`].
pub(crate) fn surface_count(pictures: usize) -> u32 {
    u32::try_from(pictures)
        .unwrap_or(MAX_SURFACES)
        .min(MAX_SURFACES)
}

/// Where a picture's slices lie in its bitstream, as `pSliceDataOffsets`
/// takes them.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Slices<'a> {
    /// Each slice's start: H.264's slices, HEVC's slice segments.
    Starts(&'a [u32]),
    /// Each tile's start and end, two offsets a tile: AV1's tiles.
    Tiles(&'a [u32]),
}

impl Slices<'_> {
    /// `nNumSlices` and `pSliceDataOffsets` for a bitstream of `len`
    /// bytes; `Err` where a slice lies outside it, or there are more than
    /// NVDEC counts.
    fn offsets(self, len: u32) -> Result<(u32, *const u32), Error> {
        let (count, offsets, within) = match self {
            Slices::Starts(starts) => (
                starts.len(),
                starts.as_ptr(),
                starts.iter().all(|&start| start <= len),
            ),
            Slices::Tiles(bounds) => {
                let (tiles, rest) = bounds.as_chunks::<2>();
                (
                    tiles.len(),
                    bounds.as_ptr(),
                    rest.is_empty()
                        && (tiles.iter()).all(|&[start, end]| start <= end && end <= len),
                )
            }
        };
        if !within {
            return Err(Error::Bitstream(format!(
                "a slice outside the picture's {len} bytes"
            )));
        }
        let count = u32::try_from(count)
            .map_err(|_| Error::Unsupported(format!("{count} slices in one picture")))?;
        Ok((count, offsets))
    }
}

/// What a decoder is made for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DecoderSpec {
    pub(crate) codec: NvdecCodec,
    /// 4:2:0, monochrome, which NVDEC writes as 4:2:0, 4:2:2, which it writes as 4:2:0's
    /// planes with the chroma as tall as the luma, or 4:4:4, which it writes in three planes.
    pub(crate) chroma: ChromaFormat,
    /// Bits a sample: 8, 10 or 12.
    pub(crate) bit_depth: u32,
    /// The coded picture's size, which every surface has.
    pub(crate) width: u32,
    pub(crate) height: u32,
    /// The surfaces: the DPB, the picture being decoded, and spares for
    /// frames waiting to be copied.
    pub(crate) surfaces: u32,
}

impl DecoderSpec {
    /// The decoder and its surfaces' memory, for the log.
    fn says(&self) -> String {
        format!(
            "a {}x{} {:?} decoder of {} bits, its {} surfaces {} MiB",
            self.width,
            self.height,
            self.codec,
            self.bit_depth,
            self.surfaces,
            surface_bytes(self) >> 20
        )
    }
}

struct Inner {
    gpu: Arc<Gpu>,
    /// What the GPU was had from: a lease lasts while a picture of the decoder
    /// does, and so past the decoder's return to the kept ones.
    _source: GpuSource,
    nvdec: &'static Nvdec,
    handle: CUvideodecoder,
    spec: DecoderSpec,
    output: SurfaceFormat,
    /// Held across each call on the handle, one call at a time, and across
    /// copies into pageable memory made on the call thread while they are in
    /// flight (module docs).
    calls: Mutex<()>,
    /// The decoder's output surface ([`OUTPUT_SURFACES`]): held by a picture's
    /// copy from its reconfiguration and map to its unmap
    /// ([`Picture::with_mapped`]), so that no more of its pictures are mapped
    /// at once than it has output surfaces, and it is reconfigured only while
    /// none is; with the size the decoder's post-processing writes a mapped
    /// frame at: `ulTargetWidth` and `ulTargetHeight`, last set by creation or
    /// reconfiguration. Taken before `calls`, never while it is held.
    mapping: Mutex<(u32, u32)>,
    /// The surface indices no picture holds.
    free: Mutex<Vec<c_int>>,
    /// Host memory a mapped picture is copied into, its planes' rows packed
    /// ([`Picture::read_back`]): kept from frame to frame, and held while a
    /// picture read back into it is copied out.
    staging: Mutex<Staging>,
    /// The stream a picture's map and copies are queued on, asked after
    /// rather than waited for (ours); kept with the handle, or dropped after
    /// it, as the decoder goes.
    stream: ManuallyDrop<Stream>,
    /// Set once a picture's work was not done by its deadline: every later
    /// call fails at once.
    stalled: AtomicBool,
    /// Set once the GPU was found done with that work.
    late_work_done: AtomicBool,
    /// The thread the copies into pageable memory are made on (module
    /// docs), started with the first; `None` inside where none starts, and
    /// those calls are made on the caller's thread.
    caller: OnceLock<Option<Calls>>,
    /// Set while a call of the call thread's is in flight, for the tests'
    /// count of calls that touch what it holds meanwhile.
    #[cfg(test)]
    in_flight: AtomicBool,
}

// SAFETY: the handle is used under `calls`, one call at a time, with the
// GPU's context pushed on the calling thread; NVDEC's handles are not tied
// to a thread.
unsafe impl Send for Inner {}
// SAFETY: as above.
unsafe impl Sync for Inner {}

impl Inner {
    /// The decoder's handle, for a call on it, which is made under `calls`
    /// with the GPU's context pushed, or as the decoder is destroyed.
    fn handle(&self) -> CUvideodecoder {
        self.touch();
        self.handle
    }

    /// The decoder's stream, for work queued on it or a question of it.
    fn stream(&self) -> &Stream {
        self.touch();
        &self.stream
    }

    /// Counts, in tests, a use of what a call of the call thread's holds
    /// while it is in flight, which the decoder never makes (module docs).
    fn touch(&self) {
        #[cfg(test)]
        if self.in_flight.load(Ordering::SeqCst) {
            tests::TOUCHED_IN_FLIGHT.fetch_add(1, Ordering::SeqCst);
        }
    }

    /// The call thread, started the first time it is asked for: `None`
    /// where no thread starts.
    fn caller(&self) -> Option<&Calls> {
        self.caller
            .get_or_init(|| Calls::start(CALL_THREAD_NAME))
            .as_ref()
    }

    /// Marks the decoder's work as not done by its deadline: every later
    /// call fails at once.
    fn stall(&self) {
        self.stalled.store(true, Ordering::Release);
    }

    /// `Err` where an earlier picture's work was not done by its deadline.
    fn check_not_stalled(&self) -> Result<(), Error> {
        if self.stalled.load(Ordering::Acquire) {
            return Err(Error::Stalled(
                "an earlier picture of this decoder in time, which it may still be decoding or \
                 copying"
                    .to_owned(),
            ));
        }
        Ok(())
    }

    /// Sets the decoder's coded and target sizes to `size`, a picture's,
    /// so that the next map writes it unscaled. The caller holds `mapping`
    /// and `calls`, with the GPU's context pushed.
    fn reconfigure(&self, size: (u32, u32)) -> Result<(), Error> {
        let inner = self;
        let mut info = reconfiguration(size, inner.spec.surfaces);
        // SAFETY: a live handle, used under `calls`; the info is live and
        // filled.
        let result =
            unsafe { (inner.nvdec.f.cuvidReconfigureDecoder)(inner.handle(), &raw mut info) };
        inner.gpu.cuda().check("cuvidReconfigureDecoder", result)
    }
}

/// A reconfiguration to coded and target sizes of `size`, unscaled, with
/// `surfaces` decode surfaces.
fn reconfiguration(size: (u32, u32), surfaces: u32) -> ffi::CUVIDRECONFIGUREDECODERINFO {
    let (width, height) = size;
    let mut info = ffi::CUVIDRECONFIGUREDECODERINFO::zeroed();
    info.ulWidth = width;
    info.ulHeight = height;
    info.ulTargetWidth = width;
    info.ulTargetHeight = height;
    info.ulNumDecodeSurfaces = surfaces;
    info.display_area.right = i16::try_from(width).unwrap_or(i16::MAX);
    info.display_area.bottom = i16::try_from(height).unwrap_or(i16::MAX);
    info
}

impl Drop for Inner {
    fn drop(&mut self) {
        // SAFETY: the stream is taken once, here, as the decoder goes.
        let stream = unsafe { ManuallyDrop::take(&mut self.stream) };
        let made = Made {
            spare: false,
            gpu: Arc::clone(&self.gpu),
            nvdec: self.nvdec,
            spec: self.spec,
            output: self.output,
            target: *self.mapping.lock(),
            handle: self.handle(),
            stream,
        };
        // No picture holds the decoder: its work is done, or missed its
        // deadline, which leaves the handle in no state to take again.
        if self.stalled.load(Ordering::Acquire) {
            made.destroy();
        } else {
            keep(made);
        }
    }
}

/// A decoder's handle, with what a decoder taking it needs: kept as its last
/// user goes ([`keep`]), or destroyed.
struct Made {
    /// Whether it was made ahead of any stream and none took it yet ([`reserve`]).
    spare: bool,
    gpu: Arc<Gpu>,
    nvdec: &'static Nvdec,
    spec: DecoderSpec,
    output: SurfaceFormat,
    /// The size its post-processing writes a mapped frame at, last set.
    target: (u32, u32),
    handle: CUvideodecoder,
    stream: Stream,
}

// SAFETY: as `Inner`'s: no call is made on a kept handle until a decoder
// takes it, on whichever thread.
unsafe impl Send for Made {}

impl Made {
    /// Destroys the handle, then the stream.
    fn destroy(self) {
        {
            let _current = match self.gpu.push() {
                Ok(current) => current,
                Err(e) => {
                    log::warn!(kind:% = e; "an NVDEC decoder is left undestroyed: {e}");
                    return;
                }
            };
            // SAFETY: the handle was made by cuvidCreateDecoder and is
            // destroyed once, when no picture holds it and no decoder took it.
            let result = unsafe { (self.nvdec.f.cuvidDestroyDecoder)(self.handle) };
            if let Err(e) = self.gpu.cuda().check("cuvidDestroyDecoder", result) {
                log::warn!(kind:% = e; "{e}");
            }
        }
        drop(self.stream);
    }

    /// The bytes of its decode surfaces, as the budget counts them.
    fn bytes(&self) -> u64 {
        surface_bytes(&self.spec)
    }

    /// Reconfigures a taken kept decoder to `size` and at least `surfaces`
    /// decode surfaces, where it was last set to another size or has fewer
    /// (module docs). `Err` where NVDEC refuses it: the caller destroys the
    /// decoder and makes one, so no picture is decoded on the surfaces it had.
    ///
    /// That a reconfiguration may raise the surface count is NVDEC's documented
    /// behaviour: `dynlink_nvcuvid.h` of ffnvcodec-headers 13.1.15.0, the
    /// headers the bindings are checked against, says at lines 505-507, of
    /// `CUVIDPARSERPARAMS::bMemoryOptimize`, "Utilize minimum picIdx from dpb
    /// to allow memory saving at the decoder layer, use
    /// cuvidReconfigureDecoder() to increase the decode surfaces if needed
    /// (perf may get impacted)".
    fn fit(&mut self, size: (u32, u32), surfaces: u32) -> Result<(), Error> {
        let surfaces = surfaces.max(self.spec.surfaces);
        if self.target == size && surfaces == self.spec.surfaces {
            return Ok(());
        }
        #[cfg(test)]
        if tests::FAIL_RESIZE.swap(false, Ordering::SeqCst) {
            return Err(Error::Unsupported(
                "a reconfiguration the test fails".into(),
            ));
        }
        let _current = self.gpu.push()?;
        let mut info = reconfiguration(size, surfaces);
        // SAFETY: a handle no decoder holds, as it was taken from the kept
        // ones; the info is live and filled.
        let result = unsafe { (self.nvdec.f.cuvidReconfigureDecoder)(self.handle, &raw mut info) };
        self.gpu.cuda().check("cuvidReconfigureDecoder", result)?;
        self.target = size;
        self.spec.surfaces = surfaces;
        Ok(())
    }
}

/// The decoders kept for the next decoder of their shape (module docs), the
/// one kept longest first.
static KEPT: Mutex<Vec<Made>> = Mutex::new(Vec::new());

/// The decode surfaces the kept decoders hold at most between them: two 4K
/// 10-bit HEVC decoders of 9 surfaces (224 MiB each), or four at 8 bits.
pub(crate) const KEPT_BYTES: u64 = 512 << 20;

/// Decoders taken from the kept ones, process-wide, for the tests.
#[cfg(test)]
pub(crate) static TAKEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Decoders made (`cuvidCreateDecoder`), process-wide, for the tests.
#[cfg(test)]
pub(crate) static MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The spares kept on `gpu`, for a test of the hardware.
#[cfg(test)]
pub(crate) fn spare_count(gpu: &Gpu) -> usize {
    KEPT.lock()
        .iter()
        .filter(|d| d.spare && d.gpu.context() == gpu.context())
        .count()
}

/// The surfaces of each kept decoder, the one kept longest first, for a test of the hardware.
#[cfg(test)]
pub(crate) fn kept_surfaces() -> Vec<u32> {
    KEPT.lock().iter().map(|made| made.spec.surfaces).collect()
}

/// Destroys every kept decoder, for a test that starts from none.
#[cfg(test)]
pub(crate) fn destroy_kept() {
    destroy_kept_where(|_| true);
}

/// Destroys every decoder kept on `gpu`'s device, each of which holds its context and some of the
/// GPU's memory: whether there was one.
pub(crate) fn destroy_kept_on(gpu: &Gpu) -> bool {
    destroy_kept_where(|made| made.gpu.is_beside(gpu))
}

/// What `make` makes, tried once more where it fails and `empty` then gave up something kept: a
/// kept decoder, a spare one above all, never costs a stream its own on a GPU short of memory.
fn make_in_room<T>(
    mut make: impl FnMut() -> Result<T, Error>,
    empty: impl FnOnce() -> bool,
) -> Result<T, Error> {
    match make() {
        Err(e) if empty() => {
            log::warn!(
                kind:% = e;
                "an NVDEC decoder is made again, the kept ones destroyed: {e}"
            );
            make()
        }
        made => made,
    }
}

/// How long a decoder with every surface is asked for on a GPU that is out of memory, before one
/// without the spare ones is taken: what the GPU's owner gives back at once comes free within it.
const ALL_SURFACES_FOR: Duration = Duration::from_millis(250);

/// What `make` makes of `surfaces` decode surfaces, or, once a GPU without the memory for them was
/// `waited` for long enough ([`ALL_SURFACES_FOR`]), without the spare ones ([`SPARE_SURFACES`]): the
/// references and the picture being decoded keep theirs, and a decode waits for the surface of a
/// picture that has yet to land ([`Decoder::picture_of_size`]), which a spare one saves it.
fn fewer_later<T>(
    surfaces: u32,
    waited: Duration,
    mut make: impl FnMut(u32) -> Result<T, Error>,
) -> Result<T, Error> {
    let fewest = surface_count((surfaces as usize).saturating_sub(SPARE_SURFACES)).max(1);
    match make(surfaces) {
        Err(error)
            if error.is_out_of_memory() && waited >= ALL_SURFACES_FOR && fewest < surfaces =>
        {
            let made = make(fewest)?;
            log::warn!("an NVDEC decoder is made with {fewest} surfaces of the {surfaces} asked");
            Ok(made)
        }
        made => made,
    }
}

fn destroy_kept_where(goes: impl Fn(&Made) -> bool) -> bool {
    let gone: Vec<Made> = {
        let mut kept = KEPT.lock();
        let (gone, stay) = kept.drain(..).partition(goes);
        *kept = stay;
        gone
    };
    let any = !gone.is_empty();
    for made in gone {
        made.destroy();
    }
    any
}

/// The bytes of `spec`'s decode surfaces: 4:2:0's, 4:2:2's or 4:4:4's samples, at one byte
/// a sample, two past 8 bits.
fn surface_bytes(spec: &DecoderSpec) -> u64 {
    // Halves of the luma's samples a picture holds.
    let halves = match spec.chroma {
        ChromaFormat::Yuv444 => 6,
        ChromaFormat::Yuv422 => 4,
        ChromaFormat::Yuv420 | ChromaFormat::Monochrome => 3,
    };
    let samples = u64::from(spec.width) * u64::from(spec.height) * halves / 2;
    let bytes = if spec.bit_depth > 8 { 2 } else { 1 };
    u64::from(spec.surfaces) * samples * bytes
}

/// Whether a kept decoder of `kept` serves `want`, its surfaces clamped as
/// a made one's would be: the same codec, chroma format and bit depth, and its
/// size with surfaces enough, or where `want` takes a larger one
/// ([`takes_larger`]) a size at least `want`'s on each side with surfaces
/// enough, or with any where it takes one with fewer ([`adds_surfaces`]), as
/// many more as it lacks added as it is taken ([`Made::fit`]).
fn serves(kept: &DecoderSpec, want: &DecoderSpec) -> bool {
    let enough = kept.surfaces >= want.surfaces.clamp(1, MAX_SURFACES);
    let fits = if takes_larger(want) {
        kept.width >= want.width && kept.height >= want.height && (enough || adds_surfaces(want))
    } else {
        (kept.width, kept.height) == (want.width, want.height) && enough
    };
    kept.codec == want.codec
        && kept.chroma == want.chroma
        && kept.bit_depth == want.bit_depth
        && fits
}

/// Whether a decoder of `spec` takes a larger kept one: 4:2:0 at 8 or 10 bits,
/// the formats whose pictures the hardware tests decode on a taken larger
/// decoder to their streams' own (H.264, HEVC Main and Main 10, VP9 profiles 0
/// and 2, AV1 Main). The others, monochrome, 4:2:2, 4:4:4 and 12 bits, take one
/// of their own size with surfaces enough alone (docs/video/bugs.md, D32).
fn takes_larger(spec: &DecoderSpec) -> bool {
    spec.chroma == ChromaFormat::Yuv420 && matches!(spec.bit_depth, 8 | 10)
}

/// Whether a decoder of `spec` takes a kept one with fewer surfaces than it
/// asks, which is given as many more as it lacks ([`Made::fit`]): the formats
/// that take a larger one ([`takes_larger`]) but VP9, the ones whose streams
/// the hardware tests decode on a kept decoder given more surfaces to a made
/// one's pictures (H.264, HEVC Main and Main 10, AV1 Main). A kept 1024x1024
/// VP9 decoder made with 2 surfaces, reconfigured to a 640x360 libvpx stream
/// and the 11 surfaces its decoder asks, `cuvidReconfigureDecoder` returning
/// success, did not decode the stream's second sample, a superframe whose two
/// frames take surfaces 1 and 2: `cuvidDecodePicture` answered
/// `CUDA_ERROR_INVALID_VALUE`, where a decoder made for the stream decodes it
/// (**measured** on an RTX 3090, driver 620.70.06, 2026-12-03, job 83719;
/// docs/video/bugs.md, D32).
fn adds_surfaces(spec: &DecoderSpec) -> bool {
    takes_larger(spec) && spec.codec != NvdecCodec::Vp9
}

/// Of `kept`, the one to take for `want`: one of its size first, then the
/// smallest larger one that serves it, so that a larger one stays for a larger
/// stream; among those, one with surfaces enough before one short of them,
/// then the one whose surfaces are nearest the asked, then the one kept
/// longest.
fn pick(kept: impl Iterator<Item = DecoderSpec>, want: &DecoderSpec) -> Option<usize> {
    kept.enumerate()
        .filter(|(_, spec)| serves(spec, want))
        .min_by_key(|(i, spec)| {
            let larger = (spec.width, spec.height) != (want.width, want.height);
            let asked = want.surfaces.clamp(1, MAX_SURFACES);
            let area = u64::from(spec.width) * u64::from(spec.height);
            let short = spec.surfaces < asked;
            (larger, short, area, spec.surfaces.abs_diff(asked), *i)
        })
        .map(|(i, _)| i)
}

/// How many of `bytes`, oldest first, go for the rest to fit `budget`.
fn over_budget(bytes: &[u64], budget: u64) -> usize {
    let mut total: u64 = bytes.iter().sum();
    bytes
        .iter()
        .take_while(|b| {
            let over = total > budget;
            total -= **b;
            over
        })
        .count()
}

/// Keeps `made`, and destroys kept decoders past the budget: the spares, which lie first
/// ([`reserve`]), then the ones longest kept.
fn keep(made: Made) {
    let gone: Vec<Made> = {
        let mut kept = KEPT.lock();
        kept.push(made);
        let bytes: Vec<u64> = kept.iter().map(Made::bytes).collect();
        let over = over_budget(&bytes, KEPT_BYTES);
        kept.drain(..over).collect()
    };
    for made in gone {
        made.destroy();
    }
}

/// A kept decoder that serves `spec` on `gpu`, taken: one made in its
/// context, which the kept decoder's own GPU keeps retained.
fn take_kept(gpu: &Gpu, spec: &DecoderSpec) -> Option<Made> {
    let mut kept = KEPT.lock();
    let at = pick_on_gpu(
        (kept.iter()).map(|made| (made.gpu.context() == gpu.context(), made.spec)),
        spec,
    )?;
    Some(kept.remove(at))
}

/// Of `kept`, each with whether it was made on the asked GPU, the one to take
/// for `want` ([`pick`]) of those made on it: one made on another GPU is never
/// taken, whatever its size and surfaces.
fn pick_on_gpu(
    kept: impl Iterator<Item = (bool, DecoderSpec)>,
    want: &DecoderSpec,
) -> Option<usize> {
    let on_gpu: Vec<(usize, DecoderSpec)> = (kept.enumerate())
        .filter_map(|(i, (on, spec))| on.then_some((i, spec)))
        .collect();
    pick(on_gpu.iter().map(|&(_, spec)| spec), want).map(|at| on_gpu[at].0)
}

mod reserve;

/// An NVDEC decoder.
pub(crate) struct Decoder {
    inner: Arc<Inner>,
    /// The size it was asked for, its pictures': its surfaces' where it was
    /// made, no larger where it was taken kept.
    size: (u32, u32),
    /// Whether it was made with fewer surfaces than asked ([`fewer_later`]).
    no_spares: bool,
}

impl Decoder {
    /// A decoder on `gpu` for `spec`, once NVDEC says it decodes it: the
    /// codec at the chroma format and the bit depth, within its sizes and
    /// macroblock count, into the output format of both. A kept one is taken
    /// only then, so a size NVDEC refuses is refused as before, though a larger
    /// kept decoder would hold it.
    pub(crate) fn new(gpu: impl Into<GpuSource>, spec: &DecoderSpec) -> Result<Self, Error> {
        let source = gpu.into();
        let gpu = source.gpu()?;
        let nvdec = Nvdec::get()?;
        let caps = decode_capabilities(&gpu, spec.codec, spec.chroma, spec.bit_depth)?;
        if !caps.supported {
            return Err(Error::Unsupported(format!(
                "NVDEC does not decode {:?} at {:?}, {} bits",
                spec.codec, spec.chroma, spec.bit_depth
            )));
        }
        let macroblocks = u64::from(spec.width.div_ceil(16)) * u64::from(spec.height.div_ceil(16));
        if spec.width < caps.min_width || spec.height < caps.min_height {
            return Err(Error::TooSmall(format!(
                "NVDEC decodes {:?} from {}x{}, not {}x{}",
                spec.codec, caps.min_width, caps.min_height, spec.width, spec.height
            )));
        }
        if spec.width > caps.max_width
            || spec.height > caps.max_height
            || macroblocks > u64::from(caps.max_macroblocks)
        {
            return Err(Error::Unsupported(format!(
                "NVDEC decodes {:?} up to {}x{} ({} macroblocks), not {}x{}",
                spec.codec,
                caps.max_width,
                caps.max_height,
                caps.max_macroblocks,
                spec.width,
                spec.height
            )));
        }
        // 8 bits decode into NV12; deeper into P016, whose samples are
        // P010's for 10 bits: the value in the high bits. 4:2:2 into NV16
        // and P216, laid out as NV12 and P016 with the chroma as tall as the
        // luma; 4:4:4 into its three planes, of 8 bits or of 16 the same way.
        let output = match (spec.chroma, spec.bit_depth > 8) {
            (ChromaFormat::Yuv444, false) => SurfaceFormat::Yuv444,
            (ChromaFormat::Yuv444, true) => SurfaceFormat::Yuv444_16Bit,
            (ChromaFormat::Yuv422, false) => SurfaceFormat::Nv16,
            (ChromaFormat::Yuv422, true) => SurfaceFormat::P216,
            (_, true) => SurfaceFormat::P016,
            (_, false) => SurfaceFormat::Nv12,
        };
        if !caps.output_formats.contains(&output) {
            return Err(Error::Unsupported(format!(
                "NVDEC writes {:?} at {} bits as {:?}, not {output:?}",
                spec.codec, spec.bit_depth, caps.output_formats
            )));
        }
        if let Some(mut made) = take_kept(&gpu, spec) {
            let size = (spec.width, spec.height);
            // To the asked size, and to the asked surfaces where it has fewer,
            // as `dynlink_nvcuvid.h` of ffnvcodec-headers 13.1.15.0 documents
            // at lines 505-507 (quoted at `Made::fit`); refused, it is
            // destroyed and one made below with the asked surfaces.
            match made.fit(size, spec.surfaces.clamp(1, MAX_SURFACES)) {
                Ok(()) => {
                    #[cfg(test)]
                    TAKEN.fetch_add(1, Ordering::Relaxed);
                    reserve::requested(&source, &gpu, *spec, output);
                    return Ok(Self::of(made, size, source));
                }
                Err(e) => {
                    // Destroyed, never kept again; one is made.
                    log::warn!(kind:% = e; "a kept NVDEC decoder is not reconfigured: {e}");
                    made.destroy();
                }
            }
        }
        let asked = spec.surfaces.clamp(1, MAX_SURFACES);
        let of = |surfaces| {
            let spec = DecoderSpec { surfaces, ..*spec };
            make_in_room(
                || Self::make(&gpu, nvdec, &spec, output),
                || destroy_kept_on(&gpu),
            )
        };
        let said = DecoderSpec {
            surfaces: asked,
            ..*spec
        };
        let what = || format!("{}, {}", said.says(), gpu.memory_said());
        let made = made_in_room(&**wait::runtime(), source.room(), what, |waited| {
            fewer_later(asked, waited, of)
        })?;
        reserve::requested(&source, &made.gpu, *spec, output);
        let no_spares = made.spec.surfaces < asked;
        let decoder = Self::of(made, (spec.width, spec.height), source);
        Ok(Self {
            no_spares,
            ..decoder
        })
    }

    /// Makes a decoder for `spec`, which NVDEC said it decodes into `output` ([`Decoder::new`]).
    /// No lock of the crate's is held for it.
    fn make(
        gpu: &Arc<Gpu>,
        nvdec: &'static Nvdec,
        spec: &DecoderSpec,
        output: SurfaceFormat,
    ) -> Result<Made, Error> {
        let surfaces = spec.surfaces.clamp(1, MAX_SURFACES);
        let width = c_ulong::from(spec.width);
        let height = c_ulong::from(spec.height);
        let mut info = ffi::CUVIDDECODECREATEINFO::zeroed();
        info.ulWidth = width;
        info.ulHeight = height;
        info.ulNumDecodeSurfaces = c_ulong::from(surfaces);
        info.CodecType = spec.codec.raw();
        info.ChromaFormat = spec.chroma.raw();
        info.ulCreationFlags = ffi::cudaVideoCreate_PreferCUVID;
        info.bitDepthMinus8 = c_ulong::from(spec.bit_depth.saturating_sub(8));
        info.ulMaxWidth = width;
        info.ulMaxHeight = height;
        info.display_area.right = i16::try_from(spec.width).unwrap_or(i16::MAX);
        info.display_area.bottom = i16::try_from(spec.height).unwrap_or(i16::MAX);
        info.OutputFormat = output.raw();
        info.DeinterlaceMode = ffi::cudaVideoDeinterlaceMode_Weave;
        info.ulTargetWidth = width;
        info.ulTargetHeight = height;
        info.ulNumOutputSurfaces = OUTPUT_SURFACES;
        let stream = Stream::new(gpu)?;
        let mut handle: CUvideodecoder = std::ptr::null_mut();
        {
            let _current = gpu.push()?;
            #[cfg(any(test, feature = "testkit"))]
            crate::nvidia::room::refused::decoder_of(surfaces)?;
            // SAFETY: the info is live and filled; the handle is written.
            let result = unsafe { (nvdec.f.cuvidCreateDecoder)(&raw mut handle, &raw mut info) };
            gpu.cuda().check("cuvidCreateDecoder", result)?;
        }
        #[cfg(test)]
        MADE.fetch_add(1, Ordering::Relaxed);
        let size = (spec.width, spec.height);
        Ok(Made {
            spare: false,
            gpu: Arc::clone(gpu),
            nvdec,
            spec: DecoderSpec { surfaces, ..*spec },
            output,
            target: size,
            handle,
            stream,
        })
    }

    /// The decoder over `made`, made or kept, for pictures of `size`, no
    /// larger than its surfaces: every surface free. `source` is what its GPU
    /// was had from.
    fn of(made: Made, size: (u32, u32), source: GpuSource) -> Self {
        let Made {
            spare: _,
            gpu,
            nvdec,
            spec,
            output,
            target,
            handle,
            stream,
        } = made;
        let surface_count = c_int::try_from(spec.surfaces).unwrap_or(1);
        Self {
            no_spares: false,
            inner: Arc::new(Inner {
                gpu,
                _source: source,
                nvdec,
                handle,
                spec,
                output,
                calls: Mutex::new(()),
                mapping: Mutex::new(target),
                free: Mutex::new((0..surface_count).rev().collect()),
                staging: Mutex::new(Staging::None),
                stream: ManuallyDrop::new(stream),
                stalled: AtomicBool::new(false),
                late_work_done: AtomicBool::new(false),
                caller: OnceLock::new(),
                #[cfg(test)]
                in_flight: AtomicBool::new(false),
            }),
            size,
        }
    }

    /// The size it was asked for, its pictures': no larger than its
    /// surfaces', which are a kept decoder's where it took one.
    pub(crate) fn size(&self) -> (u32, u32) {
        self.size
    }

    /// Whether a picture's work ran past its deadline and the GPU was since found done with it: the
    /// decoder takes no picture again, but its session may make another.
    pub(crate) fn late_work_done(&self) -> bool {
        self.inner.late_work_done.load(Ordering::Acquire)
    }

    /// A free surface for a new picture of the asked size.
    pub(crate) fn picture(&self) -> Result<Picture, Error> {
        self.picture_of_size(self.size())
    }

    /// A free surface for a new picture mapped at `size`, no larger than
    /// its surfaces'. NVDEC decodes it at its own size into the surface, and scales it to
    /// the decoder's target size when it is mapped, so it is mapped with
    /// the decoder reconfigured to `size` ([`Picture::read_back`]). A decoder made without its
    /// spare surfaces ([`fewer_later`]) waits for one a picture lands from, for as long as any work
    /// of the GPU's is waited for.
    pub(crate) fn picture_of_size(&self, size: (u32, u32)) -> Result<Picture, Error> {
        let free = || self.inner.free.lock().pop();
        let index = match free() {
            None if self.no_spares => wait::poll(wait::deadline(), free),
            index => index,
        };
        let index = index.ok_or(Error::OutOfSurfaces)?;
        Ok(Picture {
            index,
            size: Mutex::new(size),
            inner: Arc::clone(&self.inner),
            hold: Arc::new(SurfaceHold {
                index,
                inner: Arc::clone(&self.inner),
            }),
            stand_in: false,
            copied_failed: AtomicU32::new(0),
        })
    }

    /// Decodes one picture of `bitstream`: `params` names its surface and
    /// its references, and `slices` where its slices lie, each within the
    /// bitstream. `params` is pointed at both for the call.
    pub(crate) fn decode(
        &self,
        params: &mut ffi::CUVIDPICPARAMS,
        bitstream: &[u8],
        slices: Slices<'_>,
    ) -> Result<(), Error> {
        let len = u32::try_from(bitstream.len())
            .map_err(|_| Error::Unsupported("a picture over 4 GiB".into()))?;
        let (count, offsets) = slices.offsets(len)?;
        params.nBitstreamDataLen = len;
        params.nNumSlices = count;
        let inner = &self.inner;
        let _calls = inner.calls.lock();
        inner.check_not_stalled()?;
        params.pBitstreamData = bitstream.as_ptr();
        params.pSliceDataOffsets = offsets;
        let _current = inner.gpu.push()?;
        // SAFETY: a live handle; the parameters live for the call, and
        // point at the bitstream and the slices' offsets, borrowed for it,
        // each offset within the bitstream (checked). NVDEC copies them.
        let result = unsafe { (inner.nvdec.f.cuvidDecodePicture)(inner.handle(), params) };
        inner.gpu.cuda().check("cuvidDecodePicture", result)
    }

    /// Decodes one picture of `nals`, its H.264 slices or HEVC slice
    /// segments, as [`Decoder::decode`] does: sent as an Annex B stream,
    /// each NAL unit after a three-byte start code, with
    /// `pSliceDataOffsets` giving where each starts. Where `in_place` holds
    /// the sample the units lie in, and they lie there as one run
    /// ([`one_run`]), that run of the sample is sent as it is, with no copy
    /// gathered; otherwise the units are gathered into one. Each is counted.
    pub(crate) fn decode_nals<'a>(
        &self,
        params: &mut ffi::CUVIDPICPARAMS,
        nals: impl Iterator<Item = &'a [u8]> + Clone,
        in_place: &mut InPlace,
    ) -> Result<(), Error> {
        match in_place
            .sample()
            .map(|sample| one_run(sample, nals.clone()))
        {
            Some(Some((run, starts))) => {
                let decoded = self.decode(params, run, Slices::Starts(&starts));
                in_place.in_place += 1;
                return decoded;
            }
            Some(None) => in_place.gathered += 1,
            None => {}
        }
        let (bitstream, starts) = annex_b(nals)?;
        self.decode(params, &bitstream, Slices::Starts(&starts))
    }
}

/// `decoder`, the one made for the active SPS; an error before one is.
pub(crate) fn active(decoder: Option<&Decoder>) -> Result<&Decoder, Error> {
    decoder.ok_or_else(|| Error::Unsupported("decoding before an SPS is active".into()))
}

/// The sample, an Annex B access unit, an accelerator's pictures are being
/// decoded from, for the decodes of its slices to send in place
/// ([`Decoder::decode_nals`]), and the decodes sent so and gathered.
#[derive(Debug, Default)]
pub(crate) struct InPlace {
    /// The sample's first byte's address and its length, while it is set.
    sample: Option<(usize, usize)>,
    /// Pictures sent as a run of their sample.
    pub(crate) in_place: u64,
    /// Pictures of a set sample whose units were gathered.
    pub(crate) gathered: u64,
}

impl InPlace {
    /// Takes `sample` as the one the next pictures are decoded from, until
    /// [`Self::clear`].
    ///
    /// # Safety
    ///
    /// `sample` stays borrowed, and as it is, until [`Self::clear`] is
    /// called: the codec decoder's one call on it.
    pub(crate) unsafe fn set(&mut self, sample: &[u8]) {
        self.sample = Some((sample.as_ptr().expose_provenance(), sample.len()));
    }

    /// No sample is set.
    pub(crate) fn clear(&mut self) {
        self.sample = None;
    }

    /// The sample set.
    fn sample(&self) -> Option<&[u8]> {
        let (at, len) = self.sample?;
        // SAFETY: the bytes `set` was given, still borrowed and as they
        // were until `clear` (its contract), which is the only way out of
        // the decode that reads them.
        Some(unsafe { std::slice::from_raw_parts(std::ptr::with_exposed_provenance(at), len) })
    }
}

/// `nals`, units of `sample`, as one run of it: the bytes from the first
/// unit's three-byte start code to the last unit's end, where each unit
/// lies in `sample` after a start code and nothing but zeros lies between
/// one unit's end and the next's start code (the zero byte a four-byte
/// start code begins with, or `trailing_zero_8bits`), and where each starts
/// in that run. `None` where they lie otherwise: in other memory, out of
/// order, or with another unit between them (an SEI amid the slices).
pub(crate) fn one_run<'s, 'a>(
    sample: &'s [u8],
    nals: impl Iterator<Item = &'a [u8]>,
) -> Option<(&'s [u8], Vec<u32>)> {
    let base = sample.as_ptr().addr();
    let mut first = None;
    let mut end = 0;
    let mut starts = Vec::new();
    for nal in nals {
        let at = nal.as_ptr().addr().checked_sub(base)?;
        let unit_end = at.checked_add(nal.len())?;
        let start = at.checked_sub(3)?;
        if nal.is_empty() || unit_end > sample.len() || sample.get(start..at)? != [0, 0, 1] {
            return None;
        }
        let run_start = *first.get_or_insert(start);
        if !starts.is_empty() && (start < end || sample.get(end..start)?.iter().any(|&b| b != 0)) {
            return None;
        }
        starts.push(u32::try_from(start - run_start).ok()?);
        end = unit_end;
    }
    Some((sample.get(first?..end)?, starts))
}

/// One decode surface, held until dropped.
pub(crate) struct Picture {
    index: c_int,
    /// The size it is mapped at: the frame's own, or that rounded up to
    /// even sides, as the codec maps it.
    size: Mutex<(u32, u32)>,
    inner: Arc<Inner>,
    /// The surface's hold, shared with the pictures that stand in for a
    /// lost frame from this one.
    hold: Arc<SurfaceHold>,
    /// Whether it stands in for a lost frame ([`Picture::stand_in`]).
    stand_in: bool,
    /// NVDEC's status of a decode it answered failed that a copy copied all the same
    /// ([`OnFailed::Copy`]), 0 for none.
    copied_failed: AtomicU32,
}

/// What a copy of a picture does where NVDEC answers its decode failed
/// (`cuvidDecodeStatus_Error` or `cuvidDecodeStatus_Error_Concealed`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OnFailed {
    /// The copy fails, as [`Error::DecodeFailed`], and copies nothing.
    Refuse,
    /// The picture is copied as NVDEC left its surface, and the status kept
    /// ([`Picture::copied_failed`]).
    Copy,
}

/// A decode surface no new picture may take: its index goes back to the
/// free ones when the last picture of it goes.
struct SurfaceHold {
    index: c_int,
    inner: Arc<Inner>,
}

impl Drop for SurfaceHold {
    fn drop(&mut self) {
        self.inner.free.lock().push(self.index);
    }
}

/// A rectangle of a picture, in luma samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Crop {
    pub(crate) x: u32,
    pub(crate) y: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
}

/// A host plane to copy into.
pub(crate) struct HostPlane<'a> {
    pub(crate) bytes: &'a mut [u8],
    pub(crate) bytes_per_row: usize,
    pub(crate) rows: u32,
}

/// The staging memory a decoder copies mapped pictures into (ours): CUDA's
/// page-locked host memory, which a copy from the GPU fills by DMA, where
/// the driver copies into pageable memory through a bounce buffer of its
/// own; pageable memory where CUDA gives none, which the copies into return
/// only once done, and so are made on the call thread (module docs).
enum Staging {
    None,
    Pinned(Pinned),
    Pageable(Vec<u8>),
}

impl Staging {
    /// Makes it `needed` bytes or more, keeping what it is where it is
    /// that large already.
    fn make_room(&mut self, gpu: &Arc<Gpu>, needed: usize) {
        if self.bytes_mut().len() >= needed {
            return;
        }
        *self = Staging::None;
        #[cfg(test)]
        if tests::PAGEABLE.get() {
            *self = Staging::Pageable(vec![0; needed]);
            return;
        }
        *self = match Pinned::new(gpu, needed) {
            Ok(pinned) => Staging::Pinned(pinned),
            Err(error) => {
                log::warn!(
                    kind:% = error;
                    "no page-locked staging memory of {needed} bytes, so this decoder's \
                     pictures are copied through pageable memory: {error}"
                );
                Staging::Pageable(vec![0; needed])
            }
        };
    }

    /// Whether a copy into it returns only once done.
    fn is_pageable(&self) -> bool {
        matches!(self, Staging::Pageable(_))
    }

    fn bytes(&self) -> &[u8] {
        match self {
            Staging::None => &[],
            Staging::Pinned(pinned) => pinned.bytes(),
            Staging::Pageable(bytes) => bytes,
        }
    }

    fn bytes_mut(&mut self) -> &mut [u8] {
        match self {
            Staging::None => &mut [],
            Staging::Pinned(pinned) => pinned.bytes_mut(),
            Staging::Pageable(bytes) => bytes,
        }
    }
}

/// A picture read back into its decoder's staging memory
/// ([`Picture::read_back`]), held there until dropped.
pub(crate) struct PictureReadBack<'a> {
    staging: crate::core::sync::MutexGuard<'a, Staging>,
    /// The luma and the chroma, where they lie in `staging`: the chroma's interleaved plane, or
    /// Cb's and Cr's ([`Picture::plane_count`]).
    planes: Vec<StagedPlane>,
}

/// Where a plane lies in the staging memory: `rows` rows of `row_bytes`
/// each, packed, from `offset`.
#[derive(Clone, Copy, Debug)]
struct StagedPlane {
    offset: usize,
    row_bytes: usize,
    rows: u32,
}

impl StagedPlane {
    /// Its bytes.
    fn len(self) -> usize {
        self.row_bytes * usize::try_from(self.rows).unwrap_or(0)
    }

    /// It as a plane to copy into, in `bytes`, the staging memory from its
    /// offset on.
    fn host(self, bytes: &mut [u8]) -> HostPlane<'_> {
        HostPlane {
            bytes: &mut bytes[..self.len()],
            bytes_per_row: self.row_bytes,
            rows: self.rows,
        }
    }
}

impl PictureReadBack<'_> {
    /// The luma and the chroma as they lie in the staging memory: each
    /// plane's bytes, its rows' bytes, packed, and its rows.
    pub(crate) fn planes(&self) -> Vec<(&[u8], usize, u32)> {
        (self.planes.iter())
            .map(|plane| {
                let bytes = &self.staging.bytes()[plane.offset..plane.offset + plane.len()];
                (bytes, plane.row_bytes, plane.rows)
            })
            .collect()
    }
}

impl Picture {
    /// The surface's index, which NVDEC's parameters name it by.
    pub(crate) fn index(&self) -> c_int {
        self.index
    }

    /// The GPU its decoder runs on.
    pub(crate) fn gpu(&self) -> &Arc<Gpu> {
        &self.inner.gpu
    }

    /// Whether it is one of `decoder`'s surfaces, which `decoder`'s
    /// pictures may name as a reference.
    pub(crate) fn is_of(&self, decoder: &Decoder) -> bool {
        Arc::ptr_eq(&self.inner, &decoder.inner)
    }

    /// Another picture of this one's surface, to stand in for a lost frame
    /// that later frames predict from (ours). NVDEC's surfaces are written
    /// by a decode alone, and a decoded surface is decoded into again only
    /// once no picture holds it, so the stand-in holds what this one holds
    /// for as long as it lives.
    pub(crate) fn stand_in(&self) -> Self {
        Self {
            index: self.index,
            size: Mutex::new(self.size()),
            inner: Arc::clone(&self.inner),
            hold: Arc::clone(&self.hold),
            stand_in: true,
            copied_failed: AtomicU32::new(0),
        }
    }

    /// Whether it stands in for a lost frame.
    pub(crate) fn is_stand_in(&self) -> bool {
        self.stand_in
    }

    /// NVDEC's status of its decode, where NVDEC answered it failed and a copy
    /// ([`OnFailed::Copy`]) copied it all the same.
    pub(crate) fn copied_failed(&self) -> Option<u32> {
        let status = self.copied_failed.load(Ordering::Acquire);
        (status != 0).then_some(status)
    }

    /// The size it is mapped at.
    pub(crate) fn size(&self) -> (u32, u32) {
        *self.size.lock()
    }

    /// Bytes a sample of the output: 1 for NV12, NV16 and 4:4:4's 8 bits, 2 for P016, P216 and
    /// 4:4:4's 16.
    pub(crate) fn bytes_per_sample(&self) -> usize {
        match self.inner.output {
            SurfaceFormat::P016 | SurfaceFormat::Yuv444_16Bit | SurfaceFormat::P216 => 2,
            SurfaceFormat::Nv12 | SurfaceFormat::Yuv444 | SurfaceFormat::Nv16 => 1,
        }
    }

    /// The planes its output has: 2, luma then interleaved chroma (NV12, P016, NV16, P216),
    /// or 3, luma, Cb and Cr, each as large (4:4:4's).
    pub(crate) fn plane_count(&self) -> usize {
        if self.chroma() == ChromaFormat::Yuv444 {
            3
        } else {
            2
        }
    }

    /// Its output's chroma format: 4:2:0 (NV12, P016), 4:2:2 (NV16, P216) or 4:4:4.
    pub(crate) fn chroma(&self) -> ChromaFormat {
        match self.inner.output {
            SurfaceFormat::Nv12 | SurfaceFormat::P016 => ChromaFormat::Yuv420,
            SurfaceFormat::Nv16 | SurfaceFormat::P216 => ChromaFormat::Yuv422,
            SurfaceFormat::Yuv444 | SurfaceFormat::Yuv444_16Bit => ChromaFormat::Yuv444,
        }
    }

    /// Waits for the picture's decode, and copies `crop` of it into the
    /// decoder's staging memory: luma, then chroma (interleaved Cb and Cr,
    /// half as tall, or 4:2:2's as tall, or 4:4:4's Cb and Cr planes,
    /// [`Self::plane_count`]),
    /// each row packed. Every call into the driver a copy
    /// needs is made here: the map, the copies and the unmap, each wait
    /// bounded (module docs). What it returns holds the crop for the CPU's
    /// copies alone ([`PictureReadBack::planes`]), and holds the staging
    /// memory until dropped. A decode NVDEC reports as failed is
    /// [`Error::DecodeFailed`], or copied as NVDEC left it, as `on_failed`
    /// says. Work not done by `deadline` is [`Error::Stalled`], and the
    /// staging memory, which its copies may still write, is kept with it.
    pub(crate) fn read_back(
        &self,
        crop: Crop,
        deadline: &wait::Deadline,
        on_failed: OnFailed,
    ) -> Result<PictureReadBack<'_>, Error> {
        let inner = &self.inner;
        let mut staging = inner.staging.lock();
        // SAFETY: the destinations are slices of the staging memory, pageable
        // as `Staging` says, or page-locked: `staging`'s lock is held until
        // `with_mapped` has waited for the copies, or the memory is kept
        // with them where they are not done by its deadline (below).
        let mapped = unsafe {
            self.with_mapped(crop, (deadline, Delay::none()), on_failed, |mapped| {
                let mut planes = Vec::with_capacity(mapped.rows.len());
                let mut offset = 0;
                for (&row_bytes, &rows) in mapped.row_bytes.iter().zip(&mapped.rows) {
                    let plane = StagedPlane {
                        offset,
                        row_bytes,
                        rows,
                    };
                    offset += plane.len();
                    planes.push(plane);
                }
                staging.make_room(&inner.gpu, offset);
                let pageable = staging.is_pageable();
                let mut rest = staging.bytes_mut();
                let mut destinations = Vec::with_capacity(planes.len());
                for &plane in &planes {
                    let (bytes, after) = std::mem::take(&mut rest).split_at_mut(plane.len());
                    rest = after;
                    let to = plane.host(bytes);
                    destinations.push(Destination {
                        at: Memory::Host(to.bytes.as_mut_ptr()),
                        len: to.bytes.len(),
                        bytes_per_row: to.bytes_per_row,
                        rows: to.rows,
                    });
                }
                let copies = Copies {
                    planes: mapped.planes(destinations),
                    pageable,
                };
                (copies, planes)
            })
        };
        let planes = match mapped {
            Ok(copied) => copied?,
            Err(Missed::Failed(error)) => return Err(error),
            Err(Missed::Stalled(mut unfinished)) => {
                // The copies may still write the staging memory: it goes
                // with the work, and the decoder makes no other, as it
                // fails every later call. Nothing it writes is lent.
                unfinished.keep_also(Box::new(std::mem::replace(&mut *staging, Staging::None)));
                unfinished.lent = false;
                return Err(unfinished.keep());
            }
        };
        Ok(PictureReadBack { staging, planes })
    }

    /// Waits for the picture's decode, and copies `crop` of it straight
    /// into `destinations`, a plane each ([`Self::plane_count`]: luma and
    /// chroma, or luma, Cb and Cr), as much as fits: host memory the caller
    /// registered with CUDA (`crate::nvidia::zero_copy`), which the GPU writes by
    /// DMA, or memory of the GPU's own, another API's imported on the
    /// picture's GPU (`crate::nvidia::external`), which a copy within the GPU
    /// fills; with no staging and no copy by the CPU either way. The outer
    /// `Err` is the picture's, as [`Self::read_back`]'s: its map, a decode
    /// NVDEC reports as failed where `on_failed` refuses it, or work not done
    /// by `deadline`, which is kept with `written` until the GPU is done. The
    /// inner is the copy's, after which the destinations may hold part of the
    /// picture.
    ///
    /// # Safety
    ///
    /// Each destination's `len` bytes from `at` are host memory the caller
    /// registered with CUDA, or the picture's GPU's memory at an address of
    /// its context, which the caller keeps mapped and writable through the
    /// call, which nothing else writes meanwhile, and which `written` keeps
    /// so for as long as it lives: the copies may write it after the call,
    /// where they are not done by its deadline.
    pub(crate) unsafe fn write_into(
        &self,
        crop: Crop,
        destinations: Vec<Destination>,
        written: Vec<Box<dyn Any + Send>>,
        deadline: &wait::Deadline,
        on_failed: OnFailed,
    ) -> Result<Result<(), Error>, Error> {
        if destinations.len() != self.plane_count() {
            return Ok(Err(Error::Unsupported(format!(
                "{} planes of a picture of {}",
                destinations.len(),
                self.plane_count()
            ))));
        }
        // A test's slow device ([`Point::WriteWait`]): none in any other build.
        let delay = video_delay::at(Point::WriteWait);
        // SAFETY: the caller's destinations, registered with CUDA, which
        // `written` keeps, as the function's contract says.
        let mapped = unsafe {
            self.with_mapped(crop, (deadline, delay), on_failed, |mapped| {
                let copies = Copies {
                    planes: mapped.planes(destinations),
                    pageable: false,
                };
                (copies, ())
            })
        };
        match mapped {
            Ok(copied) => Ok(copied),
            Err(Missed::Failed(error)) => Err(error),
            Err(Missed::Stalled(mut unfinished)) => {
                for kept in written {
                    unfinished.keep_also(kept);
                }
                // A decode not done by its deadline had no copy made: the
                // destinations are written by nothing it kept.
                unfinished.lent = !matches!(unfinished.waiting, Waiting::Decode);
                Err(unfinished.keep())
            }
        }
    }

    /// Waits for the picture's decode, maps it, gives `plan` where `crop` of
    /// it lies on the GPU, makes the copies `plan` gives (the luma's, then
    /// the chroma's) and waits for them, and unmaps it, on every path. The
    /// decoder's handle is held, with the GPU's context pushed, for each call
    /// alone: each ask after the decode, the reconfiguration and map, and the
    /// unmap, and for copies into pageable memory while they are made; so the
    /// decoder's next picture reaches NVDEC while this one decodes, and while
    /// its copies run. Its output surface ([`Inner::mapping`]) is held from
    /// the reconfiguration and map to the unmap, and the picture, which this
    /// borrows, keeps its decode surface, which no later decode takes, until
    /// then. Each wait asks after its work until `deadline`
    /// (module docs): copies into pageable memory are made on the
    /// call thread, and their answer waited for, the rest queued on the
    /// decoder's stream, and the stream asked after. A decode NVDEC answered
    /// failed is the outer `Err` where `on_failed` refuses it ([`after_status`]),
    /// and is otherwise mapped and copied as any, its status kept
    /// ([`Self::copied_failed`]). The outer `Err` is the map's, the decode's,
    /// the unmap's, or the work's not done by its deadline; the inner the
    /// copies'.
    ///
    /// # Safety
    ///
    /// The destinations `plan` gives are writable until the copies are
    /// done, which nothing else reaches meanwhile, and which the caller
    /// keeps so with the work where it is not done by its deadline
    /// ([`Missed::Stalled`]). Those it calls pageable are host memory, and
    /// the others page-locked or registered with CUDA, or the GPU's own
    /// memory at an address of its context.
    unsafe fn with_mapped<T>(
        &self,
        crop: Crop,
        (deadline, delay): (&wait::Deadline, Delay),
        on_failed: OnFailed,
        plan: impl FnOnce(&Mapped) -> (Copies, T),
    ) -> Result<Result<T, Error>, Missed> {
        let inner = &self.inner;
        let deadline = deadline.at();
        // A test's slow decode ([`Point::DecodeWait`]): none in any other build.
        let decoding = video_delay::at(Point::DecodeWait);
        // The decode is asked after first, so that the map finds it done, with the handle held
        // for each ask alone: the decoder's next picture goes to NVDEC meanwhile, and decodes
        // while this one is copied.
        let status = wait::poll(deadline, || {
            if decoding.holds() {
                return None;
            }
            let asked = (|| {
                let _calls = inner.calls.lock();
                inner.check_not_stalled()?;
                let _current = inner.gpu.push()?;
                Ok::<_, Error>(decode_status(inner, self.index))
            })();
            match asked {
                Ok(Some(ffi::cuvidDecodeStatus_InProgress)) => None,
                asked => Some(asked),
            }
        });
        let Some(status) = status else {
            return Err(self.stalled(Waiting::Decode, None, decoding));
        };
        if let Some(failed) = after_status(status?, on_failed)? {
            self.copied_failed.store(failed, Ordering::Release);
        }
        // The output surface, held to the unmap: no other picture is mapped meanwhile, nor the
        // decoder reconfigured.
        let mut target = inner.mapping.lock();
        let _current = inner.gpu.push()?;
        let size = self.size();
        let frame = {
            let _calls = inner.calls.lock();
            inner.check_not_stalled()?;
            if *target != size {
                inner.reconfigure(size)?;
                *target = size;
            }
            #[cfg(test)]
            tests::before_map(inner.stream().raw());
            MappedFrame::map(inner, self.index)?
        };
        let mapped = Mapped::of(
            frame.address,
            frame.pitch,
            size,
            crop,
            self.bytes_per_sample(),
            self.chroma(),
        )?;
        let (copies, planned) = plan(&mapped);
        #[cfg(windows)]
        let asynchronous = !copies.pageable;
        let copied = match copies.pageable.then(|| inner.caller()).flatten() {
            Some(caller) => {
                // Held while the call thread's copies are in flight: nothing of the decoder's is
                // touched meanwhile (module docs).
                let _calls = inner.calls.lock();
                let order = PageableCopies {
                    inner: Arc::clone(inner),
                    copies,
                };
                let copying = caller.call(move || order.make());
                match caller.answer_by(&copying, deadline) {
                    Ok(copied) => copied,
                    Err(Unanswered::Gone) => Err(Error::Unsupported(
                        "the decoder's call thread made no copy".to_owned(),
                    )),
                    Err(Unanswered::TimedOut) => {
                        let mapped = Some(frame.forget());
                        return Err(self.stalled(Waiting::Copies(copying), mapped, delay));
                    }
                }
            }
            // SAFETY: the plan's destinations, as the function's contract
            // says; the sources lie in the frame, mapped until the stream
            // has run the copies, which is waited for below, or kept mapped
            // with them.
            None => unsafe { copies.make(inner.gpu.cuda(), inner.stream().raw()) },
        };
        // Whatever was queued, before a copy failed too, is waited for
        // before the frame is unmapped, with the handle let go of: the
        // decoder's next picture goes to NVDEC meanwhile.
        #[cfg(test)]
        tests::copies_queued();
        // On Windows a sleep between two stream queries can last longer
        // than the map and both copies. Let a successful submission wake
        // the waiter. A failed submission still drains everything it queued.
        #[cfg(windows)]
        if asynchronous && notify_copy(&inner.spec, size) && copied.is_ok() && !delay.holds() {
            inner.stream().wake_for_copy(&**wait::runtime(), deadline);
        }
        let done = wait::poll(deadline, || match inner.stream().is_done() {
            _ if delay.holds() => None,
            Ok(false) => None,
            Ok(true) => Some(Ok(())),
            Err(error) => Some(Err(error)),
        });
        let Some(done) = done else {
            return Err(self.stalled(Waiting::Stream, Some(frame.forget()), delay));
        };
        let unmapped = frame.unmap();
        let copied = copied.and(done).map(|()| planned);
        unmapped?;
        Ok(copied)
    }

    /// The picture's work, not done by its deadline: the decoder fails each
    /// later call at once, and what the work may still write is to be kept
    /// with it ([`UnfinishedPicture`]): the picture's surface, the decoder's
    /// handle and the frame, where it is `mapped` at that address; done no earlier than `delay`.
    fn stalled(&self, waiting: Waiting, mapped: Option<c_ulonglong>, delay: Delay) -> Missed {
        self.inner.stall();
        Missed::Stalled(Box::new(UnfinishedPicture {
            kept: Vec::new(),
            lent: true,
            mapped,
            waiting,
            delay,
            index: self.index,
            _surface: Arc::clone(&self.hold),
            inner: Arc::clone(&self.inner),
        }))
    }
}

/// NVDEC's status of the decode into surface `index` of `inner`'s decoder:
/// `None` where it answers an error, as it does for a codec it keeps no
/// status for (its header: HEVC, H.264 and JPEG are kept). The caller holds
/// `calls`, with the GPU's context pushed.
fn decode_status(inner: &Inner, index: c_int) -> Option<ffi::cuvidDecodeStatus> {
    let mut status = ffi::CUVIDGETDECODESTATUS::zeroed();
    // SAFETY: a live handle and one of its surfaces, used under `calls`;
    // the status is live.
    let result =
        unsafe { (inner.nvdec.f.cuvidGetDecodeStatus)(inner.handle(), index, &raw mut status) };
    (result == crate::nvidia::cuda::ffi::CUDA_SUCCESS).then_some(status.decodeStatus)
}

/// A decode's status as the copy takes it: NVDEC's failure is
/// [`Error::DecodeFailed`], and a picture with no status is taken as
/// decoded.
fn check_status(status: Option<ffi::cuvidDecodeStatus>) -> Result<(), Error> {
    match status {
        Some(status @ (ffi::cuvidDecodeStatus_Error | ffi::cuvidDecodeStatus_Error_Concealed)) => {
            Err(Error::DecodeFailed(format!(
                "NVDEC reports the picture's decode failed (status {status})"
            )))
        }
        _ => Ok(()),
    }
}

/// What a copy does after NVDEC's status of the decode, `status`: goes on with
/// no failure (`Ok(None)`); goes on with NVDEC's failed status, to copy the
/// picture as NVDEC left it, where `on_failed` copies (`Ok(Some)`); or fails,
/// as [`check_status`] does, where it refuses.
fn after_status(
    status: Option<ffi::cuvidDecodeStatus>,
    on_failed: OnFailed,
) -> Result<Option<u32>, Error> {
    match (check_status(status), on_failed) {
        (Ok(()), _) => Ok(None),
        (Err(_), OnFailed::Copy) => Ok(status),
        (Err(error), OnFailed::Refuse) => Err(error),
    }
}

/// Why [`Picture::with_mapped`] gave no copy.
enum Missed {
    /// The picture's decode, map or unmap failed.
    Failed(Error),
    /// Its work was not done by its deadline, and is to be kept.
    Stalled(Box<UnfinishedPicture>),
}

impl From<Error> for Missed {
    fn from(error: Error) -> Self {
        Self::Failed(error)
    }
}

/// What the GPU was doing for a picture past its deadline.
enum Waiting {
    /// Its decode, which `cuvidGetDecodeStatus` says is in progress.
    Decode,
    /// Its map's post-processing or its copies, on the decoder's stream.
    Stream,
    /// Its copies into pageable memory, made on the call thread, which
    /// return once done, and this answers; then the stream.
    Copies(Answer<Result<(), Error>>),
}

/// A picture's work the GPU had not done by its deadline, kept with all it
/// may still write until the GPU is done ([`wait::keep`]), then let go in
/// its drop: the mapped frame unmapped, the memory the copies write (the
/// staging memory, or a guest buffer's registration and hold) freed or let
/// go, the surface free and the decoder's handle destroyed once nothing
/// else holds it.
pub(crate) struct UnfinishedPicture {
    /// What the copies write.
    kept: Vec<Box<dyn Any + Send>>,
    /// Whether the work may write what its caller lent
    /// ([`Unfinished::writes_lent`]): `true` until the caller says otherwise.
    lent: bool,
    /// Where the frame is mapped, for copies still queued.
    mapped: Option<c_ulonglong>,
    waiting: Waiting,
    /// Before which the work is not done: a test's slow device ([`Point::WriteWait`], and
    /// [`Point::DecodeWait`] for its decode).
    delay: Delay,
    index: c_int,
    /// The picture's surface, which no new picture takes meanwhile.
    _surface: Arc<SurfaceHold>,
    inner: Arc<Inner>,
}

impl UnfinishedPicture {
    /// Keeps `what` too, until the GPU is done.
    fn keep_also(&mut self, what: Box<dyn Any + Send>) {
        self.kept.push(what);
    }

    /// Hands the work to [`wait::keep`], and gives the error its picture
    /// fails with.
    fn keep(self: Box<Self>) -> Error {
        let what = format!(
            "NVDEC's {} of picture {} of a {:?} decoder in time",
            match self.waiting {
                Waiting::Decode => "decode",
                Waiting::Stream => "map and copy",
                Waiting::Copies(_) => "map and copy into pageable memory",
            },
            self.index,
            self.inner.spec.codec
        );
        wait::keep(what.clone(), self);
        Error::Stalled(what)
    }
}

impl Unfinished for UnfinishedPicture {
    /// Done once NVDEC says the decode is not in progress, or the stream
    /// that its copies are on has run them, after the copies into pageable
    /// memory have returned, before which nothing of the decoder's is
    /// touched; never while an answer is an error, which says nothing of
    /// the GPU's writes.
    fn finished(&mut self) -> bool {
        if self.delay.holds() {
            return false;
        }
        if let Waiting::Copies(copying) = &self.waiting {
            if !wait::returned(copying) {
                return false;
            }
            self.waiting = Waiting::Stream;
        }
        let inner = &self.inner;
        let _calls = inner.calls.lock();
        let Ok(_current) = inner.gpu.push() else {
            return false;
        };
        let done = match self.waiting {
            Waiting::Decode => decode_status(inner, self.index)
                .is_some_and(|status| status != ffi::cuvidDecodeStatus_InProgress),
            Waiting::Stream | Waiting::Copies(_) => inner.stream().is_done().unwrap_or(false),
        };
        if done {
            inner.late_work_done.store(true, Ordering::Release);
        }
        done
    }

    /// `false` where nothing the work can still write is the caller's:
    ///
    /// - **Its decode** not done by its deadline ([`Waiting::Decode`]), of a write into the
    ///   caller's destinations ([`Picture::write_into`]): [`Picture::with_mapped`] gave up at
    ///   `cuvidGetDecodeStatus`'s wait, before the frame's map and before the plan that makes the
    ///   copies, so no copy into the destinations (the caller's registered pages, or a device
    ///   cache's import) was queued. NVDEC writes the picture's decode surface alone, the
    ///   decoder's own memory, which the work keeps (`_surface`, and the decoder's handle in
    ///   `inner`): no other picture takes it, and the decoder is never kept for another session
    ///   ([`Inner`]'s drop destroys a stalled one). The destinations' registrations and imports
    ///   are kept with it all the same, leaked as it is.
    /// - **A read back's** work, at any wait ([`Picture::read_back`]): its map's post-processing
    ///   writes NVDEC's own mapped frame, and its copies the decoder's staging memory, which the
    ///   work keeps (`kept`); the CPU's copy into the caller's planes, after them, was not made.
    ///
    /// `true` for a write into the caller's destinations past its decode ([`Waiting::Stream`]):
    /// its copies, queued on the decoder's stream, may still write the registered pages or the
    /// cache's import, and no documented call stops them (`docs/video/bugs.md`, D38).
    fn writes_lent(&self) -> bool {
        self.lent
    }
}

impl Drop for UnfinishedPicture {
    fn drop(&mut self) {
        let Some(address) = self.mapped.take() else {
            return;
        };
        let inner = &self.inner;
        let _calls = inner.calls.lock();
        let Ok(_current) = inner.gpu.push() else {
            log::warn!("a mapped NVDEC frame is left mapped: its GPU's context is not to be had");
            return;
        };
        // SAFETY: the frame its picture's map mapped on this handle,
        // unmapped once, here (the map's guard was let go of it), under
        // `calls` with the context pushed, once the copies from it are done.
        let result = unsafe { (inner.nvdec.f.cuvidUnmapVideoFrame64)(inner.handle(), address) };
        if let Err(e) = inner.gpu.cuda().check("cuvidUnmapVideoFrame64", result) {
            log::warn!(kind:% = e; "{e}");
        }
    }
}

/// A picture mapped by `cuvidMapVideoFrame64`, at its surface's address
/// and pitch on the GPU, unmapped once: by [`MappedFrame::unmap`], or as it
/// drops on any other path, a panic's unwinding included, so that the
/// decoder's one output surface is free for its next map; or never, where
/// it is [`MappedFrame::forget`]ed for copies still queued. It lives inside
/// the hold of the decoder's output surface, with the GPU's context pushed;
/// it is made under the decoder's call lock, and unmapped under it, which
/// the unmap takes ([`Picture::with_mapped`]).
struct MappedFrame<'a> {
    inner: &'a Inner,
    address: c_ulonglong,
    pitch: u32,
    /// Whether it is still mapped.
    mapped: bool,
}

impl<'a> MappedFrame<'a> {
    /// Maps surface `index` of `inner`'s decoder, its post-processing
    /// queued on the decoder's stream. The caller holds `mapping` and
    /// `calls`, with the GPU's context pushed, and has waited for the decode.
    fn map(inner: &'a Inner, index: c_int) -> Result<Self, Error> {
        let mut proc = ffi::CUVIDPROCPARAMS::zeroed();
        proc.progressive_frame = 1;
        proc.output_stream = inner.stream().raw();
        let mut address: c_ulonglong = 0;
        let mut pitch: u32 = 0;
        // SAFETY: a live handle and one of its surfaces, used under
        // `calls` with the context pushed; the outputs are live, and the
        // stream is the decoder's, on the same context.
        let result = unsafe {
            (inner.nvdec.f.cuvidMapVideoFrame64)(
                inner.handle(),
                index,
                &raw mut address,
                &raw mut pitch,
                &raw mut proc,
            )
        };
        inner.gpu.cuda().check("cuvidMapVideoFrame64", result)?;
        #[cfg(test)]
        tests::mapped(1);
        Ok(Self {
            inner,
            address,
            pitch,
            mapped: true,
        })
    }

    /// Unmaps it, with the driver's answer.
    fn unmap(mut self) -> Result<(), Error> {
        self.release()
    }

    /// Leaves it mapped, for copies from it still queued, and gives its
    /// address, to unmap once they are done ([`UnfinishedPicture`]).
    fn forget(mut self) -> c_ulonglong {
        self.mapped = false;
        self.address
    }

    fn release(&mut self) -> Result<(), Error> {
        if !std::mem::take(&mut self.mapped) {
            return Ok(());
        }
        let _calls = self.inner.calls.lock();
        // SAFETY: the frame `map` mapped on this handle, unmapped once (the
        // flag), under `calls`, inside the output surface's hold, with the
        // context pushed.
        let result = unsafe {
            (self.inner.nvdec.f.cuvidUnmapVideoFrame64)(self.inner.handle(), self.address)
        };
        #[cfg(test)]
        tests::mapped(-1);
        self.inner
            .gpu
            .cuda()
            .check("cuvidUnmapVideoFrame64", result)
    }
}

impl Drop for MappedFrame<'_> {
    fn drop(&mut self) {
        if let Err(e) = self.release() {
            log::warn!(kind:% = e; "{e}");
        }
    }
}

/// Where a mapped picture's crop lies on the GPU ([`Picture::with_mapped`]):
/// each plane's source (address, pitch, x in bytes, first row), and its
/// rows' bytes and count, held to the surface: two planes, or 4:4:4's three.
#[derive(Debug, PartialEq, Eq)]
struct Mapped {
    planes: Vec<(c_ulonglong, usize, usize, usize)>,
    row_bytes: Vec<usize>,
    rows: Vec<u32>,
}

impl Mapped {
    /// Where `crop` of a picture mapped at `size` lies, its surface at
    /// `address` with rows `pitch` bytes apart and samples of `bytes`
    /// bytes: the crop cut to the picture, and each plane's rows to the
    /// pitch. A plane follows the one before's rows, their count rounded up
    /// to even, as NVDEC lays a mapped frame out: the chroma after the luma,
    /// half as tall at 4:2:0 and as tall at 4:2:2 (`chroma`), where an odd
    /// width's last chroma pair covers its last column; or, at 4:4:4, Cb
    /// after the luma and Cr after Cb, each as large. `Err` is a surface past
    /// the address space, which no map gives.
    fn of(
        address: c_ulonglong,
        pitch: u32,
        (width, height): (u32, u32),
        crop: Crop,
        bytes: usize,
        chroma: ChromaFormat,
    ) -> Result<Self, Error> {
        let plane_at = |n: u64| {
            u64::from(height)
                .checked_next_multiple_of(2)
                .and_then(|rows| rows.checked_mul(u64::from(pitch)))
                .and_then(|plane| plane.checked_mul(n))
                .and_then(|offset| address.checked_add(offset))
                .ok_or_else(|| {
                    Error::Unsupported(format!(
                        "a picture of {width}x{height} mapped at {address:#x}, {pitch} bytes a row"
                    ))
                })
        };
        let pitch = usize::try_from(pitch).unwrap_or(0);
        let crop = Crop {
            width: crop.width.min(width.saturating_sub(crop.x)),
            height: crop.height.min(height.saturating_sub(crop.y)),
            ..crop
        };
        let samples = |n: u32| usize::try_from(n).unwrap_or(0).saturating_mul(bytes);
        let x_bytes = samples(crop.x);
        let within = |row_bytes: usize| row_bytes.min(pitch.saturating_sub(x_bytes));
        let y = usize::try_from(crop.y).unwrap_or(0);
        if chroma == ChromaFormat::Yuv444 {
            let row = within(samples(crop.width));
            return Ok(Self {
                planes: vec![
                    (address, pitch, x_bytes, y),
                    (plane_at(1)?, pitch, x_bytes, y),
                    (plane_at(2)?, pitch, x_bytes, y),
                ],
                row_bytes: vec![row; 3],
                rows: vec![crop.height; 3],
            });
        }
        let (chroma_y, chroma_rows) = if chroma == ChromaFormat::Yuv422 {
            (y, crop.height)
        } else {
            (y / 2, crop.height.div_ceil(2))
        };
        Ok(Self {
            planes: vec![
                (address, pitch, x_bytes, y),
                (plane_at(1)?, pitch, x_bytes, chroma_y),
            ],
            row_bytes: vec![
                within(samples(crop.width)),
                within(samples(crop.width).next_multiple_of(2 * bytes.max(1))),
            ],
            rows: vec![crop.height, chroma_rows],
        })
    }
}

impl Mapped {
    /// The copies of its planes into `destinations`, one each, in order.
    fn planes(&self, destinations: Vec<Destination>) -> Vec<PlaneCopy> {
        (self.planes.iter().zip(&self.row_bytes).zip(&self.rows))
            .zip(destinations)
            .map(|(((&from, &row_bytes), &rows), to)| PlaneCopy {
                from,
                row_bytes,
                rows,
                to,
            })
            .collect()
    }
}

/// The copy of a mapped picture's plane into memory ([`copy_plane`]'s
/// arguments): from the device plane (address, pitch, x in bytes, first
/// row), `rows` rows of `row_bytes`, into `to`.
#[derive(Clone, Copy, Debug)]
struct PlaneCopy {
    from: (c_ulonglong, usize, usize, usize),
    row_bytes: usize,
    rows: u32,
    to: Destination,
}

/// A picture's copies out ([`Picture::with_mapped`]): the
/// luma's, then the chroma's (or Cb's and Cr's), and whether the memory is
/// pageable, which a copy into returns only once done.
struct Copies {
    planes: Vec<PlaneCopy>,
    pageable: bool,
}

impl Copies {
    /// Queues them on `stream`, in order, until one fails.
    ///
    /// # Safety
    ///
    /// As [`copy_plane`]'s, for each: the destinations are writable until
    /// the stream has run the copies, which nothing else reaches meanwhile;
    /// the sources lie in a frame mapped as long.
    unsafe fn make(&self, cuda: &crate::nvidia::cuda::Cuda, stream: CUstream) -> Result<(), Error> {
        for plane in &self.planes {
            // SAFETY: the function's contract.
            unsafe {
                copy_plane(
                    cuda,
                    stream,
                    plane.from,
                    plane.row_bytes,
                    plane.rows,
                    plane.to,
                )
            }?;
        }
        Ok(())
    }
}

/// A picture's copies into pageable memory, which the call thread makes
/// ([`Picture::with_mapped`]), with the decoder, its stream and its context
/// held until they return.
struct PageableCopies {
    inner: Arc<Inner>,
    copies: Copies,
}

// SAFETY: the destinations are the staging memory, which the picture's read
// back holds through the copies, or keeps with them past its deadline; the
// sources are the mapped frame, kept mapped as long; the stream is called
// with the GPU's context pushed on the thread that makes the copies.
unsafe impl Send for PageableCopies {}

impl PageableCopies {
    /// Makes the copies on the decoder's stream, with the GPU's context
    /// pushed: each returns once done.
    fn make(self) -> Result<(), Error> {
        let inner = &self.inner;
        let _current = inner.gpu.push()?;
        let stream = inner.stream().raw();
        #[cfg(test)]
        inner.in_flight.store(true, Ordering::SeqCst);
        // SAFETY: the order's contract (above).
        let copied = unsafe { self.copies.make(inner.gpu.cuda(), stream) };
        #[cfg(test)]
        inner.in_flight.store(false, Ordering::SeqCst);
        copied
    }
}

/// A plane of memory to copy into: `len` bytes from `at`, its rows
/// `bytes_per_row` apart, `rows` of them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Destination {
    pub(crate) at: Memory,
    pub(crate) len: usize,
    pub(crate) bytes_per_row: usize,
    pub(crate) rows: u32,
}

/// Where a [`Destination`] lies.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Memory {
    /// Host memory: page-locked, registered with CUDA, or pageable.
    Host(*mut u8),
    /// The GPU's own memory, at an address of the context's (another API's
    /// memory, imported: `crate::nvidia::external`).
    Device(c_ulonglong),
}

/// `nals` as one Annex B stream, each after a three-byte start code, and
/// where each starts in it.
fn annex_b<'a>(nals: impl Iterator<Item = &'a [u8]> + Clone) -> Result<(Vec<u8>, Vec<u32>), Error> {
    let mut bitstream = Vec::with_capacity(nals.clone().map(|nal| nal.len() + 3).sum());
    let mut starts = Vec::new();
    for nal in nals {
        starts.push(
            u32::try_from(bitstream.len())
                .map_err(|_| Error::Unsupported("a picture over 4 GiB".into()))?,
        );
        bitstream.extend_from_slice(&[0, 0, 1]);
        bitstream.extend_from_slice(nal);
    }
    Ok((bitstream, starts))
}

/// How many of `rows` rows of `width` bytes, `stride` bytes apart, fit in
/// `len` bytes: each row but the last needs its stride, the last its width.
fn rows_that_fit(rows: u32, width: usize, len: usize, stride: usize) -> usize {
    let rows = usize::try_from(rows).unwrap_or(0);
    match len.checked_sub(width) {
        Some(past_first) if width > 0 => rows.min(past_first / stride.max(1) + 1),
        _ => 0,
    }
}

/// Queues on `stream` the copy of `rows` rows of `row_bytes` from the
/// device plane at `source` (address, pitch, x in bytes, first row) into
/// `plane`, as much as fits: its rows, and its bytes, each row but the last
/// needing its stride and the last its width. Into page-locked or
/// registered memory, or the GPU's own, the copy runs after the call
/// returns; into pageable memory CUDA copies before it returns (the driver
/// API's reference, "API synchronization behavior").
///
/// # Safety
///
/// `plane`'s `len` bytes from `at` are writable until the stream has run
/// the copy, which nothing else reaches meanwhile: host memory, or the
/// GPU's own at an address of the context current here.
pub(crate) unsafe fn copy_plane(
    cuda: &crate::nvidia::cuda::Cuda,
    stream: CUstream,
    (device, pitch, x_bytes, y): (c_ulonglong, usize, usize, usize),
    row_bytes: usize,
    rows: u32,
    plane: Destination,
) -> Result<(), Error> {
    // Within the surface's pitch too.
    let width = row_bytes
        .min(plane.bytes_per_row)
        .min(pitch.saturating_sub(x_bytes));
    let rows = rows_that_fit(rows.min(plane.rows), width, plane.len, plane.bytes_per_row);
    if rows == 0 {
        return Ok(());
    }
    let copy = CUDA_MEMCPY2D {
        srcXInBytes: x_bytes,
        srcY: y,
        srcMemoryType: CU_MEMORYTYPE_DEVICE,
        srcHost: std::ptr::null(),
        srcDevice: device,
        srcArray: std::ptr::null_mut(),
        srcPitch: pitch,
        dstXInBytes: 0,
        dstY: 0,
        dstMemoryType: match plane.at {
            Memory::Host(_) => CU_MEMORYTYPE_HOST,
            Memory::Device(_) => CU_MEMORYTYPE_DEVICE,
        },
        dstHost: match plane.at {
            Memory::Host(at) => at.cast::<c_void>(),
            Memory::Device(_) => std::ptr::null_mut(),
        },
        dstDevice: match plane.at {
            Memory::Host(_) => 0,
            Memory::Device(at) => at,
        },
        dstArray: std::ptr::null_mut(),
        dstPitch: plane.bytes_per_row,
        WidthInBytes: width,
        Height: rows,
    };
    // SAFETY: the source is the mapped surface, whose rows hold the crop
    // (it was held to the surface's size), mapped until the stream has run
    // the copy; the destination holds `rows` rows of `width` bytes at its
    // stride, as counted above, in memory the caller keeps writable as
    // long; the stream is live, on the context current here. CUDA reads
    // the description during the call.
    cuda.check("cuMemcpy2DAsync", unsafe {
        (cuda.f.cuMemcpy2DAsync_v2)(&raw const copy, stream)
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use std::cell::{Cell, RefCell};
    use std::sync::atomic::AtomicUsize;

    use super::*;

    /// What a picture's map hands the decoder's stream first: a test's
    /// work, queued ahead of the map's.
    pub(crate) type BeforeMap = Box<dyn FnOnce(CUstream)>;

    thread_local! {
        /// The work the next map on this thread queues first, once.
        pub(crate) static BEFORE_MAP: RefCell<Option<BeforeMap>> = const { RefCell::new(None) };
        /// Whether the staging memory made on this thread is pageable, as
        /// where CUDA gives no page-locked memory.
        pub(crate) static PAGEABLE: Cell<bool> = const { Cell::new(false) };
    }

    /// How many times, process-wide, a decoder used what a call of its call
    /// thread's holds while the call was in flight: its handle or its
    /// stream (`Inner::touch`).
    pub(crate) static TOUCHED_IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);

    /// Set, the next taken kept decoder's reconfiguration fails, once.
    pub(crate) static FAIL_RESIZE: AtomicBool = AtomicBool::new(false);

    /// What the next picture's copy runs once its copies are queued, before it waits for them,
    /// on whichever thread copies, once: a test's work.
    pub(crate) static COPIES_QUEUED: Mutex<Option<Box<dyn FnOnce() + Send>>> = Mutex::new(None);

    /// How many frames are mapped now, process-wide (`MappedFrame`), and the most at once.
    pub(crate) static MAPPED: Mutex<(usize, usize)> = Mutex::new((0, 0));

    /// Runs the test's work set for the next queued copies, where it set any.
    pub(super) fn copies_queued() {
        let work = COPIES_QUEUED.lock().take();
        if let Some(work) = work {
            work();
        }
    }

    /// Counts a frame mapped (`by` 1) or unmapped (`by` -1).
    pub(super) fn mapped(by: isize) {
        let mut mapped = MAPPED.lock();
        mapped.0 = mapped.0.saturating_add_signed(by);
        mapped.1 = mapped.1.max(mapped.0);
    }

    /// Queues the test's work on `stream`, where it set any.
    pub(super) fn before_map(stream: CUstream) {
        if let Some(work) = BEFORE_MAP.with_borrow_mut(Option::take) {
            work(stream);
        }
    }

    fn crop(x: u32, y: u32, width: u32, height: u32) -> Crop {
        Crop {
            x,
            y,
            width,
            height,
        }
    }

    #[test]
    fn a_mapped_pictures_chroma_follows_its_luma_rows_rounded_to_even() -> Result<(), Error> {
        let mapped = Mapped::of(
            0x1000,
            2048,
            (641, 361),
            crop(0, 0, 641, 361),
            1,
            ChromaFormat::Yuv420,
        )?;
        assert_eq!(mapped.planes[0], (0x1000, 2048, 0, 0));
        assert_eq!(mapped.planes[1], (0x1000 + 2048 * 362, 2048, 0, 0));
        // An odd width's last chroma pair covers its last column.
        assert_eq!(mapped.row_bytes, [641, 642]);
        assert_eq!(mapped.rows, [361, 181]);
        let deep = Mapped::of(
            0,
            4096,
            (1920, 1080),
            crop(0, 0, 1920, 1080),
            2,
            ChromaFormat::Yuv420,
        )?;
        assert_eq!(deep.planes[1].0, 4096 * 1080);
        assert_eq!(deep.row_bytes, [3840, 3840]);
        Ok(())
    }

    #[test]
    fn a_mapped_4_4_4_pictures_cb_and_cr_follow_its_luma_each_as_large() -> Result<(), Error> {
        let mapped = Mapped::of(
            0x1000,
            1024,
            (513, 361),
            crop(2, 4, 500, 300),
            1,
            ChromaFormat::Yuv444,
        )?;
        assert_eq!(
            mapped.planes,
            [
                (0x1000, 1024, 2, 4),
                (0x1000 + 1024 * 362, 1024, 2, 4),
                (0x1000 + 2 * 1024 * 362, 1024, 2, 4),
            ]
        );
        assert_eq!(mapped.row_bytes, [500, 500, 500]);
        assert_eq!(mapped.rows, [300, 300, 300]);
        Ok(())
    }

    #[test]
    fn a_mapped_4_2_2_pictures_chroma_follows_its_luma_as_tall() -> Result<(), Error> {
        let mapped = Mapped::of(
            0x1000,
            2048,
            (641, 361),
            crop(0, 0, 641, 361),
            1,
            ChromaFormat::Yuv422,
        )?;
        assert_eq!(mapped.planes[0], (0x1000, 2048, 0, 0));
        assert_eq!(mapped.planes[1], (0x1000 + 2048 * 362, 2048, 0, 0));
        assert_eq!(mapped.row_bytes, [641, 642]);
        assert_eq!(mapped.rows, [361, 361]);
        // A crop from an odd row starts the chroma on that row too.
        let deep = Mapped::of(
            0,
            4096,
            (1920, 1088),
            crop(2, 3, 1916, 1080),
            2,
            ChromaFormat::Yuv422,
        )?;
        assert_eq!(deep.planes[1], (4096 * 1088, 4096, 4, 3));
        assert_eq!(deep.row_bytes, [3832, 3832]);
        assert_eq!(deep.rows, [1080, 1080]);
        Ok(())
    }

    #[test]
    fn a_crop_is_cut_to_the_picture_and_its_rows_to_the_pitch() -> Result<(), Error> {
        // H.264's 1920x1088 coded picture shown as 1920x1080 from (0, 4).
        let mapped = Mapped::of(
            0,
            2048,
            (1920, 1088),
            crop(0, 4, 1920, 1080),
            1,
            ChromaFormat::Yuv420,
        )?;
        assert_eq!((mapped.planes[0].3, mapped.planes[1].3), (4, 2));
        assert_eq!(mapped.rows, [1080, 540]);
        // A crop past the picture keeps what is in it.
        let mapped = Mapped::of(
            0,
            64,
            (64, 32),
            crop(8, 30, 100, 100),
            1,
            ChromaFormat::Yuv420,
        )?;
        assert_eq!(mapped.planes[0].2, 8);
        assert_eq!(mapped.rows, [2, 1]);
        assert_eq!(mapped.row_bytes, [56, 56]);
        // A pitch shorter than the rows holds them to it.
        let mapped = Mapped::of(
            0,
            40,
            (64, 32),
            crop(16, 0, 64, 32),
            1,
            ChromaFormat::Yuv420,
        )?;
        assert_eq!(mapped.row_bytes, [24, 24]);
        Ok(())
    }

    #[test]
    fn rows_fit_by_their_stride_and_the_last_by_its_width() {
        // Three rows of 4 bytes 8 apart need 20 bytes.
        assert_eq!(rows_that_fit(3, 4, 20, 8), 3);
        assert_eq!(rows_that_fit(3, 4, 19, 8), 2);
        assert_eq!(rows_that_fit(3, 4, 4, 8), 1);
        assert_eq!(rows_that_fit(3, 4, 3, 8), 0);
        assert_eq!(rows_that_fit(3, 0, 64, 8), 0);
        assert_eq!(rows_that_fit(0, 4, 64, 8), 0);
    }

    /// A copy refuses a decode NVDEC answered failed, or goes on with its
    /// status kept, as it is asked to; any other status goes on as decoded.
    #[test]
    fn a_failed_decode_is_refused_or_copied_with_its_status() {
        for failed in [
            ffi::cuvidDecodeStatus_Error,
            ffi::cuvidDecodeStatus_Error_Concealed,
        ] {
            let refused = after_status(Some(failed), OnFailed::Refuse);
            assert!(matches!(refused, Err(Error::DecodeFailed(_))), "{failed}");
            let copied = after_status(Some(failed), OnFailed::Copy);
            assert_eq!(copied.ok(), Some(Some(failed)));
        }
        for on_failed in [OnFailed::Refuse, OnFailed::Copy] {
            // Decoded (`cuvidDecodeStatus_Success`, 2), and a codec NVDEC keeps no status for.
            assert_eq!(after_status(Some(2), on_failed).ok(), Some(None));
            assert_eq!(after_status(None, on_failed).ok(), Some(None));
        }
    }

    #[test]
    fn nal_units_go_after_start_codes_at_their_offsets() -> Result<(), Error> {
        let nals: [&[u8]; 2] = [&[0x65, 0xaa], &[0x41]];
        let (bitstream, starts) = annex_b(nals.into_iter())?;
        assert_eq!(bitstream, [0, 0, 1, 0x65, 0xaa, 0, 0, 1, 0x41]);
        assert_eq!(starts, [0, 5]);
        Ok(())
    }

    /// Units of a sample that follow one another after start codes, with
    /// zeros alone between them, are one run of it, a four-byte start code's
    /// zero byte among them; units with another between them, out of order,
    /// or not after a start code are not, nor are units of other memory.
    #[test]
    fn units_after_start_codes_with_zeros_between_are_one_run() {
        let sample = [
            0, 0, 1, 9, 0xf0, // an access unit delimiter
            0, 0, 0, 1, 0x65, 0xaa, 0xbb, // a slice after a four-byte start code
            0, 0, 0, 1, 0x41, 0xcc, // another
            0, 0, 1, 6, 5, // an SEI
            0, 0, 1, 0x41, 0xdd,
        ];
        let unit = |at: usize, len: usize| &sample[at..at + len];
        let (run, starts) = one_run(&sample, [unit(9, 3), unit(16, 2)].into_iter()).unwrap();
        assert_eq!(run, &sample[6..18]);
        assert_eq!(starts, [0, 7]);
        assert_eq!(
            one_run(&sample, [unit(9, 3)].into_iter()),
            Some((&sample[6..12], vec![0]))
        );
        // An SEI between them, the units out of order, or one not after a
        // start code.
        assert!(one_run(&sample, [unit(16, 2), unit(26, 2)].into_iter()).is_none());
        assert!(one_run(&sample, [unit(16, 2), unit(9, 3)].into_iter()).is_none());
        assert!(one_run(&sample, [unit(10, 2)].into_iter()).is_none());
        let other = [0u8, 0, 1, 0x65];
        assert!(one_run(&sample, [&other[3..]].into_iter()).is_none());
        assert!(one_run(&sample, std::iter::empty()).is_none());
    }

    /// A sample set for a decode is read back as it was given, and none once
    /// cleared.
    #[test]
    fn a_set_sample_is_the_one_given_until_cleared() {
        let sample = [0u8, 0, 1, 0x65, 1, 2];
        let mut in_place = InPlace::default();
        assert!(in_place.sample().is_none());
        // SAFETY: `sample` lives, unchanged, past the clear below.
        unsafe { in_place.set(&sample) };
        assert_eq!(in_place.sample(), Some(&sample[..]));
        in_place.clear();
        assert!(in_place.sample().is_none());
    }

    #[test]
    fn slices_lie_within_their_bitstream() {
        assert_eq!(Slices::Starts(&[0, 5, 10]).offsets(10).map(|o| o.0), Ok(3));
        assert!(Slices::Starts(&[0, 11]).offsets(10).is_err());
    }

    #[test]
    fn a_surface_past_the_address_space_is_an_error_not_a_wrap() {
        assert!(
            Mapped::of(
                u64::MAX - 10,
                4096,
                (64, 64),
                crop(0, 0, 64, 64),
                1,
                ChromaFormat::Yuv420
            )
            .is_err()
        );
        assert!(
            Mapped::of(
                0,
                u32::MAX,
                (u32::MAX, u32::MAX),
                crop(0, 0, 1, 1),
                2,
                ChromaFormat::Yuv420
            )
            .is_ok()
        );
    }

    /// A taken kept decoder's reconfiguration (`Made::fit`) asks the picture's own size as both
    /// its coded and its target size, its display area the whole picture from the origin, and
    /// the surfaces given, with no target rectangle and nothing else set, so that NVDEC maps each
    /// picture unscaled at the size the session asked.
    #[test]
    fn a_reconfiguration_asks_the_pictures_size_unscaled_and_the_surfaces_given() {
        for (size, surfaces) in [((400, 258), 8), ((1920, 1088), 5), ((3840, 2160), 20)] {
            let info = reconfiguration(size, surfaces);
            let what = format!("{size:?} with {surfaces} surfaces");
            assert_eq!(
                (info.ulWidth, info.ulHeight),
                size,
                "the coded size, {what}"
            );
            assert_eq!(
                (info.ulTargetWidth, info.ulTargetHeight),
                size,
                "the target size, {what}"
            );
            assert_eq!(info.ulNumDecodeSurfaces, surfaces, "the surfaces, {what}");
            let area = info.display_area;
            let whole = (
                0,
                0,
                i16::try_from(size.0).unwrap(),
                i16::try_from(size.1).unwrap(),
            );
            assert_eq!(
                (area.left, area.top, area.right, area.bottom),
                whole,
                "the display area, {what}"
            );
            let rect = info.target_rect;
            assert_eq!(
                (rect.left, rect.top, rect.right, rect.bottom),
                (0, 0, 0, 0),
                "no target rectangle, {what}"
            );
            assert!(
                (info.reserved1.iter().chain(&info.reserved2)).all(|&word| word == 0),
                "the reserved words, {what}"
            );
        }
    }

    #[cfg(windows)]
    #[test]
    fn only_short_hevc_copies_ask_for_a_wake() {
        for depth in [8, 10] {
            let mut kept = hevc_4k(depth, 9);
            assert!(notify_copy(&kept, (1920, 1088)));
            assert!(notify_copy(&kept, (1088, 1920)));
            assert!(notify_copy(&kept, (1024, 1024)));
            assert!(!notify_copy(&kept, (1920, 1089)));
            assert!(!notify_copy(&kept, (3840, 2160)));
            assert!(!notify_copy(&kept, (u32::MAX, u32::MAX)));
            for codec in [NvdecCodec::H264, NvdecCodec::Av1, NvdecCodec::Vp9] {
                kept.codec = codec;
                assert!(!notify_copy(&kept, (640, 360)));
            }
            kept.codec = NvdecCodec::Hevc;
            for chroma in [
                ChromaFormat::Monochrome,
                ChromaFormat::Yuv422,
                ChromaFormat::Yuv444,
            ] {
                kept.chroma = chroma;
                assert!(!notify_copy(&kept, (640, 360)));
            }
        }
        assert!(!notify_copy(&hevc_4k(12, 9), (640, 360)));
    }

    /// A 4K HEVC decoder's spec at `bit_depth` with `surfaces`.
    fn hevc_4k(bit_depth: u32, surfaces: u32) -> DecoderSpec {
        DecoderSpec {
            codec: NvdecCodec::Hevc,
            chroma: ChromaFormat::Yuv420,
            bit_depth,
            width: 3840,
            height: 2160,
            surfaces,
        }
    }

    /// A kept decoder serves a new one of its codec, chroma format and bit depth, no larger on
    /// either side, whose surfaces, clamped as a made one's are, it has, and no other.
    #[test]
    fn a_kept_decoder_serves_its_shape_or_a_smaller_one_with_surfaces_enough() {
        let kept = hevc_4k(10, 9);
        assert!(serves(&kept, &hevc_4k(10, 9)));
        assert!(serves(&kept, &hevc_4k(10, 8)), "fewer surfaces");
        assert!(serves(&kept, &hevc_4k(10, 0)), "none asked: one, clamped");
        assert!(serves(&kept, &hevc_4k(10, 10)), "more surfaces, added");
        assert!(!serves(&kept, &hevc_4k(8, 9)), "another bit depth");
        let (mut narrower, mut thumbnail, mut wider, mut taller) = (kept, kept, kept, kept);
        narrower.width = 1920;
        (thumbnail.width, thumbnail.height) = (400, 264);
        wider.width = 4096;
        taller.height = 2176;
        assert!(serves(&kept, &narrower), "a narrower size");
        assert!(serves(&kept, &thumbnail), "a smaller size");
        assert!(!serves(&kept, &wider), "a wider size");
        assert!(!serves(&kept, &taller), "a taller size");
        let (mut h264, mut monochrome) = (kept, kept);
        h264.codec = NvdecCodec::H264;
        monochrome.chroma = ChromaFormat::Monochrome;
        assert!(!serves(&kept, &h264), "another codec");
        assert!(!serves(&kept, &monochrome), "another chroma format");
        let most = hevc_4k(8, MAX_SURFACES);
        assert!(
            serves(&most, &hevc_4k(8, MAX_SURFACES + 4)),
            "asked past the most: clamped"
        );
    }

    /// A VP9 decoder takes a kept one, of its size or larger, only with surfaces enough
    /// (`adds_surfaces`); H.264, HEVC and AV1 at 4:2:0 take one short of them too.
    #[test]
    fn vp9_takes_no_kept_decoder_short_of_surfaces() {
        let vp9 = |surfaces| DecoderSpec {
            codec: NvdecCodec::Vp9,
            ..hevc_4k(8, surfaces)
        };
        let smaller = |spec: DecoderSpec| DecoderSpec {
            width: 1920,
            height: 1088,
            ..spec
        };
        let kept = vp9(9);
        assert!(serves(&kept, &vp9(9)));
        assert!(!serves(&kept, &vp9(10)), "more surfaces");
        assert!(serves(&kept, &smaller(vp9(8))), "smaller, surfaces enough");
        assert!(!serves(&kept, &smaller(vp9(10))), "smaller, more surfaces");
        for codec in [NvdecCodec::H264, NvdecCodec::Hevc, NvdecCodec::Av1] {
            let kept = DecoderSpec {
                codec,
                ..hevc_4k(8, 2)
            };
            let more = DecoderSpec {
                surfaces: 10,
                ..kept
            };
            assert!(serves(&kept, &more), "{codec:?}: more surfaces, added");
        }
    }

    /// Monochrome, 4:2:2, 4:4:4 and 12 bits take a kept decoder of their own size with surfaces
    /// enough alone, never a larger one or one short of surfaces; 4:2:0 at 8 and 10 bits takes
    /// either.
    #[test]
    fn only_4_2_0_at_8_and_10_bits_takes_a_larger_kept_decoder() {
        let smaller = |spec: DecoderSpec| DecoderSpec {
            width: 1920,
            height: 1088,
            ..spec
        };
        for bit_depth in [8, 10] {
            let kept = hevc_4k(bit_depth, 9);
            assert!(serves(&kept, &smaller(kept)), "4:2:0 at {bit_depth} bits");
        }
        let twelve = hevc_4k(12, 9);
        let (mut monochrome, mut yuv422, mut yuv444) =
            (hevc_4k(8, 9), hevc_4k(8, 9), hevc_4k(8, 9));
        monochrome.chroma = ChromaFormat::Monochrome;
        yuv422.chroma = ChromaFormat::Yuv422;
        yuv444.chroma = ChromaFormat::Yuv444;
        for kept in [twelve, monochrome, yuv422, yuv444] {
            assert!(serves(&kept, &kept), "{kept:?}: its own size");
            assert!(!serves(&kept, &smaller(kept)), "{kept:?}: a smaller size");
            let more = DecoderSpec {
                surfaces: 10,
                ..kept
            };
            assert!(!serves(&kept, &more), "{kept:?}: more surfaces");
        }
    }

    /// Of the kept decoders that serve a new one, one of the asked size before a larger, the
    /// smallest larger, then one with surfaces enough before one short of them, then the one whose
    /// surfaces are nearest the asked, the one kept longest among equals; none where none serves.
    #[test]
    fn the_kept_decoder_taken_is_the_smallest_then_the_fewest_surfaces_that_serve() {
        let kept = [
            hevc_4k(8, 20),
            hevc_4k(10, 9),
            hevc_4k(8, 9),
            hevc_4k(8, 9),
            hevc_4k(8, 6),
        ];
        assert_eq!(pick(kept.into_iter(), &hevc_4k(8, 8)), Some(2));
        assert_eq!(pick(kept.into_iter(), &hevc_4k(8, 12)), Some(0));
        assert_eq!(pick(kept.into_iter(), &hevc_4k(10, 9)), Some(1));
        assert_eq!(
            pick(kept.into_iter(), &hevc_4k(10, 10)),
            Some(1),
            "short of surfaces, added"
        );
        assert_eq!(
            pick(kept.into_iter(), &hevc_4k(8, 30)),
            Some(0),
            "the least short"
        );
        assert_eq!(pick(std::iter::empty(), &hevc_4k(8, 8)), None);
        // A decoder of the asked size first, though it has more surfaces than a larger one; the 4K
        // one for a stream the 1080p one is too small for.
        let hd = |surfaces| DecoderSpec {
            width: 1920,
            height: 1088,
            ..hevc_4k(8, surfaces)
        };
        let sizes = [hevc_4k(8, 6), hd(9), hd(20)];
        assert_eq!(pick(sizes.into_iter(), &hd(8)), Some(1));
        assert_eq!(pick(sizes.into_iter(), &hd(12)), Some(2));
        let qhd = DecoderSpec {
            width: 2560,
            height: 1440,
            ..hevc_4k(8, 4)
        };
        assert_eq!(pick(sizes.into_iter(), &qhd), Some(0));
    }

    /// A kept decoder made on another GPU is never taken, though its size and surfaces serve the
    /// asked decoder, nor one short of surfaces that would be given more on its own GPU.
    #[test]
    fn a_kept_decoder_of_another_gpu_is_never_taken() {
        let want = DecoderSpec {
            width: 400,
            height: 272,
            ..hevc_4k(8, 8)
        };
        let kept = [
            (false, want),
            (false, hevc_4k(8, 9)),
            (false, hevc_4k(8, 2)),
            (true, hevc_4k(8, 2)),
        ];
        assert_eq!(
            pick_on_gpu(kept.into_iter(), &want),
            Some(3),
            "the one on its GPU, given more surfaces"
        );
        assert_eq!(
            pick_on_gpu(kept[..3].iter().copied(), &want),
            None,
            "none on its GPU"
        );
    }

    /// A stream's decoder that can't be made is tried once more with the kept ones destroyed, where
    /// there were any, so that a spare never costs a stream its own; one that is made leaves them.
    #[test]
    fn a_decoder_that_does_not_fit_beside_the_kept_ones_is_made_without_them() {
        let make = |kept: &Cell<usize>, needs_all: bool| {
            let tries = Cell::new(0);
            let made = make_in_room(
                || {
                    tries.set(tries.get() + 1);
                    if needs_all && kept.get() != 0 {
                        return Err(Error::Unsupported("no memory".to_owned()));
                    }
                    Ok(())
                },
                || kept.replace(0) != 0,
            );
            (made.is_ok(), tries.get(), kept.get())
        };
        assert_eq!(make(&Cell::new(4), false), (true, 1, 4));
        assert_eq!(make(&Cell::new(4), true), (true, 2, 0));
        let tries = Cell::new(0);
        let failed: Result<(), Error> = make_in_room(
            || {
                tries.set(tries.get() + 1);
                Err(Error::OutOfSurfaces)
            },
            || false,
        );
        assert_eq!((failed, tries.get()), (Err(Error::OutOfSurfaces), 1));
    }

    /// A decoder the GPU has no memory for is asked for with every surface while the GPU's owner
    /// may still give some back, and without its spare ones from then on; one of no spares, and an
    /// error of another kind, are asked for once.
    #[test]
    fn a_full_gpu_s_decoder_goes_without_its_spare_surfaces_once_waited_for() {
        let asked = |surfaces, waited, room: u32| {
            let mut asked = Vec::new();
            let made = fewer_later(surfaces, waited, |surfaces| {
                asked.push(surfaces);
                match surfaces <= room {
                    true => Ok(surfaces),
                    false => Err(crate::nvidia::room::refused::out_of_memory("a make")),
                }
            });
            (made.ok(), asked)
        };
        let soon = ALL_SURFACES_FOR / 2;
        assert_eq!(asked(9, soon, 9), (Some(9), vec![9]));
        assert_eq!(asked(9, soon, 7), (None, vec![9]));
        assert_eq!(asked(9, ALL_SURFACES_FOR, 7), (Some(7), vec![9, 7]));
        assert_eq!(asked(9, ALL_SURFACES_FOR, 6), (None, vec![9, 7]));
        assert_eq!(asked(1, ALL_SURFACES_FOR, 0), (None, vec![1]));
        let mut tries = 0;
        let other: Result<(), _> = fewer_later(9, ALL_SURFACES_FOR, |_| {
            tries += 1;
            Err(Error::OutOfSurfaces)
        });
        assert_eq!((other, tries), (Err(Error::OutOfSurfaces), 1));
    }

    /// Past the budget, the decoders kept longest go first, until the rest fit; a decoder alone
    /// past it goes too.
    #[test]
    fn the_decoders_kept_longest_go_past_the_budget() {
        assert_eq!(over_budget(&[100, 100, 100], 300), 0);
        assert_eq!(over_budget(&[100, 100, 100], 250), 1);
        assert_eq!(over_budget(&[100, 100, 100], 150), 2);
        assert_eq!(over_budget(&[400], 300), 1);
        assert_eq!(over_budget(&[], 300), 0);
        // Two 4K 10-bit decoders of 9 surfaces fit, a third does not.
        let ten = surface_bytes(&hevc_4k(10, 9));
        assert_eq!(ten, 9 * 3840 * 2160 * 3);
        // 4:2:2's chroma is as large as its luma, 4:4:4's twice.
        for (chroma, bytes) in [
            (ChromaFormat::Yuv422, 9 * 3840 * 2160 * 4),
            (ChromaFormat::Yuv444, 9 * 3840 * 2160 * 6),
        ] {
            let spec = DecoderSpec {
                chroma,
                ..hevc_4k(10, 9)
            };
            assert_eq!(surface_bytes(&spec), bytes, "{chroma:?}");
        }
        assert_eq!(over_budget(&[ten, ten], KEPT_BYTES), 0);
        assert_eq!(over_budget(&[ten, ten, ten], KEPT_BYTES), 1);
    }

    /// A decoder made after one of its shape went takes that one's handle, every surface free,
    /// and decodes its pictures as a made one does; one of another bit depth is made.
    /// A kept decoder whose reconfiguration to the asked size fails is destroyed, never kept
    /// again, and a decoder of the asked size is made instead.
    #[test]
    #[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
    fn a_kept_decoder_that_does_not_reconfigure_is_destroyed_and_one_made() {
        use crate::nvidia::cuda::GpuSelector;
        let gpu = Arc::new(Gpu::open(&GpuSelector::First).expect("an NVIDIA GPU"));
        // Sizes no other test decodes, which no decoder kept in the process has.
        let larger = DecoderSpec {
            width: 1408,
            height: 800,
            ..hevc_4k(8, 8)
        };
        let smaller = DecoderSpec {
            width: 704,
            height: 400,
            ..larger
        };
        let first = Decoder::new(Arc::clone(&gpu), &larger).expect("a decoder made");
        let handle = first.inner.handle;
        drop(first);
        assert!(KEPT.lock().iter().any(|made| made.handle == handle), "kept");
        let taken = TAKEN.load(Ordering::Relaxed);
        FAIL_RESIZE.store(true, Ordering::SeqCst);
        let made = Decoder::new(Arc::clone(&gpu), &smaller).expect("a decoder made");
        assert!(
            !FAIL_RESIZE.load(Ordering::SeqCst),
            "the kept one's reconfiguration tried"
        );
        assert_eq!(TAKEN.load(Ordering::Relaxed), taken, "none taken");
        assert!(
            !KEPT.lock().iter().any(|kept| kept.handle == handle),
            "the kept one destroyed, not kept again"
        );
        assert_eq!(made.size(), (704, 400));
        assert_eq!(made.inner.spec.width, 704, "made for the asked size");
        drop(made);
    }

    /// A kept decoder of the asked size with fewer surfaces than asked, whose reconfiguration to
    /// them fails, is destroyed, never kept again, and a decoder of the asked surfaces is made
    /// instead: no picture is decoded on the surfaces it had.
    #[test]
    #[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
    fn a_kept_decoder_whose_surfaces_do_not_grow_is_destroyed_and_one_made_with_them() {
        use crate::nvidia::cuda::GpuSelector;
        let gpu = Arc::new(Gpu::open(&GpuSelector::First).expect("an NVIDIA GPU"));
        destroy_kept();
        let few = DecoderSpec {
            width: 704,
            height: 400,
            ..hevc_4k(8, 2)
        };
        let more = DecoderSpec { surfaces: 8, ..few };
        let first = Decoder::new(Arc::clone(&gpu), &few).expect("a decoder made");
        let handle = first.inner.handle;
        drop(first);
        assert!(KEPT.lock().iter().any(|made| made.handle == handle), "kept");
        let (taken, made_before) = (TAKEN.load(Ordering::Relaxed), MADE.load(Ordering::Relaxed));
        FAIL_RESIZE.store(true, Ordering::SeqCst);
        let made = Decoder::new(Arc::clone(&gpu), &more).expect("a decoder made");
        assert!(
            !FAIL_RESIZE.load(Ordering::SeqCst),
            "the kept one's reconfiguration tried"
        );
        assert_eq!(TAKEN.load(Ordering::Relaxed), taken, "none taken");
        assert_eq!(MADE.load(Ordering::Relaxed), made_before + 1, "one made");
        assert!(
            !KEPT.lock().iter().any(|kept| kept.handle == handle),
            "the kept one destroyed, not kept again"
        );
        assert_eq!(made.inner.spec.surfaces, 8, "made with the asked surfaces");
        assert_eq!(made.inner.free.lock().len(), 8, "every one of them free");
        drop(made);
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
    fn a_decoder_of_a_kept_shape_takes_the_kept_one() {
        use crate::nvidia::cuda::GpuSelector;
        let gpu = Arc::new(Gpu::open(&GpuSelector::First).expect("an NVIDIA GPU"));
        // A size no other test decodes, which no decoder kept in the process has.
        let spec = DecoderSpec {
            width: 1344,
            height: 768,
            ..hevc_4k(8, 8)
        };
        let first = Decoder::new(Arc::clone(&gpu), &spec).expect("a decoder made");
        let handle = first.inner.handle;
        let held = first.picture().expect("a surface");
        drop(first);
        let taken = TAKEN.load(Ordering::Relaxed);
        let while_held = Decoder::new(Arc::clone(&gpu), &spec).expect("a decoder made");
        assert_ne!(
            while_held.inner.handle, handle,
            "a picture still holds the first"
        );
        drop((held, while_held));
        let again = Decoder::new(Arc::clone(&gpu), &spec).expect("a decoder taken");
        assert_eq!(TAKEN.load(Ordering::Relaxed), taken + 1, "taken, not made");
        assert_eq!(
            again.inner.handle, handle,
            "the one kept longest of the two"
        );
        assert_eq!(again.inner.free.lock().len(), 8, "every surface free");
        let other = Decoder::new(
            Arc::clone(&gpu),
            &DecoderSpec {
                bit_depth: 10,
                ..spec
            },
        )
        .expect("a decoder made");
        assert_eq!(
            TAKEN.load(Ordering::Relaxed),
            taken + 1,
            "another depth is made"
        );
        drop((again, other));
    }
}
