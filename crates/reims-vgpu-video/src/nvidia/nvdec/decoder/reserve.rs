//! Spare decoders for a run of short streams: once the kept decoders a stream could take are nearly
//! all taken, a worker makes a few more, so that the next short clip's first picture does not wait
//! for `cuvidCreateDecoder`.
//!
//! - **When.** Two like requests for a small H.264 or HEVC decoder ([`small`]) come within
//!   [`BURST`] of each other, and at most one decoder kept on their GPU serves another. Each made
//!   and each taken is a request, so a run that goes on has the spares it takes made again.
//! - **What.** Up to [`MAX_SPARE`] on all GPUs, the first two of the size asked, the others of a
//!   larger one asked on this GPU within [`LARGER`], where there was one: a stream takes a larger
//!   decoder too ([`Made::fit`]). They lie first among the kept decoders, count against
//!   [`KEPT_BYTES`] with them, and so go first where a real stream's comes back.
//! - **At what cost to the others.** A request takes no lock it would wait for. The worker makes a
//!   spare with none held, on a thread of its own, once [`SETTLE`] has passed, so that the stream
//!   that asked has its first pictures by then. A stream whose own decoder can't be made has the
//!   kept ones destroyed and is tried again (`make_in_room`), so that a spare never costs it one.
//! - **Until when.** They go as the kept ones do, with their GPU's idle context. Only sessions on a
//!   leased context have them made, and the worker holds a lease only while it makes one
//!   ([`optional_work`]): the context goes no later for them than that one's end.

use super::*;
use crate::core::runtime::MonoTime;
use crate::nvidia::on_demand::optional_work;
use std::sync::Weak;
use std::time::Duration;

/// The worker's name (ours).
const THREAD_NAME: &str = "reims-vgpu-video.nvdec-spare";

/// The spares there are at most, on all GPUs.
const MAX_SPARE: usize = 4;

/// Fewer kept decoders than this that serve a request, and spares are made.
const FEW: usize = 2;

/// The most a spare's decode surfaces hold, as [`KEPT_BYTES`] counts them.
const MAX_EACH: u64 = KEPT_BYTES / 64;

/// How soon after one another two requests are a run.
const BURST: Duration = Duration::from_secs(1);

/// How long a larger size asked is what the last spares are made for.
const LARGER: Duration = Duration::from_secs(30);

/// How long the worker leaves the GPU to the stream that asked.
const SETTLE: Duration = Duration::from_millis(80);

/// A decoder a stream had, made or taken.
struct Request<T> {
    gpu: Weak<T>,
    spec: DecoderSpec,
    time: MonoTime,
}

impl<T> Request<T> {
    /// Whether it is of `prior`'s run: the same decoder, on the same GPU, soon after it.
    fn follows(&self, prior: &Self) -> bool {
        self.spec == prior.spec
            && self.gpu.ptr_eq(&prior.gpu)
            && self.time.saturating_duration_since(prior.time) <= BURST
    }
}

/// The last requests.
struct Recent<T> {
    last: Option<Request<T>>,
    /// The last small one that asked for more than the ones after it, or the last.
    larger: Option<Request<T>>,
}

impl<T> Recent<T> {
    /// Notes `next`: what the larger spares are made for, where it goes on with a run of small
    /// ones. That is always a decoder this GPU made, never a size of our own.
    fn note(&mut self, next: Request<T>) -> Option<DecoderSpec> {
        let repeated = self.last.as_ref().is_some_and(|prior| next.follows(prior));
        let spec = next.spec;
        if small(&spec) {
            let keep = self.larger.as_ref().is_some_and(|old| {
                old.gpu.ptr_eq(&next.gpu)
                    && next.time.saturating_duration_since(old.time) <= LARGER
                    && serves(&old.spec, &spec)
                    && old.spec.surfaces >= spec.surfaces
            });
            if !keep {
                self.larger = Some(Request {
                    gpu: next.gpu.clone(),
                    spec,
                    time: next.time,
                });
            }
        }
        self.last = Some(next);
        self.larger
            .as_ref()
            .filter(|_| repeated && small(&spec))
            .map(|r| r.spec)
    }
}

/// The requests of every GPU.
static RECENT: Mutex<Recent<Gpu>> = Mutex::new(Recent {
    last: None,
    larger: None,
});

/// Whether a worker runs.
static BUSY: AtomicBool = AtomicBool::new(false);

/// The worker's hold of [`BUSY`].
struct Busy;

impl Drop for Busy {
    fn drop(&mut self) {
        BUSY.store(false, Ordering::Release);
    }
}

/// Whether spares are made for `spec`: a format whose decoder takes a larger one and more surfaces
/// ([`takes_larger`], [`adds_surfaces`]), and no more than [`MAX_EACH`].
fn small(spec: &DecoderSpec) -> bool {
    matches!(spec.codec, NvdecCodec::H264 | NvdecCodec::Hevc)
        && takes_larger(spec)
        && surface_bytes(spec) <= MAX_EACH
}

/// Whether a spare of `spec` fits beside kept decoders of `bytes`, `spares` of them spare and
/// `available` of them ones that serve the stream asked for, which are to be `limit`.
fn room(spec: &DecoderSpec, bytes: u64, spares: usize, available: usize, limit: usize) -> bool {
    available < limit
        && spares < MAX_SPARE
        && bytes.saturating_add(surface_bytes(spec)) <= KEPT_BYTES
}

/// [`room`] in `kept` for a `candidate` for the streams that ask for `spec` on `gpu`.
fn can_add(
    kept: &[Made],
    gpu: &Gpu,
    spec: &DecoderSpec,
    candidate: &DecoderSpec,
    limit: usize,
) -> bool {
    let available = kept
        .iter()
        .filter(|d| d.gpu.context() == gpu.context() && serves(&d.spec, spec))
        .count();
    let spares = kept.iter().filter(|d| d.spare).count();
    room(
        candidate,
        kept.iter().map(Made::bytes).sum(),
        spares,
        available,
        limit,
    )
}

/// Notes that a stream had a decoder for `spec`, which writes `output`, on `source`'s `gpu`, and has
/// spares made where it is one of a run (module docs). It waits for nothing.
pub(super) fn requested(
    source: &GpuSource,
    gpu: &Arc<Gpu>,
    mut spec: DecoderSpec,
    output: SurfaceFormat,
) {
    let GpuSource::Leased(lease) = source else {
        return;
    };
    spec.surfaces = spec.surfaces.clamp(1, MAX_SURFACES);
    let runtime = wait::runtime();
    let next = Request {
        gpu: Arc::downgrade(gpu),
        spec,
        time: runtime.now(),
    };
    let Some(larger) = RECENT.try_lock().and_then(|mut r| r.note(next)) else {
        return;
    };
    let few = (KEPT.try_lock()).is_some_and(|kept| can_add(&kept, gpu, &spec, &spec, FEW));
    if !few || BUSY.swap(true, Ordering::AcqRel) {
        return;
    }
    let busy = Busy;
    let lease = Arc::downgrade(lease);
    let started = runtime.spawn_optional(
        THREAD_NAME,
        Box::new(move || {
            let _busy = busy;
            runtime.sleep_until(runtime.deadline_in(SETTLE));
            optional_work(&**runtime, &lease, MAX_SPARE, |n, gpu| {
                let candidate = if n < MAX_SPARE / 2 { spec } else { larger };
                add(gpu, &spec, &candidate, output)
            });
        }),
    );
    if let Err(error) = started {
        log::debug!("no thread {THREAD_NAME} starts: {error}");
    }
}

/// Makes a spare of `candidate` on `gpu` for the streams that ask for `spec`, where there is room
/// for it before and after; whether it was kept.
fn add(gpu: &Arc<Gpu>, spec: &DecoderSpec, candidate: &DecoderSpec, output: SurfaceFormat) -> bool {
    if !can_add(&KEPT.lock(), gpu, spec, candidate, MAX_SPARE) {
        return false;
    }
    let made = Nvdec::get().and_then(|nvdec| Decoder::make(gpu, nvdec, candidate, output));
    let mut spare = match made {
        Ok(made) => made,
        Err(e) => {
            log::debug!(kind:% = e; "no spare NVDEC decoder is made: {e}");
            return false;
        }
    };
    spare.spare = true;
    let mut kept = KEPT.lock();
    let fits = can_add(&kept, gpu, spec, candidate, MAX_SPARE);
    if fits {
        kept.insert(0, spare);
    } else {
        drop(kept);
        spare.destroy();
    }
    fits
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> DecoderSpec {
        DecoderSpec {
            codec: NvdecCodec::H264,
            chroma: ChromaFormat::Yuv420,
            bit_depth: 8,
            width: 640,
            height: 368,
            surfaces: 8,
        }
    }

    /// A run is of one shape on one GPU, each request within [`BURST`] of the last.
    #[test]
    fn bursts_match_the_requested_format_and_device() {
        let gpu = Arc::new(0);
        let other = Arc::new(0);
        let at = |gpu, width, ms| Request {
            gpu: Arc::downgrade(gpu),
            spec: DecoderSpec { width, ..spec() },
            time: MonoTime::from_nanos(ms * 1_000_000u64),
        };
        let first = at(&gpu, 640, 10);
        assert!(at(&gpu, 640, 1010).follows(&first));
        assert!(!at(&gpu, 640, 1011).follows(&first));
        assert!(!at(&other, 640, 50).follows(&first));
        assert!(!at(&gpu, 1280, 50).follows(&first));
    }

    /// The larger spares are of the largest shape asked in the last [`LARGER`] that serves the run,
    /// and never of another codec's.
    #[test]
    fn a_larger_spare_must_match_recent_real_demand() {
        let gpu = Arc::new(0);
        let mut r = Recent {
            last: None,
            larger: None,
        };
        let large = DecoderSpec {
            width: 960,
            height: 544,
            ..spec()
        };
        let at = |shape, ms| Request {
            gpu: Arc::downgrade(&gpu),
            spec: shape,
            time: MonoTime::from_nanos(ms * 1_000_000u64),
        };
        assert_eq!(r.note(at(large, 0)), None);
        assert_eq!(r.note(at(spec(), 10)), None);
        assert_eq!(r.note(at(spec(), 20)), Some(large));
        assert_eq!(r.note(at(spec(), 31000)), None);
        assert_eq!(r.note(at(spec(), 31100)), Some(spec()));
        let hevc = DecoderSpec {
            codec: NvdecCodec::Hevc,
            ..spec()
        };
        assert_eq!(r.note(at(hevc, 31150)), None);
        assert_eq!(r.note(at(hevc, 31200)), Some(hevc));
    }

    /// A spare fits while the budget holds it, there are fewer than [`MAX_SPARE`], and the streams
    /// have fewer decoders to take than are wanted; none is made of VP9's or of a large size.
    #[test]
    fn capacity_counts_all_spares_and_compatible_decoders() {
        let mut spec = spec();
        assert!(small(&spec));
        let last = KEPT_BYTES - surface_bytes(&spec);
        assert!(room(&spec, last, MAX_SPARE - 1, 1, 2));
        assert!(!room(&spec, last + 1, 0, 0, 2));
        assert!(!room(&spec, 0, 0, 2, 2));
        assert!(!room(&spec, 0, MAX_SPARE, 0, 2));
        spec.codec = NvdecCodec::Vp9;
        assert!(!small(&spec));
        spec.codec = NvdecCodec::Hevc;
        spec.bit_depth = 10;
        assert!(small(&spec));
        spec.width = 3840;
        spec.height = 2160;
        assert!(!small(&spec));
    }
}
