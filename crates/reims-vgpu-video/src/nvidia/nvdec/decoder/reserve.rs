//! Reserve decoders when a sequence of short streams takes the last compatible
//! handles. The first two spares use the requested format and size. Up to two
//! more can use a recent larger size that NVDEC accepted on this same GPU.
//! The foreground takes spares through the ordinary capabilities and fit checks.
//! It neither waits for a spare nor hands the worker any guest bytes.
//!
//! Four spare handles across all GPUs, each with at most 8 MiB of estimated
//! decode surfaces, share the kept pool's budget. These estimates exclude the
//! driver's internal state. A returning real decoder displaces spares first.
//! The worker starts only for leased GPUs and keeps no lease while it sleeps.

use super::*;
use crate::core::runtime::{MonoTime, park_for_good};
use std::sync::Weak;
use std::time::Duration;

const MAX_SPARE: usize = 4;
// Surface estimates as in the kept pool. Other driver allocations are extra.
const MAX_EACH: u64 = KEPT_BYTES / 64;
const BURST: Duration = Duration::from_secs(1);
const SETTLE: Duration = Duration::from_millis(80);

struct Request<T> {
    gpu: Weak<T>,
    spec: DecoderSpec,
    time: MonoTime,
}

impl<T> Request<T> {
    fn follows(&self, prior: &Self) -> bool {
        self.spec == prior.spec
            && self.gpu.ptr_eq(&prior.gpu)
            && self.time.saturating_duration_since(prior.time) <= BURST
    }
}

struct Recent<T> {
    last: Option<Request<T>>,
    larger: Option<Request<T>>,
}
impl<T> Recent<T> {
    // Remember a shape that actually passed this device's checks. Never
    // synthesize dimensions or assume that different codecs can share.
    fn note(&mut self, next: Request<T>) -> Option<DecoderSpec> {
        let repeated = self.last.as_ref().is_some_and(|prior| next.follows(prior));
        let spec = next.spec;
        if small(&spec) {
            let keep = self.larger.as_ref().is_some_and(|old| {
                old.gpu.ptr_eq(&next.gpu)
                    && next.time.saturating_duration_since(old.time) <= Duration::from_secs(30)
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

static RECENT: Mutex<Recent<Gpu>> = Mutex::new(Recent {
    last: None,
    larger: None,
});
static BUSY: AtomicBool = AtomicBool::new(false);
struct Busy;
impl Drop for Busy {
    fn drop(&mut self) {
        BUSY.store(false, Ordering::Release);
    }
}

fn small(spec: &DecoderSpec) -> bool {
    matches!(spec.codec, NvdecCodec::H264 | NvdecCodec::Hevc)
        && takes_larger(spec)
        && surface_bytes(spec) <= MAX_EACH
}

fn room(spec: &DecoderSpec, bytes: u64, spares: usize, available: usize, limit: usize) -> bool {
    available < limit
        && spares < MAX_SPARE
        && bytes.saturating_add(surface_bytes(spec)) <= KEPT_BYTES
}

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
    if BUSY.load(Ordering::Acquire) {
        return;
    }
    {
        let Some(kept) = KEPT.try_lock() else { return };
        if !can_add(&kept, gpu, &spec, &spec, 2) {
            return;
        }
    }
    if BUSY.swap(true, Ordering::AcqRel) {
        return;
    }
    let busy = Busy;
    let weak = Arc::downgrade(lease);
    let _ = runtime.try_spawn_video_spare(Box::new(move || {
        let _busy = busy;
        runtime.sleep_until(runtime.deadline_in(SETTLE));
        for i in 0..MAX_SPARE {
            // The first two spares are exact. The others may serve a
            // recent larger stream as well, via Made::fit at actual use.
            let candidate = if i < MAX_SPARE / 2 { spec } else { larger };
            let Some(_step) = runtime.exit_step() else {
                park_for_good()
            };
            // The session owns the lease while we sleep. Each driver call
            // retains it to completion and stays inside the exit gate.
            let Some(lease) = weak.upgrade() else { break };
            if !lease.has_owner() {
                break;
            }
            let Ok(gpu) = lease.gpu() else { break };
            if !can_add(&KEPT.lock(), &gpu, &spec, &candidate, MAX_SPARE) {
                break;
            }
            let Ok(nvdec) = Nvdec::get() else { break };
            let result = Decoder::make(Arc::clone(&gpu), nvdec, &candidate, output);
            let Ok(mut extra) = result else { break };
            if !lease.has_owner() {
                extra.destroy();
                break;
            }
            let mut kept = KEPT.lock();
            if !can_add(&kept, &gpu, &spec, &candidate, MAX_SPARE) {
                drop(kept);
                extra.destroy();
                break;
            }
            extra.spare = true;
            // The first to leave on ordinary demand or budget pressure.
            kept.insert(0, extra);
        }
    }));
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
