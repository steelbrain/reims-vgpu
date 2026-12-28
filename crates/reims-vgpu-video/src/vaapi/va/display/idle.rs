//! On Windows, a display's decoder cache: while one is held, a decoder's context let go when no
//! other context lives is kept with its config and its pool, an idle epoch, for the next session
//! of its shape to take back (`super::super::held`), so that a guest's sessions one after another
//! make no context, config or surfaces each. The graphics device holds one for as long as its
//! VA-API video lives. A thread of the cache's lets what is kept go once no session took it back
//! for a while, or the host's memory runs short (`super::super::lifecycle::Driver::watch`).

use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use super::{DRIVER, Display};
use crate::core::runtime::Runtime;

/// The name of a cache's thread (ours).
const THREAD_NAME: &str = "reims-vgpu-video.vaapi-idle";

#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateMemoryResourceNotification(kind: i32) -> *mut c_void;
    fn QueryMemoryResourceNotification(handle: *mut c_void, state: *mut i32) -> i32;
    fn CloseHandle(handle: *mut c_void) -> i32;
}

/// `LowMemoryResourceNotification`.
const LOW_MEMORY: i32 = 0;

/// What Windows says of the host's memory: signalled while little of it is left.
struct HostMemory(*mut c_void);

impl HostMemory {
    fn new() -> Self {
        // SAFETY: a call with no pointers.
        Self(unsafe { CreateMemoryResourceNotification(LOW_MEMORY) })
    }

    /// Whether little is left; no where Windows does not say.
    fn is_short(&self) -> bool {
        let mut short = 0;
        // SAFETY: the handle is the notification's made above, or null, which the call refuses, and
        // `short` is writable.
        !self.0.is_null()
            && unsafe { QueryMemoryResourceNotification(self.0, &raw mut short) } != 0
            && short != 0
    }
}

impl Drop for HostMemory {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: the handle made above, closed once.
            unsafe { CloseHandle(self.0) };
        }
    }
}

/// A display's decoder cache, held until it drops: then, where no context lives, everything the
/// display kept is destroyed, and the configs and pools kept let go of the display.
pub struct DecoderCache {
    display: Display,
    /// Set as the cache goes, for its thread; `None` where none started, and nothing is kept.
    gone: Option<Arc<AtomicBool>>,
    /// How many contexts the process's sessions had taken back as it was made.
    taken_before: u64,
}

impl Display {
    /// A decoder cache of this display's (module doc): the contexts kept while it is held are at
    /// most `IDLE_MAX_BYTES` of their charge (`super::super::held`), and none where the thread that
    /// lets them go does not start.
    pub fn cache_decoders(&self) -> DecoderCache {
        let gone = Arc::new(AtomicBool::new(false));
        let started = {
            let (runtime, gone) = (Arc::clone(self.runtime()), Arc::clone(&gone));
            self.runtime().spawn(
                THREAD_NAME,
                Box::new(move || {
                    let memory = HostMemory::new();
                    DRIVER.watch(&*runtime, &gone, || memory.is_short());
                }),
            )
        };
        if let Err(error) = &started {
            log::warn!(
                "hardware video: VA-API: no thread {THREAD_NAME} starts, and no decoder is kept \
                 for the next session: {error}"
            );
        } else {
            DRIVER.hold_idle(&self.inner.line, |kept| {
                (kept.display().owner(), kept.idle_bytes)
            });
        }
        DecoderCache {
            display: self.clone_ref(),
            gone: started.is_ok().then_some(gone),
            taken_before: DRIVER.taken_back(),
        }
    }
}

impl Drop for DecoderCache {
    /// Says how many contexts the display's sessions took back, where any did, then lets go.
    fn drop(&mut self) {
        let taken = DRIVER.taken_back() - self.taken_before;
        if taken > 0 {
            log::info!(
                "hardware video: VA-API: {taken} decoder sessions took back a context the display \
                 kept, its config and surfaces with it"
            );
        }
        if let Some(gone) = &self.gone {
            DRIVER.release_idle(&self.display.inner.line);
            gone.store(true, Ordering::Release);
            DRIVER.cache_went();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::vaapi::va::caps::{Context, Profile};
    use crate::vaapi::va::surface::SurfaceFormat;

    #[test]
    #[ignore = "needs the Windows VA-API adapter"]
    fn the_last_decoder_is_reused_and_the_owner_breaks_the_display_cycle() {
        let display = crate::vaapi::va::teardown::display();
        let weak = Arc::downgrade(&display.inner);
        let owner = display.cache_decoders();
        let (context, pool) = Context::new_decoder(
            &display,
            Profile::H264_HIGH,
            (SurfaceFormat::Nv12, 8),
            (128, 128),
            1,
        )
        .expect("a decoder's context");
        drop(context);
        drop(pool);
        let kept = DRIVER
            .take(|_| true)
            .expect("the sole decoder retained between sessions");
        display.context_let_go(kept);
        drop(display);
        assert!(weak.upgrade().is_some());
        drop(owner);
        assert!(
            weak.upgrade().is_none(),
            "cached config/pool kept the display alive"
        );
    }

    #[test]
    #[ignore = "needs the Windows VA-API adapter"]
    fn frames_outlive_the_cache_and_reused_decoders_preserve_pixels() {
        use crate::known_streams as streams;
        use crate::vaapi::H264Decoder;

        let stream = streams::h264(128, 128);
        let display = crate::vaapi::va::teardown::display();
        let weak = Arc::downgrade(&display.inner);
        let owner = display.cache_decoders();
        let mut expected = None;
        let mut last = None;
        for _ in 0..4 {
            let mut decoder = H264Decoder::new_annex_b(&display);
            let frame = decoder
                .decode(&stream.units[0], 0)
                .expect("the first picture")
                .pop()
                .expect("a picture");
            let pixels = nv12(&frame);
            assert_eq!(
                pixels[0],
                u8::try_from(streams::sample(0, 0, 0, 8)).unwrap()
            );
            if let Some(expected) = &expected {
                assert_eq!(&pixels, expected);
            } else {
                expected = Some(pixels);
            }
            drop(decoder);
            let kept = DRIVER
                .take(|_| true)
                .expect("the decoded context retained with outstanding frames");
            display.context_let_go(kept);
            last = Some(frame);
        }
        drop(owner);
        drop(display);
        assert!(weak.upgrade().is_some(), "the held frame owns its pool");
        let frame = last.as_ref().expect("the last picture");
        assert_eq!(Some(nv12(frame)), expected);
        drop(last);
        assert!(
            weak.upgrade().is_none(),
            "late frames left a context/display cycle"
        );
    }

    /// A decoder that takes back what the last session of its shape left decodes every picture of a
    /// stream as the first decoder did, the first picture among them, in H.264 and in HEVC Main 10:
    /// behind a session of other pictures, which ended in the middle of its stream too.
    #[test]
    #[ignore = "needs the Windows VA-API adapter"]
    fn a_decoder_taken_back_decodes_as_a_new_one() {
        use crate::known_streams as streams;
        use crate::vaapi::va::frame::Frame;
        use crate::vaapi::{H264Decoder, HevcDecoder};

        fn samples(frames: &[Frame]) -> Vec<Vec<u8>> {
            let of = |frame: &Frame| {
                let (width, height) = (frame.width() as usize, frame.height() as usize);
                let row = width * if frame.bit_depth() == 10 { 2 } else { 1 };
                let mut pixels = vec![0; row * height * 3 / 2];
                let (y, uv) = pixels.split_at_mut(row * height);
                if frame.bit_depth() == 10 {
                    frame.copy_p010_to(y, row, uv, row).expect("pixels");
                } else {
                    frame.copy_nv12_to(y, row, uv, row).expect("pixels");
                }
                pixels
            };
            frames.iter().map(of).collect()
        }

        let display = crate::vaapi::va::teardown::display();
        let session = |hevc: bool, units: &[Vec<u8>]| {
            let mut pictures = Vec::new();
            if hevc {
                let mut decoder = HevcDecoder::unchecked(&display);
                for (id, unit) in (0..).zip(units) {
                    pictures.extend(samples(&decoder.decode(unit, id).expect("a decode")));
                }
                pictures.extend(samples(&decoder.flush().expect("the flush")));
            } else {
                let mut decoder = H264Decoder::new_annex_b(&display);
                for (id, unit) in (0..).zip(units) {
                    pictures.extend(samples(&decoder.decode(unit, id).expect("a decode")));
                }
                pictures.extend(samples(&decoder.flush().expect("the flush")));
            }
            pictures
        };
        for hevc in [false, true] {
            let [units, others] =
                [streams::sample as streams::Sample, streams::flat_sample].map(|sample| {
                    if hevc {
                        streams::hevc_of(240, 144, 10, sample).units
                    } else {
                        streams::h264_of(240, 144, sample).units
                    }
                });
            let alone = session(hevc, &units);
            assert_eq!(alone.len(), units.len());
            for cached in [false, true] {
                let cache = cached.then(|| display.cache_decoders());
                session(hevc, &others);
                let before = DRIVER.taken_back();
                for left in [others.len(), 2, 1] {
                    let how = format!("hevc {hevc}, cached {cached}, behind {left} pictures");
                    assert_ne!(session(hevc, &others[..left])[0], alone[0], "{how}");
                    let decoded = session(hevc, &units);
                    assert!(decoded == alone, "{how}");
                }
                let taken_back = DRIVER.taken_back() - before;
                assert_eq!(taken_back, if cached { 6 } else { 0 }, "hevc {hevc}");
                drop(cache);
            }
        }
    }

    /// 4K sessions of ten bits one after another, each of whose pictures is held until its end as a
    /// player holds them, have one decoder between them, kept with every surface it made, where
    /// each decoder made leaves its heap for good (docs/video/bugs.md, U31); and what is kept goes
    /// back to the host once no session came for `IDLE_MOST`.
    #[test]
    #[ignore = "needs the Windows VA-API adapter"]
    fn sessions_at_4k_one_after_another_have_one_decoder_which_goes_after_a_while() {
        use std::time::Duration;

        use crate::vaapi::HevcDecoder;
        use crate::vaapi::va::lifecycle::IDLE_MOST;

        let stream = crate::known_streams::hevc(3840, 2160, 10);
        let display = crate::vaapi::va::teardown::display();
        let _cache = display.cache_decoders();
        let before = DRIVER.taken_back();
        for session in 0..4 {
            let mut decoder = HevcDecoder::unchecked(&display);
            let mut frames = Vec::new();
            for (id, unit) in (0..).zip(&stream.units) {
                frames.extend(decoder.decode(unit, id).expect("a decode"));
            }
            frames.extend(decoder.flush().expect("the flush"));
            assert_eq!(frames.len(), stream.units.len());
            for frame in &frames {
                frame.sync().expect("the picture done");
            }
            drop(decoder);
            assert_eq!(DRIVER.taken_back() - before, session, "taken back so far");
        }
        let is_kept = || DRIVER.idle_epoch().is_some();
        std::thread::sleep(IDLE_MOST / 2);
        assert!(is_kept(), "kept for its time");
        std::thread::sleep(IDLE_MOST / 2 + Duration::from_secs(1));
        assert!(!is_kept(), "kept past its time");
    }

    /// `frame`'s NV12 samples, read back: its rows of luma, then of chroma.
    fn nv12(frame: &crate::vaapi::va::frame::Frame) -> Vec<u8> {
        let (width, height) = (frame.width() as usize, frame.height() as usize);
        let mut pixels = vec![0; width * height * 3 / 2];
        let (y, uv) = pixels.split_at_mut(width * height);
        frame.copy_nv12_to(y, width, uv, width).expect("pixels");
        pixels
    }

    /// The sessions of each block of [`one_picture_sessions_start_with_and_without_the_cache`].
    const PER_BLOCK: usize = 8;

    /// Its blocks of each kind, alternating, for each size.
    const BLOCKS: usize = 3;

    /// One-picture sessions one after another on one display, as a guest's thumbnails and probes
    /// make them: each a decoder made, its first picture decoded and waited for, and let go,
    /// timed from the decoder's making to the picture done. For each size, blocks of sessions
    /// with no decoder cache alternate with blocks holding one (its first session, which fills
    /// the cache, untimed); a cached block's first and last pictures are read back and checked.
    /// Prints each kind's median and spread (the 10th and 90th percentiles) and the contexts
    /// its sessions took back: a measurement, run by hand on the Windows host.
    #[test]
    #[ignore = "needs the Windows VA-API adapter; a measurement, its rows printed"]
    fn one_picture_sessions_start_with_and_without_the_cache() {
        use std::time::Duration;

        use crate::core::runtime::{Runtime, StdRuntime};
        use crate::known_streams as streams;
        use crate::vaapi::H264Decoder;

        let display = crate::vaapi::va::teardown::display();
        for (width, height) in [(1280, 720), (1920, 1088), (3840, 2160)] {
            let stream = streams::h264(width, height);
            let session = |check: bool| {
                let start = StdRuntime.now();
                let mut decoder = H264Decoder::new_annex_b(&display);
                let frame = decoder
                    .decode(&stream.units[0], 0)
                    .expect("a decode")
                    .pop()
                    .expect("a picture");
                frame.sync().expect("the picture done");
                let took = StdRuntime.now().saturating_duration_since(start);
                if check {
                    let pixels = nv12(&frame);
                    let (w, h) = (width as usize, height as usize);
                    for (x, y) in [(0, 0), (w / 2, h / 2), (w - 1, h - 1)] {
                        let want = streams::sample(0, x as u32, y as u32, 8);
                        assert_eq!(u16::from(pixels[y * w + x]), want, "luma at {x},{y}");
                    }
                }
                took
            };
            session(true);
            let (mut off, mut on, mut taken) = (Vec::new(), Vec::new(), 0);
            for _ in 0..BLOCKS {
                off.extend((0..PER_BLOCK).map(|_| session(false)));
                let cache = display.cache_decoders();
                let before = DRIVER.taken_back();
                session(false);
                on.extend((0..PER_BLOCK).map(|n| session(n == 0 || n == PER_BLOCK - 1)));
                taken += DRIVER.taken_back() - before;
                drop(cache);
            }
            let row = |times: &mut Vec<Duration>| {
                times.sort();
                let at = |q: usize| times[(times.len() - 1) * q / 100].as_secs_f64() * 1e3;
                format!(
                    "median {:.2} ms (p10 {:.2}, p90 {:.2})",
                    at(50),
                    at(10),
                    at(90)
                )
            };
            println!(
                "SESSION_START {width}x{height}: no cache {}; cache {}; {taken} of {} cached \
                 sessions took a context back",
                row(&mut off),
                row(&mut on),
                BLOCKS * PER_BLOCK
            );
        }
    }
}
