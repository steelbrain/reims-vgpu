//! On Windows, a display's decoder cache: while one is held, a decoder's context let go when no
//! other context lives is kept with its config and its pool, an idle epoch, for the next session
//! of its shape to take back (`super::super::held`), so that a guest's sessions one after another
//! make no context, config or surfaces each. The graphics device holds one for as long as its
//! VA-API video lives.

use super::Display;

/// A display's decoder cache, held until it drops: then, where no context lives, everything the
/// display kept is destroyed, and the configs and pools kept let go of the display.
pub struct DecoderCache {
    display: Display,
}

impl Display {
    /// A decoder cache of this display's (module doc): the contexts kept while it is held are at
    /// most `IDLE_MAX_ENTRIES` and `IDLE_MAX_BYTES` of their charge (`super::super::held`).
    pub fn cache_decoders(&self) -> DecoderCache {
        self.inner.teardowns.hold_idle(|kept| kept.idle_bytes);
        DecoderCache {
            display: self.clone_ref(),
        }
    }
}

impl Drop for DecoderCache {
    /// Says how many contexts the display's sessions took back, where any did, then lets go.
    fn drop(&mut self) {
        let taken = self.display.inner.teardowns.taken_back();
        if taken > 0 {
            log::info!(
                "hardware video: VA-API: {taken} decoder sessions took back a context the display \
                 kept, its config and surfaces with it"
            );
        }
        self.display
            .inner
            .teardowns
            .release_idle(|asked| self.display.made(asked));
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
            &mut [],
            (SurfaceFormat::Nv12, 8),
            (128, 128),
            1,
        )
        .expect("a decoder's context");
        drop(context);
        drop(pool);
        let kept = display
            .inner
            .teardowns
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
        use crate::vaapi::H264Decoder;
        use crate::vaapi::va::target_check::streams;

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
            let kept = display
                .inner
                .teardowns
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
        use crate::vaapi::H264Decoder;
        use crate::vaapi::va::target_check::streams;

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
                let before = display.inner.teardowns.taken_back();
                session(false);
                on.extend((0..PER_BLOCK).map(|n| session(n == 0 || n == PER_BLOCK - 1)));
                taken += display.inner.teardowns.taken_back() - before;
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
