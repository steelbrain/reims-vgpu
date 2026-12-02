//! The device owner's bounded reuse of decoders between Windows video sessions.

use super::Display;

/// Keeps eligible idle decoders until the device's video owner is dropped.
pub struct DecoderCache {
    display: Display,
}

impl Display {
    /// Retains idle decoder contexts for short sessions on this display.
    pub fn cache_decoders(&self) -> DecoderCache {
        self.inner.teardowns.hold_idle(|kept| kept.idle_bytes);
        DecoderCache {
            display: self.clone_ref(),
        }
    }
}

impl Drop for DecoderCache {
    fn drop(&mut self) {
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
            SurfaceFormat::Nv12,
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
    #[ignore = "needs Windows VA-API and RVG_VA_IDLE_MP4 (small H.264 MP4)"]
    fn frames_outlive_the_cache_and_reused_decoders_preserve_pixels() {
        use crate::vaapi::H264Decoder;
        use reims_vgpu_video_conformance::mp4;

        let file = std::fs::read(std::env::var_os("RVG_VA_IDLE_MP4").expect("RVG_VA_IDLE_MP4"))
            .expect("the fixture");
        let track = mp4::h264_track(&file).expect("an H.264 track");
        let display = crate::vaapi::va::teardown::display();
        let weak = Arc::downgrade(&display.inner);
        let owner = display.cache_decoders();
        let mut expected = None;
        let mut last = None;
        for _ in 0..4 {
            let mut decoder = H264Decoder::new(&display, &track.avcc).expect("a decoder");
            let (offset, size) = track.samples[0];
            let frame = decoder
                .decode(&file[offset..offset + size], 0)
                .expect("the first picture")
                .pop()
                .expect("a picture");
            let mut pixels = vec![0; (frame.width() * frame.height() * 3 / 2) as usize];
            let stride = frame.width() as usize;
            let (y, uv) = pixels.split_at_mut(stride * frame.height() as usize);
            frame.copy_nv12_to(y, stride, uv, stride).expect("pixels");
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
        let mut pixels = vec![0; (frame.width() * frame.height() * 3 / 2) as usize];
        let stride = frame.width() as usize;
        let (y, uv) = pixels.split_at_mut(stride * frame.height() as usize);
        frame
            .copy_nv12_to(y, stride, uv, stride)
            .expect("late pixels");
        assert_eq!(Some(pixels), expected);
        drop(last);
        assert!(
            weak.upgrade().is_none(),
            "late frames left a context/display cycle"
        );
    }
}
