//! The rt platform's GPU copies of the VA-API arm's pictures on Windows (`super::open_on_rt`):
//! the draws into a cache's surface, and a copier that takes no picture. A picture there is
//! decoded into a shared Direct3D 12 texture of the VA crate's pool (`Frame::texture`). Where its
//! output is its cache's surface, it is drawn into the Direct3D 11 textures under the surface's
//! planes (`graphics::drawn`), and the copier is not asked. Elsewhere, as for a picture that
//! lands in a cache's buffer, [`RtCopies`]' copier declines it at the GPU's copy, the module
//! doc's second way, as rt imports no image of the Direct3D 12 texture, and counts it
//! ([`DECLINED_CODE`]); the picture then lands by the CPU's copy, the third way: read back by
//! `vaGetImage` and copied into the session's staging, which is copied into the output's device
//! cache.
//!
//! **Measured** (2026-11-19, Intel UHD 630, Vulkan driver 101.2145, Mesa 26.2.7's `vaon12`): the
//! CPU's copy of a 1080p NV12 picture took 18.77 ms at the mean, a 4K NV12 picture's 68.35 ms
//! and a 4K P010 picture's 79.28 ms, of which the read back took 15.09 ms, 57.00 ms and
//! 60.49 ms. The draws took 0.6 to 3.6 ms a picture by stream, 6.8 ms at most (2026-12-03, the
//! same GPU, 75 streams of the conformance suite).
//!
//! **The draws.** The copies also make the video's draws into a cache's planes over Direct3D 11
//! textures (`graphics::drawn`), at the video's open, so that no picture waits for their devices
//! and pipelines ([`RtCopies::new`]). Where they make none (a device answers no
//! `ExtendedResourceSharing`, or a call fails), the open logs why and the caches keep their
//! planes in images of their own, where the CPU's copy lands each picture.

use std::sync::Arc;

use reims_vgpu_video::core::backend::DeviceWrite;
use reims_vgpu_video::core::runtime::Runtime;
use reims_vgpu_video::vaapi::{Frame, GuestWrites, PlaneDraw};
use reims_vgpu_vulkan::RtPlatform;

use super::super::drawn::DRAW_HOLD;
use super::super::media_foundation::Encoders;
use super::super::video_host::{BackendError, OutputPlane};
use super::{GpuCopier, GpuCopies, GpuFiller};

/// The code of a picture the rt platform's GPU copy declined on Windows, which the CPU copied
/// (docs/conventions.md, "Each degradation is logged once per boot, then counted").
pub(crate) const DECLINED_CODE: &str = "rt-video-gpu-copy-declined";

/// Why the rt platform's GPU copy declines a picture on Windows.
const WHY: &str = "the rt platform imports no shared Direct3D 12 texture to copy from";

/// The rt platform's GPU copies on Windows: a copier that declines each picture, no fills of the
/// VA-API encoder's inputs, whose frames the CPU uploads (`super::tried_hevc`), the draws into a
/// cache's planes over Direct3D 11 textures where they were made (module doc), and the driver's
/// encoder through Media Foundation (`graphics::media_foundation`).
pub(super) struct RtCopies {
    /// The draws, made at the video's open.
    draw: Option<Arc<PlaneDraw>>,
    /// The driver's H.264 encoder through Media Foundation, its trial begun once the video opened.
    encoders: Option<Encoders>,
    /// How many command buffers the device was given.
    committed: Arc<dyn Fn() -> u64 + Send + Sync>,
}

impl RtCopies {
    /// The copies of the video on the DXGI adapter of `luid`, with its draws made there, their
    /// waits bounded on `runtime`'s clock, by their frame's deadline and then [`DRAW_HOLD`] where
    /// the GPU's work stalled, as a landing's are; where none are made, the line says why (module
    /// doc's "The draws").
    pub(super) fn new(
        luid: [u8; 8],
        runtime: Arc<dyn Runtime>,
        committed: Arc<dyn Fn() -> u64 + Send + Sync>,
    ) -> RtCopies {
        let encoders = Some(Encoders::open(luid, &runtime));
        let draw = match PlaneDraw::new(Some(luid), runtime, DRAW_HOLD) {
            Ok(draw) => Some(Arc::new(draw)),
            Err(why) => {
                log::info!(
                    "hardware video: no draws into the caches' planes over Direct3D 11 textures \
                     ({why}): each picture lands by the CPU's copy"
                );
                None
            }
        };
        RtCopies {
            draw,
            encoders,
            committed,
        }
    }
}

impl GpuCopies<RtPlatform> for RtCopies {
    fn copier(&self) -> Result<Box<dyn GpuCopier<RtPlatform>>, String> {
        Ok(Box::new(RtCopier))
    }

    fn filler(&self) -> Result<Box<dyn GpuFiller<RtPlatform>>, String> {
        Err(WHY.to_owned())
    }

    fn plane_draws(&self) -> Option<Arc<PlaneDraw>> {
        self.draw.clone()
    }

    fn encoders(&self) -> Option<&Encoders> {
        self.encoders.as_ref()
    }

    fn committed(&self) -> Arc<dyn Fn() -> u64 + Send + Sync> {
        Arc::clone(&self.committed)
    }
}

/// One session's copier: each picture declined and counted (module doc).
struct RtCopier;

impl GpuCopier<RtPlatform> for RtCopier {
    fn copy(
        &mut self,
        _frame: &Frame,
        _imports: &GuestWrites,
        _luma: &OutputPlane<RtPlatform>,
        _chroma: &OutputPlane<RtPlatform>,
    ) -> Result<DeviceWrite, BackendError> {
        Ok(declined())
    }
}

/// A picture's GPU copy declined, and counted (module doc).
fn declined() -> DeviceWrite {
    reims_vgpu_vulkan::answer::count_kind(DECLINED_CODE);
    DeviceWrite::Declined(WHY.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A session has a copier, whose every picture is declined with why and counted by its code,
    /// so that the CPU's copy lands each; and its fills are refused with why (module doc).
    #[test]
    fn each_picture_is_declined_with_why_and_counted_and_the_fills_are_refused() {
        let counted = || crate::platform::counted(DECLINED_CODE);
        let copies = RtCopies {
            draw: None,
            encoders: None,
            committed: Arc::new(|| 0),
        };
        assert!(copies.copier().is_ok());
        assert_eq!(copies.filler().err().as_deref(), Some(WHY));
        assert!(copies.plane_draws().is_none());
        let before = counted();
        for n in 1..=2 {
            assert_eq!(declined(), DeviceWrite::Declined(WHY.to_owned()));
            assert_eq!(counted(), before + n);
        }
    }
}
