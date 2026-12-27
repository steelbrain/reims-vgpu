//! Large surfaces' images made ahead, off the thread that carries the guest's ring
//! ([`ImagesAhead`]).
//!
//! The platform's runtime keeps memory made ahead for an image of up to its unit ([`PIECE`],
//! 16 MiB), and makes a longer one's on the thread that asks. A shape's image is asked for on the
//! ring-0 lane that names its surface, and a command buffer over the surface waits for that lane,
//! so a slow make holds back the frame, and the app takes another surface for its next one
//! meanwhile, whose image is one more make. **Measured** 2026-12-26 on an Intel UHD 630 under
//! Windows with nothing else running, a macOS 26.7.2 guest starting an app full screen at
//! 3840x2160 18 times: of 61 such makes 8 took 20 ms or more, the longest 36.0 ms, with none of it
//! on a CPU, and one start took 8 surfaces where the others took 3.
//!
//! So an ask of an image over [`AHEAD_OVER`] that finds none ready makes its own, as before, and
//! has [`AHEAD`] more of its kind made after it on a thread of these images' own, unless images
//! of another kind are kept or being made: a large window being resized asks for a new size at each
//! step, and one alone of these has images made ahead that none takes until they go. An app's layer
//! takes three surfaces, so the two after its first find theirs made. An ask that finds one
//! ready has none made: a layer of three costs three makes, as without this, and one that takes
//! more has the next two made after its fourth. An ask that comes while its kind's make runs waits
//! for that make alone (`spares`), and an ask of another kind for none.
//!
//! - **The kind** is all the image is made with: its whole descriptor, and the device's recoveries,
//!   as an image of a lost device's is made again without its bytes.
//! - **What the guest sees** does not change: the image is the platform's own, at no resource index,
//!   address or id of the guest's, cleared at its make as one made at the ask is.
//! - **Memory.** Those kept and being made are of one kind, so they are never more than [`AHEAD`],
//!   whatever is asked for. One no ask took goes [`KEPT_NS`] after its make, so none is held at
//!   rest. None is made where they would be over an eighth of
//!   the caches' budget, or while the process records.
//! - **A reset, a save or the device's end** waits for the one make running, at most.

use std::ops::ControlFlow;
use std::sync::Arc;

use parking_lot::RwLock;
use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
use reims_vgpu_vulkan::core::platform::values::TextureDesc;
use reims_vgpu_vulkan::core::platform::{Handle as _, Platform};

use super::super::age_timer::{AgeStop, AgeTimer};
use super::spares::{SpareCodes, Spares};
use super::{Now, PIECE, ShapeMaker};

/// The images made ahead after an ask that found none: with it, the three surfaces of an app's
/// layer.
const AHEAD: usize = 2;

/// Images of more bytes than this are made ahead: the platform's runtime makes the memory of
/// those up to it ahead itself.
pub(super) const AHEAD_OVER: u64 = PIECE;

/// How long, in nanoseconds, an image made ahead is kept for an ask.
const KEPT_NS: u64 = 1_000_000_000;

/// The kinds the images made ahead count (the module doc). No degradation.
static CODES: SpareCodes = SpareCodes {
    used: "surface-images-ahead-used",
    missed: "surface-images-ahead-missed",
    waited: "surface-images-ahead-waited",
    wait_ns: "surface-images-ahead-wait-ns",
    wait_max_ns: "surface-images-ahead-wait-max-ns",
    made: "surface-images-ahead-made",
    dropped: "surface-images-ahead-dropped",
};

/// The images made ahead for a device's caches (the module doc).
pub(super) struct ImagesAhead<P: Platform> {
    spares: Arc<Spares<(TextureDesc, u64), P::Texture>>,
    /// Lets go of those no ask took, stopped as these go.
    timer: AgeStop,
    /// Images of more bytes than this are made ahead ([`AHEAD_OVER`]).
    over: u64,
    /// The most nanoseconds an ask waits for the make of its image (`spares::TAKE_WAIT_NS`).
    wait: u64,
}

impl<P: Platform> ImagesAhead<P> {
    /// None made yet; each make will hold the device's reset `gate` shared. `None` where the
    /// host refuses the thread that lets go of those not taken, logged: images are then made at
    /// their asks alone.
    pub(super) fn new(
        platform: Arc<P>,
        gate: Arc<RwLock<()>>,
        now: Now,
        over: u64,
        wait: u64,
    ) -> Option<Self> {
        let spares = Arc::new(Spares::new(
            "reims-vgpu.graphics-images-ahead",
            gate,
            &CODES,
            Arc::clone(&now),
        ));
        spares.set_depth(AHEAD as u64);
        let timer = Arc::new(AgeTimer::new(now, KEPT_NS));
        let aged = Arc::downgrade(&spares);
        let started = timer.start(
            "reims-vgpu.graphics-images-ahead-age",
            platform,
            move |now| match aged.upgrade() {
                Some(spares) => ControlFlow::Continue(spares.age(now, KEPT_NS)),
                None => ControlFlow::Break(()),
            },
        );
        if let Err(error) = started {
            log::warn!(
                kind:% = "images-ahead";
                "no large surface's image is made ahead, as those not taken could not be let go \
                 of ({error}): each is made as it is asked for"
            );
            return None;
        }
        Some(ImagesAhead {
            spares,
            timer: AgeStop(timer),
            over,
            wait,
        })
    }

    /// Whether an image of `bytes` is made ahead, where the caches may hold `budget`, if any
    /// bounds them.
    pub(super) fn takes(&self, bytes: u64, budget: Option<u64>) -> bool {
        let held = bytes.saturating_mul(AHEAD as u64);
        bytes > self.over
            && budget.is_none_or(|budget| held <= budget / 8)
            && !reims_vgpu_vulkan::recorder::on()
    }

    /// An image of `desc` on `device`: one made ahead, where one is or is being made, else one
    /// `maker` makes now, with [`AHEAD`] more made after it where none of another kind are. `None` where `maker` makes none.
    pub(super) fn image(
        &self,
        maker: &ShapeMaker<P>,
        device: &P::Device,
        desc: &TextureDesc,
    ) -> Option<P::Texture> {
        let kind = (*desc, device.recoveries());
        if let Some(image) = self.spares.take_within(&kind, self.wait) {
            return Some(image);
        }
        let image = maker(device, desc, false)?;
        let (maker, device, desc) = (Arc::clone(maker), device.clone_ref(), *desc);
        (self.spares).want_alone(kind, move || maker(&device, &desc, false));
        self.timer.0.wanted();
        Some(image)
    }

    /// Waits until no image is being made ahead, then how many are kept.
    #[cfg(test)]
    pub(super) fn settled(&self) -> usize {
        self.spares.settle();
        self.spares.kept().len()
    }
}
