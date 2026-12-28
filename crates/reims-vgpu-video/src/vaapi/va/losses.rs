//! What a driver loses all at once: every context of a display, as its GPU is reset.
//!
//! **Read from code** (Mesa's development branch, 2026-12-27, before 27.0:
//! `frontends/va/context.c`'s `vlVaHandleDeviceReset`, `picture.c`): the `vaEndPicture` that finds
//! the GPU's context lost, whichever of the display's contexts it is of, marks every context of
//! the display lost, lets go of every surface's fence, and answers
//! `VA_STATUS_ERROR_INVALID_CONTEXT`. Each call on a context made before answers the same from
//! then on, and one made after works. A `vaSyncSurface2` of a picture that was never decoded
//! answers success, its fence gone. Mesa up to 26.3 ends the process at such a reset.
//!
//! So a display counts its losses ([`Losses`]), and what is made on it keeps the [`Era`] it was
//! made in: a decoder's pool and session, an encoder's session and a video-processing context of
//! an era past are lost, whichever call found it. A lost pool's pictures fail, and the decoder
//! makes another session at the stream's next picture that may start afresh
//! (`super::session::renew`), an encoder at its next frame, and the runs into guest buffers
//! another context at once (`super::zero_copy`).

use std::sync::atomic::{AtomicU64, Ordering};

use super::display::Error;
use super::ffi;

/// When something was made on a display: between two of its losses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Era(u64);

/// How many times a display's driver lost its contexts (module docs).
#[derive(Debug, Default)]
pub(super) struct Losses(AtomicU64);

impl Losses {
    /// The era of what is made from now on. Read before it is made, so that what a loss met
    /// half made is of the era past.
    pub(super) fn era(&self) -> Era {
        Era(self.0.load(Ordering::Acquire))
    }

    /// Whether what was made in `era` is lost.
    pub(super) fn is_past(&self, era: Era) -> bool {
        self.era() != era
    }

    /// Takes in `result`, of a call on what was made in `era`: where the driver answered that the
    /// context is none of its own, `era` is past from now on. One loss is counted once, however
    /// many of the era's contexts answer it, so that what was made since stays whole.
    pub(super) fn note<T>(&self, era: Era, result: &Result<T, Error>) {
        let Err(
            error @ Error::Va {
                status: ffi::VA_STATUS_ERROR_INVALID_CONTEXT,
                ..
            },
        ) = result
        else {
            return;
        };
        let next = era.0.wrapping_add(1);
        if (self.0)
            .compare_exchange(era.0, next, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            log::warn!(
                kind:% = "va-contexts-lost";
                "hardware video: the driver lost its contexts, as at a reset of the GPU ({error}): \
                 each video goes on from its next key frame"
            );
        }
    }
}

#[cfg(test)]
pub(super) mod tests;
