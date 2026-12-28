//! What the four codecs' decoders share on VA-API: the session an active
//! parameter set's pictures are decoded in ([`Session`]), and the methods of
//! the two decoders whose frames may wait for display order
//! ([`reordering_decoder`]).

use super::caps::{Context, Entrypoint, Profile};
use super::display::{Display, Error};
use super::ffi;
use super::surface::{Surface, SurfaceFormat, SurfacePool, end_context};
use super::target::TargetFor;
use crate::codec::PictureRole;

/// The frames a decoder's caller is to hold at once, beyond those the decoder
/// holds itself. The decoder's pool makes a surface for a picture as it needs
/// one, whether the DPB, the caller or the picture being decoded holds it, up
/// to a bound past which a decode finds no free surface
/// (`Error::OutOfSurfaces`, `super::surface`'s `MAX_SURFACES`), which these, 16 references and
/// the picture being decoded stay under.
///
/// 96 pictures: 1.6 s of a stream of 60 a second. A caller that copies them on the GPU may hold as
/// many while another program keeps the GPU busy, the decodes going on meanwhile; a guest's player
/// whose decodes are then held up for half a second more decodes fewer pictures (docs/lessons.md,
/// "A decode that waits for the GPU"). At 2, one such piece of work of 50 ms held up every decode
/// behind it. It bounds a stream of small pictures: of large ones the caller holds fewer, by their
/// bytes. With the rest of a pool it stays under the surfaces iHD tells apart in one decoder
/// (`super::surface`'s `MAX_SURFACES`).
pub const SPARE_FRAMES: usize = 96;

/// What one parameter set's (or, for VP9, one format's) pictures are decoded
/// with.
pub(super) struct Session {
    pub(super) profile: Profile,
    /// The surfaces' format, and the size the context and its surfaces were
    /// made at.
    pub(super) format: SurfaceFormat,
    pub(super) size: (u32, u32),
    /// Destroyed first, before the surfaces it renders into: it holds its
    /// config.
    context: Option<Context>,
    pub(super) pool: SurfacePool,
}

impl Drop for Session {
    fn drop(&mut self) {
        // The context goes first. The pool may outlive it: frames the
        // caller holds, and VP9's slots, keep their surfaces.
        end_context(self.context.take(), &self.pool);
    }
}

impl Session {
    /// A context and pool of [`Context::new_decoder`]'s.
    pub(super) fn new(
        display: &Display,
        profile: Profile,
        (format, bits): (SurfaceFormat, u8),
        size: (u32, u32),
        references: u32,
    ) -> Result<Self, Error> {
        let (context, pool) =
            Context::new_decoder(display, profile, (format, bits), size, references)?;
        Ok(Self {
            profile,
            format,
            size,
            context: Some(context),
            pool,
        })
    }

    pub(super) fn context(&self) -> Result<&Context, Error> {
        self.context
            .as_ref()
            .ok_or_else(|| Error::Unsupported("decoding without a context".into()))
    }

    /// The target `target_for` gives, where it is given and gives one of the
    /// pool's shape for a picture of `role`, else a surface of the pool.
    pub(super) fn picture(
        &self,
        target_for: Option<TargetFor>,
        role: PictureRole,
    ) -> Result<Surface, Error> {
        let lent = target_for
            .zip(self.pool.shape())
            .and_then(|(target_for, shape)| target_for(shape, role))
            .and_then(|target| self.pool.lend_target(target));
        match lent {
            Some(surface) => Ok(surface),
            None => self.pool.get(),
        }
    }
}

/// Lets go of `session` where its pool stalled and the GPU was since found
/// done with it, or where the driver lost it (`super::losses`), and whether
/// it did: an accelerator's `renew`.
pub(super) fn renew(session: &mut Option<Session>) -> bool {
    (session.take_if(|s| s.pool.late_work_done() || s.pool.is_lost())).is_some()
}

/// The largest picture a driver's decoder of a profile takes, on each side it
/// names one for.
pub(super) struct Largest {
    pub(super) width: Option<u32>,
    pub(super) height: Option<u32>,
}

impl Largest {
    /// Of the driver's decoder of `profile`, called `name` in a refusal, where
    /// it has one that writes `format`'s render targets.
    pub(super) fn of(
        display: &Display,
        profile: Profile,
        name: &str,
        format: SurfaceFormat,
    ) -> Result<Self, Error> {
        if !display.supports(profile, Entrypoint::VLD) {
            return Err(Error::Unsupported(format!(
                "{name}: the driver has no decoder"
            )));
        }
        let limits = display.config_attributes(
            profile,
            Entrypoint::VLD,
            &[
                ffi::VAConfigAttribRTFormat,
                ffi::VAConfigAttribMaxPictureWidth,
                ffi::VAConfigAttribMaxPictureHeight,
            ],
        )?;
        if limits[0].is_some_and(|f| f & format.rt_format() == 0) {
            return Err(Error::Unsupported(format!(
                "{name}: no {} render targets",
                format.name()
            )));
        }
        Ok(Self {
            width: limits[1],
            height: limits[2],
        })
    }

    /// Whether it takes a picture of `width` by `height` of a stream called
    /// `name` in the refusal.
    pub(super) fn takes(&self, name: &str, (width, height): (u32, u32)) -> Result<(), Error> {
        if self.width.is_some_and(|max| width > max) || self.height.is_some_and(|max| height > max)
        {
            return Err(Error::Unsupported(format!(
                "{name} at {width}x{height}: the driver's maximum is {}x{}",
                self.width.unwrap_or(0),
                self.height.unwrap_or(0)
            )));
        }
        Ok(())
    }
}

/// The methods H.264's and HEVC's decoders share: `$decoder`'s, whose `inner`
/// is `crate::codec::$codec`'s `Decoder` over an accelerator that holds its
/// `session` and the decode's `target_for`.
macro_rules! reordering_decoder {
    ($decoder:ident, $codec:ident) => {
        impl $decoder {
            /// Chooses decode order (the default) or display order.
            pub fn set_output_order(&mut self, order: $crate::codec::$codec::OutputOrder) {
                self.inner.set_output_order(order);
            }

            /// Decodes one access unit, tagged `id`, and returns the frames that come out (see
            /// the codec's `Decoder::decode`). The decode may still be running on the GPU: a
            /// frame's readback waits for it.
            pub fn decode(
                &mut self,
                sample: &[u8],
                id: u64,
            ) -> Result<Vec<$crate::vaapi::va::Frame>, $crate::vaapi::va::Error> {
                self.decode_into(sample, id, None)
            }

            /// [`Self::decode`], the access unit's picture decoded into the target `target_for`
            /// gives where it gives one of the picture's shape (`super::target`): that picture's
            /// frame is then in the target (`Frame::is_in_target`). A frame of another access
            /// unit, or one whose target was not given or not taken, is in a surface of the
            /// decoder's own.
            pub fn decode_into(
                &mut self,
                sample: &[u8],
                id: u64,
                target_for: Option<$crate::vaapi::va::TargetFor>,
            ) -> Result<Vec<$crate::vaapi::va::Frame>, $crate::vaapi::va::Error> {
                // One deadline for the call's driver calls and its frames' read backs
                // (`super::wait`).
                let deadline = $crate::vaapi::va::wait::Deadline::default();
                self.inner.accelerator_mut().target_for = target_for;
                let outputs =
                    $crate::vaapi::va::wait::by(&deadline, || self.inner.decode(sample, id));
                // A target not asked for (an access unit of no picture) is let go of here.
                self.inner.accelerator_mut().target_for = None;
                Ok(Self::frames(outputs?, &deadline))
            }

            /// The picture the last access unit started, whether it decoded or not (see the
            /// codec's `Decoder::last_picture`).
            pub fn last_picture(&self) -> Option<$crate::codec::PictureStart> {
                self.inner.last_picture()
            }

            /// Emits the frames still waiting for display order. References are kept, so
            /// decoding can go on.
            pub fn flush(
                &mut self,
            ) -> Result<Vec<$crate::vaapi::va::Frame>, $crate::vaapi::va::Error> {
                let deadline = $crate::vaapi::va::wait::Deadline::default();
                let outputs = $crate::vaapi::va::wait::by(&deadline, || self.inner.flush());
                Ok(Self::frames(outputs, &deadline))
            }

            /// The VA profile the decoder runs, once it has started a picture.
            pub fn profile(&self) -> Option<$crate::vaapi::va::Profile> {
                self.inner.accelerator().session.as_ref().map(|s| s.profile)
            }

            /// How many surfaces of its own the decoder's session made, once it has started a
            /// picture.
            #[cfg(test)]
            pub(super) fn surfaces_made(&self) -> Option<usize> {
                let session = self.inner.accelerator().session.as_ref()?;
                Some(session.pool.made())
            }

            /// The frames VA-API decoded for `outputs` of the decoder.
            fn frames(
                outputs: Vec<$crate::codec::$codec::Output<$crate::vaapi::va::surface::Surface>>,
                deadline: &$crate::vaapi::va::wait::Deadline,
            ) -> Vec<$crate::vaapi::va::Frame> {
                (outputs.into_iter())
                    .map(|output| {
                        let (x, y, width, height) = output.crop;
                        $crate::vaapi::va::Frame {
                            surface: output.picture,
                            id: output.id,
                            poc: output.poc,
                            idr: output.idr,
                            reference: output.reference,
                            rect: $crate::vaapi::va::surface::Rect {
                                x,
                                y,
                                width,
                                height,
                            },
                            coded_size: output.coded_size,
                            full_range: output.full_range,
                            deadline: deadline.clone(),
                        }
                    })
                    .collect()
            }
        }
    };
}
pub(super) use reordering_decoder;
