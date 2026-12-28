//! VA buffers: a decoder's parameters and data for one picture, copied
//! into libva and destroyed when dropped, and the renders of a picture.
//!
//! **A decoder's first picture waits.** radeonsi begins a decode
//! context's session at the context's first `vaEndPicture`: it writes a
//! session-create command's message into the first of the context's four
//! embedded buffers and submits it, and then maps the same buffer, for
//! write, to write the picture's own message, which waits on the CPU, with
//! the display's lock held, until the command is done (**read** in Mesa 26.2.4,
//! `src/gallium/drivers/radeonsi/mm/si_video_dec.c`, `si_dec_init_decoder`
//! and `decode_cmd_build`; docs/video/bugs.md, U24). After an unmap of the
//! process's GPU VM, a decoder let go among them, the command waits for
//! every job the VM had in flight at the unmap (U23), so the first
//! `vaEndPicture` waits as long. **Measured** on the RX 7900 XTX and the
//! Radeon 780M (Linux 7.2.9, Mesa 26.2.4, 2026-10-26), a new H.264 decoder's
//! first decode just after another decoder was let go, beside an 8192x8192
//! JPEG decode on the GPU: the first `vaEndPicture` took 43.5 and 127.6 ms,
//! in `drmSyncobjWait`, and returned once the command, which the scheduler
//! had held behind the unmap's page-table update and that update behind
//! the JPEG decode, was done, 0.04 ms after it on the RX 7900 XTX
//! (docs/video/bugs.md, B92). With no unmap before it, the call waits for
//! the create command alone: on a Radeon 780M (Hawk Point, Mesa 26.2.6,
//! 2026-11-14), a new decoder's first `vaEndPicture` took 1.0 to 3.0 ms,
//! and a later picture's 0.1 to 0.4 ms, while its config, surfaces and
//! context took 0.04 ms at most together, radeonsi making a surface's
//! memory and the decoder at their first use. So a decoder's first
//! `vaEndPicture` is a call that may wait for the GPU, made on the display's call thread by the
//! frame's deadline ([`render_decode`], `super::calls`), and the decoder's
//! later ones on the caller's thread, as every other submission is.
//!
//! **An encoder's quality level is rendered alone, first**
//! ([`render_encode`]), so that the driver's answer to it is its own. iHD
//! 26.3.5's HEVC encoder on its Gen12 path keeps the level it is sent as
//! the context's target usage, then refuses any but 1, 4 and 7
//! (`VA_STATUS_ERROR_INVALID_PARAMETER`, answered as
//! `VA_STATUS_ERROR_INVALID_BUFFER`); its render loop then goes on with the
//! render's other buffers, and a packed header's after it answers over the
//! refusal, so the render that carries the level with the picture's other
//! buffers answers success, and the picture's end codes at the refused
//! level (**read** in its source, `media_ddi_encode_hevc.cpp`,
//! `ParseMiscParams` and `RenderPicture`; docs/video/bugs.md). Rendered
//! alone, a refused level is a failed render, and the next choice, the
//! nearest level the caller lists, is rendered in its place, before the
//! picture's other buffers. VA-API's text takes this form: the
//! Begin/Render/End sequence sends a picture's buffers in as many renders
//! as the caller makes, and va.h's own example of a misc parameter renders
//! it alone (`vaRenderPicture(dpy, context, &buf_id, 1)`, libva 2.24.1).

use super::caps::Context;
use super::display::{Display, Error, Turn, check};
use super::ffi;

/// A VA buffer, destroyed on drop.
pub(crate) struct Buffer<'a> {
    display: &'a Display,
    pub(crate) id: ffi::VABufferID,
}

impl<'a> Buffer<'a> {
    /// A buffer holding one `T`, which libva copies.
    pub(crate) fn with_value<T: Copy>(
        display: &'a Display,
        context: ffi::VAContextID,
        type_: ffi::VABufferType,
        value: &T,
    ) -> Result<Self, Error> {
        Self::with_values(display, context, type_, core::slice::from_ref(value))
    }

    /// A buffer holding `values`, one element each, which libva copies:
    /// the form of a parameter buffer whose elements each describe a part
    /// of the data buffer that follows it, as AV1's tiles are.
    pub(crate) fn with_values<T: Copy>(
        display: &'a Display,
        context: ffi::VAContextID,
        type_: ffi::VABufferType,
        values: &[T],
    ) -> Result<Self, Error> {
        let size = u32::try_from(size_of::<T>()).unwrap_or(0);
        let count = u32::try_from(values.len())
            .map_err(|_| Error::Unsupported("over 4 Gi buffer elements".into()))?;
        Self::create(display, context, type_, size, count, values.as_ptr().cast())
    }

    /// A buffer holding `bytes`, which libva copies.
    pub(crate) fn with_bytes(
        display: &'a Display,
        context: ffi::VAContextID,
        type_: ffi::VABufferType,
        bytes: &[u8],
    ) -> Result<Self, Error> {
        let size = u32::try_from(bytes.len())
            .map_err(|_| Error::Unsupported("a slice over 4 GiB".into()))?;
        Self::create(display, context, type_, size, 1, bytes.as_ptr().cast())
    }

    fn create(
        display: &'a Display,
        context: ffi::VAContextID,
        type_: ffi::VABufferType,
        size: u32,
        count: u32,
        data: *const core::ffi::c_void,
    ) -> Result<Self, Error> {
        let mut id = ffi::VA_INVALID_ID;
        check(
            "vaCreateBuffer",
            // SAFETY: `data` points at `count` elements of `size` readable
            // bytes. libva copies them and does not write through the pointer
            // (va.h, vaCreateBuffer: "results the data being copied to the data
            // store").
            display.call(|raw| unsafe {
                ffi::vaCreateBuffer(raw, context, type_, size, count, data.cast_mut(), &mut id)
            })?,
        )?;
        Ok(Self { display, id })
    }
}

impl Drop for Buffer<'_> {
    fn drop(&mut self) {
        let id = self.id;
        // SAFETY: made by vaCreateBuffer; "the user must call
        // vaDestroyBuffer()" (va.h). Destroyed once, here.
        self.display.release(move |raw| unsafe {
            ffi::vaDestroyBuffer(raw, id);
        });
    }
}

/// Renders one picture into `target`, for every kind of context: decode,
/// encode and video processing. `vaBeginPicture`, `vaRenderPicture` for
/// each group of buffers in turn, then `vaEndPicture`.
///
/// A picture begun is ended whatever its renders answered, so that the
/// context takes its next picture as a new one rather than as more of this
/// one; the answer is the first failure, and the groups after a failed
/// render are not rendered.
pub(crate) fn render_picture(
    display: &Display,
    context: &Context,
    target: ffi::VASurfaceID,
    groups: &[&[&Buffer<'_>]],
) -> Result<(), Error> {
    let mut calls = VaCalls {
        display,
        context,
        target,
        decoder: false,
        turn: None,
    };
    render_with(&mut calls, &[], groups).map(|_| ())
}

/// [`render_picture`] for an encoder's picture whose quality level is
/// rendered alone, first (module docs): each of `choices`, a quality
/// level's misc buffer, alone in turn until the driver takes one, then
/// `groups`. The index of the choice the driver took; `None` where
/// `choices` is empty or it took none, the picture rendered on.
pub(crate) fn render_encode(
    display: &Display,
    context: &Context,
    target: ffi::VASurfaceID,
    choices: &[&Buffer<'_>],
    groups: &[&[&Buffer<'_>]],
) -> Result<Option<usize>, Error> {
    let mut calls = VaCalls {
        display,
        context,
        target,
        decoder: false,
        turn: None,
    };
    render_with(&mut calls, choices, groups)
}

/// What a decoder's first `vaEndPicture` is, where it holds the display past
/// the frame's deadline ([`Error::Stalled`]).
pub(crate) const FIRST_PICTURE: &str = "a new decoder's first picture (vaEndPicture)";

/// [`render_picture`] for a decoder's picture on `context`: the context's
/// first `vaEndPicture` is made on the display's call thread by the frame's
/// deadline, as a call that may wait for the GPU (module docs), and the
/// later ones on this thread. Past the deadline the picture fails as
/// [`Error::Stalled`], the call left to return there.
pub(crate) fn render_decode(
    display: &Display,
    context: &Context,
    target: ffi::VASurfaceID,
    groups: &[&[&Buffer<'_>]],
) -> Result<(), Error> {
    let mut calls = VaCalls {
        display,
        context,
        target,
        decoder: true,
        turn: None,
    };
    render_with(&mut calls, &[], groups).map(|_| ())
}

/// The calls a picture's renders are made through: the display's
/// ([`VaCalls`]), or a test's model of a driver's.
pub(crate) trait PictureCalls<B: ?Sized> {
    /// `vaBeginPicture`.
    fn begin(&mut self) -> Result<(), Error>;
    /// `vaRenderPicture` of `group`.
    fn render(&mut self, group: &[&B]) -> Result<(), Error>;
    /// `vaEndPicture`.
    fn end(&mut self) -> Result<(), Error>;
}

/// A picture's renders through `calls`: begun, each of `choices` alone in
/// turn until one is taken, each of `groups` in turn until one fails, and
/// ended whatever they answered ([`render_picture`], [`render_encode`]).
fn render_with<B: ?Sized>(
    calls: &mut impl PictureCalls<B>,
    choices: &[&B],
    groups: &[&[&B]],
) -> Result<Option<usize>, Error> {
    calls.begin()?;
    let taken = (choices.iter()).position(|&choice| calls.render(&[choice]).is_ok());
    let rendered = groups.iter().try_for_each(|group| calls.render(group));
    let ended = calls.end();
    rendered.and(ended).map(|()| taken)
}

/// A picture's calls on the display: a decoder's first `vaEndPicture` on
/// the display's call thread ([`render_decode`]).
struct VaCalls<'a> {
    display: &'a Display,
    context: &'a Context,
    target: ffi::VASurfaceID,
    /// Whether the picture is a decoder's.
    decoder: bool,
    /// The process's turn at its GPU's driver, from the begin to the end of a context's first
    /// picture, within which Mesa's driver on Windows makes the context's decoder or encoder.
    turn: Option<Turn>,
}

impl VaCalls<'_> {
    /// `result` of one of the picture's calls, by which the display learns that the driver lost
    /// its contexts (`super::losses`).
    fn noted(&self, result: Result<(), Error>) -> Result<(), Error> {
        self.display.noted(self.context.era, result)
    }
}

impl PictureCalls<Buffer<'_>> for VaCalls<'_> {
    fn begin(&mut self) -> Result<(), Error> {
        if !self.context.is_ended() {
            self.turn = self.display.turn(FIRST_PICTURE).ok();
        }
        let (display, context, target) = (self.display, self.context.id, self.target);
        #[cfg(test)]
        if let Some(status) = super::losses::tests::refused_begin() {
            return self.noted(check("vaBeginPicture", status));
        }
        let begun = check(
            "vaBeginPicture",
            // SAFETY: the context and the surface are this display's, alive for the
            // call: their owners outlive it.
            display.call(|raw| unsafe { ffi::vaBeginPicture(raw, context, target) })?,
        );
        self.noted(begun)
    }

    fn render(&mut self, group: &[&Buffer<'_>]) -> Result<(), Error> {
        let context = self.context.id;
        let mut ids: Vec<ffi::VABufferID> = group.iter().map(|b| b.id).collect();
        let count = i32::try_from(ids.len())
            .map_err(|_| Error::Unsupported("over 2 Gi buffers in a render".into()))?;
        let rendered = check(
            "vaRenderPicture",
            // SAFETY: `ids` holds `count` IDs of this display's live buffers,
            // borrowed until the picture's renders return, so past `vaEndPicture`.
            // Any pointer a buffer holds (a pipeline's rectangles) points at
            // the caller's values, which outlive the call.
            self.display.call(|raw| unsafe {
                ffi::vaRenderPicture(raw, context, ids.as_mut_ptr(), count)
            })?,
        );
        self.noted(rendered)
    }

    fn end(&mut self) -> Result<(), Error> {
        let context = self.context.id;
        let turn = self.turn.take();
        let ended = if self.context.first_end() && self.decoder {
            self.display.wait_call(
                FIRST_PICTURE,
                move |raw| {
                    let _turn = turn;
                    // SAFETY: a picture begun on this context, ended once.
                    // The context and the buffers outlive the call wherever it
                    // returns: their destroys are made behind it.
                    unsafe { ffi::vaEndPicture(raw, context) }
                },
                |_, _| {},
            )
        } else {
            // SAFETY: a picture begun on this context, ended once.
            self.display
                .call(|raw| unsafe { ffi::vaEndPicture(raw, context) })
        }
        .and_then(|status| check("vaEndPicture", status));
        self.noted(ended)
    }
}

#[cfg(test)]
mod tests;
