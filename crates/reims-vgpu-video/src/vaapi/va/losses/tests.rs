//! What a driver loses at a reset of its GPU, without one: its answer stands in for the reset.

use std::cell::Cell;

use super::super::ffi;
use super::super::h264::H264Decoder;
use super::super::teardown::{Stream, display, encoder, input, noise};
use super::{Era, Losses};
use crate::vaapi::va::Error;

thread_local! {
    /// Whether the next `vaBeginPicture` of this thread is answered
    /// `VA_STATUS_ERROR_INVALID_CONTEXT` in the driver's place.
    static LOSE: Cell<bool> = const { Cell::new(false) };
}

/// The driver's answer to the `vaBeginPicture` about to be made, where a test gives it one.
pub(in super::super) fn refused_begin() -> Option<ffi::VAStatus> {
    (LOSE.take()).then_some(ffi::VA_STATUS_ERROR_INVALID_CONTEXT)
}

/// Has the next `vaBeginPicture` of this thread answered that its context is lost.
pub(in super::super) fn lose_at_the_next_picture() {
    LOSE.set(true);
}

/// A call's answer `status`.
fn answered(status: ffi::VAStatus) -> Result<(), Error> {
    Err(Error::Va {
        call: "vaEndPicture",
        status,
        message: String::new(),
    })
}

const LOST: ffi::VAStatus = ffi::VA_STATUS_ERROR_INVALID_CONTEXT;

/// The answer that a context is lost loses everything made on the display before it, once
/// however many of the lost contexts give it, and nothing made since; the next reset loses that.
#[test]
fn a_reset_loses_what_was_made_before_it_and_nothing_made_since() {
    let losses = Losses::default();
    let (first, second) = (losses.era(), losses.era());
    assert!(!losses.is_past(first), "nothing is lost yet");
    losses.note(first, &answered(LOST));
    assert!(losses.is_past(first), "the session that met the reset");
    assert!(losses.is_past(second), "another session of the display");
    let anew = losses.era();
    losses.note(second, &answered(LOST));
    assert!(!losses.is_past(anew), "the other session's answer, late");
    losses.note(anew, &answered(LOST));
    assert!(losses.is_past(anew), "a second reset");
}

/// No other answer loses anything: not a success, not another failure of the driver's, and not
/// work the GPU is late with.
#[test]
fn no_other_answer_loses_a_session() {
    let losses = Losses::default();
    let era: Era = losses.era();
    losses.note(era, &Ok(()));
    losses.note(era, &answered(ffi::VA_STATUS_ERROR_TIMEDOUT));
    losses.note(era, &answered(ffi::VA_STATUS_ERROR_UNIMPLEMENTED));
    losses.note::<()>(era, &Err(Error::Stalled("a decode in time".into())));
    assert!(!losses.is_past(era));
}

/// The picture whose `vaBeginPicture` the driver answers with a lost context, of a stream whose
/// IDR picture is its first.
const LOST_AT: usize = 3;

/// A session whose context the driver lost fails its pictures until the stream's next IDR
/// picture, which is decoded on another context, with every picture after it. So does another
/// session of the display, which met no answer itself.
#[test]
#[ignore = "needs a VA-API driver that decodes H.264, on its GPU: run on a VA-API host"]
fn a_video_goes_on_from_its_next_key_frame_after_its_context_is_lost() {
    let display = display();
    let Some(stream) = Stream::new(&display) else {
        return;
    };
    let count = stream.samples.len();
    assert!(count > LOST_AT + 1, "a stream of {count} pictures");
    let (mut met, mut other) = (stream.decoder(&display), stream.decoder(&display));
    let shown = |decoder: &mut H264Decoder, sample: &[u8]| {
        let frames = decoder.decode(sample, 0)?;
        frames.iter().try_for_each(|f| f.read_back().map(drop))?;
        Ok::<usize, Error>(frames.len())
    };
    let mut before = Vec::new();
    for sample in &stream.samples[..LOST_AT] {
        before.extend(met.decode(sample, 0).expect("a decode"));
        assert_eq!(shown(&mut other, sample).expect("a decode"), 1);
    }
    lose_at_the_next_picture();
    for (at, sample) in stream.samples.iter().enumerate().skip(LOST_AT) {
        assert!(shown(&mut met, sample).is_err(), "picture {at}, lost");
        assert!(shown(&mut other, sample).is_err(), "the other's, {at}");
    }
    let unread = before.last().expect("a frame").read_back().map(drop);
    assert!(matches!(unread, Err(Error::Lost)), "{unread:?}");
    for (at, sample) in stream.samples.iter().enumerate() {
        for decoder in [&mut met, &mut other] {
            let came = shown(decoder, sample);
            assert_eq!(came.expect("a decode"), 1, "picture {at} of the next");
        }
    }
}

/// An encoder whose context the driver lost gives no sample of the frame that meets it, and codes
/// the next one as an IDR picture on another context, with every frame after it.
#[test]
#[ignore = "needs a VA-API driver that encodes H.264, on its GPU: run on a VA-API host"]
fn an_encoder_goes_on_at_its_next_frame_after_its_context_is_lost() {
    let display = display();
    let Some(mut encoder) = encoder(&display) else {
        return;
    };
    let mut keys = Vec::new();
    for n in 0..6 {
        if n == 2 {
            lose_at_the_next_picture();
        }
        let coded = encoder.encode(&input(&noise(n), n)).expect("a frame taken");
        keys.extend(
            coded
                .into_iter()
                .map(|c| c.ok().map(|sample| sample.is_sync)),
        );
    }
    let (idr, p) = (Some(true), Some(false));
    assert_eq!(
        keys,
        [idr, p, None, idr, p, p],
        "each frame's sample, a key or not"
    );
}
