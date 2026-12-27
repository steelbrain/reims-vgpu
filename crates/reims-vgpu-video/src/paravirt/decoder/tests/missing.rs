//! Sessions that start past their stream's random access point, as a guest's second session of a
//! stream may, on each codec's own start-at-P stream (`codec::{h264, hevc, vp9, av1}::tests`),
//! each decoded by the codec module's decoder on its tests' recording accelerator, driven as the
//! arms drive theirs: the parameter sets alone, then the access unit; a picture whose reference
//! is missing answered as the arms and the device answer it ([`Decoded::ReferenceMissing`]).
//! The guest is told `kVTVideoDecoderReferenceMissingErr`, flagged dropped, for each picture
//! before the random access point, and each picture from it on lands.

use super::av1::record_of;
use super::*;
use crate::codec::{av1, h264, hevc, vp9};

/// A decoder of a codec module's tests, as the arms drive one: the parameter sets, where there
/// are any, then the access unit; what the device answers the session.
type Decode = Box<dyn FnMut(&[u8], &[u8]) -> Result<Decoded, OsStatus> + Send>;

/// A backend whose decoders are `0`'s.
struct CodecArm(fn() -> Decode);

impl Backend for CodecArm {
    fn open(&self, _config: &DecoderConfig) -> Result<Box<dyn BackendDecoder>, OsStatus> {
        Ok(Box::new(CodecDecoder((self.0)())))
    }
}

struct CodecDecoder(Decode);

impl BackendDecoder for CodecDecoder {
    fn decode(
        &mut self,
        parameter_sets: &[u8],
        access_unit: &[u8],
        _output: &dyn LentSurface,
    ) -> Result<Decoded, DecodeError> {
        (self.0)(parameter_sets, access_unit).map_err(DecodeError::Taken)
    }

    fn forget_pictures(&mut self) {}
}

/// The arm of `decode`, a codec module's decoder that answers how many pictures each decode put
/// out: the parameter sets put out none; an access unit's one picture lands, none is skipped;
/// an error `answer` names is its answer, any other the stream's bad data.
fn arm<E: 'static>(
    mut decode: impl FnMut(&[u8]) -> Result<usize, E> + Send + 'static,
    answer: fn(&E) -> Option<Decoded>,
) -> Decode {
    Box::new(move |parameter_sets, access_unit| {
        let mut answered = |bytes: &[u8]| match decode(bytes) {
            Ok(0) => Ok(Decoded::Skipped),
            Ok(1) => Ok(Decoded::Landed(LandedBy::Hardware)),
            Ok(_) => Err(status::VIDEO_DECODER_MALFUNCTION),
            Err(error) => answer(&error).ok_or(status::VIDEO_DECODER_BAD_DATA),
        };
        if !parameter_sets.is_empty() && !matches!(answered(parameter_sets)?, Decoded::Skipped) {
            return Err(status::VIDEO_DECODER_MALFUNCTION);
        }
        answered(access_unit)
    })
}

/// The frames before the random access point in each stream here.
const PAST: usize = 2;

/// Plays `samples` on a session of `codec` started on `record`, its decoders `make`'s, the first
/// [`PAST`] of them predicting from pictures the session never had. Each of those is emitted
/// `kVTVideoDecoderReferenceMissingErr`, flagged dropped, with no buffer, and its buffer named
/// unused; each after lands; every `dfrm` is answered noErr; and the end line counts the dropped
/// with their status, and no failure.
fn dropped_until_the_random_access_point(
    codec: Codec,
    record: &[u8],
    samples: &[Vec<u8>],
    make: fn() -> Decode,
) {
    let guest = Guest::built(
        codec,
        Ok(Decoded::Landed(LandedBy::Hardware)),
        None,
        move |_| Arc::new(CodecArm(make)) as Arc<dyn Backend>,
        None,
        None,
    );
    guest.start(record);
    guest.next_of(b"Dpba");
    let (_, reply) = guest.next_of(b"dsta");
    assert_eq!(status_of(&reply), Some(0), "{codec:?}: the session starts");
    let shared = guest.host.session_shared(guest.uuid).expect("the session");
    let buffer = GuestUuid([0xb7; 16]);
    let mut told = Vec::new();
    for (frame, sample) in samples.iter().enumerate() {
        guest.frame(frame as i64, 0, &one_sample(sample, None, false));
        let (dbuf, _) = guest.next_of(b"Dbuf");
        guest.answer(&dbuf, 0, Some((buffer, 7)));
        let (demt, emitted) = guest.next_of(b"Demt");
        let lent = Message::parse(&emitted).unwrap();
        let lent = lent.uuid(names::PIXEL_BUFFER_UUID).unwrap();
        told.push((status_of(&emitted), info_of(&emitted), lent));
        guest.answer(&demt, 0, None);
        if frame < PAST {
            guest.next_of(b"Dfub");
        }
        let released = guest.next();
        assert_eq!(released, surface_release(&[7]), "{codec:?} frame {frame}");
        let (_, reply) = guest.next_of(b"dfrm");
        assert_eq!(status_of(&reply), Some(0), "{codec:?} frame {frame}");
    }
    let missing = (
        Some(status::VIDEO_DECODER_REFERENCE_MISSING),
        Some(INFO_FRAME_DROPPED),
        None,
    );
    let mut want = vec![missing; PAST];
    want.resize(samples.len(), (Some(0), Some(0), Some(buffer)));
    assert_eq!(told, want, "{codec:?}: what the guest was told");
    guest.host.end_sessions();
    assert_eq!(guest.host.sessions_left(Duration::from_secs(5)), 0);
    let line = shared.end_line().expect("its end line");
    let landed = samples.len() - PAST;
    let says = format!(
        "ended after {} frames: landed {landed} ({landed} by the hardware); {PAST} dropped with \
         no picture decoded ({PAST} with a status: -17694 x{PAST}); 0 failed; ",
        samples.len()
    );
    assert!(line.contains(&says), "{codec:?}: {line}");
}

#[test]
fn an_h264_session_started_at_a_p_picture_drops_each_picture_until_the_idr_picture() {
    let (record, samples) = h264::tests::session_started_at_a_p_picture();
    let make = || {
        arm(h264::tests::session_decoder(), |error| {
            (*error == h264::Error::MissingReference).then_some(Decoded::ReferenceMissing)
        })
    };
    dropped_until_the_random_access_point(Codec::H264, &record, &samples, make);
}

#[test]
fn an_hevc_session_started_at_a_p_picture_drops_each_picture_until_the_irap_picture() {
    let (record, samples) = hevc::tests::session_started_at_a_p_picture();
    let make = || {
        arm(hevc::tests::session_decoder(), |error| match error {
            hevc::Error::MissingReference | hevc::Error::Unrecovered => {
                Some(Decoded::ReferenceMissing)
            }
            hevc::Error::SkippedLeadingPicture => Some(Decoded::Skipped),
            _ => None,
        })
    };
    dropped_until_the_random_access_point(Codec::Hevc, &record, &samples, make);
}

#[test]
fn a_vp9_session_started_past_its_key_frame_drops_each_frame_until_it() {
    let samples = vp9::tests::session_started_past_its_key_frame();
    let make = || {
        arm(vp9::tests::session_decoder(), |error| {
            matches!(error, vp9::Error::MissingReference).then_some(Decoded::ReferenceMissing)
        })
    };
    dropped_until_the_random_access_point(Codec::Vp9, &vpcc(0, 8, 1, false), &samples, make);
}

#[test]
fn an_av1_session_started_past_its_key_frame_drops_each_frame_until_it() {
    let stream = av1::tests::samples(av1::tests::stream("svt-main8").ivf);
    let samples: Vec<Vec<u8>> = [1, 2, 0, 1].map(|n| stream[n].to_vec()).into();
    let make = || {
        arm(av1::tests::session_decoder(), |error| {
            (*error == av1::Error::MissingReference).then_some(Decoded::ReferenceMissing)
        })
    };
    dropped_until_the_random_access_point(Codec::Av1, &record_of("svt-main8"), &samples, make);
}
