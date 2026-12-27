//! Frames that fail before their data reaches the decoder, in a session of each codec, on a
//! decoder in software whose pictures say all they were decoded from ([`Chain`]): each picture
//! after such a frame is the one an undisturbed session lands, bit for bit, or the frame is
//! dropped as one whose reference is missing, until the stream starts over. None is ever decoded
//! from a stream with a hole.
//!
//! Named mistake (a macOS 26 guest, 12-27): an AV1 frame whose buffer the guest had not lent within
//! the wait, as after a pause of the VM, failed with its data dropped, and the next frame was
//! decoded with the probabilities and the reference pictures of the one before both.

use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};

use super::av1::record_of;
use super::*;
use crate::codec::{av1, hevc, vp9};

/// What a surface holds: the last picture landed in it.
type Pictures = Arc<Mutex<HashMap<u64, u64>>>;

/// An access unit a [`Chain`] fails, and how.
type Failing = (Vec<u8>, DecodeError);

/// A backend of [`Chain`]s.
#[derive(Clone, Default)]
struct Chains {
    pictures: Pictures,
    /// The surfaces that take no picture.
    unwritable: Arc<Mutex<Vec<u64>>>,
    /// The access units they fail, and how.
    fails: Arc<Mutex<Vec<Failing>>>,
    /// How many times one was told to let go of its pictures.
    forgot: Arc<AtomicUsize>,
}

/// A decoder whose picture is a digest of its access unit and of the picture before it, so that one
/// decoded past a hole is another; only a stream's start needs no picture before it.
struct Chain {
    codec: Codec,
    before: Option<u64>,
    of: Chains,
}

impl Backend for Chains {
    fn open(&self, config: &DecoderConfig) -> Result<Box<dyn BackendDecoder>, OsStatus> {
        Ok(Box::new(Chain {
            codec: config.codec,
            before: None,
            of: self.clone(),
        }))
    }
}

impl BackendDecoder for Chain {
    fn decode(
        &mut self,
        _parameter_sets: &[u8],
        access_unit: &[u8],
        output: &dyn LentSurface,
    ) -> Result<Decoded, DecodeError> {
        if self.of.unwritable.lock().contains(&output.id()) {
            return Err(DecodeError::Untaken(status::PARAMETER));
        }
        let fails = self.of.fails.lock();
        if let Some((_, error)) = fails.iter().find(|(unit, _)| unit == access_unit) {
            return Err(*error);
        }
        let mut digest = DefaultHasher::new();
        if !KeptStream::new(kept_codec(self.codec), 0).starts_alone(access_unit) {
            let Some(before) = self.before else {
                return Ok(Decoded::ReferenceMissing);
            };
            before.hash(&mut digest);
        }
        access_unit.hash(&mut digest);
        let picture = digest.finish();
        self.before = Some(picture);
        self.of.pictures.lock().insert(output.id(), picture);
        Ok(Decoded::Landed(LandedBy::Hardware))
    }

    fn forget_pictures(&mut self) {
        self.of.forgot.fetch_add(1, Ordering::SeqCst);
        self.before = None;
    }
}

/// What a test does to a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fault {
    /// The guest refuses its buffer.
    Refused,
    /// The host can't write the buffer the guest lends.
    Unwritable,
    /// Its message holds no sample the host can read, and gets no reply.
    Unread,
    /// The decoder fails it, and its next decodes take that into account.
    Fails,
    /// The decoder's device fails it.
    DeviceFails,
}

/// The status a guest refuses a buffer with here (`kCVReturnAllocationFailed`).
const NO_BUFFER_LEFT: OsStatus = -6662;

/// What stands here for a frame the guest was told nothing of.
const UNTOLD: OsStatus = 1;

/// What a guest was told of a frame: the picture it landed, or the status it did not with.
type Told = Result<u64, OsStatus>;

/// A codec's stream: its configuration record, and its samples, the first of which starts it.
struct Film {
    codec: Codec,
    record: Vec<u8>,
    samples: Vec<Vec<u8>>,
}

/// A stream of `codec` of nine frames, the seventh starting it over.
fn film(codec: Codec) -> Film {
    let units = |start: &[u8], other: &[u8]| {
        let unit = |n: u8| {
            let header = if n % 6 == 0 { start } else { other };
            let length = u32::try_from(header.len() + 2).expect("a short unit");
            [&length.to_be_bytes()[..], header, &[0x80, n]].concat()
        };
        (0..9).map(unit).collect::<Vec<_>>()
    };
    let film = |frames: Vec<&[u8]>| {
        let again = frames[..3].to_vec();
        (frames[..6].iter().chain(&again))
            .map(|sample| sample.to_vec())
            .collect::<Vec<_>>()
    };
    let (record, samples) = match codec {
        Codec::H264 => (avcc(&SPS, 4), units(&[0x65], &[0x41])),
        Codec::Hevc => (
            hevc::tests::session_started_at_a_p_picture().0,
            units(&[0x26, 0x01], &[0x02, 0x01]),
        ),
        Codec::Av1 => (
            record_of("svt-main8"),
            film(av1::tests::samples(av1::tests::stream("svt-main8").ivf)),
        ),
        Codec::Vp9 => (
            vpcc(0, 8, 1, false),
            film(vp9::tests::ivf_frames(vp9::tests::PROFILE_0_IVF)),
        ),
    };
    Film {
        codec,
        record,
        samples,
    }
}

const CODECS: [Codec; 4] = [Codec::H264, Codec::Hevc, Codec::Av1, Codec::Vp9];

/// A guest of `chains`, with no session yet, whose host keeps what a save writes.
fn unopened(codec: Codec, chains: &Chains) -> Guest {
    let guest = Guest::unopened(
        codec,
        Ok(Decoded::Skipped),
        None,
        |_| Arc::new(chains.clone()),
        None,
        None,
        StdRuntime::shared(),
    );
    guest.host.keep_for_save();
    guest
}

/// A session of `film` on `chains`, started.
fn started(film: &Film, chains: &Chains) -> Guest {
    let guest = unopened(film.codec, chains);
    guest.open();
    guest.start(&film.record);
    guest.next_of(b"Dpba");
    let (_, reply) = guest.next_of(b"dsta");
    assert_eq!(status_of(&reply), Some(0), "{:?}", film.codec);
    guest
}

/// Plays frame `frame` of `film` on `guest`, with `fault`, where given, done to it: what the guest
/// is told of it.
fn play(guest: &Guest, chains: &Chains, film: &Film, frame: usize, fault: Option<Fault>) -> Told {
    let sample = &film.samples[frame];
    let surface = frame as u64 + 1;
    let number = frame as i64;
    let unread = Some(Fault::Unread) == fault;
    let sent = match unread {
        true => vec![0; 7],
        false => one_sample(sample, None, false),
    };
    let unit = match film.codec {
        Codec::H264 | Codec::Hevc => [&START_CODE[..], &sample[4..]].concat(),
        Codec::Av1 | Codec::Vp9 => sample.clone(),
    };
    let malfunction = status::VIDEO_DECODER_MALFUNCTION;
    match fault {
        Some(Fault::Fails) => (chains.fails.lock()).push((unit, DecodeError::Taken(malfunction))),
        Some(Fault::DeviceFails) => {
            (chains.fails.lock()).push((unit, DecodeError::Lost(malfunction)));
        }
        _ => {}
    }
    if Some(Fault::Unwritable) == fault {
        chains.unwritable.lock().push(surface);
    }
    guest.frame(number, 0, &sent);
    if unread {
        return Err(UNTOLD);
    }
    let (dbuf, _) = guest.next_of(b"Dbuf");
    let buffer = GuestUuid([surface as u8; 16]);
    let lent = Some(Fault::Refused) != fault;
    match lent {
        true => guest.answer(&dbuf, 0, Some((buffer, surface))),
        false => guest.answer(&dbuf, NO_BUFFER_LEFT, None),
    }
    let (demt, emitted) = guest.next_of(b"Demt");
    let message = Message::parse(&emitted).unwrap();
    assert_eq!(message.s64(names::FRAME).unwrap(), Some(number), "in order");
    let status = status_of(&emitted).expect("a status");
    let uuid = message.uuid(names::PIXEL_BUFFER_UUID).unwrap();
    assert_eq!(uuid, (status == 0).then_some(buffer), "frame {frame}");
    let told = match status {
        0 => Ok(chains.pictures.lock()[&surface]),
        status => Err(status),
    };
    guest.answer(&demt, 0, None);
    if lent {
        if status != 0 {
            guest.next_of(b"Dfub");
        }
        assert_eq!(guest.next(), surface_release(&[surface]));
    }
    let (_, reply) = guest.next_of(b"dfrm");
    assert_eq!(status_of(&reply), Some(0));
    chains.fails.lock().clear();
    told
}

/// What a guest is told of each frame of `film`, with `faults` done to those they name.
fn told(film: &Film, faults: &[(usize, Fault)]) -> (Vec<Told>, Chains) {
    let chains = Chains::default();
    let guest = started(film, &chains);
    let of = |frame| {
        let fault = faults.iter().find(|(at, _)| *at == frame);
        play(&guest, &chains, film, frame, fault.map(|(_, fault)| *fault))
    };
    let told = (0..film.samples.len()).map(of).collect();
    (told, chains)
}

/// A frame with no buffer to land in fails, and every other lands the picture it would have landed
/// had none failed: one alone, some in a row, the stream's first, the last before the stream starts
/// over and the one that starts it over.
#[test]
fn a_frame_with_no_buffer_costs_no_other_frame_its_picture() {
    use Fault::{Refused, Unwritable};
    for codec in CODECS {
        let film = film(codec);
        let (whole, _) = told(&film, &[]);
        assert!(whole.iter().all(Result::is_ok), "{codec:?}: {whole:?}");
        for faults in [
            &[(2, Refused)][..],
            &[(2, Unwritable)],
            &[(1, Refused), (2, Unwritable), (3, Unwritable), (4, Refused)],
            &[(0, Refused)],
            &[(0, Unwritable)],
            &[(5, Refused)],
            &[(5, Refused), (6, Refused), (7, Unwritable)],
        ] {
            let (got, chains) = told(&film, faults);
            for (frame, (got, whole)) in got.iter().zip(&whole).enumerate() {
                let fault = faults.iter().find(|(at, _)| *at == frame);
                let want = match fault {
                    None => *whole,
                    Some((_, Unwritable)) => Err(status::PARAMETER),
                    Some(_) => Err(NO_BUFFER_LEFT),
                };
                assert_eq!(*got, want, "{codec:?}, {faults:?}: frame {frame}");
            }
            assert_eq!(chains.forgot.load(Ordering::SeqCst), 0);
        }
    }
}

/// A frame of AV1 or VP9 whose data can't be handed over, or that the device fails, ends the
/// stream until it starts over: each frame between is dropped as one whose reference is missing,
/// and each from then on lands its picture.
#[test]
fn a_frame_whose_data_is_gone_drops_each_one_until_the_stream_starts_over() {
    for codec in [Codec::Av1, Codec::Vp9] {
        let film = film(codec);
        let (whole, _) = told(&film, &[]);
        for (fault, says) in [
            (Fault::Unread, UNTOLD),
            (Fault::DeviceFails, status::VIDEO_DECODER_MALFUNCTION),
        ] {
            let (got, _) = told(&film, &[(2, fault)]);
            let mut want = whole.clone();
            want[2] = Err(says);
            want[3..6].fill(Err(status::VIDEO_DECODER_REFERENCE_MISSING));
            assert_eq!(got, want, "{codec:?}: {fault:?}");
        }
    }
}

/// H.264's and HEVC's pictures say which ones they predict from, so that their decoder, not the
/// session, answers for one that is gone, as a Mac's does: it keeps its pictures, and is handed
/// each next one. So does any codec's for a picture it did not decode itself.
#[test]
fn a_gone_picture_of_h264_or_hevc_is_its_decoder_s_to_answer_for() {
    for codec in [Codec::H264, Codec::Hevc] {
        for fault in [Fault::Unread, Fault::Fails, Fault::DeviceFails] {
            let (got, chains) = told(&film(codec), &[(2, fault)]);
            assert!(got[3..].iter().all(Result::is_ok), "{codec:?}: {got:?}");
            assert_eq!(chains.forgot.load(Ordering::SeqCst), 0, "{codec:?}");
        }
    }
    for codec in [Codec::Av1, Codec::Vp9] {
        let (_, chains) = told(&film(codec), &[(2, Fault::Fails)]);
        assert_eq!(chains.forgot.load(Ordering::SeqCst), 0, "{codec:?}");
    }
}

/// More frames left out in a row than are kept for the decoder end an AV1 or VP9 stream as one
/// whose data is gone does.
#[test]
fn more_left_out_than_is_kept_drops_each_one_until_the_stream_starts_over() {
    let mut film = film(Codec::Av1);
    // Padding OBUs past the temporal unit's own.
    let long = 3 << 20;
    for sample in &mut film.samples[1..5] {
        sample.extend(padding(long));
    }
    let (whole, _) = told(&film, &[]);
    let left_out: Vec<_> = (1..4).map(|frame| (frame, Fault::Refused)).collect();
    let (got, chains) = told(&film, &left_out);
    let mut want = whole;
    want[1..4].fill(Err(NO_BUFFER_LEFT));
    want[4..6].fill(Err(status::VIDEO_DECODER_REFERENCE_MISSING));
    assert_eq!(got, want);
    assert_eq!(chains.forgot.load(Ordering::SeqCst), 1);
}

/// A padding OBU with `length` bytes of payload.
fn padding(length: usize) -> Vec<u8> {
    let mut obu = vec![15 << 3 | 2];
    let mut rest = length;
    while rest >= 0x80 {
        obu.push((rest & 0x7f) as u8 | 0x80);
        rest >>= 7;
    }
    obu.push(rest as u8);
    obu.resize(obu.len() + length, 0);
    obu
}

/// A save writes a frame left out as any its next pictures need: the session goes on in the next
/// process with the pictures of an undisturbed one, whether the frame was left out before the save
/// or is the first after it.
#[test]
fn a_frame_left_out_around_a_save_costs_no_other_frame_its_picture() {
    for codec in CODECS {
        let film = film(codec);
        let (whole, _) = told(&film, &[]);
        for left_out in [2, 3] {
            let chains = Chains::default();
            let first = started(&film, &chains);
            let fault = |frame| (frame == left_out).then_some(Fault::Refused);
            let mut got: Vec<_> = (0..3)
                .map(|frame| play(&first, &chains, &film, frame, fault(frame)))
                .collect();
            first.stand();
            let next = unopened(codec, &chains);
            next.go_on_from(&first.host.saved().expect("a session a save can write"));
            got.extend(
                (3..film.samples.len())
                    .map(|frame| play(&next, &chains, &film, frame, fault(frame))),
            );
            let mut want = whole.clone();
            want[left_out] = Err(NO_BUFFER_LEFT);
            assert_eq!(got, want, "{codec:?}: frame {left_out} left out");
        }
    }
}
