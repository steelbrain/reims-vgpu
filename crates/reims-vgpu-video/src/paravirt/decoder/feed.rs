//! An open decoder and the stream as it has it ([`Feed`]): each access unit handed over in order,
//! or known to be missing.
//!
//! A frame can fail before its data reaches the decoder: the guest lends no buffer for it in time,
//! or none the host can write, or its sample does not read. The guest gets a failed frame. The
//! decoder's next picture still carries on from the one it never saw, and only some codecs say so:
//!
//! - **H.264 and HEVC** start each slice's entropy coding afresh, and their pictures name what
//!   they predict from: by `frame_num`, whose gap the decoder conceals or answers as a Mac's does,
//!   or by the reference picture set. A decoder that lacks a picture finds out by itself.
//! - **AV1 and VP9** carry the probabilities their symbols are coded with from frame to frame, and
//!   name a reference by its slot, which holds an older frame where the last one is missing.
//!   Nothing in the next frame tells, so it is decoded with the wrong probabilities: its symbols,
//!   its tiles' ends and its motion vectors are whatever the bits then say.
//!
//! So an access unit whose data read but whose picture had nowhere to land is **owed**: it is
//! handed over ahead of the next one, its picture into that one's buffer, which its own picture
//! overwrites ([`Feed::leave_out`]). Where one can't be handed over, or the device failed one,
//! an AV1 or VP9 stream is **lost** ([`Feed::lose`]): its decoder lets go of the frames it holds,
//! so each picture is answered as one whose reference is missing until the stream starts over.
//!
//! A frame is emitted with a [`Settled`], which only these functions make: a frame can't be failed
//! with its data neither handed over, nor owed, nor its stream lost.

use std::time::Duration;

use super::{BackendDecoder, Codec, DecodeError, Decoded, DecoderConfig, Failure, LentSurface};
use super::{Record, kept_codec};
use crate::codec::kept::{KEPT_MOST, KeptStream, KeptUnit};
use crate::core::runtime::Runtime;
use crate::paravirt::status::{self, OsStatus};

/// The most bytes of access units owed ([`Feed::leave_out`]): a second and more of a 50 Mbit/s
/// stream, whose pictures are decoded in a small part of that. Past it the stream is lost.
const OWED_MOST: usize = 8 << 20;

/// What became of a frame's data at its session's decoder (the module's docs).
#[derive(Debug)]
#[must_use = "a frame is emitted with it"]
pub(super) struct Settled(());

/// What an access unit's decode came to.
pub(super) struct Fed {
    pub(super) settled: Settled,
    pub(super) decoded: Result<Decoded, (Failure, OsStatus)>,
    /// How long the decoder took over it, where it was handed it.
    pub(super) took: Option<Duration>,
}

/// An open decoder, and what it has of its stream.
pub(super) struct Feed {
    decoder: Box<dyn BackendDecoder>,
    pub(super) config: DecoderConfig,
    /// The bytes before each NAL unit of the configuration's samples.
    pub(super) length_size: u8,
    /// The configuration's parameter sets in Annex-B form, and those of what the decoder was
    /// handed since, for its next decode, until one does not fail; empty after it.
    pending: Vec<u8>,
    /// The access units it is owed.
    owed: KeptStream,
    /// What it was handed, or is owed, that its next pictures may need, where a save writes it.
    pub(super) kept: Option<KeptStream>,
    /// It was handed none of `kept` yet, which a save in another process wrote.
    behind: bool,
}

impl Feed {
    /// The stream of `config`, whose record reads as `record`, from its start, on `decoder`;
    /// `keeps` where a save writes what its next pictures need.
    pub(super) fn new(
        decoder: Box<dyn BackendDecoder>,
        config: &DecoderConfig,
        record: Record,
        keeps: bool,
    ) -> Self {
        let codec = kept_codec(config.codec);
        Self {
            decoder,
            config: config.clone(),
            length_size: record.length_size,
            pending: record.parameter_sets,
            owed: KeptStream::new(codec, OWED_MOST),
            kept: keeps.then(|| KeptStream::new(codec, KEPT_MOST)),
            behind: false,
        }
    }

    /// The decoder is to go on from `kept`, which a save in another process wrote.
    pub(super) fn go_on_from(&mut self, kept: KeptStream) {
        self.kept = Some(kept);
        self.behind = true;
    }

    /// Whether the codec's pictures don't tell that one before them is missing (the module's
    /// docs).
    fn hides_gaps(&self) -> bool {
        match self.config.codec {
            Codec::H264 | Codec::Hevc => false,
            Codec::Av1 | Codec::Vp9 => true,
        }
    }

    /// The frame of the access unit `au` fails with `au` not handed over: it is owed.
    pub(super) fn leave_out(&mut self, au: &[u8]) -> Settled {
        // Behind, the decoder is handed what is kept, this one with it.
        if !self.behind {
            self.owed.took(au);
        }
        if let Some(kept) = &mut self.kept {
            kept.took(au);
        }
        Settled(())
    }

    /// An access unit of the stream can't be handed over, or the device failed one: where the
    /// next pictures would not tell, the decoder lets go of those it holds.
    fn lose(&mut self) -> Settled {
        if self.hides_gaps() {
            let codec = kept_codec(self.config.codec);
            self.decoder.forget_pictures();
            self.owed = KeptStream::new(codec, OWED_MOST);
            self.behind = false;
            if self.kept.is_some() {
                self.kept = Some(KeptStream::new(codec, KEPT_MOST));
            }
        }
        Settled(())
    }

    /// Hands the decoder the access unit `au`, after what it is owed, its picture to land in
    /// `output`: not where `closed` says that the session closed meanwhile.
    pub(super) fn decode(
        &mut self,
        au: &[u8],
        output: &dyn LentSurface,
        runtime: &dyn Runtime,
        closed: &dyn Fn() -> bool,
    ) -> Fed {
        if let Err(status) = self.catch_up(au, output, runtime, closed) {
            return Fed {
                settled: self.leave_out(au),
                decoded: Err((Failure::Decoder, status)),
                took: None,
            };
        }
        let began = runtime.now();
        let decoded = self.decoder.decode(&self.pending, au, output);
        let took = Some(runtime.elapsed_since(began));
        if matches!(decoded, Ok(Decoded::Landed(_) | Decoded::Skipped)) {
            // Else the next frame gets the parameter sets this one did not land with, as a tile
            // does: an arm that makes its decoder from them at the first decode makes it then.
            self.pending.clear();
        }
        let settled = match decoded {
            Err(DecodeError::Untaken(_)) => self.leave_out(au),
            Err(DecodeError::Lost(_)) if self.hides_gaps() => self.lose(),
            // Whatever its picture came to, the decoder was handed it.
            Ok(_) | Err(DecodeError::Taken(_) | DecodeError::Lost(_)) => {
                if let Some(kept) = &mut self.kept {
                    kept.took(au);
                }
                Settled(())
            }
        };
        Fed {
            settled,
            decoded: decoded.map_err(|error| (Failure::Decoder, error.status())),
            took,
        }
    }

    /// Hands the decoder what it is owed ahead of the access unit `au`, or what the session kept
    /// before a save, where it was handed nothing yet ([`Self::go_on_from`]): the parameter sets
    /// alone where `au` needs nothing else, and else every access unit, each picture landing in
    /// `output`, the buffer of `au`'s own, which overwrites it. What a save kept and does not
    /// decode did not in the session that kept it either, or is a failure `au`'s decode answers
    /// for. `Err` where `au` can't be handed over yet.
    fn catch_up(
        &mut self,
        au: &[u8],
        output: &dyn LentSurface,
        runtime: &dyn Runtime,
        closed: &dyn Fn() -> bool,
    ) -> Result<(), OsStatus> {
        let codec = self.config.codec;
        let behind = self.behind && self.kept.is_some();
        // Back in its place below, where the stream isn't lost meanwhile.
        let units = match self.kept.take_if(|_| behind) {
            Some(kept) => kept,
            None => {
                let owed = KeptStream::new(kept_codec(codec), OWED_MOST);
                std::mem::replace(&mut self.owed, owed)
            }
        };
        let began = runtime.now();
        let alone = units.starts_alone(au);
        let handed = match self.hides_gaps() && !alone && !units.is_whole() {
            // Past what is kept of it.
            true => HandedOver::Lost,
            false => self.hand_over(&units, alone, output, closed),
        };
        let (pictures, failed) = match handed {
            HandedOver::All { pictures, failed } => (pictures, failed),
            HandedOver::None(status) => {
                match behind {
                    true => self.kept = Some(units),
                    false => self.owed = units,
                }
                return Err(status);
            }
            HandedOver::Lost => {
                if behind {
                    self.kept = Some(units);
                }
                let _ = self.lose();
                return match closed() {
                    true => Err(status::VIDEO_DECODER_MALFUNCTION),
                    false => Ok(()),
                };
            }
        };
        let ms = runtime.elapsed_since(began).as_secs_f64() * 1e3;
        if behind {
            self.kept = Some(units);
            self.behind = false;
            log::info!(
                "hardware video: a VideoToolbox decoder of {} goes on where a suspended VM's was: \
                 {pictures} pictures decoded again in {ms:.1} ms, {failed} failed",
                codec.name(),
            );
        } else if pictures > 0 {
            log::info!(
                kind = "vt-decoder-owed";
                "hardware video: a VideoToolbox decoder of {} was handed {pictures} pictures \
                 whose frames had failed before it had them, in {ms:.1} ms, {failed} failed (the \
                 first such alone is logged; docs/video/devices.md, \"A frame whose data never \
                 reached its decoder\")",
                codec.name(),
            );
        }
        Ok(())
    }

    /// [`Self::catch_up`]'s hand-over of `units`, or of their parameter sets where what comes
    /// after them starts `alone`.
    fn hand_over(
        &mut self,
        units: &KeptStream,
        alone: bool,
        output: &dyn LentSurface,
        closed: &dyn Fn() -> bool,
    ) -> HandedOver {
        // Past the configuration's, which a set of the stream's own takes the place of.
        let mut pending = self.pending.clone();
        pending.extend(match alone {
            true => units.sets_in_force(),
            false => units.sets(),
        });
        let (mut pictures, mut failed) = (0u64, 0u64);
        for unit in units.units().take_while(|_| !alone) {
            if closed() {
                return HandedOver::Lost;
            }
            let unit = match unit {
                KeptUnit::Sets(sets) => {
                    pending.extend_from_slice(sets);
                    continue;
                }
                KeptUnit::Picture(unit) => unit,
            };
            match self.decoder.decode(&pending, unit, output) {
                Err(DecodeError::Untaken(status)) if pictures == 0 => {
                    return HandedOver::None(status);
                }
                Err(DecodeError::Untaken(_) | DecodeError::Lost(_)) if self.hides_gaps() => {
                    return HandedOver::Lost;
                }
                // As at a frame's own decode ([`Self::decode`]).
                Err(_) | Ok(Decoded::ReferenceMissing) => failed += 1,
                Ok(Decoded::Landed(_) | Decoded::Skipped) => pending.clear(),
            }
            pictures += 1;
        }
        self.pending = pending;
        HandedOver::All { pictures, failed }
    }
}

/// What a hand-over of access units owed came to ([`Feed::hand_over`]).
enum HandedOver {
    /// The decoder had each of them: how many, and how many of them did not decode.
    All { pictures: u64, failed: u64 },
    /// None, as the output takes no picture. They are owed still.
    None(OsStatus),
    /// A part of them, or none, and what is left can't be handed over.
    Lost,
}

/// The access unit `au` of the open stream `feed`, whose frame fails, was not handed over: owed
/// where it read, and else the stream is lost. With no stream open there is nothing to miss it.
pub(super) fn left_out(feed: Option<&mut Feed>, au: Option<&[u8]>) -> Settled {
    match (feed, au) {
        (None, _) => Settled(()),
        (Some(feed), Some(au)) => feed.leave_out(au),
        (Some(feed), None) => feed.lose(),
    }
}
