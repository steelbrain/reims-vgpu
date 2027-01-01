//! The stream of a guest's sender that plans it itself: macOS's `VCPRealtimeEncoder`, which High
//! Performance Screen Sharing sends with. It is a VideoToolbox encoder above a hardware one, for
//! which it sets `EnableUserRefForFacetime`; the properties of each frame then say what an
//! encoder else decides ([`Planned`]).
//!
//! - **Strips.** It sends a display as strips, each a picture of the one stream, and leaves out
//!   those that did not change. A client says how many: Apple's asks for four, and one may ask
//!   for the display whole. The host's encoders predict from their last picture alone, so each
//!   strip is coded by an encoder of its own, and the pictures are placed in the one stream
//!   ([`crate::codec::hevc::place`]).
//! - **Which encoder** codes a frame follows from its references: the one whose last picture the
//!   guest lets it predict from. The stream's first pictures, one of each strip, have none, and
//!   each opens an encoder. Where a later one has none, as after an IDR picture or once the
//!   receiver lost the strip's last picture, the encoder that waited longest codes it as an intra
//!   picture.
//! - **At once.** Each frame is coded on a thread of its own, and they come out in the order they
//!   came. One waits for the first of them where every encoder has a frame, or where it may be
//!   predicted from one of them ([`Strips::waits`]).
//! - **The DPB** goes back with each sample ([`Strips::dpb`]): the guest picks the later frames'
//!   references from the numbers its pictures have there, and fails a frame whose sample does not
//!   say. A frame that fails is in none, and its encoder starts its strip again.
//! - **The SATD** goes back with each sample too ([`Strips::satd`]): the guest picks the later
//!   frames' QPs by it.

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;

use crate::codec::encode::{Coded, EncodedSample, FailedSample, FrameType, RateControl};
use crate::codec::hevc::Error;
use crate::codec::hevc::place::{Place, Sets};
use crate::core::runtime::{self, Answer, MonoTime, Runtime};
use crate::paravirt::message::MediaTime;
use crate::paravirt::plist::Value;
use crate::paravirt::sample_buffer::SerializedValue;
use crate::paravirt::session::{LentSurface, Ready};
use crate::paravirt::status::{self, OsStatus};

use super::{BackendEncoder, EncoderBackend, EncoderConfig, SourceFrame};

/// The most encoders a stream has: ours, the pictures an HEVC stream's DPB holds at most (A.4.2),
/// past which no strip's last picture is there to predict from.
const MOST_STRIPS: usize = 16;

/// The most pictures a reference picture set keeps: those of a full DPB but the frame itself.
const MOST_KEPT: usize = MOST_STRIPS - 1;

/// The SATD said of each 8x8 block of a picture ([`Strips::satd`]).
const BLOCK_SATD: i64 = 400;

/// The thread a frame is coded on.
const THREAD_NAME: &str = "reims-vgpu-video.vt-strip";

/// A frame as the guest plans it.
pub(super) struct Planned {
    /// The pictures since the last IDR picture, 0 for one (`POCLsb`, which is the whole count).
    order: u32,
    /// The pictures its reference picture set keeps, each by how far before it is, nearest first.
    kept: Vec<u32>,
    /// The numbers of the pictures it may predict from, none for an intra picture (`ReferenceL0`).
    references: Vec<i64>,
    /// `SliceQP`.
    qp: u8,
}

impl Planned {
    /// The plan `properties`, a frame's, give it, which name reference picture sets by their
    /// place in `sets` (`UserRPSForFaceTime`); `None` where they give none that can be kept to.
    pub(super) fn read(properties: &Value, sets: Option<&Value>) -> Option<Self> {
        let order = u32::try_from(integer(properties.get("POCLsb")?)?).ok()?;
        let kept = match order {
            0 => Vec::new(),
            _ => kept(properties.get("RPSInfo")?, sets)?,
        };
        let references = properties.get("ReferenceL0").map_or(&[][..], entries);
        Some(Self {
            order,
            kept,
            references: (references.iter())
                .filter_map(|reference| integer(reference.get("ReferenceFrameNumDriver")?))
                .collect(),
            qp: u8::try_from(integer(properties.get("SliceQP")?)?.clamp(0, 51)).ok()?,
        })
    }
}

fn integer(value: &Value) -> Option<i64> {
    match value {
        Value::Integer(integer) => Some(*integer),
        _ => None,
    }
}

fn entries(value: &Value) -> &[Value] {
    match value {
        Value::Array(entries) => entries,
        _ => &[],
    }
}

/// The pictures of the reference picture set `info` says (`RPSInfo`), one of `sets` or its own;
/// `None` where it holds pictures after the frame or more than a DPB does, or is predicted from
/// another set.
fn kept(info: &Value, sets: Option<&Value>) -> Option<Vec<u32>> {
    let says = |of: &Value, key: &str| of.get(key).and_then(Value::as_boolean) == Some(true);
    let set = if says(info, "ShortTermRefPicSetSPSFlag") {
        let index = integer(info.get("ShortTermRefPicSetIdx")?)?;
        entries(sets?).get(usize::try_from(index).ok()?)?
    } else {
        info.get("RPSData")?
    };
    if integer(set.get("NumPositivePics")?)? != 0 || says(set, "InterRefPicSetPredictionFlag") {
        return None;
    }
    let count = usize::try_from(integer(set.get("NumNegativePics")?)?).ok()?;
    if count > MOST_KEPT {
        return None;
    }
    let mut distance = 0u32;
    (entries(set.get("DeltaPOCS0Minus1")?).get(..count)?.iter())
        .map(|minus1| {
            let step = u32::try_from(integer(minus1)?).ok()?.checked_add(1)?;
            distance = distance.checked_add(step)?;
            Some(distance)
        })
        .collect()
}

/// An encoder with no frame, and the number of its last picture, which it predicts the next from.
struct Strip {
    encoder: Box<dyn BackendEncoder>,
    last: i64,
}

/// A frame that is coded, whose thread gives the encoder back with the sample and how long it took.
struct UnderWay {
    number: i64,
    pts: MediaTime,
    place: Place,
    coded: Answer<(Box<dyn BackendEncoder>, Sampled, Duration)>,
}

/// What an encoder makes of a frame.
type Sampled = Result<EncodedSample, OsStatus>;

/// A picture the stream's DPB holds.
struct Picture {
    /// Its frame's number.
    number: i64,
    order: u32,
    pts: MediaTime,
}

/// The encoders of one such stream (module doc).
pub(super) struct Strips {
    backend: Arc<dyn EncoderBackend>,
    config: EncoderConfig,
    runtime: Arc<dyn Runtime>,
    ready: Ready,
    /// The encoder that waited longest first.
    strips: VecDeque<Strip>,
    /// The frames not come out yet, the first first.
    under_way: VecDeque<UnderWay>,
    /// The stream's parameter sets, which its first encoder's make.
    sets: Option<Sets>,
    dpb: Vec<Picture>,
}

impl Strips {
    /// A stream at `config`, but for the QP, which the guest gives with each frame, and for key
    /// frames, which it asks for. Its encoders are `backend`'s, on threads of `runtime`'s that
    /// ring `ready`.
    pub(super) fn new(
        backend: Arc<dyn EncoderBackend>,
        mut config: EncoderConfig,
        runtime: Arc<dyn Runtime>,
        ready: Ready,
    ) -> Self {
        let settings = &mut config.settings;
        settings.rate_control = RateControl::at_qp(26);
        settings.key_frame_interval = None;
        settings.key_frame_interval_duration = None;
        settings.allow_frame_reordering = false;
        settings.one_reference = true;
        Self {
            backend,
            config,
            runtime,
            ready,
            strips: VecDeque::new(),
            under_way: VecDeque::new(),
            sets: None,
            dpb: Vec::new(),
        }
    }

    /// Whether a frame `planned` so is for a new encoder: a stream starts with an intra picture of
    /// each strip.
    fn opens(&self, planned: &Planned) -> bool {
        let encoders = self.strips.len().saturating_add(self.under_way.len());
        planned.references.is_empty()
            && usize::try_from(planned.order) == Ok(encoders)
            && encoders < MOST_STRIPS
    }

    /// Whether a frame `planned` so waits for the first under way to come out: where each encoder
    /// has one, or it may be predicted from one of them.
    pub(super) fn waits(&self, planned: &Planned) -> bool {
        (self.strips.is_empty() && !self.opens(planned))
            || (self.under_way.iter()).any(|frame| planned.references.contains(&frame.number))
    }

    /// Has `frame`, which the guest shows at `pts`, coded from `source` as `planned`, once it waits
    /// for no other ([`Self::waits`]). It comes out later ([`Self::next_out`]).
    pub(super) fn encode(
        &mut self,
        source: Arc<dyn LentSurface>,
        frame: &SourceFrame,
        pts: MediaTime,
        planned: Planned,
    ) -> Result<(), OsStatus> {
        let opens = self.opens(&planned);
        let Planned {
            order,
            kept,
            references,
            qp,
        } = planned;
        // How far before the frame the last picture of `strip` is, where it may predict from it
        // and the stream still keeps it.
        let reference = |strip: &Strip| {
            let last = references.iter().find(|&&number| number == strip.last)?;
            let picture = self.dpb.iter().find(|picture| picture.number == *last)?;
            (order.checked_sub(picture.order)).filter(|before| kept.contains(before))
        };
        let found = (self.strips.iter().enumerate())
            .find_map(|(index, strip)| Some((index, reference(strip)?)));
        let (index, reference) = found.unzip();
        let mut encoder = if opens {
            self.backend.open(&self.config)?
        } else {
            let strip = self.strips.remove(index.unwrap_or(0));
            strip.ok_or(status::VIDEO_ENCODER_MALFUNCTION)?.encoder
        };
        let number = frame.id.cast_signed();
        let frame = SourceFrame {
            force_key_frame: reference.is_none(),
            ..*frame
        };
        let (done, coded) = runtime::answer();
        let (runtime, ready) = (Arc::clone(&self.runtime), self.ready.clone());
        let code = move || {
            let began = runtime.now();
            let sample = sample(&mut *encoder, &*source, &frame, qp);
            drop(source);
            done.give((encoder, sample, runtime.elapsed_since(began)));
            ready.ring();
        };
        (self.runtime.spawn(THREAD_NAME, Box::new(code)))
            .map_err(|_| status::VIDEO_ENCODER_MALFUNCTION)?;
        self.under_way.push_back(UnderWay {
            number,
            pts,
            place: Place {
                order,
                kept,
                reference,
            },
            coded,
        });
        Ok(())
    }

    /// Whether the first frame under way came out.
    pub(super) fn came_out(&self) -> bool {
        (self.under_way.front()).is_some_and(|frame| frame.coded.is_given())
    }

    /// The first frame under way, once its encoder is done with it, and how long that took. The
    /// arm's encoders bound their own waits, so this one has none.
    pub(super) fn next_out(&mut self) -> Option<(Coded<OsStatus>, Duration)> {
        let UnderWay {
            number,
            pts,
            place,
            coded,
        } = self.under_way.pop_front()?;
        let coded = coded.wait_until(&*self.runtime, MonoTime::END);
        let (encoder, sample, took) = coded.ok()?;
        self.strips.push_back(Strip {
            encoder,
            last: number,
        });
        let placed = sample.and_then(|sample| {
            self.placed(sample, &place).map_err(|error| {
                log::warn!("hardware video: a picture not placed in its stream: {error:?}");
                status::VIDEO_ENCODER_MALFUNCTION
            })
        });
        if placed.is_ok() {
            let order = place.order;
            let kept =
                |picture: &Picture| place.kept.contains(&order.saturating_sub(picture.order));
            self.dpb.retain(kept);
            self.dpb.push(Picture { number, order, pts });
        }
        let coded = placed.map_err(|error| FailedSample {
            id: number.cast_unsigned(),
            error: Some(error),
        });
        Some((coded, took))
    }

    /// `sample`, an encoder's, at `place` in the stream.
    fn placed(&mut self, sample: EncodedSample, place: &Place) -> Result<EncodedSample, Error> {
        if let Some(record) = &sample.configuration {
            let own = Sets::new(record, &self.config.settings)?;
            if *self.sets.get_or_insert_with(|| own.clone()) != own {
                return Err(Error::Unsupported("encoders of other parameter sets"));
            }
        }
        let sets = (self.sets.as_ref()).ok_or(Error::Unsupported("no parameter sets"))?;
        let idr = place.order == 0;
        Ok(EncodedSample {
            data: sets.place(&sample.data, place)?,
            frame_type: if idr { FrameType::Idr } else { FrameType::P },
            is_sync: idr,
            depends_on_others: place.reference.is_some(),
            is_depended_on: true,
            configuration: idr.then(|| sets.record()),
            ..sample
        })
    }

    /// The attachment that says what the DPB holds after the last frame, that frame last
    /// (`kVTSampleAttachment_GetDPB`). The guest does without any number of a picture's but not
    /// without the three dictionaries, and an empty one is not sent.
    pub(super) fn dpb(&self) -> (String, SerializedValue) {
        let number = |value: i64| SerializedValue::PropertyList(Value::Integer(value));
        let none = |key| dictionary([(key, number(0))]);
        let picture = |picture: &Picture| {
            dictionary([
                ("FrameNumber", number(picture.number)),
                ("FrameNumberFromIDR", number(picture.order.into())),
                ("ReferenceType", number(1)),
                ("PresentationTimestamp", number(picture.pts.value)),
                ("PTSTimescale", number(picture.pts.timescale.into())),
                ("SWRCMetaData", none("Acknowledged")),
                ("OriginalBuffer", none("IOSurfaceID")),
                ("RVRABuffer", none("IOSurfaceID")),
            ])
        };
        let last = self.dpb.last().map_or(0, |picture| picture.order.into());
        let references = i64::try_from(self.dpb.len()).map_or(0, |held| held.saturating_sub(1));
        let dpb = dictionary([
            ("FrameNumberFromIDR", number(last)),
            ("HowManyShortTermFromIDR", number(last)),
            ("NumberOfReferenceFrames", number(references)),
            (
                "DPBReferenceFrames",
                SerializedValue::Array(self.dpb.iter().map(picture).collect()),
            ),
        ]);
        ("DecodedPictureBuffer".to_owned(), dpb)
    }

    /// The attachment that says a frame's SATD
    /// (`kVTSampleAttachmentQualityMetricsKey_FrameInterSumSATD`), the same for each.
    ///
    /// The guest picks the QP at which the next picture should have the size it wants. It takes a
    /// picture's bits times its quantizer step to go with the root of its SATD, by a factor from
    /// its last ten. Where none is said, it expects each picture to be empty at any QP: the QP
    /// goes down with each until they are far too large, then jumps up, and a moving scene all but
    /// stops there, again and again (**measured**, macOS 27.3.1).
    ///
    /// VA-API says none, and NVENC's own (`frameSatd`) is not needed: one figure is enough, as the
    /// factor takes up what the pictures differ in. A Mac's encoder says 150 to 1150 for a block
    /// that it codes, in pictures of 106 bytes to 470,000 (**measured**, an M2 Max, 2027-01-01).
    pub(super) fn satd(&self) -> (String, SerializedValue) {
        let settings = &self.config.settings;
        let blocks = i64::from(settings.width.div_ceil(8)) * i64::from(settings.height.div_ceil(8));
        let satd = SerializedValue::PropertyList(Value::Integer(BLOCK_SATD * blocks));
        ("FrameInterSumSATD".to_owned(), satd)
    }
}

impl Drop for Strips {
    /// Waits for the frames under way, whose surfaces their encoders read until then.
    fn drop(&mut self) {
        for frame in &self.under_way {
            let _ = frame.coded.wait_until(&*self.runtime, MonoTime::END);
        }
    }
}

/// The sample `encoder` makes of `frame`, from `source` and at `qp`.
fn sample(
    encoder: &mut dyn BackendEncoder,
    source: &dyn LentSurface,
    frame: &SourceFrame,
    qp: u8,
) -> Sampled {
    encoder.set_qp(qp)?;
    let coded = encoder.encode(source, frame)?.pop();
    (coded.ok_or(status::VIDEO_ENCODER_MALFUNCTION)?)
        .map_err(|failed| failed.error.unwrap_or(status::VIDEO_ENCODER_MALFUNCTION))
}

fn dictionary<const N: usize>(entries: [(&str, SerializedValue); N]) -> SerializedValue {
    let entries = entries.map(|(key, value)| (key.to_owned(), value));
    SerializedValue::Dictionary(entries.into())
}
