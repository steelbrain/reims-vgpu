//! One H.264 encoder of the driver's ([`Encoder`]), and what a driver's encoder is found to do
//! before a guest is told of it ([`support`]). The module doc says what each relies on.

use std::sync::Arc;
use std::time::Duration;

use super::ffi::{
    self, Activate, Api, Attributes, Event, Filled, Message, Output, Sample, Transform, Value,
    next_event, set_codec, shut_down,
};
use crate::codec::encode::h264_written::{Picture, Stream};
use crate::codec::encode::{EncoderSettings, Entropy, Plane, Profile, level_holds};
use crate::com::{Com, Guid};
use crate::core::device_wait::{deadline, poll_until};
use crate::core::runtime::{Runtime, park_for_good};
use crate::driver_order::{Owner, PROCESS, Turn};

/// A second in Media Foundation's times, which count 100 ns.
const SECOND: u64 = 10_000_000;

/// The QP range of H.264 at 8 bits.
const MOST_QP: u8 = 51;

/// The encoder's speed against its quality (module doc).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Speed {
    /// Its fastest, for a low-latency session.
    Fastest,
    /// Halfway to its best, for an ordinary one.
    Balanced,
}

impl Speed {
    /// The encoder's setting, of 100: its quality against its speed.
    const fn setting(self) -> u32 {
        match self {
            Self::Fastest => 0,
            Self::Balanced => 50,
        }
    }
}

/// What the turns of its making are for, as the log names them.
const MAKING: &str = "an H.264 encoder's making";

/// The samples kept for the pictures to come: one, and one for each the encoder still holds.
const KEPT: usize = 4;

/// Which pictures of a stream later ones predict from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layers {
    /// Each picture.
    One,
    /// Every other one, an IDR picture the first: a stream without the pictures between them
    /// decodes too.
    Two,
}

/// An H.264 encoder at a constant QP a picture, one picture in and its access unit out before the
/// next, with no picture reordered (module doc).
pub struct Encoder {
    runtime: Arc<dyn Runtime>,
    api: &'static Api,
    transform: Transform,
    events: Com,
    codec: Com,
    /// Its input's and its output's stream ids.
    streams: (u32, u32),
    /// The inputs it asked for and was not given yet, and the outputs it said are there.
    asked: u32,
    ready: u32,
    stream: Stream,
    size: (u32, u32),
    layers: Layers,
    /// The pictures from the last IDR picture on, that one too.
    since_key: u64,
    /// The pictures given to it, and each one's duration, in 100 ns.
    given: u64,
    duration: u64,
    /// The QP last set for each layer, the pictures others predict from first.
    qps: [Option<u8>; 2],
    /// Whether it takes a layer to set the next QP for ([`Self::configure`]).
    selects: bool,
    /// The samples given to it, for the next pictures once it holds them no more.
    kept: Vec<Filled>,
    times: Times,
    /// Why it encodes no more: a call of its own failed, or it missed a deadline.
    failed: Option<String>,
    /// Whether it missed a deadline.
    late: bool,
    /// The process's turn at the driver, taken as it drops: the last field, given back once the
    /// driver's encoder went with the ones before it.
    turn: Option<Turn>,
}

/// Where an encoder's pictures spent their time, for the log.
#[derive(Clone, Copy, Debug, Default)]
struct Times {
    /// The samples made for the pictures.
    samples: u32,
    /// The pictures all told, the last one, and the one that took longest past the first.
    all: Spent,
    last: Spent,
    slowest: Spent,
}

/// Where one picture spent its time, or several did.
#[derive(Clone, Copy, Debug, Default)]
struct Spent {
    /// The copy of the planes into the encoder's buffer.
    copied: Duration,
    /// The wait for the encoder to ask for a picture.
    asked: Duration,
    /// Its settings, and the call that gives it.
    given: Duration,
    /// The wait for its access unit.
    coded: Duration,
    /// The access unit taken out, read and copied.
    read: Duration,
    /// Of the waits: how often the encoder was asked for its events, the longest such question
    /// and the longest pause between two.
    polls: u32,
    question: Duration,
    pause: Duration,
}

impl Spent {
    fn total(&self) -> Duration {
        self.copied + self.asked + self.given + self.coded + self.read
    }

    fn add(&mut self, other: &Self) {
        self.copied += other.copied;
        self.asked += other.asked;
        self.given += other.given;
        self.coded += other.coded;
        self.read += other.read;
        self.polls = self.polls.saturating_add(other.polls);
        self.question = self.question.max(other.question);
        self.pause = self.pause.max(other.pause);
    }
}

impl std::fmt::Display for Spent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let ms = |time: Duration| time.as_secs_f64() * 1e3;
        write!(
            f,
            "{:.2} ms to copy in, {:.2} ms until it was asked for, {:.2} ms to give, {:.2} ms to \
             code and {:.2} ms to read out",
            ms(self.copied),
            ms(self.asked),
            ms(self.given),
            ms(self.coded),
            ms(self.read),
        )
    }
}

impl Encoder {
    /// An encoder of `settings`, H.264's, on the DXGI adapter of `luid`; its rate control is not
    /// read, as each picture comes with its QP.
    pub fn new(
        luid: [u8; 8],
        settings: &EncoderSettings,
        layers: Layers,
        speed: Speed,
        runtime: &Arc<dyn Runtime>,
    ) -> Result<Self, String> {
        // Each call into the driver's encoder is a step of the host's exit gate: once the
        // process's exit began, its thread parks here for good.
        let Some(_step) = runtime.exit_step() else {
            park_for_good()
        };
        let api = Api::get()?;
        let encoders = api.h264_encoders(luid)?;
        let first = encoders
            .first()
            .ok_or("the GPU's driver gives Windows no H.264 encoder")?;
        let mut encoder = Self::of(api, first, settings, runtime)?;
        encoder.configure(settings, layers, speed.setting())?;
        Ok(encoder)
    }

    /// Whether it coded one picture: [`Self::go_on_from`] takes over from it.
    pub fn is_second(&self) -> bool {
        self.given == 1
    }

    /// Whether it missed a deadline: its device may still be at its last picture.
    pub fn is_late(&self) -> bool {
        self.late
    }

    /// The layers it was made with.
    pub fn layers(&self) -> Layers {
        self.layers
    }

    /// Whether later pictures may predict from its next one, where that is no key frame. Of two
    /// layers, a key frame asked of it as it is not comes one picture late (module doc).
    pub fn next_is_reference(&self) -> bool {
        self.layers == Layers::One || self.since_key.is_multiple_of(2)
    }

    /// Codes the one picture `other` coded, `written`, so that this encoder, new and of the same
    /// settings but its layers, goes on where that one stands. `Err` where `other` coded more, or
    /// where the picture comes out in other bytes, whose stream this one's pictures do not go on.
    pub fn go_on_from(&mut self, other: &Self, written: &[u8]) -> Result<(), String> {
        let (1, Some(first), Some(qp)) = (other.given, other.kept.last(), other.qps[0]) else {
            return Err("the stream is past its first picture".to_owned());
        };
        let runtime = Arc::clone(&self.runtime);
        let Some(_step) = runtime.exit_step() else {
            park_for_good()
        };
        let mut out = Vec::new();
        self.give(&first.sample, qp, false)?;
        self.until_ready()?;
        self.take(0, &mut out)?;
        if out != written {
            return Err("two layers begin with another picture than one does".to_owned());
        }
        Ok(())
    }

    /// Whether it was given no picture yet: its next is an IDR picture.
    pub fn is_new(&self) -> bool {
        self.given == 0
    }

    /// The encoder of `activate` for `settings`, which [`Self::configure`] then sets.
    fn of(
        api: &'static Api,
        activate: &Activate,
        settings: &EncoderSettings,
        runtime: &Arc<dyn Runtime>,
    ) -> Result<Self, String> {
        #[cfg(any(test, feature = "testkit"))]
        MADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // Not had, the driver is asked all the same, beside what holds it.
        let _turn = PROCESS.turn(&**runtime, Owner::thread(), MAKING);
        let transform = activate.activate()?;
        let attributes = transform.attributes()?;
        if attributes.get_u32(&ffi::TRANSFORM_ASYNC) != Some(1) {
            return Err("the encoder is not an asynchronous one".to_owned());
        }
        attributes.set_u32(&ffi::TRANSFORM_ASYNC_UNLOCK, 1)?;
        // An encoder that has no such attribute is held to it by what it does (`support`).
        let _ = attributes.set_u32(&ffi::LOW_LATENCY, 1);
        let codec = transform.0.query(&ffi::IID_ICODEC_API, "ICodecAPI")?;
        let events = (transform.0).query(
            &ffi::IID_IMF_MEDIA_EVENT_GENERATOR,
            "IMFMediaEventGenerator",
        )?;
        let streams = transform.stream_ids();
        let rate = settings.frame_rate.reduced();
        let duration = SECOND
            .saturating_mul(u64::from(rate.denominator))
            .checked_div(u64::from(rate.numerator))
            .unwrap_or(SECOND / 30)
            .max(1);
        Ok(Self {
            runtime: Arc::clone(runtime),
            api,
            transform,
            events,
            codec,
            streams,
            asked: 0,
            ready: 0,
            stream: Stream::new(settings),
            size: (settings.width, settings.height),
            layers: Layers::One,
            since_key: 0,
            given: 0,
            duration,
            qps: [None; 2],
            selects: false,
            kept: Vec::new(),
            times: Times::default(),
            failed: None,
            late: false,
            turn: None,
        })
    }

    /// Sets the encoder's settings, its quality against its speed `speed` among them, then its
    /// output's type and its input's, and starts it.
    fn configure(
        &mut self,
        settings: &EncoderSettings,
        layers: Layers,
        speed: u32,
    ) -> Result<(), String> {
        let _turn = PROCESS.turn(&*self.runtime, Owner::thread(), MAKING);
        self.layers = layers;
        let codec = &self.codec;
        // Those `support` finds the encoder to need: a QP a picture and no key frame of its own.
        set_codec(
            codec,
            &ffi::RATE_CONTROL_MODE,
            Value::U32(ffi::RATE_QUALITY),
        )?;
        let gop = settings.key_frame_interval.unwrap_or(u32::MAX);
        set_codec(codec, &ffi::GOP_SIZE, Value::U32(gop))?;
        if layers == Layers::Two {
            set_codec(codec, &ffi::TEMPORAL_LAYERS, Value::U32(2))?;
            self.selects = [1, 0].into_iter().all(|layer| {
                let layer = Value::U32(layer);
                set_codec(codec, &ffi::SELECT_LAYER, layer).is_ok()
            });
        }
        // Those an encoder may not have, whose stream is read for what it does (`Stream`).
        let cabac = settings.h264_entropy() == Entropy::Cabac;
        for (setting, value) in [
            (&ffi::LOW_LATENCY, Value::Bool(true)),
            (&ffi::B_PICTURES, Value::U32(0)),
            (&ffi::CABAC, Value::Bool(cabac)),
            (&ffi::QUALITY_VS_SPEED, Value::U32(speed)),
        ] {
            let _ = set_codec(codec, setting, value);
        }

        let (input_stream, output_stream) = self.streams;
        let set_output = |level| {
            let output = self.output_type(settings, level)?;
            self.transform.set_output_type(output_stream, &output)
        };
        // A level that does not hold the stream, or that the encoder does not take, is its own
        // pick, which its SPS then says.
        let size = [settings.width, settings.height];
        let (rate, control) = (settings.frame_rate, settings.rate_control);
        let level = (settings.level)
            .filter(|&level| level_holds(level, settings.profile, size, rate, control, 1));
        if level.is_none() || set_output(level).is_err() {
            set_output(None)?;
        }
        let input = self.video_type(&ffi::NV12, settings)?;
        self.transform.set_input_type(input_stream, &input)?;
        self.transform.message(Message::NotifyBeginStreaming)?;
        self.transform.message(Message::NotifyStartOfStream)
    }

    /// A type of video of `subtype` at the settings' size and rate.
    fn video_type(&self, subtype: &Guid, settings: &EncoderSettings) -> Result<Attributes, String> {
        let rate = settings.frame_rate.reduced();
        let made = self.api.media_type(subtype)?;
        made.set_u32(&ffi::MT_INTERLACE_MODE, ffi::PROGRESSIVE)?;
        made.set_pair(&ffi::MT_FRAME_SIZE, settings.width, settings.height)?;
        made.set_pair(&ffi::MT_FRAME_RATE, rate.numerator, rate.denominator)?;
        made.set_pair(&ffi::MT_PIXEL_ASPECT_RATIO, 1, 1)?;
        Ok(made)
    }

    /// The output type of `settings`, at `level` where one is named.
    fn output_type(
        &self,
        settings: &EncoderSettings,
        level: Option<u8>,
    ) -> Result<Attributes, String> {
        let output = self.video_type(&ffi::H264, settings)?;
        output.set_u32(&ffi::MT_AVG_BITRATE, nominal_bitrate(settings))?;
        output.set_u32(
            &ffi::MT_MPEG2_PROFILE,
            u32::from(settings.profile.profile_idc()),
        )?;
        if let Some(level) = level {
            output.set_u32(&ffi::MT_MPEG2_LEVEL, u32::from(level))?;
        }
        Ok(output)
    }

    /// Whether it says, before it is configured, that it codes `profile` at `size`.
    fn takes(&self, profile: Profile, [width, height]: [u32; 2]) -> bool {
        self.output_type(&EncoderSettings::new(profile, width, height), None)
            .is_ok_and(|output| (self.transform).takes_output_type(self.streams.1, &output))
    }

    /// Encodes the next picture, NV12 of the settings' size, at `qp`, an IDR picture where `key`
    /// and as the first, and adds its access unit to `out` as [`Stream`] gives it. An encoder that
    /// failed once fails each later picture the same way; its caller makes another.
    pub fn encode(
        &mut self,
        planes: [Plane<'_>; 2],
        qp: u8,
        key: bool,
        out: &mut Vec<u8>,
    ) -> Result<Picture, String> {
        self.encode_at(0, planes, qp, key, out)
    }

    /// [`Self::encode`], of the picture `place` places on in display order from a stream's first,
    /// which an encoder of [`EncoderSettings::coding_order`] writes into the stream and any other
    /// leaves unread.
    pub fn encode_at(
        &mut self,
        place: u64,
        planes: [Plane<'_>; 2],
        qp: u8,
        key: bool,
        out: &mut Vec<u8>,
    ) -> Result<Picture, String> {
        if let Some(why) = &self.failed {
            return Err(why.clone());
        }
        let runtime = Arc::clone(&self.runtime);
        let Some(_step) = runtime.exit_step() else {
            park_for_good()
        };
        let written = out.len();
        (self.coded(place, planes, qp, key, out)).inspect_err(|why| {
            out.truncate(written);
            self.failed = Some(why.clone());
        })
    }

    fn coded(
        &mut self,
        place: u64,
        planes: [Plane<'_>; 2],
        qp: u8,
        key: bool,
        out: &mut Vec<u8>,
    ) -> Result<Picture, String> {
        self.times.last = Spent::default();
        let start = self.runtime.now();
        let sample = self.sample(planes)?;
        self.times.last.copied = self.runtime.elapsed_since(start);
        self.give(&sample.sample, qp, key)?;
        let given = self.runtime.now();
        self.until_ready()?;
        let coded = self.runtime.now();
        let picture = self.take(place, out)?;
        self.keep(sample);
        let last = &mut self.times.last;
        last.coded = coded.saturating_duration_since(given);
        last.read = self.runtime.elapsed_since(coded);
        let last = *last;
        self.times.all.add(&last);
        if self.given > 1 && last.total() > self.times.slowest.total() {
            self.times.slowest = last;
        }
        if key && !picture.idr {
            return Err("the encoder made no key frame where one was asked".to_owned());
        }
        Ok(picture)
    }

    /// Hands the encoder its next picture, once it asks for one. A QP is its layer's until the
    /// next one set for that layer.
    fn give(&mut self, sample: &Sample, qp: u8, key: bool) -> Result<(), String> {
        let start = self.runtime.now();
        if !self.wait(|encoder| encoder.asked > 0)? {
            return Err("the encoder asked for no picture in time".to_owned());
        }
        let asked = self.runtime.now();
        let qp = qp.min(MOST_QP);
        let (layer, set) = if self.selects && !self.next_is_reference() {
            (1, &mut self.qps[1])
        } else {
            (0, &mut self.qps[0])
        };
        if *set != Some(qp) {
            if self.selects {
                set_codec(&self.codec, &ffi::SELECT_LAYER, Value::U32(layer))?;
            }
            set_codec(&self.codec, &ffi::ENCODE_QP, Value::U64(u64::from(qp)))?;
            *set = Some(qp);
        }
        if key {
            set_codec(&self.codec, &ffi::FORCE_KEY_FRAME, Value::U32(1))?;
        }
        self.asked = self.asked.saturating_sub(1);
        self.transform.input(self.streams.0, sample)?;
        self.given = self.given.saturating_add(1);
        self.times.last.asked = asked.saturating_duration_since(start);
        self.times.last.given = self.runtime.elapsed_since(asked);
        Ok(())
    }

    /// Waits until the encoder says that an access unit is there.
    fn until_ready(&mut self) -> Result<(), String> {
        match self.wait(|encoder| encoder.ready > 0)? {
            true => Ok(()),
            false => Err("the encoder gave no access unit in time".to_owned()),
        }
    }

    /// Takes the access unit of the picture given, of place `place` ([`Self::encode_at`]), once it
    /// is there.
    fn take(&mut self, place: u64, out: &mut Vec<u8>) -> Result<Picture, String> {
        loop {
            self.until_ready()?;
            self.ready = self.ready.saturating_sub(1);
            match self.transform.output(self.api, self.streams.1)? {
                // It says so before its first access unit, which it gives after.
                Output::StreamChange => self.transform.take_new_output_type(self.streams.1)?,
                Output::Sample(written) => {
                    let stream = &mut self.stream;
                    let picture = written
                        .read(|bytes| stream.take(bytes, place, out))?
                        .map_err(|why| format!("the encoder wrote {why}"))?;
                    if picture.idr {
                        self.since_key = 0;
                    }
                    self.since_key = self.since_key.saturating_add(1);
                    return Ok(picture);
                }
            }
        }
    }

    /// Keeps `sample`, given to the encoder, for a later picture: its memory is the CPU's and the
    /// driver's already, which new memory is a page at a time.
    fn keep(&mut self, sample: Filled) {
        if self.kept.len() < KEPT {
            self.kept.push(sample);
        }
    }

    /// The picture of `planes` in a sample of the encoder's input: the luma's rows, then the
    /// chroma's, each as wide as the picture. The sample is a kept one the encoder holds no more,
    /// else a new one.
    fn sample(&mut self, planes: [Plane<'_>; 2]) -> Result<Filled, String> {
        let (width, height) = self.size;
        let size = |n: u32| usize::try_from(n).map_err(|_| "a size past the address space");
        let (row, rows) = (size(width)?, size(height)?);
        let [luma, chroma] = planes;
        for (plane, rows) in [(&luma, rows), (&chroma, rows / 2)] {
            let needs = (rows.saturating_sub(1))
                .checked_mul(plane.bytes_per_row)
                .and_then(|before| before.checked_add(row));
            if plane.bytes_per_row < row || needs.is_none_or(|needs| plane.data.len() < needs) {
                return Err("a source plane smaller than the picture".to_owned());
            }
        }
        let bytes = (u64::from(width) * u64::from(height)).saturating_mul(3) / 2;
        let bytes = u32::try_from(bytes).map_err(|_| "a picture past 4 GiB")?;
        let sample = match self.kept.iter().position(Filled::is_ours) {
            Some(free) => self.kept.swap_remove(free),
            None => {
                self.times.samples = self.times.samples.saturating_add(1);
                self.api.sample(bytes)?
            }
        };
        sample.write(bytes, |to| {
            let mut to = to.chunks_exact_mut(row);
            for (plane, rows) in [(&luma, rows), (&chroma, rows / 2)] {
                let from = plane.data.chunks(plane.bytes_per_row).take(rows);
                for (from, to) in from.zip(&mut to) {
                    to.copy_from_slice(&from[..row]);
                }
            }
        })?;
        let time = |n: u64| i64::try_from(n).unwrap_or(i64::MAX);
        sample.sample.set_time(
            time(self.given.saturating_mul(self.duration)),
            time(self.duration),
        )?;
        Ok(sample)
    }

    /// Takes the encoder's events until `done`, at the device wait's deadline at most; whether it
    /// was.
    fn wait(&mut self, done: impl Fn(&Self) -> bool) -> Result<bool, String> {
        let runtime = Arc::clone(&self.runtime);
        let until = deadline(&*runtime);
        let mut paused = runtime.now();
        let was = poll_until(&*runtime, until, || {
            let start = runtime.now();
            let said = self.take_events(&done);
            let last = &mut self.times.last;
            last.polls = last.polls.saturating_add(1);
            last.pause = last.pause.max(start.saturating_duration_since(paused));
            paused = runtime.now();
            last.question = last.question.max(paused.saturating_duration_since(start));
            said
        })
        .unwrap_or(Ok(false));
        self.late |= was == Ok(false);
        was
    }

    /// Takes the events that are there: `None` where `done` does not hold after them.
    fn take_events(&mut self, done: &impl Fn(&Self) -> bool) -> Option<Result<bool, String>> {
        loop {
            match next_event(&self.events) {
                Ok(Some(Event::NeedInput)) => self.asked = self.asked.saturating_add(1),
                Ok(Some(Event::HaveOutput)) => self.ready = self.ready.saturating_add(1),
                Ok(Some(Event::Other)) => {}
                Ok(None) => return done(self).then_some(Ok(true)),
                Err(why) => return Some(Err(why)),
            }
        }
    }
}

impl Drop for Encoder {
    fn drop(&mut self) {
        self.turn = (PROCESS)
            .turn(&*self.runtime, Owner::thread(), "an H.264 encoder's end")
            .ok();
        for message in [
            Message::NotifyEndOfStream,
            Message::CommandFlush,
            Message::NotifyEndStreaming,
        ] {
            let _ = self.transform.message(message);
        }
        shut_down(&self.transform);
        let pictures = u32::try_from(self.given).unwrap_or(u32::MAX);
        let all = &self.times.all;
        let each = |all: Duration| all.checked_div(pictures).unwrap_or_default();
        let each = Spent {
            copied: each(all.copied),
            asked: each(all.asked),
            given: each(all.given),
            coded: each(all.coded),
            read: each(all.read),
            ..Spent::default()
        };
        log::info!(
            "hardware video: Media Foundation: an encoder of {}x{} ended after {pictures} \
             pictures in {} samples; each took {each}; the slowest past the first {}",
            self.size.0,
            self.size.1,
            self.times.samples,
            self.times.slowest,
        );
    }
}

/// The bitrate an output type has to name, which a constant QP does not use: a tenth of a bit a
/// sample.
fn nominal_bitrate(settings: &EncoderSettings) -> u32 {
    let samples = f64::from(settings.width) * f64::from(settings.height);
    let bits = samples * settings.frame_rate.as_f64() / 10.0;
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped to a u32's range"
    )]
    {
        bits.clamp(64_000.0, 200_000_000.0) as u32
    }
}

/// The encoders this process has asked the driver for.
#[cfg(any(test, feature = "testkit"))]
static MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many encoders this process has asked the driver for, a trial's among them.
#[cfg(any(test, feature = "testkit"))]
pub fn encoders_made() -> u64 {
    MADE.load(std::sync::atomic::Ordering::Relaxed)
}

/// What a driver's encoder was found to do ([`support`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Support {
    /// The name it gives itself, for the log.
    pub name: String,
    /// The profiles it codes.
    pub profiles: Vec<Profile>,
    /// The smallest picture it takes of those asked.
    pub min_size: [u32; 2],
    /// The widest and the tallest picture it takes of those asked ([`WIDEST`]).
    pub max_size: [u32; 2],
    /// The time of the quickest picture of 1920x1080 tried.
    pub picture: Duration,
}

/// The size, the QPs and the picture asked to be a key frame of the trial.
const TRIED_SIZE: [u32; 2] = [1920, 1080];
const TRIED_QPS: [u8; 8] = [20, 32, 44, 26, 38, 23, 47, 30];
const TRIED_KEY: usize = 4;

/// The largest pictures asked about, the widest first. The first the encoder takes is what it is
/// offered up to; and as tall as it is wide, where the encoder takes that, for videos held upright.
/// H.264's level 5.1 holds 4096x2304.
const WIDEST: [[u32; 2]; 5] = [
    [4096, 2304],
    [2560, 1600],
    [1920, 1200],
    TRIED_SIZE,
    SLOWEST,
];
/// The picture an encoder is to code in [`FRAME`] at most, at the rate of the trial's, to be
/// offered at all.
const SLOWEST: [u32; 2] = [1280, 720];
/// A frame of 30 a second.
const FRAME: Duration = Duration::from_nanos(33_333_333);

/// The smallest pictures asked about, the smallest first.
const SMALLEST: [[u32; 2]; 4] = [[64, 64], [128, 96], [176, 144], [320, 240]];

/// Whether the driver of the DXGI adapter of `luid` gives Windows an H.264 encoder, by its name
/// alone, with none made: `Err` with why where it does not.
pub fn listed(luid: [u8; 8]) -> Result<(), String> {
    let encoders = Api::get()?.h264_encoders(luid)?;
    (!encoders.is_empty())
        .then_some(())
        .ok_or_else(|| "the GPU's driver gives Windows no H.264 encoder".to_owned())
}

/// What the H.264 encoder of the DXGI adapter of `luid` does, so that no guest is told of an
/// encoder that does not do what its video driver asks of one: `Err` with why where it does not
/// (module doc). The profiles and sizes are those the encoder says it takes; what it does with a QP
/// a picture and a key frame asked, and how quickly, is tried on eight pictures of our own. A guest
/// reads the caps once as it boots, so the answer is to be quick: one encoder is made. It is asked
/// for in a process of its own, as it is not known to leave alone what else its process has of the
/// driver (`crate::driver_order`).
pub fn support(luid: [u8; 8], runtime: &Arc<dyn Runtime>) -> Result<Support, String> {
    let api = Api::get()?;
    let encoders = api.h264_encoders(luid)?;
    let first = encoders
        .first()
        .ok_or("the GPU's driver gives Windows no H.264 encoder")?;
    let name = api.name(first);
    let [width, height] = TRIED_SIZE;
    let mut settings = EncoderSettings::new(Profile::H264High, width, height);
    settings.key_frame_interval = None;
    let mut encoder = Encoder::of(api, first, &settings, runtime)?;
    let profiles: Vec<Profile> = [
        Profile::H264ConstrainedBaseline,
        Profile::H264Main,
        Profile::H264High,
    ]
    .into_iter()
    .filter(|&profile| encoder.takes(profile, TRIED_SIZE))
    .collect();
    let &profile = profiles
        .last()
        .ok_or_else(|| format!("{name}: it takes no profile at {width}x{height}"))?;
    settings.profile = profile;
    let min_size = (SMALLEST.into_iter())
        .find(|&size| encoder.takes(profile, size))
        .unwrap_or(TRIED_SIZE);
    let taken = WIDEST.map(|size| (size, encoder.takes(profile, size)));
    let square = WIDEST.map(|[width, _]| encoder.takes(profile, [width, width]));

    encoder.configure(&settings, Layers::One, Speed::Fastest.setting())?;
    let picture =
        tried(&mut encoder, luid, &settings, runtime).map_err(|why| format!("{name}: {why}"))?;
    if time_at(SLOWEST, picture) > FRAME {
        let took = picture.as_secs_f64() * 1e3;
        return Err(format!(
            "{name}: {took:.1} ms for a picture of {width}x{height}"
        ));
    }
    let (max_size, square) = (taken.into_iter().zip(square))
        .find(|&((_, taken), _)| taken)
        .map_or((TRIED_SIZE, false), |((size, _), square)| (size, square));
    Ok(Support {
        name,
        profiles,
        min_size,
        max_size: if square { [max_size[0]; 2] } else { max_size },
        picture,
    })
}

/// The time of a picture of `size` at the rate of one of [`TRIED_SIZE`] in `picture`.
fn time_at([width, height]: [u32; 2], picture: Duration) -> Duration {
    let samples = |width, height| f64::from(width) * f64::from(height);
    let [tried_width, tried_height] = TRIED_SIZE;
    picture.mul_f64(samples(width, height) / samples(tried_width, tried_height))
}

/// Codes a picture at each of [`TRIED_QPS`], one of them asked to be a key frame, on `encoder`, new
/// and of `settings`, and holds each to what was asked: its QP, IDR pictures where they were asked
/// and nowhere else, each picture one the next may predict from, and the profile and size its SPS
/// says. An encoder of two layers then goes on from the first picture ([`tried_two_layers`]).
/// Answers the time of the quickest picture past the first, which waits for the encoder's start;
/// the quickest, so that a busy host tells less than the encoder does.
fn tried(
    encoder: &mut Encoder,
    luid: [u8; 8],
    settings: &EncoderSettings,
    runtime: &Arc<dyn Runtime>,
) -> Result<Duration, String> {
    let mut source = TrialPicture::new(settings.width, settings.height);
    let mut out = Vec::new();
    let mut quickest = Duration::MAX;
    let mut two = Encoder::new(luid, settings, Layers::Two, Speed::Fastest, runtime)?;
    for (i, qp) in TRIED_QPS.into_iter().enumerate() {
        source.draw(i);
        out.clear();
        let key = i == TRIED_KEY;
        let start = runtime.now();
        let picture = encoder.encode(source.planes(), qp, key, &mut out)?;
        if i > 0 {
            quickest = quickest.min(runtime.elapsed_since(start));
        }
        let asked = Picture {
            idr: i == 0 || key,
            reference: true,
            qp: i32::from(qp),
        };
        if picture != asked {
            return Err(format!("picture {i} came out {picture:?}, not {asked:?}"));
        }
        if i == 0 {
            two.go_on_from(encoder, &out)?;
        }
    }
    tried_two_layers(&mut two, &mut source)?;
    let sps = (encoder.stream.sps()).ok_or("no sequence parameter set")?;
    let (_, _, width, height) = sps.crop_rect();
    let asked = (settings.width, settings.height);
    if sps.profile_idc != settings.profile.profile_idc() || (width, height) != asked {
        return Err(format!(
            "its stream is of profile {} and {width}x{height}",
            sps.profile_idc
        ));
    }
    Ok(quickest)
}

/// Codes a few pictures more on `encoder`, of two layers and one picture so far: every other one is
/// to be one no other predicts from, one asked to be a key frame, the first of the next two, and
/// each at its QP.
fn tried_two_layers(encoder: &mut Encoder, source: &mut TrialPicture) -> Result<(), String> {
    let mut out = Vec::new();
    for i in 1..=TRIED_KEY + 1 {
        source.draw(i);
        out.clear();
        let key = i == TRIED_KEY;
        let qp = TRIED_QPS.get(i).copied().unwrap_or(MOST_QP);
        let picture = encoder.encode(source.planes(), qp, key, &mut out)?;
        let asked = Picture {
            idr: key,
            reference: i.is_multiple_of(2),
            qp: i32::from(qp),
        };
        if picture != asked {
            return Err(format!(
                "of two layers, picture {i} came out {picture:?}, not {asked:?}"
            ));
        }
    }
    Ok(())
}

/// The trial's picture, a texture that moves from one to the next.
struct TrialPicture {
    width: usize,
    height: usize,
    bytes: Vec<u8>,
}

impl TrialPicture {
    fn new(width: u32, height: u32) -> Self {
        let size = |n: u32| usize::try_from(n).unwrap_or(0);
        let (width, height) = (size(width), size(height));
        Self {
            width,
            height,
            bytes: vec![128; width * height * 3 / 2],
        }
    }

    fn draw(&mut self, picture: usize) {
        for (y, row) in (self.bytes.chunks_exact_mut(self.width))
            .take(self.height)
            .enumerate()
        {
            for (x, luma) in row.iter_mut().enumerate() {
                let x = x + 3 * picture;
                *luma = u8::try_from(16 + (x * 5 + y * 3 + (x ^ y) % 31) % 200).unwrap_or(16);
            }
        }
    }

    fn planes(&self) -> [Plane<'_>; 2] {
        let (luma, chroma) = self.bytes.split_at(self.width * self.height);
        [luma, chroma].map(|data| Plane {
            data,
            bytes_per_row: self.width,
        })
    }
}

#[cfg(test)]
mod tests;
