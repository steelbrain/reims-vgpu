//! The encoder core's accelerator on VA-API: a config and context on the
//! encode entrypoint, a pool of input surfaces and one of reconstructed
//! pictures, a coded buffer, and for each picture the buffers of
//! [`super::params`] and the packed headers, rendered in the order libva's
//! users render them: sequence, misc, picture, packed parameter sets,
//! packed slice header, slice.
//!
//! Each picture's driver calls and its coded buffer are waited for until
//! one deadline (`super::super::wait`). Past it the encoder is stalled:
//! that picture fails, each later call fails at once, and the session,
//! with its coded buffer, context and surfaces, is kept until the GPU is
//! done with the coded buffer and the display's call thread with what it
//! has (an upload's map of a derived image is made there). Then the encoder
//! makes another at its next frame ([`Accelerator::renew`]), as it does
//! where the driver lost the session's context (`super::super::losses`).
//!
//! A dropped encoder's session that was given a picture, one that failed
//! too, and a stalled one's once the GPU is done with it, is kept open, in [`KEPT`], until a picture
//! of a later session on the same render node follows its close on the VCN
//! ([`super::kept`]). radeonsi's VCN hangs otherwise ([`super`]'s docs).
//!
//! A picture's input ([`Input`]) is a surface of the session's pool, which
//! an upload wrote, or a surface imported over the caller's memory
//! ([`super::super::target::Target`]), which another device wrote: the picture is coded from it as from one of
//! the pool's, though the context was not made with it. A stalled picture's
//! imported input is kept with its session, as the GPU may read it still.
//!
//! **The quality level** the settings ask for is rendered alone, first in
//! its picture (`super::super::buffer`'s docs, "An encoder's quality level
//! is rendered alone, first"), where the misc buffers go: on IDR pictures
//! and when the rate control changes. A level the driver refuses gives way
//! to the next of its choices ([`quality_choices`]), the nearest the driver
//! takes, the better quality first at each distance, and the session keeps
//! the level the driver took ([`QualityLevel`]) and sends it alone from
//! then on. iHD 26.3.5's HEVC encoder refuses levels 2, 3, 5 and 6 of the
//! 7 its config lists, where its H.264 encoder and radeonsi take them.
//!
//! **A change of what an HEVC stream asks of the driver** here (the config's
//! attributes, the surfaces, the buffers and their order) raises
//! [`super::trial::HEVC_TRIAL`]: a verdict on the driver's encoder is kept
//! for the requests its trial made.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use crate::core::runtime::MonoTime;

use super::super::buffer::{Buffer, render_encode};
use super::super::caps::{Config, Context, Entrypoint, Profile};
use super::super::display::{Display, Error, check};
use super::super::ffi::{self, encode as enc};
use super::super::target::Target;
use super::super::wait::{self, Work};
use super::kept::{Kept, Stage};
use super::params;
use super::picture_qp::{self, PictureQp};
use super::surfaces::{Lent, Pool, Uploader};
use crate::codec::encode::encoder::{
    Accelerator, Headers, PackedKind, PictureParams, StreamParams,
};
use crate::codec::encode::{FrameType, InputFrame, RateControl};
use crate::video_delay::{self, Delay, Point};

/// Surfaces beyond the references and B pictures in flight, so that one
/// is always free.
const SPARE_SURFACES: usize = 1;

/// Ours: how long after a lost picture's end the kernel has counted the reset, a few of its
/// statements on (`amdgpu_job_timedout`, **read** in Linux 7.3.8).
const RESET_COUNTED: Duration = Duration::from_millis(5);

/// The room a coded buffer has beyond the raw picture's bytes.
const CODED_BUFFER_SPARE: usize = 1 << 20;

/// The sessions of dropped and stalled encoders kept open (module docs).
static KEPT: Kept<Session> = Kept::new();

/// How many sessions are kept open on render node `node`.
#[cfg(all(test, unix))]
pub(super) fn kept(node: &str) -> usize {
    KEPT.count(node)
}

/// What one stream's pictures are encoded with.
struct Session {
    display: Display,
    /// Destroyed after the coded buffer made on it, and before the
    /// surfaces it renders into; it holds its config.
    context: Option<Context>,
    coded_buffer: ffi::VABufferID,
    coded_buffer_size: usize,
    inputs: Pool,
    reconstructed: Pool,
    /// The references held, by number.
    references: Vec<(u64, Lent)>,
    uploader: Uploader,
    /// From [`StreamParams`].
    b_frames: u32,
    intra_period: u32,
    picture_qp: bool,
    /// The reconstruction of the picture last encoded and not yet kept,
    /// which a try of the same picture codes into again.
    attempt: Option<Lent>,
    /// Whether the driver began the session on the device.
    stage: Stage,
    /// The quality level asked of the driver and the one it took, once one
    /// was sent (module docs, "The quality level").
    quality: Option<QualityLevel>,
    /// Before which the picture in hand is not done: a test's slow encode
    /// ([`Point::EncodeWait`]); none in any other build.
    delay: Delay,
}

/// The quality level a session asked of the driver (`VAEncMiscParameterBufferQualityLevel`), and
/// the one it took: the asked one, the nearest the driver takes in its place, or none where it
/// took no level of the config's range (module docs, "The quality level").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QualityLevel {
    /// The level the settings ask for.
    pub asked: u32,
    /// The level the driver took.
    pub taken: Option<u32>,
}

/// The quality levels to render for `asked`, in turn until the driver takes one: `asked` first,
/// then the others of the config's `range` (`1..=range`) by their distance from it, the better
/// quality, the lower level, first at each distance. `asked` alone where the driver lists no
/// range or the range does not hold it.
pub(crate) fn quality_choices(asked: u32, range: Option<u32>) -> Vec<u32> {
    let Some(range) = range.filter(|range| (1..=*range).contains(&asked)) else {
        return vec![asked];
    };
    let mut levels = vec![asked];
    for distance in 1..range {
        let around = [asked.checked_sub(distance), asked.checked_add(distance)];
        levels.extend((around.into_iter().flatten()).filter(|level| (1..=range).contains(level)));
    }
    levels
}

impl Session {
    /// Its context, which it has until it drops.
    fn context(&self) -> Result<&Context, Error> {
        (self.context.as_ref())
            .ok_or_else(|| Error::Unsupported("an encode on a session let go".to_owned()))
    }

    /// Whether the driver has lost its context.
    fn is_lost(&self) -> bool {
        self.context.as_ref().is_some_and(Context::is_lost)
    }

    /// The bytes of its surfaces' samples and its coded buffer: the driver's own memory for the
    /// session is not known, and not counted.
    fn bytes(&self) -> usize {
        let surfaces = self.inputs.ids().len() + self.reconstructed.ids().len();
        surfaces * (self.coded_buffer_size - CODED_BUFFER_SPARE) + self.coded_buffer_size
    }
}

/// A stalled encoder's session, held until the GPU is done with it: then it
/// is kept open where it was begun (module docs), and `done` is set.
struct Late {
    session: Option<Session>,
    done: Arc<AtomicBool>,
}

impl Drop for Late {
    fn drop(&mut self) {
        keep_open(self.session.take());
        self.done.store(true, Ordering::Release);
    }
}

/// Keeps `session` open where it was begun (module docs).
fn keep_open(session: Option<Session>) {
    if let Some(session) = session {
        let (node, bytes) = (session.display.path().to_owned(), session.bytes());
        KEPT.keep(&node, bytes, session.stage, session);
    }
}

/// The surface a picture is coded from (module docs).
pub(crate) enum Input {
    /// A surface of the session's pool, uploaded into.
    Lent(Lent),
    /// A surface imported over the caller's memory, written by another device.
    Imported(Target),
}

impl Input {
    fn id(&self) -> ffi::VASurfaceID {
        match self {
            Input::Lent(lent) => lent.id(),
            Input::Imported(target) => target.id(),
        }
    }

    /// The imported surface, which a stalled picture's session keeps.
    fn imported(&self) -> Option<Target> {
        match self {
            Input::Lent(_) => None,
            Input::Imported(target) => Some(target.clone()),
        }
    }
}

/// VA-API's half of the encoder.
pub(crate) struct VaAccelerator {
    display: Display,
    profile: Profile,
    entrypoint: Entrypoint,
    /// The `VA_ENC_PACKED_HEADER_*` bits the config asks for.
    packed_headers: u32,
    /// `VAConfigAttribEncQualityRange`: the quality levels the config lists, `1..=range`.
    quality_range: Option<u32>,
    /// Whose QP the driver codes an HEVC P picture at ([`picture_qp`]).
    picture_qp: PictureQp,
    session: Option<Session>,
    /// The picture the GPU did not finish by its deadline, once it has not
    /// (module docs), and whether it was since found done with it.
    stalled: Option<(String, Arc<AtomicBool>)>,
}

impl VaAccelerator {
    pub(crate) fn new(
        display: &Display,
        profile: Profile,
        entrypoint: Entrypoint,
        packed_headers: u32,
        quality_range: Option<u32>,
        picture_qp: PictureQp,
    ) -> Self {
        Self {
            display: display.clone_ref(),
            profile,
            entrypoint,
            packed_headers,
            quality_range,
            picture_qp,
            session: None,
            stalled: None,
        }
    }

    /// `Err` where the encoder is stalled (module docs).
    fn unstalled(&self) -> Result<(), Error> {
        match &self.stalled {
            Some((what, _)) => Err(Error::Stalled(format!("{what}, of an earlier picture"))),
            None => Ok(()),
        }
    }

    /// Stalls the encoder, the GPU not having finished `what` by its
    /// deadline, and keeps the session, with the picture's reconstruction and
    /// its imported input, until the GPU is done with the picture's coded
    /// buffer and the display's call thread with what it has.
    fn stall(&mut self, what: &str, reconstructed: Option<Lent>, imported: Option<Target>) {
        let done = Arc::new(AtomicBool::new(false));
        self.stalled = Some((what.to_owned(), Arc::clone(&done)));
        if let Some(session) = self.session.take() {
            let works = vec![Work::Buffer(session.coded_buffer), Work::Calls];
            let delay = session.delay;
            let session = Some(session);
            wait::keep_delayed(
                &self.display,
                "a stalled encoder's session",
                works,
                (reconstructed, imported, Late { session, done }),
                delay,
            );
        }
    }

    pub(crate) fn display(&self) -> &Display {
        &self.display
    }

    pub(crate) fn profile(&self) -> Profile {
        self.profile
    }

    pub(crate) fn entrypoint(&self) -> Entrypoint {
        self.entrypoint
    }

    pub(crate) fn packed_headers(&self) -> u32 {
        self.packed_headers
    }

    /// The quality level the session asked of the driver and the one it took, once one was sent.
    pub(crate) fn quality_level(&self) -> Option<QualityLevel> {
        self.session.as_ref().and_then(|s| s.quality)
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        // Inner objects first, as they nest: the coded buffer, then the
        // context it was made on, then the surfaces, each destroy made in
        // order.
        let buffer = self.coded_buffer;
        // SAFETY: made by vaCreateBuffer on this display, unmapped (each
        // map of it ends before its read returns), and destroyed once,
        // here, while its context lives.
        self.display.release(move |raw| unsafe {
            ffi::vaDestroyBuffer(raw, buffer);
        });
        drop(self.context.take());
        self.references.clear();
    }
}

fn rate_control_mode(rate_control: RateControl) -> u32 {
    match rate_control {
        RateControl::ConstantQp { .. } => enc::VA_RC_CQP,
        RateControl::ConstantBitRate { .. } => enc::VA_RC_CBR,
        RateControl::VariableBitRate { .. } => enc::VA_RC_VBR,
        RateControl::QualityVariableBitRate { .. } => enc::VA_RC_QVBR,
    }
}

impl Drop for VaAccelerator {
    /// Keeps the session open where it was begun (module docs).
    fn drop(&mut self) {
        keep_open(self.session.take());
    }
}

impl Accelerator for VaAccelerator {
    type Input = Input;
    type Error = Error;

    fn renew(&mut self) -> bool {
        (self.stalled.as_ref()).is_some_and(|(_, done)| done.load(Ordering::Acquire))
            || (self.session.as_ref()).is_some_and(Session::is_lost)
    }

    fn configure(&mut self, stream: &StreamParams<'_>) -> Result<(), Error> {
        if !self.renew() {
            self.unstalled()?;
        }
        let settings = stream.settings;
        let format = settings.input_format();
        let (rt_format, _) = super::surfaces::va_format(format);
        let mut attribs = [
            ffi::VAConfigAttrib {
                type_: ffi::VAConfigAttribRTFormat,
                value: rt_format,
            },
            ffi::VAConfigAttrib {
                type_: ffi::VAConfigAttribRateControl,
                value: if stream.picture_qp {
                    enc::VA_RC_CQP
                } else {
                    rate_control_mode(settings.rate_control)
                },
            },
            ffi::VAConfigAttrib {
                type_: ffi::VAConfigAttribEncPackedHeaders,
                value: self.packed_headers,
            },
        ];
        let config = Config::new(&self.display, self.profile, self.entrypoint, &mut attribs)?;
        let (width, height) = (stream.coded_width, stream.coded_height);
        let b_frames = usize::try_from(stream.b_frames).unwrap_or(0);
        let references = usize::try_from(stream.max_references).unwrap_or(1);
        // The frame being encoded and the B pictures waiting.
        let inputs = Pool::new(
            &self.display,
            format,
            width,
            height,
            b_frames + 1 + SPARE_SURFACES,
        )?;
        // The references and the picture being encoded.
        let reconstructed = Pool::new(
            &self.display,
            format,
            width,
            height,
            references + 1 + SPARE_SURFACES,
        )?;
        let mut targets: Vec<ffi::VASurfaceID> = inputs
            .ids()
            .iter()
            .chain(reconstructed.ids())
            .copied()
            .collect();
        let context = Context::new(&self.display, config, width, height, &mut targets)?;
        // Room for the raw picture and a megabyte: a picture larger than
        // its samples is an overflow the coded buffer reports.
        let samples = u64::from(width) * u64::from(height)
            + u64::from(width) * u64::from(format.chroma_rows(height));
        let raw = usize::try_from(samples).unwrap_or(0) * format.bytes_per_sample();
        let coded_buffer_size = raw + CODED_BUFFER_SPARE;
        let coded_buffer = create_coded_buffer(&self.display, context.id, coded_buffer_size)?;
        let uploader = Uploader::new(
            &self.display,
            format,
            (settings.width, settings.height),
            (width, height),
        );
        let last = self.session.replace(Session {
            display: self.display.clone_ref(),
            context: Some(context),
            coded_buffer,
            coded_buffer_size,
            inputs,
            reconstructed,
            references: Vec::new(),
            uploader,
            b_frames: stream.b_frames,
            intra_period: stream.intra_period,
            picture_qp: stream.picture_qp,
            attempt: None,
            stage: Stage::New,
            quality: None,
            delay: Delay::none(),
        });
        // One whose context the driver lost: closed as a dropped encoder's is (module docs).
        keep_open(last);
        self.stalled = None;
        Ok(())
    }

    fn upload(&mut self, frame: &InputFrame<'_>) -> Result<Input, Error> {
        self.unstalled()?;
        let session = self.session.as_mut().ok_or_else(|| {
            Error::Unsupported("uploading before the stream is configured".into())
        })?;
        let surface = session.inputs.get()?;
        match session.uploader.upload(frame, &surface) {
            Ok(()) => Ok(Input::Lent(surface)),
            Err(Error::Stalled(what)) => {
                drop(surface);
                self.stall(&what, None, None);
                Err(Error::Stalled(what))
            }
            Err(error) => Err(error),
        }
    }

    fn encode(&mut self, input: &Input, p: &PictureParams<'_>) -> Result<Vec<u8>, Error> {
        self.unstalled()?;
        let session = self
            .session
            .as_mut()
            .ok_or_else(|| Error::Unsupported("encoding before the stream is configured".into()))?;
        // A picture coded again codes into its last try's surface, on the
        // same context: Mesa keeps its DPB by surface.
        let reconstructed = match session.attempt.take() {
            Some(surface) => surface,
            None => session.reconstructed.get()?,
        };
        let mut stage = session.stage;
        let coded = KEPT.code(self.display.path(), &mut stage, || {
            code_picture(
                &self.display,
                session,
                (self.packed_headers, self.quality_range, self.picture_qp),
                input,
                p,
                &reconstructed,
            )
        });
        session.stage = stage;
        match coded {
            Ok(coded) => {
                if let Some(session) = self.session.as_mut() {
                    session.attempt = Some(reconstructed);
                }
                Ok(coded)
            }
            Err(Error::Stalled(what)) => {
                self.stall(&what, Some(reconstructed), input.imported());
                Err(Error::Stalled(what))
            }
            Err(error) => Err(error),
        }
    }

    fn keep(&mut self, p: &PictureParams<'_>) {
        let Some(session) = self.session.as_mut() else {
            return;
        };
        let reconstructed = session.attempt.take();
        if let (Some(number), Some(reconstructed)) = (p.reference, reconstructed) {
            session.references.push((number, reconstructed));
        }
        session
            .references
            .retain(|(number, _)| p.retained.contains(number));
    }
}

/// Codes picture `p` of `input` into `reconstructed`, on `session`: its
/// parameter buffers, its quality level first and alone where it sends one
/// (module docs), its submission, and its coded buffer's bytes, waited for
/// by the frame's deadline (`super::super::wait`). `config` is the config's
/// packed header bits and quality range, and whose QP the driver codes an HEVC P picture at.
fn code_picture(
    display: &Display,
    session: &mut Session,
    config: (u32, Option<u32>, PictureQp),
    input: &Input,
    p: &PictureParams<'_>,
    reconstructed: &Lent,
) -> Result<Vec<u8>, Error> {
    let (packed_headers, quality_range, whose_qp) = config;
    let context = session.context()?.id;
    // The quality level's choices, where the picture sends its misc buffers (module docs): the
    // level the driver took for the same ask alone, else the ask's choices in turn.
    let misc = p.frame_type == FrameType::Idr || p.rate_control_changed;
    let kept = (session.quality)
        .filter(|quality| Some(quality.asked) == p.settings.quality_level)
        .and_then(|quality| quality.taken);
    let levels = match (misc, p.settings.quality_level, kept) {
        (true, Some(_), Some(taken)) => vec![taken],
        (true, Some(asked), None) => quality_choices(asked, quality_range),
        _ => Vec::new(),
    };
    let choices = (levels.iter())
        .map(|&level| {
            let quality = params::quality_level(level);
            Buffer::with_value(
                display,
                context,
                enc::VAEncMiscParameterBufferType,
                &quality,
            )
        })
        .collect::<Result<Vec<_>, Error>>()?;
    let surface_of = |number: u64| {
        session
            .references
            .iter()
            .find(|(n, _)| *n == number)
            .map(|(_, s)| s.id())
    };
    let stream = StreamParams {
        settings: p.settings,
        coded_width: 0,
        coded_height: 0,
        b_frames: session.b_frames,
        max_references: 0,
        intra_period: session.intra_period,
        picture_qp: session.picture_qp,
    };
    let mut out = Rendered {
        buffers: Vec::with_capacity(16),
        display,
        context,
    };
    let idr = p.frame_type == FrameType::Idr;
    match p.headers {
        Headers::H264 { sps, pps } => {
            if idr {
                let seq = params::h264_sequence(&stream, p.settings, sps);
                out.push(enc::VAEncSequenceParameterBufferType, &seq)?;
            }
            out.push_misc(p, session.picture_qp)?;
            let pic = params::h264_picture(
                p,
                pps,
                reconstructed.id(),
                session.coded_buffer,
                &surface_of,
            );
            out.push(enc::VAEncPictureParameterBufferType, &pic)?;
            out.push_packed(packed_headers, p)?;
            let slice = p.h264_slice.ok_or_else(|| {
                Error::Unsupported("an H.264 picture with no slice header".into())
            })?;
            let slice = params::h264_slice(p, sps, slice, &surface_of);
            out.push(enc::VAEncSliceParameterBufferType, &slice)?;
        }
        Headers::Hevc { sps, pps } => {
            let slice = p
                .hevc_slice
                .ok_or_else(|| Error::Unsupported("an HEVC picture with no slice header".into()))?;
            if idr {
                let seq = params::hevc_sequence(&stream, p.settings, sps);
                out.push(enc::VAEncSequenceParameterBufferType, &seq)?;
            }
            out.push_misc(p, session.picture_qp)?;
            let pic = params::hevc_picture(
                p,
                pps,
                slice,
                reconstructed.id(),
                session.coded_buffer,
                &surface_of,
            );
            let slice = params::hevc_slice(p, sps, slice, &surface_of);
            if let Some((pic, slice)) = picture_qp::ahead(whose_qp, &pic, &slice) {
                out.push(enc::VAEncPictureParameterBufferType, &pic)?;
                out.push(enc::VAEncSliceParameterBufferType, &slice)?;
            }
            out.push(enc::VAEncPictureParameterBufferType, &pic)?;
            out.push_packed(packed_headers, p)?;
            out.push(enc::VAEncSliceParameterBufferType, &slice)?;
        }
    }
    let buffers = out.buffers;
    let all: Vec<&Buffer<'_>> = buffers.iter().collect();
    let choice_refs: Vec<&Buffer<'_>> = choices.iter().collect();
    let taken = render_encode(
        display,
        session.context()?,
        input.id(),
        &choice_refs,
        &[&all],
    )?;
    if let (Some(asked), false) = (p.settings.quality_level, levels.is_empty()) {
        let taken = taken.and_then(|index| levels.get(index).copied());
        session.quality = Some(QualityLevel { asked, taken });
    }
    let deadline = wait::current(display);
    session.delay = video_delay::at(Point::EncodeWait);
    let coded = read_coded(display, session, deadline);
    drop(buffers);
    coded
}

/// A picture's buffers but its quality level's, in the order they are rendered.
struct Rendered<'a> {
    buffers: Vec<Buffer<'a>>,
    display: &'a Display,
    context: ffi::VAContextID,
}

impl Rendered<'_> {
    /// A buffer of type `ty` that holds `value`.
    fn push<T: Copy>(&mut self, ty: ffi::VABufferType, value: &T) -> Result<(), Error> {
        let buffer = Buffer::with_value(self.display, self.context, ty, value)?;
        self.buffers.push(buffer);
        Ok(())
    }

    /// The misc parameters: rate control, HRD and frame rate on IDR pictures
    /// and when they change, as libva's users send them; the quality level is
    /// rendered apart, first (module docs). Where the encoder picks each
    /// picture's QP, the driver's constant QP takes no rate control or HRD.
    fn push_misc(&mut self, p: &PictureParams<'_>, picture_qp: bool) -> Result<(), Error> {
        let (idr, changed) = (p.frame_type == FrameType::Idr, p.rate_control_changed);
        if !idr && !changed {
            return Ok(());
        }
        let ty = enc::VAEncMiscParameterBufferType;
        if !picture_qp {
            if let Some(rc) = params::rate_control(p.settings, changed && !idr) {
                self.push(ty, &rc)?;
            }
            if let Some(hrd) = params::hrd(p.settings) {
                self.push(ty, &hrd)?;
            }
        }
        self.push(ty, &params::frame_rate(p.settings))
    }

    /// The packed parameter sets and slice header, each a parameter buffer
    /// and a data buffer, for the kinds the config asked for.
    fn push_packed(&mut self, packed_headers: u32, p: &PictureParams<'_>) -> Result<(), Error> {
        for unit in (p.parameter_sets.iter()).chain(core::iter::once(p.slice_header)) {
            let (bit, kind) = match unit.kind {
                PackedKind::Sequence => (
                    enc::VA_ENC_PACKED_HEADER_SEQUENCE,
                    enc::VAEncPackedHeaderSequence,
                ),
                PackedKind::Picture => (
                    enc::VA_ENC_PACKED_HEADER_PICTURE,
                    enc::VAEncPackedHeaderPicture,
                ),
                PackedKind::Slice => (enc::VA_ENC_PACKED_HEADER_SLICE, enc::VAEncPackedHeaderSlice),
            };
            if packed_headers & bit == 0 {
                continue;
            }
            let parameter = enc::VAEncPackedHeaderParameterBuffer {
                type_: kind,
                bit_length: u32::try_from(unit.bits).unwrap_or(0),
                has_emulation_bytes: 1,
                ..enc::VAEncPackedHeaderParameterBuffer::default()
            };
            self.push(enc::VAEncPackedHeaderParameterBufferType, &parameter)?;
            let ty = enc::VAEncPackedHeaderDataBufferType;
            let data = Buffer::with_bytes(self.display, self.context, ty, &unit.data)?;
            self.buffers.push(data);
        }
        Ok(())
    }
}

/// An empty coded buffer of `size` bytes, which the session owns and
/// destroys after its context.
fn create_coded_buffer(
    display: &Display,
    context: ffi::VAContextID,
    size: usize,
) -> Result<ffi::VABufferID, Error> {
    let size =
        u32::try_from(size).map_err(|_| Error::Unsupported("a 4 GiB coded buffer".into()))?;
    let mut id = ffi::VA_INVALID_ID;
    check(
        "vaCreateBuffer",
        // SAFETY: a null `data` asks libva for an uninitialised store, as a
        // coded buffer is (va.h, vaCreateBuffer).
        display.call(|raw| unsafe {
            ffi::vaCreateBuffer(
                raw,
                context,
                enc::VAEncCodedBufferType,
                size,
                1,
                core::ptr::null_mut(),
                &mut id,
            )
        })?,
    )?;
    Ok(id)
}

/// The most segments read of one coded buffer: ours, far more than a
/// picture is written in, so that a list that loops ends.
const MOST_SEGMENTS: usize = 64;

/// Waits for `session`'s coded buffer until `deadline`, and copies its
/// segments out, to its size at most.
fn read_coded(display: &Display, session: &Session, deadline: MonoTime) -> Result<Vec<u8>, Error> {
    let (buffer, capacity) = (session.coded_buffer, session.coded_buffer_size);
    // A coded buffer of this display, with a picture ended into it.
    let work = Work::Buffer(buffer);
    let done = wait::wait_for_delayed(display, work, deadline, "an encode in time", session.delay);
    display.noted(session.context()?.era, done)?;
    let mut mapped: *mut core::ffi::c_void = core::ptr::null_mut();
    let answer = check(
        "vaMapBuffer",
        // SAFETY: mapping a coded buffer gives its first
        // VACodedBufferSegment (va.h, VACodedBufferSegment).
        display.call(|raw| unsafe { ffi::vaMapBuffer(raw, buffer, &mut mapped) })?,
    );
    if answer.is_err() {
        // Mesa answers so for a picture lost at a reset, which the kernel ends just before it
        // counts the reset (`super::super::reset`): the session's next call is to see it.
        let runtime = display.runtime();
        runtime.sleep_until(runtime.deadline_in(RESET_COUNTED));
    }
    answer?;
    let mut out = Vec::new();
    let mut status = 0;
    let mut segment = mapped.cast::<enc::VACodedBufferSegment>().cast_const();
    let mut result = Ok(());
    let mut segments = 0;
    // Past `capacity` the rest is not read: the overflow is refused below.
    while !segment.is_null() && out.len() <= capacity {
        segments += 1;
        if segments > MOST_SEGMENTS {
            result = Err(Error::Unsupported(format!(
                "a coded buffer of over {MOST_SEGMENTS} segments"
            )));
            break;
        }
        // SAFETY: the driver's segment list, valid while mapped.
        let s = unsafe { *segment };
        status |= s.status;
        if s.bit_offset != 0 {
            result = Err(Error::Unsupported(
                "a coded segment not starting on a byte".into(),
            ));
            break;
        }
        let size = usize::try_from(s.size).unwrap_or(0);
        if size > 0 && !s.buf.is_null() {
            // SAFETY: the segment's `size` bytes at `buf`, valid while
            // mapped.
            out.extend_from_slice(unsafe { core::slice::from_raw_parts(s.buf.cast::<u8>(), size) });
        }
        segment = s.next.cast::<enc::VACodedBufferSegment>().cast_const();
    }
    // SAFETY: mapped above, unmapped once, here.
    display.release(move |raw| unsafe {
        ffi::vaUnmapBuffer(raw, buffer);
    });
    result?;
    if status & enc::VA_CODED_BUF_STATUS_FRAME_SIZE_OVERFLOW != 0 || out.len() > capacity {
        return Err(Error::Unsupported(format!(
            "the picture overflowed its {capacity}-byte coded buffer"
        )));
    }
    if status & enc::VA_CODED_BUF_STATUS_BAD_BITSTREAM != 0 {
        return Err(Error::Unsupported(
            "the driver flagged a bad bitstream".into(),
        ));
    }
    // The wait for a picture lost with its context answers as for one that is done.
    match session.is_lost() {
        true => Err(Error::Lost),
        false => Ok(out),
    }
}
