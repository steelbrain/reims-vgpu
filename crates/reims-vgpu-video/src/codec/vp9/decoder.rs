//! The decoding process above the compressed header: each sample's frames,
//! their headers against the state the frames before them left, the eight
//! reference slots, and which frames come out. What decodes a frame's
//! compressed header and tiles is an [`Accelerator`].

use std::sync::Arc;

use super::header::{self, CS_RGB, ColorConfig, FrameHeader, State};
use super::quant::{self, SegmentParams};
use super::superframe;
use super::{Error, config::VpCodecConfiguration};
use crate::core::backend::Chroma;

/// The largest side this decoder takes, past what any lab driver decodes
/// (8192 on the AMD cards and the 3090, 16384 on the Iris Xe) and far
/// below VP9's 65536: a frame past it is [`Error::TooLarge`] before an
/// accelerator sees it. Each accelerator holds frames to its driver's own
/// limits when it is configured.
pub const MAX_SIDE: u32 = 16384;

/// What an accelerator decodes a run of frames as: their profile, sample
/// format and size. A frame of another is decoded after a new
/// [`Accelerator::configure`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Format {
    /// `Profile`.
    pub profile: u8,
    /// `BitDepth`: 8, 10 or 12.
    pub bit_depth: u8,
    /// The chroma subsampling: 4:2:0 in profiles 0 and 2, 4:2:2 or 4:4:4 in 1 and 3.
    pub chroma: Chroma,
    /// `FrameWidth`.
    pub width: u32,
    /// `FrameHeight`.
    pub height: u32,
    /// The size to make a decoder for, at least the frame's on each side: that
    /// of the largest frames the stream is to have
    /// ([`Decoder::make_room_for`]).
    pub room: (u32, u32),
}

/// A frame in a reference slot, as an accelerator sees it.
pub struct Reference<'a, P> {
    /// Its picture.
    pub picture: &'a P,
    /// Its `FrameWidth`.
    pub width: u32,
    /// Its `FrameHeight`.
    pub height: u32,
}

/// What one frame's decode is given.
pub struct FrameParams<'a, P> {
    /// The frame's uncompressed header.
    pub header: &'a FrameHeader,
    /// Each segment's derived quantizer scales and filter levels.
    pub segments: &'a [SegmentParams; header::MAX_SEGMENTS],
    /// The eight reference slots, `None` where a slot holds no frame.
    pub references: [Option<Reference<'a, P>>; 8],
    /// The frame's bytes, the uncompressed header first.
    pub frame: &'a [u8],
}

/// What decodes a frame's compressed header and tiles: the hardware's
/// half of a stateless decoder.
pub trait Accelerator {
    /// A decoded frame's storage, such as a VA surface.
    type Picture;
    /// The accelerator's error, which carries this module's errors too.
    type Error: From<Error>;

    /// Prepares for frames of `format`: called before the first frame, and
    /// again before a frame of another format or size. Frames decoded
    /// before stay referenced by the slots that hold them.
    fn configure(&mut self, format: &Format) -> Result<(), Self::Error>;

    /// Lets go of a decoder whose late work the hardware is done with, as
    /// H.264's does ([`crate::codec::h264::Accelerator::renew`]): asked at a
    /// key frame, before which every slot is emptied then.
    fn renew(&mut self) -> bool {
        false
    }

    /// Storage for the frame about to decode, of the configured format.
    fn new_picture(&mut self) -> Result<Self::Picture, Self::Error>;

    /// Decodes one frame into `picture`.
    fn decode_frame(
        &mut self,
        picture: &Self::Picture,
        params: &FrameParams<'_, Self::Picture>,
    ) -> Result<(), Self::Error>;
}

/// A frame as the decoder emits it: each frame shown, in decode order,
/// which is VP9's display order.
pub struct Output<P> {
    /// The accelerator's picture holding the samples.
    pub picture: Arc<P>,
    /// The id the sample that carried the frame was decoded with.
    pub id: u64,
    /// Whether the frame is a key frame.
    pub key_frame: bool,
    /// Whether a slot holds it, for later frames to predict from: a frame
    /// that refreshes a slot, or one a slot shows.
    pub reference: bool,
    /// `FrameWidth` and `FrameHeight`.
    pub size: (u32, u32),
    /// `BitDepth`.
    pub bit_depth: u8,
    /// `color_range`.
    pub full_range: bool,
}

/// A frame a slot holds.
struct Slot<P> {
    picture: Arc<P>,
    key_frame: bool,
    width: u32,
    height: u32,
    color: header::ColorConfig,
}

/// A VP9 decoder over an [`Accelerator`], one sample (a frame or a
/// superframe) per call.
///
/// A sample that does not decode ends the stream there, as libvpx's decoder
/// asks for a resync: every slot is emptied, as the frames after it carry on
/// from the probabilities it left and from the slots it refreshed, and nothing
/// in them tells that it is missing. A frame that predicts from an empty slot
/// is [`Error::MissingReference`], until a key frame fills them.
pub struct Decoder<A: Accelerator> {
    accelerator: A,
    slots: [Option<Slot<A::Picture>>; 8],
    state: State,
    /// The format the accelerator is configured for.
    active: Option<Format>,
    /// The size its stream's frames come up to, where the caller knows it.
    room: (u32, u32),
    /// Whether a sample of more than one shown frame is refused
    /// ([`Self::refuse_layers`]).
    refuses_layers: bool,
}

impl<A: Accelerator> Decoder<A> {
    /// A decoder with no frame yet.
    pub fn new(accelerator: A) -> Self {
        Self {
            accelerator,
            slots: Default::default(),
            state: State::default(),
            active: None,
            room: (0, 0),
            refuses_layers: false,
        }
    }

    /// Has a sample that shows more than one frame, one of spatial layers,
    /// refused before any of it decodes, for hardware that does not decode an
    /// inter frame smaller than the one before it and does not say so.
    pub fn refuse_layers(&mut self) {
        self.refuses_layers = true;
    }

    /// Has the accelerator make room for frames of `width` by `height`, the
    /// size a container or a session gives the stream, from its next
    /// configuration on. A stream of spatial layers, a video call's, starts
    /// each sample with its smallest, from which the larger ones predict, and
    /// hardware keeps no references from a decoder to a larger one after it.
    pub fn make_room_for(&mut self, (width, height): (u32, u32)) {
        self.room = (width.min(MAX_SIDE), height.min(MAX_SIDE));
    }

    /// The accelerator.
    pub fn accelerator(&self) -> &A {
        &self.accelerator
    }

    /// The accelerator, to change its settings.
    pub fn accelerator_mut(&mut self) -> &mut A {
        &mut self.accelerator
    }

    /// Forgets every slot and the header's state, as for a seek: the next
    /// frame decodes only if it is a key frame.
    pub fn reset(&mut self) {
        self.slots = Default::default();
        self.state = State::default();
    }

    /// Decodes `sample`, a frame or a superframe, tagged `id`, and answers the
    /// last frame it shows: none for a sample of hidden frames alone. A sample
    /// of spatial layers holds the picture at each size, smallest first, each
    /// a shown frame, and is one picture, the largest, as libvpx's decoder
    /// answers it. A sample that fails empties every slot (the type's docs).
    pub fn decode(&mut self, sample: &[u8], id: u64) -> Result<Vec<Output<A::Picture>>, A::Error> {
        let decoded = self.decode_sample(sample, id);
        if decoded.is_err() {
            self.reset();
        }
        decoded
    }

    fn decode_sample(
        &mut self,
        sample: &[u8],
        id: u64,
    ) -> Result<Vec<Output<A::Picture>>, A::Error> {
        let frames = superframe::frames(sample)?;
        if self.refuses_layers {
            let shown: Vec<bool> = (frames.iter().copied())
                .map(header::is_shown)
                .collect::<Result<_, _>>()?;
            if shown.into_iter().filter(|&shown| shown).count() > 1 {
                return Err(Error::Unsupported("a sample of spatial layers here").into());
            }
        }
        let mut shown = None;
        for frame in frames {
            shown = self.decode_frame(frame, id)?.or(shown);
        }
        Ok(shown.into_iter().collect())
    }

    /// Decodes one frame, and answers it where it is shown.
    fn decode_frame(
        &mut self,
        frame: &[u8],
        id: u64,
    ) -> Result<Option<Output<A::Picture>>, A::Error> {
        let ref_sizes = self
            .slots
            .each_ref()
            .map(|slot| slot.as_ref().map(|s| (s.width, s.height)));
        let (header, state) = header::parse(frame, &self.state, &ref_sizes)?;
        if let Some(index) = header.show_existing_frame {
            let slot = self
                .slots
                .get(usize::from(index))
                .and_then(Option::as_ref)
                .ok_or(Error::MissingReference)?;
            return Ok(Some(Output {
                picture: Arc::clone(&slot.picture),
                id,
                key_frame: slot.key_frame,
                reference: true,
                size: (slot.width, slot.height),
                bit_depth: slot.color.bit_depth,
                full_range: slot.color.full_range,
            }));
        }
        let mut format = check_frame(&header)?;
        let (width, height) = self.room;
        format.room = (width.max(format.width), height.max(format.height));
        if !header.is_intra() {
            self.check_references(&header)?;
        }
        if header.key_frame && self.accelerator.renew() {
            self.active = None;
            self.slots = Default::default();
        }
        if self.active != Some(format) {
            self.active = None;
            self.accelerator.configure(&format)?;
            self.active = Some(format);
        }
        let picture = self.accelerator.new_picture()?;
        let segments = quant::segment_params(&header);
        let references = self.slots.each_ref().map(|slot| {
            slot.as_ref().map(|slot| Reference {
                picture: &*slot.picture,
                width: slot.width,
                height: slot.height,
            })
        });
        let params = FrameParams {
            header: &header,
            segments: &segments,
            references,
            frame,
        };
        self.accelerator.decode_frame(&picture, &params)?;
        self.state = state;
        let picture = Arc::new(picture);
        for (bit, slot) in self.slots.iter_mut().enumerate() {
            if (header.refresh_frame_flags >> bit) & 1 == 1 {
                *slot = Some(Slot {
                    picture: Arc::clone(&picture),
                    key_frame: header.key_frame,
                    width: header.width,
                    height: header.height,
                    color: header.color,
                });
            }
        }
        Ok(header.show_frame.then(|| Output {
            picture,
            id,
            key_frame: header.key_frame,
            reference: header.refresh_frame_flags != 0,
            size: (header.width, header.height),
            bit_depth: header.color.bit_depth,
            full_range: header.color.full_range,
        }))
    }

    /// An inter frame's three references: each slot holds a frame of the
    /// frame's bit depth and subsampling, and at least one a frame of a size
    /// it scales from (8.5.2.3: twice the frame's at most, a sixteenth at
    /// least), as libvpx and ffmpeg ask. The smallest of three spatial layers
    /// names the slot of the largest, four times its size, and no block of it
    /// predicts from there; the accelerators send such a slot as any, as
    /// ffmpeg's do.
    fn check_references(&self, header: &FrameHeader) -> Result<(), Error> {
        let mut scaled = false;
        for &index in &header.ref_frame_idx {
            let slot = self
                .slots
                .get(usize::from(index))
                .and_then(Option::as_ref)
                .ok_or(Error::MissingReference)?;
            let same_format = slot.color.bit_depth == header.color.bit_depth
                && slot.color.subsampling_x == header.color.subsampling_x
                && slot.color.subsampling_y == header.color.subsampling_y;
            let scales = |frame: u32, reference: u32| {
                u64::from(frame).saturating_mul(2) >= u64::from(reference)
                    && u64::from(frame) <= u64::from(reference).saturating_mul(16)
            };
            if !same_format {
                return Err(Error::BadReference);
            }
            scaled |= scales(header.width, slot.width) && scales(header.height, slot.height);
        }
        if scaled {
            Ok(())
        } else {
            Err(Error::BadReference)
        }
    }
}

/// A frame's format, where this decoder takes it ([`chroma_of`]), no side
/// past [`MAX_SIDE`].
fn check_frame(header: &FrameHeader) -> Result<Format, Error> {
    let color = &header.color;
    let chroma = chroma_of(header.profile, color)?;
    if header.width > MAX_SIDE || header.height > MAX_SIDE {
        return Err(Error::TooLarge);
    }
    Ok(Format {
        profile: header.profile,
        bit_depth: color.bit_depth,
        chroma,
        width: header.width,
        height: header.height,
        room: (header.width, header.height),
    })
}

/// The chroma format of a frame of `profile` in `color`, where this decoder takes it: 4:2:0 in
/// profiles 0 and 2, 4:2:2 and 4:4:4 in profiles 1 and 3, at the profile's depths (7.2.2: 8 bits
/// in 0 and 1, 10 or 12 in 2 and 3). An inter frame codes no depth and has that of the frames
/// before it, so one of another profile than theirs is refused here. 4:4:0 and the RGB colour space
/// are refused, as no format the guest takes holds them; so is 4:2:0 in profile 1 or 3, which
/// libvpx refuses too.
fn chroma_of(profile: u8, color: &ColorConfig) -> Result<Chroma, Error> {
    if color.color_space == CS_RGB {
        return Err(Error::Unsupported("VP9 in the RGB colour space"));
    }
    let chroma = match (color.subsampling_x, color.subsampling_y) {
        (true, true) => Chroma::Yuv420,
        (true, false) => Chroma::Yuv422,
        (false, false) => Chroma::Yuv444,
        (false, true) => return Err(Error::Unsupported("VP9 at 4:4:0")),
    };
    let odd = profile & 1 == 1;
    if odd == (chroma == Chroma::Yuv420) {
        return Err(Error::Unsupported(
            "VP9 of a chroma format its profile does not code",
        ));
    }
    if (profile >= 2) == (color.bit_depth == 8) {
        return Err(Error::Unsupported(
            "VP9 of a depth its profile does not code",
        ));
    }
    Ok(chroma)
}

/// Whether this decoder takes a stream of `config`'s record: profile 0 at 8
/// bits and profile 2 at 10 or 12, 4:2:0; profile 1 at 8 bits and profile 3 at
/// 10 or 12, 4:2:2 or 4:4:4, and not in the RGB colour space, which a record
/// names with `matrixCoefficients` 0 (Identity). A record cannot name 4:4:0,
/// which the stream's first frame shows. What a frame's own header says is
/// checked again at each frame.
pub fn check_supported(config: &VpCodecConfiguration) -> Result<(), Error> {
    let odd = config.profile & 1 == 1;
    if odd && config.matrix_coefficients == MC_IDENTITY {
        return Err(Error::Unsupported("VP9 in the RGB colour space"));
    }
    if config.chroma_subsampling > 3 {
        return Err(Error::Unsupported(
            "VP9 of a chroma subsampling vpcC does not name",
        ));
    }
    let depths_ok = match config.profile {
        0 | 1 => config.bit_depth == 8,
        2 | 3 => matches!(config.bit_depth, 10 | 12),
        _ => false,
    };
    if !depths_ok {
        return Err(Error::Unsupported(
            "VP9 of a profile or depth VP9 does not code",
        ));
    }
    if odd == config.is_4_2_0() {
        return Err(Error::Unsupported(
            "VP9 of a chroma format its profile does not code",
        ));
    }
    Ok(())
}

/// `matrixCoefficients` 0, Identity (ISO/IEC 23091-2): a record's RGB.
const MC_IDENTITY: u8 = 0;
