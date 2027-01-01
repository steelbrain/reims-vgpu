//! Encoding on VA-API's `EncSlice` entrypoint: H.264 and HEVC, with the
//! parameter sets and slice headers ours, as packed headers.
//! [`VideoEncoder`] is [`crate::codec::encode`]'s core over
//! [`accelerator::VaAccelerator`].
//!
//! A dropped encoder's session stays open until a later encoder on the
//! render node has coded a picture and is about to code its next, or that
//! picture again (`kept`'s docs). On radeonsi, an encode session begun on the VCN
//! after the last one was closed, with none open between, hangs the VCN at
//! its first picture, faulting on a write to an address not mapped, and the
//! kernel resets the ring, or the whole GPU where that fails. A pause of 3 s
//! after the close does not avoid it, nor does a display of the new
//! session's own while the process holds another display of the GPU, whose
//! address space it shares. Sessions never closed, or each closed once the
//! next has coded its first picture, do not hang. (Measured with a libva
//! program of our own, Mesa 26.2.6, Linux 7.3.1: the hang on a Radeon 780M
//! of Phoenix and one of Hawk Point, within 2 to 4 sessions; 40 sessions in
//! a row each way without it on the Phoenix one.) iHD (Iris Xe) codes 90
//! sessions in a row, each closed before the next.
//!
//! # Imported inputs
//!
//! An input imported for another device to write frames into
//! (`VideoEncoder::import_input`) is laid out as the driver lays out its
//! own input surfaces where those are in Intel's Y tiles or Tile4, and linear
//! otherwise (`VideoEncoder::input_layout`). iHD codes a frame from a linear
//! import differently from the same frame uploaded into a surface of its
//! own, and as the upload does from a Y-tiled import laid out as its own.
//! (Measured with a libva program of our own on an Iris Xe of Raptor Lake-P,
//! iHD 26.3.5: its own inputs are in Y tiles, `I915_FORMAT_MOD_Y_TILED`, in
//! one object, the luma plane at its first byte, the pitch the coded row's
//! bytes rounded up to 128, the chroma plane at the pitch times the coded
//! height rounded up to 32 rows, as at 384 and 86016 for 336x208 NV12. At
//! 320x192, 336x208, 640x360, 1280x720 and 1920x1080 in H.264 Constrained
//! Baseline, Main and High and HEVC Main and Main 10, 6 frames from a Y-tiled
//! import so laid out coded as their upload did, byte for byte, wherever the
//! upload coded the same bytes twice: everywhere but HEVC Main at 640x360
//! and 1920x1080, where two uploads differ too. Linear imports, at the row's
//! bytes rounded up to 64, 128 or 256 and the chroma plane right after the
//! coded rows, differed from the upload in H.264's P pictures at 640x360 and
//! smaller, and in every HEVC Main 10 picture, intra ones too; at the
//! driver's own pitch and offsets, in every H.264 picture at 1280x720 and
//! smaller; at a pitch not a multiple of 64, even in intra pictures. P010
//! samples are in the upper 10 bits: in the lower, the pictures came out
//! near blank.) A 4:2:2 encoder's input is one plane of Y210, and a 4:4:4
//! one's of XYUV or, at 10 bits, Y410, laid out as the driver lays out its
//! own input surface of the format where that is in Y tiles, from its first
//! byte, and linear otherwise; no frame of it is uploaded
//! (`surfaces`). radeonsi's own inputs are in AMD's 64 KiB swizzle, which no
//! import here declares; a linear import at rows 256 bytes apart codes as
//! its upload does there (a Radeon 780M, Mesa 26.2.6).
//!
//! Later Intel GPUs have Tile4 (`I915_FORMAT_MOD_4_TILED`) in the Y tiles'
//! place. By iHD 26.3.5's and gmmlib's sources it lays out its own NV12, P010
//! and Y210 surfaces in it on Meteor, Arrow, Lunar and Panther Lake and on
//! the Arc A and B cards, exports them under that modifier, takes an import
//! under it, and hands a linear import to the encoder as it is. An input
//! there is laid out in Tile4 as its own; no such GPU has run it. Where its
//! own are compressed, which it does only when told to, they have another
//! modifier, and the input is linear.

mod accelerator;
mod caps;
mod kept;
mod params;
mod picture_qp;
mod surfaces;
mod trial;

#[cfg(unix)]
use std::os::fd::BorrowedFd;
use std::sync::Arc;

pub use caps::{EncoderCapabilities, Feature, HevcBlockSizes, HevcFeatures};

use super::caps::{Entrypoint, Profile};
use super::display::{Display, Error};
use super::ffi::{self, encode as enc};
#[cfg(unix)]
use super::target::TargetPlane;
use super::target::{Target, TargetFormat, TargetShape, TargetTiling};
use super::target_check::ALIGNMENT as TARGET_ALIGNMENT;
use super::wait::{self, Deadline};
use crate::codec::encode::encoder::{DriverLimits, Encoder};
use crate::codec::encode::{
    self, Codec, Coded, EncoderSettings, FrameRate, InputFormat, InputFrame, RateControl,
    Unsupported, hevc,
};
pub use accelerator::QualityLevel;
use accelerator::{Input, VaAccelerator};
pub(crate) use picture_qp::PictureQp;
#[cfg(all(test, unix))]
pub(super) use picture_qp::learn as learn_picture_qp;
pub use trial::{HEVC_TRIAL, hevc_to_try, hevc_trial};

impl From<Unsupported> for Error {
    fn from(e: Unsupported) -> Self {
        Self::Unsupported(e.0)
    }
}

/// The VA profiles that encode a profile, best first: a Constrained
/// Baseline stream is within Main's and High's tools too.
fn va_profiles(profile: encode::Profile) -> &'static [Profile] {
    const CB: Profile = Profile(ffi::VAProfileH264ConstrainedBaseline);
    const MAIN: Profile = Profile(ffi::VAProfileH264Main);
    const HIGH: Profile = Profile(ffi::VAProfileH264High);
    const HEVC_MAIN: Profile = Profile(enc::VAProfileHEVCMain);
    const HEVC_MAIN10: Profile = Profile(enc::VAProfileHEVCMain10);
    const HEVC_MAIN422_10: Profile = Profile::HEVC_MAIN422_10;
    match profile {
        encode::Profile::H264ConstrainedBaseline => &[CB, MAIN, HIGH],
        encode::Profile::H264Main => &[MAIN, HIGH],
        encode::Profile::H264High => &[HIGH],
        encode::Profile::HevcMain => &[HEVC_MAIN],
        encode::Profile::HevcMain10 => &[HEVC_MAIN10],
        encode::Profile::HevcMain42210 => &[HEVC_MAIN422_10],
        encode::Profile::HevcMain444 => &[Profile::HEVC_MAIN444],
        encode::Profile::HevcMain44410 => &[Profile::HEVC_MAIN444_10],
    }
}

/// The encode entrypoints, full first, then low power.
const ENTRYPOINTS: [Entrypoint; 2] = [
    Entrypoint(enc::VAEntrypointEncSlice),
    Entrypoint(enc::VAEntrypointEncSliceLP),
];

/// The packed headers the encoder writes: parameter sets and slice
/// headers.
const PACKED_HEADERS: u32 = enc::VA_ENC_PACKED_HEADER_SEQUENCE
    | enc::VA_ENC_PACKED_HEADER_PICTURE
    | enc::VA_ENC_PACKED_HEADER_SLICE;

/// One profile the driver encodes, and its limits.
#[derive(Clone, Debug)]
pub struct EncoderSupport {
    /// The profile.
    pub profile: encode::Profile,
    /// The VA profile and entrypoint that encode it.
    pub capabilities: EncoderCapabilities,
    /// The largest picture.
    pub max_width: u32,
    /// The tallest picture.
    pub max_height: u32,
}

/// The driver's encoder for `profile`: the first VA profile and entrypoint
/// it has, with their attributes.
fn find(display: &Display, profile: encode::Profile) -> Result<Option<EncoderCapabilities>, Error> {
    for &va_profile in va_profiles(profile) {
        for entrypoint in ENTRYPOINTS {
            if let Some(caps) = EncoderCapabilities::query(display, va_profile, entrypoint)? {
                let rt = caps.rt_formats.unwrap_or(0);
                let wanted = surfaces::va_format(profile.input_format()).0;
                if rt & wanted != 0 {
                    return Ok(Some(caps));
                }
            }
        }
    }
    Ok(None)
}

/// The profiles the driver encodes, of those the encoders write. 4:2:2's and 4:4:4's frames
/// reach the encoder through an imported input alone (`encode_target`), never uploaded.
pub fn encoder_support(display: &Display) -> Vec<EncoderSupport> {
    [
        encode::Profile::H264ConstrainedBaseline,
        encode::Profile::H264Main,
        encode::Profile::H264High,
        encode::Profile::HevcMain,
        encode::Profile::HevcMain10,
        encode::Profile::HevcMain42210,
        encode::Profile::HevcMain444,
        encode::Profile::HevcMain44410,
    ]
    .into_iter()
    .filter_map(|profile| {
        let capabilities = find(display, profile).ok()??;
        let max_width = capabilities.max_width.unwrap_or(0);
        let max_height = capabilities.max_height.unwrap_or(0);
        Some(EncoderSupport {
            profile,
            capabilities,
            max_width,
            max_height,
        })
    })
    .collect()
}

/// HEVC's tools from the driver's features and block sizes: what it
/// requires, and what it allows that the encoder wants. A tool it requires
/// that the headers cannot say is refused.
fn hevc_tools(caps: &EncoderCapabilities) -> Result<hevc::Tools, Unsupported> {
    let features = caps
        .hevc_feature_set()
        .ok_or_else(|| Unsupported("the driver reports no HEVC features".into()))?;
    let sizes = caps
        .hevc_block_size_set()
        .ok_or_else(|| Unsupported("the driver reports no HEVC block sizes".into()))?;
    let required = [
        ("separate colour planes", features.separate_colour_planes),
        ("scaling lists", features.scaling_lists),
        ("PCM", features.pcm),
        ("temporal MVP", features.temporal_mvp),
        ("dependent slices", features.dependent_slices),
        ("sign data hiding", features.sign_data_hiding),
        ("weighted prediction", features.weighted_prediction),
        ("transquant bypass", features.transquant_bypass),
    ];
    for (name, feature) in required {
        if feature == Feature::Required {
            return Err(Unsupported(format!("the driver requires {name}")));
        }
    }
    Ok(hevc::Tools {
        log2_ctb_size: 3 + sizes.log2_max_coding_tree_block_size_minus3,
        log2_min_cb_size: 3 + sizes.log2_min_luma_coding_block_size_minus3,
        log2_min_tb_size: 2 + sizes.log2_min_luma_transform_block_size_minus2,
        log2_max_tb_size: 2 + sizes.log2_max_luma_transform_block_size_minus2,
        max_transform_hierarchy_depth_inter: sizes.max_max_transform_hierarchy_depth_inter,
        max_transform_hierarchy_depth_intra: sizes.max_max_transform_hierarchy_depth_intra,
        amp: features.amp.resolve(true),
        sao: features.sao.resolve(true),
        strong_intra_smoothing: features.strong_intra_smoothing.resolve(true),
        transform_skip: features.transform_skip.resolve(false),
        cu_qp_delta: features.cu_qp_delta.resolve(true),
        cu_qp_delta_required: features.cu_qp_delta == Feature::Required,
        constrained_intra_pred: features.constrained_intra_pred.resolve(false),
    })
}

fn limits(
    display: &Display,
    caps: &EncoderCapabilities,
    codec: Codec,
) -> Result<DriverLimits, Error> {
    let rc = caps.rate_control.unwrap_or(0);
    let (max_l0, max_l1) = caps.max_references();
    let surfaces = display.surface_capabilities(caps.profile, caps.entrypoint)?;
    Ok(DriverLimits {
        constant_qp: rc & enc::VA_RC_CQP != 0,
        constant_bit_rate: rc & enc::VA_RC_CBR != 0,
        variable_bit_rate: rc & enc::VA_RC_VBR != 0,
        quality_variable_bit_rate: rc & enc::VA_RC_QVBR != 0,
        max_l0,
        max_l1,
        // Intel's, which hangs the GPU at a P slice (docs/video/bugs.md, U48).
        both_lists: caps.entrypoint == Entrypoint(enc::VAEntrypointEncSliceLP),
        min_width: surfaces.min_width.unwrap_or(1),
        min_height: surfaces.min_height.unwrap_or(1),
        max_width: caps.max_width.or(surfaces.max_width).unwrap_or(u32::MAX),
        max_height: caps.max_height.or(surfaces.max_height).unwrap_or(u32::MAX),
        // va.h's add-on requirement on the surface size. radeonsi's UVD
        // encoder codes the size rounded up to it and keeps the SPS's
        // window, so the window must already cover the rounding.
        width_alignment: surfaces.alignment.map_or(1, |(width, _)| width),
        height_alignment: surfaces.alignment.map_or(1, |(_, height)| height),
        hevc_tools: match codec {
            Codec::Hevc => Some(hevc_tools(caps)?),
            Codec::H264 => None,
        },
    })
}

/// An H.264 or HEVC encoder on a VA display.
///
/// Frames go in in display order, as host-memory NV12 or P010 planes, or
/// written into an imported input (NV12, P010, Y210, XYUV or Y410);
/// samples come out in decode order, as length-prefixed NAL units with
/// their time stamps and sync flags, and the configuration record with the
/// first.
pub struct VideoEncoder {
    inner: Encoder<VaAccelerator>,
}

// Encoders move between threads: libva is thread-safe (va.h,
// "Multithreading Guide"), and each encoder is used through `&mut`.
const _: fn() = || {
    fn send<T: Send>() {}
    send::<VideoEncoder>();
};

impl VideoEncoder {
    /// An encoder for `settings`, refused with [`Error::Unsupported`] when
    /// the driver lacks the profile, size or rate control they ask for.
    pub fn new(display: &Display, settings: EncoderSettings) -> Result<Self, Error> {
        let picture_qp = match settings.profile.codec() {
            Codec::Hevc => picture_qp::learn(display, settings.profile),
            Codec::H264 => PictureQp::Own,
        };
        Self::made(display, settings, picture_qp)
    }

    /// [`Self::new`], on a driver known to code an HEVC picture at `picture_qp`.
    fn made(
        display: &Display,
        settings: EncoderSettings,
        picture_qp: PictureQp,
    ) -> Result<Self, Error> {
        let caps = find(display, settings.profile)?.ok_or_else(|| {
            Error::Unsupported(format!("the driver does not encode {:?}", settings.profile))
        })?;
        let limits = limits(display, &caps, settings.profile.codec())?;
        let packed = caps.packed_headers.unwrap_or(0) & PACKED_HEADERS;
        let accelerator = VaAccelerator::new(
            display,
            caps.profile,
            caps.entrypoint,
            packed,
            caps.quality_range,
            picture_qp,
        );
        Ok(Self {
            inner: Encoder::new(accelerator, settings, &limits)?,
        })
    }

    /// Encodes one frame, and returns each frame that comes out, in decode
    /// order, with its own result: none while it waits to be a B picture,
    /// several when it ends a run of them. `Err` is a frame not taken.
    pub fn encode(&mut self, frame: &InputFrame<'_>) -> Result<Vec<Coded<Error>>, Error> {
        // One deadline for the call's driver calls (`super::wait`).
        wait::by(&Deadline::default(), || self.inner.encode(frame))
    }

    /// [`Self::encode`] of `frame` in place of the last frame encoded, whose
    /// sample the caller drops: the same frame again, coded as the last one
    /// was, from the references it was coded from, at the QP the settings give
    /// now ([`Encoder::encode_in_place`]). `Err` is a frame not taken, after
    /// which the next frame is coded as an IDR picture.
    pub fn encode_in_place(&mut self, frame: &InputFrame<'_>) -> Result<Vec<Coded<Error>>, Error> {
        wait::by(&Deadline::default(), || self.inner.encode_in_place(frame))
    }

    /// Starts the stream again where the caller dropped the last frame's
    /// sample ([`Encoder::start_again`]): the next frame is coded as an IDR
    /// picture.
    pub fn start_again(&mut self) {
        self.inner.start_again();
    }

    /// Encodes the frames still waiting, and returns each with its own
    /// result. More frames may follow.
    pub fn flush(&mut self) -> Vec<Coded<Error>> {
        wait::by(&Deadline::default(), || self.inner.flush())
    }

    /// The configuration record (`avcC` or `hvcC`) of the parameter sets in
    /// use; the first sample carries it too.
    pub fn configuration(&self) -> Arc<[u8]> {
        self.inner.configuration()
    }

    /// The settings, with the changes made since.
    pub fn settings(&self) -> &EncoderSettings {
        self.inner.settings()
    }

    /// Changes the bitrate, or the QPs, from the next picture, within the
    /// same mode.
    pub fn set_rate_control(&mut self, rate_control: RateControl) -> Result<(), Error> {
        self.inner.set_rate_control(rate_control)
    }

    /// Changes the frame rate rate control expects, from the next picture.
    pub fn set_frame_rate(&mut self, frame_rate: FrameRate) -> Result<(), Error> {
        self.inner.set_frame_rate(frame_rate)
    }

    /// Changes the key-frame interval, in frames and in ticks, from the
    /// next frame.
    pub fn set_key_frame_interval(&mut self, frames: Option<u32>, duration: Option<i64>) {
        self.inner.set_key_frame_interval(frames, duration);
    }

    /// Says whether the P pictures from the next frame on are pictures no other
    /// predicts from ([`Encoder::set_disposable`]).
    pub fn set_disposable(&mut self, disposable: bool) {
        self.inner.set_disposable(disposable);
    }

    /// The size the hardware encodes before the SPS crops it.
    pub fn coded_size(&self) -> (u32, u32) {
        self.inner.coded_size()
    }

    /// B pictures in a run, 0 when frames keep their order.
    pub fn b_frames(&self) -> u32 {
        self.inner.b_frames()
    }

    /// The level the SPS says.
    pub fn level_idc(&self) -> u8 {
        self.inner.level_idc()
    }

    /// The VA profile and entrypoint in use.
    pub fn va_profile(&self) -> (Profile, Entrypoint) {
        let a = self.inner.accelerator();
        (a.profile(), a.entrypoint())
    }

    /// The `VA_ENC_PACKED_HEADER_*` bits the driver takes from us.
    pub fn packed_headers(&self) -> u32 {
        self.inner.accelerator().packed_headers()
    }

    /// The quality level the stream asked of the driver and the one it took, once its settings
    /// asked for one and a picture sent it: a level the driver refuses gives way to the nearest
    /// it takes (`accelerator`'s docs, "The quality level").
    pub fn quality_level(&self) -> Option<QualityLevel> {
        self.inner.accelerator().quality_level()
    }

    /// The shape of the encoder's input: its format, NV12, P010, or one of packed pixels for a
    /// stream that is not 4:2:0, and its coded size, which an imported input holds
    /// (`import_input`, on Unix).
    pub fn input_shape(&self) -> TargetShape {
        TargetShape {
            format: match self.settings().input_format() {
                InputFormat::Nv12 => TargetFormat::Nv12,
                InputFormat::P010 => TargetFormat::P010,
                InputFormat::P210 => TargetFormat::Y210,
                InputFormat::Nv24 => TargetFormat::Xyuv,
                InputFormat::P410 => TargetFormat::Y410,
            },
            coded: self.coded_size(),
        }
    }

    /// `dma_buf`, of `size` bytes, imported on the encoder's display as an input of
    /// [`Self::input_shape`] whose planes lie at `planes`, luma then chroma, as `tiling` lays them
    /// out, keeping `keep` while it lives ([`Target::import_as`]), for another device to write
    /// frames into and [`Self::encode_target`] to code. `Err` where the driver refuses the import,
    /// or the planes do not fit the dma-buf or the tiling. [`Self::input_layout`] says how to lay
    /// it out.
    #[cfg(unix)]
    pub fn import_input(
        &self,
        dma_buf: BorrowedFd<'_>,
        size: u64,
        planes: [TargetPlane; 2],
        tiling: TargetTiling,
        keep: Box<dyn Send + Sync>,
    ) -> Result<Target, Error> {
        let display = self.inner.accelerator().display();
        Target::import_as(
            display,
            dma_buf,
            size,
            self.input_shape(),
            planes,
            tiling,
            keep,
        )
    }

    /// How an input imported for the encoder ([`Self::import_input`]) lays out its planes (module
    /// docs, "Imported inputs"): as the driver lays out its own input surfaces, where it lays them
    /// out in Intel's Y tiles or Tile4; linear otherwise, at a pitch of the coded row's bytes rounded up to
    /// [`TARGET_ALIGNMENT`], the chroma plane right after the luma plane's coded rows. The driver's
    /// is read from a surface made as the encoder's are, exported and let go.
    #[cfg(unix)]
    pub fn input_layout(&self) -> InputLayout {
        let shape = self.input_shape();
        let display = self.inner.accelerator().display();
        driver_layout(display, self.settings().input_format(), shape)
            .unwrap_or_else(|| InputLayout::linear(shape))
    }

    /// [`Self::encode`] of the frame written into `input`, an import of the encoder's display of
    /// [`Self::input_shape`] (`import_input`, on Unix), whose whole coded size holds it: the
    /// picture's rows and columns, and the margin to the coded size filled as an upload fills it,
    /// its last column and row repeated. `frame`'s times, key-frame demand and tag are taken, and
    /// its planes are not read. The encoder reads `input` until the frame's samples come out:
    /// with no B pictures, before this returns. `Err` is a frame not taken: an input of another
    /// display or shape, or a time stamp that does not follow the last.
    pub fn encode_target(
        &mut self,
        input: &Target,
        frame: &InputFrame<'_>,
    ) -> Result<Vec<Coded<Error>>, Error> {
        let input = self.input_of(input)?;
        wait::by(&Deadline::default(), || {
            self.inner.encode_input(input, frame)
        })
    }

    /// [`Self::encode_in_place`] of the frame written into `input`, as
    /// [`Self::encode_target`] takes it.
    pub fn encode_target_in_place(
        &mut self,
        input: &Target,
        frame: &InputFrame<'_>,
    ) -> Result<Vec<Coded<Error>>, Error> {
        let input = match self.input_of(input) {
            Ok(input) => input,
            Err(error) => {
                self.inner.start_again();
                return Err(error);
            }
        };
        wait::by(&Deadline::default(), || {
            self.inner.encode_input_in_place(input, frame)
        })
    }

    /// `input` as the encoder takes it ([`Self::encode_target`]).
    fn input_of(&self, input: &Target) -> Result<Input, Error> {
        let shape = self.input_shape();
        if !input.is_on(self.inner.accelerator().display()) || input.shape() != shape {
            return Err(Error::Unsupported(format!(
                "an input of {:?} on {} for an encoder of {shape:?}",
                input.shape(),
                if input.is_on(self.inner.accelerator().display()) {
                    "its display"
                } else {
                    "another display"
                }
            )));
        }
        Ok(Input::Imported(input.clone()))
    }
}

/// How an input imported for an encoder lays out its planes in its memory, from the luma plane's
/// first byte (`VideoEncoder::input_layout`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InputLayout {
    /// How the planes' samples lie.
    pub tiling: TargetTiling,
    /// The bytes from one row of either plane to the next.
    pub pitch: u64,
    /// The chroma plane's first byte, from the luma plane's; for an input of one plane, of
    /// packed pixels, the end of its plane's rows.
    pub chroma_at: u64,
    /// The bytes the input's memory holds, from the luma plane's first byte: the planes' span,
    /// or the driver's own surface's where its planes are laid out as it lays them out.
    pub length: u64,
}

impl InputLayout {
    /// The linear layout of an input of `shape` (`VideoEncoder::input_layout`).
    pub fn linear(shape: TargetShape) -> InputLayout {
        let pitch = (u64::from(shape.coded.0) * shape.format.bytes_per_pixel())
            .next_multiple_of(TARGET_ALIGNMENT);
        let rows = u64::from(shape.coded.1);
        let chroma_rows = if shape.format.planes() == 1 {
            0
        } else {
            rows.div_ceil(2)
        };
        InputLayout {
            tiling: TargetTiling::Linear,
            pitch,
            chroma_at: pitch * rows,
            length: pitch * rows + pitch * chroma_rows,
        }
    }
}

/// The layout the driver gives an input surface of `format` and `shape`'s coded size, made as
/// the encoder's pool makes its own and exported, where an import can be laid out as it
/// ([`import_layout`]). `None` otherwise, and where the driver makes or exports none.
#[cfg(unix)]
fn driver_layout(
    display: &Display,
    format: InputFormat,
    shape: TargetShape,
) -> Option<InputLayout> {
    let (width, height) = shape.coded;
    let pool = surfaces::Pool::new(display, format, width, height, 1).ok()?;
    let id = *pool.ids().first()?;
    let planes = super::dma_buf::exported_planes(display, id, shape.format.planes()).ok()?;
    import_layout(shape, planes)
}

/// The layout of an import of `shape` laid out as a surface of the driver's own whose planes it
/// exported as `luma` and `chroma`, where that surface is in Intel's Y tiles or Tile4, by its
/// modifier, as an import in them is laid out (`Target::import_as`): both planes in one dma-buf at one pitch, the
/// luma plane from its first byte, the chroma plane a whole number of rows of tiles after it, at
/// least the coded height, and the dma-buf's bytes, taken as the layout's length, holding the
/// chroma plane's rows of tiles. An input of one plane, of packed pixels, is laid out so where
/// that plane is in tiles from its dma-buf's first byte, the dma-buf holding its coded rows of
/// tiles. `None` for any other surface.
#[cfg(unix)]
fn import_layout(
    shape: TargetShape,
    [luma, chroma]: [super::dma_buf::ExportedPlane; 2],
) -> Option<InputLayout> {
    use super::target::{Y_TILE_ROWS, Y_TILE_WIDTH};
    let tiling = TargetTiling::of_modifier(luma.modifier).filter(|t| *t != TargetTiling::Linear)?;
    let (width, height) = shape.coded;
    let pitch = luma.pitch;
    if shape.format.planes() == 1 {
        let end = pitch * u64::from(height).next_multiple_of(Y_TILE_ROWS);
        let tiled = luma.offset == 0
            && pitch.is_multiple_of(Y_TILE_WIDTH)
            && pitch >= u64::from(width) * shape.format.bytes_per_pixel()
            && luma.object_size >= end;
        return tiled.then_some(InputLayout {
            tiling,
            pitch,
            chroma_at: end,
            length: luma.object_size,
        });
    }
    let rows = chroma.offset.checked_div(pitch)?;
    let chroma_end = chroma.offset + pitch * (rows / 2).next_multiple_of(Y_TILE_ROWS);
    let tiled = chroma.modifier == luma.modifier
        && chroma.object == luma.object
        && luma.offset == 0
        && chroma.pitch == pitch
        && pitch.is_multiple_of(Y_TILE_WIDTH)
        && pitch >= u64::from(width) * shape.format.bytes_per_sample()
        && chroma.offset.is_multiple_of(pitch * Y_TILE_ROWS)
        && rows >= u64::from(height)
        && luma.object_size >= chroma_end;
    tiled.then_some(InputLayout {
        tiling,
        pitch,
        chroma_at: chroma.offset,
        length: luma.object_size,
    })
}

#[cfg(test)]
#[cfg(unix)]
mod tests {
    use super::*;
    use crate::codec::encode::{EncodedSample, Plane};
    use crate::vaapi::va::gated::GatedRuntime;

    /// The profiles the driver encodes whose frames are uploaded: 4:2:0's (`surfaces`).
    fn uploaded_profiles(display: &Display) -> Vec<encode::Profile> {
        (encoder_support(display).into_iter())
            .map(|s| s.profile)
            .filter(|p| p.input_format().is_420())
            .collect()
    }

    /// On the driver, 24 encoders made from one display one after another, each dropped before
    /// the next, the profiles the driver encodes from uploads in turn, code each of their 4
    /// frames: a dropped encoder's session is closed only once the next one has coded a picture
    /// (module docs). Passes with a note where the driver lists no encode entrypoint for such a
    /// profile (`encoder_support`, from `vaQueryConfigEntrypoints`).
    #[test]
    #[ignore = "needs a VA-API GPU: run on the VA-API host"]
    fn encoders_made_one_after_another_from_one_display_code_every_frame() {
        let node = crate::vaapi::tested_node::render_node();
        let display = Display::open(&node, Arc::new(GatedRuntime)).expect("a VA display");
        let profiles = uploaded_profiles(&display);
        if profiles.is_empty() {
            eprintln!(
                "{node}: not run: the driver lists no encode entrypoint for an uploaded profile"
            );
            return;
        }
        for made in 0..24 {
            let profile = profiles[made % profiles.len()];
            let samples = one_encoder(&display, profile, 4)
                .unwrap_or_else(|e| panic!("encoder {made} ({profile:?}): {e}"));
            assert_eq!(samples.len(), 4, "encoder {made} ({profile:?})");
        }
    }

    /// The samples of `frames` frames, each a ramp, coded by an encoder of `profile` made for
    /// them on `display`, 320x192, and dropped after them.
    fn one_encoder(
        display: &Display,
        profile: encode::Profile,
        frames: u64,
    ) -> Result<Vec<EncodedSample>, String> {
        let (width, height) = (320, 192);
        let settings = EncoderSettings::new(profile, width, height);
        let mut encoder = VideoEncoder::new(display, settings).map_err(|e| e.to_string())?;
        let row = width as usize * profile.input_format().bytes_per_sample();
        let luma: Vec<u8> = (0..row * height as usize).map(|i| (i / 7) as u8).collect();
        let chroma = vec![0x80; row * height as usize / 2];
        let mut coded = Vec::new();
        for id in 0..frames {
            let plane = |data| Plane {
                data,
                bytes_per_row: row,
            };
            let frame = InputFrame {
                planes: [plane(&luma), plane(&chroma)],
                pts: 3000 * id as i64,
                duration: 3000,
                force_key_frame: false,
                id,
            };
            let out = encoder.encode(&frame);
            coded.extend(out.map_err(|e| format!("frame {id}: {e}"))?);
        }
        coded.extend(encoder.flush());
        (coded.into_iter())
            .map(|c| c.map_err(|f| format!("frame {}: {:?}", f.id, f.error.map(|e| e.to_string()))))
            .collect()
    }

    /// `encoders` encoders of `profile` made one after another from `display`, each coding one
    /// frame and dropped: each codes its frame, and the sessions kept open stay within `kept`'s
    /// bound. An encoder whose first picture closed the kept ones coded it twice: the sizes,
    /// printed, show whether that changed it.
    fn one_picture_each(display: &Display, profile: encode::Profile, encoders: usize) {
        let mut sizes = Vec::new();
        for made in 0..encoders {
            let samples = one_encoder(display, profile, 1)
                .unwrap_or_else(|e| panic!("encoder {made} ({profile:?}): {e}"));
            assert_eq!(samples.len(), 1, "encoder {made} ({profile:?})");
            sizes.push(samples[0].data.len());
            let kept = accelerator::kept(display.path());
            assert!(kept <= kept::MOST_KEPT, "encoder {made}: {kept} kept open");
        }
        eprintln!("{profile:?}: the frame's bytes, by encoder: {sizes:?}");
    }

    /// The display of the next two tests, where RVG_ENCODE_SESSIONS asks for them: they pass with
    /// a note without it, as an engine that hangs takes the host's GPU with it, so the VA-API
    /// host's run of every ignored test leaves them out.
    fn asked_for_sessions() -> Option<Display> {
        if std::env::var_os("RVG_ENCODE_SESSIONS").is_none() {
            eprintln!("not run: may hang the video engine; RVG_ENCODE_SESSIONS=1 asks for it");
            return None;
        }
        let node = crate::vaapi::tested_node::render_node();
        let display = Display::open(&node, Arc::new(GatedRuntime)).expect("a VA display");
        if uploaded_profiles(&display).is_empty() {
            eprintln!("{node}: not run: the driver encodes no uploaded profile");
        }
        Some(display)
    }

    /// On the driver, 10 encoders of one picture each, of the first profile it encodes from
    /// uploads: one more than closes the kept sessions the first time, the least that shows
    /// whether an engine hangs after it (docs/video/bugs.md, U27), to run before the 60 of the
    /// next test.
    #[test]
    #[ignore = "may hang the GPU's video engine: run alone on a VA-API host with RVG_ENCODE_SESSIONS=1"]
    fn ten_encoders_of_one_picture_each_code_it() {
        let Some(display) = asked_for_sessions() else {
            return;
        };
        if let Some(&profile) = uploaded_profiles(&display).first() {
            one_picture_each(&display, profile, 10);
        }
    }

    /// On the driver, 60 encoders of one picture each, one after another from one display, of
    /// each profile it encodes from uploads, as an app's that makes one for each still.
    #[test]
    #[ignore = "may hang the GPU's video engine: run alone on a VA-API host with RVG_ENCODE_SESSIONS=1"]
    fn encoders_of_one_picture_each_code_it_and_do_not_pile_up() {
        let Some(display) = asked_for_sessions() else {
            return;
        };
        for profile in uploaded_profiles(&display) {
            one_picture_each(&display, profile, 60);
        }
    }

    /// On the driver, each profile it encodes from uploads, at 1920x1080 and at 1366x766: the
    /// SPS the driver wrote, as the samples' configuration record carries it, shows the asked
    /// rectangle to a decoder's parser, whatever coded size the driver rounds the picture to.
    /// radeonsi's UVD encoder (an RX 550) writes its own SPS of the size rounded up to what it
    /// states as `VASurfaceAttribAlignmentSize`, with the window it was given (docs/video,
    /// bugs.md, U3). Passes with a note where the driver lists no encode entrypoint for such a
    /// profile.
    #[test]
    #[ignore = "needs a VA-API GPU: run on the VA-API host"]
    fn the_sps_the_driver_writes_shows_the_asked_rectangle() {
        let node = crate::vaapi::tested_node::render_node();
        let display = Display::open(&node, Arc::new(GatedRuntime)).expect("a VA display");
        let profiles = uploaded_profiles(&display);
        if profiles.is_empty() {
            eprintln!(
                "{node}: not run: the driver lists no encode entrypoint for an uploaded profile"
            );
            return;
        }
        let mut wrong = Vec::new();
        for profile in profiles {
            for (width, height) in [(1920u32, 1080u32), (1366, 766)] {
                let at = format!("{profile:?} at {width}x{height}");
                let settings = EncoderSettings::new(profile, width, height);
                let mut encoder = VideoEncoder::new(&display, settings)
                    .unwrap_or_else(|e| panic!("{at}: an encoder: {e}"));
                let row = width as usize * profile.input_format().bytes_per_sample();
                let luma = vec![0x40; row * height as usize];
                let chroma = vec![0x80; row * height as usize / 2];
                let mut coded = Vec::new();
                for id in 0..2 {
                    let frame = InputFrame {
                        planes: [
                            Plane {
                                data: &luma,
                                bytes_per_row: row,
                            },
                            Plane {
                                data: &chroma,
                                bytes_per_row: row,
                            },
                        ],
                        pts: 3000 * id as i64,
                        duration: 3000,
                        force_key_frame: false,
                        id,
                    };
                    coded.extend(
                        (encoder.encode(&frame))
                            .unwrap_or_else(|e| panic!("{at}: frame {id}: {e}")),
                    );
                }
                coded.extend(encoder.flush());
                for c in coded {
                    if let Err(f) = c {
                        panic!("{at}: frame {}: {:?}", f.id, f.error.map(|e| e.to_string()));
                    }
                }
                let record = encoder.configuration();
                let shown = match profile.codec() {
                    Codec::Hevc => {
                        let config = crate::codec::hevc::hvcc::DecoderConfiguration::parse(&record)
                            .unwrap_or_else(|e| panic!("{at}: the record: {e}"));
                        let sps = (config.nal_units.iter())
                            .find(|unit| unit.first().is_some_and(|b| (b >> 1) & 0x3f == 33))
                            .unwrap_or_else(|| panic!("{at}: no SPS in the record"));
                        crate::codec::hevc::sps::Sps::parse(sps)
                            .unwrap_or_else(|e| panic!("{at}: the SPS: {e}"))
                            .crop_rect()
                    }
                    Codec::H264 => {
                        let config = crate::codec::h264::avcc::DecoderConfiguration::parse(&record)
                            .unwrap_or_else(|e| panic!("{at}: the record: {e}"));
                        let sps = (config.sequence_parameter_sets.first())
                            .unwrap_or_else(|| panic!("{at}: no SPS in the record"));
                        crate::codec::h264::sps::Sps::parse(sps)
                            .unwrap_or_else(|e| panic!("{at}: the SPS: {e}"))
                            .crop_rect()
                    }
                };
                eprintln!(
                    "{node}: {at}: coded {:?}, the driver's SPS shows {shown:?}",
                    encoder.coded_size()
                );
                if shown != (0, 0, width, height) {
                    wrong.push(format!("{at}: the driver's SPS shows {shown:?}"));
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Writes `plane`, `rows` rows of `row` bytes, into `bytes` from `at`, laid out as `layout`
    /// says, out to `coded_rows` rows of `coded_bytes`, as the upload fills its surface: each row
    /// past the plane's its last row, each byte past a row's its last `unit` (a sample, or a
    /// Cb/Cr pair) repeated.
    #[allow(clippy::too_many_arguments)]
    fn fill_as_uploaded(
        bytes: &mut [u8],
        at: usize,
        layout: InputLayout,
        plane: &[u8],
        (row, rows): (usize, usize),
        (coded_bytes, coded_rows): (usize, usize),
        unit: usize,
    ) {
        let pitch = layout.pitch;
        let mut put = |x: usize, y: usize, byte: u8| {
            let to = layout.tiling.byte_at(pitch, x as u64, y as u64);
            bytes[at + to as usize] = byte;
        };
        for r in 0..coded_rows {
            let from = &plane[r.min(rows - 1) * row..][..row];
            for x in 0..coded_bytes {
                let byte = if x < row {
                    from[x]
                } else {
                    from[row - unit + (x - row) % unit]
                };
                put(x, r, byte);
            }
        }
    }

    /// On the driver, for each profile it encodes from uploads, 6 frames of a moving 330x202 picture (a
    /// margin of columns and rows to the coded size) at a constant QP with no B pictures, written
    /// by the CPU into an input imported over host memory (`import_input`: a memfd made a dma-buf
    /// by udmabuf, laid out as `input_layout` says: in iHD's Y tiles, linear on radeonsi), its
    /// margin filled as an upload fills it, code as the same frames uploaded, byte for byte:
    /// two encoders of the same settings code them, one from host bytes, one from the import
    /// (`encode_target`), and every sample of the second is the first's. The one import holds
    /// each frame in turn, so no frame may wait as a B picture past the next one's write
    /// (`encode_target`'s docs). Passes with a note where the driver lists no encode entrypoint
    /// for such a profile (`encoder_support`, from `vaQueryConfigEntrypoints`).
    #[test]
    #[ignore = "needs a VA-API GPU: run on the VA-API host"]
    fn a_frame_in_an_imported_input_codes_as_its_upload_byte_for_byte() {
        use super::super::host_memory::HostMemory;

        let node = crate::vaapi::tested_node::render_node();
        let display = Display::open(&node, Arc::new(GatedRuntime)).expect("a VA display");
        let profiles = uploaded_profiles(&display);
        if profiles.is_empty() {
            eprintln!(
                "{node}: not run: the driver lists no encode entrypoint for an uploaded profile"
            );
            return;
        }
        let (width, height) = (330u32, 202u32);
        for profile in profiles {
            let mut settings = EncoderSettings::new(profile, width, height);
            settings.rate_control = RateControl::ConstantQp {
                intra: 26,
                predicted: 28,
                bidirectional: 30,
            };
            settings.allow_frame_reordering = false;
            let mut by_upload = VideoEncoder::new(&display, settings.clone())
                .unwrap_or_else(|e| panic!("{profile:?}: an encoder: {e}"));
            let mut by_import = VideoEncoder::new(&display, settings)
                .unwrap_or_else(|e| panic!("{profile:?}: an encoder: {e}"));
            let shape = by_import.input_shape();
            let sample = profile.input_format().bytes_per_sample();
            let (coded_width, coded_height) = (shape.coded.0 as usize, shape.coded.1 as usize);
            assert!(
                coded_width > width as usize && coded_height > height as usize,
                "{profile:?}: a coded size of {:?} leaves no margin",
                shape.coded
            );
            let layout = by_import.input_layout();
            eprintln!("{profile:?}: the input laid out as {layout:?}");
            let chroma_at = layout.chroma_at as usize;
            let mut memory = HostMemory::new(layout.length as usize)
                .unwrap_or_else(|e| panic!("host memory: {e}"));
            let planes = [
                TargetPlane {
                    offset: 0,
                    bytes_per_row: layout.pitch,
                },
                TargetPlane {
                    offset: layout.chroma_at,
                    bytes_per_row: layout.pitch,
                },
            ];
            let input = (by_import.import_input(
                memory.dma_buf_fd(),
                memory.len() as u64,
                planes,
                layout.tiling,
                Box::new(()),
            ))
            .unwrap_or_else(|e| panic!("{profile:?}: the import: {e}"));
            let (w, h) = (width as usize, height as usize);
            let row = w * sample;
            let (mut uploaded, mut imported) = (Vec::new(), Vec::new());
            for id in 0..6u64 {
                let value = |x: usize, y: usize, shift: usize| ((x + y + shift) % 220 + 16) as u16;
                let mut luma = Vec::with_capacity(row * h);
                let mut chroma = Vec::with_capacity(row * (h / 2));
                for y in 0..h {
                    for x in 0..w {
                        let v = value(x, y, id as usize * 4);
                        match sample {
                            2 => luma.extend_from_slice(&(v << 6).to_le_bytes()),
                            _ => luma.push(v as u8),
                        }
                    }
                }
                for y in 0..h / 2 {
                    for x in 0..w {
                        let v = 128 + value(x, y, id as usize) % 32;
                        match sample {
                            2 => chroma.extend_from_slice(&(v << 6).to_le_bytes()),
                            _ => chroma.push(v as u8),
                        }
                    }
                }
                let bytes = memory.bytes_mut();
                let coded_bytes = coded_width * sample;
                fill_as_uploaded(
                    bytes,
                    0,
                    layout,
                    &luma,
                    (row, h),
                    (coded_bytes, coded_height),
                    sample,
                );
                fill_as_uploaded(
                    bytes,
                    chroma_at,
                    layout,
                    &chroma,
                    (row, h / 2),
                    (coded_bytes, coded_height / 2),
                    sample * 2,
                );
                let frame = InputFrame {
                    planes: [
                        Plane {
                            data: &luma,
                            bytes_per_row: row,
                        },
                        Plane {
                            data: &chroma,
                            bytes_per_row: row,
                        },
                    ],
                    pts: 3000 * id as i64,
                    duration: 3000,
                    force_key_frame: false,
                    id,
                };
                uploaded.extend(
                    (by_upload.encode(&frame))
                        .unwrap_or_else(|e| panic!("{profile:?} frame {id}: the upload: {e}")),
                );
                imported.extend(
                    (by_import.encode_target(&input, &frame))
                        .unwrap_or_else(|e| panic!("{profile:?} frame {id}: the import: {e}")),
                );
            }
            uploaded.extend(by_upload.flush());
            imported.extend(by_import.flush());
            let data = |coded: Vec<Coded<Error>>| -> Vec<Vec<u8>> {
                (coded.into_iter())
                    .map(|c| {
                        c.unwrap_or_else(|f| panic!("{profile:?}: {:?}", f.error))
                            .data
                    })
                    .collect()
            };
            let (a, b) = (data(uploaded), data(imported));
            assert_eq!(a.len(), 6, "{profile:?}: samples");
            assert!(a == b, "{profile:?}: a sample of the import differs");
            eprintln!("{profile:?}: 6 frames from an import coded as uploaded");
        }
    }

    /// On a driver that encodes HEVC Main 4:2:2 10, Main 4:4:4 or Main 4:4:4 10, 6 frames of a moving
    /// 330x202 picture of each, written by the CPU into an input of packed pixels imported over host
    /// memory, laid out as `input_layout` says, as the GPU's repack writes it (reims-vgpu's
    /// `videoEncodeFillPacked`): each pixel's luma sample with its own Cb and Cr, or in Y210 its
    /// pair's Cb or Cr, the margin to the coded size its last column's and its last row. The stream
    /// says its profile, chroma format and depth, and the driver's own decoder gives back each frame
    /// within 40 dB of its source, luma and chroma. Passes with a note for each the driver does not
    /// encode.
    #[test]
    #[ignore = "needs a VA-API GPU: run on the VA-API host"]
    fn a_frame_in_an_input_of_packed_pixels_codes_a_stream_that_decodes_back() {
        let node = crate::vaapi::tested_node::render_node();
        let display = Display::open(&node, Arc::new(GatedRuntime)).expect("a VA display");
        for profile in [
            encode::Profile::HevcMain42210,
            encode::Profile::HevcMain444,
            encode::Profile::HevcMain44410,
        ] {
            if (encoder_support(&display).iter()).any(|s| s.profile == profile) {
                packed_frames_decode_back(&display, profile);
            } else {
                eprintln!("{node}: the driver encodes no {profile:?}");
            }
        }
    }

    fn packed_frames_decode_back(display: &Display, profile: encode::Profile) {
        use super::super::host_memory::HostMemory;
        use super::super::{HevcDecoder, PlaneRows};

        let (width, height) = (330usize, 202usize);
        let mut settings = EncoderSettings::new(profile, width as u32, height as u32);
        settings.rate_control = RateControl::ConstantQp {
            intra: 18,
            predicted: 20,
            bidirectional: 22,
        };
        settings.allow_frame_reordering = false;
        let mut encoder = VideoEncoder::new(display, settings)
            .unwrap_or_else(|e| panic!("{profile:?}: an encoder: {e}"));
        let shape = encoder.input_shape();
        let (coded_width, coded_height) = (shape.coded.0 as usize, shape.coded.1 as usize);
        let layout = encoder.input_layout();
        eprintln!("the {:?} input laid out as {layout:?}", shape.format);
        let mut memory =
            HostMemory::new(layout.length as usize).unwrap_or_else(|e| panic!("host memory: {e}"));
        let plane = TargetPlane {
            offset: 0,
            bytes_per_row: layout.pitch,
        };
        let input = (encoder.import_input(
            memory.dma_buf_fd(),
            memory.len() as u64,
            [plane, plane],
            layout.tiling,
            Box::new(()),
        ))
        .unwrap_or_else(|e| panic!("{profile:?}: the import: {e}"));
        // A frame's samples: luma at (x, y), and Cb (c 0) or Cr (c 1) of a pair of row y.
        let depth = u32::from(profile.bit_depth());
        let luma = |id: usize, x: usize, y: usize| {
            ((x * 3 + y * 2 + id * 8) % 800 + 64) as u32 >> (10 - depth)
        };
        let chroma = |id: usize, c: usize, pair: usize, y: usize| {
            ((pair * 5 + y + id * 4 + c * 300) % 600 + 200) as u32 >> (10 - depth)
        };
        // The input's word at (x, y) of its coded size.
        let word = |id: usize, x: usize, y: usize| {
            let (column, y) = (x.min(width - 1), y.min(height - 1));
            let (luma, chroma) = (luma(id, column, y), |c, pair| chroma(id, c, pair, y));
            match shape.format {
                // The margin repeats the last pair, each pixel of it its own Cb or Cr.
                TargetFormat::Y210 => {
                    let at = if x < width { x } else { width - 2 + x % 2 };
                    luma << 6 | chroma(at % 2, at / 2) << 22
                }
                TargetFormat::Xyuv => chroma(1, column) | chroma(0, column) << 8 | luma << 16,
                _ => chroma(0, column) | luma << 10 | chroma(1, column) << 20,
            }
        };
        let mut coded = Vec::new();
        for id in 0..6usize {
            let bytes = memory.bytes_mut();
            for row in 0..coded_height {
                for column in 0..coded_width {
                    for (b, byte) in word(id, column, row).to_le_bytes().into_iter().enumerate() {
                        let at = (column * 4 + b) as u64;
                        bytes[layout.tiling.byte_at(layout.pitch, at, row as u64) as usize] = byte;
                    }
                }
            }
            let none = Plane {
                data: &[],
                bytes_per_row: 0,
            };
            let frame = InputFrame {
                planes: [none, none],
                pts: 3000 * id as i64,
                duration: 3000,
                force_key_frame: false,
                id: id as u64,
            };
            coded.extend(
                (encoder.encode_target(&input, &frame))
                    .unwrap_or_else(|e| panic!("{profile:?}: frame {id}: {e}")),
            );
        }
        coded.extend(encoder.flush());
        let samples: Vec<_> = (coded.into_iter())
            .map(|c| c.unwrap_or_else(|f| panic!("frame {}: {:?}", f.id, f.error)))
            .collect();
        assert_eq!(samples.len(), 6, "{profile:?}: samples");
        let record = encoder.configuration();
        assert_eq!(record[1] & 0x1f, 4, "general_profile_idc");
        assert_eq!(record[16] & 3, profile.chroma_format_idc(), "chromaFormat");
        let deeper = profile.bit_depth() - 8;
        assert_eq!((record[17] & 7, record[18] & 7), (deeper, deeper), "depth");
        let mut decoder = HevcDecoder::new(display, &record[..])
            .unwrap_or_else(|e| panic!("the driver's decoder of the stream: {e}"));
        // A stream of the range extensions, whose packed pictures this reads back.
        decoder.lands_range_extensions();
        let mut frames = Vec::new();
        for sample in &samples {
            frames.extend(
                (decoder.decode(&sample.data, sample.id))
                    .unwrap_or_else(|e| panic!("the decode of frame {}: {e}", sample.id)),
            );
        }
        frames.extend(
            decoder
                .flush()
                .unwrap_or_else(|e| panic!("the decode's flush: {e}")),
        );
        assert_eq!(frames.len(), 6, "{profile:?}: frames decoded");
        let format = profile.input_format();
        let (sample, wide) = (
            format.bytes_per_sample(),
            format.chroma_samples(width as u32) as usize,
        );
        for (id, frame) in frames.iter().enumerate() {
            assert!(
                frame.is_packed() && frame.bit_depth() == depth,
                "{profile:?}: frame {id} in another format"
            );
            assert_eq!(
                (frame.width(), frame.height()),
                (width as u32, height as u32)
            );
            let (mut y, mut cbcr) = (
                vec![0u8; width * sample * height],
                vec![0u8; wide * sample * height],
            );
            let rows = |bytes, row_bytes| PlaneRows {
                bytes,
                bytes_per_row: row_bytes,
                rows: height,
                row_bytes,
            };
            (frame.read_back())
                .and_then(|read| {
                    read.copy_packed_into(
                        rows(&mut y, width * sample),
                        rows(&mut cbcr, wide * sample),
                    )
                })
                .unwrap_or_else(|e| panic!("frame {id}'s read: {e}"));
            let value = |plane: &[u8], i: usize| match sample {
                1 => u32::from(plane[i]),
                _ => u32::from(u16::from_le_bytes([plane[2 * i], plane[2 * i + 1]]) >> 6),
            };
            // PSNR at the stream's depth over each plane's samples.
            let psnr = |pairs: &mut dyn Iterator<Item = (u32, u32)>| {
                let (mut sum, mut n) = (0f64, 0f64);
                for (a, b) in pairs {
                    sum += (f64::from(a) - f64::from(b)).powi(2);
                    n += 1.0;
                }
                let peak = f64::from((1u32 << depth) - 1);
                10.0 * (peak.powi(2) / (sum / n).max(1e-9)).log10()
            };
            let luma_db = psnr(
                &mut (0..width * height).map(|i| (value(&y, i), luma(id, i % width, i / width))),
            );
            let chroma_db = psnr(&mut (0..wide * height).map(|i| {
                let (x, row) = (i % wide, i / wide);
                (value(&cbcr, i), chroma(id, x % 2, x / 2, row))
            }));
            eprintln!("{profile:?}: frame {id}: luma {luma_db:.1} dB, chroma {chroma_db:.1} dB");
            assert!(
                luma_db > 40.0 && chroma_db > 40.0,
                "{profile:?}: frame {id}: {luma_db} {chroma_db}"
            );
        }
    }

    /// The quality levels tried for an ask: the asked one, then the config's others by their
    /// distance from it, the better quality (the lower level) first at each distance; the asked
    /// one alone where the driver lists no range or the range does not hold it.
    #[test]
    fn a_quality_levels_choices_are_the_nearest_first_the_better_first_at_a_tie() {
        use super::accelerator::quality_choices;
        assert_eq!(quality_choices(2, Some(7)), [2, 1, 3, 4, 5, 6, 7]);
        assert_eq!(quality_choices(3, Some(7)), [3, 2, 4, 1, 5, 6, 7]);
        assert_eq!(quality_choices(6, Some(7)), [6, 5, 7, 4, 3, 2, 1]);
        assert_eq!(quality_choices(1, Some(1)), [1]);
        assert_eq!(quality_choices(2, None), [2]);
        assert_eq!(quality_choices(9, Some(7)), [9]);
    }

    /// On the driver, an HEVC Main stream asked at quality level 2, the level a guest's Quality
    /// of 0.9 maps to among 7: the level is rendered alone, first, and gives way to the nearest
    /// the driver takes where it refuses it (`accelerator`'s docs, "The quality level"). 6 frames
    /// of a moving 330x202 picture, uploaded, at a constant QP with no B pictures, code at the
    /// level taken into a stream the driver's own decoder gives back within 40 dB of luma. Passes
    /// with a note where the driver encodes no HEVC Main.
    #[test]
    #[ignore = "needs a VA-API GPU: run on the VA-API host"]
    fn an_hevc_stream_asked_at_a_refused_quality_level_codes_at_the_nearest_taken() {
        use super::super::{HevcDecoder, PlaneRows};

        let node = crate::vaapi::tested_node::render_node();
        let display = Display::open(&node, Arc::new(GatedRuntime)).expect("a VA display");
        let profile = encode::Profile::HevcMain;
        if !(encoder_support(&display).iter()).any(|s| s.profile == profile) {
            eprintln!("{node}: the driver encodes no HEVC Main");
            return;
        }
        let (width, height) = (330usize, 202usize);
        let mut settings = EncoderSettings::new(profile, width as u32, height as u32);
        settings.rate_control = RateControl::ConstantQp {
            intra: 18,
            predicted: 20,
            bidirectional: 22,
        };
        settings.allow_frame_reordering = false;
        settings.quality_level = Some(2);
        let mut encoder =
            VideoEncoder::new(&display, settings).unwrap_or_else(|e| panic!("an encoder: {e}"));
        let luma = |id: usize, x: usize, y: usize| ((x * 3 + y * 2 + id * 8) % 200 + 16) as u8;
        let chroma = |id: usize, c: usize, x: usize, y: usize| {
            ((x * 5 + y + id * 4 + c * 60) % 160 + 48) as u8
        };
        let mut coded = Vec::new();
        for id in 0..6usize {
            let y: Vec<u8> = (0..width * height)
                .map(|i| luma(id, i % width, i / width))
                .collect();
            let uv: Vec<u8> = (0..width * (height / 2))
                .map(|i| chroma(id, i % 2, (i % width) / 2, i / width))
                .collect();
            let frame = InputFrame {
                planes: [
                    Plane {
                        data: &y,
                        bytes_per_row: width,
                    },
                    Plane {
                        data: &uv,
                        bytes_per_row: width,
                    },
                ],
                pts: 3000 * id as i64,
                duration: 3000,
                force_key_frame: false,
                id: id as u64,
            };
            coded.extend((encoder.encode(&frame)).unwrap_or_else(|e| panic!("frame {id}: {e}")));
        }
        coded.extend(encoder.flush());
        let samples: Vec<_> = (coded.into_iter())
            .map(|c| c.unwrap_or_else(|f| panic!("frame {}: {:?}", f.id, f.error)))
            .collect();
        assert_eq!(samples.len(), 6, "samples");
        let quality = encoder.quality_level().expect("the quality level sent");
        eprintln!(
            "{node}: quality level asked {}, taken {:?}",
            quality.asked, quality.taken
        );
        assert_eq!(quality.asked, 2);
        assert!(quality.taken.is_some(), "the driver took no level");
        let record = encoder.configuration();
        let mut decoder = HevcDecoder::new(&display, &record[..])
            .unwrap_or_else(|e| panic!("the driver's decoder of the stream: {e}"));
        let mut frames = Vec::new();
        for sample in &samples {
            frames.extend(
                (decoder.decode(&sample.data, sample.id))
                    .unwrap_or_else(|e| panic!("the decode of frame {}: {e}", sample.id)),
            );
        }
        frames.extend(
            decoder
                .flush()
                .unwrap_or_else(|e| panic!("the decode's flush: {e}")),
        );
        assert_eq!(frames.len(), 6, "frames decoded");
        for (id, frame) in frames.iter().enumerate() {
            let (mut y, mut uv) = (vec![0u8; width * height], vec![0u8; width * height / 2]);
            (frame.read_back())
                .and_then(|read| {
                    read.copy_into(
                        PlaneRows {
                            bytes: &mut y,
                            bytes_per_row: width,
                            rows: height,
                            row_bytes: width,
                        },
                        PlaneRows {
                            bytes: &mut uv,
                            bytes_per_row: width,
                            rows: height / 2,
                            row_bytes: width,
                        },
                    )
                })
                .unwrap_or_else(|e| panic!("frame {id}'s read: {e}"));
            let (mut sum, mut n) = (0f64, 0f64);
            for (i, &sample) in y.iter().enumerate() {
                let source = luma(id, i % width, i / width);
                sum += (f64::from(sample) - f64::from(source)).powi(2);
                n += 1.0;
            }
            let luma_db = 10.0 * (255f64.powi(2) / (sum / n).max(1e-9)).log10();
            eprintln!("frame {id}: luma {luma_db:.1} dB");
            assert!(luma_db > 40.0, "frame {id}: {luma_db}");
        }
    }

    /// On the driver, where it encodes HEVC Main from uploads, pictures of encoders that live at
    /// once decode in one stream as in their own
    /// ([`crate::codec::hevc::place::tests::placed_pictures_decode_as_in_their_own`]). Passes with
    /// a note where the driver lists no encode entrypoint for it.
    #[test]
    #[ignore = "needs a VA-API GPU: run on the VA-API host"]
    fn pictures_placed_in_one_stream_decode_as_in_their_own() {
        placed_in_one_stream(encode::Profile::HevcMain);
    }

    /// As above in Main 10. In a process of its own, as no encoder of a process is to begin once
    /// others ended and decoders ran between (docs/video/bugs.md, U27).
    #[test]
    #[ignore = "needs a VA-API GPU: run on the VA-API host"]
    fn main_10_pictures_placed_in_one_stream_decode_as_in_their_own() {
        placed_in_one_stream(encode::Profile::HevcMain10);
    }

    fn placed_in_one_stream(profile: encode::Profile) {
        use super::super::{HevcDecoder, PlaneRows};
        use crate::codec::hevc::place::tests::placed_pictures_decode_as_in_their_own;

        let node = crate::vaapi::tested_node::render_node();
        let display = Display::open(&node, Arc::new(GatedRuntime)).expect("a VA display");
        let mut profiles = uploaded_profiles(&display);
        profiles.retain(|&p| p == profile);
        if profiles.is_empty() {
            eprintln!("{node}: not run: the driver encodes no {profile:?} from uploads");
        }
        for profile in profiles {
            let mut settings = EncoderSettings::new(profile, 640, 360);
            settings.rate_control = RateControl::at_qp(26);
            let mut encoders = [(); 3]
                .map(|()| VideoEncoder::new(&display, settings.clone()).expect("an encoder"));
            let coded = |turn: usize, frame: &InputFrame<'_>, qp| {
                let encoder = &mut encoders[turn];
                (encoder.set_rate_control(RateControl::at_qp(qp))).expect("a QP");
                let coded = encoder.encode(frame).expect("a frame taken").pop();
                let sample = coded.expect("a picture").expect("a sample");
                (sample.data, sample.configuration)
            };
            let decoded = |record: &[u8], samples: &[Vec<u8>]| {
                let mut decoder = HevcDecoder::new(&display, record).expect("a decoder");
                let mut frames = Vec::new();
                for (id, sample) in (0..).zip(samples) {
                    frames.extend(decoder.decode(sample, id).expect("a decode"));
                }
                frames.extend(decoder.flush().expect("a flush"));
                let row = 640 * profile.input_format().bytes_per_sample();
                (frames.iter())
                    .map(|frame| {
                        let mut bytes = vec![0; row * 540];
                        let (luma, chroma) = bytes.split_at_mut(row * 360);
                        let [luma, chroma] =
                            [(luma, 360), (chroma, 180)].map(|(bytes, rows)| PlaneRows {
                                bytes,
                                bytes_per_row: row,
                                rows,
                                row_bytes: row,
                            });
                        (frame.read_back())
                            .and_then(|read| read.copy_into(luma, chroma))
                            .expect("a picture's samples");
                        bytes
                    })
                    .collect()
            };
            placed_pictures_decode_as_in_their_own(&settings, coded, decoded);
            eprintln!("{node}: {profile:?}: the pictures decode alike");
        }
    }

    /// A surface of the driver's own in Intel's Y tiles or Tile4 is what an import is laid out as,
    /// by its modifier: iHD's NV12 of 336x208 and Y210 of 1920x1080. One in another layout is
    /// not: linear, in AMD's swizzle, in Tile4 compressed (Meteor Lake's), or its planes in two.
    #[test]
    fn an_import_is_laid_out_as_the_drivers_own_surface_in_intels_tiles() {
        use crate::vaapi::va::dma_buf::ExportedPlane;
        const Y: u64 = 0x0100_0000_0000_0002;
        const TILE4: u64 = 0x0100_0000_0000_0009;
        let plane = |modifier, object_size, offset, pitch| ExportedPlane {
            object: 0,
            object_size,
            modifier,
            offset,
            pitch,
        };
        let nv12 = TargetShape {
            format: TargetFormat::Nv12,
            coded: (336, 208),
        };
        let y210 = TargetShape {
            format: TargetFormat::Y210,
            coded: (1920, 1080),
        };
        let two = |m| [plane(m, 135_168, 0, 384), plane(m, 135_168, 86_016, 384)];
        for (modifier, tiling) in [(Y, TargetTiling::IntelY), (TILE4, TargetTiling::IntelTile4)] {
            let laid = InputLayout {
                tiling,
                pitch: 384,
                chroma_at: 86_016,
                length: 135_168,
            };
            assert_eq!(import_layout(nv12, two(modifier)), Some(laid));
            let one = plane(modifier, 8_355_840, 0, 7680);
            let laid = InputLayout {
                tiling,
                pitch: 7680,
                chroma_at: 8_355_840,
                length: 8_355_840,
            };
            assert_eq!(import_layout(y210, [one; 2]), Some(laid));
        }
        for other in [0, 0x0200_0000_1040_1b04, 0x0100_0000_0000_000e] {
            assert_eq!(import_layout(nv12, two(other)), None, "{other:#x}");
        }
        assert_eq!(import_layout(nv12, [two(Y)[0], two(TILE4)[1]]), None);
    }

    #[test]
    fn a_linear_input_is_laid_out_at_rows_of_256_bytes_its_chroma_plane_after_the_coded_rows() {
        let shape = |format, coded| TargetShape { format, coded };
        assert_eq!(
            InputLayout::linear(shape(TargetFormat::Nv12, (336, 208))),
            InputLayout {
                tiling: TargetTiling::Linear,
                pitch: 512,
                chroma_at: 512 * 208,
                length: 512 * (208 + 104),
            }
        );
        assert_eq!(
            InputLayout::linear(shape(TargetFormat::P010, (1920, 1081))),
            InputLayout {
                tiling: TargetTiling::Linear,
                pitch: 3840,
                chroma_at: 3840 * 1081,
                length: 3840 * (1081 + 541),
            }
        );
        // Y210: one plane of 4 bytes a pixel.
        assert_eq!(
            InputLayout::linear(shape(TargetFormat::Y210, (1920, 1080))),
            InputLayout {
                tiling: TargetTiling::Linear,
                pitch: 7680,
                chroma_at: 7680 * 1080,
                length: 7680 * 1080,
            }
        );
    }

    /// An input of another shape is not taken: a frame for an encoder of 330x202 is refused from
    /// an import of 320x192's coded size. Passes with a note where the driver lists no encode
    /// entrypoint for an NV12 profile (`encoder_support`, from `vaQueryConfigEntrypoints`).
    #[test]
    #[ignore = "needs a VA-API GPU: run on the VA-API host"]
    fn an_input_of_another_shape_is_refused() {
        use super::super::host_memory::HostMemory;

        let node = crate::vaapi::tested_node::render_node();
        let display = Display::open(&node, Arc::new(GatedRuntime)).expect("a VA display");
        let support = (encoder_support(&display).into_iter())
            .find(|s| s.profile.input_format() == InputFormat::Nv12);
        let Some(support) = support else {
            eprintln!("{node}: not run: the driver lists no encode entrypoint for an NV12 profile");
            return;
        };
        let small = VideoEncoder::new(&display, EncoderSettings::new(support.profile, 320, 192))
            .expect("an encoder");
        let mut large =
            VideoEncoder::new(&display, EncoderSettings::new(support.profile, 330, 202))
                .expect("an encoder");
        let (coded_width, coded_height) = small.coded_size();
        let pitch = u64::from(coded_width).next_multiple_of(256);
        let chroma_at = pitch * u64::from(coded_height);
        let memory = HostMemory::new((chroma_at + pitch * u64::from(coded_height) / 2) as usize)
            .expect("host memory");
        let planes = [
            TargetPlane {
                offset: 0,
                bytes_per_row: pitch,
            },
            TargetPlane {
                offset: chroma_at,
                bytes_per_row: pitch,
            },
        ];
        let input = (small.import_input(
            memory.dma_buf_fd(),
            memory.len() as u64,
            planes,
            TargetTiling::Linear,
            Box::new(()),
        ))
        .expect("the import");
        let none = Plane {
            data: &[],
            bytes_per_row: 0,
        };
        let frame = InputFrame {
            planes: [none, none],
            pts: 0,
            duration: 3000,
            force_key_frame: false,
            id: 0,
        };
        let refused = large.encode_target(&input, &frame);
        assert!(
            matches!(refused, Err(Error::Unsupported(_))),
            "{:?}",
            refused.map(|c| c.len())
        );
    }
}
