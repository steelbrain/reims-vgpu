//! VA-API: decode, and encode where the driver has it, on the host's GPU
//! through libva alone, with no FFmpeg or other layer between, over the
//! codecs of [`crate::codec`].
//!
//! - The libva binding and the decoders on it: [`Display`],
//!   [`H264Decoder`], [`HevcDecoder`], [`Vp9Decoder`], [`Frame`].
//! - [`VideoEncoder`] runs [`crate::codec::encode`]'s encoders on VA-API.

#[cfg(target_os = "linux")]
#[cfg(any(test, feature = "testkit"))]
pub mod tested_node;
mod va;

#[cfg(windows)]
pub use va::DecoderCache;

pub use va::{AV1_PROFILE0, Av1Decoder, av1_decodes_ten_bit, av1_limits};

pub use va::{
    Capabilities, ConfigCapabilities, Display, Entrypoint, Error, Fourcc, Frame, FrameHold,
    GuestWrites, H264_MAX_MACROBLOCKS, H264Decoder, HevcDecoder, ImportWrite, ImportWrites,
    LoadError, PackedTarget, PlaneRows, Profile, ReadBack, ReadbackTimes, SurfaceCapabilities,
    proc_filter_name, range_extensions_decoders, rt_format_names,
};

/// What the paravirtual route checks a stream's start against: the profiles a decoder of it
/// decodes on.
pub use va::{h264_decoder_profiles, hevc_main_decoder};

/// A pool's surface on Windows, a shared Direct3D 12 texture, which a frame names
/// (`Frame::texture`).
#[cfg(windows)]
pub use va::SharedTexture;

/// On Windows, what names an adapter's GPU and its driver's version.
#[cfg(windows)]
pub use va::adapter_driver;
/// On Windows, why each Direct3D device the video holds on an adapter was removed, which a Vulkan
/// device's loss there asks.
#[cfg(windows)]
pub use va::removed_reasons;

/// On Windows, a picture's planes drawn from its shared texture into two textures of one plane
/// each, which another device imports (`PlaneDraw::draw`).
#[cfg(windows)]
pub use va::{DrawError, PlaneDraw, PlaneTargets, Waited, WaitedOn};

pub use va::{SPARE_FRAMES, Vp9Decoder, vp9_decoder};

pub use va::{
    TARGET_ALIGNMENT, Target, TargetChecks, TargetCodec, TargetFor, TargetFormat, TargetPlane,
    TargetShape, TargetTiling,
};

/// Memory a decode's target is imported over, laid out as the targets' check lays it.
#[cfg(all(unix, feature = "testkit"))]
pub use va::TargetMemory;

/// The tests' runtime with an exit gate, which the NVIDIA arm's tests run on too.
#[cfg(test)]
pub(crate) use va::gated;

pub use va::{
    EncoderCapabilities, EncoderSupport, Feature, HEVC_TRIAL, HevcBlockSizes, HevcFeatures,
    InputLayout, QualityLevel, VideoEncoder, encoder_support, hevc_to_try, hevc_trial,
};
