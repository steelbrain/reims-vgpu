//! VA-API through libva, with a binding of our own ([`ffi`]), and the
//! decoders on it. Linux only: lib.rs leaves this module out elsewhere.
//! libva is loaded at run time, not linked ([`libva`]), so a host without
//! it runs, and opens no display.
//!
//! Every `unsafe` block of the crate is here, each with the reason it is
//! sound, which the lints below hold it to; the binding's layouts and
//! constants are checked against libva's headers by `ffi`'s ignored tests.

#![deny(clippy::undocumented_unsafe_blocks, clippy::missing_safety_doc)]
// Windows makes no dma-buf: the module's dma-buf half is compiled out there where it names Unix's
// descriptors, and what is left of it, unused there, is let be.
#![cfg_attr(windows, allow(dead_code, unused_imports))]

mod av1;
mod buffer;
mod calls;
mod caps;
#[cfg(windows)]
mod d3d11;
#[cfg(windows)]
mod d3d12;
#[cfg(windows)]
mod decode_queue;
mod display;
#[cfg(unix)]
mod dma_buf;
mod encoder;
#[cfg(unix)]
mod fence;
mod ffi;
mod frame;
#[cfg(test)]
pub(crate) mod gated;
mod h264;
#[cfg(any(windows, test))]
mod held;
mod hevc;
#[cfg(unix)]
mod host_memory;
mod image;
mod import_check;
#[cfg(any(windows, test))]
mod kept_device;
mod learned;
mod libva;
#[cfg(any(windows, test))]
mod lifecycle;
mod main10_check;
mod readback;
#[cfg(windows)]
mod removed;
mod session;
#[cfg(test)]
#[cfg(unix)]
mod spin;
mod surface;
mod target;
mod target_check;
#[cfg(test)]
mod teardown;
mod vp9;
mod vpp_ffi;
mod wait;
mod zero_copy;

pub use av1::{
    AV1_PROFILE0, Av1Decoder, decodes_ten_bit as av1_decodes_ten_bit, limits as av1_limits,
};
pub use caps::{
    Capabilities, ConfigCapabilities, Entrypoint, Fourcc, Profile, SurfaceCapabilities,
    proc_filter_name, rt_format_names,
};
#[cfg(windows)]
pub use d3d11::{DrawError, PlaneDraw, PlaneTargets, Waited, WaitedOn};
#[cfg(windows)]
pub use d3d12::{SharedTexture, adapter_driver};
#[cfg(windows)]
pub use display::DecoderCache;
pub use display::{Display, Error};
pub use encoder::{
    EncoderCapabilities, EncoderSupport, Feature, HEVC_TRIAL, HevcBlockSizes, HevcFeatures,
    InputLayout, QualityLevel, VideoEncoder, encoder_support, hevc_to_try, hevc_trial,
};
pub use frame::{Frame, FrameHold, GuestWrites, PlaneRows, ReadBack};
pub use h264::{H264_MAX_MACROBLOCKS, H264Decoder, decoder_profiles as h264_decoder_profiles};
pub use hevc::{HevcDecoder, main_decoder as hevc_main_decoder, range_extensions_decoders};
pub use import_check::{ImportWrite, ImportWrites};
pub use libva::LoadError;
pub use readback::ReadbackTimes;
#[cfg(windows)]
pub use removed::removed_reasons;
pub use session::SPARE_FRAMES;
pub use target::{Target, TargetFor, TargetFormat, TargetPlane, TargetShape, TargetTiling};
#[cfg(all(unix, feature = "testkit"))]
pub use target_check::Laid as TargetMemory;
pub use target_check::{ALIGNMENT as TARGET_ALIGNMENT, TargetChecks, TargetCodec};
pub use vp9::{Vp9Decoder, vp9_decoder};
pub use zero_copy::PackedTarget;
