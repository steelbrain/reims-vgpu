//! NVIDIA's video: decode on NVDEC and encode on NVENC, over the CUDA
//! driver API, with nothing above them.
//!
//! The driver's libraries (libcuda, libnvcuvid, libnvidia-encode) are
//! loaded at run time, so that a host with no NVIDIA driver runs without
//! them: opening a GPU there fails, and nothing else does. Their
//! declarations are ours, checked against NVIDIA's headers on the test host
//! (`layout`'s test).
//!
//! - [`use_runtime`] hands the crate the threads and the clock it runs on.
//! - [`Gpu`] is a GPU and its CUDA context; [`devices`] lists the host's. [`OnDemand`] keeps one
//!   open only while a decoder or an encoder uses it.
//! - [`decode_capabilities`] and [`encoder_report`] say what NVDEC and
//!   NVENC answer.
//! - [`NvencEncoder`] encodes raw frames to H.264 or HEVC, from host bytes
//!   or from another API's device memory CUDA imported ([`ImportedBuffer`]).
//! - [`AnnexBDecoder`] decodes whole Annex B access units, one picture
//!   each, for a device that says where each picture goes, as the
//!   reims-graphics device's video does.
//!
//! Every `unsafe` block holds one operation and says why it is sound, and
//! every `unsafe fn` its contract (the lints below).

#![deny(
    clippy::undocumented_unsafe_blocks,
    clippy::multiple_unsafe_ops_per_block,
    clippy::missing_safety_doc
)]

mod annex_b;
mod copy_check;
mod cuda;
mod decode;
mod dl;
mod error;
mod external;
#[cfg(all(test, target_os = "linux"))]
mod layout;
mod nvdec;
mod nvenc;
mod on_demand;
mod probe;
mod room;
mod wait;
mod zero_copy;

pub use crate::dl::LoadError;
pub use annex_b::{
    AnnexBCodec, AnnexBDecoder, AnnexBPicture, Bitstreams, DevicePlane, MemoryPlane, ReadBack,
    ReadPlane, Unwritten,
};
pub use copy_check::{CheckPlane, copy_and_read_back};
#[cfg(any(test, feature = "testkit"))]
pub use cuda::context_is_active;
pub use cuda::{DeviceInfo, Gpu, GpuSelector};
pub use error::Error;
pub use external::ImportedBuffer;
#[cfg(any(test, feature = "testkit"))]
pub use nvdec::decode_capabilities_now;
pub use nvdec::{
    ChromaFormat, DecodeCapabilities, NvdecCodec, SurfaceFormat, decode_capabilities,
    kept_capabilities,
};
#[cfg(any(test, feature = "testkit"))]
pub use nvenc::REFUSE_REGISTRATIONS;
pub use nvenc::encoder::{
    Bitstream, DeviceFrame, EncodeParams, EncodeProfileSupport, NvencEncoder, Packet, PictureType,
    RawFrame, Tuning, codes_in_place, encode_profiles,
};
pub use nvenc::max_api_version;
pub use on_demand::{GpuSource, Lease, OnDemand};
pub use probe::{EncodeCodecReport, EncoderReport, encoder_report};
#[cfg(any(test, feature = "testkit"))]
pub use room::refused;
pub use wait::use_runtime;

/// The host's NVIDIA GPUs, as CUDA lists them; an error where the host has
/// no NVIDIA driver.
pub fn devices() -> Result<Vec<DeviceInfo>, Error> {
    cuda::Cuda::get()?.devices()
}

/// The address of a function of each of the driver's libraries a decode runs, libcuda and
/// libnvcuvid, that this process has loaded; loads none. They stay loaded until the process ends.
pub fn loaded_functions() -> Vec<usize> {
    let functions = [cuda::Cuda::loaded(), nvdec::Nvdec::loaded()];
    functions.into_iter().flatten().collect()
}
