//! The reims-graphics device's video on the host: the codecs above the hardware, and the host's
//! video APIs under them, independent of the library and QEMU.
//!
//! - [`core`] is what the video code shares: the threads, clock and locks the host gives it, a
//!   guest surface's memory as a device reaches it, and its bounded waits on the hardware.
//! - [`codec`] is H.264's and HEVC's syntax and decoding processes above the slice data, and the
//!   encoders' portable half, in plain Rust.
//! - [`known_streams`] writes short H.264 and HEVC streams whose every decoded sample is known,
//!   which the checks of a host's decoder decode.
//! - [`library_pages`] reads the driver's libraries' code ahead of a decode.
//! - [`paravirt`] is VideoToolbox's paravirtual protocol, the host's side: the messages an arm64
//!   guest's VideoToolbox sends, and the host's answers.
//! - `vaapi` is VA-API through libva, and `nvidia` NVDEC and NVENC over the CUDA driver API, each
//!   with its libraries loaded at run time: Linux's, and `vaapi` Windows's too, over Mesa's
//!   VA-on-D3D12 driver.
//! - `mediafoundation` is the H.264 encoder of a GPU's driver on Windows, through Media
//!   Foundation.
//! - `videotoolbox` is VideoToolbox's hardware decoders on a Mac host, through its public C API.
//! - [`video_delay`] is the test-only delays at named points of the arms and the sessions, which
//!   tests and the `testkit` feature build, and no other build.

#[cfg(all(test, any(target_os = "linux", windows)))]
mod c_layout;
pub mod codec;
#[cfg(windows)]
mod com;
pub mod core;
#[cfg(any(target_os = "linux", windows))]
mod dl;
#[cfg(any(windows, all(test, target_os = "linux")))]
mod driver_order;
#[cfg(any(target_os = "linux", windows))]
#[cfg(any(test, feature = "testkit"))]
#[path = "../../reims-vgpu-vulkan/src/held_card.rs"]
#[allow(dead_code)] // The Vulkan crate's choice alone reads a card's IDs
mod held_card;
pub mod known_streams;
pub mod library_pages;
#[cfg(windows)]
pub mod mediafoundation;
#[cfg(any(target_os = "linux", windows))]
pub mod nvidia;
pub mod paravirt;
#[cfg(any(target_os = "linux", windows))]
pub mod vaapi;
pub mod video_delay;
#[cfg(target_os = "macos")]
pub mod videotoolbox;
