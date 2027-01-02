//! The library's Rust API (docs/api.md section 3): the reims-graphics device ([`GraphicsDevice`]),
//! which the C API (`reims-vgpu-c`) wraps one to one.
//!
//! A device is made from one config ([`GraphicsConfig`]) holding closures for its callbacks, and
//! answers a [`Result`] with what refused it ([`Error`]). It is generic over the platform with
//! [`DefaultPlatform`] as the default, so its forwarding is unit-tested on core's fake platform.
//! The platform is `RtPlatform`, over metal2vulkan-runtime, on the host's Vulkan driver on Linux
//! and Windows and on macOS on Mesa's KosmicKrisp; it draws the device's window into a swapchain of
//! its window, on macOS one over the window's `CAMetalLayer`.
//!
//! The library logs through the `log` crate: a Rust host installs its own logger.

// With the Vulkan platform, the proof that a window's presenter is `Send` (its swapchain, the
// swapchains it retired, and the runtime's types under them) nests deeper than rustc's default
// limit of 128 (E0275), as the C crate's does.
#![recursion_limit = "256"]
// Tests start threads of their own (`clippy.toml`).
#![cfg_attr(test, allow(clippy::disallowed_types))]

mod battery;
/// The unit tests' allocator, which counts a thread's allocations where a test asks.
#[cfg(test)]
mod counted;
#[cfg(test)]
#[global_allocator]
static ALLOCATOR: counted::Counted = counted::Counted;

mod cursor;
mod entry;
mod error;
#[cfg(all(windows, target_arch = "x86_64"))]
mod faults;
mod graphics;
mod helper;
mod memory;
pub mod platform;
mod polled;
mod pool;
mod refused;
/// A unit test's rt devices, let go of as the test's thread ends.
#[cfg(test)]
mod rt_test_end;
mod runs;
pub mod singleton;
mod snapshot_bytes;
mod trail;
mod video;
mod window;

pub use cursor::{CursorGlyph, CursorGlyphFn, CursorMoveFn, CursorShowFn};
pub use error::Error;
pub use graphics::gpu_check::run as check_gpu;
pub use graphics::{
    DisplayFrame, GraphicsCallbacks, GraphicsConfig, GraphicsDevice, GraphicsRaiseFn,
    GraphicsRouteDoorbellFn, GraphicsVideo, GraphicsVideoSession, GuestArch, GuestHoldFn,
    GuestSetsClockFn, LET_GO_BOUND, PlanePages, RegionMemory, ScanoutWrittenFn, VideoDecode,
    VideoPlane,
};
#[cfg(any(target_os = "linux", windows))]
pub use graphics::{VideoLanding, video_landing_check};
#[doc(hidden)]
pub use helper::helper_main;
pub use memory::{HostFile, MemoryFile, MemoryMap};
pub use platform::ApiPlatform;
pub use pool::{BLOCK_LEN, PIECE_ALIGN, PoolAddFn, PoolConfig, PoolRemoveFn, RELEASE_DELAY};
pub use refused::Refused;
pub use reims_vgpu_graphics::{DoorbellAt, RawDoorbell};
pub use reims_vgpu_vulkan::RtPlatform;
pub use snapshot_bytes::{SnapshotRead, SnapshotWrite};

/// The platform every handle is made on: `RtPlatform`, over metal2vulkan-runtime.
pub type DefaultPlatform = RtPlatform;
/// The shape a display's window keeps (`WindowConfig::shape`), why a ratio is none, and the
/// most pixels its step may be either way.
pub use reims_vgpu_window::geometry::{SHAPE_STEP_MAX, Shape, ShapeRefused};
pub use reims_vgpu_window::{
    BUTTON_EXTRA, BUTTON_LEFT, BUTTON_MIDDLE, BUTTON_RIGHT, BUTTON_SIDE, CloseFn, KeyFn,
    MomentumPhase, PointerFn, ResumeFn, ScrollEvent, ScrollFn, ScrollPhase, WindowCallbacks,
    WindowConfig,
};
