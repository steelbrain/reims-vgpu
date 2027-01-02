//! The fake platform for unit tests (architecture 13.2). Only under `cfg(any(test, feature =
//! "testkit"))`.
//!
//! - [`platform::FakePlatform`]: every platform trait over small object models ([`objects`],
//!   [`impls`]), recording each call whose position is observable in a [`calllog::CallLog`],
//!   scripted by a [`script::Script`], and answering the free calls from the models;
//! - [`vm`], [`guest_ram`]: Mach VM with remap aliasing and maximum protection, and guest RAM,
//!   over real memory;
//! - [`clock::VirtualClock`]: virtual time for core's timed waits;
//! - [`threads`]: a thread recorder;
//! - [`capture`]: deaths and hangs caught in the test's own process; [`child`]: a test run again
//!   in a process of its own;
//! - [`logs`]: a capture of the `log` crate's lines.

// The testkit is outside core's production lint set.
#![allow(clippy::integer_division_remainder_used, clippy::mod_module_files)]
#![allow(clippy::disallowed_types)] // its threads are the fakes' (`clippy.toml`)

pub mod calllog;
pub mod capture;
pub mod child;
pub mod clock;
pub mod faults;
pub mod guest_ram;
pub mod impls;
#[cfg(target_os = "linux")]
pub mod loader;
pub mod logs;
pub mod objects;
pub mod owners;
pub mod platform;
pub mod script;
pub mod stages;
pub mod stand_in;
pub mod threads;
pub mod vm;

thread_local! {
    /// Whether this thread's cuts of a render pass take one that resolves, which the platform keeps
    /// whole ([`PassWhole::Resolves`](super::platform::command::PassWhole)), for a measurement and
    /// a test of what a cut of it would be.
    pub static CUT_RESOLVES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub use calllog::{Arg, Call, CallLog};
pub use clock::VirtualClock;
pub use guest_ram::GuestRam;
pub use objects::{
    CompleteOn, DeallocatorWatch, FakeVariant, Finished, Fk, Prepared, PreparedGrid, World, kind,
};
pub use platform::FakePlatform;
pub use script::{HeldCall, Script, Step};
pub use stages::FakeStages;
pub use stand_in::{Dispatch, StandIn};
