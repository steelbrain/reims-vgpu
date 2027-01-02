//! The reims-graphics device (PCI 1234:5247), the GPU x86-64 macOS guests drive through our own
//! kexts and Metal bundle (`docs/graphics-kext/design.md`): its wire format and its host side.
//! `reims-vgpu` decodes the Metal calls the guest sends over it and runs them on the platform.
//!
//! - [`wire`] is the format the guest and the host share: the registers, the region's layout,
//!   the rings and the control commands and events. cbindgen writes it into
//!   `include/reims_graphics_wire.h`, which the guest's kext and option ROM include.
//! - [`ops`] is the command-buffer op stream in that format: the `COMMAND_BUFFER` message and the
//!   encoder ops (begin/end, and the render, compute and blit groups) the guest serialises.
//! - [`icb`] is the records of an `ICB_WRITE`: the CPU's encodes into an indirect command
//!   buffer, in that format too.
//! - [`Device`] is the host side, as the host's process runs it: the region (BAR 2), the
//!   registers (BAR 0), the control ring's thread and the display's refresh thread, over the
//!   host's callbacks ([`Host`]) and what shows the display ([`Screen`]). `reims-vgpu` shows it
//!   in a window of the library's, and the C API hands it to QEMU's `reims-graphics-pci`.
//! - `ring` is the host's two ends of a ring, `control` the commands, [`display`] the display's
//!   modes, scanout and cursor, and [`region`] the region's memory.
//! - [`keep`] is how long the device's pools of threads, and the host's, keep a thread with
//!   nothing to do.
//! - [`Battery`] is the host's battery, which a laptop's guest shows as its own.
//! - `clock` is the device's clock, `HOST_TIME`'s.
//! - [`threads`] is what each thread the device starts runs first, which the host sets.
//! - [`trip`] times a command buffer's completion's trip down to the guest and the guest's next
//!   buffer's up, by stage: a diagnostic, off unless reims-vgpu turns it on.

// Tests start threads of their own (`clippy.toml`).
#![cfg_attr(test, allow(clippy::disallowed_types))]

mod answer_times;
mod battery;
mod clock;
mod control;
pub mod device;
pub mod display;
pub mod icb;
pub mod keep;
pub mod managed;
pub mod open_wait;
pub mod ops;
mod rate_log;
pub mod region;
mod ring;
mod size_log;
pub mod snapshot;
pub mod threads;
// The trip line's histograms are a host diagnostic: cbindgen leaves the module out of the wire header.
/// cbindgen:ignore
pub mod trip;
mod wake;
pub mod wire;

pub use answer_times::LATE_ANSWER_NS;
pub use battery::Battery;
pub use device::{
    BatteryLink, CompleteAnswer, CompletionPoster, ConnectRefusal, DOORBELL_BUFFERS, Device,
    DoorbellAt, GuestBundle, HoldWaker, Host, PointerLink, PoolAnswer, PresentAnswer,
    PrivateAnswer, QueueClaim, QuiesceRefused, REGION_SIZE, RingDegradation, SLOW_ANSWER_NS,
    ScreenWake, ScrollStep, Spot, Then, Touch, VtAnswer, VtLink, VtMessage, VtSurface,
    raise_elsewhere,
};
pub use display::{CursorImage, FixedScreen, Mode, Scanout, ScanoutRoom, Screen};
pub use wake::RawDoorbell;
