//! A plane the host's compositor shows a display's presented surface on, over the window, with no
//! draw of the window's own: on Linux under Wayland, a subsurface of the window's surface that the
//! presented surface's own dma-buf is attached to (`native/linux/plane.rs`), with an explicit-sync
//! acquire and release point at each show (linux-drm-syncobj-v1). `reims-vgpu`'s sink decides at
//! each frame whether it takes the plane or the window's own draw (its `graphics/direct.rs`); this
//! module is the seam between the two ([`DirectPlane`]), which the window's target makes
//! ([`crate::VulkanTarget::direct_plane`]), and, for the tests, a compositor that stands in for the
//! host's (`stand_in`, with the `testkit` feature).
//!
//! **What the compositor decides.** Every answer the plane gives is the compositor's, from the
//! protocol's own events about the plane's surface: the globals it lists, the plane surface's
//! dma-buf feedback ([`Feedback`]: the device it composites on, and the formats and modifiers it
//! takes, by tranche, with the tranches it could scan out), whether it imports a buffer
//! (`created` or `failed`), and when it releases one it showed. No compositor is told apart by
//! its name.
//!
//! **The plane's surface** takes no input (its input region is empty, so the window's own surface
//! gets the pointer as before), is opaque over the whole window, and is scaled to the window's
//! size by a viewport. It is desynchronized from the window's surface, so a show reaches the
//! compositor at its own commit; a detach ([`DirectPlane::detach`]) is applied with the window's
//! surface's next commit, the window's own draw of the same frame, so the window never shows its
//! own older frame between.

#[cfg(any(test, feature = "testkit"))]
pub mod stand_in;

use std::os::fd::BorrowedFd;

/// A DRM format code (`drm_fourcc.h`).
pub type Fourcc = u32;

/// `DRM_FORMAT_XRGB8888`: 8-bit B, G, R and an unused byte, in that order in memory, the layout of
/// Metal's `BGRA8Unorm` with its alpha not shown.
pub const XRGB8888: Fourcc = u32::from_le_bytes(*b"XR24");

/// `DRM_FORMAT_MOD_INVALID`: a tranche's entry that names a format with the modifier implied by
/// other means, which no buffer the plane imports has.
pub const MOD_INVALID: u64 = 0x00ff_ffff_ffff_ffff;

/// The one plane of a dma-buf the plane imports: its format and modifier, its size in pixels, and
/// where its pixels start in the dma-buf and how far apart its rows are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlaneLayout {
    /// Its DRM format.
    pub format: Fourcc,
    /// Its DRM format modifier.
    pub modifier: u64,
    /// Its width in pixels.
    pub width: u32,
    /// Its height in pixels.
    pub height: u32,
    /// Where its first pixel is in the dma-buf, in bytes.
    pub offset: u32,
    /// Its rows' pitch, in bytes.
    pub stride: u32,
}

/// A tranche of the compositor's dma-buf feedback for the plane's surface: the formats and
/// modifiers it takes on a device, and whether it could scan buffers of them out.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Tranche {
    /// The device the tranche's buffers are for, as a DRM node's major and minor numbers.
    pub device: (u32, u32),
    /// The formats and modifiers it lists.
    pub formats: Vec<(Fourcc, u64)>,
    /// It has the `scanout` flag: a buffer of it may be scanned out by a display controller.
    pub scanout: bool,
}

/// The compositor's dma-buf feedback for the plane's surface, as of its last `done`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Feedback {
    /// The device the compositor composites on, as a DRM node's major and minor numbers.
    pub main_device: (u32, u32),
    /// Its tranches, the compositor's preferred first.
    pub tranches: Vec<Tranche>,
    /// How many feedbacks the compositor has sent for the surface, this one included: a new one
    /// is a change of what it takes (linux-dmabuf-v1 sends feedback again only where it changes).
    pub serial: u64,
}

impl Feedback {
    /// The tranches that list `format` with `modifier`.
    pub fn listing(&self, format: Fourcc, modifier: u64) -> impl Iterator<Item = &Tranche> {
        self.tranches
            .iter()
            .filter(move |t| t.formats.contains(&(format, modifier)))
    }
}

/// A buffer the plane imported, by its number.
pub type BufferId = u32;

/// A plane the compositor shows a buffer on over the window (the module doc). Each call is made
/// on the window's render thread, and waits for the compositor only where it says so.
pub trait DirectPlane: Send {
    /// Readies the plane at the first ask: the compositor's globals bound and the plane's surface
    /// made, waiting for a round trip of the compositor's. `Err` names what the compositor does not
    /// list (a global, or one of too old a version), or the step that failed; asked again, it
    /// answers the same.
    fn ready(&mut self) -> Result<(), String>;

    /// Takes the compositor's events read so far, waiting for none, and answers its latest
    /// feedback for the plane's surface; `None` before its first. Once ready only.
    fn feedback(&mut self) -> Option<&Feedback>;

    /// Imports the dma-buf `fd` of `layout` as a buffer the plane can show, waiting for the
    /// compositor's answer: its number where the compositor made it (`created`), why not where it
    /// did not (`failed`, or no answer).
    fn import(&mut self, fd: BorrowedFd<'_>, layout: &PlaneLayout) -> Result<BufferId, String>;

    /// Shows buffer `id` over the window, scaled to `size` (the window's size in its surface's
    /// own units, a point each), its acquire point signalled now: the point of its release
    /// timeline the compositor signals once it reads the buffer no more, `None` where the show
    /// was not made.
    fn show(&mut self, id: BufferId, size: (u32, u32)) -> Option<u64>;

    /// Whether `id`'s release `point` is signalled.
    fn released(&mut self, id: BufferId, point: u64) -> bool;

    /// Signals `id`'s release `point` on the host, the compositor never having (`reims-vgpu`'s
    /// `graphics/direct.rs`, "A release that never comes").
    fn force_release(&mut self, id: BufferId, point: u64);

    /// Takes the buffer shown off the plane, applied with the window's surface's next commit (the
    /// module doc); nothing where none is shown.
    fn detach(&mut self);

    /// Lets go of buffer `id`: the compositor is told it goes.
    fn forget(&mut self, id: BufferId);
}
