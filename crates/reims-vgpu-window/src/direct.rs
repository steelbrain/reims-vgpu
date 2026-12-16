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
use std::task::Poll;

/// A DRM format code (`drm_fourcc.h`).
pub type Fourcc = u32;

/// `DRM_FORMAT_XRGB8888`: 8-bit B, G, R and an unused byte, in that order in memory, the layout of
/// Metal's `BGRA8Unorm` with its alpha not shown.
pub const XRGB8888: Fourcc = u32::from_le_bytes(*b"XR24");

/// The most memory planes a buffer the plane imports has: linux-dmabuf-v1's.
pub const MAX_PLANES: usize = 4;

/// A buffer the plane imports, all of it in one dma-buf: its format and modifier, its size in
/// pixels, and for each of its memory planes where the plane starts in the dma-buf and how far
/// apart its rows are. A modifier may add memory planes of its own to the format's, as a
/// compression's metadata: the count is the exporter's, its driver's for the modifier, and an
/// import whose count does not match the format and modifier ends the compositor's connection
/// (linux-dmabuf-v1's `incomplete`).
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
    /// How many memory planes it has, 1 to [`MAX_PLANES`].
    pub planes: u32,
    /// Each memory plane's offset in the dma-buf and its rows' pitch, in bytes: the first
    /// `planes` of them.
    pub parts: [(u32, u32); MAX_PLANES],
}

impl PlaneLayout {
    /// A buffer of one memory plane, at `offset` in the dma-buf, its rows `stride` bytes apart.
    pub const fn single(
        format: Fourcc,
        modifier: u64,
        (width, height): (u32, u32),
        (offset, stride): (u32, u32),
    ) -> PlaneLayout {
        PlaneLayout {
            format,
            modifier,
            width,
            height,
            planes: 1,
            parts: [(offset, stride), (0, 0), (0, 0), (0, 0)],
        }
    }

    /// Its memory planes' offsets and pitches: the first `planes`, at most [`MAX_PLANES`].
    pub fn parts(&self) -> &[(u32, u32)] {
        let n = usize::try_from(self.planes)
            .unwrap_or(MAX_PLANES)
            .min(MAX_PLANES);
        &self.parts[..n]
    }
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

/// What a take of the compositor's events took ([`DirectPlane::take_events`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Taken {
    /// The events.
    pub events: u64,
    /// The format tables among them, each a file the plane read and closed.
    pub tables: u64,
    /// The plane's commits the compositor said it presented, where it lists `wp_presentation`.
    pub presented: Presented,
}

/// The plane's commits the compositor said it presented (`wp_presentation_feedback.presented`):
/// their count, and each one's time from its commit to its present on the compositor's
/// presentation clock, in nanoseconds, in all and the longest. For the host's summary alone:
/// nothing decides by it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Presented {
    /// How many.
    pub count: u64,
    /// Their times from their commits, in all.
    pub nanos: u64,
    /// The longest.
    pub longest: u64,
}

impl Presented {
    /// One more, presented `nanos` after its commit.
    pub fn add(&mut self, nanos: u64) {
        self.count += 1;
        self.nanos = self.nanos.saturating_add(nanos);
        self.longest = self.longest.max(nanos);
    }
}

/// A plane the compositor shows a buffer on over the window (the module doc). Each call is made
/// on the window's render thread, and none waits for the compositor: an answer the compositor has
/// not sent yet is `Poll::Pending`, asked again at a later frame, and one it never sends leaves
/// the plane pending.
pub trait DirectPlane: Send {
    /// Readies the plane, waiting for nothing: the first ask asks the compositor for its globals;
    /// an ask once they came binds them and makes the plane's surface. `Pending` until they come;
    /// then `Err` names what the compositor does not list (a global, or one of too old a version),
    /// or the step that failed; asked again, it answers the same.
    fn ready(&mut self) -> Poll<Result<(), String>>;

    /// Takes the compositor's events read so far, waiting for none, and answers its latest
    /// feedback for the plane's surface; `None` before its first. Once ready only.
    fn feedback(&mut self) -> Option<&Feedback>;

    /// Takes the compositor's events read so far, waiting for none, and answers how many it took
    /// and how many format tables' files among them: the plane's own queue holds each event the
    /// compositor sends until it is taken, so the route takes them at every frame and look,
    /// whatever the frame takes. None before the plane is asked for. With them, the plane's
    /// commits the compositor said it presented since the take before, whichever call took
    /// their events.
    fn take_events(&mut self) -> Taken;

    /// Asks the compositor to import the dma-buf `fd` of `layout` as a buffer the plane can show,
    /// waiting for nothing: the buffer's number, whose answer [`DirectPlane::imported`] takes; why
    /// not where a step failed, or where the import would be a protocol error, which would end the
    /// connection the window shares, and nothing is asked (a format and modifier the feedback does
    /// not list, a size under 1, a memory plane out of the dma-buf).
    fn import(&mut self, fd: BorrowedFd<'_>, layout: &PlaneLayout) -> Result<BufferId, String>;

    /// The compositor's answer to buffer `id`'s import, taking its events read so far and waiting
    /// for none: `Pending` until it comes, `Ok` where the compositor made the buffer (`created`),
    /// and `Err` where it did not (`failed`), the buffer let go of with it.
    fn imported(&mut self, id: BufferId) -> Poll<Result<(), String>>;

    /// Shows buffer `id` over the window, scaled to `size` (the window's size in its surface's
    /// own units, a point each), its acquire point signalled now: the point of its release
    /// timeline the compositor signals once it reads the buffer no more, `None` where the show
    /// was not made, as at a side of `size` of 0, which the compositor's viewport refuses.
    fn show(&mut self, id: BufferId, size: (u32, u32)) -> Option<u64>;

    /// Whether `id`'s release `point` is signalled.
    fn released(&mut self, id: BufferId, point: u64) -> bool;

    /// Signals `id`'s release `point` on the host, the compositor never having (`reims-vgpu`'s
    /// `graphics/direct.rs`, "A release that never comes").
    fn force_release(&mut self, id: BufferId, point: u64);

    /// Takes the buffer shown off the plane, applied with the window's surface's next commit (the
    /// module doc); nothing where none is shown.
    fn detach(&mut self);

    /// Takes the plane's surface off the screen at once, with no commit of the window's surface:
    /// its subsurface is destroyed, which unmaps it (wayland's `wl_subsurface.destroy`: "The
    /// wl_surface is unmapped immediately"), and the surface with it. The buffers and their
    /// release timelines stay, and the compositor still signals the release points of what it
    /// was shown (linux-drm-syncobj-v1). The plane's surface is made again at the next feedback
    /// asked.
    fn unmap(&mut self);

    /// Lets go of buffer `id`: the compositor is told it goes, once it answered its import.
    fn forget(&mut self, id: BufferId);
}
