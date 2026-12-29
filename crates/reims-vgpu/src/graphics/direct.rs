//! The direct route of a graphics display's window, on Linux under Wayland: a frame whose
//! presented surface the compositor can take is shown on the window's plane
//! (`reims_vgpu_window::direct`), the surface's own dma-buf attached to a subsurface over the
//! window, and the window's own pass into its swapchain is not run for it. Every other frame takes
//! today's path, the pass, as before, counted by why ([`Reason`]). Each count is a frame's, or
//! a release's; each kind's line is logged once a route.
//!
//! **What decides.** Each frame is decided afresh ([`DirectRoute::frame`]), by the frame's own
//! state, which the sink knows, and by the compositor's protocol events about the plane, and by
//! nothing else: no host's or compositor's name, no setting. The frame takes the plane only where
//! its presented surface lies on exported memory ([`Candidate`]); where it does not, the route is
//! not a choice at all, and nothing is counted. Otherwise, in this order, it takes today's path:
//! - after a release that came late, until the compositor's next feedback for the plane, or for
//!   the rest of the boot after a release the host signalled itself ("A release that never
//!   comes");
//! - where the frame itself rules the plane out: it is not the drawable's size, its colour is not
//!   the identity, the window draws the guest's cursor or an overlay over it, a write of its
//!   surface may go around the platform's queue, or its format is not `BGRA8Unorm` ([`Reason`]);
//! - where an answer of the compositor's the plane waits on has not come: its globals, the plane's
//!   feedback, or the surface's import (`window-direct-path-pending`). No frame waits for the
//!   compositor: each asks again, and an answer that never comes keeps every frame on today's
//!   path, which shows only as that count, counted each frame and logged once;
//! - where the compositor lists no global the plane needs, composites on another GPU than the
//!   runtime's, lists the surface's format and modifier in no tranche, or lists it in a tranche
//!   it may scan out of (the release timing of a scanout is not measured), or refuses the import;
//! - last, where the frame was shown before its writers finished on the GPU (`present`'s module
//!   doc, "Drawn behind its writers"): the plane would have taken it, so the window's presents wait
//!   for their writers' ends from the next one on, and the plane takes that one.
//!
//! **Answers.** The route holds no present's answer: a frame shown on the plane lets go of the
//! answers its draw holds at once, as a draw the platform has scheduled does
//! (`DrawnPresents::after`), so every present is answered at the device's first refresh after
//! its show, as on today's path. A surface shown is read by the compositor until it releases it:
//! its block's hold ([`DisplayHold`]) is kept until then, so a `BLOCK_RELEASE` of it waits as it
//! waits for a draw still running.
//!
//! **A release that comes late.** The compositor releases a surface it showed once a later one
//! replaces it: within 0.2 of a refresh on every compositor measured ([`LATE`]). One not
//! released [`LATE`] of a refresh after it was replaced is late, counted
//! (`window-direct-late-release`): the route takes the buffer shown off the plane at once
//! ([`DirectPlane::detach`], applied with the window's own next present), and the frames after it
//! take today's path until the compositor sends the plane's feedback again.
//!
//! **A release that never comes.** A late release's detach takes effect with the window's own
//! present after it, which the route asks for at once ([`DirectRoute::look`]); where none comes
//! within [`APPLY`] refreshes of the detach (the window hidden, or its swapchain giving no image),
//! the route unmaps the plane itself ([`DirectPlane::unmap`]), which takes its surface off the
//! screen at once, counted (`window-direct-unmapped`), and the plane's surface is made again at a
//! later frame. Where the point is still not signalled [`FORCE`] refreshes after the detach took
//! effect, the host signals it itself, counted (`window-direct-release-forced`), and the window
//! takes today's path for the rest of the boot: no third buffer is made, and nothing is copied.
//!
//! **A surface the display let go of.** The display hands over a texture it no longer shows whose
//! block's release waits for it ([`DisplayHold`]'s `handed`): at the release of a cached surface's
//! block, it shows a copy of its own in the texture's place (`Presented::shown_copied`); at a
//! present that shows something else in place of a texture whose block's release waits
//! (`Presented::show`), and at a release of the block of a texture it showed before
//! (`Presented::after_shown`), what it shows changes no further. Each time it asks the window's
//! render thread for a look, which it makes whether or not the window draws: a hidden window, or
//! one the compositor gives no frame callbacks, draws nothing. Where the plane still shows that
//! surface, the look takes it off ([`DirectPlane::detach`]) and waits for its release as for a
//! replaced one's, with the looks alone: [`APPLY`] refreshes after the detach the route unmaps the
//! plane where no present of the window's own applied it, which takes the plane's surface off the
//! screen and leaves the window mapped, showing what it last drew itself until its next draw,
//! which shows what the display shows; [`FORCE`] refreshes after that the host signals the point,
//! where the compositor has not. So the release, which waits for the plane's hold, is answered
//! within APPLY + FORCE refreshes of that look, with no frame drawn. A present whose texture no
//! release waits for hands nothing over: the frame it asks takes the plane as before.
//!
//! **Events.** The compositor's events for the plane wait in the plane's own queue until they are
//! taken, each feedback it sends again (a format table's file among them) as well as its
//! answers: once the route has asked the plane for its readiness, it takes them at each frame
//! and each look it makes, before anything else and whatever the frame takes
//! ([`DirectPlane::take_events`]), so none piles up while frames take today's path for the rest
//! of the boot or are ruled out by their own state. A route never asked makes no call of the
//! plane at all, as with every surface not exported, and its queue holds nothing. A window that
//! holds
//! nothing on the plane draws no frame and makes no look while the guest presents nothing: what
//! the compositor sends meanwhile is taken at its next frame. The host's summary gives the most
//! events, and the most format tables, one take took; and, where the compositor lists
//! `wp_presentation`, the presents of the plane's commits the takes learned of, their count and
//! their times from their commits. Nothing decides by them.
//!
//! **When the route looks.** The route reads the compositor's releases when it is asked
//! ([`DirectRoute::tick`]): at each frame the window draws, and, while it waits on a release, at
//! the deadline it gives the window's render thread, with no frame drawn
//! ([`DirectRoute::look`], the presenter's look): just past [`LATE`] of a refresh after the
//! earliest replacement still unreleased, [`APPLY`] refreshes after a late release's detach that
//! no present of the window's own has applied, and [`FORCE`] refreshes after it took effect.
//! A release is late where a look past [`LATE`] of a refresh after its replacement finds it
//! unsignalled, and a point is signalled by the host at the first look [`FORCE`] refreshes after
//! the detach or later, so both come on time whether or not the window draws; a look that
//! detaches the plane asks the window for a frame of its own, whose present applies the detach.
//! A hold whose release comes while no frame is drawn is let go of at the next look, at most
//! about half a refresh after its replacement. A route that waits on no release asks no look:
//! with nothing replaced on the plane, as with every surface not exported, the render thread
//! waits for draws alone, as it did before looks. A release's time, in the host's summary, is the
//! first look that found it.

use std::os::fd::OwnedFd;
use std::sync::{Arc, Weak};
use std::task::Poll;

use reims_vgpu_vulkan::rt_platform::window_times;
use reims_vgpu_window::direct::{BufferId, DirectPlane, PlaneLayout};

use super::DisplayHold;

/// How long after a surface is replaced on the plane its release may come before it is late: half
/// a refresh of the window's screen. The longest release measured came 0.192 of a refresh after
/// the replacing commit, on KWin 6.8.3 composited on an RTX 5080 Laptop GPU under a sweep of the
/// commit's phase in its frame (0.096 at the 99th percentile); 0.032 on sway 1.12 headless on a
/// Radeon 780M, and 0.054 on mutter 51.1 headless on the RTX 5080 Laptop GPU (**measured**
/// 2026-12-14, potluck jobs 99877, 99976 and 99980). Half a refresh leaves the
/// compositor more than twice the longest, and the guest writes a replaced surface again no
/// sooner than a refresh after its replacement's show, at the answer of the present that
/// replaced it.
pub(crate) const LATE: f64 = 0.5;

/// How long after a late release's detach took effect (the window's own present after it, or the
/// plane's unmap) the host waits for its point before it signals it itself, in refreshes: the
/// compositor takes the change at its next refresh, within one, and releases what it showed
/// before within 0.2 of a refresh of that, on every compositor measured ([`LATE`]); two refreshes
/// leave a whole refresh over that.
pub(crate) const FORCE: f64 = 2.0;

/// How long after a late release's detach the window's own present may take to apply it, in
/// refreshes, before the route unmaps the plane itself ([`DirectPlane::unmap`]). **Inferred**:
/// the detach is applied with the window surface's next commit, which the frame of the window's
/// own the route asks at once makes, within a refresh where the window draws; a window that does
/// not (hidden, or its swapchain giving no image) may never commit. Measured by S3's sessions.
pub(crate) const APPLY: f64 = 2.0;

/// The code of a plane the route unmapped itself, no present of the window's own having applied a
/// late release's detach, counted once an unmap.
pub(crate) const UNMAPPED_CODE: &str = "window-direct-unmapped";

/// The code of a release that came late, counted once a late release.
pub(crate) const LATE_CODE: &str = "window-direct-late-release";

/// The code of a release point the host signalled itself, counted once a point.
pub(crate) const FORCED_CODE: &str = "window-direct-release-forced";

/// Why a frame whose surface the plane could show took today's path, each counted as
/// `window-direct-path-<reason>` ([`Reason::code`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reason {
    /// The compositor lists no global the plane needs.
    NoGlobals,
    /// The compositor composites on another GPU than the runtime's.
    OtherDevice,
    /// No tranche lists the surface's format with its modifier.
    NoFormat,
    /// An answer of the compositor's the plane waits on has not come: its globals, the plane's
    /// feedback, or the surface's import.
    Pending,
    /// The compositor refused the surface's import.
    ImportRefused,
    /// A tranche the compositor may scan out of lists the surface's format and modifier.
    Scanout,
    /// A release came late, or never came ("A release that comes late").
    LateRelease,
    /// The frame is not the drawable's size, or the drawable is under a point at the window's
    /// scale, a size the plane's viewport cannot take.
    Size,
    /// The display's colour is not the identity.
    Colour,
    /// The window draws the guest's cursor over the frame.
    Cursor,
    /// The window draws an overlay over the frame.
    Overlay,
    /// A write of the surface may go around the platform's queue (the guest's CPU, the host's
    /// video).
    CpuWritten,
    /// The surface's pixel format is not `BGRA8Unorm`.
    Format,
    /// The frame was shown before its writers finished on the GPU, which the compositor would not
    /// wait for ("What decides").
    Unfinished,
}

impl Reason {
    /// Its code in the degradation counts.
    pub(crate) fn code(self) -> &'static str {
        match self {
            Reason::NoGlobals => "window-direct-path-no-globals",
            Reason::OtherDevice => "window-direct-path-other-device",
            Reason::NoFormat => "window-direct-path-no-format",
            Reason::Pending => "window-direct-path-pending",
            Reason::ImportRefused => "window-direct-path-import-refused",
            Reason::Scanout => "window-direct-path-scanout",
            Reason::LateRelease => "window-direct-path-late-release",
            Reason::Size => "window-direct-path-size",
            Reason::Colour => "window-direct-path-colour",
            Reason::Cursor => "window-direct-path-cursor",
            Reason::Overlay => "window-direct-path-overlay",
            Reason::CpuWritten => "window-direct-path-cpu-written",
            Reason::Format => "window-direct-path-format",
            Reason::Unfinished => "window-direct-path-unfinished",
        }
    }
}

/// A presented surface the plane could show: it lies on exported memory.
pub(crate) struct Candidate<'a> {
    /// Its key, the same at each present of it, which a later surface may take again.
    pub(crate) key: u64,
    /// Its life token ([`crate::platform::ExportedPlane::life`]): with the key, its identity.
    pub(crate) life: Weak<()>,
    /// Its buffer's layout.
    pub(crate) layout: PlaneLayout,
    /// A file of its memory, asked for only at its import.
    pub(crate) file: &'a dyn Fn() -> Option<OwnedFd>,
    /// The hold of its block, kept while the compositor may read it.
    pub(crate) hold: Arc<DisplayHold>,
}

/// A frame, as the route decides it.
pub(crate) struct Frame<'a> {
    /// Now, in nanoseconds on the monotonic clock.
    pub(crate) now: u64,
    /// A refresh of the window's screen, in nanoseconds.
    pub(crate) refresh: u64,
    /// The surface it shows, where the plane could show it.
    pub(crate) candidate: Option<Candidate<'a>>,
    /// What of the frame's own state rules the plane out, where something does.
    pub(crate) blocked: Option<Reason>,
    /// Whether DRM node (major, minor) is the runtime's GPU's: `None` where it names none.
    pub(crate) here: &'a dyn Fn((u32, u32)) -> Option<bool>,
    /// The window's size in its surface's own units.
    pub(crate) size: (u32, u32),
}

/// What a frame took.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Took {
    /// The plane: the window's own pass is not run.
    Plane,
    /// Today's path, and why where the plane could have shown its surface.
    Today(Option<Reason>),
}

/// How many surfaces' imports the route keeps: past it, the oldest not on the plane nor awaiting
/// its release is let go of. A guest's compositor draws its display in two or three surfaces.
const IMPORTS_KEPT: usize = 8;

/// A buffer the plane shows or showed, until the compositor releases it.
struct Showing {
    /// The buffer.
    id: BufferId,
    /// Its release point.
    point: u64,
    /// When a later show or a detach replaced it; `None` while it shows.
    replaced_at: Option<u64>,
    /// The hold of its surface's block, kept until the release (the module doc, "Answers").
    hold: Arc<DisplayHold>,
}

/// Where the route stands after a release that came late.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Off {
    /// It shows frames on the plane.
    No,
    /// A release came late: today's path until the compositor sends feedback after its
    /// `serial`th, and the points of the detach at `detached_at` are released.
    Late {
        /// The feedback's serial when the release came late.
        serial: u64,
        /// When the plane was detached.
        detached_at: u64,
    },
    /// The host signalled a point itself: today's path for the rest of the boot.
    Forced,
}

/// Where a surface's import stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Import {
    /// Asked of the compositor, not yet answered: its buffer.
    Asked(BufferId),
    /// Made: its buffer.
    Made(BufferId),
    /// Refused, by the compositor or before it was asked.
    Refused,
}

impl Import {
    /// Its buffer, where it has one.
    fn id(self) -> Option<BufferId> {
        match self {
            Import::Asked(id) | Import::Made(id) => Some(id),
            Import::Refused => None,
        }
    }
}

/// A window's direct route (the module doc).
pub(crate) struct DirectRoute {
    /// The window's plane.
    plane: Box<dyn DirectPlane>,
    /// The plane was asked for its readiness: its queue may hold events from then on.
    asked: bool,
    /// Whether the plane is ready, once asked; why not where it is not.
    ready: Option<Result<(), String>>,
    /// The surfaces imported, oldest first, by key and life token, and where each import stands.
    imports: Vec<(u64, Weak<()>, Import)>,
    /// The buffer the plane shows.
    shown: Option<Showing>,
    /// The buffers a show or a detach replaced, until the compositor releases them.
    replaced: Vec<Showing>,
    /// Where the route stands after a late release.
    off: Off,
    /// When the plane was last detached.
    detached_at: Option<u64>,
    /// When the plane's last detach took effect: the window's own present after it, or the
    /// plane's unmap.
    applied: Option<u64>,
    /// The serial of the compositor's latest feedback the route read.
    serial: u64,
    /// The kinds of line the route has logged: each once a route, counted every time.
    logged: Vec<&'static str>,
}

impl DirectRoute {
    /// The route over `plane`, made ready at the first frame it could show.
    pub(crate) fn new(plane: Box<dyn DirectPlane>) -> DirectRoute {
        DirectRoute {
            plane,
            asked: false,
            ready: None,
            imports: Vec::new(),
            shown: None,
            replaced: Vec::new(),
            off: Off::No,
            detached_at: None,
            applied: None,
            serial: 0,
            logged: Vec::new(),
        }
    }

    /// Whether a line of `kind` is the route's first: each kind's line is logged once a route,
    /// as a frame may meet it again at every refresh, and counted each time.
    fn first(&mut self, kind: &'static str) -> bool {
        let first = !self.logged.contains(&kind);
        if first {
            self.logged.push(kind);
        }
        first
    }

    /// Reads the compositor's releases at `now`, a refresh `refresh` nanoseconds, and acts on a
    /// late one (the module doc, "A release that comes late" and "A release that never comes").
    pub(crate) fn tick(&mut self, now: u64, refresh: u64) {
        let plane = &mut self.plane;
        self.replaced.retain(|s| {
            let released = plane.released(s.id, s.point);
            if released && let Some(at) = s.replaced_at {
                window_times::direct_released(now.saturating_sub(at));
            }
            !released
        });
        match self.off {
            Off::No => {
                let after = refreshes(LATE, refresh);
                let late = (self.replaced.iter())
                    .filter_map(|s| s.replaced_at)
                    .map(|at| now.saturating_sub(at))
                    .find(|&held| held > after);
                if let Some(held) = late {
                    reims_vgpu_vulkan::answer::count_kind(LATE_CODE);
                    window_times::direct_late();
                    if self.first(LATE_CODE) {
                        log::warn!(
                            kind:% = LATE_CODE;
                            "the compositor has not released a surface the window's plane showed \
                             {:.1} ms after a later one replaced it, past half a refresh: the \
                             plane is detached, and the window draws its own frames until the \
                             compositor's next feedback ({LATE_CODE})",
                            held as f64 / 1e6
                        );
                    }
                    let detached_at = self.detach(now);
                    self.off = Off::Late {
                        serial: self.serial,
                        detached_at,
                    };
                }
            }
            Off::Late { detached_at, .. } if !self.replaced.is_empty() => {
                match self.applied_since(detached_at) {
                    None if now >= detached_at.saturating_add(refreshes(APPLY, refresh)) => {
                        self.unmap(now);
                    }
                    Some(at) if now >= at.saturating_add(refreshes(FORCE, refresh)) => {
                        self.force();
                    }
                    _ => {}
                }
            }
            Off::Late { .. } => {}
            Off::Forced => {}
        }
    }

    /// Looks at the route with no frame drawn, at `now`, a refresh `refresh` nanoseconds (the
    /// module doc, "When the route looks"): takes the compositor's events, takes a surface the
    /// display let go of off the plane ("A surface the display let go of"), reads its releases and
    /// acts on a late one, as each frame does ([`DirectRoute::tick`]). Answers how long until the
    /// route must look again, where it waits on a release, and whether the window must draw a
    /// frame of its own: where this look took the plane's buffer off, which the window's own
    /// present applies.
    pub(crate) fn look(&mut self, now: u64, refresh: u64) -> (Option<u64>, bool) {
        let detached = self.detached_at;
        self.take_events();
        // A surface the display let go of: off the plane now, its release then waited for as a
        // replaced one's.
        if self.shown.as_ref().is_some_and(|s| s.hold.handed()) {
            self.detach(now);
        }
        self.tick(now, refresh);
        let redraw = self.detached_at != detached;
        let next = self.next_look(refresh).map(|at| at.saturating_sub(now));
        (next, redraw)
    }

    /// Whether the route waits on a release, the one state in which a look can answer a deadline
    /// or ask a frame ([`DirectRoute::next_look`]), or shows a surface the display let go of,
    /// which its next look takes off: a route that does neither is not looked at, so a window
    /// that holds nothing on the plane pays nothing for its route between its frames.
    pub(crate) fn waits(&self) -> bool {
        !self.replaced.is_empty() || self.shown.as_ref().is_some_and(|s| s.hold.handed())
    }

    /// Whether a detach of the plane waits for the window's own present to apply it
    /// ([`DirectRoute::presented`]): one read, so a present of the window's own reads no clock
    /// where none does.
    pub(crate) fn awaits_present(&self) -> bool {
        self.applied < self.detached_at
    }

    /// When the route must look next, on the monotonic clock, where it waits on a release: just
    /// past [`LATE`] of a refresh after the earliest replacement still unreleased; while a late
    /// one is unreleased, [`APPLY`] refreshes after its detach where no present of the window's
    /// own applied it, else [`FORCE`] refreshes after it took effect; `None` where it waits on
    /// none.
    fn next_look(&self, refresh: u64) -> Option<u64> {
        match self.off {
            Off::No => (self.replaced.iter())
                .filter_map(|s| s.replaced_at)
                .min()
                .map(|at| {
                    at.saturating_add(refreshes(LATE, refresh))
                        .saturating_add(1)
                }),
            Off::Late { detached_at, .. } => {
                (!self.replaced.is_empty()).then(|| match self.applied_since(detached_at) {
                    None => detached_at.saturating_add(refreshes(APPLY, refresh)),
                    Some(at) => at.saturating_add(refreshes(FORCE, refresh)),
                })
            }
            Off::Forced => None,
        }
    }

    /// The window presented a frame of its own at `now`: a detach of the plane's waiting for the
    /// window surface's commit took effect.
    pub(crate) fn presented(&mut self, now: u64) {
        if let Some(detached_at) = self.detached_at
            && self.applied_since(detached_at).is_none()
        {
            self.applied = Some(now);
        }
    }

    /// When the plane's detach at `detached_at` took effect, where it has.
    fn applied_since(&self, detached_at: u64) -> Option<u64> {
        self.applied.filter(|&at| at >= detached_at)
    }

    /// Unmaps the plane at `now`, no present of the window's own having applied a late release's
    /// detach within [`APPLY`] refreshes ("A release that never comes"): the unmap takes effect at
    /// once.
    fn unmap(&mut self, now: u64) {
        self.plane.unmap();
        self.applied = Some(now);
        reims_vgpu_vulkan::answer::count_kind(UNMAPPED_CODE);
        if self.first(UNMAPPED_CODE) {
            log::warn!(
                kind:% = UNMAPPED_CODE;
                "no frame of the window's own applied the detach of the window's plane two \
                 refreshes after it: the plane is unmapped, and made again at a later frame \
                 ({UNMAPPED_CODE})"
            );
        }
    }

    /// Signals every release point the compositor still owes, and takes today's path for the
    /// rest of the boot ("A release that never comes").
    fn force(&mut self) {
        // Still needed after an unmap, and safe. Needed: the compositor still owes the release
        // point of the buffer it was last shown, as linux-drm-syncobj-v1 keeps it past the
        // plane's surface (`wp_linux_drm_syncobj_surface_v1.destroy`: "Any timeline point set by
        // this object before the last commit will not be affected"; and
        // `wp_linux_drm_syncobj_timeline_v1.destroy`: the points it set "are not unset"), and one
        // that never signals it would hold the surface's block forever. Safe: FORCE refreshes
        // after the detach took effect, by the window's own present or by the unmap, which takes
        // the plane's surface off the screen at once, the compositor shows the buffer no more.
        let replaced = std::mem::take(&mut self.replaced);
        for s in replaced {
            self.plane.force_release(s.id, s.point);
            reims_vgpu_vulkan::answer::count_kind(FORCED_CODE);
            if self.first(FORCED_CODE) {
                log::warn!(
                    kind:% = FORCED_CODE;
                    "the compositor never released a surface the window's plane showed, two \
                     refreshes after the plane's detach took effect: the host signalled its \
                     release point itself, and the window draws its own frames for the rest of \
                     the boot ({FORCED_CODE})"
                );
            }
        }
        self.off = Off::Forced;
    }

    /// Takes the compositor's events, whatever the frame or look takes, once the plane was asked
    /// for: its queue holds each until it is taken, so none piles up while frames skip the plane
    /// (the module doc, "Events"); the most one take took, and the presents of the plane's commits
    /// it learned of, go to the host's summary, which nothing here reads.
    fn take_events(&mut self) {
        if !self.asked {
            return;
        }
        let taken = self.plane.take_events();
        window_times::direct_taken(taken.events, taken.tables);
        let presented = taken.presented;
        window_times::direct_presented(presented.count, presented.nanos, presented.longest);
    }

    /// Decides `frame`, and shows it on the plane where it takes it (the module doc).
    pub(crate) fn frame(&mut self, frame: Frame<'_>) -> Took {
        self.take_events();
        self.tick(frame.now, frame.refresh);
        // Whatever the frame takes: a surface gone is let go of once released.
        self.let_go_of_old_imports();
        let Some(candidate) = frame.candidate else {
            // Nothing the plane could show: the window's own pass shows the frame.
            self.detach(frame.now);
            return Took::Today(None);
        };
        let shown = (self.decide(&candidate, frame.blocked, frame.here)).and_then(|id| {
            if candidate.hold.unfinished() {
                return Err(Reason::Unfinished);
            }
            self.plane
                .show(id, frame.size)
                .map(|point| (id, point))
                .ok_or(Reason::ImportRefused)
        });
        match shown {
            Ok((id, point)) => {
                if let Some(mut before) = self.shown.take() {
                    before.replaced_at = Some(frame.now);
                    self.replaced.push(before);
                }
                self.shown = Some(Showing {
                    id,
                    point,
                    replaced_at: None,
                    hold: candidate.hold,
                });
                window_times::direct_shown();
                Took::Plane
            }
            Err(reason) => {
                self.detach(frame.now);
                reims_vgpu_vulkan::answer::count_kind(reason.code());
                window_times::direct_today();
                if self.first(reason.code()) {
                    log::info!(
                        kind:% = reason.code();
                        "a frame the window's plane could show is drawn by the window itself ({})",
                        reason.code()
                    );
                }
                Took::Today(Some(reason))
            }
        }
    }

    /// The buffer `candidate` is imported as, where the plane may show it; why not where it may
    /// not (the module doc, "What decides").
    fn decide(
        &mut self,
        candidate: &Candidate<'_>,
        blocked: Option<Reason>,
        here: &dyn Fn((u32, u32)) -> Option<bool>,
    ) -> Result<BufferId, Reason> {
        match self.off {
            Off::Forced => return Err(Reason::LateRelease),
            Off::Late { serial, .. } => {
                let fresh = (self.ready.as_ref().is_some_and(Result::is_ok))
                    .then(|| self.plane.feedback().map(|f| f.serial))
                    .flatten()
                    .is_some_and(|now| now > serial);
                if !fresh || !self.replaced.is_empty() {
                    return Err(Reason::LateRelease);
                }
                self.off = Off::No;
            }
            Off::No => {}
        }
        if let Some(reason) = blocked {
            return Err(reason);
        }
        if self.ready.is_none() {
            self.asked = true;
            let Poll::Ready(ready) = self.plane.ready() else {
                return Err(Reason::Pending);
            };
            if let Err(why) = &ready {
                log::info!(
                    kind:% = "window-direct-unready";
                    "the window's plane is not made: {why}"
                );
            }
            self.ready = Some(ready);
        }
        if self.ready.as_ref().is_some_and(Result::is_err) {
            return Err(Reason::NoGlobals);
        }
        let layout = candidate.layout;
        let (serial, device, listed, scanout) = {
            let Some(feedback) = self.plane.feedback() else {
                return Err(Reason::Pending);
            };
            let listing: Vec<bool> = (feedback.listing(layout.format, layout.modifier))
                .map(|t| t.scanout)
                .collect();
            (
                feedback.serial,
                feedback.main_device,
                !listing.is_empty(),
                listing.contains(&true),
            )
        };
        self.serial = serial;
        if here(device) != Some(true) {
            return Err(Reason::OtherDevice);
        }
        if !listed {
            return Err(Reason::NoFormat);
        }
        if scanout {
            return Err(Reason::Scanout);
        }
        let (key, life) = (candidate.key, &candidate.life);
        let theirs = |(k, l, _): &(u64, Weak<()>, Import)| *k == key && Weak::ptr_eq(l, life);
        if !self.imports.iter().any(theirs) {
            let asked = match (candidate.file)() {
                Some(file) => self.plane.import(std::os::fd::AsFd::as_fd(&file), &layout),
                None => Err("no file of the surface's memory".to_owned()),
            };
            let import = asked.map_or_else(
                |why| {
                    self.import_refused(&why);
                    Import::Refused
                },
                Import::Asked,
            );
            self.imports.push((key, life.clone(), import));
            self.let_go_of_old_imports();
        }
        let Some(at) = self.imports.iter().position(theirs) else {
            return Err(Reason::ImportRefused);
        };
        match self.imports[at].2 {
            Import::Made(id) => Ok(id),
            Import::Refused => Err(Reason::ImportRefused),
            Import::Asked(id) => match self.plane.imported(id) {
                Poll::Pending => Err(Reason::Pending),
                Poll::Ready(Ok(())) => {
                    self.imports[at].2 = Import::Made(id);
                    Ok(id)
                }
                Poll::Ready(Err(why)) => {
                    self.import_refused(&why);
                    self.imports[at].2 = Import::Refused;
                    Err(Reason::ImportRefused)
                }
            },
        }
    }

    /// Logs an import the compositor refused, or the plane did not ask, once a route.
    fn import_refused(&mut self, why: &str) {
        if self.first("window-direct-import") {
            log::info!(
                kind:% = "window-direct-import";
                "the compositor did not import a surface for the window's plane: {why}"
            );
        }
    }

    /// Lets go of the imports the plane neither shows nor waits on whose surface is gone, and of
    /// the oldest past [`IMPORTS_KEPT`], the newest never: at each frame, before it is decided,
    /// whatever it takes, and after each import asked.
    fn let_go_of_old_imports(&mut self) {
        let busy = |route: &DirectRoute, id: BufferId| {
            (route.shown.iter().chain(&route.replaced)).any(|s| s.id == id)
        };
        let mut at = 0;
        while at < self.imports.len() {
            let (_, life, import) = &self.imports[at];
            if life.strong_count() == 0 && import.id().is_none_or(|id| !busy(self, id)) {
                let (_, _, import) = self.imports.remove(at);
                if let Some(id) = import.id() {
                    self.plane.forget(id);
                }
            } else {
                at += 1;
            }
        }
        while self.imports.len() > IMPORTS_KEPT {
            let older = &self.imports[..self.imports.len() - 1];
            let Some(i) =
                (older.iter()).position(|(_, _, i)| i.id().is_none_or(|id| !busy(self, id)))
            else {
                return;
            };
            let (_, _, import) = self.imports.remove(i);
            if let Some(id) = import.id() {
                self.plane.forget(id);
            }
        }
    }

    /// Takes the buffer shown off the plane, if one shows, at `now`: when the plane was last
    /// detached.
    fn detach(&mut self, now: u64) -> u64 {
        if let Some(mut shown) = self.shown.take() {
            self.plane.detach();
            shown.replaced_at = Some(now);
            self.replaced.push(shown);
            self.detached_at = Some(now);
        }
        self.detached_at.unwrap_or(now)
    }
}

/// `n` refreshes of `refresh` nanoseconds, in nanoseconds.
fn refreshes(n: f64, refresh: u64) -> u64 {
    #[expect(
        clippy::as_conversions,
        reason = "a few refreshes of a few milliseconds, well inside both types; a cast saturates"
    )]
    let ns = (n * refresh as f64) as u64;
    ns
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use reims_vgpu_vulkan::core::sync::Mutex;
    use reims_vgpu_window::direct::stand_in::{Request, StandIn};
    use reims_vgpu_window::direct::{Feedback, Tranche, XRGB8888};

    use super::super::present::{Answer, LetGo, PresentAnswers};
    use super::*;

    /// A refresh of 60 Hz, in nanoseconds.
    const R: u64 = 16_666_667;

    /// The runtime's GPU.
    const GPU: (u32, u32) = (226, 128);

    /// A surface's layout: 64 × 32 XRGB8888, a modifier of the GPU's.
    const LAYOUT: PlaneLayout =
        PlaneLayout::single(XRGB8888, 0x0300_0000_0060_6014, (64, 32), (0, 256));

    /// The window's size.
    const SIZE: (u32, u32) = (64, 32);

    /// A compositor's feedback: it composites on the runtime's GPU and lists the layout's format
    /// and modifier, in a tranche it may scan out of where `scanout`.
    fn feedback(scanout: bool) -> Feedback {
        Feedback {
            main_device: GPU,
            tranches: vec![Tranche {
                device: GPU,
                formats: vec![(XRGB8888, LAYOUT.modifier), (XRGB8888, 0)],
                scanout,
            }],
            serial: 1,
        }
    }

    /// An answer that records the refresh it was given at.
    struct Recorded {
        frame: usize,
        log: Arc<Mutex<Vec<(usize, u64)>>>,
        refresh: Arc<Mutex<u64>>,
    }

    impl Answer for Recorded {
        fn answer_ok(self) {
            let at = *self.refresh.lock();
            self.log.lock().push((self.frame, at));
        }
    }

    /// How the stand-in releases what a later show replaced.
    #[derive(Clone, Copy)]
    enum Releases {
        /// After this long.
        After(u64),
        Never,
    }

    /// What a run of [`guest`] saw.
    struct Run {
        /// Each frame's choice.
        took: Vec<Took>,
        /// Each present's refresh of show and of answer.
        answered: Vec<(u64, u64)>,
        /// The requests the plane made, each with the time it was first seen.
        requests: Vec<(u64, Request)>,
        /// The degradation counts' change, by code.
        counted: Vec<(String, u64)>,
        /// When the window presented a frame of its own: each frame that took today's path.
        own: Vec<u64>,
    }

    /// Every code the route counts.
    fn codes() -> Vec<&'static str> {
        let reasons = [
            Reason::NoGlobals,
            Reason::OtherDevice,
            Reason::NoFormat,
            Reason::Pending,
            Reason::ImportRefused,
            Reason::Scanout,
            Reason::LateRelease,
            Reason::Size,
            Reason::Colour,
            Reason::Cursor,
            Reason::Overlay,
            Reason::CpuWritten,
            Reason::Format,
        ];
        (reasons.iter().map(|r| r.code()))
            .chain([LATE_CODE, FORCED_CODE, UNMAPPED_CODE])
            .collect()
    }

    /// A guest presenting once a refresh for `refreshes` refreshes, its compositor drawing two
    /// surfaces in turn, each present shown 0.3 of a refresh after a refresh and drawn by the
    /// window at once (the plane or today's path, whose draw lets go as it is scheduled, as a
    /// draw of a surface the platform alone writes does), the stand-in releasing what a show
    /// replaced as `releases` says, and the route looking every tenth of a refresh. `at` changes
    /// the stand-in at a refresh.
    fn guest(
        stand_in: &StandIn,
        releases: Releases,
        refreshes: u64,
        at: impl Fn(u64, &StandIn),
    ) -> Run {
        let before: Vec<(String, u64)> = codes()
            .iter()
            .map(|c| (c.to_string(), crate::platform::counted(c)))
            .collect();
        let mut route = DirectRoute::new(stand_in.plane());
        let answers = PresentAnswers::<Recorded>::default();
        let log = Arc::new(Mutex::new(Vec::new()));
        let refresh = Arc::new(Mutex::new(0_u64));
        let mut shown_at = Vec::new();
        let mut took = Vec::new();
        let mut requests: Vec<(u64, Request)> = Vec::new();
        let mut pending: Vec<(u64, BufferId, u64)> = Vec::new();
        let mut on_plane: Option<(BufferId, u64)> = None;
        let mut own = Vec::new();
        let here = |node: (u32, u32)| Some(node == GPU);
        let file = || std::fs::File::open("/dev/null").ok().map(OwnedFd::from);
        let lives = [Arc::new(()), Arc::new(())];
        // The new requests, each seen `now`; what a show or a detach replaced is released as the
        // stand-in releases.
        let note = |requests: &mut Vec<(u64, Request)>,
                    pending: &mut Vec<(u64, BufferId, u64)>,
                    on_plane: &mut Option<(BufferId, u64)>,
                    now: u64| {
            let all = stand_in.requests();
            for request in all.into_iter().skip(requests.len()) {
                let replaced = match request {
                    Request::Show { id, point, .. } => on_plane.replace((id, point)),
                    Request::Detach => on_plane.take(),
                    _ => None,
                };
                if let (Some((id, point)), Releases::After(after)) = (replaced, releases) {
                    pending.push((now + after, id, point));
                }
                requests.push((now, request));
            }
        };
        for r in 1..=refreshes {
            *refresh.lock() = r;
            answers.refreshed(std::time::Duration::from_nanos(R));
            at(r, stand_in);
            for step in 0..10 {
                let now = r * R + step * R / 10;
                // The stand-in releases what came due.
                for &(due, id, point) in &pending {
                    if due <= now {
                        stand_in.release(id, point);
                    }
                }
                route.tick(now, R);
                note(&mut requests, &mut pending, &mut on_plane, now);
                if step != 3 {
                    continue;
                }
                // The guest's present, at its limit of two unanswered.
                let unanswered = shown_at.len() - log.lock().len();
                if unanswered >= 2 {
                    continue;
                }
                let frame = shown_at.len();
                shown_at.push(r);
                answers.shown(
                    Recorded {
                        frame,
                        log: Arc::clone(&log),
                        refresh: Arc::clone(&refresh),
                    },
                    answers.taken(),
                );
                let hold = Arc::new(DisplayHold {
                    span: None,
                    answers: Mutex::default(),
                    queued: true,
                    stamps: Default::default(),
                    handed: Default::default(),
                    unfinished: Default::default(),
                });
                let chose = route.frame(Frame {
                    now,
                    refresh: R,
                    candidate: Some(Candidate {
                        key: 1 + (frame as u64 % 2),
                        life: Arc::downgrade(&lives[frame % 2]),
                        layout: LAYOUT,
                        file: &file,
                        hold,
                    }),
                    blocked: None,
                    here: &here,
                    size: SIZE,
                });
                took.push(chose);
                if chose != Took::Plane {
                    route.presented(now);
                    own.push(now);
                }
                // Either path's draw lets go as it is scheduled.
                let drawn = answers.drawn();
                answers.let_go(drawn, LetGo::Scheduled);
                note(&mut requests, &mut pending, &mut on_plane, now);
            }
        }
        let answered = log
            .lock()
            .iter()
            .map(|&(frame, at)| (shown_at[frame], at))
            .collect();
        let counted = before
            .into_iter()
            .map(|(code, n)| {
                let now = crate::platform::counted(&code);
                (code, now - n)
            })
            .filter(|(_, n)| *n > 0)
            .collect();
        Run {
            took,
            answered,
            requests,
            counted,
            own,
        }
    }

    /// Every present was answered at the refresh after its show.
    fn on_time(run: &Run) {
        assert!(
            run.answered.len() >= run.took.len() - 1,
            "a present unanswered"
        );
        for &(shown, at) in &run.answered {
            assert_eq!(at, shown + 1, "an answer a refresh late");
        }
    }

    /// The count of `code` in a run.
    fn counted(run: &Run, code: &str) -> u64 {
        (run.counted.iter())
            .find(|(c, _)| c == code)
            .map_or(0, |(_, n)| *n)
    }

    /// A compositor that holds each surface it showed a whole refresh after the show that
    /// replaced it: the release is late, counted once; the route takes the buffer shown off the
    /// plane, and the frames after take today's path, counted; nothing is forced, as every point
    /// comes well before two refreshes after the detach; and every present is answered at the
    /// refresh after its show, as on today's path
    #[test]
    fn a_compositor_holding_the_replaced_buffer_a_refresh_answers_every_present_on_time() {
        let stand_in = StandIn::new(feedback(false));
        let run = guest(&stand_in, Releases::After(R), 12, |_, _| {});
        on_time(&run);
        assert_eq!(&run.took[..2], [Took::Plane, Took::Plane]);
        assert!(
            run.took[2..]
                .iter()
                .all(|t| *t == Took::Today(Some(Reason::LateRelease))),
            "{:?}",
            run.took
        );
        let late = run.took.len() as u64 - 2;
        assert_eq!(counted(&run, LATE_CODE), 1);
        assert_eq!(counted(&run, Reason::LateRelease.code()), late);
        assert_eq!(counted(&run, FORCED_CODE), 0);
        let kinds: Vec<&Request> = run.requests.iter().map(|(_, r)| r).collect();
        assert!(
            matches!(
                kinds[..],
                [
                    Request::Import(_, _),
                    Request::Show { .. },
                    Request::Import(_, _),
                    Request::Show { .. },
                    Request::Detach,
                ]
            ),
            "{kinds:?}"
        );
        assert!(stand_in.held().is_empty(), "every point released");
    }

    /// A compositor that never releases: the late release is counted, and the route first takes
    /// the buffer shown off the plane; only two refreshes after that detach took effect, with the
    /// window's own next present, not before, does the host signal the points still held itself,
    /// each counted, the plane never unmapped; from then on every frame takes
    /// today's path, the compositor's next feedback included, for the rest of the boot; and every
    /// present is answered at the refresh after its show
    #[test]
    fn a_compositor_that_never_releases_answers_every_present_on_time() {
        let stand_in = StandIn::new(feedback(false));
        let run = guest(&stand_in, Releases::Never, 16, |r, s| {
            if r == 10 {
                s.send_feedback(feedback(false));
            }
        });
        on_time(&run);
        assert_eq!(&run.took[..2], [Took::Plane, Took::Plane]);
        assert!(
            (run.took[2..].iter()).all(|t| *t == Took::Today(Some(Reason::LateRelease))),
            "{:?}",
            run.took
        );
        let detach = (run.requests.iter())
            .find(|(_, r)| *r == Request::Detach)
            .map(|(t, _)| *t)
            .expect("a detach");
        let forced: Vec<(u64, &Request)> = (run.requests.iter())
            .filter(|(_, r)| matches!(r, Request::Forced { .. }))
            .map(|(t, r)| (*t, r))
            .collect();
        assert_eq!(forced.len(), 2, "both points held: {:?}", run.requests);
        let applied = *(run.own.iter())
            .find(|&&t| t >= detach)
            .expect("a present of the window's own after the detach");
        let two_refreshes = (FORCE * R as f64) as u64;
        for (t, _) in &forced {
            assert!(*t >= applied + two_refreshes, "forced before two refreshes");
            assert!(*t < applied + two_refreshes + R / 5, "forced late");
        }
        assert_eq!(counted(&run, UNMAPPED_CODE), 0);
        let after_detach: Vec<&Request> = (run.requests.iter())
            .skip_while(|(_, r)| *r != Request::Detach)
            .map(|(_, r)| r)
            .collect();
        assert!(
            (after_detach.iter()).all(|r| matches!(r, Request::Detach | Request::Forced { .. })),
            "no show after the detach: {after_detach:?}"
        );
        assert_eq!(counted(&run, LATE_CODE), 1);
        assert_eq!(counted(&run, FORCED_CODE), 2);
        assert_eq!(
            counted(&run, Reason::LateRelease.code()),
            run.took.len() as u64 - 2
        );
        assert!(stand_in.held().is_empty());
    }

    /// A compositor whose feedback for the plane lists the surface's format and modifier in a
    /// tranche it may scan out of: no frame is shown on the plane, the first included, nothing is
    /// imported, and each frame takes today's path, counted; every present is answered on time
    #[test]
    fn a_scanout_tranche_takes_todays_path_before_any_frame() {
        let stand_in = StandIn::new(feedback(true));
        let run = guest(&stand_in, Releases::After(R / 50), 8, |_, _| {});
        on_time(&run);
        assert!(
            (run.took.iter()).all(|t| *t == Took::Today(Some(Reason::Scanout))),
            "{:?}",
            run.took
        );
        assert!(run.requests.is_empty(), "{:?}", run.requests);
        assert_eq!(counted(&run, Reason::Scanout.code()), run.took.len() as u64);
    }

    /// A compositor that refuses the import (`failed`): each surface's import is asked once, and
    /// answered once, and each frame takes today's path, counted; every present is answered on
    /// time
    #[test]
    fn an_import_the_compositor_fails_takes_todays_path() {
        let stand_in = StandIn::new(feedback(false));
        stand_in.state().refuses_imports = true;
        let run = guest(&stand_in, Releases::After(R / 50), 8, |_, _| {});
        on_time(&run);
        assert!(
            (run.took.iter()).all(|t| *t == Took::Today(Some(Reason::ImportRefused))),
            "{:?}",
            run.took
        );
        let kinds: Vec<&Request> = run.requests.iter().map(|(_, r)| r).collect();
        assert!(
            matches!(
                kinds[..],
                [
                    Request::Import(a, _),
                    Request::Failed(fa),
                    Request::Import(b, _),
                    Request::Failed(fb),
                ] if a == fa && b == fb
            ),
            "{kinds:?}"
        );
        assert_eq!(
            counted(&run, Reason::ImportRefused.code()),
            run.took.len() as u64
        );
    }

    /// A compositor that releases at once keeps every frame on the plane, the two surfaces
    /// imported once each and shown in turn, nothing counted
    #[test]
    fn a_compositor_that_releases_at_once_keeps_every_frame_on_the_plane() {
        let stand_in = StandIn::new(feedback(false));
        let run = guest(&stand_in, Releases::After(R / 50), 8, |_, _| {});
        on_time(&run);
        assert!(
            (run.took.iter()).all(|t| *t == Took::Plane),
            "{:?}",
            run.took
        );
        let imports = (run.requests.iter())
            .filter(|(_, r)| matches!(r, Request::Import(..)))
            .count();
        assert_eq!(imports, 2);
        assert!(run.counted.is_empty(), "{:?}", run.counted);
    }

    /// Each kind of line the route logs is logged once a route, and counted every frame it
    /// recurs: a plane that is not made, a frame's reason for today's path, and an import the
    /// compositor refused, of either surface
    #[test]
    fn each_kind_of_line_is_logged_once_a_route_and_counted_every_frame() {
        let logs = reims_vgpu_vulkan::core::testkit::logs::capture();

        let unready = StandIn::new(feedback(false));
        unready.state().missing = Some("no wp_viewporter".into());
        let run = guest(&unready, Releases::After(R / 50), 8, |_, _| {});
        assert!(run.took.len() > 2, "{:?}", run.took);
        assert_eq!(
            counted(&run, Reason::NoGlobals.code()),
            run.took.len() as u64
        );
        let all = logs.take();
        let count = |text: &str| (all.iter()).filter(|(_, _, m)| m.contains(text)).count();
        assert_eq!(count("the window's plane is not made"), 1, "{all:?}");
        assert_eq!(count(Reason::NoGlobals.code()), 1, "{all:?}");

        let refusing = StandIn::new(feedback(false));
        refusing.state().refuses_imports = true;
        let run = guest(&refusing, Releases::After(R / 50), 8, |_, _| {});
        assert_eq!(
            counted(&run, Reason::ImportRefused.code()),
            run.took.len() as u64
        );
        let all = logs.take();
        let count = |text: &str| (all.iter()).filter(|(_, _, m)| m.contains(text)).count();
        assert_eq!(count("did not import"), 1, "{all:?}");
        assert_eq!(count(Reason::ImportRefused.code()), 1, "{all:?}");
    }

    /// A compositor that has not yet sent its globals: each frame takes today's path, counted
    /// pending and logged once, the plane asked again at each frame and waited on at none, and
    /// nothing else asked of it; once they come, the frames take the plane. Every present is
    /// answered on time
    #[test]
    fn frames_take_today_s_path_counted_pending_until_the_compositor_s_globals_come() {
        let logs = reims_vgpu_vulkan::core::testkit::logs::capture();
        let stand_in = StandIn::new(feedback(false));
        stand_in.state().globals_unsent = true;
        let run = guest(&stand_in, Releases::After(R / 50), 8, |r, s| {
            if r == 5 {
                s.state().globals_unsent = false;
            }
        });
        on_time(&run);
        let pending = Took::Today(Some(Reason::Pending));
        let before = run.took.iter().take_while(|t| **t == pending).count();
        assert!(before >= 3, "{:?}", run.took);
        assert!(
            (run.took[before..].iter()).all(|t| *t == Took::Plane),
            "{:?}",
            run.took
        );
        assert_eq!(counted(&run, Reason::Pending.code()), before as u64);
        let all = logs.take();
        let lines = (all.iter())
            .filter(|(_, _, m)| m.contains(Reason::Pending.code()))
            .count();
        assert_eq!(lines, 1, "{all:?}");
        assert!(
            !run.requests[..].iter().any(|(at, _)| *at < 5 * R),
            "{:?}",
            run.requests
        );
    }

    /// An answer that never comes, the globals', the feedback's or an import's, keeps every frame
    /// on today's path, counted pending at each, and asks nothing more of the compositor than the
    /// one import a surface; every present is answered on time
    #[test]
    fn an_answer_that_never_comes_keeps_every_frame_on_today_s_path_counted_pending() {
        let pending = Took::Today(Some(Reason::Pending));
        let unsent = StandIn::new(feedback(false));
        unsent.state().globals_unsent = true;
        let no_feedback = StandIn::default();
        let unanswered = StandIn::new(feedback(false));
        unanswered.state().imports_unanswered = true;
        for (stand_in, imports) in [(unsent, 0), (no_feedback, 0), (unanswered, 2)] {
            let run = guest(&stand_in, Releases::After(R / 50), 8, |_, _| {});
            on_time(&run);
            assert!(run.took.iter().all(|t| *t == pending), "{:?}", run.took);
            assert_eq!(counted(&run, Reason::Pending.code()), run.took.len() as u64);
            let asked = (run.requests.iter())
                .filter(|(_, r)| matches!(r, Request::Import(..)))
                .count();
            assert_eq!(asked, imports, "{:?}", run.requests);
            assert_eq!(asked, run.requests.len(), "{:?}", run.requests);
        }
    }

    /// An import the compositor answers at a later frame: the frames before its answer take
    /// today's path, counted pending, the import asked once a surface; the frames after take the
    /// plane
    #[test]
    fn an_import_answered_at_a_later_frame_takes_the_plane_from_its_answer() {
        let stand_in = StandIn::new(feedback(false));
        stand_in.state().imports_unanswered = true;
        let run = guest(&stand_in, Releases::After(R / 50), 8, |r, s| {
            if r == 4 {
                s.state().imports_unanswered = false;
            }
        });
        on_time(&run);
        let pending = Took::Today(Some(Reason::Pending));
        let before = run.took.iter().take_while(|t| **t == pending).count();
        assert!(before >= 2, "{:?}", run.took);
        assert!(
            (run.took[before..].iter()).all(|t| *t == Took::Plane),
            "{:?}",
            run.took
        );
        let imports = (run.requests.iter())
            .filter(|(_, r)| matches!(r, Request::Import(..)))
            .count();
        assert_eq!(imports, 2, "{:?}", run.requests);
    }

    /// A key a later surface takes again, the surface that had it gone: the later surface is
    /// imported anew and shown, never the buffer of the surface gone; that buffer is let go of
    /// once the compositor released it
    #[test]
    fn a_key_a_later_surface_takes_again_is_imported_anew() {
        let stand_in = StandIn::new(feedback(false));
        let mut route = DirectRoute::new(stand_in.plane());
        let here = |node: (u32, u32)| Some(node == GPU);
        let file = || std::fs::File::open("/dev/null").ok().map(OwnedFd::from);
        let mut frame = |now: u64, life: &Arc<()>| {
            route.frame(Frame {
                now,
                refresh: R,
                candidate: Some(Candidate {
                    key: 1,
                    life: Arc::downgrade(life),
                    layout: LAYOUT,
                    file: &file,
                    hold: Arc::new(DisplayHold {
                        span: None,
                        answers: Mutex::default(),
                        queued: true,
                        stamps: Default::default(),
                        handed: Default::default(),
                        unfinished: Default::default(),
                    }),
                }),
                blocked: None,
                here: &here,
                size: SIZE,
            })
        };
        let first = Arc::new(());
        assert_eq!(frame(R, &first), Took::Plane);
        drop(first);
        let second = Arc::new(());
        assert_eq!(frame(2 * R, &second), Took::Plane);
        let requests = stand_in.requests();
        let imported: Vec<BufferId> = (requests.iter())
            .filter_map(|r| match r {
                Request::Import(id, _) => Some(*id),
                _ => None,
            })
            .collect();
        let shown: Vec<BufferId> = (requests.iter())
            .filter_map(|r| match r {
                Request::Show { id, .. } => Some(*id),
                _ => None,
            })
            .collect();
        assert_eq!(imported.len(), 2, "{requests:?}");
        assert_eq!(shown, imported, "{requests:?}");
        let gone = imported[0];
        assert!(!requests.contains(&Request::Forget(gone)), "{requests:?}");
        let point = stand_in.held()[0].1;
        stand_in.release(gone, point);
        assert_eq!(frame(3 * R, &second), Took::Plane);
        assert!(
            stand_in.requests().contains(&Request::Forget(gone)),
            "{:?}",
            stand_in.requests()
        );
    }

    /// A surface shown before its writers finished is not given to the compositor, which would not
    /// wait for them: the window draws it, and the plane takes the next one, finished.
    #[test]
    fn a_surface_whose_writers_still_run_stays_off_the_plane() {
        let stand_in = StandIn::new(feedback(false));
        let mut route = DirectRoute::new(stand_in.plane());
        let here = |node: (u32, u32)| Some(node == GPU);
        let file = || std::fs::File::open("/dev/null").ok().map(OwnedFd::from);
        let life = Arc::new(());
        let mut frame = |now: u64, unfinished: bool| {
            let hold = a_hold();
            (hold.unfinished).store(unfinished, std::sync::atomic::Ordering::Release);
            route.frame(Frame {
                now,
                refresh: R,
                candidate: Some(Candidate {
                    key: 1,
                    life: Arc::downgrade(&life),
                    layout: LAYOUT,
                    file: &file,
                    hold,
                }),
                blocked: None,
                here: &here,
                size: SIZE,
            })
        };
        assert_eq!(frame(R, true), Took::Today(Some(Reason::Unfinished)));
        let shows = |r: &Request| matches!(r, Request::Show { .. });
        assert!(!stand_in.requests().iter().any(shows));
        assert_eq!(frame(2 * R, false), Took::Plane);
        assert_eq!(frame(3 * R, true), Took::Today(Some(Reason::Unfinished)));
    }

    /// A display hold of a queued present's.
    fn a_hold() -> Arc<DisplayHold> {
        Arc::new(DisplayHold {
            span: None,
            answers: Mutex::default(),
            queued: true,
            stamps: Default::default(),
            handed: Default::default(),
            unfinished: Default::default(),
        })
    }

    /// A route over `stand_in` that showed surface 1 at a refresh and surface 2, replacing it, at
    /// the next: the route, surface 1's hold, and the surfaces' lives.
    fn shown_twice(stand_in: &StandIn) -> (DirectRoute, Arc<DisplayHold>, [Arc<()>; 2]) {
        let mut route = DirectRoute::new(stand_in.plane());
        let here = |node: (u32, u32)| Some(node == GPU);
        let file = || std::fs::File::open("/dev/null").ok().map(OwnedFd::from);
        let lives = [Arc::new(()), Arc::new(())];
        let first = a_hold();
        for (n, hold) in [(1_u64, Arc::clone(&first)), (2, a_hold())] {
            let life = if n == 1 { &lives[0] } else { &lives[1] };
            let took = route.frame(Frame {
                now: n * R,
                refresh: R,
                candidate: Some(Candidate {
                    key: n,
                    life: Arc::downgrade(life),
                    layout: LAYOUT,
                    file: &file,
                    hold,
                }),
                blocked: None,
                here: &here,
                size: SIZE,
            });
            assert_eq!(took, Took::Plane);
        }
        (route, first, lives)
    }

    /// A route forced off the plane for the rest of the boot (`shown_twice`, then the looks to
    /// FORCE): the route, the stand-in and the surfaces' lives.
    fn forced() -> (DirectRoute, StandIn, [Arc<()>; 2]) {
        let stand_in = StandIn::new(feedback(false));
        let (mut route, _first, lives) = shown_twice(&stand_in);
        let (wake, _) = route.look(2 * R, R);
        let at = 2 * R + wake.expect("a look at LATE");
        route.look(at, R);
        route.presented(at);
        let (wake, _) = route.look(at, R);
        route.look(at + wake.expect("a look at FORCE"), R);
        assert_eq!(route.off, Off::Forced);
        (route, stand_in, lives)
    }

    /// A frame of surface `key`, of `life`, at `now`, ruled out by `blocked` where given.
    fn a_frame(
        route: &mut DirectRoute,
        now: u64,
        key: u64,
        life: &Arc<()>,
        blocked: Option<Reason>,
    ) -> Took {
        let here = |node: (u32, u32)| Some(node == GPU);
        let file = || std::fs::File::open("/dev/null").ok().map(OwnedFd::from);
        route.frame(Frame {
            now,
            refresh: R,
            candidate: Some(Candidate {
                key,
                life: Arc::downgrade(life),
                layout: LAYOUT,
                file: &file,
                hold: a_hold(),
            }),
            blocked,
            here: &here,
            size: SIZE,
        })
    }

    /// The compositor's events never wait in the plane's queue while frames skip the plane: each
    /// frame takes them, a frame forced off the plane for the rest of the boot and one its own
    /// state rules out alike, and so does each look the route makes; the most one take took, and
    /// the most format tables, go to the summary
    #[test]
    fn frames_that_skip_the_plane_still_take_the_compositor_s_events() {
        window_times::count();
        let (mut route, stand_in, lives) = forced();
        let _ = window_times::take();
        for _ in 0..3 {
            stand_in.send_feedback(feedback(false));
        }
        a_frame(&mut route, 9 * R, 1, &lives[0], None);
        let period = window_times::take();
        assert_eq!(
            (period.plane_events_most, period.plane_tables_most),
            (3, 3),
            "{period:?}"
        );
        for n in 0..3 {
            stand_in.send_feedback(feedback(false));
            let took = a_frame(&mut route, (10 + n) * R, 1, &lives[0], None);
            assert_eq!(took, Took::Today(Some(Reason::LateRelease)));
            assert_eq!(stand_in.state().untaken, 0, "forced, frame {n}");
        }

        let stand_in = StandIn::new(feedback(false));
        let (mut route, _first, lives) = shown_twice(&stand_in);
        for (id, point) in stand_in.held() {
            stand_in.release(id, point);
        }
        for n in 0..3 {
            stand_in.send_feedback(feedback(false));
            let took = a_frame(&mut route, (3 + n) * R, 1, &lives[0], Some(Reason::Cursor));
            assert_eq!(took, Took::Today(Some(Reason::Cursor)));
            assert_eq!(stand_in.state().untaken, 0, "blocked, frame {n}");
        }

        let stand_in = StandIn::new(feedback(false));
        let (mut route, _first, _lives) = shown_twice(&stand_in);
        stand_in.send_feedback(feedback(false));
        assert!(route.look(2 * R, R).0.is_some(), "the route waits");
        assert_eq!(stand_in.state().untaken, 0, "a look");
    }

    /// The compositor's presents of the plane's commits reach the summary, their count and their
    /// times after their commits, and nothing else: a route whose compositor presents its commits
    /// takes each frame and look, and asks the plane each request, as one whose compositor says
    /// nothing of them
    #[test]
    fn a_presented_time_reaches_the_summary_and_no_decision() {
        window_times::count();
        let mut runs = Vec::new();
        for presents in [false, true] {
            let stand_in = StandIn::new(feedback(false));
            let (mut route, _first, lives) = shown_twice(&stand_in);
            let _ = window_times::take();
            if presents {
                stand_in.present(4_000_000);
                stand_in.present(9_000_000);
            }
            for (id, point) in stand_in.held() {
                stand_in.release(id, point);
            }
            let took = a_frame(&mut route, 3 * R, 1, &lives[0], None);
            if presents {
                stand_in.present(6_000_000);
            }
            let looked = route.look(3 * R + R / 2, R);
            let period = window_times::take();
            runs.push((took, looked, stand_in.requests(), period.plane_presented));
        }
        let [
            (took, looked, requests, none),
            (took_p, looked_p, requests_p, presented),
        ] = &runs[..]
        else {
            unreachable!()
        };
        assert_eq!(*took, Took::Plane);
        assert_eq!((took, looked, requests), (took_p, looked_p, requests_p));
        assert_eq!(*none, window_times::Spans::default());
        assert_eq!(
            *presented,
            window_times::Spans {
                count: 3,
                total: std::time::Duration::from_millis(19),
                longest: std::time::Duration::from_millis(9),
            }
        );
    }

    /// The buffers the stand-in imported, in order.
    fn imported(stand_in: &StandIn) -> Vec<BufferId> {
        (stand_in.requests().iter())
            .filter_map(|r| match r {
                Request::Import(id, _) => Some(*id),
                _ => None,
            })
            .collect()
    }

    /// A surface gone is let go of at the next frame whatever it takes, once the plane neither
    /// shows nor waits on it: a frame forced off the plane for the rest of the boot lets go of
    /// both surfaces it showed; a frame its own state rules out lets go of the replaced one at
    /// once, and of the one it took off the plane once the compositor released it
    #[test]
    fn a_gone_surface_s_import_is_let_go_of_while_frames_skip_the_plane() {
        let (mut route, stand_in, lives) = forced();
        let [a, b] = imported(&stand_in)[..] else {
            panic!("{:?}", stand_in.requests())
        };
        drop(lives);
        let later = Arc::new(());
        let took = a_frame(&mut route, 10 * R, 3, &later, None);
        assert_eq!(took, Took::Today(Some(Reason::LateRelease)));
        let requests = stand_in.requests();
        assert!(
            requests.contains(&Request::Forget(a)) && requests.contains(&Request::Forget(b)),
            "forced: {requests:?}"
        );

        let stand_in = StandIn::new(feedback(false));
        let (mut route, _first, lives) = shown_twice(&stand_in);
        let [a, b] = imported(&stand_in)[..] else {
            panic!("{:?}", stand_in.requests())
        };
        for (id, point) in stand_in.held() {
            stand_in.release(id, point);
        }
        drop(lives);
        let took = a_frame(&mut route, 3 * R, 3, &later, Some(Reason::Cursor));
        assert_eq!(took, Took::Today(Some(Reason::Cursor)));
        let requests = stand_in.requests();
        assert!(
            requests.contains(&Request::Forget(a)),
            "blocked: {requests:?}"
        );
        assert!(
            !requests.contains(&Request::Forget(b)),
            "still shown: {requests:?}"
        );
        for (id, point) in stand_in.held() {
            stand_in.release(id, point);
        }
        a_frame(&mut route, 4 * R, 3, &later, Some(Reason::Cursor));
        assert!(
            stand_in.requests().contains(&Request::Forget(b)),
            "released: {:?}",
            stand_in.requests()
        );
    }

    /// Draws that stop while the compositor still reads a replaced surface: the route's looks
    /// alone, with no frame drawn at all, let go of its hold once the compositor releases it; where
    /// it never does, the look past LATE detaches the plane and asks the window for a frame of its
    /// own, and the look past FORCE signals the point and lets go of the holds. A route that shows
    /// nothing looks with no deadline and asks no frame
    #[test]
    fn looks_alone_let_go_of_a_released_hold_and_end_one_never_released() {
        let mut inert = DirectRoute::new(StandIn::new(feedback(false)).plane());
        assert_eq!(inert.look(R, R), (None, false));

        let stand_in = StandIn::new(feedback(false));
        let (mut route, first, _lives) = shown_twice(&stand_in);
        assert_eq!(
            Arc::strong_count(&first),
            2,
            "held while the compositor reads it"
        );
        let (wake, redraw) = route.look(2 * R, R);
        assert!(!redraw);
        let wake = wake.expect("a look at LATE");
        assert!(wake <= refreshes(LATE, R) + 1, "{wake}");
        let (id, point) = stand_in.held()[0];
        stand_in.release(id, point);
        assert_eq!(route.look(2 * R + wake, R), (None, false));
        assert_eq!(Arc::strong_count(&first), 1, "let go of at the look");
        let ended = |r: &Request| matches!(r, Request::Detach | Request::Forced { .. });
        let requests = stand_in.requests();
        assert!(!requests.iter().any(ended), "{requests:?}");

        let stand_in = StandIn::new(feedback(false));
        let (mut route, first, _lives) = shown_twice(&stand_in);
        let (wake, _) = route.look(2 * R, R);
        let at = 2 * R + wake.expect("a look at LATE");
        let (_, redraw) = route.look(at, R);
        assert!(
            redraw,
            "the detach is applied with the window's own present"
        );
        assert_eq!(stand_in.requests().last(), Some(&Request::Detach));
        route.presented(at);
        let (wake, _) = route.look(at, R);
        let at = at + wake.expect("a look at FORCE");
        assert_eq!(route.look(at, R), (None, false));
        assert!(
            (stand_in.requests().iter()).any(|r| matches!(r, Request::Forced { .. })),
            "{:?}",
            stand_in.requests()
        );
        assert_eq!(Arc::strong_count(&first), 1);
    }

    /// A late release's detach that no present of the window's own ever applies, the window drawing
    /// no frame at all: the route's looks alone unmap the plane APPLY refreshes after the detach,
    /// and signal the points still owed FORCE refreshes after the unmap, letting go of the holds;
    /// the plane is never unmapped where the window's own present applied the detach, and the
    /// points are then signalled FORCE refreshes after that present
    #[test]
    fn a_detach_no_present_applies_is_ended_by_the_looks_alone() {
        let stand_in = StandIn::new(feedback(false));
        let (mut route, first, _lives) = shown_twice(&stand_in);
        let (wake, _) = route.look(2 * R, R);
        let at = 2 * R + wake.expect("a look at LATE");
        let (wake, redraw) = route.look(at, R);
        assert!(redraw);
        assert_eq!(stand_in.requests().last(), Some(&Request::Detach));
        assert_eq!(wake, Some(refreshes(APPLY, R)), "a look at APPLY");
        let at = at + refreshes(APPLY, R);
        let (wake, redraw) = route.look(at, R);
        assert!(!redraw);
        assert_eq!(stand_in.requests().last(), Some(&Request::Unmap));
        assert_eq!(
            wake,
            Some(refreshes(FORCE, R)),
            "a look at FORCE, from the unmap"
        );
        assert_eq!(route.look(at + refreshes(FORCE, R) - 1, R).0, Some(1));
        assert!(
            !stand_in
                .requests()
                .iter()
                .any(|r| matches!(r, Request::Forced { .. }))
        );
        assert_eq!(route.look(at + refreshes(FORCE, R), R), (None, false));
        let forced = (stand_in.requests().iter())
            .filter(|r| matches!(r, Request::Forced { .. }))
            .count();
        assert_eq!(forced, 2, "{:?}", stand_in.requests());
        assert_eq!(Arc::strong_count(&first), 1, "the holds let go of");

        let stand_in = StandIn::new(feedback(false));
        let (mut route, _first, _lives) = shown_twice(&stand_in);
        let (wake, _) = route.look(2 * R, R);
        let at = 2 * R + wake.expect("a look at LATE");
        let (_, redraw) = route.look(at, R);
        assert!(redraw);
        let presented = at + R / 2;
        route.presented(presented);
        let (wake, _) = route.look(presented, R);
        assert_eq!(wake, Some(refreshes(FORCE, R)), "FORCE from the present");
        assert_eq!(
            route.look(presented + refreshes(FORCE, R), R),
            (None, false)
        );
        assert!(!stand_in.requests().contains(&Request::Unmap));
    }
}
