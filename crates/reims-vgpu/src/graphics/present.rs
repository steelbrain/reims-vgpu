//! [`PresentQueue`]: the display pipe's presents (`PRESENT_SURFACE`), each shown once the command
//! buffers that write its surface's copy have finished, or, in a window that draws through the GPU's
//! queue, once that queue has them, in the order the guest made them.
//!
//! **What a present waits for.** A compositor commits the command buffer that draws its frame
//! into an IOSurface, then submits the display pipe's transaction for that surface, without
//! waiting for the buffer to finish. The buffer rides its queue's own ring, the present ring 0,
//! and the host takes each on its own thread, so the present can reach the host before the
//! buffer has run, or before the host has even taken it. Each process that commits a buffer
//! writing a surface's copy names it in the copy's [`RgfxSurfaceWriters`] before its commit
//! returns (its queue and the buffer's seqno on the queue's ring), so a present reads there which
//! buffers it must see: it is shown once the host has posted each one's `CB_COMPLETE`, and only
//! those. A buffer of another queue, or one that writes another surface, holds nothing. A writer
//! names a queue the host holds from the queue's create on: the device tells the host of the
//! queue before it answers the create ([`PresentQueue::queue_made`]), and the guest names a
//! queue's buffers only after the answer, however late the queue's service thread has the
//! decoder make its handle. A writer naming a queue the host does not hold (never made, destroyed,
//! closed, or ended by the device's reset) holds nothing.
//!
//! A present whose writers have all finished, with none before it waiting, is shown at once; the
//! others wait in order, and each `CB_COMPLETE` shows those at the front that are ready, so a
//! present never overtakes one made before it. Each display's presents keep their own order: on
//! a device of several displays a present of one display never waits for another's. A process publishes a buffer on its queue's ring
//! before it names it a writer, so a writer whose seqno is past every seqno its queue's ring has
//! published when the present comes names no buffer, and holds nothing: a seqno the guest wrote
//! wrong never holds its display's presents. A failed buffer finishes as a completed one does
//! (its `CB_COMPLETE` carries the failure). A queue's completions, posted in its order, say how far
//! it has finished; a failure the host posts at once instead, ahead of buffers before it that may
//! still run (one it neither carried out nor stood in for: a buffer of a queue its process does
//! not hold, or one whose queue made no command buffer for it or its stand-in), finishes that
//! buffer alone. A queue's destroy, or its context's close, drops what the
//! presents wait for of it: no buffer of it will finish.
//!
//! A present of a surface whose device cache holds an older CPU generation than the present's
//! waits too for the fill the host commits for it on taking the present (`decode/surface_cache.rs`):
//! it is shown once that fill has finished, which tells the queue ([`PresentQueue::filled`]), so
//! the display's presents' lane that carries the present out (`reims-vgpu-graphics`' device) waits
//! for nothing on the GPU.
//!
//! **Drawn behind its writers.** A window that draws through its swapchain shows a present before
//! its writers have finished, once the GPU's queue has their work. The runtime hands every queue's
//! work to the GPU's one queue in the order of its commits, each command buffer's behind all before
//! it, so a draw committed after the writers reads the picture they leave, and starts as they end:
//! it waits neither for word of their end to reach the window's thread, nor for what the guest
//! commits after them meanwhile, which a draw committed at their end would run behind.
//! Measured before and after with a guest's browser at 120 Hz, a present's draw ended sooner on
//! each of four GPUs: by 0.1 to 0.3 ms in the mean on a page that draws little, where nearly every
//! picture came within a refresh either way, and by 0.3 to 3.2 ms on pages with a 3D scene.
//!
//! Each command buffer marks its queue as its work goes ([`QueueTaken`]), and asks a window for a
//! frame where a present of its display waited for no more than that ([`Awaited`]). The window's
//! render thread shows what may be drawn once it has an image to draw into, so it draws the newest
//! ([`PresentQueue::show_behind`]), and a present it shows asks for no frame after. The guest's
//! answer still waits for the writers' end ([`PresentAnswers::shown_unfinished`]): the guest sees
//! what it would with its presents shown then, and is held back by its two unanswered as before.
//!
//! These are shown at their writers' end, as in a display with no window:
//! - a surface that a write may reach around the GPU's queue, the guest's CPU's or the host's video's
//!   ([`DisplayHold`]'s `queued`), the scanout, and a present that keeps what the display shows;
//! - one whose writer is a buffer of the host's video or comes behind one unfinished on its queue,
//!   and one whose surface's fill has not finished;
//! - one whose writer the GPU's queue never has: it failed first, or its queue went. A writer held
//!   back, for an event or for room, is waited for until it goes;
//! - every present after one of these, until that one is shown;
//! - in a window that Direct3D presents, whose thread waits for each draw's end, and in one whose
//!   plane takes its frames (`direct`), which the window system would show without the wait.
//!
//! **A present that waits long.** The display's picture stands still while its first present waits.
//! Once that one has waited [`STANDS`] of the display's refreshes ([`PresentQueue::refreshed`]), the
//! display's window says so and gives the person the host's keys back
//! ([`reims_vgpu_window::Window::await_frame`]), until a present is shown. Refreshes are counted, not
//! the clock, so a host that slept, or a device stopped for a save, makes no wait long.
//!
//! **What a present holds.** A present holds its surface's region block from its taking
//! ([`DisplayHold`]): while it waits, while the display shows it (until the next present, or the
//! device's reset), and in each window draw of it until the draw has finished on the GPU, which
//! may come after the next present. A `BLOCK_RELEASE` of the block is answered only once no hold
//! of it is left, so the window never reads a block the kext has given out again, nor a surface's
//! pages its system has; the holds a present's show lets go of are let go of past the queue's
//! lock, so a release answered there holds up no present.
//!
//! [`PresentAnswers`]: when a shown present is answered. The guest's display pipe completes a
//! transaction on its answer, and holds at most two unanswered (the kext's `kMaxOutstanding`),
//! so the answer says the frame is on the display, as a display's flip completes at the vblank
//! that latches it: it is given at the first refresh of the device's display after its show (the
//! refresh thread, [`reims_vgpu_graphics::Host::refreshed`], after that refresh's `VBLANK`),
//! whether or not the host's window has drawn it yet: the device's display shows it from that
//! refresh on, whatever the window does, and the guest's compositor must not wait on the window.
//! A guest that presents once a vblank so never meets its limit of two: each frame is answered at
//! the vblank after its show, as a Mac's display answers a flip at the vblank that latches it.
//!
//! What an answer frees is the surface of every present before it, never its own: the guest
//! completes its transactions oldest first, and a transaction's completion tells its compositor
//! that the surface it showed is on the display, and that the surfaces shown before it are not,
//! so the compositor draws into those again, as it would on a Mac whose display scans the shown
//! surface out until the next flip. So the answers go in the order the presents were shown, and
//! none while a window draw of an earlier present, which may copy out of that present's surface,
//! could still run after the guest's next write of it: each draw holds the answers of the
//! presents after the one whose surface it may read until it lets go of them
//! ([`PresentAnswers::let_go`]). A draw of a surface whose every write is the platform's work (a
//! device cache's) lets go as it is scheduled: the guest commits its next write of the surface
//! after the answer, and the platform's one queue runs that write after the draw, however long
//! the draw then waits on the GPU (`DrawnPresents::after`, in `graphics.rs`, names the rule and
//! the test that pins it). A draw of a surface a write may reach around that queue (the guest's
//! CPU, the host's video) lets go once it has finished on the GPU. A present whose own draw
//! holds is answered, and holds the answers after it until its draw lets go. Answered out of
//! order, a present the window had not drawn freed the surface of a draw still running on the
//! GPU; the compositor's next frame then landed in it under the copy, and the window showed that
//! newer frame, then the older one it had presented between, then the newer again. Waiting for a
//! present's own draw instead held its answer a refresh where the draw ended past the first
//! refresh after its show (an RTX 5080 Laptop GPU at 30 frames a second: the show 6.0 ms after a
//! 120 Hz refresh, the draw done 5.2 ms later), which the guest saw as a frame a refresh late.
//! Waiting for each draw to finish held the answers behind the guest's own work queued on the GPU
//! ahead of the draw: an Iris Xe under a 3D benchmark's scene answered its presents 47.5 ms after
//! their show at the median, 993 of 1011 with their own draw still running, and the scene
//! presented 10.2 frames a second against its own 26.4 (**measured** 2026-11-21, job
//! 63530).
//!
//! **Where a present's time goes.** Each answer is logged at debug, on [`TIMING`]'s target:
//! how long after the device's last refresh its `PRESENT_SURFACE` was taken, how long it waited
//! for its writers and fill to be shown, how long after its show the window's first draw of it
//! let go of the answers it held, as it was scheduled or as it finished ([`LetGo`]), and at
//! which refresh it was answered. It tells a present the host answers a refresh late (its show
//! or its draw's let-go past the first refresh after its take) from one the guest's compositor
//! sent late in the refresh, which a guest's present latency alone does not. A display with no
//! window to draw it (a headless device, or a window with no sink) answers each present at its
//! show, and logs its line there, naming the last refresh before its show as the one that
//! answered it ([`PresentAnswers::answered_at_show`]); the host's summary counts those answers
//! too.
//!
//! A present shown late is logged once more, at its show, on the same target, unless it was drawn
//! behind its writers: one whose show came
//! [`LATE_TIMES`] times the median of the last [`LATE_WINDOW`] presents' or more after its take
//! (while fewer than [`LATE_LEAST`] were shown, one a writer held past its take), or after a
//! refresh of its display that came after its take, which its answer then waits a refresh more
//! for. The line names its writer that finished last after its take, its queue, context and
//! seqno, with when the host first saw that buffer (its doorbell's answer or its take from its
//! ring, whichever came first), when its walk's job began on its lane and when its commit to rt
//! returned ([`PresentQueue::buffer_committed`]), when the GPU ran it, as its `CB_COMPLETE` says
//! ([`Ran`]), when rt's completed handler of it entered ([`with_handled`]), and when its
//! completion was posted, against the present's take and on the host's monotonic clock, or says
//! that none of its writers finished after its take. A buffer its walk could cut into parts
//! (`decode/split.rs`) has a `CB_COMPLETE` that starts at its first part's start and ends its
//! parts' GPU time summed after that, before its last part's own end by the GPU's gaps between
//! its parts: its line gives its last part's own end and those gaps, and times its handler's
//! entry from that end ([`Cut`]); where its handler did not say whether it was cut, the line says
//! what its `CB_COMPLETE`'s times are. And where the present waited for its
//! surface's fill, when that fill was seen done and the size of the surface's block. What it needs
//! is kept only where the line is on ([`Late`]). The guest's `CB_SUBMITTED` is no stamp of the
//! commit: it is posted only where the guest asks, at the buffer's take or its doorbell's answer.
//!
//! [`RgfxSurfaceWriters`]: reims_vgpu_graphics::wire::RgfxSurfaceWriters

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Weak};
use std::time::Duration;

use reims_vgpu_graphics::open_wait::OpenWait;
use reims_vgpu_graphics::wire::{RGFX_CONTEXT_OBJ_ID_SHIFT, RGFX_STATUS_OK, RgfxSurfaceWriter};
use reims_vgpu_graphics::{CompletionPoster, PresentAnswer};
use reims_vgpu_vulkan::core::num::{ToU64 as _, ToUsize as _};
use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::command::ScheduledHandler;
use reims_vgpu_vulkan::core::platform::os::clock::MonoTime;
use reims_vgpu_vulkan::core::sync::Mutex;

use super::color::ColorChange;
use super::compile::Now;
use super::decode::FillWait;
use super::{DisplayHold, Presented, ShownTexture, Shows};

/// How long a display's first present waits, in its display's refreshes, before its window says
/// that the picture stands (the module doc). A frame of a second is slow, not a stand; past this a
/// person looks for a way out.
const STANDS: Duration = Duration::from_secs(3);

/// The presents waiting for their surfaces' writers, and how far each queue has finished.
pub(crate) struct PresentQueue<P: Platform> {
    /// What each display shows, display `i`'s at index `i`, which a present of it changes when it
    /// is shown.
    presented: Vec<Arc<Presented<P>>>,
    /// The queues' progress and the presents waiting, under one lock, so a completion and a
    /// present never miss each other.
    state: Mutex<State<P>>,
    /// The tests can stop one present after it has read its writers' rings.
    #[cfg(test)]
    pub(super) before_push: Mutex<Option<Box<dyn FnOnce() + Send>>>,
}

/// The writers whose rings we have read, kept until the present joins the FIFO.
enum Published {
    None,
    One((RgfxSurfaceWriter, CompletionPoster)),
    Many(Vec<(RgfxSurfaceWriter, CompletionPoster)>),
}

impl Published {
    fn writers(&self) -> &[(RgfxSurfaceWriter, CompletionPoster)] {
        match self {
            Self::None => &[],
            Self::One(one) => std::slice::from_ref(one),
            Self::Many(many) => many,
        }
    }
}

/// [`PresentQueue`]'s state.
struct State<P: Platform> {
    /// By queue id: the highest seqno of a `CB_COMPLETE` the host has posted on its ring in the
    /// queue's order, each after those of the buffers before it ([`PresentQueue::finished`]),
    /// so every buffer at or below it has finished.
    finished: HashMap<u64, u64>,
    /// By queue id: the seqnos past `finished`'s whose failure the host posted at once, ahead of
    /// buffers before them that may still run ([`PresentQueue::failed_at_once`]): each is
    /// finished, and says nothing of the buffers before it. They go as `finished` passes them, or
    /// with their queue.
    apart: HashMap<u64, BTreeSet<u64>>,
    /// By display, display `i`'s at index `i`: its presents not yet shown, oldest first.
    waiting: Vec<VecDeque<Waiting<P>>>,
    /// By queue id: the poster onto its completion ring, through which what its submission ring
    /// has published is read.
    queues: HashMap<u64, CompletionPoster>,
    /// By queue id: how far the GPU's queue has its work.
    taken: HashMap<u64, Arc<QueueTaken>>,
    /// What the late-show lines keep, only where they are on.
    late: Late,
}

/// How far a queue's command buffers have gone to the GPU's queue, for the presents drawn behind
/// their writers (the module doc, "Drawn behind its writers"). Its buffers go in their order.
pub(crate) struct QueueTaken {
    /// Whether a present ever waited for a buffer of the queue: until then its buffers mark
    /// nothing.
    named: AtomicBool,
    /// The highest seqno whose work the GPU's queue has.
    through: AtomicU64,
    /// The highest seqno of a video buffer, 0 with none.
    video: AtomicU64,
    /// The seqnos past `through` that presents which may be drawn behind them wait for, one entry
    /// for each present.
    wanted: Mutex<Vec<(u64, Arc<Awaited>)>>,
}

/// What asks a display's window for a frame, as the GPU's queue takes the last of the work a
/// present may be drawn behind: once for the present, and not once it was shown, so the window
/// draws no picture twice.
pub(crate) struct Awaited {
    /// How many of the present's writers the GPU's queue has not yet; 0 once none asks any more.
    /// Held through the ask, so [`Awaited::shown`] comes before it or after.
    left: Mutex<usize>,
    /// The display whose window is asked.
    window: Weak<dyn AskBehind>,
}

/// A display whose window is asked for a frame ([`Presented::ask_behind`]).
pub(crate) trait AskBehind: Send + Sync {
    /// Asks, on the thread that hands every queue's work to the GPU. Waits for nothing.
    fn ask_behind(&self);
}

impl<P: Platform> AskBehind for Presented<P> {
    fn ask_behind(&self) {
        Presented::ask_behind(self);
    }
}

impl Awaited {
    /// A present on `window`'s display, whose writers are still being listed: none asks until
    /// [`Self::listed`].
    pub(crate) fn new(window: Weak<dyn AskBehind>) -> Arc<Self> {
        Arc::new(Awaited {
            left: Mutex::new(1),
            window,
        })
    }

    /// Every writer is listed ([`QueueTaken::want`]). Where the GPU's queue has them all already,
    /// the lister asks.
    pub(crate) fn listed(&self) {
        let mut left = self.left.lock();
        *left = left.saturating_sub(1);
    }

    /// The GPU's queue took the work of one of the writers.
    fn went(&self) {
        let mut left = self.left.lock();
        if *left == 0 {
            return;
        }
        *left -= 1;
        if *left == 0
            && let Some(window) = self.window.upgrade()
        {
            window.ask_behind();
        }
    }

    /// The present is shown: it asks for no frame from now on.
    fn shown(&self) {
        *self.left.lock() = 0;
    }
}

impl QueueTaken {
    /// Nothing gone yet.
    pub(crate) fn new() -> Self {
        QueueTaken {
            named: AtomicBool::new(false),
            through: AtomicU64::new(0),
            video: AtomicU64::new(0),
            wanted: Mutex::default(),
        }
    }

    /// The taken handler of the queue's buffer at `seqno`, about to be committed, which holds a
    /// `video` encoder or none; `None` where no present ever waited for the queue. A video buffer's
    /// pictures are written by work of the host's video, which goes to no queue of the platform's:
    /// neither it nor a buffer behind it counts as gone until it has finished.
    pub(crate) fn handler(self: &Arc<Self>, seqno: u64, video: bool) -> Option<ScheduledHandler> {
        if video {
            self.video.fetch_max(seqno, Ordering::SeqCst);
        }
        if !self.named.load(Ordering::Relaxed) {
            return None;
        }
        let taken = Arc::clone(self);
        Some(Box::new(move || taken.gone(seqno)))
    }

    /// The work of the buffer at `seqno` went to the GPU's queue: the window of each present that
    /// waited for no more than that is asked for a frame. A present lists what it waits for before
    /// it reads how far the queue is ([`Self::want`]), and this marks that before it looks through
    /// the list, so one of the two finds the other.
    fn gone(&self, seqno: u64) {
        self.through.fetch_max(seqno, Ordering::SeqCst);
        let went: Vec<_> = {
            let mut wanted = self.wanted.lock();
            wanted.extract_if(.., |(w, _)| *w <= seqno).collect()
        };
        for (_, present) in went {
            present.went();
        }
    }

    /// A present waits for a buffer of the queue: its buffers mark how far it is from now on.
    pub(crate) fn name(&self) {
        self.named.store(true, Ordering::Relaxed);
    }

    /// `present`, which may be drawn behind the buffer at `seqno`, waits for it, where the GPU's
    /// queue has not its work yet.
    pub(crate) fn want(&self, seqno: u64, present: &Arc<Awaited>) {
        let mut wanted = self.wanted.lock();
        if self.through.load(Ordering::SeqCst) < seqno {
            *present.left.lock() += 1;
            wanted.push((seqno, Arc::clone(present)));
        }
    }

    /// Whether the GPU's queue has the work of the buffer at `seqno`, `finished` the highest seqno
    /// that finished in the queue's order.
    pub(crate) fn has(&self, seqno: u64, finished: u64) -> bool {
        self.through.load(Ordering::SeqCst) >= seqno
            && self.video.load(Ordering::SeqCst) <= finished
    }
}

/// A present drawn behind its writers, not yet finished.
struct Behind {
    /// Its number among the presents shown ([`PresentAnswers`]).
    number: u64,
    /// The hold of its surface's block, marked unfinished until its writers have finished.
    hold: Arc<DisplayHold>,
}

/// One present not yet shown.
struct Waiting<P: Platform> {
    /// What it shows: the IOSurface's texture, its block held, by its id (0 and `None` for the
    /// scanout), or what the display shows already; `None` once it is drawn behind its writers.
    due: Option<Due<P>>,
    /// Where it is drawn behind its writers, until they have finished.
    behind: Option<Behind>,
    /// What asks its window for a frame as it may be drawn behind them, until it is shown.
    awaited: Option<Arc<Awaited>>,
    /// The command buffers it waits for.
    writers: Vec<RgfxSurfaceWriter>,
    /// The fill of its surface's device cache it waits for, where it asked one.
    fill: Option<FillWait>,
    /// When it was taken.
    taken: Taken,
    /// How long it has been the display's first not shown, in the display's refreshes.
    first_for: Duration,
    /// Its writer that finished last after its take, for its late-show line, where that line is
    /// on.
    last: Option<LastWriter>,
    /// When its fill was first seen done, for its late-show line, where that line is on.
    fill_done: Option<MonoTime>,
    /// Its wait, said in the log where it stands ([`PresentQueue::say_standing`]).
    open: OpenWait,
}

/// What a present's show takes.
struct Due<P: Platform> {
    shows: Shows<P>,
    /// The colour stages it sets, as the display shows it (`color`).
    color: Option<ColorChange>,
    /// The present's answer, owed once it is shown.
    answer: PresentAnswer,
}

impl<P: Platform> Waiting<P> {
    /// Whether it may be drawn behind its writers (the module doc, "Drawn behind its writers"):
    /// every write of its surface is the platform's work, on its queue.
    fn may_go_behind(&self) -> bool {
        matches!(
            self.due.as_ref().map(|due| &due.shows),
            Some(Shows::Surface(_, Some(texture))) if texture.queued()
        )
    }
}

impl<P: Platform> PresentQueue<P> {
    /// The presents of the displays `presented` shows, display `i` by `presented[i]`.
    pub(crate) fn new(presented: Vec<Arc<Presented<P>>>) -> Self {
        let waiting = presented.iter().map(|_| VecDeque::new()).collect();
        PresentQueue {
            presented,
            #[cfg(test)]
            before_push: Mutex::new(None),
            state: Mutex::new(State {
                finished: HashMap::new(),
                apart: HashMap::new(),
                waiting,
                queues: HashMap::new(),
                taken: HashMap::new(),
                late: Late::default(),
            }),
        }
    }

    /// Has each display's window show the presents whose writers' work the GPU's queue has, as it
    /// draws ([`Self::show_behind`]).
    pub(crate) fn drawn_by_the_windows(self: &Arc<Self>) {
        for (display, presented) in self.presented.iter().enumerate() {
            presented.waits_in(Arc::downgrade(self), display);
        }
    }

    /// How far the GPU's queue has queue `queue`'s work, for its command buffers' marks, while the
    /// host holds the queue.
    pub(crate) fn queue_taken(&self, queue: u64) -> Option<Arc<QueueTaken>> {
        self.state.lock().taken.get(&queue).cloned()
    }

    /// The platform's monotonic clock now, as the displays' answers read it.
    fn now(&self) -> Option<MonoTime> {
        self.presented
            .first()
            .map(|presented| presented.answers.now())
    }

    /// The host sees the command buffer at `seqno` of queue `queue` now (its doorbell's answer or
    /// its take from its ring): where the late-show lines are on, the first sight of it is kept
    /// until it finishes, for the line of a present it is the last writer of (the module doc).
    pub(crate) fn buffer_seen(&self, queue: u64, seqno: u64) {
        if !late_lines() {
            return;
        }
        let Some(now) = self.now() else {
            return;
        };
        let mut state = self.state.lock();
        if state
            .finished
            .get(&queue)
            .is_some_and(|&done| done >= seqno)
        {
            return;
        }
        let seen = state.late.seen.entry(queue).or_default();
        if seen.iter().rev().any(|&(s, _)| s == seqno) {
            return;
        }
        if seen.len() >= LATE_SEEN {
            seen.pop_front();
        }
        seen.push_back((seqno, now));
    }

    /// The command buffer at `seqno` of queue `queue`, whose walk began at `walked`, is committed
    /// to rt now: where the late-show lines are on, both are kept until it finishes, for the line
    /// of a present it is the last writer of (the module doc).
    pub(crate) fn buffer_committed(&self, queue: u64, seqno: u64, walked: MonoTime) {
        if !late_lines() {
            return;
        }
        let Some(now) = self.now() else {
            return;
        };
        let mut state = self.state.lock();
        if state
            .finished
            .get(&queue)
            .is_some_and(|&done| done >= seqno)
        {
            return;
        }
        let walks = state.late.walks.entry(queue).or_default();
        if walks.len() >= LATE_SEEN {
            walks.pop_front();
        }
        walks.push_back((seqno, walked, now));
    }

    /// The host's clock now, where the late-show lines are on: a walk's start, for
    /// [`Self::buffer_committed`].
    pub(crate) fn late_now(&self) -> Option<MonoTime> {
        late_lines().then(|| self.now()).flatten()
    }

    /// Queue `queue` was made, its completion ring posted onto through `poster`: what its
    /// submission ring has published bounds what a present waits for of it.
    pub(crate) fn queue_made(&self, queue: u64, poster: CompletionPoster) {
        let mut state = self.state.lock();
        state.taken.insert(queue, Arc::new(QueueTaken::new()));
        state.queues.insert(queue, poster);
    }

    /// Advances the finished watermark for a restored queue so pre-suspend surface writers never stall.
    pub(crate) fn restore_finished(&self, queue: u64, seqno: u64) {
        if seqno == 0 {
            return;
        }
        let mut st = self.state.lock();
        let done = st.finished.entry(queue).or_insert(0);
        *done = (*done).max(seqno);
    }

    /// Shows IOSurface `id`'s `texture` (`None`: the scanout) on display `display`, with the
    /// colour stages `color` sets, once each command buffer in `writers` has finished, and
    /// `fill`, its surface's device cache's fill, where it has one, and every present of the
    /// display made before it is shown; `answer` goes as [`Presented`] gives it. A writer of a
    /// queue the host does not hold, or past what its queue's ring has published, holds nothing
    /// (the module doc). Called with no lock of the decoder's held: what a ring has published is
    /// read with the ring held. `display` is one the queue shows.
    #[expect(
        clippy::too_many_arguments,
        reason = "a present's parts, as the device hands them"
    )]
    pub(crate) fn present(
        &self,
        display: usize,
        id: u32,
        texture: Option<ShownTexture<P>>,
        color: Option<ColorChange>,
        answer: PresentAnswer,
        writers: Vec<RgfxSurfaceWriter>,
        fill: Option<FillWait>,
    ) {
        let Some(presented) = self.presented.get(display) else {
            return;
        };
        let taken = presented.answers.taken();
        self.push(
            display,
            Waiting {
                due: Some(Due {
                    shows: Shows::Surface(id, texture),
                    color,
                    answer,
                }),
                behind: None,
                awaited: None,
                writers,
                fill,
                taken,
                first_for: Duration::ZERO,
                last: None,
                fill_done: None,
                open: OpenWait::new("present"),
            },
        );
        presented.late.came();
    }

    /// A present that keeps what display `display` shows, with the colour stages `color` sets
    /// (`RGFX_PRESENT_KEEP`): shown once every present of the display made before it is.
    /// `display` is one the queue shows.
    pub(crate) fn present_kept(
        &self,
        display: usize,
        color: Option<ColorChange>,
        answer: PresentAnswer,
    ) {
        let Some(presented) = self.presented.get(display) else {
            return;
        };
        let taken = presented.answers.taken();
        self.push(
            display,
            Waiting {
                due: Some(Due {
                    shows: Shows::Kept,
                    color,
                    answer,
                }),
                behind: None,
                awaited: None,
                writers: Vec::new(),
                fill: None,
                taken,
                first_for: Duration::ZERO,
                last: None,
                fill_done: None,
                open: OpenWait::new("present"),
            },
        );
    }

    /// `waiting` joins display `display`'s presents, which are shown as they are ready. Where the
    /// late-show lines are on, a fill it waits for that is done already is seen done now.
    fn push(&self, display: usize, mut waiting: Waiting<P>) {
        let published = self.published_with_posters(&waiting.writers);
        #[cfg(test)]
        if let Some(stop) = self.before_push.lock().take() {
            stop();
        }
        if late_lines() && waiting.fill.as_ref().is_some_and(FillWait::done) {
            waiting.fill_done = self.now();
        }
        let mut state = self.state.lock();
        // A queue or its context may have gone while we read the rings. Then `forget`
        // missed this present, and another queue may have taken the writer's id. Check
        // the posters with the state held through the push, reusing the writers' space.
        waiting.writers.clear();
        for (writer, poster) in published.writers() {
            if state
                .queues
                .get(&writer.queue_obj_id)
                .is_some_and(|q| q.posts_as(poster))
            {
                waiting.writers.push(*writer);
            }
        }
        if waiting.may_go_behind()
            && let Some(presented) = self.presented.get(display)
        {
            let window: Weak<Presented<P>> = Arc::downgrade(presented);
            let awaited = Awaited::new(window);
            for writer in &waiting.writers {
                if let Some(taken) = state.taken.get(&writer.queue_obj_id) {
                    taken.name();
                    taken.want(writer.seqno, &awaited);
                }
            }
            awaited.listed();
            waiting.awaited = Some(awaited);
        }
        let Some(presents) = state.waiting.get_mut(display) else {
            return;
        };
        presents.push_back(waiting);
        let gone = self.show_ready(&mut state);
        drop(state);
        drop(gone);
    }

    /// Display `display`'s window is about to draw, on its render thread, a frame that goes to the
    /// platform's queue: its presents whose writers' work the GPU's queue has are shown now, oldest
    /// first, up to the first whose work it has not, their answers still owed to their writers'
    /// ends (the module doc, "Drawn behind its writers"). How many frames the window was asked for
    /// by then ([`Presented::frames_asked`]): none of these presents asks for one later, so the
    /// draw answers all that was asked for them.
    pub(crate) fn show_behind(&self, display: usize) -> Option<u64> {
        let presented = self.presented.get(display)?;
        let mut gone = Vec::new();
        let mut state = self.state.lock();
        while let Some(at) = state.first_behind(display) {
            let Some(present) = (state.waiting.get_mut(display)).and_then(|w| w.get_mut(at)) else {
                break;
            };
            let Some(due) = present.due.take() else {
                break;
            };
            match presented.show_unfinished(due.shows, due.color, due.answer, present.taken) {
                Ok((number, hold, replaced)) => {
                    present.behind = Some(Behind { number, hold });
                    if let Some(awaited) = present.awaited.take() {
                        awaited.shown();
                    }
                    reims_vgpu_vulkan::pacing::presented(display);
                    gone.extend(replaced);
                }
                Err(not_shown) => {
                    let (shows, color, answer) = *not_shown;
                    present.due = Some(Due {
                        shows,
                        color,
                        answer,
                    });
                    break;
                }
            }
        }
        let asked = presented.frames_asked();
        drop(state);
        drop(gone);
        asked
    }

    /// A refresh of display `display`, its period `period`, on its refresh thread, which goes on while
    /// a present of it is owed its answer: once its first present has waited [`STANDS`] of them, its
    /// window is told that the picture stands, with the state held, so that its show, which ends
    /// that, comes before or after. Waits for nothing: a state held by another thread is looked at
    /// again at the next refresh.
    pub(crate) fn refreshed(&self, display: usize, period: Duration) {
        let Some(mut state) = self.state.try_lock() else {
            return;
        };
        let first = state.waiting.get_mut(display).and_then(VecDeque::front_mut);
        let (Some(first), Some(presented)) = (first, self.presented.get(display)) else {
            return;
        };
        first.first_for = first.first_for.saturating_add(period);
        if first.first_for >= STANDS {
            presented.await_frame(true);
        }
    }

    /// Says in the log what the first present of display `display` not yet shown waits for, once it
    /// stands ([`OpenWait`]): looked at by the display's refresh thread at each refresh, which it
    /// wakes for while a present of it is owed its answer. Waits for nothing.
    pub(crate) fn say_standing(&self, display: usize) {
        let Some(mut state) = self.state.try_lock() else {
            return;
        };
        let State {
            finished, waiting, ..
        } = &mut *state;
        let Some(front) = waiting.get_mut(display).and_then(VecDeque::front_mut) else {
            return;
        };
        if !front.open.due() {
            return;
        }
        let mut waits_for: Vec<String> = (front.writers.iter())
            .map(|w| (w, finished.get(&w.queue_obj_id).copied().unwrap_or(0)))
            .filter(|(w, done)| *done < w.seqno)
            .map(|(w, done)| {
                let (queue, seqno) = (w.queue_obj_id, w.seqno);
                format!("queue {queue:#x}'s buffer {seqno}, finished through {done}")
            })
            .collect();
        if front.fill.as_ref().is_some_and(|fill| !fill.done()) {
            waits_for.push("its surface's fill".to_owned());
        }
        let waits_for = waits_for.join("; ");
        (front.open).say(format!("display {display}'s present waits for {waits_for}"));
    }

    /// A fill of a device cache finished: the presents at the front waiting for nothing more are
    /// shown. Where the late-show lines are on, each present whose fill is done is seen so now,
    /// where it was not before.
    pub(crate) fn filled(&self) {
        let mut state = self.state.lock();
        if let Some(now) = late_lines().then(|| self.now()).flatten() {
            for present in state.waiting.iter_mut().flatten() {
                if present.fill_done.is_none() && present.fill.as_ref().is_some_and(FillWait::done)
                {
                    present.fill_done = Some(now);
                }
            }
        }
        if state.waits() {
            let gone = self.show_ready(&mut state);
            drop(state);
            drop(gone);
        }
    }

    /// The host posted the `CB_COMPLETE` of the command buffer at `seqno` on queue `queue`'s ring,
    /// through `poster`, in the queue's order: in its completion handler, the queue's buffers
    /// finishing in the order they were committed, so those before it have finished too (a
    /// failure posted out of that order is [`Self::failed_at_once`]'s). A buffer of a queue the
    /// device's reset ended counts for nothing: the rebooted guest's queue may take the same id,
    /// its seqnos from the start. The poster is looked at with the state held, which the reset
    /// takes once the queue has ended ([`Self::reset`]), so no buffer of the queue counts after
    /// the reset. Nor does one of a queue already gone ([`Self::queue_gone`],
    /// [`Self::context_gone`]), which no present waits for: its mark would stay until the reset.
    pub(crate) fn finished(&self, queue: u64, seqno: u64, poster: &CompletionPoster) {
        self.finished_ran(queue, seqno, poster, None);
    }

    /// [`Self::finished`], the buffer's GPU run `ran` as its `CB_COMPLETE` says, where it says one,
    /// for the late-show lines.
    pub(crate) fn finished_ran(
        &self,
        queue: u64,
        seqno: u64,
        poster: &CompletionPoster,
        ran: Option<Ran>,
    ) {
        let mut state = self.state.lock();
        if poster.stale() || !state.queues.contains_key(&queue) {
            return;
        }
        let done = state.finished.entry(queue).or_insert(0);
        let before = *done;
        *done = (*done).max(seqno);
        let done = *done;
        if late_lines() {
            let ran = ran.map(|ran| (seqno, ran));
            state.late_finished(queue, |s| before < s && s <= done, self.now(), ran);
            if let Some(seen) = state.late.seen.get_mut(&queue) {
                seen.retain(|&(s, _)| s > done);
                if seen.is_empty() {
                    state.late.seen.remove(&queue);
                }
            }
            if let Some(walks) = state.late.walks.get_mut(&queue) {
                walks.retain(|&(s, _, _)| s > done);
                if walks.is_empty() {
                    state.late.walks.remove(&queue);
                }
            }
        }
        if let Some(apart) = state.apart.get_mut(&queue) {
            apart.retain(|&s| s > done);
            if apart.is_empty() {
                state.apart.remove(&queue);
            }
        }
        if state.waits() {
            let gone = self.show_ready(&mut state);
            drop(state);
            drop(gone);
        }
    }

    /// The host posted the failure of the command buffer at `seqno` on queue `queue`'s ring,
    /// through `poster`, at once, out of the queue's order (a buffer it neither carried out nor
    /// stood in for): that buffer has finished, and the buffers before it may still run, so a
    /// present waiting for one of them still waits ([`Self::finished`] for the rest).
    pub(crate) fn failed_at_once(&self, queue: u64, seqno: u64, poster: &CompletionPoster) {
        let mut state = self.state.lock();
        if poster.stale() || !state.queues.contains_key(&queue) {
            return;
        }
        if state
            .finished
            .get(&queue)
            .is_some_and(|&done| done >= seqno)
        {
            return;
        }
        state.apart.entry(queue).or_default().insert(seqno);
        if late_lines() {
            state.late_finished(queue, |s| s == seqno, self.now(), None);
        }
        if state.waits() {
            let gone = self.show_ready(&mut state);
            drop(state);
            drop(gone);
        }
    }

    /// Checks the writers alone, counting allocations in the tests.
    #[cfg(test)]
    pub(super) fn published(&self, mut writers: Vec<RgfxSurfaceWriter>) -> Vec<RgfxSurfaceWriter> {
        let published = self.published_with_posters(&writers);
        writers.clear();
        writers.extend(published.writers().iter().map(|(w, _)| *w));
        writers
    }

    /// The writers of queues the host holds, each with its queue's poster, less those
    /// past what their rings have published. Reading a ring can wait on a take, so
    /// keep the posters past the state lock. A single writer fits on the stack.
    fn published_with_posters(&self, writers: &[RgfxSurfaceWriter]) -> Published {
        let named = |(w, poster): &(RgfxSurfaceWriter, CompletionPoster)| {
            let published = poster.published_seqno();
            let named = published.is_none_or(|published| w.seqno <= published);
            if !named {
                log::warn!(
                    "a present's writer names seqno {} of queue {:#x}, past the {} its ring \
                     has published: it holds nothing",
                    w.seqno,
                    w.queue_obj_id,
                    published.unwrap_or_default()
                );
            }
            named
        };
        match writers {
            [] => Published::None,
            [w] => self
                .queue_poster(w.queue_obj_id)
                .map(|p| (*w, p))
                .filter(named)
                .map_or(Published::None, Published::One),
            _ => {
                let mut many = Vec::with_capacity(writers.len());
                {
                    let state = self.state.lock();
                    for w in writers {
                        if let Some(poster) = state.queues.get(&w.queue_obj_id) {
                            many.push((*w, poster.clone()));
                        }
                    }
                }
                many.retain(named);
                Published::Many(many)
            }
        }
    }

    /// The poster onto queue `queue`'s completion ring, while the host holds the queue: where a
    /// shared event's other holders' values go for the process that named it its listen queue
    /// (`decode::shares`).
    pub(crate) fn queue_poster(&self, queue: u64) -> Option<CompletionPoster> {
        self.state.lock().queues.get(&queue).cloned()
    }

    /// Queue `queue` is gone: no present waits for it from now on. A buffer of it begun before may
    /// still finish, and counts for nothing ([`Self::finished`]).
    pub(crate) fn queue_gone(&self, queue: u64) {
        {
            let mut state = self.state.lock();
            state.queues.remove(&queue);
            state.taken.remove(&queue);
        }
        self.forget(|q| q == queue);
    }

    /// Context `context` closed: no present waits for its queues from now on, whose buffers count
    /// for nothing as they finish ([`Self::finished`]).
    pub(crate) fn context_gone(&self, context: u32) {
        let gone = |q: u64| q >> RGFX_CONTEXT_OBJ_ID_SHIFT == u64::from(context);
        {
            let mut state = self.state.lock();
            state.queues.retain(|&q, _| !gone(q));
            state.taken.retain(|&q, _| !gone(q));
        }
        self.forget(gone);
    }

    /// The device's reset: the presents waiting are dropped unshown, their answers owed to no
    /// one, no window waits for them, and every queue's progress is forgotten. Their textures are
    /// let go of in a refusal scope.
    pub(crate) fn reset(&self) {
        let waiting = {
            let mut state = self.state.lock();
            state.finished.clear();
            state.apart.clear();
            state.queues.clear();
            state.taken.clear();
            state.late = Late::default();
            let waiting: Vec<_> = state.waiting.iter_mut().map(std::mem::take).collect();
            for (presented, waiting) in self.presented.iter().zip(&waiting) {
                presented.await_frame(false);
                // One drawn already is shown, and its answer goes as those shown do.
                for behind in waiting.iter().filter_map(|w| w.behind.as_ref()) {
                    presented.finished(behind.number, &behind.hold);
                }
            }
            waiting
        };
        if let Err(refusal) =
            reims_vgpu_vulkan::core::raise::refusals::refusing(move || drop(waiting))
        {
            log::warn!(
                kind:% = refusal;
                "the presents waiting were dropped at the device's reset, and a texture's release \
                 was refused: {refusal}"
            );
        }
    }

    /// Drops the queues `gone` names from the progress and from what the presents wait for, then
    /// shows those now ready.
    fn forget(&self, gone: impl Fn(u64) -> bool) {
        let mut state = self.state.lock();
        state.finished.retain(|&q, _| !gone(q));
        state.apart.retain(|&q, _| !gone(q));
        state.late.seen.retain(|&q, _| !gone(q));
        state.late.walks.retain(|&q, _| !gone(q));
        for waiting in state.waiting.iter_mut().flatten() {
            waiting.writers.retain(|w| !gone(w.queue_obj_id));
        }
        let let_go = self.show_ready(&mut state);
        drop(state);
        drop(let_go);
    }

    /// Shows each display's presents at its front whose writers have finished, oldest first. The
    /// holds of the textures they replace are returned, for the caller to let go of once it has
    /// let go of the state: a release waiting for one is answered there, off the present's path.
    #[must_use]
    fn show_ready(&self, state: &mut State<P>) -> Vec<Arc<DisplayHold>> {
        let mut gone = Vec::new();
        let now = late_lines().then(|| self.now()).flatten();
        let State {
            finished,
            apart,
            waiting,
            late,
            ..
        } = state;
        for (display, (presents, presented)) in waiting.iter_mut().zip(&self.presented).enumerate()
        {
            loop {
                let ready = presents.front().is_some_and(|front| {
                    front.fill.as_ref().is_none_or(FillWait::done)
                        && front.writers.iter().all(|w| {
                            let queue = &w.queue_obj_id;
                            (finished.get(queue)).is_some_and(|&done| done >= w.seqno)
                                || (apart.get(queue)).is_some_and(|a| a.contains(&w.seqno))
                        })
                });
                if !ready {
                    break;
                }
                let Some(shown) = presents.pop_front() else {
                    break;
                };
                if let Some(awaited) = shown.awaited {
                    awaited.shown();
                }
                if let Some(behind) = shown.behind {
                    presented.finished(behind.number, &behind.hold);
                    continue;
                }
                let Some(due) = shown.due else {
                    continue;
                };
                if let Some(now) = now {
                    let past = presented
                        .answers
                        .refreshes()
                        .saturating_sub(shown.taken.refreshes);
                    let fill = shown.fill.as_ref().map(|_| FillSeen {
                        done: shown.fill_done,
                        block: match &due.shows {
                            Shows::Surface(_, Some(texture)) => texture.block_len(),
                            _ => None,
                        },
                    });
                    late.shown(&shown.taken, shown.last, fill, past, now);
                }
                // A surface's show is a frame for the report's pacing line; a kept present shows
                // none.
                if matches!(due.shows, Shows::Surface(..)) {
                    reims_vgpu_vulkan::pacing::presented(display);
                }
                gone.extend(presented.show(due.shows, due.color, due.answer, shown.taken));
            }
        }
        // The first not shown may have waited for no more than what goes behind its writers: for
        // the present before it, its fill, or a video buffer.
        for (display, presented) in self.presented.iter().enumerate() {
            if state.first_behind(display).is_some() {
                presented.ask_behind();
            }
        }
        gone
    }

    /// Holds the presents' lock so a test can check which destroys wait for it.
    #[cfg(test)]
    pub(crate) fn hold_state(&self) -> impl Drop + '_ {
        self.state.lock()
    }

    /// The presents not yet shown, of every display (for the tests).
    #[cfg(test)]
    pub(crate) fn waiting(&self) -> usize {
        self.state.lock().waiting.iter().map(VecDeque::len).sum()
    }

    /// The queues whose buffers' progress is kept (for the tests).
    #[cfg(test)]
    pub(crate) fn marked(&self) -> usize {
        let state = self.state.lock();
        state.finished.len() + state.apart.len()
    }
}

impl<P: Platform> State<P> {
    /// Whether a present of any display waits.
    fn waits(&self) -> bool {
        self.waiting.iter().any(|presents| !presents.is_empty())
    }

    /// The place among display `display`'s presents of the first not yet drawn, where it may be
    /// drawn behind its writers now: every write of its surface is the platform's work, its fill,
    /// where it asked one, is done, and the GPU's queue has the work of each of its writers, or it
    /// finished. Those before it are drawn, so it overtakes none.
    fn first_behind(&self, display: usize) -> Option<usize> {
        let presents = self.waiting.get(display)?;
        let at = presents.iter().position(|w| w.behind.is_none())?;
        let present = presents.get(at)?;
        let gone = |w: &RgfxSurfaceWriter| {
            let queue = &w.queue_obj_id;
            let done = self.finished.get(queue).copied().unwrap_or(0);
            done >= w.seqno
                || (self.apart.get(queue)).is_some_and(|a| a.contains(&w.seqno))
                || (self.taken.get(queue)).is_some_and(|t| t.has(w.seqno, done))
        };
        (present.may_go_behind()
            && present.fill.as_ref().is_none_or(FillWait::done)
            && present.writers.iter().all(gone))
        .then_some(at)
    }

    /// The command buffers of queue `queue` whose seqnos `newly` names finished at `now`: each
    /// is the last writer to finish so far of each present waiting for it (its late-show line),
    /// the one at seqno `ran.0` with its GPU run `ran.1`, where it is given.
    fn late_finished(
        &mut self,
        queue: u64,
        newly: impl Fn(u64) -> bool,
        now: Option<MonoTime>,
        ran: Option<(u64, Ran)>,
    ) {
        let Some(now) = now else {
            return;
        };
        let State { waiting, late, .. } = self;
        for present in waiting.iter_mut().flatten() {
            let finished = (present.writers.iter().rev())
                .find(|w| w.queue_obj_id == queue && newly(w.seqno))
                .copied();
            if let Some(writer) = finished {
                let ran = ran.filter(|&(seqno, _)| seqno == writer.seqno);
                present.last = Some(LastWriter {
                    writer,
                    seen: late.seen(queue, writer.seqno),
                    walk: late.walk(queue, writer.seqno),
                    done: now,
                    ran: ran.map(|(_, ran)| (before(now, ran.started), before(now, ran.ended))),
                    entered: ran
                        .and_then(|(_, ran)| ran.entered)
                        .map(|ago| before(now, ago)),
                    cut: ran.map_or(Cut::Unknown, |(_, r)| r.cut.map(|ago| before(now, ago))),
                });
            }
        }
    }
}

/// A present's answer, given once with [`RGFX_STATUS_OK`].
pub(crate) trait Answer: Send {
    /// Gives the answer.
    fn answer_ok(self);
}

impl Answer for PresentAnswer {
    fn answer_ok(self) {
        self.answer(RGFX_STATUS_OK);
    }
}

/// When shown presents are answered (the module doc).
pub(crate) struct PresentAnswers<A> {
    state: Mutex<AnswersState<A>>,
    /// The platform's monotonic clock, which the timing lines read.
    now: Now,
}

/// [`PresentAnswers`]' state.
struct AnswersState<A> {
    /// The device's refreshes so far.
    refreshes: u64,
    /// The device's grid's period as of its last refresh, once there was one: the refresh
    /// of the window's swapchain (`ScanoutDraw::refresh`) and of its direct route (`super::direct`).
    refresh_period: Option<Duration>,
    /// When the host was told of the last of them.
    last_refresh: Option<MonoTime>,
    /// The number the next present shown takes.
    next: u64,
    /// The presents shown and not yet answered, in the order shown, their numbers counting up
    /// from the front's.
    owed: VecDeque<Owed<A>>,
    /// The window's draws that hold answers, each by the number of the latest present shown when
    /// it began: it may read that present's surface, or a later one's, and no earlier one's.
    reading: Vec<u64>,
    /// The first of `owed`'s wait for a window's draw, where a refresh left it owed.
    held: Option<OpenWait>,
    /// When each of the last [`CAME`] presents was taken and shown, at its number's place; `None`
    /// for one that kept what the display showed.
    came: [Option<(MonoTime, MonoTime)>; CAME],
    /// The number of the first present no frame of the window's has shown ([`PresentAnswers::fresh`]).
    fresh: u64,
    /// When the VM's load ended, until the first present taken after it is shown
    /// ([`PresentAnswers::first_since_load`]).
    loaded: Option<MonoTime>,
}

/// The presents whose take and show are kept for the window's frames ([`PresentAnswers::fresh`]).
const CAME: usize = 16;

/// The presents a window's frame shows first ([`PresentAnswers::fresh`]): how long ago the first of
/// them, and the last, was taken and shown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Fresh {
    pub(crate) first: [Duration; 2],
    pub(crate) last: [Duration; 2],
}

/// A present shown and not yet answered.
struct Owed<A> {
    answer: A,
    /// Whether its writers have finished: not yet, of one drawn behind them.
    finished: bool,
    /// Whether a window draw has taken it ([`PresentAnswers::drawn`]), for its timing line.
    taken_by_draw: bool,
    /// When it was taken, shown, and the first draw that took it let go of what it held, and how.
    taken: Taken,
    shown: MonoTime,
    drawn: Option<(MonoTime, LetGo)>,
}

/// How a window draw let go of the answers it held ([`PresentAnswers::let_go`]), which its
/// presents' timing lines say.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LetGo {
    /// As it was scheduled on the platform's queue, ahead of every later write of the surface it
    /// may read.
    Scheduled,
    /// As it finished on the GPU, or once it would not come.
    Finished,
}

/// The target of each answer's timing line, at debug (the module doc).
pub(crate) const TIMING: &str = "reims_vgpu::graphics::present_timing";

/// How many presents' waits after their take a show is weighed against for its late-show line
/// (the module doc).
const LATE_WINDOW: usize = 64;

/// The fewest presents' waits the late-show line takes a median of; with fewer, a present one of
/// whose writers finished after its take is logged.
const LATE_LEAST: usize = 8;

/// How many times the median wait a present's wait after its take is, at least, for its late-show
/// line.
const LATE_TIMES: u32 = 2;

/// How many command buffers not yet finished a queue keeps the host's first sight of for the
/// late-show lines: past it the oldest go.
const LATE_SEEN: usize = 256;

/// Whether the late-show lines are on ([`TIMING`] at debug): what they need is kept only then.
pub(crate) fn late_lines() -> bool {
    log::log_enabled!(target: TIMING, log::Level::Debug)
}

/// A command buffer's GPU run as its completion is posted, for the late-show lines: how long
/// before the post the GPU started it and ended it, as its `CB_COMPLETE` says
/// ([`PresentQueue::finished_ran`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Ran {
    pub(crate) started: Duration,
    pub(crate) ended: Duration,
    /// How long before the post rt's completed handler of the buffer entered, where that was
    /// read ([`handled`]).
    pub(crate) entered: Option<Duration>,
    /// Whether its walk could cut it into parts, with how long before the post its last part
    /// ended, where that was read.
    pub(crate) cut: Cut<Duration>,
}

impl Ran {
    /// The run from `start` to `end`, GPU times in nanoseconds of a clock that reads `now` at the
    /// post, with what its completed handler read, `handled`, on that clock: `None` where the
    /// start is 0 (unknown) or the run ends before it starts.
    pub(crate) fn before(now: u64, start: u64, end: u64, handled: Handled) -> Option<Ran> {
        let ago = |t: u64| Duration::from_nanos(now.saturating_sub(t));
        (start != 0 && end >= start).then(|| Ran {
            started: ago(start),
            ended: ago(end),
            entered: (handled.entered != 0).then(|| ago(handled.entered)),
            cut: handled.cut.map(ago),
        })
    }
}

/// Whether a command buffer's walk could cut it into parts (`decode/split.rs`), as its completed
/// handler read it ([`Handled`]), with `T` a time of its last part's own GPU end, for the
/// late-show lines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Cut<T> {
    /// Not read: its `CB_COMPLETE`'s times are its own, or, where its walk cut it, its first
    /// part's start and its parts' GPU time summed after that.
    Unknown,
    /// Not cut: its `CB_COMPLETE`'s times are its own.
    Whole,
    /// One its walk could cut: its `CB_COMPLETE` starts at its first part's start and ends its
    /// parts' GPU time summed after that, and its last part's own GPU end is this, where the
    /// platform gave it.
    Parts(Option<T>),
}

impl<T> Cut<T> {
    /// The same, its last part's end mapped by `f`.
    fn map<U>(self, f: impl FnOnce(T) -> U) -> Cut<U> {
        match self {
            Cut::Unknown => Cut::Unknown,
            Cut::Whole => Cut::Whole,
            Cut::Parts(end) => Cut::Parts(end.map(f)),
        }
    }
}

/// What a command buffer's completed handler read for the late-show lines, which its post carries
/// to the completion's sink ([`with_handled`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Handled {
    /// rt's host clock as the handler entered, on the clock `Ran::before` reads; 0 where it was
    /// not read.
    pub(crate) entered: u64,
    /// Whether the walk could cut the buffer, with its last part's own GPU end on that clock.
    pub(crate) cut: Cut<u64>,
}

impl Handled {
    /// Nothing read.
    pub(crate) const NONE: Handled = Handled {
        entered: 0,
        cut: Cut::Unknown,
    };
}

thread_local! {
    /// What the completed handler whose completion this thread posts read ([`with_handled`]).
    static HANDLED: std::cell::Cell<Handled> = const { std::cell::Cell::new(Handled::NONE) };
}

/// Runs `post`, a completion's post through its sink, with `handled`, what its completed handler
/// read, readable on this thread by the sink ([`handled`]), for the late-show lines.
pub(crate) fn with_handled<R>(handled: Handled, post: impl FnOnce() -> R) -> R {
    let before = HANDLED.replace(handled);
    let posted = post();
    HANDLED.set(before);
    posted
}

/// What the completed handler whose completion this thread posts now read ([`with_handled`]);
/// [`Handled::NONE`] outside such a post.
pub(crate) fn handled() -> Handled {
    HANDLED.get()
}

/// `ago` before `now`, or the clock's start where that is earlier.
fn before(now: MonoTime, ago: Duration) -> MonoTime {
    let ago = u64::try_from(ago.as_nanos()).unwrap_or(u64::MAX);
    MonoTime::from_nanos(now.as_nanos().saturating_sub(ago))
}

/// A present's wait for its surface's fill, for its late-show line: when the fill was seen done,
/// where it was, and the size of the surface's block, where it lies in one.
#[derive(Clone, Copy, Debug)]
struct FillSeen {
    done: Option<MonoTime>,
    block: Option<u64>,
}

/// What the late-show lines keep (the module doc), only where they are on.
#[derive(Debug, Default)]
struct Late {
    /// By queue id: when the host first saw each of its command buffers not yet finished, by
    /// seqno, oldest first.
    seen: HashMap<u64, VecDeque<(u64, MonoTime)>>,
    /// By queue id: when the walk of each of its command buffers not yet finished began, and when
    /// it was committed to rt, by seqno, oldest first ([`PresentQueue::buffer_committed`]).
    walks: HashMap<u64, VecDeque<(u64, MonoTime, MonoTime)>>,
    /// How long each of the last [`LATE_WINDOW`] presents shown waited after its take.
    waits: VecDeque<Duration>,
}

/// A present's writer that finished after its take, the last of them so far, for its late-show
/// line.
#[derive(Clone, Copy, Debug)]
struct LastWriter {
    writer: RgfxSurfaceWriter,
    /// When the host first saw the buffer, where that was kept.
    seen: Option<MonoTime>,
    /// When its walk began and when it was committed to rt, where that was kept.
    walk: Option<(MonoTime, MonoTime)>,
    /// When its completion was posted.
    done: MonoTime,
    /// When the GPU started and ended it, as its `CB_COMPLETE` says, where it says ([`Ran`]).
    ran: Option<(MonoTime, MonoTime)>,
    /// When rt's completed handler of it entered, where that was read.
    entered: Option<MonoTime>,
    /// Whether its walk could cut it, with when its last part ended, where that was read.
    cut: Cut<MonoTime>,
}

/// How far `t` lies from `from`: `"<n> us after"` or `"<n> us before"`.
fn apart(t: MonoTime, from: MonoTime) -> String {
    if t >= from {
        format!("{} us after", t.saturating_duration_since(from).as_micros())
    } else {
        format!(
            "{} us before",
            from.saturating_duration_since(t).as_micros()
        )
    }
}

impl Late {
    /// When the host first saw the buffer at `seqno` of queue `queue`, where it was kept.
    fn seen(&self, queue: u64, seqno: u64) -> Option<MonoTime> {
        let seen = self.seen.get(&queue)?;
        seen.iter().find(|&&(s, _)| s == seqno).map(|&(_, at)| at)
    }

    /// When the walk of the buffer at `seqno` of queue `queue` began and when it was committed to
    /// rt, where they were kept.
    fn walk(&self, queue: u64, seqno: u64) -> Option<(MonoTime, MonoTime)> {
        let walks = self.walks.get(&queue)?;
        (walks.iter().rev())
            .find(|&&(s, _, _)| s == seqno)
            .map(|&(_, walked, committed)| (walked, committed))
    }

    /// A present taken at `taken` was shown `now`, `past` refreshes of its display after its
    /// take, `last` its writer that finished last after its take, where one did, and `fill` its
    /// wait for its surface's fill, where it waited for one: its wait joins the window, and where
    /// it is late (the module doc) its line is logged.
    fn shown(
        &mut self,
        taken: &Taken,
        last: Option<LastWriter>,
        fill: Option<FillSeen>,
        past: u64,
        now: MonoTime,
    ) {
        let waited = now.saturating_duration_since(taken.at);
        let median = (self.waits.len() >= LATE_LEAST).then(|| {
            let mut waits: Vec<Duration> = self.waits.iter().copied().collect();
            waits.sort_unstable();
            waits.get(waits.len() / 2).copied().unwrap_or_default()
        });
        let window = self.waits.len();
        if window >= LATE_WINDOW {
            self.waits.pop_front();
        }
        self.waits.push_back(waited);
        let late = past > 0
            || match median {
                Some(median) => waited > median && waited >= median.saturating_mul(LATE_TIMES),
                None => last.is_some(),
            };
        if !late {
            return;
        }
        let mut against = match median {
            Some(median) => format!(
                "{:.1} times the median {} us of the last {window}",
                waited.as_secs_f64() / median.as_secs_f64(),
                median.as_micros()
            ),
            None => format!("no median yet, {window} presents shown before it"),
        };
        if past > 0 {
            let _ = write!(
                against,
                "; a refresh of its display came between its take and its show ({past} in all)"
            );
        }
        let filled = fill.map_or_else(String::new, |fill| {
            let block = fill.block.map_or_else(
                || "in no block".to_owned(),
                |b| format!("of a block of {b} bytes"),
            );
            let done = fill.done.map_or_else(
                || "its end not seen".to_owned(),
                |done| format!("seen done {} its take", apart(done, taken.at)),
            );
            format!("; it waited for its surface's fill, {block}, {done}")
        });
        let us = |t: MonoTime| t.as_nanos() / 1000;
        let Some(last) = last else {
            log::debug!(
                target: TIMING,
                "a present shown late, {} us after its take ({against}): none of its writers \
                 finished after its take{filled}; on the host's monotonic clock, in us: its \
                 take {}",
                waited.as_micros(),
                us(taken.at)
            );
            return;
        };
        let (queue, seqno) = (last.writer.queue_obj_id, last.writer.seqno);
        let seen = match last.seen {
            Some(seen) if seen <= taken.at => format!(
                "first seen by the host {} us before the present's take",
                taken.at.saturating_duration_since(seen).as_micros()
            ),
            Some(seen) => format!(
                "first seen by the host {} us after the present's take",
                seen.saturating_duration_since(taken.at).as_micros()
            ),
            None => "first seen by the host at a time not kept".to_owned(),
        };
        let ran = last.ran.map_or_else(
            || "its GPU run not known".to_owned(),
            |(start, end)| {
                let span = |to: MonoTime| to.saturating_duration_since(start).as_micros();
                match last.cut {
                    Cut::Whole => format!(
                        "on the GPU whole from {} to {} the present's take ({} us)",
                        apart(start, taken.at),
                        apart(end, taken.at),
                        span(end)
                    ),
                    Cut::Parts(Some(last_end)) => format!(
                        "on the GPU from its first part's start {} to its last part's end {} the \
                         present's take ({} us: its parts' GPU time summed {} us, the gaps \
                         between its parts {} us)",
                        apart(start, taken.at),
                        apart(last_end, taken.at),
                        span(last_end),
                        span(end),
                        last_end.saturating_duration_since(end).as_micros()
                    ),
                    Cut::Parts(None) => format!(
                        "on the GPU from its first part's start {} the present's take, its parts' \
                         GPU time summed {} us, its last part's end not known",
                        apart(start, taken.at),
                        span(end)
                    ),
                    Cut::Unknown => format!(
                        "on the GPU from {} to {} the present's take ({} us) as its CB_COMPLETE \
                         says, which, where its walk cut it into parts, ends its parts' GPU time \
                         summed after its first part's start",
                        apart(start, taken.at),
                        apart(end, taken.at),
                        span(end)
                    ),
                }
            },
        );
        let walked = last.walk.map_or_else(
            || "its walk not kept".to_owned(),
            |(walked, committed)| {
                format!(
                    "walked from {} to its commit to rt {} the present's take",
                    apart(walked, taken.at),
                    apart(committed, taken.at)
                )
            },
        );
        // The last part's own GPU end: a whole buffer's end, or a cut one's last part's.
        let last_end = match (last.cut, last.ran) {
            (Cut::Whole, Some((_, end))) => Some(end),
            (Cut::Parts(end), Some(_)) => end,
            _ => None,
        };
        let entered = match (last.entered, last.cut, last_end) {
            (Some(entered), Cut::Whole, Some(end)) => format!(
                ", rt's completed handler of it entered {} its GPU end",
                apart(entered, end)
            ),
            (Some(entered), _, Some(end)) => format!(
                ", rt's completed handler of it entered {} its last part's GPU end",
                apart(entered, end)
            ),
            (Some(entered), _, None) => format!(
                ", rt's completed handler of it entered {} the present's take",
                apart(entered, taken.at)
            ),
            (None, _, _) => String::new(),
        };
        let at = |t: Option<MonoTime>| t.map_or_else(|| "unknown".into(), |t| us(t).to_string());
        log::debug!(
            target: TIMING,
            "a present shown late, {} us after its take ({against}): its last writer to finish, \
             the command buffer seqno {seqno} of queue {queue:#x} of context {}, {seen}, \
             {walked}, {ran}{entered}, its completion posted {} us after the present's \
             take{filled}; on the host's monotonic clock, in us: the present's take {}, the \
             buffer's first sight {}, its walk {}, its commit {}, its CB_COMPLETE's GPU start {} \
             and end {}, its last part's GPU end {}, its handler's entry {}, its completion {}",
            waited.as_micros(),
            queue >> RGFX_CONTEXT_OBJ_ID_SHIFT,
            last.done.saturating_duration_since(taken.at).as_micros(),
            us(taken.at),
            at(last.seen),
            at(last.walk.map(|(walked, _)| walked)),
            at(last.walk.map(|(_, committed)| committed)),
            at(last.ran.map(|(start, _)| start)),
            at(last.ran.map(|(_, end)| end)),
            at(last_end),
            at(last.entered),
            us(last.done)
        );
    }
}

/// When a present was taken, against the device's refreshes ([`PresentAnswers::taken`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Taken {
    /// When.
    at: MonoTime,
    /// The device's refreshes before it.
    refreshes: u64,
    /// How long after the last of them, where there was one.
    since_refresh: Option<Duration>,
}

impl Taken {
    /// When the present was taken, on the platform's monotonic clock.
    pub(crate) fn at(&self) -> MonoTime {
        self.at
    }
}

/// What an answer's timing line says ([`PresentAnswers::refreshed`],
/// [`PresentAnswers::answered_at_show`]).
struct Timing {
    taken: Taken,
    shown: MonoTime,
    /// Whether its display has a window to draw it; where it has, whether a window draw had taken
    /// it by its answer, and when and how that draw let go.
    window: bool,
    taken_by_draw: bool,
    drawn: Option<(MonoTime, LetGo)>,
    /// The refresh that answered it, and when: where its display has no window, the last refresh
    /// before its show, which it was answered at.
    refresh: u64,
    at: MonoTime,
}

impl Timing {
    /// Logs it, at debug on [`TIMING`]'s target.
    fn log(&self) {
        let us = |from: MonoTime, to: MonoTime| to.saturating_duration_since(from).as_micros();
        let taken = &self.taken;
        let after = match taken.since_refresh {
            Some(since) => format!("{} us after refresh {}", since.as_micros(), taken.refreshes),
            None => "before the first refresh".to_owned(),
        };
        let drawn = match (self.drawn, self.taken_by_draw) {
            _ if !self.window => "no window to draw it".to_owned(),
            (Some((drawn, how)), _) => {
                let how = match how {
                    LetGo::Scheduled => "scheduled",
                    LetGo::Finished => "done",
                };
                format!("its draw {how} {} us after its show", us(self.shown, drawn))
            }
            (None, true) => "its draw under way".to_owned(),
            (None, false) => "undrawn".to_owned(),
        };
        log::debug!(
            target: TIMING,
            "a present taken {after}: shown {} us after its take, {drawn}, answered at refresh {} \
             ({} after its take), {} us after its take",
            us(taken.at, self.shown),
            self.refresh,
            self.refresh - taken.refreshes,
            us(taken.at, self.at),
        );
    }
}

/// What a draw of the window holds in [`PresentAnswers`] ([`PresentAnswers::drawn`]), which it
/// hands back as it lets go ([`PresentAnswers::let_go`]): the presents it took, by their numbers,
/// for their timing lines, and the number of the latest present shown when it began, whose
/// surface or a later one's it may read, where any was.
#[derive(Debug, Default)]
pub(crate) struct Drawing {
    took: std::ops::Range<u64>,
    reads: Option<u64>,
}

impl Drawing {
    /// Whether the draw took no present and holds no answer: none was shown when it began.
    pub(crate) fn is_empty(&self) -> bool {
        self.took.is_empty() && self.reads.is_none()
    }

    /// The number of the latest present shown when the draw began, where any was, and how many
    /// presents the draw took: none where it draws again what an earlier draw took.
    pub(crate) fn latest(&self) -> (Option<u64>, u64) {
        (self.reads, self.took.end.saturating_sub(self.took.start))
    }
}

impl<A> PresentAnswers<A> {
    /// The clock the timing lines read, now.
    pub(crate) fn now(&self) -> MonoTime {
        (self.now)()
    }

    /// No present shown yet, the timing lines read on `now`.
    pub(crate) fn new(now: Now) -> Self {
        PresentAnswers {
            state: Mutex::new(AnswersState {
                refreshes: 0,
                last_refresh: None,
                refresh_period: None,
                next: 0,
                owed: VecDeque::new(),
                reading: Vec::new(),
                held: None,
                came: [None; CAME],
                fresh: 0,
                loaded: None,
            }),
            now,
        }
    }
}

/// For the tests: a clock that stays at 0.
#[cfg(test)]
impl<A> Default for PresentAnswers<A> {
    fn default() -> Self {
        PresentAnswers::new(Box::new(MonoTime::default))
    }
}

impl<A: Answer> PresentAnswers<A> {
    /// The device's refreshes so far.
    pub(crate) fn refreshes(&self) -> u64 {
        self.state.lock().refreshes
    }

    /// A present is taken now: when, against the device's refreshes, for its timing line.
    pub(crate) fn taken(&self) -> Taken {
        let at = (self.now)();
        let state = self.state.lock();
        Taken {
            at,
            refreshes: state.refreshes,
            since_refresh: state.last_refresh.map(|r| at.saturating_duration_since(r)),
        }
    }

    /// The VM's load ends now: the guest goes on.
    pub(crate) fn loaded(&self) {
        let now = (self.now)();
        self.state.lock().loaded = Some(now);
    }

    /// A present that shows a picture, `taken` then, is shown now: where it is the first the guest
    /// made since the VM's load, how long after the load's end it was taken, and is shown. `None`
    /// for every later one, and for the load's own show of what the display showed at the save.
    pub(crate) fn first_since_load(&self, taken: Taken) -> Option<[Duration; 2]> {
        let mut state = self.state.lock();
        let loaded = state.loaded.filter(|&loaded| taken.at >= loaded)?;
        state.loaded = None;
        drop(state);
        Some([taken.at, (self.now)()].map(|at| at.saturating_duration_since(loaded)))
    }

    /// [`Self::shown_as`], of a present that shows a surface.
    #[cfg(test)]
    pub(crate) fn shown(&self, answer: A, taken: Taken) -> MonoTime {
        self.shown_as(answer, taken, true)
    }

    /// A present `taken` then is shown; the window will draw it. It shows a surface or the scanout
    /// where `anew`, else what the display showed ([`Shows::Kept`]). When it is shown, as its
    /// timing line reads it.
    pub(crate) fn shown_as(&self, answer: A, taken: Taken, anew: bool) -> MonoTime {
        self.owe(answer, taken, anew, true).0
    }

    /// [`Self::shown_as`] of a present drawn behind its writers, with its number: it is answered,
    /// and those after it, once they have finished ([`Self::finished`]).
    pub(crate) fn shown_unfinished(&self, answer: A, taken: Taken) -> (MonoTime, u64) {
        self.owe(answer, taken, true, false)
    }

    /// The writers of present `number` have finished ([`Self::shown_unfinished`]).
    pub(crate) fn finished(&self, number: u64) {
        let mut state = self.state.lock();
        let front = state.next - state.owed.len().to_u64();
        if let Some(owed) =
            (number.checked_sub(front)).and_then(|i| state.owed.get_mut(i.to_usize()))
        {
            owed.finished = true;
        }
    }

    /// A present is shown now, and owed its answer: when, and its number.
    fn owe(&self, answer: A, taken: Taken, anew: bool, finished: bool) -> (MonoTime, u64) {
        let shown = (self.now)();
        let mut state = self.state.lock();
        let at = (state.next % CAME.to_u64()).to_usize();
        if let Some(came) = state.came.get_mut(at) {
            *came = anew.then_some((taken.at, shown));
        }
        let number = state.next;
        state.next += 1;
        state.owed.push_back(Owed {
            answer,
            finished,
            taken_by_draw: false,
            taken,
            shown,
            drawn: None,
        });
        (shown, number)
    }

    /// A present `taken` then is shown on a display with no window to draw it (a headless
    /// device, or a window with no sink), which answers it at once, at its show: its timing line
    /// is logged as a refresh's are, naming the last refresh before its show as the one that
    /// answered it, and the host's summary counts it.
    pub(crate) fn answered_at_show(&self, answer: A, taken: Taken) {
        let at = (self.now)();
        answer.answer_ok();
        if log::log_enabled!(target: TIMING, log::Level::Debug) {
            let refresh = self.state.lock().refreshes;
            let timing = Timing {
                taken,
                shown: at,
                window: false,
                taken_by_draw: false,
                drawn: None,
                refresh,
                at,
            };
            timing.log();
        }
        super::summary::answered(taken.at, at, at);
    }

    /// A refresh's length, once the device refreshed: the period of the device's grid at its last
    /// refresh, the rate the guest's mode runs at, never one measured gap between two refreshes,
    /// which a refresh thread woken late for one tick and on time for the next makes short.
    pub(crate) fn refresh_period(&self) -> Option<Duration> {
        self.state.lock().refresh_period
    }

    /// A frame of the window's showed present `latest`: the presents through it that no frame before
    /// it showed or passed over, for the window's late frames (`super::late_frames`); `None` where
    /// there is none, or each kept what the display showed. Of more than the last [`CAME`], the
    /// oldest are left out.
    pub(crate) fn fresh(&self, latest: u64) -> Option<Fresh> {
        let now = (self.now)();
        let mut state = self.state.lock();
        let from = (state.fresh).max(state.next.saturating_sub(CAME.to_u64()));
        state.fresh = state.fresh.max(latest + 1);
        let mut came = (from..=latest)
            .filter_map(|n| state.came.get((n % CAME.to_u64()).to_usize()).copied()?);
        let first = came.next()?;
        let last = came.next_back().unwrap_or(first);
        let ago =
            |(taken, shown)| [taken, shown].map(|at: MonoTime| now.saturating_duration_since(at));
        Some(Fresh {
            first: ago(first),
            last: ago(last),
        })
    }

    /// The window draws the latest present: it takes every present shown so far that no draw
    /// took, and, until it hands its [`Drawing`] back to [`Self::let_go`], holds the answer of
    /// every present shown after the latest one now, whose surface it may read.
    pub(crate) fn drawn(&self) -> Drawing {
        Self::take(&mut self.state.lock())
    }

    /// What [`Drawing::latest`] would say of a draw that began now, with nothing taken or held:
    /// for a frame encoded before its draw takes its presents ([`Self::drawn_if`]).
    pub(crate) fn ahead(&self) -> (Option<u64>, u64) {
        let state = self.state.lock();
        let untaken = (state.owed.iter().rev()).take_while(|owed| !owed.taken_by_draw);
        (state.next.checked_sub(1), untaken.count().to_u64())
    }

    /// [`Self::drawn`], where `latest`, the number [`Self::ahead`] answered, is still the latest
    /// present shown; `None`, with nothing taken or held, where one was shown since. Until then
    /// the frame encoded at that answer held no present's answer: the answer of a present shown
    /// since frees the surface the frame reads for the guest to write, so such a frame is never
    /// to be committed.
    pub(crate) fn drawn_if(&self, latest: Option<u64>) -> Option<Drawing> {
        let mut state = self.state.lock();
        (state.next.checked_sub(1) == latest).then(|| Self::take(&mut state))
    }

    /// [`Self::drawn`], on its state.
    fn take(state: &mut AnswersState<A>) -> Drawing {
        let end = state.next;
        let mut first = end;
        for (owed, number) in state.owed.iter_mut().rev().zip((0..end).rev()) {
            if owed.taken_by_draw {
                break;
            }
            owed.taken_by_draw = true;
            first = number;
        }
        let reads = end.checked_sub(1);
        if let Some(latest) = reads {
            state.reading.push(latest);
        }
        Drawing {
            took: first..end,
            reads,
        }
    }

    /// The draw `drawing` lets go, `how`: it was scheduled where the guest's next write of the
    /// surface it may read runs after it, or it has finished on the GPU, or will not come
    /// (`DrawnPresents::after`). The presents after the one it may read are no longer held by it.
    pub(crate) fn let_go(&self, drawing: Drawing, how: LetGo) {
        if drawing.is_empty() {
            return;
        }
        let drawn = ((self.now)(), how);
        let mut state = self.state.lock();
        if let Some(reads) = drawing.reads
            && let Some(i) = state.reading.iter().position(|&r| r == reads)
        {
            state.reading.swap_remove(i);
        }
        let front = state.next - state.owed.len().to_u64();
        for number in drawing.took {
            if let Some(owed) = number
                .checked_sub(front)
                .and_then(|i| state.owed.get_mut(i.to_usize()))
                && owed.drawn.is_none()
            {
                owed.drawn = Some(drawn);
            }
        }
    }

    /// A refresh of the device's display: the presents shown before it are answered, oldest
    /// first, but those after one whose surface a window draw that holds answers may read. The
    /// guest completes its transactions oldest first, and an answer frees the surfaces of the
    /// presents before it for the guest to draw into, never its own: none is given while a write
    /// of one of those surfaces could still run before a window draw that reads it. `period` is
    /// the device's grid's (`reims_vgpu_graphics`'s `Host::refreshed`): a refresh's length
    /// ([`Self::refresh_period`]).
    pub(crate) fn refreshed(&self, period: Duration) {
        self.answer_shown(Some(period));
    }

    /// The presents shown so far answered as at a refresh ([`Self::refreshed`]), with none of the
    /// display's: for a save of a device whose refreshes have stopped.
    pub(crate) fn answered_stopped(&self) {
        self.answer_shown(None);
    }

    /// The presents shown so far answered, at a refresh of `period`, or at none.
    fn answer_shown(&self, period: Option<Duration>) {
        let at = (self.now)();
        let timed = log::log_enabled!(target: TIMING, log::Level::Debug);
        let summed = super::summary::on();
        let mut timings = Vec::new();
        let mut summary = Vec::new();
        let answers: Vec<A> = {
            let mut state = self.state.lock();
            if period.is_some() {
                state.refreshes += 1;
                state.last_refresh = Some(at);
                state.refresh_period = period;
            }
            let now = state.refreshes;
            // The latest present a draw that holds may read: those after it wait for the draw.
            let held_after = state.reading.iter().copied().min();
            let mut number = state.next - state.owed.len().to_u64();
            let mut answers = Vec::new();
            while state.owed.front().is_some_and(|owed| owed.finished)
                && held_after.is_none_or(|r| number <= r)
            {
                if let Some(owed) = state.owed.pop_front() {
                    if summed {
                        summary.push((owed.taken.at, owed.shown));
                    }
                    if timed {
                        timings.push(Timing {
                            taken: owed.taken,
                            shown: owed.shown,
                            window: true,
                            taken_by_draw: owed.taken_by_draw,
                            drawn: owed.drawn,
                            refresh: now,
                            at,
                        });
                    }
                    answers.push(owed.answer);
                }
                number += 1;
            }
            let unheld = state.owed.front().is_none_or(|owed| !owed.finished);
            if !answers.is_empty() || unheld {
                state.held = None;
            }
            if !unheld {
                let held = (state.held).get_or_insert_with(|| OpenWait::new("present-draw"));
                if held.due() {
                    held.say("a present's answer waits for the window's draw before it".to_owned());
                }
            }
            answers
        };
        for answer in answers {
            answer.answer_ok();
        }
        for timing in timings {
            timing.log();
        }
        for (taken, shown) in summary {
            super::summary::answered(taken, shown, at);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::{Arc, Weak};

    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Duration;

    use reims_vgpu_vulkan::core::platform::os::clock::MonoTime;
    use reims_vgpu_vulkan::core::sync::Mutex;

    use reims_vgpu_graphics::wire::{RGFX_CONTEXT_OBJ_ID_SHIFT, RgfxSurfaceWriter};

    use super::{
        Answer, AskBehind, Awaited, Cut, Drawing, FillSeen, Handled, LATE_LEAST, LastWriter, Late,
        LetGo, PresentAnswers, QueueTaken, Ran, TIMING, Taken, handled, with_handled,
    };

    /// The device's grid's period, a refresh's length.
    const PERIOD: Duration = Duration::from_nanos(16_666_667);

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

    /// After a load, the first present the guest makes and no other is told of, with when it came and
    /// was shown since the load's end; the load's own show of the save's picture is not, though it is
    /// shown after the load ended. Without a load none is
    #[test]
    fn the_first_present_since_a_load_is_told_of_once() {
        let now = Arc::new(AtomicU64::new(5));
        let clock = Arc::clone(&now);
        let answers = PresentAnswers::<Recorded>::new(Box::new(move || {
            MonoTime::from_nanos(clock.load(Ordering::SeqCst) * 1_000_000)
        }));
        let at = |ms| now.store(ms, Ordering::SeqCst);
        assert_eq!(answers.first_since_load(answers.taken()), None);
        let saved = answers.taken();
        at(10);
        answers.loaded();
        at(12);
        assert_eq!(answers.first_since_load(saved), None);
        at(910);
        let first = answers.taken();
        at(925);
        let told = [900, 915].map(Duration::from_millis);
        assert_eq!(answers.first_since_load(first), Some(told));
        assert_eq!(answers.first_since_load(answers.taken()), None);
    }

    /// A refresh's length is the period of the device's grid that the refresh thread stepped
    /// by, known from the first refresh, however close two refreshes come on the host's clock
    /// (a refresh thread woken late for one tick and on time for the next)
    #[test]
    fn a_refresh_s_length_is_the_grid_s_period_not_the_gap_between_two() {
        let clock = Arc::new(AtomicU64::new(0));
        let answers = PresentAnswers::<Recorded>::new(Box::new({
            let clock = Arc::clone(&clock);
            move || MonoTime::from_nanos(clock.load(Ordering::SeqCst))
        }));
        assert_eq!(answers.refresh_period(), None);
        clock.store(1_000_000_000, Ordering::SeqCst);
        answers.refreshed(PERIOD);
        assert_eq!(
            answers.refresh_period(),
            Some(PERIOD),
            "known from the first"
        );
        clock.store(1_000_001_000, Ordering::SeqCst);
        answers.refreshed(PERIOD);
        assert_eq!(answers.refresh_period(), Some(PERIOD), "not the gap");
    }

    /// How the window treats each frame in [`guest_at_the_limit`].
    #[derive(Clone, Copy)]
    enum Window {
        /// Draws it as it is shown, the draw letting go before the next refresh.
        Draws,
        /// Draws it as it is shown, the draw letting go only after the next refresh.
        DrawsLate,
        /// Draws nothing (hidden).
        Hidden,
    }

    /// A guest that presents once each refresh, after it, with at most two presents unanswered
    /// (the kext's display pipe), over `refreshes` refreshes: the refreshes at which it would have
    /// had to wait, and each frame's answer as (frame, refresh it was shown after, refresh it
    /// was answered at).
    fn guest_at_the_limit(window: Window, refreshes: u64) -> (Vec<u64>, Vec<(usize, u64, u64)>) {
        let answers = PresentAnswers::<Recorded>::default();
        let log = Arc::new(Mutex::new(Vec::new()));
        let refresh = Arc::new(Mutex::new(0u64));
        let mut shown_at = Vec::new();
        let mut waited = Vec::new();
        let mut late = Drawing::default();
        for r in 1..=refreshes {
            *refresh.lock() = r;
            answers.refreshed(PERIOD);
            // The draw of the frame before lets go only now, just after this refresh.
            answers.let_go(std::mem::take(&mut late), LetGo::Finished);
            let unanswered = shown_at.len() - log.lock().len();
            if unanswered >= 2 {
                waited.push(r);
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
            match window {
                Window::Draws => {
                    let drawn = answers.drawn();
                    answers.let_go(drawn, LetGo::Scheduled);
                }
                Window::DrawsLate => late = answers.drawn(),
                Window::Hidden => {}
            }
        }
        let answered = log
            .lock()
            .iter()
            .map(|&(frame, at)| (frame, shown_at[frame], at))
            .collect();
        (waited, answered)
    }

    /// A guest presenting once a vblank never waits on its limit of two: each frame is answered
    /// at the refresh after its show, whether the window's draw of it lets go before that
    /// refresh, only after it, or never comes (a hidden window), as a Mac's display completes a
    /// flip at the vblank that latches it
    #[test]
    fn a_present_is_answered_at_the_vblank_after_its_show() {
        for window in [Window::Draws, Window::DrawsLate, Window::Hidden] {
            let (waited, answered) = guest_at_the_limit(window, 12);
            assert!(
                waited.is_empty(),
                "the guest waited on its limit at {waited:?}"
            );
            assert_eq!(answered.len(), 11, "a frame went unanswered");
            for (frame, shown, at) in answered {
                assert_eq!(at, shown + 1, "frame {frame}'s answer");
            }
        }
    }

    /// The refreshes [`one_queue`] runs, and the ticks of the GPU's queue from one to the next.
    const REFRESHES: u64 = 80;
    const TICKS: u64 = 4;

    /// A window draw in [`one_queue`].
    struct Draw {
        /// The surface it reads, and the tick it began at.
        surface: usize,
        began: u64,
        /// What it holds, until it lets go.
        drawing: Option<Drawing>,
        /// The ticks it runs on the GPU, once it is scheduled.
        runs: Option<std::ops::Range<u64>>,
    }

    /// The GPU's one queue, which runs what is scheduled on it in that order, a refresh every
    /// [`TICKS`] of its ticks, under a compositor that draws its frames into [`SURFACES`] surfaces
    /// in turn, each frame's write a tick on the queue and its present shown once the write has
    /// run, with at most two presents unanswered; and a window that draws each present as it is
    /// shown, each draw `slow` ticks on the queue, scheduled there `late` ticks after it began,
    /// letting go of the answers it holds then, or as it begins where `at_begin`. Over
    /// [`REFRESHES`] refreshes: the frames the guest drew; how many times a write ran on the
    /// queue before a window draw begun before it that reads its surface had run; and each
    /// frame's answer, as (the tick its present was shown at, the refresh that answered it).
    fn one_queue(slow: u64, late: u64, at_begin: bool) -> (usize, usize, Vec<(u64, u64)>) {
        let answers = PresentAnswers::<Recorded>::default();
        let log = Arc::new(Mutex::new(Vec::new()));
        let refresh = Arc::new(Mutex::new(0u64));
        // The tick from which the queue is free.
        let mut queue = 0u64;
        let mut draws: Vec<Draw> = Vec::new();
        // The frames written and not yet shown: (frame, surface, the tick its write has run by).
        let mut writing: VecDeque<(usize, usize, u64)> = VecDeque::new();
        let mut shown_at = Vec::new();
        let mut frames = 0usize;
        let mut overtaken = 0usize;
        for tick in 0..=REFRESHES * TICKS {
            // The draws due are scheduled, behind what the queue holds, and let go.
            for draw in &mut draws {
                if draw.runs.is_some() || draw.began + late > tick {
                    continue;
                }
                let start = queue.max(tick);
                queue = start + slow;
                draw.runs = Some(start..queue);
                if let Some(drawing) = draw.drawing.take() {
                    answers.let_go(drawing, LetGo::Scheduled);
                }
            }
            // The frames whose writes have run are shown, and the window draws each.
            while writing.front().is_some_and(|&(_, _, end)| end <= tick) {
                let Some((frame, surface, _)) = writing.pop_front() else {
                    break;
                };
                shown_at.push(tick);
                answers.shown(
                    Recorded {
                        frame,
                        log: Arc::clone(&log),
                        refresh: Arc::clone(&refresh),
                    },
                    answers.taken(),
                );
                let mut drawing = Some(answers.drawn());
                if at_begin && let Some(drawing) = drawing.take() {
                    answers.let_go(drawing, LetGo::Scheduled);
                }
                draws.push(Draw {
                    surface,
                    began: tick,
                    drawing,
                    runs: None,
                });
            }
            if tick % TICKS == 0 {
                *refresh.lock() = tick / TICKS;
                answers.refreshed(PERIOD);
            }
            // Frame f draws into surface f % SURFACES, which frame f - SURFACES showed last: free
            // once a present after that one is answered, with at most two unanswered.
            let answered = log.lock().len();
            let freed = frames < SURFACES || frames - SURFACES + 2 <= answered;
            if !freed || frames - answered >= 2 {
                continue;
            }
            let surface = frames % SURFACES;
            let start = queue.max(tick);
            queue = start + 1;
            // Every draw begun by now that reads the surface must have run before the write.
            overtaken += (draws.iter())
                .filter(|d| d.surface == surface)
                .filter(|d| d.runs.as_ref().is_none_or(|runs| start < runs.end))
                .count();
            writing.push_back((frames, surface, queue));
            frames += 1;
        }
        let answered = (log.lock().iter())
            .map(|&(frame, at)| (shown_at[frame], at))
            .collect();
        (frames, overtaken, answered)
    }

    /// The compositor's surfaces in [`one_queue`], which its frames take in turn.
    const SURFACES: usize = 3;

    /// What an answer frees is the surface of every present before it, never its own, and the
    /// guest's work that writes a freed surface goes on the GPU's one queue with the window's
    /// draws, which runs them in the order they were scheduled: a guest that draws into a surface
    /// again only once the answer of a present after the one that last showed it has come never
    /// has that write run before a window draw that reads the surface, however long the draws
    /// run on the GPU (up to four refreshes) and however late they are scheduled (up to two
    /// refreshes and more), as no draw lets go of the answers it holds before it is scheduled. A
    /// draw scheduled as it begins, as the rt platform schedules one that presents, holds no
    /// answer past the refresh after its present's show, however long it then runs. Letting go
    /// as the draw begins instead lets a write run before a draw scheduled late
    #[test]
    fn the_guest_never_writes_a_surface_ahead_of_a_window_draw_that_reads_it() {
        for slow in [1u64, 4, 8, 16] {
            for late in [0u64, 3, 9] {
                let (frames, overtaken, answered) = one_queue(slow, late, false);
                assert_eq!(
                    overtaken, 0,
                    "slow {slow}, late {late}: a write ran before a window draw that reads its \
                     surface"
                );
                assert!(
                    frames >= (REFRESHES * TICKS / (slow + late + 2)) as usize,
                    "slow {slow}, late {late}: the guest drew only {frames} frames"
                );
                if late == 0 {
                    for (shown, at) in answered {
                        assert_eq!(
                            at,
                            shown.div_ceil(TICKS),
                            "slow {slow}: the answer of a frame shown at tick {shown}"
                        );
                    }
                }
            }
        }
        let (_, overtaken, _) = one_queue(4, 9, true);
        assert!(
            overtaken > 0,
            "draws that let go as they began let no write run before them"
        );
    }

    /// No present after one whose surface a window draw may read is answered until that draw
    /// lets go, as it is scheduled, however many refreshes that takes: the later present's answer
    /// would free that surface for the guest to write before the draw runs. Once the draw is
    /// scheduled, the next refresh answers it, however long the draw then runs on the GPU. The
    /// present whose surface the draw reads is answered at the refresh after its show
    #[test]
    fn a_later_answer_waits_for_the_scheduling_of_a_draw_of_an_earlier_surface() {
        let answers = PresentAnswers::<Recorded>::default();
        let log = Arc::new(Mutex::new(Vec::new()));
        let refresh = Arc::new(Mutex::new(0u64));
        let rec = |frame| Recorded {
            frame,
            log: Arc::clone(&log),
            refresh: Arc::clone(&refresh),
        };
        answers.shown(rec(0), answers.taken());
        // The window takes frame 0, and its draw is not yet scheduled.
        let drawing = answers.drawn();
        answers.shown(rec(1), answers.taken());
        for r in 1..=3 {
            *refresh.lock() = r;
            answers.refreshed(PERIOD);
        }
        assert_eq!(
            *log.lock(),
            [(0, 1)],
            "frame 1 answered before frame 0's draw was scheduled"
        );
        answers.let_go(drawing, LetGo::Scheduled);
        *refresh.lock() = 4;
        answers.refreshed(PERIOD);
        assert_eq!(*log.lock(), [(0, 1), (1, 4)]);
    }

    /// A later draw that lets go first (scheduled, finished, or dropped) does not let go of what
    /// an earlier one holds: the presents after the earlier one's surface wait for it
    #[test]
    fn a_later_draw_done_first_waits_for_the_earlier() {
        let answers = PresentAnswers::<Recorded>::default();
        let log = Arc::new(Mutex::new(Vec::new()));
        let refresh = Arc::new(Mutex::new(0u64));
        let rec = |frame| Recorded {
            frame,
            log: Arc::clone(&log),
            refresh: Arc::clone(&refresh),
        };
        answers.shown(rec(0), answers.taken());
        let first = answers.drawn();
        answers.shown(rec(1), answers.taken());
        let second = answers.drawn();
        answers.shown(rec(2), answers.taken());
        answers.let_go(second, LetGo::Scheduled);
        for r in 1..=3 {
            *refresh.lock() = r;
            answers.refreshed(PERIOD);
        }
        assert_eq!(
            *log.lock(),
            [(0, 1)],
            "answered past the earlier draw's surface"
        );
        answers.let_go(first, LetGo::Finished);
        *refresh.lock() = 4;
        answers.refreshed(PERIOD);
        assert_eq!(*log.lock(), [(0, 1), (1, 4), (2, 4)]);
    }

    /// A present shown before its writers finished is answered at the first refresh after they
    /// have, and those after it no earlier, however many refreshes come before: the kext's queue
    /// of two so holds a guest back as it does where a present is shown at its writers' end.
    #[test]
    fn a_present_drawn_behind_its_writers_is_answered_once_they_have_finished() {
        let answers = PresentAnswers::<Recorded>::default();
        let log = Arc::new(Mutex::new(Vec::new()));
        let refresh = Arc::new(Mutex::new(0u64));
        let rec = |frame| Recorded {
            frame,
            log: Arc::clone(&log),
            refresh: Arc::clone(&refresh),
        };
        let refreshed = |r| {
            *refresh.lock() = r;
            answers.refreshed(PERIOD);
        };
        answers.shown(rec(0), answers.taken());
        let (_, first) = answers.shown_unfinished(rec(1), answers.taken());
        let (_, second) = answers.shown_unfinished(rec(2), answers.taken());
        answers.let_go(answers.drawn(), LetGo::Scheduled);
        refreshed(1);
        refreshed(2);
        assert_eq!(*log.lock(), [(0, 1)], "answered ahead of its writers");
        answers.finished(second);
        refreshed(3);
        assert_eq!(*log.lock(), [(0, 1)], "answered ahead of the one before it");
        answers.finished(first);
        assert_eq!(*log.lock(), [(0, 1)], "answered between two refreshes");
        refreshed(4);
        assert_eq!(*log.lock(), [(0, 1), (1, 4), (2, 4)]);
        // One answered already: nothing.
        answers.finished(first);
    }

    /// The GPU's queue has a buffer's work once its handler ran, and what comes before it on its
    /// queue. A buffer of the host's video, and those behind it, it has only once the video's has
    /// finished; a queue no present ever waited for marks nothing; and a present that waits for
    /// a buffer has its window asked as the buffer goes, once.
    #[test]
    fn a_queue_s_marks_say_what_the_gpu_s_queue_has() {
        let window = Arc::new(Asked::default());
        let woken = &window.0;
        let marks = Arc::new(QueueTaken::new());
        let want = |seqno| {
            let window: Weak<Asked> = Arc::downgrade(&window);
            let present = Awaited::new(window);
            marks.want(seqno, &present);
            present.listed();
        };
        assert!(marks.handler(1, false).is_none(), "no present waited yet");
        marks.name();
        let goes = |seqno, video| marks.handler(seqno, video).expect("a handler");
        let (second, third, fourth) = (goes(2, false), goes(3, true), goes(4, false));
        want(2);
        want(4);
        assert!(!marks.has(2, 0));
        drop(third);
        second();
        assert_eq!(woken.load(Ordering::SeqCst), 1);
        fourth();
        assert_eq!(woken.load(Ordering::SeqCst), 2);
        want(4);
        goes(5, false)();
        assert_eq!(woken.load(Ordering::SeqCst), 2, "asked for what it had");
        assert!(!marks.has(4, 2), "ahead of the video before it");
        assert!(marks.has(4, 3));
        assert!(!marks.has(6, 5));
    }

    /// A window that counts the frames it is asked for.
    #[derive(Default)]
    struct Asked(AtomicU64);

    impl AskBehind for Asked {
        fn ask_behind(&self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    /// A present behind two queues' buffers has its window asked once, as the last of them goes,
    /// not as the first does, which leaves nothing new to draw; and one shown before its buffer's
    /// mark is looked through the list for has it asked for nothing.
    #[test]
    fn a_present_asks_for_one_frame_as_its_last_writer_goes_and_none_once_shown() {
        let window = Arc::new(Asked::default());
        let asked = || window.0.load(Ordering::SeqCst);
        let present = || {
            let window: Weak<Asked> = Arc::downgrade(&window);
            Awaited::new(window)
        };
        let queues = [(); 2].map(|()| Arc::new(QueueTaken::new()));
        queues.iter().for_each(|queue| queue.name());
        let goes = |queue: usize, seqno| (queues[queue].handler(seqno, false)).expect("a handler");

        let both = present();
        queues[0].want(1, &both);
        // One that goes while the others are still being listed.
        goes(0, 1)();
        queues[0].want(2, &both);
        queues[1].want(1, &both);
        both.listed();
        assert_eq!(asked(), 0);
        goes(1, 1)();
        assert_eq!(asked(), 0, "asked with a writer still to go");
        goes(0, 2)();
        assert_eq!(asked(), 1);

        let shown = present();
        queues[0].want(3, &shown);
        shown.listed();
        shown.shown();
        goes(0, 3)();
        assert_eq!(asked(), 1, "asked for a present already shown");
    }

    /// A frame encoded ahead of its draw's take of the presents holds no answer: a refresh
    /// meanwhile answers the present it shows and one shown after it. The draw takes the presents
    /// where its frame's is still the latest, answered meanwhile or not, and holds the answers of
    /// those shown after it from then; where a newer one was shown, it takes and holds nothing
    #[test]
    fn a_frame_encoded_ahead_holds_no_answer_until_its_draw_takes_the_presents() {
        let answers = PresentAnswers::<Recorded>::default();
        let log = Arc::new(Mutex::new(Vec::new()));
        let refresh = Arc::new(Mutex::new(0u64));
        let rec = |frame| Recorded {
            frame,
            log: Arc::clone(&log),
            refresh: Arc::clone(&refresh),
        };
        let refreshed = |r| {
            *refresh.lock() = r;
            answers.refreshed(PERIOD);
        };
        assert_eq!(answers.ahead(), (None, 0));
        answers.shown(rec(0), answers.taken());
        let ahead = answers.ahead();
        assert_eq!(ahead, (Some(0), 1));
        answers.shown(rec(1), answers.taken());
        refreshed(1);
        assert_eq!(
            *log.lock(),
            [(0, 1), (1, 1)],
            "held by a frame encoded ahead"
        );
        assert!(
            answers.drawn_if(ahead.0).is_none(),
            "frame 1 was shown since"
        );

        let ahead = answers.ahead();
        refreshed(2);
        let drawing = answers.drawn_if(ahead.0).expect("still the latest");
        answers.shown(rec(2), answers.taken());
        refreshed(3);
        assert_eq!(*log.lock(), [(0, 1), (1, 1)], "answered past the draw");
        answers.let_go(drawing, LetGo::Scheduled);
        refreshed(4);
        assert_eq!(*log.lock(), [(0, 1), (1, 1), (2, 4)]);
    }

    /// A draw that began before any present was shown reads the scanout, and holds no answer
    #[test]
    fn a_draw_before_any_present_holds_none() {
        let answers = PresentAnswers::<Recorded>::default();
        let log = Arc::new(Mutex::new(Vec::new()));
        let refresh = Arc::new(Mutex::new(0u64));
        let drawing = answers.drawn();
        assert!(drawing.is_empty());
        answers.shown(
            Recorded {
                frame: 0,
                log: Arc::clone(&log),
                refresh: Arc::clone(&refresh),
            },
            answers.taken(),
        );
        *refresh.lock() = 1;
        answers.refreshed(PERIOD);
        assert_eq!(*log.lock(), [(0, 1)]);
        answers.let_go(drawing, LetGo::Finished);
    }

    /// Each answer logs at debug where its present's time went: the refresh it was taken after,
    /// where the window's draw of it was (scheduled or done, and when, or under way), and the
    /// refresh that answered it, counted from its take
    #[test]
    fn each_answer_logs_its_timing_at_debug() {
        let logs = reims_vgpu_vulkan::core::testkit::logs::capture();
        // A clock 100 us on at each read.
        let clock = AtomicU64::new(0);
        let answers = PresentAnswers::<Recorded>::new(Box::new(move || {
            MonoTime::from_nanos(clock.fetch_add(100_000, Ordering::Relaxed))
        }));
        let log = Arc::new(Mutex::new(Vec::new()));
        let refresh = Arc::new(Mutex::new(0u64));
        let rec = |frame| Recorded {
            frame,
            log: Arc::clone(&log),
            refresh: Arc::clone(&refresh),
        };
        // Taken before any refresh, its draw scheduled at once: answered at the first.
        answers.shown(rec(0), answers.taken());
        let drawing = answers.drawn();
        answers.let_go(drawing, LetGo::Scheduled);
        answers.refreshed(PERIOD);
        // Taken after refresh 1, never drawn: answered at the next refresh.
        answers.shown(rec(1), answers.taken());
        answers.refreshed(PERIOD);
        // Taken after refresh 2, its draw not yet let go at the next.
        answers.shown(rec(2), answers.taken());
        let drawing = answers.drawn();
        answers.refreshed(PERIOD);
        answers.let_go(drawing, LetGo::Scheduled);
        // Taken after refresh 3, its draw finished at once (a surface a write may reach around
        // the platform's queue).
        answers.shown(rec(3), answers.taken());
        let drawing = answers.drawn();
        answers.let_go(drawing, LetGo::Finished);
        answers.refreshed(PERIOD);
        let lines: Vec<String> = (logs.take().into_iter())
            .filter(|(level, target, _)| *level == log::Level::Debug && target == TIMING)
            .map(|(_, _, line)| line)
            .collect();
        assert_eq!(
            lines,
            [
                "a present taken before the first refresh: shown 100 us after its take, its draw \
                 scheduled 100 us after its show, answered at refresh 1 (1 after its take), 300 us \
                 after its take",
                "a present taken 100 us after refresh 1: shown 100 us after its take, undrawn, \
                 answered at refresh 2 (1 after its take), 200 us after its take",
                "a present taken 100 us after refresh 2: shown 100 us after its take, its draw \
                 under way, answered at refresh 3 (1 after its take), 200 us after its take",
                "a present taken 200 us after refresh 3: shown 100 us after its take, its draw \
                 done 100 us after its show, answered at refresh 4 (1 after its take), 300 us \
                 after its take",
            ]
        );
        drop(logs);
        assert_eq!(log.lock().len(), 4, "all answered");
    }

    /// A display with no window to draw its presents (a headless device, or a window with no
    /// sink) answers each at its show, logs its timing line there at debug, naming the last
    /// refresh before its show as the one that answered it, and counts it in the host's summary
    #[test]
    fn a_present_with_no_window_is_answered_timed_and_counted_at_its_show() {
        let logs = reims_vgpu_vulkan::core::testkit::logs::capture();
        super::super::summary::count_presents();
        drop(super::super::summary::take_presents());
        // A clock 100 us on at each read.
        let clock = AtomicU64::new(0);
        let answers = PresentAnswers::<Recorded>::new(Box::new(move || {
            MonoTime::from_nanos(clock.fetch_add(100_000, Ordering::Relaxed))
        }));
        let log = Arc::new(Mutex::new(Vec::new()));
        let refresh = Arc::new(Mutex::new(0u64));
        let rec = |frame| Recorded {
            frame,
            log: Arc::clone(&log),
            refresh: Arc::clone(&refresh),
        };
        // Taken before any refresh: answered at its show.
        answers.answered_at_show(rec(0), answers.taken());
        assert_eq!(*log.lock(), [(0, 0)]);
        // Taken after refresh 1, shown after refresh 2: answered at its show, no refresh later.
        *refresh.lock() = 1;
        answers.refreshed(PERIOD);
        let taken = answers.taken();
        *refresh.lock() = 2;
        answers.refreshed(PERIOD);
        answers.answered_at_show(rec(1), taken);
        assert_eq!(*log.lock(), [(0, 0), (1, 2)]);
        let lines: Vec<String> = (logs.take().into_iter())
            .filter(|(level, target, _)| *level == log::Level::Debug && target == TIMING)
            .map(|(_, _, line)| line)
            .collect();
        assert_eq!(
            lines,
            [
                "a present taken before the first refresh: shown 100 us after its take, no window \
                 to draw it, answered at refresh 0 (0 after its take), 100 us after its take",
                "a present taken 100 us after refresh 1: shown 200 us after its take, no window to \
                 draw it, answered at refresh 2 (1 after its take), 200 us after its take",
            ]
        );
        let us = Duration::from_micros;
        assert_eq!(
            super::super::summary::take_presents(),
            [[us(100), us(0), us(100)], [us(200), us(0), us(200)]]
        );
    }

    /// A present's late-show line fires where a refresh of its display came between its take and
    /// its show, though it waited no longer than the median, and gives its last writer's walk and
    /// commit, its GPU run, its completed handler's entry and its wait for its surface's fill; a
    /// present shown before its display's next refresh, within twice the median, logs none
    #[test]
    fn a_present_shown_after_a_refresh_past_its_take_logs_its_writers_gpu_run_and_its_fill() {
        let logs = reims_vgpu_vulkan::core::testkit::logs::capture();
        let us = |n: u64| MonoTime::from_nanos(n * 1000);
        let taken = |at: u64| Taken {
            at: us(at),
            refreshes: 0,
            since_refresh: None,
        };
        let mut late = Late::default();
        // A window of presents each shown 1 ms after its take, before the next refresh.
        for i in 0..u64::try_from(LATE_LEAST).expect("small") {
            late.shown(&taken(10_000 * i), None, None, 0, us(10_000 * i + 1000));
        }
        late.shown(&taken(100_000), None, None, 0, us(101_000));
        // Shown 1.5 ms after its take, after a refresh.
        let queue = (2 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 5;
        let writer = LastWriter {
            writer: RgfxSurfaceWriter {
                queue_obj_id: queue,
                seqno: 7,
            },
            seen: Some(us(199_500)),
            walk: Some((us(199_700), us(199_900))),
            done: us(201_000),
            ran: Some((us(200_200), us(200_900))),
            entered: Some(us(200_950)),
            cut: Cut::Whole,
        };
        let fill = FillSeen {
            done: Some(us(200_100)),
            block: Some(65536),
        };
        late.shown(&taken(200_000), Some(writer), Some(fill), 1, us(201_500));
        // Shown 0.5 ms after its take, after two refreshes, its fill's end not seen.
        let fill = FillSeen {
            done: None,
            block: None,
        };
        late.shown(&taken(300_000), None, Some(fill), 2, us(300_500));
        let lines: Vec<String> = (logs.take().into_iter())
            .filter(|(level, target, _)| *level == log::Level::Debug && target == TIMING)
            .map(|(_, _, line)| line)
            .collect();
        assert_eq!(
            lines,
            [
                format!(
                    "a present shown late, 1500 us after its take (1.5 times the median 1000 us of \
                     the last 9; a refresh of its display came between its take and its show (1 in \
                     all)): its last writer to finish, the command buffer seqno 7 of queue \
                     {queue:#x} of context 2, first seen by the host 500 us before the present's \
                     take, walked from 300 us before to its commit to rt 100 us before the \
                     present's take, on the GPU whole from 200 us after to 900 us after the \
                     present's take (700 us), rt's completed handler of it entered 50 us after \
                     its GPU end, \
                     its completion posted 1000 us after the present's take; it waited for its \
                     surface's fill, of a block of 65536 bytes, seen done 100 us after its take; \
                     on the host's monotonic clock, in us: the present's take 200000, the \
                     buffer's first sight 199500, its walk 199700, its commit 199900, its \
                     CB_COMPLETE's GPU start 200200 and end 200900, its last part's GPU end \
                     200900, its handler's entry 200950, its completion 201000"
                ),
                "a present shown late, 500 us after its take (0.5 times the median 1000 us of the \
                 last 10; a refresh of its display came between its take and its show (2 in \
                 all)): none of its writers finished after its take; it waited for its surface's \
                 fill, in no block, its end not seen; on the host's monotonic clock, in us: its \
                 take 300000"
                    .to_owned(),
            ]
        );
    }

    /// A buffer's GPU run, its completed handler's entry where that was read, and its last part's
    /// own end where its walk could cut it, count back from the clock's reading at its
    /// completion's post, and the run is not known where its start is 0 or it ends before it starts
    #[test]
    fn a_gpu_run_is_known_only_where_it_starts_and_ends_in_order() {
        let us = Duration::from_micros;
        let handled = |entered, cut| Handled { entered, cut };
        assert_eq!(
            Ran::before(
                10_000_000,
                4_000_000,
                7_000_000,
                handled(9_000_000, Cut::Parts(Some(8_000_000))),
            ),
            Some(Ran {
                started: us(6000),
                ended: us(3000),
                entered: Some(us(1000)),
                cut: Cut::Parts(Some(us(2000))),
            })
        );
        assert_eq!(
            Ran::before(10_000_000, 4_000_000, 7_000_000, Handled::NONE),
            Some(Ran {
                started: us(6000),
                ended: us(3000),
                entered: None,
                cut: Cut::Unknown,
            })
        );
        let whole = handled(9_000_000, Cut::Whole);
        assert_eq!(Ran::before(10_000_000, 0, 7_000_000, whole), None);
        assert_eq!(Ran::before(10_000_000, 7_000_000, 4_000_000, whole), None);
    }

    /// A completion's post carries what its completed handler read to its sink on whichever
    /// thread runs it, and nothing outside it
    #[test]
    fn what_a_handler_read_is_read_only_inside_its_post() {
        assert_eq!(handled(), Handled::NONE);
        let read = Handled {
            entered: 42,
            cut: Cut::Parts(Some(41)),
        };
        assert_eq!(with_handled(read, handled), read);
        assert_eq!(handled(), Handled::NONE);
    }

    /// A late present's writer its walk could cut has its line give its first part's start, its
    /// last part's own end, its parts' GPU time summed and the gaps between its parts, and time
    /// its completed handler's entry from its last part's end; where its last part's end is not
    /// known, the entry is timed from the present's take; where its handler did not say whether
    /// it was cut, the line says what its `CB_COMPLETE`'s times are
    #[test]
    fn a_cut_writer_s_line_times_its_handler_from_its_last_part_s_end() {
        let logs = reims_vgpu_vulkan::core::testkit::logs::capture();
        let us = |n: u64| MonoTime::from_nanos(n * 1000);
        let taken = |at: u64| Taken {
            at: us(at),
            refreshes: 0,
            since_refresh: None,
        };
        let mut late = Late::default();
        let writer = |cut, entered| LastWriter {
            writer: RgfxSurfaceWriter {
                queue_obj_id: (2 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 5,
                seqno: 7,
            },
            seen: None,
            walk: None,
            done: us(203_000),
            ran: Some((us(200_200), us(200_900))),
            entered,
            cut,
        };
        let cases = [
            (Cut::Parts(Some(us(202_400))), Some(us(202_500))),
            (Cut::Parts(None), Some(us(202_500))),
            (Cut::Unknown, None),
        ];
        let (take, show) = (taken(200_000), us(203_500));
        for (cut, entered) in cases {
            late.shown(&take, Some(writer(cut, entered)), None, 1, show);
        }
        let lines: Vec<String> = (logs.take().into_iter())
            .filter(|(level, target, _)| *level == log::Level::Debug && target == TIMING)
            .map(|(_, _, line)| line)
            .collect();
        assert_eq!(lines.len(), 3, "{lines:?}");
        let has = |line: &str, parts: &[&str]| {
            for part in parts {
                assert!(line.contains(part), "{part:?} in {line:?}");
            }
        };
        has(
            &lines[0],
            &[
                "on the GPU from its first part's start 200 us after to its last part's end 2400 \
                 us after the present's take (2200 us: its parts' GPU time summed 700 us, the \
                 gaps between its parts 1500 us), rt's completed handler of it entered 100 us \
                 after its last part's GPU end, its completion posted",
                "its CB_COMPLETE's GPU start 200200 and end 200900, its last part's GPU end \
                 202400, its handler's entry 202500,",
            ],
        );
        has(
            &lines[1],
            &[
                "on the GPU from its first part's start 200 us after the present's take, its \
                 parts' GPU time summed 700 us, its last part's end not known, rt's completed \
                 handler of it entered 2500 us after the present's take, its completion",
                "its last part's GPU end unknown, its handler's entry 202500,",
            ],
        );
        has(
            &lines[2],
            &[
                "on the GPU from 200 us after to 900 us after the present's take (700 us) as its \
                 CB_COMPLETE says, which, where its walk cut it into parts, ends its parts' GPU \
                 time summed after its first part's start, its completion posted",
                "its last part's GPU end unknown, its handler's entry unknown,",
            ],
        );
    }
}
