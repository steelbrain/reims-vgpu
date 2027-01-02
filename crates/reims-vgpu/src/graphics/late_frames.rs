//! The late frames of each display's window, and where each lost its time, for the report of a
//! person whose picture stutters (`reims-ctl report`). A diagnostic: which lines the host writes is
//! free under the contract, and nothing the guest sees changes.
//!
//! **A frame** is a draw of the window's that shows a present of the guest's (`PRESENT_SURFACE`) it
//! has not shown before. A redraw of the same present (the cursor's moves, a resize) is none, nor
//! is a draw of the scanout, nor a present that changes the display's colour alone.
//!
//! **Its times** ([`Points`]), all on rt's host clock (`metal2vulkan_runtime::host_time`), which
//! rt places the GPU's times on, cut it into eight stages ([`Stage`]), each ending where the next
//! begins, a time that comes before the one it follows moved up to it:
//! - its present came from the guest;
//! - the display showed it, the guest's command buffers that write its surface having finished, or
//!   gone to the GPU's queue where the window draws behind them (`present`'s module doc, "Drawn
//!   behind its writers");
//! - the window's draw began, the first try of it where the window system gave no image in time;
//! - the image it draws into was there;
//! - its draw was submitted: through Vulkan's swapchain, `vkQueuePresentKHR` was called, which waits
//!   until rt has scheduled the draw and for the lock of rt's submissions, or the GPU started it,
//!   whichever came first; through Direct3D and on the window's plane, it was committed;
//! - the GPU started it, and finished it (rt's timestamps of its command buffer);
//! - it was shown. Where the window waits for its presents to show (`VK_KHR_present_wait`, in FIFO),
//!   that is the driver's answer; elsewhere, and where the draw found the present shown and waited
//!   for nothing, it is the time the present was made, or the GPU's end where that is later, as no
//!   frame shows before it. Two frames are only compared by times of one kind.
//!
//! **A late frame** is one shown more than 1.5 refreshes after the frame before it, a refresh being
//! the longer of the guest's display's and the window's screen's ([`Record::frame`]). Only while the
//! guest draws steadily: its last [`PACES`] frames say how often it draws, the third shortest time
//! between two presents of theirs its pace. A guest that draws at every second or third refresh, as
//! a film of 24 or 30 frames a second, has the limit at 1.5 refreshes past its pace, and one slower
//! than [`SLOWEST`] refreshes is not judged. A guest that presented nothing for [`PAUSE`] paused: the
//! frame after it is counted as a pause, not as late, and the pace is learned again. One that
//! presented nothing for longer than [`SLOWEST`] refreshes, but not so long, was late only where it
//! goes on drawing after it, which the next frame says: where that comes as slowly, the guest had
//! nothing to draw. The first frame after the window was hidden, which draws nothing meanwhile, is
//! not judged ([`LateFrames::hidden`]).
//!
//! **Where its time went**: a frame's time after the one before it is the time between their
//! presents, and what each of the seven later stages took more than in the frame before. The stage
//! that grew most is the one named. Where the window passed over presents of the guest's, a frame is
//! timed from the first of them, so that a window that falls behind is not taken for a guest that
//! does.
//!
//! **What ran meanwhile** (`reims_vgpu_vulkan::rt_platform::overlap`): the makes of rt's memory
//! blocks, of textures, and of pipelines with the dispatches' waits for them, that ran between the present
//! before the late frame's and its show. Looked up for a late frame alone. Not covered: a draw's
//! wait for a render pipeline another thread is still finishing, which rt tells only in all
//! (`rt-first-use-unfinished-waits` on the counts line, and compute's with it).
//!
//! **Presents within one refresh.** Where the present mode shows the newest frame alone (MAILBOX,
//! FIFO_LATEST_READY), a frame presented before the screen took the one before it replaces it, and
//! no driver says so. The frames presented less than [`CLOSE`] of a screen's refresh after the one
//! before are counted apart: the closer the two, the likelier that the first was never seen, and
//! the sum of that likelihood is about how many were lost. Under Wayland the compositor says it of
//! each picture where it lists `wp_presentation`, in any present mode, and a line of its own has
//! that in the estimate's place ([`pictures`]).
//!
//! **What it writes** ([`write()`]): at a host's ask for the counts, before the pacing line, a line
//! for each display that showed frames, the pictures' line where there is one, and the late frames since the ask before, [`PER_LINE`] to a
//! line, each by how long before the line it was shown, how long after the frame before, the stage
//! and what it took more, and what ran meanwhile. Its first line says how regular they come: the
//! late frames less than [`HITCH`] apart are one hitch, and where most hitches come after much the
//! same time, that time. The counts line has the late frames by stage ([`Stage::code`]), so that the
//! log of a VM that has ended has them, and the frames judged ([`FRAMES_CODE`]), in steps of
//! [`COUNTED_BY`].
//!
//! **What every log has** ([`look()`]): once a minute, at the look of the counts' thread, and as
//! the host is about to end, a line for each display that showed frames [`LONG`] or more later than
//! its guest's pace since the look before, with what the ask's lines say of each: the [`PER_LINE`]
//! worst of them, and how many there were. Before them it has how many frames the display showed,
//! and all the late ones among them by how late: by one refresh past the pace, by two and by more,
//! to the nearest, one at the least, each split into the guest's stage and the others ([`Minute`]).
//! A display with none so long has the line for those counts alone where the late frames are
//! [`SMALL_LEAST`] or more and one in [`SMALL_SHARE`] or more of those shown, which a person may
//! see as an uneven picture: a few are in nearly every minute a guest draws in, and bring no line.
//! So has one that showed [`DRAWN_LEAST`] frames or more with a gap each, whatever was late: a guest
//! that draws at an even 30 frames a second has nothing late, and a person may call it slow. Every
//! such line has the frames' middle gap ([`gaps`]), which tells an even 30 a second from half a
//! minute at 60, and leaves the late frames out where there were none.
//! It has the rates of the guest's display and of the window's screen too. The counts line has all the
//! late frames. So a log tells a guest that draws unevenly from a picture that stood, and when each did.
//! Where the host's CPU was throttled for heat meanwhile and the OS says so
//! (`reims_vgpu_vulkan::os::throttled_for_heat_ms`), the line says for how long; that alone brings
//! no line. On Linux it also says how long the guest's CPUs waited for one of the host's, all of
//! them together (`reims_vgpu_vulkan::os::vcpus_waited_ms`), as other programs of the host may hold
//! the guest up, and how fast the host's CPUs under them ran at the frames the guest handed over
//! late, beside those in time ([`clock`]): lower at the late ones is the host's clock, alike is a
//! guest whose work is too long. Neither brings a line alone. A frame a second of a window that is
//! not visible brings no line, though a line written for others counts it.
//!
//! **What it keeps** is bounded: the last [`KEPT`] late frames of a display, and the counts. A
//! window that is not visible may show a frame a second for as long as the guest draws: a run of
//! frames late by the same stage, [`HELD`] or more apart, is one of them. The gaps are counts in a
//! table of a fixed size.
//!
//! **Its cost**: no thread, no wait and no line while the guest draws. A frame reads the clock five
//! times and its command buffer's status and GPU times, and takes two uncontended locks, four where
//! the compositor tells of pictures. Its gap adds to one number of a table, and allocates nothing.
//! On the window's render thread, after the frame is presented.

mod clock;
mod gaps;
mod pictures;

use std::collections::VecDeque;
use std::fmt::Write as _;
use std::sync::{Arc, Weak};

use metal2vulkan_runtime as rt;
use reims_vgpu_vulkan::answer::count_measure_by;
use reims_vgpu_vulkan::core::num::{ToU64 as _, ToUsize as _};
use reims_vgpu_vulkan::core::sync::Mutex;
use reims_vgpu_vulkan::rt_platform::overlap::{self, Met};
use reims_vgpu_window::Screened;

use self::clock::HandOvers;
use self::gaps::Gaps;
use self::pictures::Pictures;

/// The code of the frames judged, late or not (the module doc). No degradation.
pub(crate) const FRAMES_CODE: &str = "late-frame-of";

/// How many frames [`FRAMES_CODE`] counts at a time: the counts are kept behind a lock.
const COUNTED_BY: u64 = 256;

/// The late frames kept.
const KEPT: usize = 512;

/// The late frames on a line.
const PER_LINE: usize = 8;

/// The frames whose presents give the guest's pace.
const PACES: usize = 16;

/// The fewest frames since a pause, or since the first, that give a pace.
const PACES_LEAST: usize = 8;

/// The slowest pace judged, in refreshes, in tenths.
const SLOWEST: u64 = 45;

/// How long a guest presents nothing before it paused: 250 ms.
const PAUSE: u64 = 250_000_000;

/// How far apart the frames of a window held up are, whose run is kept as one: 250 ms.
const HELD: u64 = 250_000_000;

/// Late frames closer than this are one hitch: 100 ms.
const HITCH: u64 = 100_000_000;

/// How much later than the guest's pace a frame is for the line each log has ([`look()`]): 50 ms,
/// three refreshes at 60 Hz, which a person sees as a stop.
const LONG: u64 = 50_000_000;

/// The fewest late frames of a look that have its line where none was [`LONG`] late, and the least
/// share of the frames shown they are, one in so many: 10, and 2 %. A choice, not a measured limit
/// of what a person sees.
const SMALL_LEAST: u64 = 10;
const SMALL_SHARE: u64 = 50;

/// The fewest gaps of a look that bring its line with nothing late: 300, five a second in a minute. A
/// choice: a caret that blinks, a clock and a window that is not visible give fewer.
const DRAWN_LEAST: u64 = 300;

/// How close two presents are for the second to be counted as within a refresh of the first, in
/// tenths of the screen's refresh: a guest that draws at every refresh presents a little more or
/// less than one apart.
const CLOSE: u64 = 9;

/// A stage of a frame (the module doc), in their order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Stage {
    /// The guest presented later.
    Guest,
    /// The guest's command buffers that write the surface finished later.
    Writers,
    /// The window's draw began later.
    Start,
    /// The window system gave an image later.
    Image,
    /// The draw's encode, commit and submission took longer.
    Submit,
    /// The GPU started the draw later.
    Queue,
    /// The GPU took longer for the draw.
    Gpu,
    /// The frame drawn was shown later.
    Screen,
}

/// The stages, in their order.
const STAGES: [Stage; 8] = [
    Stage::Guest,
    Stage::Writers,
    Stage::Start,
    Stage::Image,
    Stage::Submit,
    Stage::Queue,
    Stage::Gpu,
    Stage::Screen,
];

impl Stage {
    /// Its name on the lines.
    fn name(self) -> &'static str {
        match self {
            Stage::Guest => "guest",
            Stage::Writers => "guest's GPU work",
            Stage::Start => "draw's start",
            Stage::Image => "window's image",
            Stage::Submit => "submission",
            Stage::Queue => "GPU's queue",
            Stage::Gpu => "draw on the GPU",
            Stage::Screen => "screen",
        }
    }

    /// The code its late frames are counted by. No degradation.
    pub(crate) const fn code(self) -> &'static str {
        match self {
            Stage::Guest => "late-frame-guest",
            Stage::Writers => "late-frame-writers",
            Stage::Start => "late-frame-start",
            Stage::Image => "late-frame-image",
            Stage::Submit => "late-frame-submit",
            Stage::Queue => "late-frame-queue",
            Stage::Gpu => "late-frame-gpu",
            Stage::Screen => "late-frame-screen",
        }
    }
}

/// When a present of the guest's came and when the display showed it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Came {
    pub(crate) taken: u64,
    pub(crate) shown: u64,
}

/// A frame's times (the module doc), in nanoseconds of rt's host clock.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Points {
    /// The first present since the frame before, which the window passed over where it is not
    /// [`Points::last`].
    pub(crate) first: Came,
    /// The present it shows.
    pub(crate) last: Came,
    pub(crate) began: u64,
    pub(crate) ready: u64,
    pub(crate) submitted: u64,
    /// The GPU's start and end of the draw; `None` where rt has none, or nothing was drawn.
    pub(crate) gpu: Option<(u64, u64)>,
    /// When its present was made.
    pub(crate) made: u64,
    /// When the driver saw it shown, where that is known.
    pub(crate) told: Option<u64>,
    /// The compositor showed the guest's surface itself, on the window's plane.
    pub(crate) plane: bool,
}

impl Points {
    /// The ends of its stages from `present` on, shown at [`Points::told`] where `told`, else when
    /// its present was made: each no earlier than the one before.
    fn ends(&self, present: Came, told: bool) -> [u64; STAGES.len()] {
        let (gpu_start, gpu_end) = self.gpu.unwrap_or((u64::MAX, 0));
        let submitted = self.submitted.min(gpu_start);
        let started = if self.gpu.is_some() { gpu_start } else { 0 };
        let shown = self.told.filter(|_| told).unwrap_or(self.made);
        let mut at = 0;
        [
            present.taken,
            present.shown,
            self.began,
            self.ready,
            submitted,
            started,
            gpu_end,
            shown,
        ]
        .map(|end| {
            at = at.max(end);
            at
        })
    }
}

/// How a window's frames reach the screen, for the summary.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Route {
    /// The window system, where the window crate names it.
    pub(crate) system: Option<&'static str>,
    /// The present mode, or what stands in its place.
    pub(crate) mode: &'static str,
    /// The present mode shows the newest frame alone.
    pub(crate) newest: bool,
    /// Whether the window is composited on the GPU it is drawn on; `None` where that is not known.
    pub(crate) here: Option<bool>,
    /// A refresh of the guest's display, in nanoseconds.
    pub(crate) guest: u64,
    /// A refresh of the window's screen, in nanoseconds; 0 where it is not known.
    pub(crate) screen: u64,
}

impl Route {
    /// The two rates, as the lines have them.
    fn rates(&self) -> String {
        format!(
            "the guest's display at {}, the screen at {}",
            hertz(self.guest),
            hertz(self.screen)
        )
    }
}

/// A late frame.
#[derive(Clone, Debug, PartialEq)]
struct Late {
    /// When it was shown.
    at: u64,
    /// How long after the frame before.
    gap: u64,
    /// How much longer that is than the guest's pace.
    over: u64,
    /// The stage that grew most, and by how much.
    stage: Stage,
    more: u64,
    /// The frames after it that were held up the same way ([`HELD`]).
    held: u64,
    /// What ran meanwhile.
    met: Met,
}

/// A display's frames since the look before (the module doc).
#[derive(Default)]
struct Minute {
    /// The frames shown.
    shown: u64,
    /// The gaps between them, and the middle one, in nanoseconds ([`gaps`]).
    gaps: u64,
    gap: Option<u64>,
    /// The late ones, by how many refreshes ([`Minute::class`]): the guest's stage's, then the
    /// others'.
    late: [[u64; 2]; 3],
    /// Those of them in a run held up the same way ([`HELD`]), but its first.
    held: u64,
    /// How many milliseconds the host's CPU was throttled for heat, 0 where nothing says so.
    throttled: u64,
    /// How many milliseconds the guest's CPUs waited for one of the host's, all together, where the
    /// OS says so.
    waited: Option<u64>,
    /// The clock of the host's CPUs that run the guest's, in percent of their highest, in the
    /// middle at the frames the guest handed over late and at those in time ([`clock`]).
    clock: Option<(u32, u32)>,
}

impl Minute {
    /// Where a frame `over` later than the guest's pace is counted, of a refresh of `refresh`: 0
    /// for late by one refresh, 1 by two, 2 by more, to the nearest.
    fn class(over: u64, refresh: u64) -> usize {
        let by = (over + refresh / 2) / refresh.max(1);
        by.clamp(1, 3).to_usize() - 1
    }

    /// Whether there is a line with no frame [`LONG`] late.
    fn has_line(&self) -> bool {
        self.uneven() || self.gaps >= DRAWN_LEAST
    }

    /// Whether the late frames bring one.
    fn uneven(&self) -> bool {
        let late = (self.late.iter().flatten().sum::<u64>()).saturating_sub(self.held);
        late >= SMALL_LEAST && late * SMALL_SHARE >= self.shown
    }

    /// The late frames' words on the line, after the others'; none where there was none.
    fn words(&self) -> String {
        if self.late.iter().flatten().all(|&late| late == 0) {
            return String::new();
        }
        let [one, two, more] =
            (self.late).map(|[guest, other]| format!("guest {guest}, other {other}"));
        format!(", late by one refresh: {one}; by two: {two}; by more: {more}")
    }
}

/// A display's frames.
#[derive(Default)]
struct Record {
    route: Route,
    /// The frame before.
    before: Option<Points>,
    /// The times between the last frames' presents, and how many since a pause.
    paces: [u64; PACES],
    paced: usize,
    /// The frames judged, and those of them not yet on the counts line.
    frames: u64,
    uncounted: u64,
    /// The late frames, by stage.
    late: [u64; STAGES.len()],
    /// How long after the frame before a frame may be shown and not be late; 0 while the guest has
    /// no pace that is judged.
    in_time_for: u64,
    /// The guest's pauses, and the longest.
    pauses: u64,
    longest_pause: u64,
    /// The frames compared by the driver's answer.
    told: u64,
    /// The frames shown on the window's plane.
    plane: u64,
    /// The frames within a refresh of the one before, and the sum of what each pair's distance
    /// leaves of a refresh, in thousandths: the frames likely lost.
    close: u64,
    lost: u64,
    /// The frame before, late by the guest, where the next one says whether the guest draws on.
    doubted: Option<Late>,
    /// The last late frames, and how many there were before them.
    kept: VecDeque<Late>,
    dropped: u64,
    /// The late frames the lines had.
    written: u64,
    /// The late frames a look had seen, and how many [`LONG`] ones it did not see before they were
    /// dropped.
    looked: u64,
    long_dropped: u64,
    /// The frames since the look before, and the gaps between them.
    minute: Minute,
    gaps: Gaps,
    /// When the window drew again after it was hidden, where no frame made since was judged.
    hidden: Option<u64>,
    /// What the compositor says of the pictures.
    pictures: Pictures,
}

impl Record {
    /// A refresh, as the frames are judged by it.
    fn refresh(&self) -> u64 {
        self.route.guest.max(self.route.screen)
    }

    /// The guest's pace, where its last frames give one.
    fn pace(&self) -> Option<u64> {
        let paces = self.paces.get(..self.paced.min(PACES))?;
        if paces.len() < PACES_LEAST {
            return None;
        }
        let mut least = [u64::MAX; 3];
        for &pace in paces {
            if pace < least[0] {
                least = [pace, least[0], least[1]];
            } else if pace < least[1] {
                least = [least[0], pace, least[1]];
            } else if pace < least[2] {
                least[2] = pace;
            }
        }
        Some(least[2])
    }

    /// The window showed a new frame of the guest's, `points`; `met` says what ran in a span of
    /// rt's host clock, asked for a late frame alone. The stage of the late frame counted now.
    fn frame(&mut self, points: Points, met: impl FnOnce(u64, u64) -> Met) -> Option<Stage> {
        self.frames += 1;
        self.minute.shown += 1;
        self.uncounted += 1;
        self.plane += u64::from(points.plane);
        if points.plane {
            self.pictures.elsewhere();
        }
        if self.uncounted == COUNTED_BY {
            count_measure_by(FRAMES_CODE, COUNTED_BY);
            self.uncounted = 0;
        }
        // A frame made before the window drew again can still be told of after it.
        let hidden = (self.hidden.take_if(|at| *at <= points.made)).is_some();
        let before = self.before.replace(points)?;
        let between = points.first.taken.saturating_sub(before.last.taken);
        let apart = points.made.saturating_sub(before.made);
        if between < PAUSE {
            self.gaps.add(apart);
        }
        let refresh = self.refresh();
        if refresh == 0 {
            return None;
        }
        let screen = if self.route.screen == 0 {
            refresh
        } else {
            self.route.screen
        };
        if apart < screen / 10 * CLOSE {
            self.close += 1;
            self.lost += 1000 - (apart * 1000 / screen).min(1000);
        }
        if between >= PAUSE {
            self.doubted = None;
            self.pauses += 1;
            self.longest_pause = self.longest_pause.max(between);
            (self.paced, self.in_time_for) = (0, 0);
            return None;
        }
        let slow = |ns: u64| ns * 10 > refresh * SLOWEST;
        let mut counted = None;
        if let Some(late) = self.doubted.take() {
            if slow(between) {
                self.paced = 0;
            } else {
                counted = Some(self.count(late));
            }
        }
        let pace = self.pace();
        if let Some(slot) = self.paces.get_mut(self.paced % PACES) {
            *slot = between;
        }
        // Past the ring's length the count goes on in it, so it never wraps to a pause's.
        self.paced = if self.paced + 1 == 2 * PACES {
            PACES
        } else {
            self.paced + 1
        };
        let told = points.told.is_some() && before.told.is_some();
        self.told += u64::from(told);
        let one = refresh + refresh / 2;
        let pace = pace.filter(|&pace| !slow(pace));
        let limit = pace.map_or(0, |pace| if pace < one { one } else { pace + one });
        self.in_time_for = limit;
        if hidden {
            return counted;
        }
        let Some(pace) = pace else {
            return counted;
        };
        let ends = points.ends(points.first, told);
        let was = before.ends(before.last, told);
        let gap = ends[STAGES.len() - 1].saturating_sub(was[STAGES.len() - 1]);
        if gap <= limit {
            return counted;
        }
        // What each stage took more than in the frame before: the first against the pace.
        let took = |ends: &[u64; STAGES.len()], stage: usize| match stage {
            0 => 0,
            _ => ends[stage].saturating_sub(ends[stage - 1]),
        };
        let (mut most, mut more) = (Stage::Guest, between.saturating_sub(pace));
        for (i, &stage) in STAGES.iter().enumerate().skip(1) {
            let grew = took(&ends, i).saturating_sub(took(&was, i));
            if grew > more {
                (most, more) = (stage, grew);
            }
        }
        let shown = ends[STAGES.len() - 1];
        let late = Late {
            at: shown,
            gap,
            over: gap.saturating_sub(pace),
            stage: most,
            more,
            held: 0,
            met: met(was[0], shown),
        };
        if most == Stage::Guest && slow(between) {
            self.doubted = Some(late);
            return counted;
        }
        Some(self.count(late))
    }

    /// The compositor said `said` of the window's frames.
    fn screened(&mut self, said: &[Screened]) {
        let refresh = self.refresh();
        let pace = self.pace().filter(|pace| pace * 10 <= refresh * SLOWEST);
        for &said in said {
            self.pictures.said(said, pace, self.route.screen);
        }
    }

    /// Counts and keeps `late`; its stage.
    fn count(&mut self, late: Late) -> Stage {
        let stage = late.stage;
        count_measure_by(stage.code(), 1);
        if let Some(of) = STAGES.iter().position(|&s| s == stage) {
            self.late[of] += 1;
        }
        let class = Minute::class(late.over, self.refresh());
        self.minute.late[class][usize::from(stage != Stage::Guest)] += 1;
        let held_before = self.kept.back_mut().filter(|before| {
            late.gap >= HELD
                && before.gap >= HELD
                && before.stage == stage
                && before.at + late.gap >= late.at
        });
        if let Some(before) = held_before {
            (before.at, before.held) = (late.at, before.held + 1);
            self.minute.held += 1;
            before.gap = before.gap.max(late.gap);
            return stage;
        }
        if self.kept.len() == KEPT {
            let unseen = self.dropped >= self.looked;
            let first = self.kept.pop_front();
            self.long_dropped += u64::from(unseen && first.is_some_and(|late| late.is_long()));
            self.dropped += 1;
        }
        self.kept.push_back(late);
        stage
    }

    /// The line of a look at `now`, for display `display` (the module doc): the late frames since
    /// the look before by how late, and those [`LONG`] or more late; `None` where there was none so
    /// late, of the others none or few (fewer than [`SMALL_LEAST`], or than one in [`SMALL_SHARE`]
    /// of the frames shown), and fewer than [`DRAWN_LEAST`] gaps.
    fn minute_line(&mut self, display: usize, now: u64) -> Option<String> {
        let skip = self.looked.saturating_sub(self.dropped).to_usize();
        self.looked = self.dropped + self.kept.len().to_u64();
        let dropped = std::mem::take(&mut self.long_dropped);
        let mut minute = std::mem::take(&mut self.minute);
        (minute.gaps, minute.gap) = self.gaps.take();
        let mut long: Vec<&Late> = (self.kept.iter().skip(skip))
            .filter(|late| late.is_long())
            .collect();
        let count = dropped + long.len().to_u64();
        long.sort_by_key(|late| std::cmp::Reverse(late.over));
        long.truncate(PER_LINE);
        long.sort_by_key(|late| late.at);
        if long.is_empty() && !minute.has_line() {
            return None;
        }
        let mut out = format!(
            "reims-vgpu: display {display} showed {} frames in the last minute{}, {}{}{}{}{}",
            minute.shown,
            minute.gap.map_or_else(String::new, |gap| format!(
                ", {} ms apart in the middle",
                ms(gap)
            )),
            self.route.rates(),
            match minute.throttled {
                0 => String::new(),
                ms => format!(", with the CPU throttled for heat for {ms} ms"),
            },
            minute.waited.map_or_else(String::new, |ms| format!(
                ", the guest's CPUs waited {ms} ms in all for one of the host's"
            )),
            minute
                .clock
                .map_or_else(String::new, |(late, in_time)| format!(
                    ", the host's CPUs under them at {late}% of their top clock at the guest's \
                     late frames and at {in_time}% at those in time"
                )),
            minute.words()
        );
        if long.is_empty() {
            out.push('\n');
            return Some(out);
        }
        let of = match count.saturating_sub(long.len().to_u64()) {
            0 => String::new(),
            left => format!(", {left} of them left out here"),
        };
        let words: Vec<String> = long.iter().map(|late| late.words(now)).collect();
        let _ = writeln!(
            out,
            "; {count} of them {} ms or more late{of}, by the seconds before this line: {}",
            LONG / 1_000_000,
            words.join("; ")
        );
        Some(out)
    }

    /// The lines at an ask at `now`, for display `display` (the module doc); none where it showed
    /// no frame.
    fn lines(&mut self, display: usize, now: u64) -> Vec<String> {
        if self.frames == 0 {
            return Vec::new();
        }
        let mut lines = vec![self.summary(display)];
        lines.extend(self.pictures.line(display));
        let had = self.dropped + self.kept.len().to_u64();
        let new = had.saturating_sub(self.written).to_usize();
        self.written = had;
        let skip = self.kept.len().saturating_sub(new);
        let late: Vec<String> = (self.kept.iter().skip(skip))
            .map(|late| late.words(now))
            .collect();
        for (i, some) in late.chunks(PER_LINE).enumerate() {
            let first = i * PER_LINE + 1;
            lines.push(format!(
                "reims-vgpu: late frames of display {display}, {first} to {} of {} since the last \
                 ask, by the seconds before this line: {}\n",
                first + some.len() - 1,
                late.len(),
                some.join("; ")
            ));
        }
        lines
    }

    /// The summary's line.
    fn summary(&self, display: usize) -> String {
        let late: u64 = self.late.iter().sum();
        let mut out = format!(
            "reims-vgpu: late frames of display {display}: {late} of {} frames",
            self.frames
        );
        let mut by: Vec<(u64, Stage)> = (self.late.iter().copied().zip(STAGES))
            .filter(|&(n, _)| n > 0)
            .collect();
        by.sort_by_key(|&(n, _)| std::cmp::Reverse(n));
        for (i, (n, stage)) in by.iter().enumerate() {
            let split = if i == 0 {
                ", by where the time went: "
            } else {
                ", "
            };
            let _ = write!(out, "{split}{} {n}", stage.name());
        }
        if let Some(rhythm) = rhythm(self.kept.iter().map(|late| late.at)) {
            let _ = write!(out, "; {rhythm}");
        }
        if self.pauses > 0 {
            let _ = write!(
                out,
                "; the guest presented nothing for {} ms or more {} times, the longest {} ms",
                PAUSE / 1_000_000,
                self.pauses,
                ms(self.longest_pause)
            );
        }
        let route = &self.route;
        let _ = write!(
            out,
            "; {}, {} through {}",
            route.rates(),
            route.mode,
            route.system.unwrap_or("a window system not known")
        );
        out.push_str(match route.here {
            Some(true) => ", composited on the GPU that draws it",
            Some(false) => ", composited on another GPU",
            None => "",
        });
        if self.plane > 0 {
            let _ = write!(out, ", {} of them on the window's plane", self.plane);
        }
        let _ = write!(
            out,
            "; shown as the driver told for {} of them, else as the present was made",
            self.told
        );
        if self.pictures.tells == Some(false) {
            out.push_str("; the compositor tells of no picture: it lists no wp_presentation");
        }
        if route.newest && self.pictures.tells != Some(true) {
            let _ = write!(
                out,
                "; two within a refresh: {} of {}, of which the screen may show the second alone: \
                 about {} never seen",
                self.close,
                self.frames,
                self.lost / 1000
            );
        }
        out.push('\n');
        out
    }
}

impl Late {
    /// Whether it is one of a look's ([`Record::minute_line`]): [`LONG`] or more late, and not a run
    /// of frames the window system held up, as it holds those of a window that is not visible.
    fn is_long(&self) -> bool {
        let of_the_window = matches!(self.stage, Stage::Image | Stage::Submit | Stage::Screen);
        self.over >= LONG && !(self.held > 0 && of_the_window)
    }

    /// The late frame's words on a line written at `now`.
    fn words(&self, now: u64) -> String {
        let mut out = format!(
            "{:.3}: {} ms, {} +{}",
            seconds(now.saturating_sub(self.at)),
            ms(self.gap),
            self.stage.name(),
            ms(self.more)
        );
        if self.held > 0 {
            let _ = write!(out, ", then {} more held up so", self.held);
        }
        let met = &self.met;
        if met.blocks > 0 {
            let _ = write!(
                out,
                ", over {} block makes, the longest {} ms of {} MiB on {}",
                met.blocks,
                ms(met.block_ns),
                met.block_bytes >> 20,
                met.block_thread
            );
        }
        if met.textures > 0 {
            let _ = write!(
                out,
                ", over {} texture makes of {} KiB, the longest {} ms",
                met.textures,
                met.texture_bytes >> 10,
                ms(met.texture_ns)
            );
        }
        if met.pipelines > 0 {
            let _ = write!(
                out,
                ", over {} pipeline makes, the longest {} ms",
                met.pipelines,
                ms(met.pipeline_ns)
            );
        }
        if met.waits > 0 {
            let _ = write!(
                out,
                ", {} waits for one, the longest {} ms",
                met.waits,
                ms(met.wait_ns)
            );
        }
        out
    }
}

/// How regular the late frames shown at `at` come, in their order: how many hitches they are
/// ([`HITCH`]), and where at least five of them, and half or more, come within a tenth of one
/// time after the hitch before, that time and how many do.
fn rhythm(at: impl Iterator<Item = u64>) -> Option<String> {
    let mut starts: Vec<u64> = Vec::new();
    let mut last = None;
    for at in at {
        if last.is_none_or(|last: u64| at.saturating_sub(last) >= HITCH) {
            starts.push(at);
        }
        last = Some(at);
    }
    if starts.is_empty() {
        return None;
    }
    let mut out = format!("the last of them in {} hitches", starts.len());
    let mut apart: Vec<u64> = (starts.iter().zip(starts.iter().skip(1)))
        .map(|(a, b)| b.saturating_sub(*a))
        .collect();
    apart.sort_unstable();
    // The time most of them keep to: the start of the most crowded span a fifth of it wide.
    let mut best: &[u64] = &[];
    for (i, &from) in apart.iter().enumerate() {
        let to = apart.partition_point(|&a| a <= from + from / 5);
        if let Some(span) = apart.get(i..to)
            && span.len() > best.len()
        {
            best = span;
        }
    }
    if best.len() >= 5
        && best.len() * 2 >= apart.len()
        && let Some(&middle) = best.get(best.len() / 2)
    {
        let _ = write!(
            out,
            ", {} of {} about {:.2} s after the one before",
            best.len(),
            apart.len(),
            seconds(middle)
        );
    }
    Some(out)
}

/// `ns` in milliseconds, to a tenth.
fn ms(ns: u64) -> String {
    let tenths = ns.saturating_add(50_000) / 100_000;
    format!("{}.{}", tenths / 10, tenths % 10)
}

/// `ns` in seconds.
#[expect(clippy::as_conversions, reason = "a span in seconds, for a line")]
fn seconds(ns: u64) -> f64 {
    ns as f64 / 1e9
}

/// The rate of a refresh of `ns`.
fn hertz(ns: u64) -> String {
    match ns {
        0 => "a rate not known".to_owned(),
        ns => format!("{:.2} Hz", 1.0 / seconds(ns)),
    }
}

/// The late frames of one display's window, which its presenter tells of its frames.
pub(crate) struct LateFrames {
    display: usize,
    record: Mutex<Record>,
    hand_overs: HandOvers,
}

/// Every display's, while it lives, for [`write()`].
static DISPLAYS: Mutex<Vec<Weak<LateFrames>>> = Mutex::new(Vec::new());

impl LateFrames {
    /// Those of display `display`, with no frame yet, which [`write()`] writes from then on.
    pub(crate) fn new(display: usize) -> Arc<LateFrames> {
        let frames = Arc::new(LateFrames {
            display,
            record: Mutex::default(),
            hand_overs: HandOvers::default(),
        });
        let mut displays = DISPLAYS.lock();
        displays.retain(|d| d.strong_count() > 0);
        displays.push(Arc::downgrade(&frames));
        frames
    }

    /// The window's frames go to the screen by `route` from now on.
    pub(crate) fn route(&self, route: Route) {
        self.record.lock().route = route;
    }

    /// The window presents the guest's present `picture` first now, `waited` nanoseconds after it
    /// came, the compositor asked when it shows.
    pub(crate) fn asked(&self, picture: u64, waited: u64) {
        self.record.lock().pictures.presented(picture, waited);
    }

    /// The compositor tells of the window's presents or not, and said `said` of them.
    pub(crate) fn screened(&self, tells: Option<bool>, said: &[Screened]) {
        let mut record = self.record.lock();
        record.pictures.tells = tells;
        record.screened(said);
    }

    /// The window draws again after it was hidden, and drew nothing meanwhile.
    pub(crate) fn hidden(&self) {
        self.record.lock().hidden = Some(rt::host_time());
    }

    /// The window showed a new frame of the guest's (the module doc).
    pub(crate) fn frame(&self, points: Points) {
        let mut record = self.record.lock();
        let _ = record.frame(points, overlap::met);
        self.hand_overs.pace(record.in_time_for);
    }

    /// The guest handed a frame over, a present that shows a surface ([`clock`]).
    pub(crate) fn came(&self) {
        (self.hand_overs).came(rt::host_time(), |take| {
            reims_vgpu_vulkan::os::each_vcpu_clock(take);
        });
    }
}

/// Every display's that lives.
fn displays() -> Vec<Arc<LateFrames>> {
    (DISPLAYS.lock().iter()).filter_map(Weak::upgrade).collect()
}

/// Writes the line of each display's late frames since the look before (the module doc), at the
/// look of the counts' thread, once a minute, and as the host is about to end.
pub(crate) fn look() {
    let throttled = reims_vgpu_vulkan::os::throttled_for_heat_ms();
    let waited = reims_vgpu_vulkan::os::vcpus_waited_ms();
    reims_vgpu_vulkan::os::open_vcpu_clocks();
    for display in displays() {
        let clock = display.hand_overs.middles();
        let mut record = display.record.lock();
        record.minute.clock = clock;
        (record.minute.throttled, record.minute.waited) = (throttled, waited);
        let line = record.minute_line(display.display, rt::host_time());
        drop(record);
        if let Some(line) = line {
            reims_vgpu_vulkan::core::logging::write_stderr(&line);
        }
    }
}

/// Writes every display's lines on stderr (the module doc): what a host's ask for the counts does
/// (`GraphicsDevice::write_counts`).
pub(crate) fn write() {
    for display in displays() {
        let lines = (display.record.lock()).lines(display.display, rt::host_time());
        for line in lines {
            reims_vgpu_vulkan::core::logging::write_stderr(&line);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A refresh at 60 Hz.
    const HZ60: u64 = 16_666_667;

    const MS: u64 = 1_000_000;

    /// Nothing ran.
    fn none(_: u64, _: u64) -> Met {
        Met::default()
    }

    fn record(guest: u64, screen: u64) -> Record {
        Record {
            route: Route {
                system: Some("Wayland"),
                mode: "FIFO",
                newest: false,
                here: Some(true),
                guest,
                screen,
            },
            ..Record::default()
        }
    }

    /// A frame whose present came at `came`, each stage after it as long as `stages` says, from the
    /// writers' on, in milliseconds; the driver told of its showing.
    fn frame(came: u64, stages: [u64; 7]) -> Points {
        let mut at = came;
        let ends = stages.map(|ms| {
            at += ms * MS;
            at
        });
        let came = Came {
            taken: came,
            shown: ends[0],
        };
        Points {
            first: came,
            last: came,
            began: ends[1],
            ready: ends[2],
            submitted: ends[3],
            gpu: Some((ends[4], ends[5])),
            made: ends[3] + MS / 2,
            told: Some(ends[6]),
            plane: false,
        }
    }

    /// A frame of a healthy window.
    const USUAL: [u64; 7] = [2, 0, 1, 1, 1, 2, 9];

    /// `count` steady frames at `apart`, from `at` on: when the next is due.
    fn steady(record: &mut Record, at: u64, apart: u64, count: u64) -> u64 {
        for i in 0..count {
            assert_eq!(record.frame(frame(at + i * apart, USUAL), none), None);
        }
        at + count * apart
    }

    /// Ten minutes at a steady 60 Hz have no late frame, and at an ask their one line says so
    #[test]
    fn a_steady_run_at_60_hz_has_no_late_frame() {
        let mut record = record(HZ60, HZ60);
        let now = steady(&mut record, HZ60, HZ60, 36_000);
        let lines = record.lines(0, now);
        assert_eq!(
            lines,
            [
                "reims-vgpu: late frames of display 0: 0 of 36000 frames; the guest's display at \
                 60.00 Hz, the screen at 60.00 Hz, FIFO through Wayland, composited on the GPU that \
                 draws it; shown as the driver told for 35999 of them, else as the present was \
                 made\n"
            ]
        );
    }

    /// A frame each stage of which in turn takes 25 ms more is late by that stage, and by that much
    #[test]
    fn a_late_frame_names_the_stage_that_took_the_time() {
        for (i, &stage) in STAGES.iter().enumerate() {
            let mut record = record(HZ60, HZ60);
            let at = steady(&mut record, HZ60, HZ60, 30);
            let mut slow = USUAL;
            let mut came = at;
            match i.checked_sub(1) {
                Some(later) => slow[later] += 25,
                None => came += 25 * MS,
            }
            assert_eq!(record.frame(frame(came, slow), none), Some(stage));
            assert_eq!(record.late[i], 1);
            let late = record.kept.back().expect("kept");
            assert_eq!(
                (late.gap, late.more),
                (HZ60 + 25 * MS, 25 * MS),
                "{stage:?}"
            );
            // The frame after it, on time again, is not late.
            assert_eq!(record.frame(frame(at + HZ60 * 2, USUAL), none), None);
        }
    }

    /// Where the driver does not tell, a frame is shown as its present is made or as the GPU ends,
    /// and a frame the driver told of is not compared with one it did not by that answer
    #[test]
    fn frames_are_compared_by_times_of_one_kind() {
        let untold = |came, stages| Points {
            told: None,
            ..frame(came, stages)
        };
        let mut record = record(HZ60, HZ60);
        let at = steady(&mut record, HZ60, HZ60, 30);
        assert_eq!(record.frame(untold(at, USUAL), none), None);
        let mut slow = USUAL;
        slow[5] += 30;
        let late = record.frame(untold(at + HZ60, slow), none);
        assert_eq!(late, Some(Stage::Gpu));
        let gap = record.kept.back().map(|late| late.gap);
        assert_eq!(gap, Some(HZ60 + 30 * MS));
        // Its show is the GPU's end, not the present made before it.
        assert_eq!(record.told, 29);
    }

    /// A film of 24 frames a second on 60 Hz, shown for two refreshes and three in turn, has no late
    /// frame, and a frame of it that is shown for five has
    #[test]
    fn a_film_s_frames_are_judged_by_its_pace() {
        let mut record = record(HZ60, HZ60);
        let mut at = HZ60;
        for i in 0..200 {
            assert_eq!(record.frame(frame(at, USUAL), none), None, "frame {i}");
            at += HZ60 * (2 + i % 2);
        }
        let mut slow = USUAL;
        slow[2] += 33;
        assert_eq!(record.frame(frame(at, slow), none), Some(Stage::Image));
    }

    /// A drag that shows 35 places a second of 60, the guest presenting them at one refresh or two
    /// after the last, has a late frame at each second refresh missed, by the guest; and where the
    /// guest presents all 60 and the window passes over them, by the window's own stage
    #[test]
    fn a_drag_at_35_a_second_is_late_by_who_missed_the_refreshes() {
        // Of each 12 refreshes, 7 have a frame.
        let missed = [2u64, 2, 1, 2, 2, 2, 1];
        let mut by_guest = record(HZ60, HZ60);
        let mut at = HZ60;
        for i in 0..350usize {
            by_guest.frame(frame(at, USUAL), none);
            at += HZ60 * missed[i % 7];
        }
        let late: u64 = by_guest.late.iter().sum();
        assert!((235..=250).contains(&late), "{late}");
        assert_eq!(by_guest.late[0], late, "all the guest's");

        let mut by_window = record(HZ60, HZ60);
        let mut present = 1;
        for i in 0..350usize {
            let skipped = missed[i % 7];
            let came = |n: u64| Came {
                taken: n * HZ60,
                shown: n * HZ60 + 2 * MS,
            };
            let last = present + skipped - 1;
            // Drawn for the first of them, but its image came only after the last.
            let mut points = frame(present * HZ60, USUAL);
            (points.first, points.last) = (came(present), came(last));
            let wait = (skipped - 1) * HZ60;
            points.ready += wait;
            points.submitted += wait;
            points.made += wait;
            points.gpu = points.gpu.map(|(start, end)| (start + wait, end + wait));
            points.told = points.told.map(|at| at + wait);
            by_window.frame(points, none);
            present += skipped;
        }
        let late: u64 = by_window.late.iter().sum();
        assert!(late > 90, "{late}");
        assert_eq!(by_window.late[3], late, "all by the window's image");
    }

    /// A guest that rests for longer than 250 ms paused: nothing is late, and the pace is learned
    /// again; one that draws only now and then is not judged, from the first such frame on, and one
    /// that stood for as long once and draws on is late
    #[test]
    fn a_guest_that_rests_is_not_late() {
        let mut record = record(HZ60, HZ60);
        let at = steady(&mut record, HZ60, HZ60, 30);
        let mut at = steady(&mut record, at + 3_000 * MS, HZ60, 30);
        assert_eq!(
            (record.pauses, record.longest_pause),
            (1, 3_000 * MS + HZ60)
        );
        for i in 0..40 {
            at += 100 * MS + (i % 3) * 30 * MS;
            assert_eq!(record.frame(frame(at, USUAL), none), None);
        }
        let at = steady(&mut record, at + 100 * MS, HZ60, 30) + 150 * MS;
        assert_eq!(record.frame(frame(at, USUAL), none), None, "not known yet");
        let next = record.frame(frame(at + HZ60, USUAL), none);
        assert_eq!(next, Some(Stage::Guest));
        let late = record.kept.back().map(|late| late.gap);
        assert_eq!(late, Some(HZ60 + 150 * MS));
        let summary = record.summary(0);
        let paused =
            "the guest presented nothing for 250 ms or more 1 times, the longest 3016.7 ms";
        assert!(summary.contains(paused), "{summary}");
    }

    /// A hitch each second shows as one, with what ran over it, and an ask later has only the
    /// late frames since
    #[test]
    fn a_regular_hitch_shows_as_one() {
        let mut record = record(HZ60, HZ60);
        let met = |_, _| Met {
            blocks: 2,
            block_ns: 41 * MS,
            block_bytes: 64 << 20,
            block_thread: "m2v-block-maker".to_owned(),
            textures: 12,
            texture_ns: 2 * MS,
            texture_bytes: 3 << 20,
            pipelines: 1,
            pipeline_ns: 5 * MS,
            waits: 3,
            wait_ns: 4 * MS,
        };
        let mut at = HZ60;
        for i in 0..1200u64 {
            let mut stages = USUAL;
            if i % 60 == 59 {
                stages[4] += 40;
            }
            record.frame(frame(at, stages), met);
            at += HZ60;
        }
        let lines = record.lines(1, at);
        assert!(
            lines[0].starts_with(
                "reims-vgpu: late frames of display 1: 20 of 1200 frames, by where the time went: \
                 GPU's queue 20; the last of them in 20 hitches, 19 of 19 about 1.00 s after the \
                 one before;"
            ),
            "{}",
            lines[0]
        );
        assert_eq!(lines.len(), 1 + 20usize.div_ceil(PER_LINE));
        let first = "1 to 8 of 20 since the last ask, by the seconds before this line: 18.961: 56.7 \
                     ms, GPU's queue +40.0, over 2 block makes, the longest 41.0 ms of 64 MiB on \
                     m2v-block-maker, over 12 texture makes of 3072 KiB, the longest 2.0 ms, over 1 pipeline makes, the longest 5.0 ms, 3 waits for one, \
                     the longest 4.0 ms; ";
        assert!(lines[1].contains(first), "{}", lines[1]);
        assert_eq!(record.lines(1, at).len(), 1, "none since");
    }

    /// The late frames kept are the last [`KEPT`], and a window held up for long takes one
    #[test]
    fn what_is_kept_is_bounded() {
        let mut slow = USUAL;
        slow[2] += 30;
        let mut many = record(HZ60, HZ60);
        let mut at = steady(&mut many, HZ60, HZ60, 30);
        for _ in 0..KEPT + 10 {
            assert!(many.frame(frame(at, slow), none).is_some());
            at = steady(&mut many, at + HZ60, HZ60, 3);
        }
        assert_eq!((many.kept.len(), many.dropped), (KEPT, 10));
        assert_eq!(many.lines(0, at).len(), 1 + KEPT / PER_LINE);

        let mut hidden = record(HZ60, HZ60);
        let at = steady(&mut hidden, HZ60, HZ60, 30);
        for second in 0..100 {
            // The window shows a frame a second of the guest's 60.
            let first = at + second * 60 * HZ60;
            let mut points = frame(first + 59 * HZ60, USUAL);
            points.first = Came {
                taken: first,
                shown: first + 2 * MS,
            };
            points.began = first + 2 * MS;
            hidden.frame(points, none);
        }
        assert_eq!(hidden.kept.len(), 1);
        assert_eq!(hidden.late[3], 100);
    }

    /// A look has the frames 50 ms or more past the guest's pace since the look before, and none
    /// below that: with the stage and what ran, in the order they came
    #[test]
    fn a_look_has_the_frames_50_ms_late_and_none_below() {
        let mut record = record(HZ60, HZ60);
        let met = |_, _| Met {
            waits: 1,
            wait_ns: 60 * MS,
            ..Met::default()
        };
        let mut at = steady(&mut record, HZ60, HZ60, 30);
        for more in [49, 50, 170] {
            let mut slow = USUAL;
            slow[0] += more;
            assert_eq!(record.frame(frame(at, slow), met), Some(Stage::Writers));
            at = steady(&mut record, at + 20 * HZ60, HZ60, 30);
        }
        assert_eq!(record.late[1], 3);
        let line = record.minute_line(2, at).expect("two were as late");
        let began = "reims-vgpu: display 2 showed 123 frames in the last minute, 16.7 ms apart \
                     in the middle, the guest's display at 60.00 Hz, the screen at 60.00 Hz, late by one refresh: guest 0, other 0; by two: guest 0, other 0; by more: guest 0, other \
                     3; 2 of them 50 ms or more late, by the seconds before this line: ";
        assert!(line.starts_with(began), "{line}");
        let words = ": 66.7 ms, guest's GPU work +50.0, 1 waits for one, the longest 60.0 ms; ";
        assert!(line.contains(words), "{line}");
        let last = ": 186.7 ms, guest's GPU work +170.0, 1 waits for one, the longest 60.0 ms\n";
        assert!(line.ends_with(last), "{line}");
        assert_eq!(record.minute_line(2, at), None, "none since");
        assert_eq!(record.lines(2, at).len(), 2, "an ask has all three still");
    }

    /// A look writes the worst of a minute's frames, [`PER_LINE`] at most, in one line, and says
    /// how many it left out, those no longer kept among them; the next has only those since
    #[test]
    fn a_look_s_line_is_bounded_and_says_what_it_left_out() {
        let mut record = record(HZ60, HZ60);
        let mut at = steady(&mut record, HZ60, HZ60, 30);
        let mut late = |record: &mut Record, more: u64| {
            let mut slow = USUAL;
            slow[4] += more;
            assert!(record.frame(frame(at, slow), none).is_some());
            at = steady(record, at + HZ60, HZ60, 3);
            at
        };
        for i in 0..20 {
            late(&mut record, if i % 2 == 0 { 60 } else { 100 });
        }
        let now = late(&mut record, 200);
        let line = record.minute_line(0, now).expect("a line");
        let left = "; 21 of them 50 ms or more late, 13 of them left out here, ";
        assert!(line.contains(left), "{line}");
        assert_eq!(line.matches("GPU's queue +100.0").count(), 7, "{line}");
        assert!(line.ends_with("GPU's queue +200.0\n"), "{line}");
        assert_eq!(line.matches('\n').count(), 1);

        for _ in 0..KEPT + 10 {
            late(&mut record, 60);
        }
        let now = late(&mut record, 60);
        let line = record.minute_line(0, now).expect("a line");
        assert!(
            line.contains(&format!("; {} of them 50 ms or more late", KEPT + 11)),
            "{line}"
        );
        assert_eq!(line.matches("GPU's queue").count(), PER_LINE, "{line}");
        assert!(line.len() < 1024, "{line}");
    }

    /// Shows a steady frame, then one `more` late by the guest or, where not, by the GPU's queue,
    /// at `at`; when the next is due.
    fn late_by(record: &mut Record, at: u64, more: u64, guest: bool) -> u64 {
        let at = steady(record, at, HZ60, 1);
        let mut points = frame(if guest { at + more } else { at }, USUAL);
        let stage = if guest { Stage::Guest } else { Stage::Queue };
        if !guest {
            points.gpu = points.gpu.map(|(start, end)| (start + more, end + more));
            points.told = points.told.map(|at| at + more);
        }
        assert_eq!(record.frame(points, none), Some(stage));
        // On time again only after the late one's show, so that it follows it as usual.
        at + more.div_ceil(HZ60) * HZ60 + HZ60
    }

    /// A minute's line counts its late frames by one refresh, by two and by more, each by the guest
    /// or another stage, beside the frames shown, as many in all as the counts by stage; also where
    /// none was 50 ms late; and the next minute's has its own alone
    #[test]
    fn a_look_counts_the_late_frames_by_how_late_and_by_whom() {
        let mut record = record(HZ60, HZ60);
        let mut at = steady(&mut record, HZ60, HZ60, 30);
        // The refreshes late, by whom, and how many.
        for (by, guest, count) in [(1, true, 6), (1, false, 3), (2, true, 4), (2, false, 2)] {
            for _ in 0..count {
                at = late_by(&mut record, at, by * HZ60, guest);
            }
        }
        let small = "reims-vgpu: display 1 showed 60 frames in the last minute, 16.7 ms apart in \
                     the middle, the guest's display at 60.00 Hz, the screen at 60.00 Hz, late by one refresh: guest 6, other 3; by two: guest 4, other 2; by more: guest 0, other 0\n";
        assert_eq!(record.minute_line(1, at).as_deref(), Some(small));
        assert_eq!(record.late.iter().sum::<u64>(), 15);
        assert_eq!(record.late[0], 10, "the guest's");

        for (by, guest) in [(1, false), (3, true), (3, true), (5, false)] {
            at = late_by(&mut record, at, by * HZ60, guest);
        }
        // The window moved to a faster screen since, whose rate the line has.
        record.route.screen = HZ60 / 2;
        let line = record.minute_line(1, at).expect("three were 50 ms late");
        let began = "reims-vgpu: display 1 showed 8 frames in the last minute, 16.7 ms apart in \
                     the middle, the guest's display at 60.00 Hz, the screen at 120.00 Hz, late by one refresh: guest 0, other 1; \
                     by two: guest 0, other 0; by more: guest 2, other 1; 3 of them 50 ms or \
                     more late, by the seconds before this line: ";
        assert!(line.starts_with(began), "{line}");
        assert_eq!(record.late.iter().sum::<u64>(), 19);
    }

    /// A guest that draws evenly has a line a minute with the middle gap between its frames, however
    /// slow, and with no word of late frames where there was none; the next minute's has its own
    /// gaps alone. One that draws less than [`DRAWN_LEAST`] frames a minute, or nothing, has none
    #[test]
    fn a_look_has_a_line_of_a_guest_that_draws_evenly() {
        let hz320 = 3_125_000;
        let mut record = record(hz320, hz320);
        // 32 frames a second of a display at 320 Hz: too slow to be judged by its pace.
        let mut at = steady(&mut record, HZ60, 31_250_000, 1_920);
        let rates = "the guest's display at 320.00 Hz, the screen at 320.00 Hz\n";
        let line = record.minute_line(0, at);
        let slow = "reims-vgpu: display 0 showed 1920 frames in the last minute, 31.3 ms apart in \
                    the middle, ";
        assert_eq!(line, Some(format!("{slow}{rates}")));
        assert_eq!(record.minute_line(0, at), None, "nothing drawn");
        // As many frames in half the minute, at 60 a second, after a pause, which is no gap.
        at = steady(&mut record, at + 30_000 * MS, HZ60, 1_920);
        let line = record.minute_line(0, at);
        let fast = "reims-vgpu: display 0 showed 1920 frames in the last minute, 16.7 ms apart in \
                    the middle, ";
        assert_eq!(line, Some(format!("{fast}{rates}")));
        // A caret that blinks, for an hour.
        for _ in 0..60 {
            at = steady(&mut record, at, 200 * MS, DRAWN_LEAST - 1);
            assert_eq!(record.minute_line(0, at), None);
        }
    }

    /// A minute's line says how long the CPU was throttled for heat, where it was, and that alone
    /// brings no line
    #[test]
    fn a_look_says_how_long_the_cpu_was_throttled() {
        let mut record = record(HZ60, HZ60);
        let mut at = steady(&mut record, HZ60, HZ60, 30);
        record.minute.throttled = 12_300;
        assert_eq!(record.minute_line(0, at), None, "no late frame");
        for throttled in [12_300, 0] {
            at = late_by(&mut record, at, 5 * HZ60, false);
            record.minute.throttled = throttled;
            let line = record.minute_line(0, at).expect("one was 50 ms late");
            let words = match throttled {
                0 => "the screen at 60.00 Hz, late by one refresh: ",
                _ => {
                    "the screen at 60.00 Hz, with the CPU throttled for heat for 12300 ms, late by "
                }
            };
            assert!(line.contains(words), "{line}");
        }
    }

    /// A minute's line says how long the guest's CPUs waited for the host's, no wait among them, and
    /// that alone brings no line
    #[test]
    fn a_look_says_how_long_the_guest_s_cpus_waited() {
        let mut record = record(HZ60, HZ60);
        let mut at = steady(&mut record, HZ60, HZ60, 30);
        record.minute.waited = Some(5_300);
        assert_eq!(record.minute_line(0, at), None, "no late frame");
        for waited in [Some(5_300), Some(0), None] {
            at = late_by(&mut record, at, 5 * HZ60, false);
            record.minute.waited = waited;
            let line = record.minute_line(0, at).expect("one was 50 ms late");
            let words = match waited {
                Some(ms) => format!(
                    "the screen at 60.00 Hz, the guest's CPUs waited {ms} ms in all for one of the \
                     host's, late by one refresh: "
                ),
                None => "the screen at 60.00 Hz, late by one refresh: ".to_owned(),
            };
            assert!(line.contains(&words), "{line}");
        }
    }

    /// A minute's line says how fast the host's CPUs ran at the guest's late frames beside those in
    /// time, and that alone brings no line
    #[test]
    fn a_look_says_how_fast_the_host_s_cpus_ran() {
        let mut record = record(HZ60, HZ60);
        let mut at = steady(&mut record, HZ60, HZ60, 30);
        record.minute.clock = Some((46, 62));
        assert_eq!(record.minute_line(0, at), None, "no late frame");
        at = late_by(&mut record, at, 5 * HZ60, false);
        (record.minute.waited, record.minute.clock) = (Some(12), Some((46, 62)));
        let line = record.minute_line(0, at).expect("one was 50 ms late");
        let words = "waited 12 ms in all for one of the host's, the host's CPUs under them at 46% of \
                     their top clock at the guest's late frames and at 62% at those in time, late by \
                     one refresh: ";
        assert!(line.contains(words), "{line}");
    }

    /// The guest's hand-overs are judged by the pace of its frames, and not after a pause
    #[test]
    fn the_guest_s_hand_overs_are_judged_by_its_pace() {
        let mut record = record(HZ60, HZ60);
        assert_eq!(record.in_time_for, 0);
        let at = steady(&mut record, HZ60, HZ60, 30);
        assert_eq!(record.in_time_for, HZ60 + HZ60 / 2);
        steady(&mut record, at + PAUSE, HZ60, 1);
        assert_eq!(record.in_time_for, 0);
        let mut film = self::record(HZ60, HZ60);
        steady(&mut film, HZ60, 2 * HZ60, 30);
        assert_eq!(film.in_time_for, 3 * HZ60 + HZ60 / 2);
    }

    /// A frame is late by the refreshes nearest to what it came past the pace, one at the least
    #[test]
    fn a_late_frame_is_late_by_the_nearest_refreshes() {
        let classes =
            [4, 9, 14, 16, 24, 26, 90].map(|tenths| Minute::class(HZ60 / 10 * tenths, HZ60));
        assert_eq!(classes, [0, 0, 0, 1, 1, 2, 2]);
    }

    /// A minute with no late frame has no line, and nor has one with fewer than [`SMALL_LEAST`]
    /// small ones, or with fewer than one in [`SMALL_SHARE`] of its frames; none of them comes on
    /// the next minute's
    #[test]
    fn a_look_has_no_line_for_none_or_few() {
        let mut record = record(HZ60, HZ60);
        let mut at = steady(&mut record, HZ60, HZ60, 3_600);
        assert_eq!(record.minute_line(0, at), None, "none");
        let late = |record: &mut Record, mut at: u64, count: u64| {
            for _ in 0..count {
                at = late_by(record, at, HZ60, true);
            }
            at
        };
        at = late(&mut record, at, SMALL_LEAST - 1);
        assert_eq!(record.minute_line(0, at), None, "few");
        at = late(&mut record, at, 20);
        at = steady(&mut record, at, HZ60, 20 * SMALL_SHARE - 39);
        assert_eq!(record.minute_line(0, at), None, "20 of 1001");
        at = late(&mut record, at, 20);
        at = steady(&mut record, at, HZ60, 20 * SMALL_SHARE - 40);
        let line = record.minute_line(0, at).expect("20 of 1000");
        assert!(line.contains(" showed 1000 frames "), "{line}");
        assert!(line.contains(" one refresh: guest 20, other 0;"), "{line}");
    }

    /// A guest that rests, a window that was hidden and one whose window system holds up its
    /// frames, as it is not visible, have no line, and the frames after a hidden window's first are
    /// judged again
    #[test]
    fn a_look_has_nothing_of_a_rest_or_a_hidden_window() {
        let mut record = record(HZ60, HZ60);
        let at = steady(&mut record, HZ60, HZ60, 30);
        let at = steady(&mut record, at + 5_000 * MS, HZ60, 30);
        assert_eq!(record.minute_line(0, at), None, "the guest rested");

        // The guest draws on for 10 s of a window that shows none of it.
        let back = at + 10_000 * MS;
        let mut again = frame(back, USUAL);
        again.first = frame(at, USUAL).first;
        record.hidden = Some(back);
        assert_eq!(record.frame(again, none), None);
        assert_eq!(record.hidden, None);
        let at = steady(&mut record, back + HZ60, HZ60, 30);
        assert_eq!(record.minute_line(0, at), None, "the window was hidden");
        let mut slow = USUAL;
        slow[1] += 80;
        assert_eq!(record.frame(frame(at, slow), none), Some(Stage::Start));
        assert!(record.minute_line(0, at + 200 * MS).is_some());

        let at = steady(&mut record, at + 20 * HZ60, HZ60, 30);
        for second in 0..60 {
            let first = at + second * 60 * HZ60;
            let mut points = frame(first + 59 * HZ60, USUAL);
            points.first = frame(first, USUAL).first;
            points.began = first + 2 * MS;
            record.frame(points, none);
        }
        assert_eq!(record.minute_line(0, at + 3_600 * HZ60), None, "held up");
    }

    /// Two frames presented well within a refresh of a screen that shows the newest alone are
    /// counted apart, with how many were likely lost, though neither is late
    #[test]
    fn frames_that_replace_one_another_are_counted() {
        let mut record = record(HZ60, HZ60);
        record.route.newest = true;
        let mut at = HZ60;
        for i in 0..100u64 {
            // Every second frame comes three fifths of a refresh after the one before.
            let early = if i % 2 == 1 { HZ60 * 2 / 5 } else { 0 };
            assert_eq!(record.frame(frame(at - early, USUAL), none), None);
            at += HZ60;
        }
        assert_eq!(record.close, 50);
        let summary = record.summary(0);
        let close = "; two within a refresh: 50 of 100, of which the screen may show the second \
                     alone: about 20 never seen\n";
        assert!(summary.ends_with(close), "{summary}");
        // The compositor's own count takes the estimate's place, and one that has none is named.
        record.pictures.tells = Some(false);
        let untold = record.summary(0);
        let none = "; the compositor tells of no picture: it lists no wp_presentation";
        assert!(untold.ends_with(&format!("{none}{close}")), "{untold}");
        record.pictures.tells = Some(true);
        assert!(!record.summary(0).contains("two within"));
        (record.route.newest, record.pictures.tells) = (false, None);
        assert!(!record.summary(0).contains("two within"));
    }

    /// What the compositor said is on a line of its own after the summary, judged by the guest's
    /// pace: here a guest at each refresh, one picture of whose thirty was discarded
    #[test]
    fn the_compositor_s_word_has_a_line_of_its_own() {
        let mut record = record(HZ60, HZ60);
        let now = steady(&mut record, HZ60, HZ60, 31);
        record.pictures.tells = Some(true);
        let said: Vec<Screened> = (1..=31)
            .map(|picture| Screened {
                picture,
                asked: picture * HZ60,
                shown: (picture != 7).then_some(((picture + 1) * HZ60, HZ60)),
            })
            .collect();
        record.screened(&said);
        let lines = record.lines(2, now);
        assert_eq!(lines.len(), 2);
        let word = "reims-vgpu: pictures of display 2 since the last ask, as the compositor says: 30 \
                    shown and 1 discarded; 1 of 30 refreshes had nothing new";
        assert!(lines[1].starts_with(word), "{}", lines[1]);
        assert_eq!(record.lines(2, now).len(), 1, "none since");
    }

    /// What a frame costs the window's thread: its record, with nothing late
    #[test]
    #[ignore = "a measurement, not a check"]
    fn a_frame_s_cost() {
        let frames = LateFrames::new(3);
        frames.route(record(HZ60, HZ60).route);
        let count = 1_000_000u64;
        let began = rt::host_time();
        for i in 1..=count {
            for _ in 0..5 {
                std::hint::black_box(rt::host_time());
            }
            frames.frame(std::hint::black_box(frame(i * HZ60, USUAL)));
        }
        let took = (rt::host_time() - began) / count;
        eprintln!("a frame's record with its five clock reads: {took} ns");
    }
}
