//! A graphics display's window sink on the rt platform: [`RtScanoutSink`] makes a presenter over a
//! swapchain of the window's surface on rt's device ([`RtSwapchain`], rt's drawables), and each
//! draw draws the display into the swapchain's next image (`super::sink`), and presents it.
//!
//! **The compositor's GPU.** The window presents from rt's device, the process's one device,
//! wherever the host's compositor composites it. Where that is another GPU (the window system
//! names it: [`VulkanTarget::compositor_device`]), each image presented crosses to it through the
//! window system (an RTX 3090 on PCIe 3.0 x4 spends 16.4 ms of its link on a 3648 x 2039
//! present, the module doc of `reims_vgpu_vulkan::swapchain`). No window device is made on the
//! compositor's GPU: rt makes one device for everything. The route is logged once a sink, at its
//! first presenter.
//!
//! **The window system.** Before the first window opens, the window crate asks the sink whether
//! rt's device presents to each window system of the host's session (on Linux the Wayland
//! compositor and the X server, `reims_vgpu_window::winsys`), of a window it makes for the
//! question and never shows: rt's swapchain's `presents_to`, which makes a surface of the window
//! and asks what the swapchain asks of a window's surface. The windows open through one it
//! presents to, so that a window gets a swapchain.
//!
//! **A lost device.** Once rt's device is known lost, which nothing makes again
//! (`reims_vgpu_vulkan::rt_platform::swapchain`'s module doc, "A lost device"), a presenter's draw
//! answers [`Drawn::Lost`] with no Vulkan call made: the window keeps it, and the frame it shows,
//! to its end. On a lost device the sink makes no surface of the window's, only a presenter that
//! answers the loss ([`Lost`]): a window made after it stays empty, and one whose surface had gone
//! as the device was lost tells the person as any other does.
//!
//! **The window's plane.** On Linux under Wayland, a presenter keeps the window's direct route
//! (`super::direct`), over the plane its window gives it: each draw first has the route decide
//! the frame (`ScanoutDraw::on_plane`), and a frame shown on the plane takes no image of the
//! swapchain and draws nothing. The plane shows frames only once the swapchain has presented one
//! of the drawable's size, so the window's own surface has a buffer of its size under the plane.
//!
//! **Windows.** Where the GPU's Vulkan driver shows a swapchain by a copy into the window, a
//! window's frames go through Direct3D instead (`reims_vgpu_vulkan::rt_platform::direct_window`):
//! the sink has the driver asked as it is made, before any window draws, and a presenter over a
//! swapchain ends once the answer says so, the next made over Direct3D. Where the answer could not
//! be read, as with the screen asleep, the driver is asked again as the screen wakes and as the
//! window is shown again, gets the keyboard or changes its size. Where that one fails, at its make
//! or at any frame, it ends too, and the next is over the swapchain again. Direct3D's way is for
//! screens of 60 Hz and less (`reims_vgpu_vulkan::rt_platform::screen_rate`): on a faster one the
//! window stays with the swapchain, and one that goes to a screen of the other kind, or whose
//! screen changes its rate, has its presenter end and the next made the other way. The sink is told
//! of such a change, and only then, or at a new size, is Windows asked. The window stays through
//! each change, and shows its last frame until the next presenter's first.
//!
//! **The wait for the image, then the encode**, so that a frame shows what the guest last presented
//! once its image is there. Only where the window is behind the screen, held by the window system
//! for less time than its last encode took (`reims_vgpu_vulkan::rt_platform::swapchain`'s module
//! doc, "Behind the screen"), and the image is not there yet, a draw encodes during the wait what
//! the display shows, and again what it shows anew, and commits the last of these once the image is
//! there (`sink`'s module doc, "A frame encoded ahead").
//!
//! **Measured** 2026-12-22 on an Iris Xe (job 111618), over a MAILBOX swapchain with a
//! phone's screen simulated in a test: 120 Hz, three images, each fence 8 ms after the latch, 1 ms
//! of encode and 4 ms of GPU work added to each frame, and a guest that presents once a refresh.
//! The wait first and the encode in the wait are medians of 4 runs, the encode before every wait is
//! 1 run, in this order:
//! - The guest presents 3.7 ms before the fence: 117.1, 119.5 and 119.4 frames a second, with 29, 5
//!   and 6 gaps over a refresh in ten seconds. The frames shown are 20.8, 20.4 and 28.8 ms old.
//! - It presents 0.6 ms before the fence: 116.7, 117.2 and 119.6 frames a second, 17.8, 17.7 and
//!   25.7 ms old. The encode in the wait changes nothing beyond the runs' spread there: the newest
//!   frame comes too late to be encoded in the wait, and only an older one would be in time.
//!
//! A Radeon 780M answers alike (job 111657). The simulation shows the kind of loss a phone's
//! window has, not its size on any one phone.
//!
//! Keeping every frame has a cost where the guest presents as often as the screen shows: the window
//! stays at one place in the guest's period, which can be the far one. On the 780M in FIFO at
//! 120 Hz, each image held back for 7.6 ms after its take, 119.7 frames of 120 a second were shown
//! rather than 115.9, and a guest's present waited 7.2 ms for the window's rather than 5.0, as each
//! frame lost before had moved the window on (job 111739, medians of 4 runs). A guest that
//! presents twice a refresh has nearly every frame encoded twice there: 806 us of the render
//! thread's CPU time each 60th of a second rather than 634.
//!
//! An encode before every wait, committed as it is, shows older frames on desktop screens too: in
//! FIFO at 60 Hz, with 120 presents a second, 79% of an RTX 5080 Laptop GPU's frames missed a
//! present made during the wait (job 111310). Encoded again after the wait where there was
//! one, 85% were encoded twice and 58.2 presents a second were shown rather than 60.0: a wait begun
//! at the take nearly always ends 10.1 ms after it there, and one begun 0.15 to 0.25 ms later ends
//! at once for one frame in five (job 111358). Encoding in the wait changes nothing there
//! beyond the runs' spread, at 60 and at 120 Hz: 2% of the frames are encoded in it in FIFO at 60
//! presents a second, and none in the other cases (job 111867).
//!
//! **When a frame was drawn and shown** is kept for the display's record of late frames
//! (`super::late_frames`), once its draw has ended and the driver has told of its showing, where it
//! does ([`Unsettled`]). Under Wayland the compositor is asked when each present of the swapchain's
//! shows, for the same record: right before its `vkQueuePresentKHR`, whose commit the ask is for
//! (`reims_vgpu_window::PresentTimes`), its answers taken at the next frame's.
//!
//! **A frame's GPU time** is counted for the host's summary where it counts the window's times
//! (`reims_vgpu_vulkan::rt_platform::window_times`): a completed handler of the frame's command
//! buffer, added after its presents' handler and before its commit, hands on its GPU start and
//! end.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use metal2vulkan_runtime as rt;
use reims_vgpu_graphics::region::Region;
use reims_vgpu_vulkan::RtPlatform;
use reims_vgpu_vulkan::core::platform::Handle;
use reims_vgpu_vulkan::core::platform::command::{CommandBuffer as _, CompletedInfo};
use reims_vgpu_vulkan::core::trace;
#[cfg(windows)]
use reims_vgpu_vulkan::rt_platform::screen_rate::ScreenRate;
use reims_vgpu_vulkan::rt_platform::swapchain::{RtSwapchain, Shown as PresentShown};
use reims_vgpu_vulkan::rt_platform::window_frames::WindowFrames;
use reims_vgpu_vulkan::rt_platform::window_times;
use reims_vgpu_vulkan::swapchain::{Acquired, Present, Refused};
use reims_vgpu_window::{
    Drawn, DrawnCursor, DrawnOverlay, FrameSink, ImagePlace, PresentTimes, Presenter, PresentsTo,
    Screened, VulkanTarget, WindowSystem,
};

use super::late_frames::{Points, Route};
use super::sink::{Ahead, ScanoutDraw, Showing};
use super::{Presented, Shown};
use crate::entry;
use crate::entry::no_catch;

/// The sink of a graphics display on the rt platform, over `region`; `None` where rt refuses a
/// queue.
pub(super) fn sink(
    platform: Arc<RtPlatform>,
    region: &Arc<Region>,
    shown: &Arc<Shown>,
    presented: &Arc<Presented<RtPlatform>>,
) -> Option<Arc<dyn FrameSink>> {
    let draw = ScanoutDraw::new(platform, region, shown, presented)?;
    #[cfg(windows)]
    reims_vgpu_vulkan::rt_platform::direct_window::asks::ask(&draw.device);
    Some(Arc::new(RtScanoutSink {
        draw: Arc::new(draw),
        routed: AtomicBool::new(false),
        #[cfg(windows)]
        screen: Arc::default(),
    }))
}

/// What presents a graphics display's scanout in its window on the rt platform.
pub(super) struct RtScanoutSink {
    /// The scanout's buffer, the queue and the scanout on rt's device; shared with the
    /// presenters.
    draw: Arc<ScanoutDraw<RtPlatform>>,
    /// The route was logged (the module doc).
    routed: AtomicBool,
    /// The window's screen, by whose rate its frames go through Direct3D or not (the module doc,
    /// "Windows"); shared with the presenters.
    #[cfg(windows)]
    screen: Arc<ScreenRate>,
}

impl RtScanoutSink {
    /// Logs where the window is composited, against rt's device, once (the module doc).
    /// Whether the window is composited on rt's device; `None` where that is not known.
    fn log_route(&self, target: &dyn VulkanTarget) -> Option<bool> {
        let node = target.compositor_device();
        let here = node.and_then(|node| self.draw.device.composited_here(node));
        if self.routed.swap(true, Ordering::AcqRel) {
            return here;
        }
        let Some(node) = node else {
            log::info!(
                "the window system names no GPU the window is composited on: the window presents \
                 from the runtime's GPU"
            );
            return here;
        };
        let (major, minor) = node;
        match here {
            Some(true) => log::info!(
                "the window is composited on DRM node {major}:{minor}, the runtime's GPU: the \
                 window presents from it"
            ),
            Some(false) => log::info!(
                "the window is composited on DRM node {major}:{minor}, another GPU than the \
                 runtime's: the window presents from the runtime's GPU, each present crossing to \
                 the compositor's through the window system (the rt platform makes no window \
                 device there)"
            ),
            None => log::info!(
                "the window is composited on DRM node {major}:{minor}, and the runtime's GPU names \
                 no DRM node: the window presents from the runtime's GPU"
            ),
        }
        here
    }
}

impl FrameSink for RtScanoutSink {
    /// On Windows the GPU's driver is asked again how it shows a window, where its last answer
    /// could not be read, and Windows for the rate of the window's screen at the next draw (the
    /// module doc, "Windows").
    fn shown_again(&self) {
        #[cfg(windows)]
        {
            reims_vgpu_vulkan::rt_platform::direct_window::asks::again(&self.draw.device);
            self.screen.changed();
        }
    }

    /// On Windows the next draw asks which screen the window is on (the module doc, "Windows").
    fn moved(&self) {
        #[cfg(windows)]
        self.screen.moved();
    }

    /// On Windows the next draw asks for the rate of the window's screen (the module doc,
    /// "Windows").
    fn screen_changed(&self) {
        #[cfg(windows)]
        self.screen.changed();
    }

    /// The window's surface on rt's instance and a swapchain over it on rt's device; none where
    /// either is refused, which is logged. Where rt's device is known lost, [`Lost`] (the module
    /// doc, "A lost device").
    fn presenter(&self, target: &dyn VulkanTarget) -> Option<Box<dyn Presenter>> {
        if self.draw.device.is_lost() {
            log::warn!(
                "no swapchain for the graphics display's window: rt's device is lost, which \
                 nothing makes again"
            );
            return Some(Box::new(Lost));
        }
        let here = self.log_route(target);
        #[cfg(windows)]
        self.screen.over(target.native_window());
        match frames_over(self, target) {
            Ok(frames) => Some(Box::new(RtPresenter {
                draw: Arc::clone(&self.draw),
                frames,
                last_present: None,
                encode_time: 0,
                showed: None,
                began: None,
                unsettled: VecDeque::new(),
                routed_for: None,
                here,
                times: target.present_times(),
                said: (None, Vec::new()),
                #[cfg(windows)]
                asked_at: None,
                #[cfg(windows)]
                screen: Arc::clone(&self.screen),
                #[cfg(target_os = "linux")]
                direct: target.direct_plane().map(super::direct::DirectRoute::new),
                #[cfg(target_os = "linux")]
                presented_size: None,
            })),
            Err(refused) => {
                log::warn!(
                    kind:% = refused;
                    "no swapchain for the graphics display's window ({refused})"
                );
                None
            }
        }
    }

    /// Whether rt's device presents to `system`'s window, a window the window crate made for the
    /// question (the module doc, "The window system"), and why not where it does not; not once
    /// the device is known lost, which presents nothing.
    fn presents_to(&self, system: WindowSystem) -> Option<Result<PresentsTo, String>> {
        if self.draw.device.is_lost() {
            return Some(Err("the GPU's device is lost".to_owned()));
        }
        // SAFETY: the window crate's connection and window, live and its own during the call.
        let answer = entry::run(|| unsafe { RtSwapchain::presents_to(&self.draw.device, system) });
        Some(answer.map_err(|refused| refused.to_string()))
    }
}

/// What the frames of `sink`'s window `target` go to the screen through, on rt's device: the
/// swapchain of its Vulkan surface, or on Windows, once the GPU's driver is known to copy that
/// one's presents, Direct3D's where the rate of the window's screen lets it. Where Direct3D's is
/// refused, every window of the process is over its swapchain from then on.
fn frames_over(sink: &RtScanoutSink, target: &dyn VulkanTarget) -> Result<WindowFrames, Refused> {
    #[cfg(windows)]
    {
        use reims_vgpu_vulkan::rt_platform::direct_window::{DirectWindow, give_up};
        if sink.screen.through_direct3d()
            && let Some(window) = target.native_window()
        {
            // SAFETY: the window lives until its render thread, which this is, has dropped the
            // presenter that holds the frames, its only one.
            match entry::run(|| unsafe { DirectWindow::new(&sink.draw.device, window) }) {
                Ok(frames) => return Ok(WindowFrames::Direct(Box::new(frames))),
                Err(why) => give_up(&why),
            }
        }
    }
    swapchain_over(&sink.draw, target).map(|frames| WindowFrames::Swapchain(Box::new(frames)))
}

/// A swapchain over the window's surface `target` makes on the instance of `draw`'s device.
fn swapchain_over(
    draw: &ScanoutDraw<RtPlatform>,
    target: &dyn VulkanTarget,
) -> Result<RtSwapchain, Refused> {
    // SAFETY: the target makes the surface on the instance it is given, and hands it over.
    entry::run(|| unsafe {
        RtSwapchain::over(&draw.device, |get_instance_proc_addr, instance| {
            target.create_surface(get_instance_proc_addr, instance)
        })
    })
}

/// The presenter of a window asked for once rt's device is lost: it has no surface and draws
/// nothing (the module doc, "A lost device").
struct Lost;

impl Presenter for Lost {
    fn draw(
        &mut self,
        _drawable: (u64, u64),
        _scale: f64,
        _place: ImagePlace,
        _cursor: Option<&DrawnCursor>,
        _overlay: Option<&DrawnOverlay>,
    ) -> Drawn {
        Drawn::Lost
    }
}

/// A graphics window's presenter on the rt platform: the scanout's draw and the window's
/// swapchain, on its render thread, and on Linux the window's direct route, where its window
/// system gives it a plane (`super::direct`).
struct RtPresenter {
    /// The scanout's buffer, the queue and the scanout.
    draw: Arc<ScanoutDraw<RtPlatform>>,
    /// What its frames go to the screen through.
    frames: WindowFrames,
    /// The latest guest `PRESENT_SURFACE` number shown by the window's previous swapchain present,
    /// or `None` when the previous present showed a scanout or none has been presented yet.
    last_present: Option<u64>,
    /// How long the last frame's encode took, in nanoseconds; 0 before the first.
    encode_time: u64,
    /// What the display showed in the last frame presented.
    showed: Option<Showing>,
    /// When the draw began whose image has not come yet, on rt's host clock.
    began: Option<u64>,
    /// The frames whose times are not all known yet, the oldest first.
    unsettled: VecDeque<Unsettled>,
    /// The guest's display's refresh the late frames' record was last given the route for, and the
    /// frames since ([`RtPresenter::tell_route`]).
    routed_for: Option<(u64, u32)>,
    /// Whether the window is composited on rt's device, where that is known.
    here: Option<bool>,
    /// What the compositor says of the presents, where the window system tells; what it said last,
    /// and whether it was known to tell then.
    times: Option<Box<dyn PresentTimes>>,
    said: (Option<bool>, Vec<Screened>),
    /// The drawable's size at the last draw: another has the GPU's driver asked again how it shows
    /// a window, where its last answer could not be read, and Windows which screen the window is on
    /// (the module doc, "Windows").
    #[cfg(windows)]
    asked_at: Option<(u64, u64)>,
    /// The window's screen, by whose rate its frames go through Direct3D or not.
    #[cfg(windows)]
    screen: Arc<ScreenRate>,
    /// The window's direct route, over its plane, where the window system gives one: dropped
    /// with the presenter, before the window goes, as the swapchain is.
    #[cfg(target_os = "linux")]
    direct: Option<super::direct::DirectRoute>,
    /// The drawable's size the swapchain last presented: the plane shows frames only once the
    /// window's own surface has a buffer of the window's size under it.
    #[cfg(target_os = "linux")]
    presented_size: Option<(u64, u64)>,
}

/// A frame of the guest's the window presented whose times are not all known yet: the GPU has not
/// finished its draw, or the driver has not told of its showing.
struct Unsettled {
    /// Its times so far.
    points: Points,
    /// Its present's number in the window's swapchain, where the driver may tell of it.
    number: Option<u64>,
    /// The command buffer that drew it; `None` for one shown on the window's plane.
    drawn: Option<rt::CommandBuffer>,
}

/// The frames that wait for their times at most: past them the oldest takes the times there are.
const UNSETTLED: usize = 4;

/// The frames after which the late frames' record is given the route again, as the window may be
/// on another screen: about a second.
const ROUTED_EACH: u32 = 64;

impl RtPresenter {
    /// Gives the late frames' record the window's route, where the guest's display's refresh
    /// changed or [`ROUTED_EACH`] frames have passed.
    fn tell_route(&mut self) {
        let guest = self.draw.refresh();
        if let Some((told, frames)) = &mut self.routed_for
            && *told == guest
            && *frames < ROUTED_EACH
        {
            *frames += 1;
            return;
        }
        self.routed_for = Some((guest, 0));
        let (mode, newest) = self.frames.mode();
        self.draw.late().route(Route {
            system: reims_vgpu_window::winsys::opened(),
            mode,
            newest,
            here: self.here,
            guest,
            screen: self.draw.screen_refresh(),
        });
    }

    /// Tells the display's record of late frames what the compositor said of the window's presents
    /// since the last frame.
    fn hear(&mut self) {
        let Some(times) = &mut self.times else {
            return;
        };
        let (told, said) = &mut self.said;
        said.clear();
        times.take(&mut |screened| said.push(screened));
        let tells = times.tells();
        if !said.is_empty() || *told != tells {
            *told = tells;
            self.draw.late().screened(tells, said);
        }
    }

    /// The window showed the guest's present `latest` first in the frame whose other times
    /// `points` has: it is told to the display's record of late frames once its times are known, as
    /// are those before it whose times came meanwhile.
    fn showed_new(
        &mut self,
        latest: u64,
        points: Points,
        number: Option<u64>,
        drawn: Option<rt::CommandBuffer>,
    ) {
        let Some([first, last]) = self.draw.fresh(latest) else {
            return;
        };
        self.tell_route();
        if self.times.is_some() {
            let waited = points.submitted.saturating_sub(last.taken);
            self.draw.late().asked(latest, waited);
        }
        self.unsettled.push_back(Unsettled {
            points: Points {
                first,
                last,
                ..points
            },
            number,
            drawn,
        });
        while let Some(front) = self.unsettled.front_mut() {
            let ended = front.drawn.as_ref().is_none_or(|drawn| {
                use rt::CommandBufferStatus::{Completed, Error};
                matches!(drawn.status(), Completed | Error)
            });
            let told = (front.number).map_or(PresentShown::Untold, |n| self.frames.shown(n));
            let known = ended && told != PresentShown::NotYet;
            if !known && self.unsettled.len() <= UNSETTLED {
                return;
            }
            let Some(front) = self.unsettled.pop_front() else {
                return;
            };
            let gpu = (front.drawn.as_ref().filter(|_| ended))
                .map(|drawn| (drawn.gpu_start_time(), drawn.gpu_end_time()))
                .filter(|&(start, end)| start != 0 && end >= start);
            self.draw.late().frame(Points {
                gpu,
                told: match told {
                    PresentShown::At(at) => Some(at),
                    PresentShown::Untold | PresentShown::NotYet => None,
                },
                ..front.points
            });
        }
    }
}

/// How soon the presenter looks again while a frame it gave is still to be shown.
const LOOK_AGAIN: std::time::Duration = std::time::Duration::from_millis(50);

impl Presenter for RtPresenter {
    fn hidden(&mut self) {
        self.draw.late().hidden();
    }

    /// The window's direct route's look, where the window has one and it waits on a release
    /// (`super::direct`): nothing otherwise, with no runtime entry, as on every host without a
    /// plane. On Windows, while a frame drawn ahead of its turn is to be shown
    /// (`reims_vgpu_vulkan::rt_platform::direct_window`), another look a while later, and a draw at
    /// once where one did not show.
    fn look(&mut self) -> reims_vgpu_window::Look {
        #[cfg(target_os = "linux")]
        if let Some(route) = self.direct.as_mut()
            && route.waits()
        {
            return entry::run(|| self.draw.look(route));
        }
        let (to_show, redraw) = self.frames.look();
        reims_vgpu_window::Look {
            wake_in: to_show.then_some(LOOK_AGAIN),
            redraw,
        }
    }

    /// The next image, the display drawn into it as it is once the image's fence has signalled (the
    /// module doc, "The wait for the image, then the encode"), with `cursor` drawn over it where
    /// the window draws the guest's cursor (`sink`'s module doc, "The guest's cursor") and
    /// `overlay` over all of it where the window shows one ("The window's overlay"), and its
    /// present once rt has scheduled the draw; nothing, the image kept for the next draw, where the
    /// display has nothing to draw. [`Drawn::Undrawn`], the image kept too, where the draw is
    /// refused (`sink`'s module doc, "A refused draw"), or rt refuses its present or its commit:
    /// the window draws it again for a while. [`Drawn::Unshown`] where the window system did not
    /// take the frame, or it ended without running: the window draws it again, over a swapchain
    /// made again.
    fn draw(
        &mut self,
        drawable: (u64, u64),
        scale: f64,
        place: ImagePlace,
        cursor: Option<&DrawnCursor>,
        overlay: Option<&DrawnOverlay>,
    ) -> Drawn {
        // The first try of a draw that found no image in time began it.
        let began = *self.began.get_or_insert_with(trace::now);
        let drawn = self.draw_begun(began, drawable, scale, place, cursor, overlay);
        if drawn != Drawn::Retry {
            self.began = None;
        }
        drawn
    }
}

impl RtPresenter {
    /// [`Presenter::draw`], of a draw that began at `began` of rt's host clock.
    fn draw_begun(
        &mut self,
        began: u64,
        drawable: (u64, u64),
        scale: f64,
        place: ImagePlace,
        cursor: Option<&DrawnCursor>,
        overlay: Option<&DrawnOverlay>,
    ) -> Drawn {
        entry::run(|| {
            self.draw.drawn(drawable, scale);
            // Whether the plane took this frame, or would take the next one were it finished.
            #[cfg(target_os = "linux")]
            let mut plane = false;
            #[cfg(not(target_os = "linux"))]
            let plane = false;
            #[cfg(target_os = "linux")]
            if let Some(route) = self.direct.as_mut() {
                let device = &self.draw.device;
                let here = |node: (u32, u32)| device.composited_here(node);
                let frame = super::sink::PlaneFrame {
                    drawable,
                    scale,
                    region: place.region,
                    cursor: cursor.is_some(),
                    overlay: overlay.is_some(),
                    own_pass: self.presented_size != Some(drawable),
                    here: &here,
                    showed: std::cell::Cell::default(),
                };
                use super::direct::{Reason, Took};
                let took = self.draw.on_plane(route, &frame);
                plane = matches!(took, Took::Plane | Took::Today(Some(Reason::Unfinished)));
                if took == Took::Plane {
                    self.draw.draw_behind(false);
                    if let Some(latest) = frame.showed.get() {
                        let now = trace::now();
                        let points = Points {
                            began,
                            ready: began,
                            submitted: now,
                            made: now,
                            plane: true,
                            ..Points::default()
                        };
                        self.showed_new(latest, points, None, None);
                    }
                    return Drawn::Presented;
                }
            }
            #[cfg(windows)]
            {
                use reims_vgpu_vulkan::rt_platform::direct_window::asks;
                asks::look(&self.draw.device);
                if (self.asked_at.replace(drawable)).is_some_and(|before| before != drawable) {
                    asks::again(&self.draw.device);
                    self.screen.moved();
                }
                // A lost device's presenter answers the loss instead, below.
                if self.frames.outdated(self.screen.through_direct3d())
                    && !self.draw.device.is_lost()
                {
                    // The next presenter's frames go another way (the module doc, "Windows").
                    return Drawn::Ended;
                }
            }
            (self.draw).draw_behind(!plane && self.frames.through_swapchain());
            self.frames.set_refresh(self.draw.refresh());
            let early = match self.frames.acquire_deferred(drawable) {
                Acquired::Image(early) => early,
                Acquired::Retry => return Drawn::Retry,
                Acquired::Refused => return Drawn::Refused,
                // A take that ends answers Failed, or Lost where the device is lost.
                Acquired::Failed => return Drawn::Ended,
                Acquired::Lost => return Drawn::Lost,
            };
            let mut ahead = None;
            if self.frames.behind(&early, self.encode_time) {
                let texture = self.frames.early_texture(&early).map(Handle::clone_ref);
                ahead = texture.and_then(|texture| {
                    let encode = || self.draw.encode_ahead(&texture, place, cursor, overlay);
                    let there = || self.frames.there_soon(&early);
                    self.draw.encode_until(self.showed, encode, there)
                });
                if let Some(ahead) = &ahead {
                    self.encode_time = ahead.took();
                }
            }
            let frame = match self.frames.wait_ready(early) {
                Acquired::Image(frame) => frame,
                Acquired::Retry => return Drawn::Retry,
                Acquired::Refused => return Drawn::Refused,
                Acquired::Failed => return Drawn::Ended,
                Acquired::Lost => return Drawn::Lost,
            };
            let ready = trace::now();
            // The newest the GPU's queue has, as the frame goes behind it.
            let asked_frames = self.draw.show_behind();
            // A frame encoded ahead and not drawn is dropped once the drawn one is presented: the
            // drop takes time.
            let mut unshown = None;
            let mut showed = ahead.as_ref().map(Ahead::showed);
            let (frames, encode_time) = (&self.frames, &mut self.encode_time);
            let committed = self.draw.scoped(|| {
                let ahead = ahead.map(|ahead| self.draw.still_shown(ahead, frame));
                let (command_buffer, presents) = match ahead {
                    Some(Ok(drawn)) => drawn,
                    // None encoded ahead, or the display shows something else since: its frame now.
                    none => {
                        unshown = none.and_then(Result::err);
                        let began = trace::now();
                        showed = Some(self.draw.showing());
                        let texture = frames.texture(frame)?;
                        let drawn = self.draw.encode(texture, place, cursor, overlay)?;
                        *encode_time = trace::now().saturating_sub(began);
                        drawn
                    }
                };
                let latest = presents.latest().0;
                // A draw dropped here answers its presents at the next refresh.
                if !frames.encode_ready(frame, &command_buffer) {
                    return None;
                }
                presents.after(&command_buffer);
                if window_times::on() {
                    // Its GPU time, for the host's summary (the module doc).
                    let ran = Box::new(|info: CompletedInfo| {
                        window_times::frame_ran(info.gpu_times_ns);
                    });
                    command_buffer.add_completed_handler(ran);
                }
                no_catch(command_buffer.commit());
                Some((command_buffer, latest))
            });
            let Some((command_buffer, latest)) = committed else {
                return if overlay.is_some() || self.draw.shows_something() {
                    Drawn::Undrawn
                } else {
                    Drawn::Nothing
                };
            };
            let committed = trace::now();
            self.hear();
            let (times, mut asked) = (&mut self.times, false);
            // When the present's commit shows, asked of the compositor right before it.
            let mut ask = || {
                asked =
                    (times.as_mut().zip(latest)).is_some_and(|(times, latest)| times.ask(latest));
            };
            let presented = (self.frames).present(frame, &command_buffer, &mut ask);
            if let Some(times) = &mut self.times
                && asked
                && presented != Present::Taken
            {
                times.take_back();
            }
            let made = trace::now();
            drop(unshown);
            match presented {
                Present::Taken => {
                    self.draw.frames_drawn(asked_frames);
                    self.showed = showed;
                    if is_surface_redraw(self.last_present, latest) {
                        window_times::redraw();
                    } else if let Some(latest) = latest {
                        let call = self.frames.last_present();
                        let points = Points {
                            began,
                            ready,
                            submitted: call.map_or(committed, |call| call.called),
                            made: call.map_or(made, |call| call.returned),
                            ..Points::default()
                        };
                        let drawn = command_buffer.rt().clone();
                        self.showed_new(latest, points, call.map(|call| call.number), Some(drawn));
                    }
                    self.last_present = latest;
                    #[cfg(target_os = "linux")]
                    {
                        self.presented_size = Some(drawable);
                        if let Some(route) = self.direct.as_mut() {
                            self.draw.presented_own(route);
                        }
                    }
                    Drawn::Presented
                }
                Present::Unshown => Drawn::Unshown,
                // Its commit refused; on a lost device the next draw answers the loss.
                Present::Nothing => Drawn::Undrawn,
            }
        })
    }
}

/// Whether a swapchain present showing guest surface `latest` redrew the same presented guest
/// surface as the window's `previous` swapchain present: scanout draws (`None`) and new guest
/// presents are not surface redraws.
fn is_surface_redraw(previous: Option<u64>, latest: Option<u64>) -> bool {
    latest.is_some() && latest == previous
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicU32;
    use std::time::Duration;

    use ash::vk;
    use reims_vgpu_window::{Window, WindowConfig};

    use super::*;

    /// A swapchain present counts as a surface redraw only when it presents the same guest
    /// `PRESENT_SURFACE` number as the window's previous swapchain present.
    #[test]
    fn surface_redraw_detects_repeated_guest_present_only() {
        assert!(!is_surface_redraw(None, None));
        assert!(!is_surface_redraw(None, Some(0)));
        assert!(!is_surface_redraw(Some(0), Some(1)));
        assert!(is_surface_redraw(Some(1), Some(1)));
        assert!(!is_surface_redraw(Some(1), None));
        assert!(!is_surface_redraw(Some(42), Some(0)));
    }

    /// A window that makes no surface, counting the surfaces asked of it.
    #[derive(Default)]
    struct Counting(AtomicU32);

    impl VulkanTarget for Counting {
        fn create_surface(
            &self,
            _get_instance_proc_addr: vk::PFN_vkGetInstanceProcAddr,
            _instance: vk::Instance,
        ) -> Option<vk::SurfaceKHR> {
            self.0.fetch_add(1, Ordering::SeqCst);
            None
        }
    }

    /// On the host's GPU, once rt's device is lost (here a loss reported to rt as its own
    /// `vkQueueSubmit2`'s, rt's `Device::report_loss`) the sink asks the window for no surface, and
    /// its presenter answers the loss: a window made after it stays empty (the module doc, "A lost
    /// device")
    #[test]
    fn on_vulkan_a_lost_device_s_sink_asks_for_no_surface() {
        let platform = crate::rt_test_end::platform();
        entry::run(|| {
            let region = Arc::new(Region::new(reims_vgpu_graphics::REGION_SIZE as usize).unwrap());
            let shown = Arc::new(Shown::default());
            let presented = Arc::new(Presented::<RtPlatform>::default());
            let draw = ScanoutDraw::new(Arc::clone(&platform), &region, &shown, &presented);
            let sink = RtScanoutSink {
                draw: Arc::new(draw.expect("the scanout's draw on rt's device")),
                routed: AtomicBool::new(false),
                #[cfg(windows)]
                screen: Arc::default(),
            };
            let window = Counting::default();
            assert!(
                sink.presenter(&window).is_none(),
                "no surface, no presenter"
            );
            assert_eq!(window.0.load(Ordering::SeqCst), 1, "asked before the loss");
            let loss = metal2vulkan_runtime::DeviceLoss {
                call: "vkQueueSubmit2",
                result: vk::Result::ERROR_DEVICE_LOST,
                fault: None,
            };
            sink.draw.device.rt().report_loss(loss);
            let mut presenter = sink.presenter(&window).expect("one that answers the loss");
            let place = ImagePlace {
                region: reims_vgpu_window::PixelRect::default(),
                cut: (0, 0),
            };
            let drawn = presenter.draw((4, 4), 1.0, place, None, None);
            assert_eq!(drawn, Drawn::Lost);
            assert_eq!(window.0.load(Ordering::SeqCst), 1, "asked for none after");
        });
    }

    /// On the host's GPU, what a window draws with lets go of the device before the platform. Where it
    /// holds the platform last, as here, the platform's drop so finds none of its handles: it would
    /// wait for them, and leave the device live, which fails the test's process.
    #[test]
    fn on_vulkan_a_draw_that_holds_its_platform_last_lets_go_of_the_device_first() {
        entry::run(|| {
            // Not `rt_test_end::platform`, whose hold would outlast the draw's.
            let platform = Arc::new(RtPlatform::new());
            let region = Arc::new(Region::new(reims_vgpu_graphics::REGION_SIZE as usize).unwrap());
            let presented = Arc::new(Presented::<RtPlatform>::default());
            let draw = ScanoutDraw::new(platform, &region, &Arc::default(), &presented);
            drop(draw.expect("the scanout's draw on rt's device"));
        });
    }

    /// A window that makes a headless surface (`VK_EXT_headless_surface`), which the instance has.
    struct Headless;

    impl VulkanTarget for Headless {
        fn create_surface(
            &self,
            get_instance_proc_addr: vk::PFN_vkGetInstanceProcAddr,
            instance: vk::Instance,
        ) -> Option<vk::SurfaceKHR> {
            let loader = ash::StaticFn {
                get_instance_proc_addr,
            };
            // SAFETY: the loader's own lookup and its live instance, as the trait says; both
            // outlive the call.
            let (entry, instance) = unsafe {
                (
                    ash::Entry::from_static_fn(loader.clone()),
                    ash::Instance::load(&loader, instance),
                )
            };
            let headless = ash::ext::headless_surface::Instance::new(&entry, &instance);
            let info = vk::HeadlessSurfaceCreateInfoEXT::default();
            // SAFETY: a valid create info on the live instance, which enabled the extension.
            unsafe { headless.create_headless_surface(&info, None) }.ok()
        }
    }

    /// On the host's GPU, a window's draw answers every frame its window was asked for by the time
    /// it reads what the display shows, one asked for once the draw was under way among them, so
    /// the render thread takes no second draw of one picture; and one asked for after it is still
    /// to be drawn. Where the loader offers no `VK_EXT_headless_surface`, or the device presents to
    /// none, there is no window to test, and it says so.
    #[test]
    fn on_vulkan_a_draw_answers_the_frames_asked_for_by_then() {
        let platform = crate::rt_test_end::platform();
        entry::run(|| {
            let region = Arc::new(Region::new(reims_vgpu_graphics::REGION_SIZE as usize).unwrap());
            let shown = Arc::new(Shown {
                black_undriven: true,
                ..Shown::default()
            });
            let presented = Arc::new(Presented::<RtPlatform>::default());
            let window = Window::new(
                WindowConfig::default(),
                0,
                reims_vgpu_window::handle::title(0),
            );
            *presented.window.lock() = Some(Arc::clone(&window));
            let draw = ScanoutDraw::new(platform, &region, &shown, &presented);
            let sink = RtScanoutSink {
                draw: Arc::new(draw.expect("the scanout's draw on rt's device")),
                routed: AtomicBool::new(false),
                #[cfg(windows)]
                screen: Arc::default(),
            };
            let headless = ash::ext::headless_surface::NAME;
            if !(sink.draw.device.instance().extensions().iter()).any(|e| e.as_c_str() == headless)
            {
                eprintln!("skipped: the loader offers no VK_EXT_headless_surface");
                return;
            }
            let Some(mut presenter) = sink.presenter(&Headless) else {
                eprintln!("skipped: the device presents to no headless surface");
                return;
            };
            let place = ImagePlace {
                region: reims_vgpu_window::PixelRect::default(),
                cut: (0, 0),
            };
            for _ in 0..3 {
                window.new_frame();
                assert_eq!(window.frames_due(), 1);
                let drawn = (0..100)
                    .map(|_| presenter.draw((64, 64), 1.0, place, None, None))
                    .find(|drawn| *drawn != Drawn::Retry);
                assert_eq!(drawn, Some(Drawn::Presented));
                assert_eq!(window.frames_due(), 0, "the picture is drawn again");
            }
        });
    }

    /// On the host's desktop, a display's window opens through a window system rt's device
    /// presents to (`reims_vgpu_window::winsys`), and shows: it presents its first frame within
    /// a few seconds. Ignored, as it opens a window on the desktop: a harness runs it in a job
    /// with the session's `WAYLAND_DISPLAY` and `DISPLAY`, holding the device's GPU and the
    /// compositor's; with a `WAYLAND_DISPLAY` that names no compositor, the window opens through
    /// X11, XWayland's, as on a GPU that presents to X11 alone. The harness unlocks the session
    /// and turns its screens on first: KWin maps no X11 window while every screen is off, and
    /// SDL's window then waits in `SDL_ShowWindow` with no frame made (docs/lessons.md).
    /// `REIMS_VGPU_LOG=info` logs the answers, the choice and SDL's driver
    #[test]
    #[ignore = "opens a window on the host's desktop"]
    fn on_vulkan_a_window_shows_on_the_desktop() {
        let showed = on_the_desktop(WindowConfig::default(), (1280, 720), |_| {
            // Up for a few seconds more, for a look at the desktop.
            std::thread::sleep(Duration::from_secs(4));
        });
        assert!(showed, "the window presented no frame in 20 s");
    }

    /// On the host's desktop, the reims-graphics display's window keeping 16:9 shows, and stays
    /// up while the test's standard input stays open, ten minutes at most, a new frame each
    /// 50 ms: the window the shape lock's legs on X11 and Wayland drag, reading its size from the
    /// window system after each move and after the release (`reims-vgpu-window`'s
    /// `features.md`, "A shape kept"). It prints `SHAPED WINDOW SHOWN` once it shows. Ignored,
    /// as it opens a window on the desktop; run as the test above is, with the window system's
    /// `WAYLAND_DISPLAY` or `DISPLAY`
    #[test]
    #[ignore = "opens a window on the host's desktop"]
    fn on_vulkan_a_shaped_window_stays_up_for_a_drag() {
        use std::io::Read as _;
        use std::sync::mpsc;

        let config = WindowConfig {
            shape: Some(reims_vgpu_window::geometry::Shape::new(16, 9).expect("16:9")),
            ..WindowConfig::default()
        };
        let showed = on_the_desktop(config, (1920, 1080), |window| {
            println!("SHAPED WINDOW SHOWN");
            let (closed, input) = mpsc::channel();
            std::thread::Builder::new()
                .name("drag-stdin".into())
                .spawn(move || {
                    let _ = std::io::stdin().read_to_end(&mut Vec::new());
                    let _ = closed.send(());
                })
                .expect("the thread reading standard input");
            for _ in 0..12_000 {
                if input.try_recv().is_ok() {
                    break;
                }
                window.new_frame();
                std::thread::sleep(Duration::from_millis(50));
            }
        });
        assert!(showed, "the window presented no frame in 20 s");
    }

    /// On the host's desktop, a display's window shows a guest's picture that moves, a new frame
    /// each 60th of a second, and stays up while the test's standard input stays open, ten minutes
    /// at most: a harness handles it meanwhile (resizes it, takes it in and out of full screen,
    /// puts it in front, lets the screen sleep) and looks at what the desktop shows. The picture is
    /// 1280 x 720 of one colour, red 20, green 200 and blue 100, under a white bar of 64 columns
    /// that goes right by 8 a frame. It prints `WINDOW SHOWN` once it shows. On Windows an `f` on
    /// its standard input has the next present through Direct3D fail, and a `d` has the window go
    /// to Direct3D on a screen of 60 Hz or less. Ignored, as it opens a window on the desktop.
    #[test]
    #[ignore = "opens a window on the host's desktop"]
    fn on_vulkan_a_window_stays_up_with_a_moving_picture() {
        #[cfg(windows)]
        use reims_vgpu_vulkan::rt_platform::direct_window;
        use std::io::Read as _;
        use std::sync::mpsc;

        const SIZE: (u32, u32) = (1280, 720);
        let shown = on_the_desktop_with(
            WindowConfig::default(),
            (1280, 720),
            Some(SIZE),
            |window, pixels| {
                println!("WINDOW SHOWN");
                let (closed, input) = mpsc::channel();
                std::thread::Builder::new()
                    .name("picture-stdin".into())
                    .spawn(move || {
                        for byte in std::io::stdin().lock().bytes().map_while(Result::ok) {
                            #[cfg(windows)]
                            match byte {
                                b'f' => direct_window::fail_next_present(),
                                b'd' => direct_window::go_direct(),
                                _ => {}
                            }
                            #[cfg(not(windows))]
                            let _ = byte;
                        }
                        let _ = closed.send(());
                    })
                    .expect("the thread reading standard input");
                for frame in 0..36_000_usize {
                    if input.try_recv().is_ok() {
                        break;
                    }
                    let at = frame * 8 % SIZE.0 as usize;
                    for (n, pixel) in pixels.iter().enumerate() {
                        let column = n % SIZE.0 as usize;
                        let white = (at..at + 64).contains(&column);
                        let colour = if white { 0x00ff_ffff } else { 0x0014_c864 };
                        pixel.store(colour, Ordering::Relaxed);
                    }
                    window.new_frame();
                    std::thread::sleep(Duration::from_micros(16_000));
                }
            },
        );
        assert!(shown, "the window presented no frame in 20 s");
    }

    /// [`on_the_desktop_with`] a display with no picture, which draws black.
    fn on_the_desktop(config: WindowConfig, mode: (u16, u16), held: impl FnOnce(&Window)) -> bool {
        on_the_desktop_with(config, mode, None, |window, _| held(window))
    }

    /// Opens a display's window with `config` on rt's device, offering `mode`, and waits up to
    /// 20 s for it to show, a new frame each 50 ms; where it shows, `held` has it, and it then
    /// closes. Whether it showed. Where `picture` is a size, the display's scanout is of it, at the
    /// region's start, whose pixels `held` has too (blue in the lowest byte, then green and red).
    fn on_the_desktop_with(
        config: WindowConfig,
        mode: (u16, u16),
        picture: Option<(u32, u32)>,
        held: impl FnOnce(&Window, &[AtomicU32]),
    ) -> bool {
        reims_vgpu_vulkan::core::logging::init();
        let platform = crate::rt_test_end::platform();
        let region = Arc::new(Region::new(reims_vgpu_graphics::REGION_SIZE as usize).unwrap());
        // Black with no scanout, as a display the guest does not drive draws (`sink`'s module
        // doc), so the window has a frame to present.
        let shown = Arc::new(Shown {
            black_undriven: true,
            ..Shown::default()
        });
        let (width, height) = picture.unwrap_or((0, 0));
        if picture.is_some() {
            shown.set_scanout(Some(super::super::Scanout {
                width,
                height,
                stride: width * 4,
                offset: 0,
            }));
        }
        // SAFETY: the region is the test's, longer than the picture and page-aligned, and the
        // words are atomic: the GPU reads them as they change, as it reads a guest's scanout.
        let pixels = unsafe {
            let words = region.base().cast::<AtomicU32>();
            std::slice::from_raw_parts(words, width as usize * height as usize)
        };
        let presented = Arc::new(Presented::<RtPlatform>::default());
        let window = Window::new(config, 0, reims_vgpu_window::handle::title(0));
        window.offered_mode(mode.0, mode.1);
        let made = entry::run(|| sink(Arc::clone(&platform), &region, &shown, &presented));
        window.attach(made.expect("a sink on rt's device"));
        for _ in 0..400 {
            if window.shown() {
                break;
            }
            window.new_frame();
            std::thread::sleep(Duration::from_millis(50));
        }
        let showed = window.shown();
        if showed {
            held(&window, pixels);
        }
        entry::run(|| window.close());
        showed
    }
}
