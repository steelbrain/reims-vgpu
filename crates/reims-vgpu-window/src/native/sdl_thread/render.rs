//! A window's render thread, which draws the display's current frame into the window's swapchain
//! when there is something new to show, and what the display's sink gives it
//! ([`FrameSink`](crate::FrameSink)).
//!
//! One thread per window (`reims-vgpu.window`), started when the window attaches. It waits on the
//! [`Surface`] it shares with the window and the UI thread, which says when there is something to
//! draw (`crate::surface`), the window shown again or exposed among it. It draws through a
//! presenter the sink makes over the window ([`FrameSink::presenter`](crate::FrameSink::presenter)),
//! which makes the window's Vulkan surface ([`VulkanTarget`]), as `crate::present` says: made at
//! the first draw, tried again after [`RETRY`](crate::present::RETRY) where no image came in time,
//! made again where one ends, and a frame that did not show is drawn again.
//!
//! Over the frame it draws the window's overlay where the window shows one
//! (`Surface::set_overlay`: on Linux the question a close asks, `super::question`), and where
//! the window draws nothing ([`Presenting::is_still`]) it tells the UI thread, once an overlay,
//! that the overlay does not show (`super::sdl::overlay_unshown`). Where its GPU's device was lost
//! after a frame, the UI thread is told that first, once (`super::gpu_lost`).
//!
//! It copies the sink out of the window's lock before asking it, and holds no lock of the window's
//! while it draws.
//!
//! It ends at the window's end (`Surface::close`): it drops its presenter, which destroys the
//! swapchain and the Vulkan surface, and only then posts to the UI thread that SDL's window may go
//! ([`crate::sdl::shell::released`]), so the surface always goes before the window under it.
//! Nothing joins it, and the window's end waits for nothing.
//!
//! **An opening that does not return.** SDL's opening of the window on the UI thread waits for
//! the window system to show it, with no bound of its own: on X11, `X11_ShowWindow` waits for the
//! window manager's `MapNotify` (SDL 3.4.22's `SDL_x11window.c`). KWin on Wayland maps no X window
//! while every screen is off (docs/lessons.md): with a host's one screen off, its
//! session locked and unlocked, XWayland's window was never mapped and the opening never returned
//! (**measured** 2026-12-04, on an RTX 2080 and on the Radeon 780M KWin composites on, potluck
//! jobs 87109, 87121 and 87130), so the UI thread waited to the process's end and
//! the start said nothing. The render thread, which starts before the opening is posted, waits for
//! SDL's window up to `told::OPEN_WAIT` first; where it has not come, it logs so and tells the host
//! (`crate::told`), with both readings, a screen off or a GPU the window system does not show, then
//! waits on as before. Where the host was told that no window opens at all (`crate::told`'s
//! `none`: SDL's video did not start, `super::ui`), no opening is under way, and it says nothing;
//! where SDL could not make the window (`Surface::unmade`), the opening has returned, told so
//! (`super::sdl`), and it says nothing either.

use std::sync::Arc;
use std::time::Duration;

use ash::vk;
use reims_vgpu_vulkan::core::work::{DRIVER_STACK, spawn_named};
use reims_vgpu_vulkan::exit_gate;
use reims_vgpu_vulkan::os::OsThreads;
use sdl3_sys::everything::{SDL_Vulkan_CreateSurface, SDL_Window};

use crate::geometry::Layout;
use crate::handle::{DrawnCursor, DrawnOverlay, Window};
use crate::present::{Presenting, VulkanTarget};
use crate::surface::{self, Next};
use crate::told;

/// SDL's window, as its render thread holds it: only to make the window's Vulkan surface of it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Target(pub(super) *mut SDL_Window);

// SAFETY: SDL's thread makes and destroys the window, and destroys it only once the render thread
// has let its surface go ([`crate::sdl::shell::released`]); the render thread, the only other one
// the target reaches, only has SDL make the window's Vulkan surface of it ([`Target`]'s
// `create_surface`), while the window lives.
unsafe impl Send for Target {}

impl VulkanTarget for Target {
    /// SDL's surface of the window: SDL looks the instance's commands up through the loader it
    /// opened, the same library as the runtime's, so the instance's own look-up is not needed.
    fn create_surface(
        &self,
        _get_instance_proc_addr: vk::PFN_vkGetInstanceProcAddr,
        instance: vk::Instance,
    ) -> Option<vk::SurfaceKHR> {
        let mut surface = vk::SurfaceKHR::null();
        // SAFETY: the window is SDL's, made with `SDL_WINDOW_VULKAN`, and lives until the render
        // thread has posted its end ([`crate::sdl::shell::released`]); SDL only reads it here.
        let made =
            unsafe { SDL_Vulkan_CreateSurface(self.0, instance, std::ptr::null(), &mut surface) };
        if made {
            Some(surface)
        } else {
            log::warn!("SDL made no Vulkan surface: {}", crate::sdl::sdl_error());
            None
        }
    }

    /// The GPU the OS's compositor composites the window on (`super::super::compositor_device`):
    /// on Linux the main device of the dma-buf feedback of SDL's window's Wayland surface, none on
    /// Windows.
    fn compositor_device(&self) -> Option<(u32, u32)> {
        // SAFETY: the window lives while the render thread holds the target (above).
        unsafe { super::super::compositor_device(self.0) }
    }

    /// The handle of SDL's window, none where SDL names none (`super::super::windows::handle_of`).
    #[cfg(target_os = "windows")]
    fn native_window(&self) -> Option<*mut std::ffi::c_void> {
        // SAFETY: the window lives while the render thread holds the target (above). SDL reads a
        // property of it that it sets before the target is given, as its making of the window's
        // Vulkan surface on this thread does (`create_surface`).
        let handle = unsafe { super::super::windows::handle_of(self.0) };
        (!handle.is_null()).then_some(handle)
    }

    /// The plane over SDL's window's Wayland surface (`super::super::direct_plane`), none on X11:
    /// the presenter that holds it is dropped on the render thread before the window's release is
    /// posted ([`run`]), as its Vulkan surface is.
    #[cfg(target_os = "linux")]
    fn direct_plane(&self) -> Option<Box<dyn crate::direct::DirectPlane>> {
        // SAFETY: the window lives while the render thread holds the target (above), and longer
        // than the presenter that holds the plane.
        unsafe { super::super::direct_plane(self.0) }
    }

    /// What the compositor says of the presents over SDL's window's Wayland surface
    /// (`super::super::present_times`), none on X11; dropped with the presenter that holds it, as
    /// the plane is.
    #[cfg(target_os = "linux")]
    fn present_times(&self) -> Option<Box<dyn crate::PresentTimes>> {
        // SAFETY: as the plane's.
        unsafe { super::super::present_times(self.0) }
    }
}

impl surface::Target for Target {
    const LOOKS: bool = true;
}

/// What the window and the UI thread tell the render thread (`crate::surface`).
pub(crate) type Surface = surface::Surface<Target>;

/// Starts `window`'s render thread.
pub(crate) fn start(window: Arc<Window>) {
    spawn_named(
        &OsThreads::new(),
        "reims-vgpu.window",
        // The presenter can be the first to ask for the process's device, which the runtime then
        // makes on this thread: at 512 KiB a device's assembly overflowed the stack, a SIGSEGV in
        // the runtime's `assemble` (**measured** 2026-11-13, an RTX 3090's process making a
        // device on a Radeon 780M).
        DRIVER_STACK,
        move || run(&window),
    );
}

/// The render thread's body: draws until the window's end, then lets its presenter go and posts
/// the window's release to the UI thread.
fn run(window: &Window) {
    let surface = window.surface();
    // SDL's opening waits, with no bound of its own, for the window system to show the window (on
    // X11, `X11_ShowWindow` for the window manager to map it): the host is told, rather than a
    // start that says nothing, unless it was told no window opens at all, where none is under way
    // (the module doc, "An opening that does not return").
    if !surface.opened_within(told::OPEN_WAIT) && told::not_opened(window.port()) {
        log::warn!(
            "window {:?} has not opened in {} s: the window system has not shown it (on X11 under \
             KWin, not while every screen is off), and SDL's opening still waits for it",
            window.title(),
            told::OPEN_WAIT.as_secs()
        );
    }
    let mut target: Option<Target> = None;
    let mut presenting = Presenting::new(window.port());
    let mut retry = None;
    let mut look = None;
    while let Some(next) = surface.next(target.is_none(), retry.take(), look) {
        // A frame, or a look, is a step of the exit gate's: the process's exit waits for the
        // step in progress, and the next one parks the thread for good.
        let Some(_step) = exit_gate::step() else {
            exit_gate::stay()
        };
        let work = match next {
            Next::Draw(work) => work,
            Next::Look => {
                look = looked(&mut presenting, surface);
                continue;
            }
        };
        target = work.target.or(target);
        let Some(target) = &target else {
            continue;
        };
        if presenting.needs_presenter() {
            // The sink is copied out of the window's lock: none is held while it answers.
            let Some(sink) = window.sink() else {
                continue;
            };
            presenting.make(|| sink.presenter(target), || target.compositor_device());
        }
        let cursor = window.drawn_cursor();
        let overlay = surface.overlay();
        if work.hidden {
            presenting.hidden();
        }
        let again = draw(
            &mut presenting,
            &work.layout,
            cursor.as_ref(),
            overlay.as_ref(),
        );
        retry = again.map(|wait| (work.layout, wait));
        look = looked(&mut presenting, surface);
        if presenting.shown() {
            window.set_shown();
        }
        window.picture_gone(presenting.is_gone());
        if presenting.take_loss() {
            super::gpu_lost(window.id());
        }
        #[cfg(target_os = "linux")]
        if presenting.is_still() && surface.tell_unshown() {
            let id = window.id();
            super::ui::post(move || super::sdl::overlay_unshown(id));
        }
    }
    drop(presenting);
    let id = window.id();
    super::ui::post(move || crate::sdl::shell::released(id));
}

/// Has `presenting` look ([`Presenting::look`]), asking `surface` for a draw where the look asks
/// for a frame of the window's own: when to look again.
fn looked(presenting: &mut Presenting, surface: &Surface) -> Option<Duration> {
    let look = presenting.look();
    if look.redraw {
        surface.request_draw();
    }
    look.wake_in
}

/// Has `presenting` draw the frame into `layout`'s drawable, over its pixels, at the scale the
/// guest is told of its screen ([`Layout::screen_scale`]), with `cursor` and `overlay` over it:
/// how long to wait before the draw is made again with none asked for ([`Presenting::draw`]).
fn draw(
    presenting: &mut Presenting,
    layout: &Layout,
    cursor: Option<&DrawnCursor>,
    overlay: Option<&DrawnOverlay>,
) -> Option<Duration> {
    presenting.draw(
        layout.drawable,
        layout.screen_scale,
        layout.place(),
        cursor,
        overlay,
    )
}

/// A target that names no window, for a window's tests.
#[cfg(test)]
pub(crate) fn a_target() -> Target {
    Target(std::ptr::null_mut())
}

#[cfg(test)]
mod tests {
    use reims_vgpu_vulkan::core::sync::Mutex;

    use super::*;
    use crate::handle::ImagePlace;
    use crate::present::{Drawn, Presenter};

    /// The process's device is made and let go on a thread of the render thread's own stack, as
    /// the render thread's presenter can ask for it first: the process's first device, so the
    /// runtime makes it on that thread (a device it made already it hands out again, making
    /// nothing). A host with no Vulkan device makes none, and the thread still ends.
    #[test]
    fn a_device_is_made_on_the_render_threads_stack() {
        let (sent, ended) = std::sync::mpsc::channel();
        spawn_named(
            &OsThreads::new(),
            "reims-vgpu.window",
            DRIVER_STACK,
            move || {
                // The platform's drop waits for its device to be let go of: the device goes first.
                // Both are gone before the test hears of it, as its process may end then.
                let platform = reims_vgpu_vulkan::RtPlatform::new();
                let device = platform.system_default_device();
                let made = device.is_some();
                drop(device);
                drop(platform);
                let _ = sent.send(made);
            },
        );
        assert!(
            ended
                .recv_timeout(std::time::Duration::from_secs(120))
                .is_ok(),
            "the thread ends"
        );
    }

    /// A presenter keeping the scale each draw is told.
    struct Told(Arc<Mutex<Vec<f64>>>);

    impl Presenter for Told {
        fn draw(
            &mut self,
            _drawable: (u64, u64),
            scale: f64,
            _place: ImagePlace,
            _cursor: Option<&DrawnCursor>,
            _overlay: Option<&DrawnOverlay>,
        ) -> Drawn {
            self.0.lock().push(scale);
            Drawn::Presented
        }
    }

    /// The guest is told the scale of its window's screen, from SDL's display scale of the
    /// window (`os::screen_scale`, faked here) through the layout to the draw: a window whose
    /// sizes are pixels (Windows, X11) on a screen at 150% tells 1.5, not its density of 1 (a
    /// user's report), and one whose sizes are points (Wayland) still tells its density
    #[test]
    fn the_guest_is_told_its_screen_s_scale() {
        let wayland = 3841.0 / 1829.0;
        for (density, display_scale, told) in [(1.0, 1.5_f32, 1.5), (wayland, 2.1, wayland)] {
            let layout = crate::sdl::shell::window_layout(
                (1829.0, 1000.0),
                density,
                Some((2560, 1600)),
                None,
                false,
                |d| crate::sdl::units::pixels_per_point(d, display_scale),
            );
            let surface = Surface::new();
            surface.set_target(a_target());
            surface.set_visible(true);
            surface.set_layout(layout);
            let Some(Next::Draw(work)) = surface.next(true, None, None) else {
                panic!("a draw");
            };
            let scales = Arc::new(Mutex::new(Vec::new()));
            let mut presenting = Presenting::default();
            presenting.make(|| Some(Box::new(Told(Arc::clone(&scales)))), || None);
            draw(&mut presenting, &work.layout, None, None);
            assert_eq!(*scales.lock(), [told], "{density} pixels a unit");
        }
    }
}
