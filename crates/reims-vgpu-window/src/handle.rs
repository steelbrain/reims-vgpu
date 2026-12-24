//! [`Window`]: a display's window as the display holds it, its [`title`], and the [`FrameSink`]
//! it draws through.
//!
//! A `Window` is `Send` and `Sync`, and holds no AppKit or SDL object: the display's callbacks
//! tell it what the guest did from the display thread, and its last reference may go on any
//! thread. Its AppKit side (the `NSWindow`, its view and layer, the cursor) lives on the main
//! thread and is released there (`shell`); the render thread's reference to the layer, in the
//! window's surface, is taken back and released there too. On Linux SDL's window lives on the UI
//! thread (`sdl::shell`), and goes once the render thread has let its swapchain go. [`Window::close`] is its end: from then on no
//! callback of the host's is called, and the window closes on the UI thread (the main thread on
//! macOS, the library's `reims-vgpu.ui` on Linux). Nothing in it waits for the UI thread, for its
//! render thread or for the GPU.
//!
//! [`Window::attach`] has the OS's side (`native`) open the window: on macOS it starts the
//! window's render thread (`render`), starts the application once per process (`app`) and posts
//! the window's opening to the main thread; on Linux it starts the window's render thread and
//! posts the opening to the library's UI thread, which SDL runs on (`sdl`). The window opens sized
//! for the guest's mode, else for the first mode the display offers ([`Window::offered_mode`]),
//! which the display tells it before the attach and whenever its modes change. What the guest
//! does later reaches the window's two sides: a new frame wakes the render thread; a mode, a
//! cursor glyph or its visibility is stored here and posted to the UI thread, which resizes
//! the window and lays the view out again, or sets the cursor again. A cursor change posts at
//! most one refresh at a time, which reads the latest state.
//!
//! **The opening's handoff.** What the guest does while the opening is being posted reaches the
//! window either way: the attach marks the opening posted before it posts it, so a mode or a
//! cursor change from then on is posted too. One posted before the opening runs finds no window
//! on the UI thread, and the opening reads the guest's state itself; one posted after it runs
//! behind it. The opening takes the cursor refresh ([`Window::opening`]) before it reads the
//! state, so a refresh that found no window does not keep the next change from posting one.
//!
//! **Who moves the guest's cursor.** The window's pointer events move it, through the host, and
//! over the image the host's cursor takes the guest's glyph, at the host's pointer. The display
//! tells the window each place the guest puts its cursor ([`Window::cursor_at`]); a place where
//! it was (a show or a hide, say) moves nothing, and so does the first. Where the guest moves its
//! cursor with no pointer event of the window's in the [`POINTER_LEADS_FOR`] before, something
//! else moves it: a mouse the host passed through to the guest, which the host's pointer never
//! sees, or the guest placing its own. The window then draws the guest's cursor into its image
//! itself, at the place it was told ([`DrawnCursor`], which the render thread hands the sink with
//! each draw), each change drawing again at most once a refresh of the window's screen, where the
//! guest last put it (`crate::pace`), and the host's cursor is invisible over the image. The
//! window's next pointer event gives the cursor back to the host's pointer. A move the guest
//! reports soon after a pointer event of the window's is the guest following it, however late its
//! report comes within that time.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use reims_vgpu_vulkan::core::platform::os::MonoTime;
use reims_vgpu_vulkan::core::sync::Mutex;

pub use crate::present::FrameSink;

use crate::config::{WindowCallbacks, WindowConfig};
use crate::geometry::Shape;
use crate::native::{self, Surface};
use crate::pace;
use crate::screens::HostScreen;

/// The next window's id.
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// What a window's title starts with.
pub const TITLE: &str = "Reims vGPU";

/// The title of the window of the display on `port`: [`TITLE`], then " (port N)" for a port N
/// other than 0. The display's name is not in it.
pub fn title(port: u64) -> String {
    if port == 0 {
        TITLE.to_owned()
    } else {
        format!("{TITLE} (port {port})")
    }
}

/// A rectangle in a drawable's pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PixelRect {
    /// Pixels from the left.
    pub x: u64,
    /// Pixels from the top.
    pub y: u64,
    /// Pixels wide.
    pub width: u64,
    /// Pixels high.
    pub height: u64,
}

/// Where a frame is drawn in a drawable, as the window's layout decides it
/// (`crate::geometry::Layout::place`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImagePlace {
    /// The drawable's pixels the frame takes.
    pub region: PixelRect,
    /// The frame's columns and rows past the region's right and bottom edges, which are the
    /// drawable's there and cut them off: none, and the whole frame is scaled into the region,
    /// but in a window that fills its screen and is a little short of it
    /// (`crate::geometry::Layout::filling`).
    pub cut: (u64, u64),
}

impl ImagePlace {
    /// The whole frame's rectangle, what is cut off it included.
    pub fn image(self) -> PixelRect {
        PixelRect {
            width: self.region.width.saturating_add(self.cut.0),
            height: self.region.height.saturating_add(self.cut.1),
            ..self.region
        }
    }
}

impl From<PixelRect> for ImagePlace {
    /// A frame scaled whole into `region`.
    fn from(region: PixelRect) -> ImagePlace {
        ImagePlace {
            region,
            cut: (0, 0),
        }
    }
}

/// How long after a pointer event of the window's the guest's cursor moves are taken as following
/// it: a move of the guest's later than that, with none of the window's between, is the guest's
/// own (the module doc). Well past the guest's answer to a move under load, and short enough that
/// a passed-through mouse is followed from its first move once the host's pointer rests.
pub(crate) const POINTER_LEADS_FOR: Duration = Duration::from_secs(1);

/// The guest's side of the window, as the display's callbacks last reported it.
#[derive(Clone, Debug, Default)]
pub(crate) struct GuestState {
    /// The guest's mode, once it has set one.
    pub(crate) mode: Option<(u16, u16)>,
    /// The guest's cursor glyph: width, height, hot spot and RGBA pixels.
    pub(crate) cursor: Option<Arc<Glyph>>,
    /// Whether the guest shows its cursor.
    pub(crate) cursor_visible: bool,
    /// Who moves the guest's cursor.
    pub(crate) lead: CursorLead,
}

impl GuestState {
    /// Whether the host's cursor shows the guest's over the image: while the guest shows its
    /// cursor and the window does not draw it itself.
    pub(crate) fn host_cursor_visible(&self) -> bool {
        self.cursor_visible && !self.lead.guest_leads()
    }
}

/// Who moves the guest's cursor: the window's pointer events, or the guest on its own, and then
/// the window draws the cursor itself (the module doc).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CursorLead {
    /// When the window last sent the host a pointer event, on the monotonic clock.
    pointer_sent: Option<MonoTime>,
    /// The guest moved its cursor on its own, since the window's last pointer event.
    guest_leads: bool,
    /// The guest's cursor position last read, in its mode's pixels.
    at: Option<(u16, u16)>,
}

impl CursorLead {
    /// Whether the guest moves its cursor on its own: the window draws it.
    pub(crate) fn guest_leads(&self) -> bool {
        self.guest_leads
    }

    /// The window sent the host a pointer event at `now`: the host's pointer leads. Whether that
    /// changed who does.
    pub(crate) fn pointer_sent(&mut self, now: MonoTime) -> bool {
        self.pointer_sent = Some(now);
        std::mem::replace(&mut self.guest_leads, false)
    }

    /// A pointer that is not the window's own moved the guest's cursor (a drag in another window
    /// gone past its image's edge, `crate::beyond`): the host's pointer is not over the
    /// image, so the guest leads, and the window draws the cursor. Whether that changed who does.
    pub(crate) fn pointer_beyond(&mut self) -> bool {
        self.pointer_sent = None;
        !std::mem::replace(&mut self.guest_leads, true)
    }

    /// The guest's cursor position last read.
    pub(crate) fn at(&self) -> Option<(u16, u16)> {
        self.at
    }

    /// The guest's cursor was read at `at` at `now`: a move where the position last read was
    /// another, which makes the guest lead unless the window sent a pointer event within
    /// [`POINTER_LEADS_FOR`] before. `None` where it did not move (the first read included);
    /// else whether who leads changed.
    pub(crate) fn guest_at(&mut self, now: MonoTime, at: (u16, u16)) -> Option<bool> {
        if self.at.replace(at).is_none_or(|before| before == at) {
            return None;
        }
        let following = self
            .pointer_sent
            .is_some_and(|sent| now.saturating_duration_since(sent) < POINTER_LEADS_FOR);
        if following || self.guest_leads {
            return Some(false);
        }
        self.guest_leads = true;
        Some(true)
    }
}

/// A cursor glyph, copied from the guest's.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Glyph {
    /// Pixels wide.
    pub width: u32,
    /// Pixels high.
    pub height: u32,
    /// The hot spot, in pixels from the top left.
    pub hot_spot: (u16, u16),
    /// `width * 4` bytes a row, `height` rows, RGBA, the alpha straight. A row the bytes do not
    /// reach is transparent.
    pub rgba: Vec<u8>,
}

/// The guest's cursor as the window draws it into its image, where the guest moves it on its own
/// (the module doc): the sink draws `glyph` over the frame, its hot spot at `at` in `mode`'s
/// pixels, a glyph pixel to a guest pixel as the image scales the mode, clipped to the image.
#[derive(Clone, Debug)]
pub struct DrawnCursor {
    /// The guest's glyph.
    pub glyph: Arc<Glyph>,
    /// The guest's mode, whose pixels `at` is in.
    pub mode: (u16, u16),
    /// The guest's cursor position, as the window last read it.
    pub at: (u16, u16),
}

/// An image the window draws over its frame, a pixel of it to a pixel of the drawable, clipped to
/// the drawable, wherever the frame comes from: on Linux the question a close asks
/// (`native::sdl_thread::question`).
#[derive(Clone, Debug)]
pub struct DrawnOverlay {
    /// Its pixels, opaque or blended over the frame by their alpha; the hot spot is not used.
    pub image: Arc<Glyph>,
    /// Its top left, in the drawable's pixels.
    pub at: (u64, u64),
}

/// What a window posts to its UI thread: `native`'s posts, or a test's.
pub(crate) struct UiPosts {
    /// Starts the window's render thread and posts its opening.
    open: fn(&Arc<Window>),
    /// Posts that the guest of window `id` set a mode.
    guest_mode_changed: fn(u64),
    /// Posts a cursor refresh of window `id`.
    cursor_changed: fn(u64),
    /// Posts that window `id` puts the host's pointer over the guest's pixel `at` of `mode`, where
    /// a drag gone past another window's image's edge ended over its display.
    pointer_dropped: fn(u64, (u16, u16), (u16, u16)),
    /// Posts that why the VM stands changed to window `id`.
    standing_changed: fn(u64),
    /// Posts the close of window `id`.
    close: fn(u64),
}

/// The OS's posts.
static NATIVE_POSTS: UiPosts = UiPosts {
    open: native::open,
    guest_mode_changed: native::guest_mode_changed,
    cursor_changed: native::cursor_changed,
    pointer_dropped: native::pointer_dropped,
    standing_changed: native::standing_changed,
    close: native::close,
};

/// A display's window.
pub struct Window {
    /// The window's id among the process's, which the UI thread keeps its OS side by.
    id: u64,
    /// The display's port: which host screen the window opens on (`screens`).
    port: u64,
    /// The window's title.
    title: String,
    /// The config's `shape`.
    shape: Option<Shape>,
    /// The host's callbacks, until the window's end takes them out.
    callbacks: Mutex<Option<WindowCallbacks>>,
    /// What the guest last reported.
    guest: Mutex<GuestState>,
    /// The first mode the display offers the guest, once it offers one.
    offered: Mutex<Option<(u16, u16)>>,
    /// The host screen the window fills, borderless or, on Linux and Windows, full screen, as the
    /// OS's side last found it ([`Window::filled_screen`]); `None` for a titled window.
    filled: Mutex<Option<HostScreen>>,
    /// The host screen the window is on, titled or borderless, as the OS's side last found it
    /// ([`Window::screen`]); `None` before it has found one.
    on: Mutex<Option<HostScreen>>,
    /// Called at each tell of the window's screen ([`Window::watch_screen`]).
    screen_told: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
    /// What draws the display's frames, once the display exists.
    sink: Mutex<Option<Arc<dyn FrameSink>>>,
    /// Set at the window's end.
    closed: AtomicBool,
    /// Set at the attach: the window has a render thread, and opens on the UI thread.
    attached: AtomicBool,
    /// Set as the opening is about to be posted to the UI thread: what is posted from then on
    /// finds the window open there, or runs before the opening, which reads it itself.
    open_posted: AtomicBool,
    /// A cursor refresh is posted to the UI thread and has not run yet.
    cursor_posted: AtomicBool,
    /// Set while the host's own drag of files runs ([`Window::drag_out`]): the
    /// pointer is OLE's then, so the guest's cursor is not put on it and no
    /// hold locks it.
    drag_active: Arc<AtomicBool>,
    /// How many frames the window was asked to draw ([`Window::new_frame`]).
    frames_asked: AtomicU64,
    /// Set at the window's first frame presented ([`Window::shown`]).
    shown: AtomicBool,
    /// The display's next frame has waited for some seconds ([`Window::await_frame`]).
    awaits_frame: AtomicBool,
    /// Its picture is gone for now ([`Window::picture_gone`]).
    gone: AtomicBool,
    /// What the render thread draws with.
    surface: Surface,
    /// What it posts to the UI thread.
    posts: &'static UiPosts,
}

impl std::fmt::Debug for Window {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Window")
            .field("port", &self.port)
            .field("title", &self.title)
            .field("closed", &self.closed.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl Window {
    /// The window of the display on `port`, titled `title`. It opens at [`Window::attach`];
    /// until then it only records what the guest reports.
    pub fn new(config: WindowConfig, port: u64, title: String) -> Arc<Window> {
        Window::posting_to(config, port, title, &NATIVE_POSTS)
    }

    /// The window of [`Window::new`], posting through `posts`.
    fn posting_to(
        config: WindowConfig,
        port: u64,
        title: String,
        posts: &'static UiPosts,
    ) -> Arc<Window> {
        Arc::new(Window {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            port,
            title,
            shape: config.shape,
            callbacks: Mutex::new(Some(config.callbacks)),
            guest: Mutex::new(GuestState::default()),
            offered: Mutex::new(None),
            filled: Mutex::new(None),
            on: Mutex::new(None),
            screen_told: Mutex::new(None),
            sink: Mutex::new(None),
            closed: AtomicBool::new(false),
            attached: AtomicBool::new(false),
            open_posted: AtomicBool::new(false),
            cursor_posted: AtomicBool::new(false),
            drag_active: Arc::new(AtomicBool::new(false)),
            frames_asked: AtomicU64::new(0),
            shown: AtomicBool::new(false),
            awaits_frame: AtomicBool::new(false),
            gone: AtomicBool::new(false),
            surface: Surface::new(),
            posts,
        })
    }

    /// The display's port.
    pub fn port(&self) -> u64 {
        self.port
    }

    /// The window's title.
    pub fn title(&self) -> &str {
        &self.title
    }

    /// Opens the window over `sink`, the display's: its render thread starts, and the window
    /// opens on the UI thread (on macOS, when the main thread runs its run loop). Does nothing
    /// after the end; a second attach only replaces the sink.
    pub fn attach(self: &Arc<Self>, sink: Arc<dyn FrameSink>) {
        if self.is_closed() {
            return;
        }
        *self.sink.lock() = Some(sink);
        // An end that raced the store may have missed the sink.
        if self.is_closed() {
            drop(self.sink.lock().take());
            return;
        }
        self.open();
    }

    /// Has the OS's side open the window, the first time: its render thread starts, and its
    /// opening is posted to the UI thread, marked posted first (the module doc), so what the
    /// guest does meanwhile is posted too.
    fn open(self: &Arc<Self>) {
        if self.attached.swap(true, Ordering::AcqRel) {
            return;
        }
        crate::awake::window_opened();
        self.open_posted.store(true, Ordering::Release);
        (self.posts.open)(self);
    }

    /// The guest presented a frame: the window draws it.
    pub fn new_frame(&self) {
        self.frames_asked.fetch_add(1, Ordering::Relaxed);
        self.surface.request_draw();
    }

    /// The window's presenter is to look now ([`crate::Presenter::look`]), whether or not the
    /// window draws: a hidden window draws nothing, and its presenter still looks. A draw taken
    /// first answers it, as each draw looks too. Nothing where no presenter looks (macOS).
    pub fn look_now(&self) {
        self.surface.request_look();
    }

    /// How many frames the window was asked to draw ([`Window::new_frame`]) since it was made,
    /// whether it drew each or took several in one draw.
    pub fn frames_asked(&self) -> u64 {
        self.frames_asked.load(Ordering::Relaxed)
    }

    /// Whether the window presented its first frame: from then on it shows the display, where a
    /// window on Wayland is not even mapped before (the host is told so on stderr, `crate::told`).
    pub fn shown(&self) -> bool {
        self.shown.load(Ordering::Acquire)
    }

    /// The render thread presented the window's first frame ([`Window::shown`]).
    pub(crate) fn set_shown(&self) {
        self.shown.store(true, Ordering::Release);
    }

    /// The render thread has had no surface to show the picture on for some seconds (`gone`), or
    /// has one again (`Presenting::is_gone`): the title and the window's hold of the keyboard and
    /// the pointer follow, where it changed.
    pub(crate) fn picture_gone(&self, gone: bool) {
        if self.gone.swap(gone, Ordering::AcqRel) != gone {
            self.standing_changed();
        }
    }

    /// The display's next frame has waited for some seconds for the work that draws it (`waits`), so
    /// the picture stands still, or it waits no more: the title says so and the window's hold of the
    /// keyboard and the pointer goes meanwhile ([`Window::standing_changed`]). From any thread;
    /// waits for nothing, and does nothing where nothing changed.
    pub fn await_frame(&self, waits: bool) {
        if self.awaits_frame.swap(waits, Ordering::AcqRel) != waits {
            self.standing_changed();
        }
    }

    /// Whether the display's next frame has waited for some seconds ([`Window::await_frame`]).
    pub fn awaits_frame(&self) -> bool {
        self.awaits_frame.load(Ordering::Acquire)
    }

    /// Whether the window has no surface to show its picture on for now ([`Window::picture_gone`]).
    fn is_gone(&self) -> bool {
        self.gone.load(Ordering::Acquire)
    }

    /// What the title says after the window's own (`crate::close::window_note`).
    pub(crate) fn title_note(&self) -> &'static str {
        crate::close::window_note(self.is_gone(), self.awaits_frame())
    }

    /// Whether the VM, or this window's picture, stands (`crate::close::still`).
    pub(crate) fn stands(&self) -> bool {
        self.is_gone() || self.awaits_frame() || crate::close::still()
    }

    /// The display offers the guest `width` by `height` first: the window opens sized for it
    /// until the guest sets a mode. It sizes a window that has opened already for nothing.
    pub fn offered_mode(&self, width: u16, height: u16) {
        *self.offered.lock() = Some((width, height));
    }

    /// The guest set a mode `width` by `height`: the image takes its aspect ratio, and the window
    /// keeps its size.
    pub fn guest_mode(&self, width: u16, height: u16) {
        self.guest.lock().mode = Some((width, height));
        if self.is_open() {
            (self.posts.guest_mode_changed)(self.id);
        }
    }

    /// The guest set a cursor glyph: `rgba` holds `height` rows of `width * 4` bytes. A cursor
    /// the window draws is drawn again.
    pub fn cursor_glyph(&self, width: u32, height: u32, hot_spot: (u16, u16), rgba: &[u8]) {
        let drawn = {
            let mut guest = self.guest.lock();
            guest.cursor = Some(Arc::new(Glyph {
                width,
                height,
                hot_spot,
                rgba: rgba.to_vec(),
            }));
            guest.lead.guest_leads()
        };
        self.post_cursor_refresh();
        if drawn {
            self.surface.request_cursor_draw();
        }
    }

    /// The guest showed (`true`) or hid its cursor. A cursor the window draws is drawn again.
    pub fn cursor_show(&self, show: bool) {
        let drawn = {
            let mut guest = self.guest.lock();
            if guest.cursor_visible != show {
                log::debug!(
                    "the guest {} its cursor",
                    if show { "shows" } else { "hides" }
                );
            }
            guest.cursor_visible = show;
            guest.lead.guest_leads()
        };
        self.post_cursor_refresh();
        if drawn {
            self.surface.request_cursor_draw();
        }
    }

    /// The guest put its cursor's hot spot at `at`, in its mode's pixels (a display's move of the
    /// guest's cursor): where it moved, with no pointer event of the window's in the
    /// [`POINTER_LEADS_FOR`] before, the window draws the guest's cursor there, and hides the
    /// host's over the image (the module doc). Each move then draws again, at most once a refresh
    /// of the window's screen (`crate::pace`).
    pub fn cursor_at(&self, at: (u16, u16)) {
        let (changed, drawn) = {
            let mut guest = self.guest.lock();
            let Some(changed) = guest.lead.guest_at(native::now(), at) else {
                return;
            };
            (changed, guest.lead.guest_leads())
        };
        if changed {
            log::debug!("the guest moves its cursor on its own: the window draws it");
            self.post_cursor_refresh();
        }
        if drawn {
            self.surface.request_cursor_draw();
        }
    }

    /// A drag gone past an image's edge onto the guest's desktop is over this
    /// window's display at (`x`, `y`) of a `width` by `height` mode, with the `BUTTON_*`
    /// `buttons` held (`crate::beyond`, [`crate::PointerBeyond`]): the host's pointer callback
    /// gets it, while the window lives, as from the window's own pointer. The host's pointer is
    /// not over the image (it is held, hidden, over the window it left, or over this one's edge),
    /// so the window draws the guest's cursor where the guest puts it (the module doc) until its
    /// own pointer moves it again. On the UI thread, as a callback.
    pub fn pointer_from_beyond(&self, x: u16, y: u16, width: u16, height: u16, buttons: u32) {
        let Some(pointer) = self.callbacks().and_then(|callbacks| callbacks.pointer) else {
            return;
        };
        if self.guest.lock().lead.pointer_beyond() {
            log::debug!("a pointer from beyond moves the guest's cursor: the window draws it");
            self.post_cursor_refresh();
            self.surface.request_draw();
        }
        pointer(x, y, width, height, buttons);
    }

    /// A drag gone past an image's edge onto the guest's desktop ended, its last button up, with
    /// the guest's cursor over this window's display at (`x`, `y`) of a `width` by `height` mode
    /// (`crate::beyond`, [`crate::PointerBeyond::dropped`]): the window puts the host's pointer
    /// over that pixel of its image, where its OS lets it (`crate::beyond`'s module doc), so that
    /// the host's pointer and the guest's cursor agree. The window the drag left let the host's
    /// pointer go where it was held, moving it nowhere ([`crate::beyond::Hold::Free`]), on the
    /// same UI thread, before this runs. Posted to the UI thread; nothing while the window is not
    /// open.
    pub fn pointer_dropped_from_beyond(&self, x: u16, y: u16, width: u16, height: u16) {
        if self.is_open() && width > 0 && height > 0 {
            (self.posts.pointer_dropped)(self.id, (x, y), (width, height));
        }
    }

    /// Starts the host's drag of `paths`, files of the host's (a staged copy of the guest's),
    /// out of this window: a drop target reads them as any other local file. Nothing while the
    /// window is not open, or for an empty list. `generation` is the drag-out request's
    /// generation, written back with the drag's result. The OS's host drag source runs on this
    /// thread (Windows OLE in `native/windows/drag.rs`; a Linux source plugs into `native`).
    pub fn drag_out(&self, generation: u64, paths: Vec<std::path::PathBuf>) {
        if !self.is_open() || paths.is_empty() {
            return;
        }
        self.drag_active.store(true, Ordering::Release);
        crate::native::drag_out(generation, paths, Arc::clone(&self.drag_active));
    }

    /// Whether the host's own drag of files runs ([`Window::drag_out`]): the pointer is OLE's
    /// until its drop, and the guest's cursor must not be put on it, nor locked.
    pub fn drag_active(&self) -> bool {
        self.drag_active.load(Ordering::Acquire)
    }

    /// Why the VM stands changed, as [`vm_disk_full`](crate::vm_disk_full),
    /// [`vm_failed`](crate::vm_failed), [`vm_saving`](crate::vm_saving),
    /// [`vm_resetting`](crate::vm_resetting) or [`Window::await_frame`] was told: the window's title
    /// and its hold of the keyboard and the pointer follow, and the person is told while the VM is
    /// stopped for want of room or for good. Posted to the UI thread; nothing while the window is
    /// not open.
    pub fn standing_changed(&self) {
        if self.is_open() {
            (self.posts.standing_changed)(self.id);
        }
    }

    /// Posts a cursor refresh to the UI thread, unless one is posted and has not run yet: it
    /// reads the latest glyph and visibility when it runs.
    fn post_cursor_refresh(&self) {
        if self.is_open() && !self.cursor_posted.swap(true, Ordering::AcqRel) {
            (self.posts.cursor_changed)(self.id);
        }
    }

    /// The window's end: no callback of the host's runs after it returns, other than one
    /// already running on the UI thread, and the window closes there. Its render thread ends
    /// by itself. Waits for nothing. Later calls do nothing.
    pub fn close(&self) {
        if self.closed.swap(true, Ordering::AcqRel) {
            return;
        }
        let callbacks = self.callbacks.lock().take();
        let sink = self.sink.lock().take();
        self.surface.close();
        if self.attached.load(Ordering::Acquire) {
            crate::awake::window_ended();
            (self.posts.close)(self.id);
        }
        drop((callbacks, sink));
    }

    /// Whether the window has ended.
    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    /// Whether the window's opening is posted, or about to be, and the window has not ended:
    /// what is posted to the UI thread now runs after the opening and finds the window open, or
    /// before it, finding no window, when the opening reads what it would have told.
    fn is_open(&self) -> bool {
        self.open_posted.load(Ordering::Acquire) && !self.is_closed()
    }

    /// The first mode the display offers, once it offers one.
    pub fn offered(&self) -> Option<(u16, u16)> {
        *self.offered.lock()
    }

    /// The shape the window keeps, where it keeps one (`WindowConfig::shape`).
    pub fn shape(&self) -> Option<Shape> {
        self.shape
    }

    /// The host screen the window fills where it is borderless or, on Linux and Windows, full
    /// screen, as the OS's side last found it: at its opening, as it goes full screen, and each
    /// time the screens change or it moves to another screen. The other rates it lists are those
    /// the display offers its guest below its own; `None` for a titled window, whose display
    /// offers the rate of its screen ([`Window::screen`]) alone, and before a borderless one
    /// opens.
    pub fn filled_screen(&self) -> Option<HostScreen> {
        self.filled.lock().clone()
    }

    /// The host screen the window is on, titled or borderless, as the OS's side last found it
    /// ([`Window::is_on`]): its rate is the one the display offers its guest first. `None`
    /// before the OS's side has told one, or where it found none it knows: the display then
    /// offers the rate of the screen it opens on, which it was told at its make
    /// ([`Window::screen_refresh`]).
    pub fn screen(&self) -> Option<HostScreen> {
        self.on.lock().clone()
    }

    /// The OS's side found the window, borderless or full screen, filling `screen` (or no screen
    /// it knows), as it tells at a borderless window's opening, as a window goes full screen and
    /// when the window fills another screen; a test of the display stands in for it. The window
    /// is on that screen ([`Window::screen`]).
    pub fn fills(&self, screen: Option<HostScreen>) {
        self.found(screen.clone(), screen);
    }

    /// The OS's side found the titled window on `screen` (or on no screen it knows), which it does
    /// not fill, as it tells where the window system says the window is on another screen, where
    /// the screens change and as the window leaves full screen, and on SDL's side at the opening,
    /// of the screen it opens for; at no other time, and from no place of the window's it works
    /// out. A test of the display stands in for it. The display offers its guest that screen's
    /// rate alone from then on.
    pub fn is_on(&self, screen: Option<HostScreen>) {
        self.found(screen, None);
    }

    /// The OS's side found the window on the screen `screen` and filling `filled`: the display
    /// looks again at what it offers its guest ([`Window::watch_screen`]), and the guest's
    /// cursor's changes are drawn at most once a refresh of the screen (`crate::pace`).
    fn found(&self, screen: Option<HostScreen>, filled: Option<HostScreen>) {
        *self.filled.lock() = filled;
        let mut on = self.on.lock();
        if let Some(s) = &screen {
            self.surface.set_refresh(pace::refresh_of(s.refresh_hz));
        }
        *on = screen;
        drop(on);
        let told = self.screen_told.lock().clone();
        if let Some(told) = told {
            told();
        }
    }

    /// Has `told` called at each tell of the window's screen by the OS's side
    /// ([`Window::is_on`], [`Window::fills`]), once the screen is stored: what the display offers
    /// its guest follows that screen ([`Window::screen`], [`Window::filled_screen`]), so the
    /// display looks again. In place of one given before.
    pub fn watch_screen(&self, told: Arc<dyn Fn() + Send + Sync>) {
        *self.screen_told.lock() = Some(told);
    }

    /// The display was told the window's screen runs at `mhz` thousandths of a hertz (the screen
    /// it opens on): the guest's cursor's changes are drawn at most once a refresh of it
    /// (`crate::pace`), until the OS's side finds the window on a screen ([`Window::is_on`]),
    /// whose rate it takes; where it has found one already, that screen's rate stays.
    pub fn screen_refresh(&self, mhz: u32) {
        let on = self.on.lock();
        if on.is_none() {
            self.surface
                .set_refresh(pace::refresh_of(f64::from(mhz) / 1000.0));
        }
    }
}

/// What the window's backend reads of it.
impl Window {
    /// The window's id among the process's.
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// The host's callbacks, while the window lives.
    pub(crate) fn callbacks(&self) -> Option<WindowCallbacks> {
        self.callbacks.lock().clone()
    }

    /// Hands each of `events`, in order, to `send` with the host's callbacks, while the window
    /// lives: the window's end ([`Window::close`]) drops the events not yet sent, so no callback
    /// of the host's starts after the end has returned, but the one the UI thread was making.
    /// Nothing is sent after the end.
    pub(crate) fn send_each<E>(&self, events: Vec<E>, mut send: impl FnMut(&WindowCallbacks, E)) {
        if events.is_empty() {
            return;
        }
        let Some(callbacks) = self.callbacks() else {
            return;
        };
        for event in events {
            if self.is_closed() {
                return;
            }
            send(&callbacks, event);
        }
    }

    /// The window is about to send the host a pointer event, which moves the guest's cursor: the
    /// host's pointer leads it again, and a cursor the window drew goes (the module doc). On the
    /// UI thread, as the event's callback.
    pub(crate) fn pointer_sent(&self) {
        if self.guest.lock().lead.pointer_sent(native::now()) {
            log::debug!("the window moves the guest's cursor: the host's cursor shows it again");
            self.post_cursor_refresh();
            self.surface.request_draw();
        }
    }

    /// The cursor the render thread has the sink draw into the image: the guest's, where the
    /// guest moves it on its own and shows it, once it has a glyph and a mode; else none. Public
    /// for the display's tests, which check what the window draws from the guest's cursor.
    pub fn drawn_cursor(&self) -> Option<DrawnCursor> {
        let guest = self.guest.lock();
        if !(guest.lead.guest_leads() && guest.cursor_visible) {
            return None;
        }
        Some(DrawnCursor {
            glyph: Arc::clone(guest.cursor.as_ref()?),
            mode: guest.mode?,
            at: guest.lead.at()?,
        })
    }

    /// The guest's cursor's hot spot, in its mode's pixels, where the guest shows it on the
    /// window's display.
    pub(crate) fn shown_cursor_at(&self) -> Option<(u16, u16)> {
        let guest = self.guest.lock();
        guest.cursor_visible.then(|| guest.lead.at()).flatten()
    }

    /// What the guest last reported.
    pub(crate) fn guest(&self) -> GuestState {
        self.guest.lock().clone()
    }

    /// The guest's mode, once it has set one.
    pub(crate) fn mode(&self) -> Option<(u16, u16)> {
        self.guest.lock().mode
    }

    /// The sink, copied out of its lock, until the window's end.
    pub(crate) fn sink(&self) -> Option<Arc<dyn FrameSink>> {
        self.sink.lock().clone()
    }

    /// Gives the window `sink`, with no opening of its own.
    #[cfg(all(test, any(target_os = "linux", target_os = "windows")))]
    pub(crate) fn give_sink(&self, sink: Arc<dyn FrameSink>) {
        *self.sink.lock() = Some(sink);
    }

    /// What the render thread draws with.
    pub(crate) fn surface(&self) -> &Surface {
        &self.surface
    }

    /// A posted cursor refresh runs: a later change posts another.
    pub(crate) fn take_cursor_refresh(&self) {
        self.cursor_posted.store(false, Ordering::Release);
    }

    /// The UI thread runs the window's opening, before the window opens there and reads the
    /// guest's state: the opening is a cursor refresh too, so a refresh posted before it, which
    /// found no window, does not keep a later change from posting one (the module doc).
    pub(crate) fn opening(&self) {
        self.take_cursor_refresh();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// "Reims vGPU", then the port when it is not 0
    #[test]
    fn a_window_s_title_is_reims_vgpu_and_its_port() {
        assert_eq!(title(0), "Reims vGPU");
        assert_eq!(title(1), "Reims vGPU (port 1)");
        assert_eq!(title(7), "Reims vGPU (port 7)");
    }

    /// The screen a window is on is the one the OS's side last told, titled or borderless: a
    /// titled window's ([`Window::is_on`]) is no screen it fills, a borderless one's
    /// ([`Window::fills`]) is both, one that left full screen fills none, and no screen found
    /// leaves it on none
    #[test]
    fn a_window_is_on_the_screen_its_os_last_told() {
        let screen = |id, refresh_hz| HostScreen {
            id,
            pixels: (3840, 2160),
            scale: 2.0,
            refresh_hz,
            rates_hz: vec![refresh_hz],
        };
        let window = Window::new(WindowConfig::default(), 0, title(0));
        assert_eq!((window.screen(), window.filled_screen()), (None, None));
        window.screen_refresh(60_000);
        assert_eq!(window.screen(), None, "the make's rate is no screen found");
        window.is_on(Some(screen(1, 120.0)));
        assert_eq!(window.screen(), Some(screen(1, 120.0)));
        assert_eq!(window.filled_screen(), None, "a titled window fills none");
        window.is_on(Some(screen(2, 60.0)));
        assert_eq!(window.screen(), Some(screen(2, 60.0)));
        window.fills(Some(screen(1, 120.0)));
        assert_eq!(window.screen(), Some(screen(1, 120.0)));
        assert_eq!(window.filled_screen(), Some(screen(1, 120.0)));
        window.is_on(Some(screen(1, 120.0)));
        assert_eq!(window.screen(), Some(screen(1, 120.0)));
        assert_eq!(window.filled_screen(), None, "titled again, it fills none");
        window.fills(None);
        assert_eq!((window.screen(), window.filled_screen()), (None, None));
    }

    /// Events go to the host's callbacks in order while the window lives; its end, inside the
    /// callback of one of them, drops the rest, and after it nothing is sent
    #[test]
    fn nothing_is_sent_after_the_window_s_end() {
        let window = Window::new(WindowConfig::default(), 0, title(0));
        let mut sent = Vec::new();
        window.send_each(vec![1, 2], |_, event| sent.push(event));
        assert_eq!(sent, [1, 2]);
        window.send_each(vec![3, 4, 5], |_, event| {
            sent.push(event);
            window.close();
        });
        assert_eq!(sent, [1, 2, 3]);
        window.send_each(vec![6], |_, event| sent.push(event));
        assert_eq!(sent, [1, 2, 3]);
    }

    /// What the display thread does, in a test.
    type Act = Box<dyn FnOnce()>;

    /// Work posted to a test's UI thread.
    enum Job {
        Open(std::sync::Weak<Window>),
        Mode(u64),
        Cursor(u64),
        Dropped(u64, (u16, u16), (u16, u16)),
    }

    /// A test's UI thread: what is posted to it, run when the test says, and what the window
    /// open there last read of the guest, as the shells read it.
    #[derive(Default)]
    struct FakeUi {
        /// What is posted and has not run.
        jobs: std::collections::VecDeque<Job>,
        /// The window open there.
        open: Option<Arc<Window>>,
        /// The guest's mode as the window last read it.
        mode: Option<(u16, u16)>,
        /// The guest's cursor glyph as the window last read it.
        cursor: Option<Arc<Glyph>>,
        /// Where the open window was asked to put the host's pointer after a drop, in order.
        dropped: Vec<((u16, u16), (u16, u16))>,
        /// What the display thread does while the opening is posted: before it is queued, and
        /// once the UI thread has run it, before the attach returns.
        meanwhile: Option<(Act, Act)>,
    }

    thread_local! {
        static UI: std::cell::RefCell<FakeUi> = std::cell::RefCell::default();
    }

    /// Runs what is posted to the test's UI thread, in order, as the shells would.
    fn run_ui() {
        while let Some(job) = UI.with(|ui| ui.borrow_mut().jobs.pop_front()) {
            let open = UI.with(|ui| ui.borrow().open.clone());
            let open = |id| open.filter(|w| w.id() == id);
            match job {
                Job::Open(window) => {
                    let Some(window) = window.upgrade() else {
                        continue;
                    };
                    window.opening();
                    let (mode, cursor) = (window.mode(), window.guest().cursor);
                    UI.with(|ui| {
                        let mut ui = ui.borrow_mut();
                        (ui.mode, ui.cursor) = (mode, cursor);
                        ui.open = Some(window);
                    });
                }
                Job::Mode(id) => {
                    if let Some(window) = open(id) {
                        UI.with(|ui| ui.borrow_mut().mode = window.mode());
                    }
                }
                Job::Cursor(id) => {
                    if let Some(window) = open(id) {
                        window.take_cursor_refresh();
                        UI.with(|ui| ui.borrow_mut().cursor = window.guest().cursor);
                    }
                }
                Job::Dropped(id, at, mode) => {
                    if open(id).is_some() {
                        UI.with(|ui| ui.borrow_mut().dropped.push((at, mode)));
                    }
                }
            }
        }
    }

    fn post(job: Job) {
        UI.with(|ui| ui.borrow_mut().jobs.push_back(job));
    }

    /// The test's posts: the opening runs at once, with the display thread's work around it.
    static TEST_POSTS: UiPosts = UiPosts {
        open: |window| {
            let meanwhile = UI.with(|ui| ui.borrow_mut().meanwhile.take());
            let (before, after) = meanwhile.unzip();
            if let Some(before) = before {
                before();
            }
            post(Job::Open(Arc::downgrade(window)));
            run_ui();
            if let Some(after) = after {
                after();
            }
        },
        guest_mode_changed: |id| post(Job::Mode(id)),
        cursor_changed: |id| post(Job::Cursor(id)),
        pointer_dropped: |id, at, mode| post(Job::Dropped(id, at, mode)),
        standing_changed: |_| {},
        close: |_| {},
    };

    /// A glyph told apart by its width.
    fn glyph(width: u32) -> Glyph {
        Glyph {
            width,
            height: 1,
            hot_spot: (0, 0),
            rgba: vec![0; width as usize * 4],
        }
    }

    /// The guest's state as the open window last read it.
    fn read() -> (Option<(u16, u16)>, Option<u32>) {
        UI.with(|ui| {
            let ui = ui.borrow();
            (ui.mode, ui.cursor.as_ref().map(|g| g.width))
        })
    }

    /// A mode or a cursor the guest sets while the opening is being posted reaches the window:
    /// before it runs, the opening reads it; after, it is posted behind the opening; and a
    /// cursor refresh that ran before the opening, finding no window, leaves the next change
    /// its own refresh
    #[test]
    fn what_the_guest_does_during_the_opening_reaches_the_window() {
        let window = Window::posting_to(WindowConfig::default(), 0, title(0), &TEST_POSTS);
        let set = |window: &Arc<Window>, mode: (u16, u16), cursor: u32| {
            let g = glyph(cursor);
            window.cursor_glyph(g.width, g.height, g.hot_spot, &g.rgba);
            window.guest_mode(mode.0, mode.1);
        };
        let (before, after) = (Arc::clone(&window), Arc::clone(&window));
        UI.with(|ui| {
            ui.borrow_mut().meanwhile = Some((
                Box::new(move || set(&before, (800, 600), 1)),
                Box::new(move || set(&after, (1280, 800), 2)),
            ));
        });
        window.open();
        run_ui();
        assert_eq!(read(), (Some((1280, 800)), Some(2)));
        set(&window, (1024, 768), 3);
        run_ui();
        assert_eq!(read(), (Some((1024, 768)), Some(3)));
        window.close();
    }

    /// A window whose picture is gone, or whose display's next frame waits, stands on its own, and
    /// goes on once neither holds
    #[test]
    fn a_window_stands_while_its_own_picture_does() {
        let window = Window::posting_to(WindowConfig::default(), 0, title(0), &TEST_POSTS);
        assert!(!window.stands());
        window.picture_gone(true);
        assert!(window.stands());
        window.await_frame(true);
        window.picture_gone(false);
        assert!(window.stands());
        window.await_frame(false);
        assert!(!window.stands());
    }

    /// A drag's drop over the window's display is posted to its UI thread, there to put the host's
    /// pointer over the guest's pixel, only while the window is open and for a mode with pixels
    #[test]
    fn a_drop_from_beyond_is_posted_to_the_open_window_alone() {
        let window = Window::posting_to(WindowConfig::default(), 7, title(7), &TEST_POSTS);
        let dropped = || UI.with(|ui| std::mem::take(&mut ui.borrow_mut().dropped));
        window.pointer_dropped_from_beyond(3, 4, 1920, 1080);
        run_ui();
        assert!(dropped().is_empty(), "not open yet");
        window.open();
        run_ui();
        window.pointer_dropped_from_beyond(0, 500, 1920, 1080);
        window.pointer_dropped_from_beyond(1, 1, 0, 1080);
        run_ui();
        assert_eq!(dropped(), [((0, 500), (1920, 1080))]);
        window.close();
        window.pointer_dropped_from_beyond(5, 6, 1920, 1080);
        run_ui();
        assert!(dropped().is_empty(), "closed");
    }

    /// The guest leads its cursor when it moves it with no pointer event of the window's in the
    /// time before; a move soon after one is the guest following it; the window's next pointer
    /// event leads again. The first position read and a read of the same position are no moves.
    /// Each move's answer says whether who leads changed
    #[test]
    fn the_guest_leads_its_cursor_when_nothing_of_the_window_s_moved_it() {
        let t0 = MonoTime::from_nanos(1_000);
        let mut lead = CursorLead::default();
        assert_eq!(
            lead.guest_at(t0, (5, 5)),
            None,
            "the first read moves nothing"
        );
        assert_eq!(lead.guest_at(t0, (5, 5)), None, "nor does the same place");
        assert!(!lead.guest_leads());
        assert_eq!(
            lead.guest_at(t0, (6, 5)),
            Some(true),
            "no pointer event yet: the guest's own"
        );
        let later = t0.saturating_add(POINTER_LEADS_FOR);
        assert_eq!(lead.guest_at(later, (7, 5)), Some(false));
        assert!(lead.guest_leads() && lead.at() == Some((7, 5)));
        let t1 = t0.saturating_add(2 * POINTER_LEADS_FOR);
        assert!(lead.pointer_sent(t1), "the window's pointer leads again");
        assert!(!lead.guest_leads() && !lead.pointer_sent(t1));
        let soon = t1.saturating_add(POINTER_LEADS_FOR - Duration::from_millis(1));
        assert_eq!(
            lead.guest_at(soon, (8, 5)),
            Some(false),
            "the guest following the pointer"
        );
        assert!(!lead.guest_leads());
        let idle = t1.saturating_add(2 * POINTER_LEADS_FOR);
        assert_eq!(
            lead.guest_at(idle, (8, 5)),
            None,
            "a place that moves nothing"
        );
        assert!(!lead.guest_leads());
        assert_eq!(
            lead.guest_at(idle, (9, 5)),
            Some(true),
            "the guest's own again"
        );
        assert!(lead.guest_leads());
    }

    /// While the guest moves its cursor on its own, the window draws it, with its glyph, in the
    /// guest's mode, and the host's cursor is invisible over the image; a hidden guest cursor is
    /// drawn by neither; the window's pointer event gives it back to the host's cursor
    #[test]
    fn a_cursor_the_guest_moves_on_its_own_is_the_window_s_to_draw() {
        let window = Window::new(WindowConfig::default(), 0, title(0));
        let g = glyph(4);
        window.cursor_show(true);
        window.cursor_at((10, 20));
        window.cursor_at((11, 20));
        assert!(window.drawn_cursor().is_none(), "no glyph or mode yet");
        window.cursor_glyph(g.width, g.height, g.hot_spot, &g.rgba);
        window.guest_mode(800, 600);
        let drawn = window.drawn_cursor().unwrap();
        assert_eq!((*drawn.glyph).clone(), g);
        assert_eq!((drawn.mode, drawn.at), ((800, 600), (11, 20)));
        assert!(!window.guest().host_cursor_visible());
        window.cursor_show(false);
        assert!(window.drawn_cursor().is_none());
        assert!(!window.guest().host_cursor_visible());
        window.cursor_show(true);
        window.pointer_sent();
        assert!(window.drawn_cursor().is_none());
        assert!(window.guest().host_cursor_visible());
        window.cursor_at((12, 20));
        assert!(
            window.drawn_cursor().is_none(),
            "the guest following the pointer"
        );
        window.close();
    }

    /// A drag gone past another window's image's edge goes to this window's host
    /// callback while the window lives, and the window draws the guest's cursor there, as the
    /// host's pointer is not over its image; its own pointer event gives the cursor back to the
    /// host's
    #[test]
    fn a_pointer_from_beyond_reaches_the_host_and_the_window_draws_the_cursor() {
        let sent = Arc::new(Mutex::new(Vec::new()));
        let into = Arc::clone(&sent);
        let mut config = WindowConfig::default();
        config.callbacks.pointer = Some(Arc::new(move |x, y, w, h, buttons| {
            into.lock().push((x, y, w, h, buttons));
        }));
        let window = Window::new(config, 1, title(1));
        let g = glyph(4);
        window.cursor_glyph(g.width, g.height, g.hot_spot, &g.rgba);
        window.guest_mode(1920, 1080);
        window.cursor_show(true);
        window.cursor_at((10, 20));
        window.pointer_sent();
        assert!(window.drawn_cursor().is_none(), "the host's pointer leads");
        window.pointer_from_beyond(0, 500, 1920, 1080, crate::BUTTON_LEFT);
        assert_eq!(*sent.lock(), [(0, 500, 1920, 1080, crate::BUTTON_LEFT)]);
        assert_eq!(window.drawn_cursor().unwrap().at, (10, 20));
        window.cursor_at((1, 500));
        assert_eq!(window.drawn_cursor().unwrap().at, (1, 500));
        window.pointer_sent();
        assert!(
            window.drawn_cursor().is_none(),
            "its own pointer leads again"
        );
        window.close();
        window.pointer_from_beyond(2, 500, 1920, 1080, 0);
        assert_eq!(sent.lock().len(), 1, "nothing after the end");
    }
}
