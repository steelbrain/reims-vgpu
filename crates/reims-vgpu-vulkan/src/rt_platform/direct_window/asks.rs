//! How the GPU's Vulkan driver shows a window's swapchain, asked of the driver once a process
//! ([`ask`]): by a copy into the window's GDI surface, where the process's windows show through
//! Direct3D instead on a screen of 60 Hz or less (`super::super::screen_rate`), or by a flip, where they stay on Vulkan's.
//!
//! **No answer of Vulkan's says it.** The present modes do not: a driver may offer MAILBOX and
//! copy, and flip with FIFO alone. What a present does says it. Windows composes a window that lies
//! beside every screen too, and gives its picture (`PrintWindow` with `PW_RENDERFULLCONTENT`).
//! There a flipped present is in the picture, whether its swapchain is of the window or of a
//! composition over it, and a copied one is not: GDI clips the copy to the screens. The plain
//! picture (`PrintWindow` without it) is of the window's GDI surface alone, so a driver whose copy
//! landed there all the same is known by that one. **Measured** (2026-12-25, Windows 11 26100):
//! Direct3D 11's two models of swapchain, Intel's Vulkan driver of a UHD 630 (copies), Mesa's over
//! Direct3D 12 (flips, by a composition) and Mesa's on the CPU (copies), each in FIFO, MAILBOX and
//! IMMEDIATE where offered. On a screen the two pictures are the same, and a second flip-model
//! swapchain of the window is refused beside a flipped one of the window alone, so neither of those
//! tells.
//!
//! **The question.** Two windows of [`SIDE`] pixels are opened left of every screen, that take no
//! focus and no place in the taskbar. The first shows [`COLOUR`] through a [`DirectWindow`], which
//! proves both that this route works here, the import of the window's texture among it, and that
//! the pictures can be read: with no screen on they cannot. The second shows it through
//! [`RtSwapchain`], as a display's window does. Where the first's picture has the colour and the
//! second's has not, after twice as many of the compositor's frames as the first's took and
//! [`MORE`], the driver copies.
//!
//! **It delays nothing.** It runs on a thread of its own from the first display's sink on, and
//! until it is answered the windows show through Vulkan's swapchain. Where Direct3D refuses its
//! part, the answer is Vulkan's swapchain. The answer holds for the process and is logged once.
//!
//! **Asked again.** Where the pictures could not be read (no screen is on, the session is locked or
//! on another machine's screen) or [`BOUND`] passed, there is no answer ([`Route::Unread`]), and
//! the windows show through Vulkan's swapchain. The question is then asked again, once each time,
//! as the screen wakes ([`look`], at a window's next draw), and as a window is shown again, gets
//! the keyboard or changes its size ([`again`]).

use std::ffi::c_void;
use std::sync::Once;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use ash::{khr, vk};
use metal2vulkan_runtime as rt;
use windows::Win32::Foundation::{HANDLE, HWND};
use windows::Win32::Graphics::Dwm::DwmFlush;
use windows::Win32::Graphics::Gdi::{
    BI_RGB, BITMAPINFO, BITMAPINFOHEADER, CreateCompatibleDC, CreateDIBSection, DIB_RGB_COLORS,
    DeleteDC, DeleteObject, GdiFlush, HBITMAP, HDC, SelectObject,
};
use windows::Win32::Storage::Xps::{PRINT_WINDOW_FLAGS, PW_CLIENTONLY, PrintWindow};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Power::{
    DEVICE_NOTIFY_SUBSCRIBE_PARAMETERS, POWERBROADCAST_SETTING, PowerSettingRegisterNotification,
};
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DEVICE_NOTIFY_CALLBACK, DestroyWindow, GetSystemMetrics, SM_XVIRTUALSCREEN,
    SM_YVIRTUALSCREEN, SW_SHOWNOACTIVATE, ShowWindow, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_POPUP,
};
use windows::core::{GUID, PCWSTR, w};

use super::{DirectWindow, Route, TARGET, change_route, route, set_route};
use crate::core::platform::Handle as _;
use crate::core::platform::command::CommandBuffer as _;
use crate::core::platform::command::CommandQueue as _;
use crate::core::platform::device::{GpuDevice as _, Owner};
use crate::core::trace;
use crate::core::work::{DRIVER_STACK, spawn_named};
use crate::exit_gate;
use crate::rt_platform::RtObj;
use crate::rt_platform::command::RtCommandBuffer;
use crate::rt_platform::device::RtDevice;
use crate::rt_platform::swapchain::RtSwapchain;
use crate::rt_platform::texture::RtTexture;
use crate::swapchain::{Acquired, Frame, Present, Refused, WSI};

/// The windows' side in pixels.
const SIDE: i32 = 64;

/// What they show: red, green and blue. No window's default has it.
pub(super) const COLOUR: [u8; 3] = [20, 200, 100];

/// How far a channel read may be from [`COLOUR`]'s: a screen in HDR has it rounded.
const NEAR: u8 = 6;

/// `PW_RENDERFULLCONTENT` (`winuser.h`), which the bindings do not name: the picture the
/// compositor has of the window.
const FULL: u32 = 2;

/// How long the question takes at most, in nanoseconds of the monotonic clock. It delays nothing,
/// so the bound is far above what it takes: 0.2 s on an idle host of 6 cores, and 0.9 to 2.6 s with
/// a build on each core (**measured**, Windows 11 26100, UHD 630), where a tight bound had the
/// windows of a process stay on the slower way for good.
const BOUND: u64 = Duration::from_secs(5).as_nanos() as u64;

/// How many of the compositor's frames the first window's picture may take to have the colour.
const FRAMES: u32 = 30;

/// How many of the compositor's frames more than twice the first's the second window's picture has
/// to come: a flip that comes late on a busy host is no copy.
const MORE: u32 = 10;

/// Windows' setting that tells whether the machine's screen is on
/// (`GUID_CONSOLE_DISPLAY_STATE`, `winnt.h`).
static SCREEN: GUID = GUID::from_u128(0x6fe6_9556_704a_47a0_8f24_c28d_936f_da47);

/// What [`SCREEN`] says of a screen that is on; one that is off is 0, a dimmed one 2.
const ON: u32 = 1;

/// The screen came on, and no draw has asked again for it yet.
static WOKE: AtomicBool = AtomicBool::new(false);

/// Why the driver gave no answer.
enum Unanswered {
    /// Direct3D's way does not work here, whatever the driver does.
    Refused(Refused),
    /// What it did could not be read now (the module doc, "Asked again").
    Unread(Refused),
}

/// Asks the driver, on a thread of its own, the first time a process calls it (the module doc);
/// the answer is [`route`]'s.
pub fn ask(device: &RtObj<RtDevice>) {
    if change_route(Route::Unasked, Route::Asking) {
        start(device);
    }
}

/// Asks again where the last answer could not be read (the module doc, "Asked again"): a window
/// was shown again, got the keyboard or changed its size.
pub fn again(device: &RtObj<RtDevice>) {
    if change_route(Route::Unread, Route::Asking) {
        start(device);
    }
}

/// Asks again, at a window's draw, where the screen woke since the last answer that could not be
/// read (the module doc, "Asked again").
pub fn look(device: &RtObj<RtDevice>) {
    if route() == Route::Unread && WOKE.swap(false, Ordering::AcqRel) {
        again(device);
    }
}

/// The question's thread.
fn start(device: &RtObj<RtDevice>) {
    let device = device.clone_ref();
    spawn_named(
        &crate::os::OsThreads::new(),
        "reims-vgpu.window-route",
        DRIVER_STACK,
        move || {
            let Some(_step) = exit_gate::step() else {
                exit_gate::stay()
            };
            answer(&device);
        },
    );
}

/// Asks, sets the process's route by the answer and logs it; an answer that could not be read is
/// logged the first time.
fn answer(device: &RtObj<RtDevice>) {
    static UNREAD: Once = Once::new();
    let began = trace::now();
    let answered = asked(device, began);
    let took = Duration::from_nanos(trace::now().saturating_sub(began)).as_millis();
    let (route, why) = match &answered {
        Ok(true) => (
            Route::Direct,
            "through Direct3D where its screen runs at 60 Hz or less: the GPU's Vulkan driver \
             copies them into the window"
                .to_owned(),
        ),
        Ok(false) => (
            Route::Vulkan,
            "through Vulkan's swapchain: the GPU's driver flips it".to_owned(),
        ),
        Err(Unanswered::Refused(why)) => {
            (Route::Vulkan, format!("through Vulkan's swapchain: {why}"))
        }
        Err(Unanswered::Unread(why)) => {
            UNREAD.call_once(|| {
                watch_screen();
                log::info!(
                    target: TARGET,
                    "a window's frames go to the screen through Vulkan's swapchain for now, and \
                     the driver is asked again as the screen wakes or the window changes: {why} \
                     (asked for {took} ms)"
                );
            });
            set_route(Route::Unread);
            return;
        }
    };
    set_route(route);
    log::info!(
        target: TARGET,
        "a window's frames go to the screen {why} (asked for {took} ms)"
    );
}

/// Has Windows tell the process each time the screen comes on or goes off, for its life. Windows
/// tells the state it is in at once too, so a screen that woke before this is not missed.
fn watch_screen() {
    let told = DEVICE_NOTIFY_SUBSCRIBE_PARAMETERS {
        Callback: Some(screen_told),
        Context: std::ptr::null_mut(),
    };
    let mut registration = std::ptr::null_mut();
    // SAFETY: the setting's name, a callback that lives as long as the process, whose parameters
    // the call copies, and a live place for the registration, which is never ended.
    let made = unsafe {
        PowerSettingRegisterNotification(
            &raw const SCREEN,
            DEVICE_NOTIFY_CALLBACK,
            HANDLE((&raw const told).cast_mut().cast()),
            &raw mut registration,
        )
    };
    if made.is_err() {
        log::info!(target: TARGET, "Windows does not tell when the screen wakes: {made:?}");
    }
}

/// Windows' call of [`watch_screen`]'s, on a thread of its own.
unsafe extern "system" fn screen_told(
    _context: *const c_void,
    _kind: u32,
    setting: *const c_void,
) -> u32 {
    if !setting.is_null() {
        // SAFETY: Windows gives a `POWERBROADCAST_SETTING` of the setting asked for, whose data is
        // a 32-bit word at a multiple of 4.
        let state = unsafe {
            (&raw const (*setting.cast::<POWERBROADCAST_SETTING>()).Data)
                .cast::<u32>()
                .read_unaligned()
        };
        if state == ON {
            WOKE.store(true, Ordering::Release);
        }
    }
    0
}

/// Whether the driver copies (the module doc); why it is not known where a step failed.
fn asked(device: &RtObj<RtDevice>, began: u64) -> Result<bool, Unanswered> {
    let picture = Picture::new().map_err(Unanswered::Unread)?;
    let ours = Aside::new().map_err(Unanswered::Unread)?;
    // SAFETY: the window outlives the value, declared after it, and nothing else is over it.
    let mut direct = unsafe { DirectWindow::new(device, ours.0.0) }.map_err(Unanswered::Refused)?;
    let first = first_direct(device, &mut direct).map_err(Unanswered::Refused)?;
    drop(first);
    read(device, &picture, &ours, began).map_err(Unanswered::Unread)
}

/// The first frame of `direct`, of [`COLOUR`], presented.
fn first_direct(
    device: &RtObj<RtDevice>,
    direct: &mut DirectWindow,
) -> Result<RtObj<RtCommandBuffer>, Refused> {
    match direct.acquire_deferred(SIZE) {
        Acquired::Image(_) => {}
        other => return Err(Refused(format!("Direct3D's first frame: {other:?}"))),
    }
    let drawn = (direct.texture()).ok_or_else(|| Refused("Direct3D's first frame".to_owned()))?;
    let drawn = cleared(device, drawn, |_| true)?;
    if direct.present(&drawn) == Present::Taken {
        Ok(drawn)
    } else {
        Err(Refused("Direct3D's first present".to_owned()))
    }
}

/// Reads the pictures: that of `ours`, whose first frame Direct3D has presented, and then that of a
/// window whose frame goes through Vulkan's swapchain. Whether the driver copies.
fn read(
    device: &RtObj<RtDevice>,
    picture: &Picture,
    ours: &Aside,
    began: u64,
) -> Result<bool, Refused> {
    let in_time = |step: &str| {
        let spent = trace::now().saturating_sub(began);
        if spent < BOUND {
            Ok(())
        } else {
            let ms = Duration::from_nanos(spent).as_millis();
            Err(Refused(format!("{step} took until {ms} ms")))
        }
    };
    let mut frames = 0;
    while !picture.has_colour(ours.0, FULL) {
        frames += 1;
        if frames > FRAMES {
            return Err(Refused(
                "the compositor gives no picture of a window beside the screens".to_owned(),
            ));
        }
        composed()?;
        in_time("Direct3D's window's picture")?;
    }
    let theirs = Aside::new()?;
    // Dropped before the window under it, which is declared before it.
    let mut swapchain = theirs.swapchain(device)?;
    let frame = first_frame(&mut swapchain)?;
    let drawn = (swapchain.texture(frame)).ok_or_else(|| Refused("no drawable".to_owned()))?;
    let drawn = cleared(device, drawn, |made| swapchain.encode_ready(frame, made))?;
    if swapchain.present(frame, &drawn) != Present::Taken {
        return Err(Refused("Vulkan's first present".to_owned()));
    }
    drawn.wait_until_completed();
    in_time("Vulkan's window")?;
    for _ in 0..2 * frames + MORE {
        composed()?;
        in_time("Vulkan's window's picture")?;
        if picture.has_colour(theirs.0, 0) {
            // In the window's own GDI surface: copied there.
            return Ok(true);
        }
        if picture.has_colour(theirs.0, FULL) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The windows' size, as a frame's is asked for.
const SIZE: (u64, u64) = (SIDE as u64, SIDE as u64);

/// Waits for the compositor's next frame.
fn composed() -> Result<(), Refused> {
    // SAFETY: a plain call.
    unsafe { DwmFlush() }.map_err(|e| super::refused("DwmFlush", &e))
}

/// The first image of `swapchain`, tried for as long as a display's window's draw would in a few
/// tries.
fn first_frame(swapchain: &mut RtSwapchain) -> Result<Frame, Refused> {
    for _ in 0..3 {
        match swapchain.acquire(SIZE) {
            Acquired::Image(frame) => return Ok(frame),
            Acquired::Retry => {}
            other => return Err(Refused(format!("Vulkan's first image: {other:?}"))),
        }
    }
    Err(Refused("Vulkan's swapchain gave no image".to_owned()))
}

/// A command buffer that clears `texture` to [`COLOUR`], given to `presents` before its commit.
pub(super) fn cleared(
    device: &RtObj<RtDevice>,
    texture: &RtObj<RtTexture>,
    presents: impl FnOnce(&RtCommandBuffer) -> bool,
) -> Result<RtObj<RtCommandBuffer>, Refused> {
    let none = || Refused("no command buffer".to_owned());
    let queue = device.new_command_queue_for(Owner::Host).ok_or_else(none)?;
    let made = queue.command_buffer().ok_or_else(none)?;
    let mut pass = rt::RenderPassDescriptor::default();
    let [red, green, blue] = COLOUR.map(|c| f64::from(c) / 255.0);
    let attachment = &mut pass.color_attachments[0];
    attachment.texture = Some(texture.rt().clone());
    attachment.load_action = rt::LoadAction::Clear;
    attachment.store_action = rt::StoreAction::Store;
    attachment.clear_color = rt::ClearColor {
        red,
        green,
        blue,
        alpha: 1.0,
    };
    let said = |e: rt::Error| Refused(format!("a window's clear: {}", super::classed(&e)));
    (made.rt().render_command_encoder(&pass).map_err(said)?).end_encoding();
    if !presents(&made) || made.commit().is_err() {
        return Err(Refused("a window's clear: not committed".to_owned()));
    }
    Ok(made)
}

/// A window left of every screen, shown there with no focus and no place in the taskbar, on the
/// thread that makes it and lets it go.
struct Aside(HWND);

impl Aside {
    fn new() -> Result<Aside, Refused> {
        // SAFETY: plain questions; the class is the system's, and the strings are constants.
        unsafe {
            let left = GetSystemMetrics(SM_XVIRTUALSCREEN).saturating_sub(4 * SIDE);
            let top = GetSystemMetrics(SM_YVIRTUALSCREEN);
            let module = GetModuleHandleW(PCWSTR::null())
                .map_err(|e| super::refused("GetModuleHandleW", &e))?;
            let window = CreateWindowExW(
                WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
                w!("STATIC"),
                w!(""),
                WS_POPUP,
                left,
                top,
                SIDE,
                SIDE,
                None,
                None,
                Some(module.into()),
                None,
            )
            .map_err(|e| super::refused("CreateWindowExW", &e))?;
            let _ = ShowWindow(window, SW_SHOWNOACTIVATE);
            Ok(Aside(window))
        }
    }

    /// A swapchain of rt's device over the window, as a display's window has one.
    fn swapchain(&self, device: &RtObj<RtDevice>) -> Result<RtSwapchain, Refused> {
        // SAFETY: asks for the process's own module, which stays loaded.
        let module = unsafe { GetModuleHandleW(PCWSTR::null()) }
            .map_err(|e| super::refused("GetModuleHandleW", &e))?;
        let info = vk::Win32SurfaceCreateInfoKHR::default()
            .hinstance(module.0 as vk::HINSTANCE)
            .hwnd(self.0.0 as vk::HWND);
        let extension = khr::win32_surface::NAME;
        if !(device.instance().extensions().iter()).any(|e| e.as_c_str() == extension) {
            return Err(Refused("the instance makes no window's surface".to_owned()));
        }
        let (entry, instance) = device.instance().raw();
        let surface = {
            let _wsi = WSI.lock();
            let made = khr::win32_surface::Instance::new(entry, instance);
            // SAFETY: a live window, on rt's live instance, which enabled the extension.
            unsafe { made.create_win32_surface(&info, None) }
                .map_err(|e| crate::swapchain::refused("vkCreateWin32SurfaceKHR", e))?
        };
        // SAFETY: the surface just made, of the device's instance, given away.
        unsafe { RtSwapchain::new(device, surface) }
    }
}

impl Drop for Aside {
    fn drop(&mut self) {
        // SAFETY: the window is live and this thread's, and what was made over it is gone.
        let _ = unsafe { DestroyWindow(self.0) };
    }
}

/// A bitmap of a window's size that Windows draws a window's picture into.
struct Picture {
    /// The memory's device context, with the bitmap in it.
    context: HDC,
    /// The bitmap.
    bitmap: HBITMAP,
    /// Its pixels, blue, green, red and one byte more each, the top row first.
    pixels: *mut c_void,
}

impl Picture {
    fn new() -> Result<Picture, Refused> {
        let info = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: SIDE,
                biHeight: -SIDE,
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB.0,
                ..BITMAPINFOHEADER::default()
            },
            ..BITMAPINFO::default()
        };
        let mut pixels = std::ptr::null_mut();
        // SAFETY: a valid header, and a live place for the pixels' address; the bitmap goes into
        // the context, and both are let go of together.
        unsafe {
            let context = CreateCompatibleDC(None);
            if context.is_invalid() {
                return Err(Refused("CreateCompatibleDC made none".to_owned()));
            }
            let made = CreateDIBSection(
                Some(context),
                &raw const info,
                DIB_RGB_COLORS,
                &raw mut pixels,
                None,
                0,
            );
            let bitmap = match made {
                Ok(bitmap) => bitmap,
                Err(e) => {
                    let _ = DeleteDC(context);
                    return Err(super::refused("CreateDIBSection", &e));
                }
            };
            SelectObject(context, bitmap.into());
            Ok(Picture {
                context,
                bitmap,
                pixels,
            })
        }
    }

    /// Whether the middle pixel of `window`'s picture, asked for with `flag` too, is [`COLOUR`].
    fn has_colour(&self, window: HWND, flag: u32) -> bool {
        const WORDS: usize = (SIDE * SIDE) as usize;
        // SAFETY: the bitmap's pixels, live and this value's alone: `WORDS` of 4 bytes. GDI has
        // drawn them once it is flushed.
        let pixel = unsafe {
            std::ptr::write_bytes(self.pixels.cast::<u32>(), 0, WORDS);
            let flags = PRINT_WINDOW_FLAGS(PW_CLIENTONLY.0 | flag);
            let drawn = PrintWindow(window, self.context, flags).as_bool();
            let _ = GdiFlush();
            if !drawn {
                return false;
            }
            (self.pixels.cast::<u32>())
                .add(WORDS / 2 + SIDE as usize / 2)
                .read()
        };
        let [blue, green, red, _] = pixel.to_le_bytes();
        ([red, green, blue].iter().zip(COLOUR)).all(|(&is, asked)| is.abs_diff(asked) <= NEAR)
    }
}

impl Drop for Picture {
    fn drop(&mut self) {
        // SAFETY: both are this value's, and nothing draws into them any more.
        unsafe {
            let _ = DeleteDC(self.context);
            let _ = DeleteObject(self.bitmap.into());
        }
    }
}

#[cfg(test)]
mod tests {
    use windows::Win32::Graphics::Gdi::{MONITOR_DEFAULTTONULL, MonitorFromWindow};
    use windows::Win32::UI::WindowsAndMessaging::GetForegroundWindow;

    use super::*;
    use crate::rt_platform::RtPlatform;

    /// The question's windows lie on no screen and take no focus; and on the GPU the test holds the
    /// driver answers, or the question says why not (a host with no screen on has no picture to
    /// read), within a few seconds however slow the host, and the same each time.
    #[test]
    fn the_driver_is_asked_beside_the_screens_with_no_focus_taken_on_vulkan() {
        // SAFETY: plain questions of Windows'.
        let front = || unsafe { GetForegroundWindow() };
        let before = front();
        let aside = Aside::new().expect("a window");
        // SAFETY: the window is live.
        let on = unsafe { MonitorFromWindow(aside.0, MONITOR_DEFAULTTONULL) };
        assert!(on.is_invalid(), "it lies on a screen");
        assert_ne!(front(), aside.0);
        drop(aside);
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let answers: Vec<Result<bool, String>> = (0..3)
            .map(|_| {
                let began = trace::now();
                let answered = asked(&device, began).map_err(|why| match why {
                    Unanswered::Refused(why) => panic!("Direct3D's way is refused: {why}"),
                    Unanswered::Unread(why) => why.to_string(),
                });
                let took = Duration::from_nanos(trace::now().saturating_sub(began));
                println!("the driver copies: {answered:?}, asked for {took:?}");
                answered
            })
            .collect();
        let known: Vec<bool> = answers
            .iter()
            .filter_map(|a| a.as_ref().ok().copied())
            .collect();
        assert!(known.windows(2).all(|two| two[0] == two[1]), "{answers:?}");
        assert_eq!(front(), before, "the focus moved");
    }

    /// Windows tells that the screen's state is `state`.
    fn told(state: u32) {
        let setting = [0, 0, 0, 0, 4, state];
        // SAFETY: a `POWERBROADCAST_SETTING`'s 24 bytes: the setting, its data's length and it.
        unsafe { screen_told(std::ptr::null(), 0, setting.as_ptr().cast()) };
    }

    /// The driver is asked again, where its last answer could not be read, once for each time the
    /// screen comes on and each time a window is shown or sized, and not as the screen dims or
    /// goes off, nor while it is being asked, nor once it answered.
    #[test]
    fn a_driver_that_could_not_be_read_is_asked_again_as_the_screen_wakes_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let answered = || {
            for _ in 0..1000 {
                if route() != Route::Asking {
                    return route();
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            panic!("no answer in 10 s");
        };
        for known in [Route::Vulkan, Route::Direct, Route::Asking] {
            set_route(known);
            told(ON);
            look(&device);
            again(&device);
            assert_eq!(route(), known);
        }
        WOKE.store(false, Ordering::Release);
        set_route(Route::Unread);
        for state in [0, 2] {
            told(state);
            look(&device);
            assert_eq!(route(), Route::Unread);
        }
        told(ON);
        look(&device);
        assert_ne!(answered(), Route::Unasked);
        set_route(Route::Unread);
        look(&device);
        assert_eq!(route(), Route::Unread, "once for one wake");
        again(&device);
        let last = answered();
        println!("asked again, the answer is {last:?}");
        drop(device);
        drop(platform);
    }
}
