//! A display window's frames shown through Direct3D 11 on Windows ([`DirectWindow`]), where the
//! GPU's Vulkan driver shows a window's swapchain by a copy into the window's GDI surface: each
//! of its presents is then drawn once more by the desktop's compositor, and reaches the screen a
//! refresh later than it could.
//!
//! **The route.** rt draws each frame into a Direct3D 11 texture it has imported
//! (`Device::import_d3d11_surface`, on the GPU of the same LUID). Once the draw has ended, Direct3D
//! copies the texture into the next buffer of a flip-model swapchain, which the compositor hands to
//! the screen as it is. A Direct3D 11 swapchain's own buffers are not shared with another API, so
//! the copy stays. **Measured** (2026-12-25, an Intel UHD 630 at 3840x2160 and 60 Hz, a bare window
//! drawn at 60 frames a second; the share of the GPU's 3D engine, and the time from a present to
//! the screen by Windows' own trace):
//!
//! | window | route | the process | the compositor | to the screen |
//! |---|---|---|---|---|
//! | 1920x1080 | Vulkan's swapchain | 11.8 % | 7.1 % | 31.0 ms |
//! | 1920x1080 | this one | 12.1 % | 0 | 15.6 ms |
//! | 3840x2160 | Vulkan's swapchain | 40.0 % | 21.2 % | 31.5 ms |
//! | 3840x2160 | this one | 40.6 % | 0 | 13.8 ms |
//!
//! **Which windows take it** is the driver's answer, never its name ([`route`], [`asks`]): the
//! driver imports the window's texture, and presents a Vulkan swapchain by a copy. A driver that
//! flips keeps Vulkan's swapchain, which this route's copy and wait would only make slower.
//!
//! **Over the window, not in it.** The swapchain is shown by a DirectComposition target over the
//! window (`IDCompositionDevice::CreateTargetForHwnd`), not made of the window: a window that a
//! flip-model swapchain was made of takes no copied present any more, and its Vulkan swapchain
//! would show nothing. The target goes with the [`DirectWindow`], and what the window's own
//! surface shows is seen again. It is put over the window only once the first frame is presented,
//! so nothing shows between the two.
//!
//! **One frame waits at a time** (`SetMaximumFrameLatency(1)`): a draw first waits, as a
//! swapchain's waits for an image, until the last frame presented no longer waits behind the screen
//! (`GetFrameLatencyWaitableObject`). With Direct3D's three frames waiting, a window that covers
//! the screen exactly could stop for seconds as it opened: Windows moved it from the compositor to
//! the screen itself with frames waiting, their GPU work did not end for 4 s, and each `Present`
//! waited 2 s (**measured** on the same host in about half of the starts; in none of 28 with one
//! frame).
//!
//! **A draw ahead of its turn.** Where the guest keeps the GPU full, a window's draw waits behind
//! the guest's own work for most of a refresh, and a frame drawn only once the last one shows
//! misses every other refresh: a guest that drew 51 frames a second at 3840x2160 showed 30
//! (**measured** on the same host). So where the last draw took more than half a refresh from its
//! start to its end ([`behind`]), the next is drawn into a second texture while the last frame
//! still waits, and waits for its turn once it is drawn. A draw that is quicker waits first, so
//! that a frame shows what the guest last presented.
//!
//! **The wait for the draw's end** is on the window's render thread ([`DirectWindow::present`]):
//! Direct3D 11 may use the texture only once rt's command buffers that use it have completed
//! (rt's `import_d3d11_surface`), and rt draws into it again only once Direct3D's copy has ended,
//! which a fence of Direct3D's tells (`ID3D11Fence`), long signalled by the time the last frame no
//! longer waits. The guest waits for neither: its presents are answered as the frame's
//! command buffer completes, by its completed handler (`reims-vgpu`'s `graphics/sink.rs`), and no
//! lock is held in the wait. Nor does a present here hold rt's presenting queue, as Vulkan's does.
//!
//! **Falling back.** Any call that fails, a device of Direct3D's that was removed among them, ends
//! this route for the process ([`give_up`]), said once in the log: the window's presenter ends, and
//! the next one is over Vulkan's swapchain. A lost device of rt's ends every presenter, as
//! `super::swapchain`'s module doc has it ("A lost device").

pub mod asks;

use std::os::windows::io::{AsHandle as _, AsRawHandle as _, FromRawHandle as _, OwnedHandle};
use std::sync::atomic::{AtomicU8, Ordering};

use ash::vk;
use metal2vulkan_runtime as rt;
use windows::Win32::Foundation::{HANDLE, HMODULE, HWND, LUID, WAIT_OBJECT_0, WAIT_TIMEOUT};
use windows::Win32::Graphics::Direct3D::D3D_DRIVER_TYPE_UNKNOWN;
use windows::Win32::Graphics::Direct3D11::{
    D3D11_BIND_RENDER_TARGET, D3D11_BIND_SHADER_RESOURCE, D3D11_CREATE_DEVICE_BGRA_SUPPORT,
    D3D11_FENCE_FLAG_NONE, D3D11_RESOURCE_MISC_SHARED, D3D11_RESOURCE_MISC_SHARED_NTHANDLE,
    D3D11_SDK_VERSION, D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT, D3D11CreateDevice, ID3D11Device,
    ID3D11Device5, ID3D11DeviceContext, ID3D11DeviceContext4, ID3D11Fence, ID3D11Texture2D,
};
use windows::Win32::Graphics::DirectComposition::{
    DCompositionCreateDevice, IDCompositionDevice, IDCompositionTarget, IDCompositionVisual,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_ALPHA_MODE_IGNORE, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SAMPLE_DESC,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, DXGI_PRESENT, DXGI_SCALING_STRETCH,
    DXGI_SHARED_RESOURCE_READ, DXGI_SHARED_RESOURCE_WRITE, DXGI_SWAP_CHAIN_DESC1,
    DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT, DXGI_SWAP_EFFECT_FLIP_DISCARD,
    DXGI_USAGE_RENDER_TARGET_OUTPUT, IDXGIAdapter, IDXGIDevice, IDXGIFactory4, IDXGIResource1,
    IDXGISwapChain3,
};
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::{Interface as _, PCWSTR};

use super::RtObj;
use super::command::RtCommandBuffer;
use super::device::RtDevice;
use super::texture::{self, RtTexture};
use super::unbuilt::{class, classed};
use super::window_times;
use crate::core::long_waits;
use crate::core::platform::Handle as _;
use crate::core::trace;
use crate::swapchain::{Acquired, Early, Frame, Present, Refused, WAIT_NS};

/// The log target.
const TARGET: &str = "reims_vgpu_vulkan::direct_window";

/// The call a frame's texture takes its index for.
const NEXT_DRAWABLE: &str = "nextDrawable";

/// The code of a window that showed through Direct3D and went back to Vulkan's swapchain
/// ([`give_up`]), counted once a process.
pub const GIVEN_UP_CODE: &str = "direct-window-given-up";

/// The swapchain's buffers: one shown, one that waits, and one a frame is copied into.
const BUFFERS: u32 = 3;

/// The frames' format, the first a window's Vulkan swapchain takes too (`crate::swapchain`).
const FORMAT: vk::Format = vk::Format::B8G8R8A8_UNORM;

/// How many waits more a frame drawn ahead of its turn gets for it, each of [`WAIT_NS`].
const TURNS: u32 = 3;

/// How long a wait lasts at most, in milliseconds: [`WAIT_NS`].
const WAIT_MS: u32 = 33;
const _: () = assert!(WAIT_NS == 33_000_000, "WAIT_MS is WAIT_NS");

/// Through what the process's windows show their frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Route {
    /// Nobody asked the driver yet.
    Unasked = 0,
    /// The driver is being asked ([`asks`]): Vulkan's swapchain meanwhile.
    Asking = 1,
    /// Vulkan's swapchain (`super::swapchain`).
    Vulkan = 2,
    /// Direct3D's ([`DirectWindow`]).
    Direct = 3,
    /// The driver was asked, and what it did could not be read ([`asks`], "Asked again"): Vulkan's
    /// swapchain meanwhile.
    Unread = 4,
}

/// The process's [`Route`].
static ROUTE: AtomicU8 = AtomicU8::new(Route::Unasked as u8);

/// The process's route now.
pub fn route() -> Route {
    match ROUTE.load(Ordering::Acquire) {
        1 => Route::Asking,
        2 => Route::Vulkan,
        3 => Route::Direct,
        4 => Route::Unread,
        _ => Route::Unasked,
    }
}

/// Sets the process's route.
fn set_route(route: Route) {
    ROUTE.store(route as u8, Ordering::Release);
}

/// Sets the process's route to `to` where it is `from`, and says whether it was.
fn change_route(from: Route, to: Route) -> bool {
    (ROUTE.compare_exchange(from as u8, to as u8, Ordering::AcqRel, Ordering::Acquire)).is_ok()
}

/// The process's windows show through Vulkan's swapchain from now on, for `why`, which the log
/// says once.
pub fn give_up(why: &Refused) {
    set_route(Route::Vulkan);
    crate::counted_warn!(
        GIVEN_UP_CODE, target: TARGET, kind: why,
        "a window's frames go through Vulkan's swapchain from now on, Direct3D's failed: {why}"
    );
}

/// The next present through Direct3D fails, for a test of what follows.
#[cfg(any(test, feature = "testkit"))]
pub fn fail_next_present() {
    FAIL_NEXT.store(true, Ordering::Release);
}

/// The process's windows show through Direct3D from now on, whatever the driver answered, for a
/// test of a window whose way changes while it is open.
#[cfg(any(test, feature = "testkit"))]
pub fn go_direct() {
    set_route(Route::Direct);
}

/// [`fail_next_present`] was called, and no present has failed for it yet.
#[cfg(any(test, feature = "testkit"))]
static FAIL_NEXT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `call`'s refusal with Windows' `error`.
fn refused(call: &str, error: &windows::core::Error) -> Refused {
    Refused(format!("{call}: {:#010x}", error.code().0))
}

/// The texture the frames are drawn into.
struct Picture {
    /// Its size in pixels.
    size: (u64, u64),
    /// Direct3D's texture.
    shared: ID3D11Texture2D,
    /// rt's texture over it.
    texture: RtObj<RtTexture>,
    /// [`DirectWindow::copied`] as of Direct3D's last copy of it, 0 before the first.
    copied: u64,
}

/// A refresh of a screen whose rate is not known, in nanoseconds.
const REFRESH: u64 = 16_666_667;

/// Whether the next frame is drawn ahead of its turn (the module doc), after one whose draw took
/// `spent` nanoseconds on a screen that refreshes every `refresh`, 0 where that is not known, and
/// was itself drawn ahead or not (`was`): draws near the limit do not go back and forth.
fn behind(was: bool, spent: u64, refresh: u64) -> bool {
    let refresh = if refresh == 0 { REFRESH } else { refresh };
    spent > refresh / if was { 3 } else { 2 }
}

/// A window's frames through Direct3D (the module doc), on the window's render thread.
pub struct DirectWindow {
    /// rt's device, which draws the frames.
    device: RtObj<RtDevice>,
    /// Direct3D's device, on the same GPU.
    d3d: ID3D11Device,
    /// Its immediate context, this window's alone.
    context: ID3D11DeviceContext4,
    /// Signalled with [`DirectWindow::copied`] after each copy.
    fence: ID3D11Fence,
    /// What a wait for the fence sleeps on.
    event: OwnedHandle,
    /// The flip-model swapchain.
    swapchain: IDXGISwapChain3,
    /// Signalled as the last frame presented no longer waits.
    turn: OwnedHandle,
    /// The composition over the window.
    composition: IDCompositionDevice,
    /// Its target over the window, which goes with the value.
    _target: IDCompositionTarget,
    /// The visual that holds the swapchain.
    _visual: IDCompositionVisual,
    /// The composition was put over the window, as the first frame was presented.
    over_window: bool,
    /// The frames' textures, of one size: the first from the first frame on, the second from the
    /// first that is drawn ahead of its turn (the module doc).
    pictures: [Option<Picture>; 2],
    /// Which of them the frame is drawn into.
    at: usize,
    /// The next frame is drawn ahead of its turn ([`behind`]).
    behind: bool,
    /// When the frame's draw could begin, on the monotonic clock.
    began: u64,
    /// How often the window's screen refreshes, in nanoseconds; 0 where that is not known.
    refresh: u64,
    /// The copies made.
    copied: u64,
    /// The turn was waited for, and no frame presented since.
    taken: bool,
    /// A call failed: no frame is drawn any more ([`Acquired::Failed`]).
    ended: bool,
}

// SAFETY: a presenter is made on the window's render thread and used there alone. Direct3D 11's
// device and its objects are free-threaded, DXGI's and DirectComposition's too, and the immediate
// context is used by whichever one thread holds the value.
unsafe impl Send for DirectWindow {}

impl std::fmt::Debug for DirectWindow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DirectWindow")
            .field("size", &self.extent())
            .field("copied", &self.copied)
            .field("ended", &self.ended)
            .finish_non_exhaustive()
    }
}

/// Direct3D's device on the adapter of `luid`, its context and the adapter's factory.
fn open(
    luid: [u8; vk::LUID_SIZE],
) -> Result<(ID3D11Device, ID3D11DeviceContext, IDXGIFactory4), Refused> {
    let [a, b, c, d, e, f, g, h] = luid;
    let luid = LUID {
        LowPart: u32::from_ne_bytes([a, b, c, d]),
        HighPart: i32::from_ne_bytes([e, f, g, h]),
    };
    // SAFETY: plain calls of DXGI's, with a LUID of the GPU's own.
    let (factory, adapter) = unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))
            .map_err(|e| refused("CreateDXGIFactory2", &e))?;
        let adapter: IDXGIAdapter =
            (factory.EnumAdapterByLuid(luid)).map_err(|e| refused("EnumAdapterByLuid", &e))?;
        (factory, adapter)
    };
    let (mut device, mut context) = (None, None);
    // SAFETY: the adapter is live, and the device and context are written to live places.
    unsafe {
        D3D11CreateDevice(
            &adapter,
            D3D_DRIVER_TYPE_UNKNOWN,
            HMODULE::default(),
            D3D11_CREATE_DEVICE_BGRA_SUPPORT,
            None,
            D3D11_SDK_VERSION,
            Some(&raw mut device),
            None,
            Some(&raw mut context),
        )
    }
    .map_err(|e| refused("D3D11CreateDevice", &e))?;
    match (device, context) {
        (Some(device), Some(context)) => Ok((device, context, factory)),
        _ => Err(Refused("D3D11CreateDevice made no device".to_owned())),
    }
}

impl DirectWindow {
    /// The frames of the window `window` (its `HWND`), drawn on `device`. Nothing of the window
    /// changes until the first is presented. Refused where Direct3D or the composition is not
    /// there.
    ///
    /// # Safety
    ///
    /// `window` is a window of this process that lives longer than the value, and no other
    /// [`DirectWindow`] is over it.
    pub unsafe fn new(
        device: &RtObj<RtDevice>,
        window: *mut std::ffi::c_void,
    ) -> Result<DirectWindow, Refused> {
        let luid = (device.host_gpu().luid)
            .ok_or_else(|| Refused("the GPU names no DXGI adapter".to_owned()))?;
        let (d3d, context, factory) = open(luid)?;
        let new = |e| refused("ID3D11Device5", &e);
        let context: ID3D11DeviceContext4 = context.cast().map_err(new)?;
        let five: ID3D11Device5 = d3d.cast().map_err(new)?;
        let mut fence: Option<ID3D11Fence> = None;
        // SAFETY: the fence is written to a live place.
        unsafe { five.CreateFence(0, D3D11_FENCE_FLAG_NONE, &raw mut fence) }
            .map_err(|e| refused("CreateFence", &e))?;
        let fence = fence.ok_or_else(|| Refused("CreateFence made none".to_owned()))?;
        // SAFETY: an event of this process alone, with no name, which the handle then owns.
        let event = unsafe {
            let made = CreateEventW(None, false, false, PCWSTR::null());
            OwnedHandle::from_raw_handle(made.map_err(|e| refused("CreateEventW", &e))?.0)
        };
        let desc = DXGI_SWAP_CHAIN_DESC1 {
            // Its size is the window's from the first frame on.
            Width: 8,
            Height: 8,
            Format: DXGI_FORMAT_B8G8R8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
            BufferCount: BUFFERS,
            // The one scaling a composition's swapchain takes. Its size is the window's, so
            // nothing is scaled.
            Scaling: DXGI_SCALING_STRETCH,
            SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
            AlphaMode: DXGI_ALPHA_MODE_IGNORE,
            Flags: DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT
                .0
                .cast_unsigned(),
            ..DXGI_SWAP_CHAIN_DESC1::default()
        };
        // SAFETY: a valid description, on the live device, with no output to keep to.
        let swapchain =
            unsafe { factory.CreateSwapChainForComposition(&d3d, &raw const desc, None) }
                .and_then(|made| made.cast::<IDXGISwapChain3>())
                .map_err(|e| refused("CreateSwapChainForComposition", &e))?;
        // SAFETY: the swapchain was made with the waitable object's flag, and the handle the call
        // gives is this value's to close.
        let turn = unsafe {
            (swapchain.SetMaximumFrameLatency(1))
                .map_err(|e| refused("SetMaximumFrameLatency", &e))?;
            let turn = swapchain.GetFrameLatencyWaitableObject();
            if turn.is_invalid() {
                return Err(Refused("no frame latency waitable object".to_owned()));
            }
            OwnedHandle::from_raw_handle(turn.0)
        };
        let composed = |e| refused("DirectComposition", &e);
        let dxgi: IDXGIDevice = d3d.cast().map_err(composed)?;
        // SAFETY: the caller's window; the objects are live. Nothing shows before the commit that
        // the first frame makes.
        let (composition, target, visual) = unsafe {
            let composition: IDCompositionDevice =
                DCompositionCreateDevice(&dxgi).map_err(composed)?;
            let target = (composition.CreateTargetForHwnd(HWND(window), true)).map_err(composed)?;
            let visual = composition.CreateVisual().map_err(composed)?;
            visual.SetContent(&swapchain).map_err(composed)?;
            target.SetRoot(&visual).map_err(composed)?;
            (composition, target, visual)
        };
        Ok(DirectWindow {
            device: device.clone_ref(),
            d3d,
            context,
            fence,
            event,
            swapchain,
            turn,
            composition,
            _target: target,
            _visual: visual,
            over_window: false,
            pictures: [None, None],
            at: 0,
            behind: false,
            began: 0,
            refresh: 0,
            copied: 0,
            taken: false,
            ended: false,
        })
    }

    /// The size in pixels of the frames, once one was asked for.
    pub fn extent(&self) -> Option<(u64, u64)> {
        self.picture().map(|p| p.size)
    }

    /// The texture the frame is drawn into, once one was asked for.
    fn picture(&self) -> Option<&Picture> {
        self.pictures.get(self.at).and_then(Option::as_ref)
    }

    /// The window's screen refreshes every `refresh` nanoseconds, 0 where that is not known.
    pub fn set_refresh(&mut self, refresh: u64) {
        self.refresh = refresh;
    }

    /// The route ends for `why`: the answer of the draw that met it.
    fn failed<T>(&mut self, why: &Refused) -> Acquired<T> {
        self.ended = true;
        give_up(why);
        Acquired::Failed
    }

    /// Waits up to [`WAIT_NS`] for the turn, the last frame presented no longer waiting; whether it
    /// came.
    fn turn_came(&mut self) -> Result<bool, Refused> {
        let began = trace::now();
        let long = long_waits::begin();
        // SAFETY: the swapchain's live waitable object.
        let waited = unsafe { WaitForSingleObject(handle(&self.turn), WAIT_MS) };
        long.end("window-take");
        let returned = trace::now();
        if window_times::on() {
            window_times::acquired(returned.saturating_sub(began));
        }
        self.taken = waited == WAIT_OBJECT_0;
        if trace::on() {
            trace::event_at(
                returned,
                "winacquire",
                &[began, began, u64::from(self.taken)],
            );
        }
        match waited {
            WAIT_OBJECT_0 => Ok(true),
            WAIT_TIMEOUT => Ok(false),
            _ => Err(Refused("the frame's turn: no wait".to_owned())),
        }
    }

    /// The texture for a frame of `size` pixels, once the last frame presented no longer waits, up
    /// to [`WAIT_NS`], and Direct3D's copy of it has ended: [`Acquired::Retry`] where that did
    /// not come in time, the turn kept where it came. A frame drawn ahead of its turn has the other
    /// texture at once (the module doc). The answers are a swapchain's
    /// (`super::swapchain::RtSwapchain::acquire_deferred`).
    pub fn acquire_deferred(&mut self, size: (u64, u64)) -> Acquired<Early> {
        if self.device.is_lost() {
            return Acquired::Lost;
        }
        if self.ended {
            return Acquired::Failed;
        }
        if size.0 == 0 || size.1 == 0 {
            return Acquired::Retry;
        }
        let ahead = self.behind && self.extent() == Some(size);
        if !self.taken && !ahead {
            match self.turn_came() {
                Ok(true) => {}
                Ok(false) => return Acquired::Retry,
                Err(why) => return self.failed(&why),
            }
        }
        // The other texture, where the last frame, which still waits, was drawn into this one.
        if ahead && self.picture().is_some_and(|p| p.copied == self.copied) {
            self.at ^= 1;
        }
        let same = self.pictures.iter().flatten().all(|p| p.size == size);
        let used = if same {
            self.picture().map_or(0, |p| p.copied)
        } else {
            self.copied
        };
        match self.copy_ended(used) {
            Ok(true) => {}
            Ok(false) => return Acquired::Retry,
            Err(why) => return self.failed(&why),
        }
        if self.extent() != Some(size)
            && let Err(why) = self.fit(size)
        {
            return self.failed(&why);
        }
        self.began = trace::now();
        Acquired::Image(Early::at(0))
    }

    /// `early`'s frame: its texture is there, as [`DirectWindow::acquire_deferred`] waited for it.
    pub fn wait_ready(&mut self, early: &Early) -> Acquired {
        if self.device.is_lost() {
            Acquired::Lost
        } else if self.ended {
            Acquired::Failed
        } else {
            Acquired::Image(Frame::at(early.index()))
        }
    }

    /// Whether Direct3D's copy that made [`DirectWindow::copied`] `copy` has ended, waited for up
    /// to [`WAIT_NS`].
    fn copy_ended(&self, copy: u64) -> Result<bool, Refused> {
        // SAFETY: the fence is live. A removed device's answers its largest value.
        let done = unsafe { self.fence.GetCompletedValue() };
        if done == u64::MAX {
            return Err(self.removed("ID3D11Fence"));
        }
        if done >= copy {
            return Ok(true);
        }
        // SAFETY: the fence and the event are live; the event resets itself as a wait ends on it.
        // One a wait gave up on may be set by a later copy's end: the value is read again after.
        let waited = unsafe {
            (self.fence.SetEventOnCompletion(copy, handle(&self.event)))
                .map_err(|e| refused("SetEventOnCompletion", &e))?;
            WaitForSingleObject(handle(&self.event), WAIT_MS);
            self.fence.GetCompletedValue()
        };
        if waited == u64::MAX {
            return Err(self.removed("ID3D11Fence"));
        }
        Ok(waited >= copy)
    }

    /// `call`'s refusal where Direct3D's device was removed, with the reason it gives.
    fn removed(&self, call: &str) -> Refused {
        // SAFETY: the device is live, removed or not.
        match unsafe { self.d3d.GetDeviceRemovedReason() } {
            Ok(()) => Refused(format!("{call}: failed with Direct3D's device there")),
            Err(e) => refused(&format!("{call}: Direct3D's device was removed"), &e),
        }
    }

    /// Makes the frame's texture, of `size` pixels, where there is none; where the frames had
    /// another size, the swapchain's buffers are made of this one first. Nothing uses either then,
    /// as the last frame's draw and copy have ended, and the window shows its last frame until the
    /// next is presented.
    fn fit(&mut self, size: (u64, u64)) -> Result<(), Refused> {
        let word = |v: u64| u32::try_from(v).map_err(|_| Refused(format!("a side of {v} pixels")));
        let (width, height) = (word(size.0)?, word(size.1)?);
        if !(self.pictures.iter().flatten()).any(|p| p.size == size) {
            self.pictures = [None, None];
            self.resize(width, height)?;
        }
        let made = self.made(size, (width, height))?;
        if let Some(picture) = self.pictures.get_mut(self.at) {
            *picture = Some(made);
        }
        Ok(())
    }

    /// Makes the swapchain's buffers `width` by `height` pixels.
    fn resize(&self, width: u32, height: u32) -> Result<(), Refused> {
        // SAFETY: the context's state names none of the swapchain's buffers, and no reference to
        // one is held; the flags are those it was made with.
        unsafe {
            self.swapchain.ResizeBuffers(
                BUFFERS,
                width,
                height,
                DXGI_FORMAT_B8G8R8A8_UNORM,
                DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT,
            )
        }
        .map_err(|e| refused("ResizeBuffers", &e))
    }

    /// A texture for frames of `size` pixels, `width` by `height`, that Direct3D and rt share.
    fn made(&self, size: (u64, u64), (width, height): (u32, u32)) -> Result<Picture, Refused> {
        let bind = D3D11_BIND_RENDER_TARGET.0 | D3D11_BIND_SHADER_RESOURCE.0;
        let desc = D3D11_TEXTURE2D_DESC {
            Width: width,
            Height: height,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_B8G8R8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: bind.cast_unsigned(),
            CPUAccessFlags: 0,
            MiscFlags: (D3D11_RESOURCE_MISC_SHARED.0 | D3D11_RESOURCE_MISC_SHARED_NTHANDLE.0)
                .cast_unsigned(),
        };
        let mut shared: Option<ID3D11Texture2D> = None;
        // SAFETY: a valid description, and a live place for the texture.
        unsafe { (self.d3d).CreateTexture2D(&raw const desc, None, Some(&raw mut shared)) }
            .map_err(|e| refused("CreateTexture2D", &e))?;
        let shared = shared.ok_or_else(|| Refused("CreateTexture2D made none".to_owned()))?;
        let access = DXGI_SHARED_RESOURCE_READ.0 | DXGI_SHARED_RESOURCE_WRITE.0;
        // SAFETY: the texture was made to be shared by such a handle, which is this call's to
        // close.
        let named = unsafe {
            let named = (shared.cast::<IDXGIResource1>())
                .and_then(|r| r.CreateSharedHandle(None, access, PCWSTR::null()))
                .map_err(|e| refused("CreateSharedHandle", &e))?;
            OwnedHandle::from_raw_handle(named.0)
        };
        let texture = self.imported(&named, bind.cast_unsigned(), (width, height))?;
        Ok(Picture {
            size,
            shared,
            texture,
            copied: 0,
        })
    }

    /// rt's texture over Direct3D's of `size` pixels, shared as `named` and bound as `bind`: a
    /// window's drawable to the display, with one of the platform's own indices, as a
    /// swapchain's image takes one (`super::swapchain`).
    fn imported(
        &self,
        named: &OwnedHandle,
        bind: u32,
        size: (u32, u32),
    ) -> Result<RtObj<RtTexture>, Refused> {
        let descriptor = texture::drawable_descriptor(FORMAT, size.0, size.1);
        let reached = texture::reaches(descriptor.usage, descriptor.pixel_format);
        let (index, own) = (self.device.index_for(NEXT_DRAWABLE, reached, 0))
            .ok_or_else(|| Refused("no texture index for a drawable".to_owned()))?;
        let plane = rt::D3d11Plane {
            handle: named.as_handle(),
            image_format: descriptor.pixel_format,
            bind_flags: bind,
            descriptor,
            index,
        };
        let made = (self.device.rt().import_d3d11_surface(&[plane]))
            .map_err(|e| Refused(format!("import_d3d11_surface: {}", classed(&e))))
            .and_then(|surface| {
                (surface.planes().first().cloned())
                    .ok_or_else(|| Refused("import_d3d11_surface: no plane".to_owned()))
            });
        match made {
            Ok(plane) => Ok(texture::drawable(&self.device, plane, own)),
            Err(why) => {
                if let Some(own) = own {
                    self.device.indices().give_back(own);
                }
                Err(why)
            }
        }
    }

    /// The texture the frame is drawn into, which a recorded stream makes before its first use, as
    /// a swapchain's.
    pub fn texture(&self) -> Option<&RtObj<RtTexture>> {
        let texture = self.picture().map(|p| &p.texture);
        if let Some(t) = texture {
            crate::recorder::adopt_rt_texture(t);
        }
        texture
    }

    /// Presents the frame `command_buffer` drew, committed: waits for the draw to end (the module
    /// doc, "The wait for the draw's end"), then copies the texture into the swapchain and
    /// presents that. The answers are a swapchain's (`super::swapchain::RtSwapchain::present`).
    pub fn present(&mut self, command_buffer: &RtCommandBuffer) -> Present {
        let raw = command_buffer.rt();
        if matches!(
            raw.status(),
            rt::CommandBufferStatus::NotEnqueued | rt::CommandBufferStatus::Enqueued
        ) {
            // Not committed: the turn is kept for the next draw.
            return Present::Nothing;
        }
        let drawing = trace::now();
        let long = long_waits::begin();
        let drawn = raw.wait_until_completed();
        long.end("window-drawn");
        if self.device.is_lost() {
            return Present::Nothing;
        }
        if drawn.is_err() || raw.status() == rt::CommandBufferStatus::Error {
            let kind = match &drawn {
                Ok(()) => "a status of Error".to_owned(),
                Err(e) => class(e),
            };
            log::warn!(
                target: TARGET, kind:% = kind;
                "a window frame ended without running ({drawn:?}): it is drawn again"
            );
            return Present::Unshown;
        }
        let called = trace::now();
        self.behind = behind(self.behind, called.saturating_sub(self.began), self.refresh);
        let ahead = !self.taken;
        // A frame drawn ahead of its turn: nothing shows where the turn does not come, and the next
        // draw waits for it first.
        let mut tries = 0;
        while !self.taken {
            match self.turn_came() {
                Ok(true) => {}
                Ok(false) if tries < TURNS => tries += 1,
                Ok(false) => {
                    self.behind = false;
                    return Present::Nothing;
                }
                Err(why) => {
                    self.ended = true;
                    give_up(&why);
                    return Present::Unshown;
                }
            }
        }
        let drew = called;
        let called = trace::now();
        if ahead && window_times::on() {
            window_times::drawn_ahead(called.saturating_sub(drew));
        }
        let presented = self.show();
        let returned = trace::now();
        if window_times::on() {
            window_times::presented(0, returned.saturating_sub(called));
        }
        if trace::on() {
            let ok = u64::from(presented.is_ok());
            trace::event_at(returned, "winpresent", &[drawing, called, called, ok]);
        }
        match presented {
            Ok(()) => {
                self.taken = false;
                Present::Taken
            }
            Err(why) => {
                self.ended = true;
                give_up(&why);
                Present::Unshown
            }
        }
    }

    /// Copies the frames' texture into the swapchain's next buffer and presents it; the first
    /// presented puts the composition over the window.
    fn show(&mut self) -> Result<(), Refused> {
        let picture = (self.pictures.get_mut(self.at).and_then(Option::as_mut))
            .ok_or_else(|| Refused("no texture to present".to_owned()))?;
        #[cfg(any(test, feature = "testkit"))]
        if FAIL_NEXT.swap(false, Ordering::AcqRel) {
            return Err(Refused("a test's fault".to_owned()));
        }
        self.copied = self.copied.saturating_add(1);
        picture.copied = self.copied;
        // SAFETY: the texture and the buffer are of one device, size and format; rt's draw into
        // the texture has ended, and its release to Direct3D with it. The buffer is let go of
        // before any resize.
        unsafe {
            let buffer: ID3D11Texture2D =
                (self.swapchain.GetBuffer(0)).map_err(|e| refused("GetBuffer", &e))?;
            self.context.CopyResource(&buffer, &picture.shared);
            (self.context.Signal(&self.fence, self.copied)).map_err(|e| refused("Signal", &e))?;
            // A window that is covered answers so with a success.
            (self.swapchain.Present(1, DXGI_PRESENT(0)).ok())
                .map_err(|e| refused("Present", &e))?;
            if !self.over_window {
                (self.composition.Commit()).map_err(|e| refused("Commit", &e))?;
                self.over_window = true;
            }
        }
        Ok(())
    }
}

impl Drop for DirectWindow {
    /// The end of the frames, on the render thread: the last copy is waited for, so the texture's
    /// memory goes with nothing using it, then rt's texture goes, then Direct3D's objects and the
    /// target over the window.
    fn drop(&mut self) {
        let _ = self.copy_ended(self.copied);
        self.pictures = [None, None];
    }
}

/// `owned`'s handle, as the calls take it.
fn handle(owned: &OwnedHandle) -> HANDLE {
    HANDLE(owned.as_raw_handle())
}

#[cfg(test)]
mod tests {
    use windows::Win32::Graphics::Direct3D11::{
        D3D11_CPU_ACCESS_READ, D3D11_MAP_READ, D3D11_MAPPED_SUBRESOURCE, D3D11_USAGE_STAGING,
    };

    use super::*;
    use crate::os::HiddenWindow;
    use crate::rt_platform::RtPlatform;

    /// The pixels of `window`'s last frame, as Direct3D has them: blue, green, red and alpha.
    fn pixels(window: &DirectWindow) -> Vec<[u8; 4]> {
        let picture = window.picture().expect("a frame's texture");
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        let mut copy: Option<ID3D11Texture2D> = None;
        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        // SAFETY: the texture is live, and nothing draws into it: its frame has ended. The copy
        // is read while it is mapped, its rows `RowPitch` bytes apart.
        unsafe {
            picture.shared.GetDesc(&raw mut desc);
            desc.Usage = D3D11_USAGE_STAGING;
            desc.BindFlags = 0;
            desc.MiscFlags = 0;
            desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ.0.cast_unsigned();
            (window
                .d3d
                .CreateTexture2D(&raw const desc, None, Some(&raw mut copy)))
            .unwrap();
            let copy = copy.unwrap();
            window.context.CopyResource(&copy, &picture.shared);
            (window
                .context
                .Map(&copy, 0, D3D11_MAP_READ, 0, Some(&raw mut mapped)))
            .unwrap();
            let rows = (0..desc.Height as usize).flat_map(|row| {
                let row = mapped
                    .pData
                    .cast::<u8>()
                    .add(row * mapped.RowPitch as usize);
                std::slice::from_raw_parts(row, desc.Width as usize * 4).to_vec()
            });
            let bytes: Vec<u8> = rows.collect();
            window.context.Unmap(&copy, 0);
            bytes.as_chunks::<4>().0.to_vec()
        }
    }

    /// The next frame of `window`, of `size` pixels, taken again while its turn has not come.
    fn take(window: &mut DirectWindow, size: (u64, u64)) {
        for _ in 0..100 {
            match window.acquire_deferred(size) {
                Acquired::Image(early) => {
                    assert!(matches!(window.wait_ready(&early), Acquired::Image(_)));
                    return;
                }
                Acquired::Retry => {}
                ended => panic!("no frame of {size:?}: {ended:?}"),
            }
        }
        panic!("no frame of {size:?} in 100 takes");
    }

    /// The process's route, before a test sets it, and a window's frames on the GPU the test
    /// holds.
    fn over_hidden() -> (RtPlatform, HiddenWindow, DirectWindow) {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        assert!(device.host_gpu().luid.is_some());
        let window = HiddenWindow::new((64, 48));
        // SAFETY: the window outlives the frames, which each test drops first.
        let frames = unsafe { DirectWindow::new(&device, window.handle()) };
        (
            platform,
            window,
            frames.expect("a window's frames through Direct3D"),
        )
    }

    /// A window's frames through Direct3D on the GPU the test holds: each is drawn by rt into the
    /// window's texture, at one size and then another, Windows takes its present, and Direct3D
    /// has the pixels rt drew; a frame that was taken and not drawn is the next draw's, with no
    /// other turn waited for.
    #[test]
    fn a_window_s_frames_go_through_direct3d_on_vulkan() {
        let (platform, _under, mut window) = over_hidden();
        for size in [(64, 48), (64, 48), (64, 48), (80, 40), (80, 40)] {
            take(&mut window, size);
            assert!(window.taken);
            // Taken again, its turn kept.
            take(&mut window, size);
            assert_eq!(window.extent(), Some(size));
            let texture = window.texture().expect("the frame's texture");
            let drawn = asks::cleared(&window.device, texture, |_| true).expect("a clear");
            assert_eq!(window.present(&drawn), Present::Taken, "{size:?}");
            assert!(!window.taken);
            assert!(window.over_window);
            let [red, green, blue] = asks::COLOUR;
            let seen = pixels(&window);
            assert_eq!(seen.len() as u64, size.0 * size.1);
            assert!(
                seen.iter().all(|p| *p == [blue, green, red, 255]),
                "{size:?}: {:?}",
                seen[0]
            );
        }
        drop(window);
        drop(platform);
    }

    /// A frame drawn ahead of its turn has another texture than the last, which still waits, and
    /// its present waits for the turn; the textures take turns, and each frame shows what was drawn
    /// into its own.
    #[test]
    fn a_frame_drawn_ahead_of_its_turn_has_the_other_texture_on_vulkan() {
        let (platform, _under, mut window) = over_hidden();
        let mut taken = Vec::new();
        for frame in 0..6 {
            window.behind = frame > 0;
            take(&mut window, (64, 48));
            assert_eq!(
                window.taken,
                frame == 0,
                "the turn is waited for at the present"
            );
            taken.push(window.at);
            let texture = window.texture().expect("the frame's texture");
            let drawn = asks::cleared(&window.device, texture, |_| true).expect("a clear");
            assert_eq!(window.present(&drawn), Present::Taken, "frame {frame}");
            let [red, green, blue] = asks::COLOUR;
            assert!(
                pixels(&window)
                    .iter()
                    .all(|p| *p == [blue, green, red, 255])
            );
        }
        assert_eq!(taken, [0, 1, 0, 1, 0, 1]);
        // Another size waits first, and makes both textures again.
        window.behind = true;
        take(&mut window, (80, 40));
        assert!(window.taken);
        assert_eq!(window.pictures.iter().flatten().count(), 1);
        drop(window);
        drop(platform);
    }

    /// A draw of more than half a refresh has the next drawn ahead of its turn, until one takes
    /// less than a third; the rate of a screen that tells none is taken for 60 a second.
    #[test]
    fn a_window_draws_ahead_of_its_turn_while_its_draws_take_half_a_refresh() {
        const MS: u64 = 1_000_000;
        for refresh in [0, REFRESH] {
            assert!(!behind(false, 8 * MS, refresh));
            assert!(behind(false, 9 * MS, refresh));
            assert!(behind(true, 6 * MS, refresh));
            assert!(!behind(true, 5 * MS, refresh));
        }
        assert!(behind(false, 3 * MS, REFRESH / 4));
        assert!(!behind(false, 9 * MS, 2 * REFRESH));
    }

    /// Where a call of Direct3D's fails at a frame ([`fail_next_present`]), the frame did not show,
    /// no other is drawn, and the process's windows show through Vulkan's swapchain from then on,
    /// said once in the log and counted.
    #[test]
    fn a_failed_present_sends_the_windows_back_to_the_swapchain_on_vulkan() {
        let (platform, _under, mut window) = over_hidden();
        let logs = crate::core::testkit::logs::capture();
        set_route(Route::Direct);
        take(&mut window, (64, 48));
        let texture = window.texture().expect("the frame's texture");
        let drawn = asks::cleared(&window.device, texture, |_| true).expect("a clear");
        fail_next_present();
        assert_eq!(window.present(&drawn), Present::Unshown);
        drop(drawn);
        assert_eq!(route(), Route::Vulkan);
        assert!(matches!(
            window.acquire_deferred((64, 48)),
            Acquired::Failed
        ));
        assert_eq!(crate::answer::counted(GIVEN_UP_CODE), 1);
        let said = (logs.take().into_iter())
            .filter(|(_, target, line)| {
                target == TARGET && line.contains("Vulkan's swapchain from now on")
            })
            .count();
        assert_eq!(said, 1);
        drop(window);
        drop(platform);
    }
}
