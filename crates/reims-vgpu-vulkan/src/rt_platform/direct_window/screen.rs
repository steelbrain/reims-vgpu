//! What a window's frames through Direct3D reach the screen by ([`Screen`]), and the thread that
//! shows those drawn ahead of their turn ([`Ahead`]; `super`'s module doc, "A draw ahead of its
//! turn").

use std::os::windows::io::OwnedHandle;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread::JoinHandle;
use std::time::Duration;

use metal2vulkan_runtime as rt;
use windows::Win32::Foundation::{WAIT_OBJECT_0, WAIT_TIMEOUT};
use windows::Win32::Graphics::Direct3D11::{ID3D11DeviceContext4, ID3D11Fence, ID3D11Texture2D};
use windows::Win32::Graphics::DirectComposition::{
    IDCompositionDevice, IDCompositionTarget, IDCompositionVisual,
};
use windows::Win32::Graphics::Dxgi::{DXGI_PRESENT, IDXGISwapChain3};
use windows::Win32::System::Threading::WaitForSingleObject;

use super::{PICTURES, TARGET, WAIT_MS, class, give_up, handle, refused};
use crate::core::long_waits;
use crate::core::platform::Handle as _;
use crate::core::sync::{Condvar, Mutex, MutexGuard};
use crate::core::trace;
use crate::core::work::spawn_driver;
use crate::rt_platform::RtObj;
use crate::rt_platform::device::RtDevice;
use crate::rt_platform::window_times;
use crate::swapchain::{Refused, WAIT_NS};

/// The flip-model swapchain, the composition that shows it over the window, and the turn of its
/// frames: used by the window's render thread, or while frames drawn ahead are to be shown by the
/// thread that shows them ([`Ahead`]), whichever holds its lock.
pub(super) struct Screen {
    /// Direct3D's immediate context, this window's alone.
    pub(super) context: ID3D11DeviceContext4,
    /// Signalled with [`Screen::copied`] after each copy.
    pub(super) fence: ID3D11Fence,
    /// The swapchain.
    pub(super) swapchain: IDXGISwapChain3,
    /// Signalled as the last frame presented no longer waits.
    pub(super) turn: OwnedHandle,
    /// The composition over the window.
    pub(super) composition: IDCompositionDevice,
    /// Its target over the window, which goes with the value.
    pub(super) _target: IDCompositionTarget,
    /// The visual that holds the swapchain.
    pub(super) _visual: IDCompositionVisual,
    /// The composition was put over the window, as the first frame was presented.
    pub(super) over_window: bool,
    /// The copies made.
    pub(super) copied: u64,
    /// The turn was waited for, and no frame presented since.
    pub(super) taken: bool,
}

// SAFETY: Direct3D 11's objects are free-threaded, DXGI's and DirectComposition's too, and the
// immediate context is used by whichever one thread holds the value.
unsafe impl Send for Screen {}

impl Screen {
    /// Waits up to [`WAIT_NS`] for the turn, the last frame presented no longer waiting; whether it
    /// came.
    pub(super) fn turn_came(&mut self) -> Result<bool, Refused> {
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

    /// Copies `shared`, whose draw has ended, into the swapchain's next buffer and presents it, its
    /// turn taken; the first presented puts the composition over the window. The copy's number.
    /// `drawing` is when the wait for its draw began.
    pub(super) fn show(&mut self, shared: &ID3D11Texture2D, drawing: u64) -> Result<u64, Refused> {
        let called = trace::now();
        let presented = self.presented(shared);
        let returned = trace::now();
        if window_times::on() {
            window_times::presented(0, returned.saturating_sub(called));
        }
        if trace::on() {
            let ok = u64::from(presented.is_ok());
            trace::event_at(returned, "winpresent", &[drawing, called, called, ok]);
        }
        presented?;
        self.taken = false;
        Ok(self.copied)
    }

    /// [`Screen::show`]'s calls.
    fn presented(&mut self, shared: &ID3D11Texture2D) -> Result<(), Refused> {
        #[cfg(any(test, feature = "testkit"))]
        if super::FAIL_NEXT.swap(false, Ordering::AcqRel) {
            return Err(Refused("a test's fault".to_owned()));
        }
        self.copied = self.copied.saturating_add(1);
        // SAFETY: the texture and the buffer are of one device, size and format; rt's draw into
        // the texture has ended, and its release to Direct3D with it. The buffer is let go of
        // before any resize.
        unsafe {
            let buffer: ID3D11Texture2D =
                (self.swapchain.GetBuffer(0)).map_err(|e| refused("GetBuffer", &e))?;
            self.context.CopyResource(&buffer, shared);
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

/// How a frame's draw ended ([`drawn`]).
pub(super) enum Ended {
    /// It ran.
    Ran,
    /// It ended without running, which the log says.
    Failed,
    /// rt's device is lost.
    Lost,
}

/// Waits for the end of `command_buffer`, committed on `device`, which drew a frame.
pub(super) fn drawn(device: &RtObj<RtDevice>, command_buffer: &rt::CommandBuffer) -> Ended {
    let long = long_waits::begin();
    let drawn = command_buffer.wait_until_completed();
    long.end("window-drawn");
    if device.is_lost() {
        return Ended::Lost;
    }
    if drawn.is_ok() && command_buffer.status() != rt::CommandBufferStatus::Error {
        return Ended::Ran;
    }
    let kind = match &drawn {
        Ok(()) => "a status of Error".to_owned(),
        Err(e) => class(e),
    };
    log::warn!(
        target: TARGET, kind:% = kind;
        "a window frame ended without running ({drawn:?}): it is drawn again"
    );
    Ended::Failed
}

/// A frame drawn ahead of its turn, committed.
pub(super) struct Drawn {
    /// What draws it.
    pub(super) command_buffer: rt::CommandBuffer,
    /// Direct3D's texture it is drawn into.
    pub(super) shared: ID3D11Texture2D,
    /// Which of the window's textures that is.
    pub(super) at: usize,
    /// When its draw could begin.
    pub(super) began: u64,
}

// SAFETY: Direct3D 11's textures are free-threaded, and rt's command buffers are sent to threads
// everywhere.
unsafe impl Send for Drawn {}

/// What the thread has shown.
#[derive(Default)]
struct Shown {
    /// The frames it is done with, shown or not.
    done: u64,
    /// The number of the last copy of each of the window's textures.
    copies: [u64; PICTURES],
    /// How long the last frame's draw took, until it is asked for.
    spent: Option<u64>,
    /// A frame ended without running, until it is asked for.
    unshown: bool,
    /// A call of Direct3D's failed: nothing is shown any more.
    failed: bool,
}

/// What the render thread and the thread that shows tell each other.
#[derive(Default)]
struct Told {
    shown: Mutex<Shown>,
    /// A frame is done with.
    changed: Condvar,
    /// The window's frames end: a frame whose turn has not come is not shown.
    closing: AtomicBool,
}

/// The thread that shows a window's frames drawn ahead of their turn, each once its draw has ended
/// and its turn has come, in their order: the render thread draws the next one meanwhile. It is
/// started by the first such frame.
pub(super) struct Ahead {
    frames: Option<Sender<Drawn>>,
    thread: Option<JoinHandle<()>>,
    told: Arc<Told>,
    /// The frames handed to it.
    handed: u64,
}

impl Ahead {
    /// The thread, for the frames that `device` draws and `screen` shows.
    pub(super) fn new(
        device: &RtObj<RtDevice>,
        screen: &Arc<Mutex<Screen>>,
    ) -> Result<Ahead, Refused> {
        let told = Arc::new(Told::default());
        let (frames, drawn) = channel();
        let (device, screen, tells) = (device.clone_ref(), Arc::clone(screen), Arc::clone(&told));
        let thread = spawn_driver("reims-vgpu.window-ahead", move || {
            show_all(&device, &screen, &tells, &drawn);
        })
        .map_err(|e| Refused(format!("no thread to show frames: {e}")))?;
        Ok(Ahead {
            frames: Some(frames),
            thread: Some(thread),
            told,
            handed: 0,
        })
    }

    /// Hands it `frame`: its number.
    pub(super) fn hand(&mut self, frame: Drawn) -> u64 {
        self.handed = self.handed.saturating_add(1);
        if let Some(frames) = &self.frames {
            // Its receiver goes with the thread, which ends only with this value.
            let _ = frames.send(frame);
        }
        self.handed
    }

    /// Whether it is done with frame `number`, waited for up to [`WAIT_NS`].
    pub(super) fn done(&self, number: u64) -> bool {
        let mut shown = self.told.shown.lock();
        if shown.done < number {
            let wait = Duration::from_nanos(WAIT_NS);
            let long = long_waits::begin();
            let _ = (self.told.changed).wait_while_for(&mut shown, |s| s.done < number, wait);
            long.end("window-ahead");
        }
        shown.done >= number
    }

    /// Whether it is done with every frame handed to it, waited for up to [`WAIT_NS`].
    pub(super) fn idle(&self) -> bool {
        self.done(self.handed)
    }

    /// The number of the last copy of the window's texture `at`.
    pub(super) fn copy_of(&self, at: usize) -> u64 {
        (self.told.shown.lock().copies.get(at).copied()).unwrap_or(0)
    }

    /// How long the last frame's draw took, where it was not asked since.
    pub(super) fn spent(&self) -> Option<u64> {
        self.told.shown.lock().spent.take()
    }

    /// Whether a call of Direct3D's has failed.
    pub(super) fn failed(&self) -> bool {
        self.told.shown.lock().failed
    }

    /// Whether frames are still to be shown, and whether the window must draw another at once, as
    /// one ended without running or Direct3D failed.
    pub(super) fn look(&self) -> (bool, bool) {
        let mut shown = self.told.shown.lock();
        let unshown = std::mem::take(&mut shown.unshown);
        (shown.done < self.handed, unshown || shown.failed)
    }
}

impl Drop for Ahead {
    /// The thread's end, once the draws handed to it have ended.
    fn drop(&mut self) {
        self.told.closing.store(true, Ordering::Release);
        self.frames = None;
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// How many frames in a row find the one after them drawn as their turn comes before one of them is
/// left out ([`Line`]).
const BEHIND: u32 = 8;

/// Whether the frames drawn ahead stand in line. A guest that draws as fast as the screen refreshes
/// never lets a line end that one late frame began, and each of its frames would show a refresh
/// late from then on: so where [`BEHIND`] in a row found the next one drawn by their own turn, one
/// is left out for that next one.
#[derive(Default)]
struct Line {
    /// The frames in a row whose turn found the next one drawn.
    behind: u32,
}

impl Line {
    /// Whether a frame whose turn has come is left out for the next one, `drawn` already or not.
    fn leaves_out(&mut self, drawn: bool) -> bool {
        self.behind = if drawn {
            self.behind.saturating_add(1)
        } else {
            0
        };
        let out = self.behind >= BEHIND;
        if out {
            self.behind = 0;
        }
        out
    }
}

/// The thread's work: shows each of `frames` until no other can come.
fn show_all(
    device: &RtObj<RtDevice>,
    screen: &Mutex<Screen>,
    told: &Told,
    frames: &Receiver<Drawn>,
) {
    let mut failed = false;
    let mut line = Line::default();
    let mut next = None;
    while let Some(frame) = next.take().or_else(|| frames.recv().ok()) {
        let drawing = trace::now();
        let ended = drawn(device, &frame.command_buffer);
        let drew = trace::now();
        let copy = if failed || !matches!(ended, Ended::Ran) {
            Ok(None)
        } else {
            turn(screen, told, drew).and_then(|screen| {
                let Some(mut screen) = screen else {
                    return Ok(None);
                };
                next = frames.try_recv().ok();
                let newer = (next.as_ref()).is_some_and(|next| {
                    next.command_buffer.status() == rt::CommandBufferStatus::Completed
                });
                if line.leaves_out(newer) {
                    return Ok(None);
                }
                // No frame is shown beside the process's exit. This thread goes on, as the window's
                // end waits for it.
                let Some(_step) = crate::exit_gate::step() else {
                    return Ok(None);
                };
                screen.show(&frame.shared, drawing).map(Some)
            })
        };
        let mut shown = told.shown.lock();
        shown.spent = Some(drew.saturating_sub(frame.began));
        shown.unshown |= matches!(ended, Ended::Failed);
        match copy {
            Ok(Some(copy)) => {
                if let Some(last) = shown.copies.get_mut(frame.at) {
                    *last = copy;
                }
            }
            Ok(None) => {}
            Err(why) => {
                give_up(&why);
                failed = true;
                shown.failed = true;
            }
        }
        shown.done = shown.done.saturating_add(1);
        told.changed.notify_all();
    }
}

/// The turn of a frame whose draw ended at `drew`, waited for: the screen, to show it on, or none
/// where the window's frames end first.
fn turn<'a>(
    screen: &'a Mutex<Screen>,
    told: &Told,
    drew: u64,
) -> Result<Option<MutexGuard<'a, Screen>>, Refused> {
    let mut screen = screen.lock();
    while !screen.taken {
        if told.closing.load(Ordering::Acquire) {
            return Ok(None);
        }
        screen.turn_came()?;
    }
    if window_times::on() {
        window_times::drawn_ahead(trace::now().saturating_sub(drew));
    }
    Ok(Some(screen))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A frame is left out once eight in a row found the next one drawn by their turn, and then the
    /// count begins anew; one whose next is not drawn yet ends a row.
    #[test]
    fn a_line_of_frames_drawn_ahead_loses_one_frame() {
        let mut line = Line::default();
        for _ in 0..2 {
            for frame in 1..=BEHIND {
                assert_eq!(line.leaves_out(true), frame == BEHIND);
            }
        }
        for _ in 1..BEHIND {
            assert!(!line.leaves_out(true));
        }
        assert!(!line.leaves_out(false));
        assert!(!line.leaves_out(true));
    }
}
