//! Which screens a window shows on through Direct3D on Windows, by their rate ([`ScreenRate`]):
//! where the GPU's driver copies a Vulkan window's frames (`super::direct_window`), those that
//! refresh at 60 Hz or less. On a faster one, and on one whose rate Windows does not tell, the
//! window stays with Vulkan's swapchain, whatever the GPU and its driver are.
//!
//! **Why the rate decides.** What Direct3D's way gains is **measured** at 60 Hz alone, on one GPU
//! (`super::direct_window`'s table). Two people whose pointer and desktop had been smooth said they
//! no longer were with the first build that had that way, one of them with a window that fills a
//! 120 Hz screen, smooth while the guest drew 120 frames a second. That the way is the cause is
//! **inferred**, and measured nowhere: a flip-model swapchain that covers the screen can leave the
//! compositor for the screen itself, and a screen of variable refresh then refreshes as the window
//! presents, which over a still desktop is seldom, the host's pointer with it. Until the way is measured on a fast screen, with the desktop still and only the pointer
//! moving, a window on one keeps Vulkan's swapchain.
//!
//! **When Windows is asked.** At a presenter's making, and then at the next draw after the window
//! was told of anew ([`ScreenRate::moved`], [`ScreenRate::changed`]): never at a draw for its own
//! sake. A window that moved or changed its size is asked for its screen alone, and the rate is
//! read again only where that is another. The screen is Windows' own answer, the one most of the
//! window lies on, so a window goes from one way to the other once as it crosses.

use std::sync::atomic::{AtomicU8, Ordering};

use crate::core::sync::Mutex;

/// The fastest screen, in Hz, that a window shows on through Direct3D: 60 Hz, with room for what a
/// screen of 60 Hz names its rate (59.94, 60.3).
const FASTEST: f64 = 61.0;

/// Windows tells a screen's own default rate, which is none, as 0 or 1 Hz.
const NO_RATE: f64 = 1.0;

/// Whether a window goes through Direct3D: the process's windows may, as the GPU's driver `copies`
/// a Vulkan window's frames, and the window's screen refreshes `hz` times a second, known and no
/// more than [`FASTEST`].
fn through_direct3d(copies: bool, hz: Option<f64>) -> bool {
    copies && hz.is_some_and(|hz| hz > NO_RATE && hz <= FASTEST)
}

/// Nothing was told of a window since Windows was last asked about its screen
/// ([`ScreenRate::told`]).
const NOTHING: u8 = 0;

/// It moved or changed its size: it may be on another screen.
const MOVED: u8 = 1;

/// Its screen may run at another rate.
const CHANGED: u8 = 2;

/// A window's screen, as Windows last told it.
#[derive(Clone, Copy, Debug)]
struct Seen {
    /// The screen (its `HMONITOR`).
    screen: usize,
    /// How often it refreshes, in Hz; `None` where Windows does not tell.
    hz: Option<f64>,
}

/// The screen a window is on, and whether its rate lets the window's frames go through Direct3D
/// (the module doc). The window's sink tells it of the window's changes, on any thread and with no
/// wait, and the window's presenter asks it, on the render thread.
#[derive(Debug)]
pub struct ScreenRate {
    /// The most that was told since Windows was last asked: [`NOTHING`], [`MOVED`] or [`CHANGED`].
    told: AtomicU8,
    /// What the render thread knows.
    known: Mutex<Known>,
}

/// What the render thread knows of a window's screen.
#[derive(Debug, Default)]
struct Known {
    /// The window (its `HWND`), 0 before a presenter was made over one ([`ScreenRate::over`]).
    #[cfg(windows)]
    window: usize,
    /// Its screen, once asked for.
    seen: Option<Seen>,
    /// The last answer of a process whose driver copies.
    answered: Option<bool>,
}

impl Default for ScreenRate {
    fn default() -> ScreenRate {
        ScreenRate {
            told: AtomicU8::new(CHANGED),
            known: Mutex::new(Known::default()),
        }
    }
}

impl ScreenRate {
    /// The window moved, or changed its size.
    pub fn moved(&self) {
        self.told.fetch_max(MOVED, Ordering::AcqRel);
    }

    /// The window is on another screen, the host's screens changed, or it is shown again.
    pub fn changed(&self) {
        self.told.fetch_max(CHANGED, Ordering::AcqRel);
    }

    /// Whether the frames of a window go through Direct3D, where the driver `copies` its Vulkan
    /// swapchain's. Only then, and only where the window was told of a change, `screen` is asked
    /// for the screen it is on, and `rate` for the rate of one. A changed answer is logged.
    fn ask(
        &self,
        copies: bool,
        screen: impl FnOnce() -> usize,
        rate: impl FnOnce(usize) -> Option<f64>,
    ) -> bool {
        if !copies {
            return false;
        }
        let mut known = self.known.lock();
        let told = self.told.swap(NOTHING, Ordering::AcqRel);
        if told != NOTHING {
            let now = screen();
            let same = (known.seen).filter(|seen| told < CHANGED && seen.screen == now);
            known.seen = Some(same.unwrap_or_else(|| Seen {
                screen: now,
                hz: rate(now),
            }));
        }
        let hz = known.seen.and_then(|seen| seen.hz);
        let direct = through_direct3d(copies, hz);
        // The first is logged where it is not what the driver's answer alone would be.
        if known.answered.replace(direct).unwrap_or(true) != direct {
            log::info!(target: TARGET, "{}", line(direct, hz));
        }
        direct
    }
}

/// The log target: `super::direct_window`'s, whose way the lines are about.
const TARGET: &str = "reims_vgpu_vulkan::direct_window";

/// What the log says of a window whose way is Direct3D's or not (`direct`), on a screen of `hz`.
fn line(direct: bool, hz: Option<f64>) -> String {
    let way = if direct {
        "Direct3D"
    } else {
        "Vulkan's swapchain"
    };
    match hz {
        Some(hz) => format!(
            "a window's frames go through {way}: its screen runs at {hz} Hz, and Direct3D's way is \
             for 60 Hz and less"
        ),
        None => format!(
            "a window's frames go through {way}: Windows does not tell its screen's rate, and \
             Direct3D's way is for 60 Hz and less"
        ),
    }
}

#[cfg(windows)]
mod asked {
    //! What Windows answers.

    use windows::Win32::Foundation::HWND;
    use windows::Win32::Graphics::Gdi::{
        DEVMODEW, ENUM_CURRENT_SETTINGS, EnumDisplaySettingsW, GetMonitorInfoW, HMONITOR,
        MONITOR_DEFAULTTONEAREST, MONITORINFOEXW, MonitorFromWindow,
    };
    use windows::core::PCWSTR;

    use super::ScreenRate;
    use crate::rt_platform::direct_window::{Route, route};

    impl ScreenRate {
        /// A presenter is made over the window `window` (its `HWND`), none where its window
        /// system names none: Windows is asked about its screen anew.
        pub fn over(&self, window: Option<*mut std::ffi::c_void>) {
            self.known.lock().window = window.map_or(0, <*mut _>::addr);
            self.changed();
        }

        /// Whether the window's frames go through Direct3D: the GPU's driver copies a Vulkan
        /// window's ([`Route::Direct`]), and the window's screen refreshes at 60 Hz or less
        /// (`super`'s module doc). On the window's render thread.
        pub fn through_direct3d(&self) -> bool {
            let window = self.known.lock().window;
            let copies = window != 0 && route() == Route::Direct;
            self.ask(copies, || screen_of(window), rate_of)
        }
    }

    /// The screen that most of the window `window` lies on, the nearest where it lies on none: a
    /// minimised window's is the one it was on.
    pub(super) fn screen_of(window: usize) -> usize {
        let window = HWND(std::ptr::without_provenance_mut(window));
        // SAFETY: a plain query, which takes a handle that names no window too.
        let screen = unsafe { MonitorFromWindow(window, MONITOR_DEFAULTTONEAREST) };
        screen.0.addr()
    }

    /// How often `screen` refreshes in its current mode, in Hz; `None` where Windows does not
    /// tell.
    pub(super) fn rate_of(screen: usize) -> Option<f64> {
        let screen = HMONITOR(std::ptr::without_provenance_mut(screen));
        let mut info = MONITORINFOEXW::default();
        info.monitorInfo.cbSize = u32::try_from(size_of::<MONITORINFOEXW>()).ok()?;
        let mut mode = DEVMODEW {
            dmSize: u16::try_from(size_of::<DEVMODEW>()).ok()?,
            ..DEVMODEW::default()
        };
        // SAFETY: plain queries into live places whose sizes they name: the first takes a
        // `MONITORINFOEXW` as the `MONITORINFO` it begins with, and gives the name, ended by a
        // zero, that the second takes.
        let told = unsafe {
            GetMonitorInfoW(screen, (&raw mut info).cast()).as_bool()
                && EnumDisplaySettingsW(
                    PCWSTR(info.szDevice.as_ptr()),
                    ENUM_CURRENT_SETTINGS,
                    &raw mut mode,
                )
                .as_bool()
        };
        let hz = f64::from(mode.dmDisplayFrequency);
        (told && hz > super::NO_RATE).then_some(hz)
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    /// A window goes through Direct3D on a screen of 60 Hz or less alone, and only where the
    /// driver copies a Vulkan window's frames: on a faster screen, and on one whose rate is not
    /// known, it stays with Vulkan's swapchain.
    #[test]
    fn a_window_goes_through_direct3d_on_a_screen_of_60_hz_or_less_alone() {
        for hz in [23.976, 24.0, 30.0, 50.0, 59.0, 59.94, 60.0, 60.3] {
            assert!(through_direct3d(true, Some(hz)), "{hz}");
            assert!(!through_direct3d(false, Some(hz)), "{hz}");
        }
        for hz in [75.0, 90.0, 100.0, 119.88, 120.0, 144.0, 165.0, 240.0] {
            assert!(!through_direct3d(true, Some(hz)), "{hz}");
        }
        // Unknown: not told, or told as a screen's own default.
        for hz in [None, Some(0.0), Some(1.0), Some(f64::NAN)] {
            assert!(!through_direct3d(true, hz), "{hz:?}");
        }
    }

    /// A window's screens, numbered from 0 with their rates, and how often each was asked for.
    #[derive(Default)]
    struct Screens {
        rates: Cell<[f64; 2]>,
        on: Cell<usize>,
        /// The asks for the window's screen, and for a screen's rate.
        asks: Cell<(u32, u32)>,
    }

    impl Screens {
        /// The answer of `window` now.
        fn direct(&self, window: &ScreenRate) -> bool {
            let count = |screens, rates| {
                let (s, r) = self.asks.get();
                self.asks.set((s + screens, r + rates));
            };
            let screen = || {
                count(1, 0);
                self.on.get()
            };
            window.ask(true, screen, |screen| {
                count(0, 1);
                self.rates.get().get(screen).copied()
            })
        }
    }

    /// Windows is asked at the first draw and after a change alone, for the rate only on another
    /// screen or where the rate may have changed, and the window's way follows: to a fast screen
    /// and back, and as its screen changes its rate. Each change is told once.
    #[test]
    fn a_window_follows_its_screen_with_no_ask_at_a_draw() {
        let logs = crate::core::testkit::logs::capture();
        let told = || {
            (logs.take().into_iter())
                .filter(|(_, target, _)| target == TARGET)
                .map(|(_, _, line)| line)
                .collect::<Vec<_>>()
        };
        let screens = Screens::default();
        screens.rates.set([60.0, 120.0]);
        let window = ScreenRate::default();
        // Nothing is asked where the driver flips.
        assert!(!window.ask(false, || unreachable!(), |_| unreachable!()));
        for _ in 0..3 {
            assert!(screens.direct(&window));
        }
        assert_eq!(screens.asks.get(), (1, 1));
        assert!(told().is_empty(), "the driver's answer was told");
        // Moved on the same screen.
        window.moved();
        assert!(screens.direct(&window));
        assert_eq!(screens.asks.get(), (2, 1));
        // To the fast one.
        screens.on.set(1);
        assert!(screens.direct(&window), "no ask without a word of it");
        window.moved();
        for _ in 0..3 {
            assert!(!screens.direct(&window));
        }
        assert_eq!(screens.asks.get(), (3, 2));
        let lines = told();
        assert!(
            matches!(&lines[..], [line] if line.contains("through Vulkan's swapchain: its screen runs at 120 Hz")),
            "{lines:?}"
        );
        // The fast one's rate goes to 60 Hz.
        screens.rates.set([60.0, 60.0]);
        window.moved();
        assert!(!screens.direct(&window), "the rate is not asked for");
        window.changed();
        window.moved();
        assert!(screens.direct(&window));
        assert_eq!(screens.asks.get(), (5, 3));
        let lines = told();
        assert!(
            matches!(&lines[..], [line] if line.contains("through Direct3D: its screen runs at 60 Hz")),
            "{lines:?}"
        );
    }

    /// A window whose screen tells no rate stays with Vulkan's swapchain, which the log says once.
    #[test]
    fn a_window_whose_screen_tells_no_rate_stays_with_the_swapchain() {
        let logs = crate::core::testkit::logs::capture();
        let window = ScreenRate::default();
        for _ in 0..3 {
            window.changed();
            assert!(!window.ask(true, || 7, |_| None));
        }
        let said = (logs.take().into_iter())
            .filter(|(_, target, line)| target == TARGET && line.contains("does not tell"))
            .count();
        assert_eq!(said, 1);
    }

    /// Windows tells the screen of a window and that screen's rate, and nothing of a screen that
    /// is none.
    #[cfg(windows)]
    #[test]
    fn windows_tells_the_rate_of_a_window_s_screen() {
        let window = crate::os::HiddenWindow::new((64, 48));
        let screen = asked::screen_of(window.handle().addr());
        assert_ne!(screen, 0);
        // `None` is an answer too, of a host whose screen has none.
        if let Some(hz) = asked::rate_of(screen) {
            assert!((2.0..=1000.0).contains(&hz), "{hz}");
        }
        assert_eq!(asked::rate_of(0), None);
    }
}
