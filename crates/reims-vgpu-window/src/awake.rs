//! The host's screen kept on while the guest plays a video in a window that shows.
//!
//! A person who watches a film touches neither the keyboard nor the mouse, so the host would dim
//! its screen, start its screen saver or lock, as it does for any window. The host sees the
//! guest's hardware decodes, and tells here of each ([`decoded`]). While one came in the last
//! [`PLAYS_FOR`] and a window shows the guest, the window's OS is asked to keep its screen on
//! ([`follow`]); it is let go once the video stops, no window shows (minimized, hidden or fully
//! covered) or the last window ends, and the OS lets go itself where the process ends. Nothing
//! else of the VM's holds the host awake, and nothing here holds off the host's sleep but its
//! screen being on.
//!
//! What it does not see: a video the guest decodes on its CPU, and a call or slides with no
//! hardware decode. What it sees though no person may watch: any video a guest left alone plays,
//! a screen saver of films among them.
//!
//! A decode only notes its time. The first after a pause starts a thread, `reims-vgpu.awake`,
//! that has the UI thread look ([`crate::native::follow_video`]), sleeps until the last decode is
//! [`PLAYS_FOR`] old, has it look again, and ends. The UI thread also looks at each change of
//! what shows. With no window open nothing is started.

use std::cell::Cell;
use std::time::Duration;

use reims_vgpu_vulkan::core::platform::os::MonoTime;
use reims_vgpu_vulkan::core::rt::spawn_named;
use reims_vgpu_vulkan::core::sync::Mutex;
use reims_vgpu_vulkan::os::OsThreads;

use crate::native;

/// How long after its last decode a video still plays: past the pictures a player decodes ahead
/// and a short wait for its network, short enough that a video stopped lets the screen go soon.
pub const PLAYS_FOR: Duration = Duration::from_secs(10);

/// The watching thread's stack: it only sleeps and posts.
const STACK: usize = 256 * 1024;

/// What is known of the guest's video.
struct Video {
    /// When the last decode came, on the monotonic clock.
    last: Option<MonoTime>,
    /// Whether a thread watches for the video's end.
    watched: bool,
    /// The windows opened and not ended.
    windows: usize,
}

/// The process's: its VM's video.
static VIDEO: Mutex<Video> = Mutex::new(Video {
    last: None,
    watched: false,
    windows: 0,
});

impl Video {
    /// How much longer the video plays after `now` with no more decodes; `None` where it does not.
    fn left(&self, now: MonoTime) -> Option<Duration> {
        let since = now.saturating_duration_since(self.last?);
        (since < PLAYS_FOR).then(|| PLAYS_FOR - since)
    }
}

/// The guest had the host decode a picture of a video, from any thread.
pub fn decoded() {
    decoded_at(native::now());
}

/// [`decoded`], at `at`.
fn decoded_at(at: MonoTime) {
    let mut video = VIDEO.lock();
    video.last = Some(at);
    if video.watched || video.windows == 0 {
        return;
    }
    video.watched = true;
    drop(video);
    spawn_named(
        &OsThreads::new(),
        "reims-vgpu.awake",
        STACK,
        Box::new(()),
        watch,
    );
}

/// Whether the guest plays a video now: a decode came in the last [`PLAYS_FOR`].
pub fn plays() -> bool {
    VIDEO.lock().left(native::now()).is_some()
}

/// The watching thread's body (the module doc).
fn watch() {
    native::follow_video();
    loop {
        let mut video = VIDEO.lock();
        let Some(left) = video.left(native::now()) else {
            video.watched = false;
            break;
        };
        drop(video);
        std::thread::sleep(left);
    }
    native::follow_video();
}

/// A window opened.
pub(crate) fn window_opened() {
    VIDEO.lock().windows += 1;
}

/// A window that opened ended.
pub(crate) fn window_ended() {
    let mut video = VIDEO.lock();
    video.windows = video.windows.saturating_sub(1);
}

thread_local! {
    /// Whether the UI thread last asked its OS to keep the screen on.
    static HELD: Cell<bool> = const { Cell::new(false) };
}

/// On the UI thread: keeps the host's screen on, or lets it go, with `keep`, where that changed.
/// `shown` says whether a window shows the guest.
pub(crate) fn follow(shown: impl FnOnce() -> bool, keep: impl FnOnce(bool)) {
    let held = HELD.get();
    let hold = plays() && shown();
    if hold != held {
        HELD.set(hold);
        log::info!(
            target: "reims_vgpu_window",
            "{}",
            if hold {
                "the guest plays a video: the host's screen is kept on"
            } else {
                "the guest's video stopped or no window shows it: the host's screen is let go"
            }
        );
        keep(hold);
    }
}

/// [`decoded`], `ago` back, for a test of what follows it.
#[cfg(test)]
pub(crate) fn decoded_ago(ago: Duration) {
    let ago = u64::try_from(ago.as_nanos()).unwrap();
    decoded_at(MonoTime::from_nanos(
        native::now().as_nanos().saturating_sub(ago),
    ));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A video plays from a decode on for [`PLAYS_FOR`] and no longer, and none plays before the
    /// first
    #[test]
    fn a_video_plays_for_a_while_after_its_last_decode() {
        let at = |s: u64| MonoTime::from_nanos(s * 1_000_000_000);
        let mut video = Video {
            last: None,
            watched: false,
            windows: 1,
        };
        assert_eq!(video.left(at(100)), None);
        video.last = Some(at(100));
        assert_eq!(video.left(at(100)), Some(PLAYS_FOR));
        assert_eq!(video.left(at(109)), Some(Duration::from_secs(1)));
        assert_eq!(video.left(at(110)), None);
    }

    /// The host's screen is kept on once while a video plays in a window that shows, and let go
    /// once where the window hides, and where the video stops; with no video nothing is asked
    #[test]
    fn the_screen_is_held_while_a_video_shows() {
        const NOTHING: [bool; 0] = [];
        let asked = Cell::new(Vec::new());
        let look = |shown: bool| {
            follow(
                || shown,
                |keep| {
                    let mut all = asked.take();
                    all.push(keep);
                    asked.set(all);
                },
            );
            asked.take()
        };
        assert_eq!(look(true), NOTHING, "no video");
        decoded();
        assert_eq!(look(false), NOTHING, "no window shows it");
        assert_eq!(look(true), [true]);
        assert_eq!(look(true), NOTHING, "held once");
        assert_eq!(look(false), [false], "the window hid");
        assert_eq!(look(true), [true]);
        decoded_ago(PLAYS_FOR);
        assert_eq!(look(true), [false], "the video stopped");
        assert_eq!(look(true), NOTHING);
    }

    /// With no window open a decode starts no thread to watch, and with one it does, once
    #[test]
    fn a_decode_with_no_window_watches_nothing() {
        decoded();
        assert!(!VIDEO.lock().watched && plays());
        window_opened();
        // Watched already, so that no thread starts and no UI thread is asked here.
        VIDEO.lock().watched = true;
        decoded();
        window_ended();
        assert_eq!(VIDEO.lock().windows, 0);
        window_ended();
        assert_eq!(VIDEO.lock().windows, 0);
    }
}
