//! What this process has under way: counted, so that whoever ends the process can wait for it (the
//! compactions of disks, the takes and restores of snapshots, the creates, and the suspends), how
//! often it says how far it is, how much longer a download takes ([`DownloadLine`]), and how long it
//! has waited ([`Waited`]).

use crate::reims_util::size;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// How many pieces of one kind of work run in this process.
pub struct Count(AtomicUsize);

/// One of them, while it is held ([`Count::one`]).
#[must_use]
pub struct Counted(&'static Count);

impl Count {
    pub const fn new() -> Count {
        Count(AtomicUsize::new(0))
    }

    /// Counts one more, until what it returns drops.
    pub fn one(&'static self) -> Counted {
        self.0.fetch_add(1, Ordering::SeqCst);
        Counted(self)
    }

    /// How many run.
    pub fn now(&self) -> usize {
        self.0.load(Ordering::SeqCst)
    }

    /// Waits up to `timeout` for all of them to end; whether they did.
    pub fn wait(&self, timeout: Duration) -> bool {
        until(timeout, || self.now() == 0)
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        self.0.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// How long a wait that looks again and again has lasted while the computer was awake. Windows'
/// `Instant` runs on while the computer sleeps, where Linux's and macOS's stop: a wait for a VM to
/// shut down would be over at the wake, in the middle of the guest's shutdown.
pub struct Waited {
    awake: Duration,
    looked: Instant,
}

impl Waited {
    /// The most the time between two looks counts, longer than a look and the pause after it: what
    /// is over it was the computer's sleep.
    const STEP: Duration = Duration::from_secs(1);

    /// A wait that starts now.
    pub fn new() -> Waited {
        Waited {
            awake: Duration::ZERO,
            looked: Instant::now(),
        }
    }

    /// Looks: how long the wait has lasted now.
    pub fn look(&mut self) -> Duration {
        self.look_at(Instant::now())
    }

    /// [`Self::look`] where up to `most` of the time since the last look was spent on what the wait
    /// itself does, which counts too.
    pub fn look_over(&mut self, most: Duration) -> Duration {
        self.count(Instant::now(), most)
    }

    fn look_at(&mut self, now: Instant) -> Duration {
        self.count(now, Waited::STEP)
    }

    fn count(&mut self, now: Instant, most: Duration) -> Duration {
        let since = now.saturating_duration_since(self.looked);
        self.awake += since.min(most);
        self.looked = now;
        self.awake
    }
}

/// Whether `done` came true within `t` of the time the computer was awake, looking each 100 ms.
pub fn until(t: Duration, mut done: impl FnMut() -> bool) -> bool {
    let mut waited = Waited::new();
    while !done() {
        if waited.look() >= t {
            return false;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    true
}

/// How far a step is, told at most once a second but for its first and its last.
#[derive(Default)]
pub struct Paced(Option<(u64, Instant)>);

impl Paced {
    /// Whether to say `at` now, the `last` there is or not: where it is the first, or another
    /// than was said last and that a second ago.
    pub fn due(&mut self, at: u64, last: bool) -> bool {
        let due = self.0.is_none_or(|(said, when)| {
            said != at && (last || when.elapsed() >= Duration::from_secs(1))
        });
        if due {
            self.0 = Some((at, Instant::now()));
        }
        due
    }
}

/// How far a download is, in the lines it is told by: "`what`: 41% of 25.9 GB, about 21 min
/// left", a whole percent on and at most once a second ([`Paced`]). The time is left out where
/// [`DownloadLine::left`] knows none, and the percent where the size isn't known yet.
#[derive(Default)]
pub struct DownloadLine {
    shown: Paced,
    /// How many bytes were there at what time, oldest first: a second or more apart, the oldest
    /// [`DownloadLine::SPAN`] ago at most, none from before a pause.
    seen: VecDeque<(Instant, u64)>,
}

impl DownloadLine {
    /// The time whose speed tells what is left.
    const SPAN: Duration = Duration::from_secs(60);
    /// How long bytes must have come before their speed tells anything, and the pause after which
    /// it is measured anew: an outage's, or the computer's sleep.
    const SETTLED: Duration = Duration::from_secs(10);

    /// The line to say where `done` bytes of `total` are there, if one is due.
    pub fn line(&mut self, what: &str, done: u64, total: Option<u64>) -> Option<String> {
        self.line_at(Instant::now(), what, done, total)
    }

    fn line_at(
        &mut self,
        now: Instant,
        what: &str,
        done: u64,
        total: Option<u64>,
    ) -> Option<String> {
        let Some(total) = total.filter(|t| *t > 0) else {
            // Nothing yet of a size not known yet says nothing.
            let due = done > 0 && self.shown.due(done / 100_000_000, false);
            return due.then(|| format!("{what}: {}", size(done)));
        };
        let left = self.left(now, done, total);
        let percent = done.min(total) * 100 / total;
        self.shown.due(percent, percent == 100).then(|| {
            let left = left.map_or_else(String::new, |s| format!(", {}", time_left(s)));
            format!("{what}: {percent}% of {}{left}", size(total))
        })
    }

    /// The seconds the rest takes at the last minute's speed, of the bytes fetched since the first
    /// call, so none that an earlier download left: `None` in the first 10 s, or since a pause of
    /// as long, and at the end.
    fn left(&mut self, now: Instant, done: u64, total: u64) -> Option<f64> {
        let paused = |&(at, had): &(Instant, u64)| {
            now.saturating_duration_since(at) > DownloadLine::SETTLED || done < had
        };
        if self.seen.back().is_some_and(paused) {
            self.seen.clear();
        }
        let since = |at: Instant| now.saturating_duration_since(at);
        if (self.seen.back()).is_none_or(|&(at, _)| since(at) >= Duration::from_secs(1)) {
            self.seen.push_back((now, done));
        }
        while (self.seen.front()).is_some_and(|&(at, _)| since(at) > DownloadLine::SPAN) {
            self.seen.pop_front();
        }
        let &(at, had) = self.seen.front()?;
        let (took, came) = (since(at), done - had);
        if took < DownloadLine::SETTLED || came == 0 || done >= total {
            return None;
        }
        Some(took.as_secs_f64() * (total - done) as f64 / came as f64)
    }
}

/// `seconds` a download still takes, as a person is told it: "about 21 min left", in hours and
/// tens of minutes from an hour and a half on.
fn time_left(seconds: f64) -> String {
    if seconds < 60.0 {
        return "less than a minute left".to_string();
    }
    let minutes = (seconds / 60.0).ceil() as u64;
    if minutes < 90 {
        return format!("about {minutes} min left");
    }
    let tens = minutes.saturating_add(5) / 10;
    match (tens / 6, tens % 6 * 10) {
        (h, 0) => format!("about {h} h left"),
        (h, m) => format!("about {h} h {m} min left"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1_000_000_000;

    /// A download at 100 MB/s that goes on with 10 GB of an earlier one: no time in its first
    /// 10 s, then the rest at the speed of the bytes this one fetched.
    #[test]
    fn a_download_tells_the_time_left_at_its_own_speed() {
        let (mut d, start) = (DownloadLine::default(), Instant::now());
        for s in 0..=20 {
            let now = start + Duration::from_secs(s);
            let left = d.left(now, 10 * GB + s * GB / 10, 25 * GB);
            if s < 10 {
                assert_eq!(left, None, "{s} s");
            } else {
                let want = 150.0 - s as f64;
                assert!((left.unwrap() - want).abs() < 0.01, "{s} s: {left:?}");
            }
        }
    }

    /// A slower network shows within a minute, and a pause starts the measure anew.
    #[test]
    fn a_download_forgets_the_speed_of_before() {
        let (mut d, start) = (DownloadLine::default(), Instant::now());
        let at = |s| start + Duration::from_secs(s);
        let mut done = 0;
        for s in 0..30 {
            done += GB / 10;
            d.left(at(s), done, 100 * GB);
        }
        for s in 30..=95 {
            done += GB / 100;
            d.left(at(s), done, 100 * GB);
        }
        let left = d.left(at(96), done + GB / 100, 100 * GB).unwrap();
        let rest = (100 * GB - done - GB / 100) as f64;
        assert!((left - rest / (GB / 100) as f64).abs() < 1.0, "{left}");
        for s in 126..136 {
            assert_eq!(d.left(at(s), done + (s - 125) * GB, 100 * GB), None, "{s}");
        }
        assert!(d.left(at(136), done + 11 * GB, 100 * GB).is_some());
        // Begun over, as where the file changed.
        assert_eq!(d.left(at(137), 0, 100 * GB), None);
    }

    /// The lines: the percent and the size, the time once it is known and not at the end, and the
    /// bytes alone where the size isn't known.
    #[test]
    fn a_downloads_lines_name_its_size_and_the_time_left() {
        let start = Instant::now();
        let mut d = DownloadLine::default();
        let mut say = |s, done, total| {
            d.shown = Paced::default();
            d.line_at(start + Duration::from_secs(s), "macOS", done, total)
        };
        let total = Some(25_900_000_000);
        assert_eq!(say(0, 0, total).unwrap(), "macOS: 0% of 25.9 GB");
        assert_eq!(say(5, 5 * GB, total).unwrap(), "macOS: 19% of 25.9 GB");
        assert_eq!(
            say(10, 10 * GB, total).unwrap(),
            "macOS: 38% of 25.9 GB, less than a minute left"
        );
        assert_eq!(
            say(15, 25_900_000_000, total).unwrap(),
            "macOS: 100% of 25.9 GB"
        );
        assert_eq!(say(16, 0, None), None);
        assert_eq!(say(17, 1_100_000_000, None).unwrap(), "macOS: 1.1 GB");
        // A percent said is not said again.
        let mut d = DownloadLine::default();
        assert!(d.line("macOS", 1, total).is_some());
        assert_eq!(d.line("macOS", 2, total), None);
    }

    #[test]
    fn the_time_left_is_told_in_round_figures() {
        for (seconds, told) in [
            (0.4, "less than a minute left"),
            (60.0, "about 1 min left"),
            (61.0, "about 2 min left"),
            (1260.0, "about 21 min left"),
            (5340.0, "about 89 min left"),
            (5400.0, "about 1 h 30 min left"),
            (7190.0, "about 2 h left"),
            (12000.0, "about 3 h 20 min left"),
        ] {
            assert_eq!(time_left(seconds), told, "{seconds}");
        }
        assert!(time_left(f64::MAX).starts_with("about "));
    }

    /// A sleep of an hour between two looks of a wait counts for a second of it, and the looks
    /// while the computer is awake count whole.
    #[test]
    fn a_wait_does_not_count_the_computers_sleep() {
        let mut waited = Waited::new();
        let start = waited.looked;
        let at = |ms| start + Duration::from_millis(ms);
        assert_eq!(waited.look_at(at(0)), Duration::ZERO);
        assert_eq!(waited.look_at(at(300)), Duration::from_millis(300));
        assert_eq!(waited.look_at(at(900)), Duration::from_millis(900));
        const HOUR: u64 = 3_600_000;
        assert_eq!(waited.look_at(at(900 + HOUR)), Duration::from_millis(1900));
        assert_eq!(waited.look_at(at(1200 + HOUR)), Duration::from_millis(2200));
    }
}
