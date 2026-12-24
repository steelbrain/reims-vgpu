//! The signal an access point's `Strength` stands for. NetworkManager makes that percent of dBm by
//! two formulas, and nothing it says tells which made the one that stands (the same in its
//! sources from 1.22.0 to 1.58.1):
//! - what a scan heard of any access point (`nm_wifi_utils_level_to_quality`);
//! - for the one the radio is on, every 6 s while it is connected and does not scan, the signal of
//!   the last frame that came (`periodic_update`, `nl80211_xbm_to_percent`). A scan's figure takes
//!   its place until the next.
//!
//! One frame can be far weaker than the rest, and macOS looks for no networks while the one it is
//! on is weak. So the link is told with the middle one of its last readings, as Wi-Fi cards tell an
//! average: a link that is weak stays weak, and one weak frame, or one of a scan's figures that is
//! taken for the link's, does not count.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// NetworkManager writes the link's own figure this soon after a link is up, at the latest.
const WRITTEN_WITHIN: Duration = Duration::from_secs(7);
/// How many readings the middle one is of. They are 5 s apart, so that each of NetworkManager's
/// figures is read once or twice, and one bad one is still the lesser part.
const READINGS: usize = 5;

/// dBm of what a scan heard: -40 dBm and above are 100 percent, and -100 is none.
pub(super) fn heard(percent: i64) -> i16 {
    let lost = 100 - percent.clamp(0, 100) as i16;
    -40 - (lost * 3 + 4) / 5
}

/// dBm of the link's last frame: -20 dBm and above are 100 percent, and -90 and below are 30.
fn of_link(percent: i64) -> i16 {
    percent.clamp(30, 100) as i16 - 120
}

/// The signal of the access point the radio is on.
pub(super) struct Strength {
    /// The access point's path.
    pub(super) point: String,
    /// Whether what stands there is the link's own figure, and from when on it is in any case.
    own: bool,
    due: Instant,
    /// The last readings in dBm, the newest at the end.
    readings: VecDeque<i16>,
}

impl Strength {
    /// That of a link to `point` that is up since `now`, or since before (`old`).
    pub(super) fn new(point: &str, old: bool, now: Instant) -> Strength {
        Strength {
            point: point.to_owned(),
            own: old,
            due: now + WRITTEN_WITHIN,
            readings: VecDeque::with_capacity(READINGS),
        }
    }

    /// NetworkManager has written the access point's figure.
    pub(super) fn written(&mut self) {
        self.own = true;
    }

    fn reading(&self, percent: i64) -> i16 {
        // The link's figure is 30 percent at least.
        if self.own && percent >= 30 {
            of_link(percent)
        } else {
            heard(percent)
        }
    }

    /// Takes the reading `percent`.
    pub(super) fn read(&mut self, percent: i64, now: Instant) {
        self.own |= self.due <= now;
        if self.readings.len() == READINGS {
            self.readings.pop_front();
        }
        self.readings.push_back(self.reading(percent));
    }

    /// The link's signal in dBm, where `percent` stands there now: the middle of its last readings,
    /// and of an even number the stronger one there.
    pub(super) fn signal(&self, percent: i64) -> i16 {
        let mut readings: Vec<i16> = self.readings.iter().copied().collect();
        readings.sort_unstable();
        let middle = readings.get(readings.len() / 2);
        middle.copied().unwrap_or_else(|| self.reading(percent))
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::host::now;
    use super::*;

    /// NetworkManager's own formula, `nm_wifi_utils_level_to_quality` of its source.
    fn percent_heard(dbm: i32) -> i64 {
        let lost = (dbm.clamp(-100, -40) + 40).abs();
        i64::from(100 - (100.0 * f64::from(lost) / 60.0) as i32)
    }

    /// And `nl80211_xbm_to_percent`.
    fn percent_of_link(dbm: i16) -> i64 {
        let dbm = f32::from(dbm.clamp(-90, -20));
        (100.0 - 70.0 * ((-20.0 - dbm) / (-20.0 - -90.0))) as i64
    }

    #[test]
    fn a_heard_one_is_the_dbm_percent_was_made_of() {
        for dbm in -100..=-40 {
            assert_eq!(i32::from(heard(percent_heard(dbm))), dbm);
        }
    }

    #[test]
    fn the_links_is_the_dbm_percent_was_made_of() {
        assert_eq!(percent_of_link(-60), 60);
        for dbm in -90..=-20 {
            // NetworkManager drops what is left of a division, one percent now and then.
            let told = of_link(percent_of_link(dbm));
            assert!(told == dbm || told == dbm - 1, "{dbm}: {told}");
        }
        assert_eq!(of_link(percent_of_link(-100)), -90);
    }

    #[test]
    fn one_weak_frame_among_good_ones_does_not_count() {
        let now = now();
        let told = |figures: &[i16]| {
            let mut strength = Strength::new("/1", true, now);
            let read = |dbm: &i16| {
                strength.read(percent_of_link(*dbm), now);
                strength.signal(0)
            };
            figures.iter().map(read).collect::<Vec<i16>>()
        };
        assert_eq!(told(&[-50, -85, -50, -50]), [-50; 4]);
        // One figure can be read twice.
        assert_eq!(told(&[-50, -50, -50, -85, -85, -50, -50]), [-50; 7]);
        assert_eq!(
            told(&[-50, -51, -52, -53, -54, -55]),
            [-50, -50, -51, -51, -52, -53]
        );
        // One that is weak stays weak, and one that gets weak is told so.
        assert_eq!(told(&[-85, -84, -86, -50, -85]), [-85, -84, -85, -84, -85]);
        assert_eq!(told(&[-50, -50, -50, -80, -80, -80]).last(), Some(&-80));
    }

    #[test]
    fn a_scans_figure_stands_until_the_links_own_is_written() {
        let now = now();
        // -60 dBm heard are 67 percent, and of the link 60.
        let mut strength = Strength::new("/1", false, now);
        assert_eq!(strength.signal(percent_heard(-60)), -60);
        strength.written();
        assert_eq!(strength.signal(percent_of_link(-60)), -60);
        // Where both are the same percent nothing is written: 50 is -70 dBm by either.
        let mut strength = Strength::new("/1", false, now);
        strength.read(percent_heard(-60), now + Duration::from_secs(5));
        strength.read(percent_of_link(-60), now + Duration::from_secs(10));
        assert_eq!(strength.readings, [-60, -60]);
        assert_eq!(Strength::new("/1", true, now).signal(20), heard(20));
    }
}
