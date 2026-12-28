//! What the compositor says of a window's pictures (`reims_vgpu_window::PresentTimes`), for the
//! lines of [`super::write()`]: how many reached the screen, how many were discarded, the
//! screen's refreshes that had nothing new, and how long a picture took.
//!
//! **A picture** is a present of the guest's that the window showed, by its number. It can be in
//! more than one frame of the window's, as the cursor's moves draw it again: it is shown at the
//! first of them that is, and discarded where none is before a later picture's.
//!
//! **A refresh with nothing new** is one between two pictures shown one after the other. It is only
//! counted while the guest draws steadily, against its pace (`super::Record::pace`): a guest that
//! draws at each refresh leaves none out, one that draws at every second leaves out every second,
//! and that is no loss. So between two pictures the refreshes past the pace's, in whole refreshes
//! rounded up, are the ones counted. Two pictures [`super::PAUSE`] or more apart are not judged.
//!
//! **Its times** are the compositor's, on its presentation clock, and of a refresh's length as it
//! names it, the window's screen's where it names none. A picture's time from its present is from
//! right before the window's `vkQueuePresentKHR` to the refresh that showed it; its time from the
//! guest's present adds what the window took before that. That time's distribution says at what
//! phase the guest draws to the screen: pictures that arrive as the compositor takes its frame
//! fall on two values a refresh apart, some of them shown a refresh late or not at all.
//!
//! All of it is since the line before.

use std::fmt::Write as _;

use reims_vgpu_vulkan::core::num::{ToU64 as _, ToUsize as _};
use reims_vgpu_window::Screened;

use super::{PAUSE, hertz, ms};

/// The pictures whose time from the guest's present to the window's is kept, until the compositor
/// answers: as many as it owes answers at most.
const ARRIVED: usize = 16;

/// The longest time with a place of its own, in milliseconds; longer ones share one.
const LONGEST: usize = 100;

/// A distribution of times by `1 / PER_MS` milliseconds, up to [`LONGEST`].
struct Spread<const PLACES: usize, const PER_MS: u64>([u32; PLACES]);

impl<const PLACES: usize, const PER_MS: u64> Spread<PLACES, PER_MS> {
    fn add(&mut self, ns: u64) {
        let place = (ns.saturating_mul(PER_MS) / 1_000_000).min((PLACES - 1).to_u64());
        if let Some(count) = self.0.get_mut(place.to_usize()) {
            *count = count.saturating_add(1);
        }
    }

    /// The place its middle time is in, in nanoseconds: the start of it. 0 where there is none.
    fn middle(&self) -> u64 {
        let all: u64 = self.0.iter().map(|&n| u64::from(n)).sum();
        let mut before = 0;
        for (place, &count) in self.0.iter().enumerate() {
            before += u64::from(count);
            if count > 0 && before * 2 >= all {
                return place.to_u64() * 1_000_000 / PER_MS;
            }
        }
        0
    }
}

/// A display's window's pictures since the last line.
pub(super) struct Pictures {
    /// Whether the window's compositor tells of them; `None` where that is not known, and where
    /// the window system never does.
    pub(super) tells: Option<bool>,
    /// How long before the window's present the guest's came, of the last [`ARRIVED`] pictures,
    /// each at its number's place.
    arrived: [(u64, u64); ARRIVED],
    /// The last picture shown and when, and the one after it whose frames so far were discarded.
    last: Option<(u64, u64)>,
    dropped: Option<u64>,
    shown: u64,
    discarded: u64,
    /// The pictures shown at the very time of the one before: two asks fell on one commit.
    together: u64,
    /// The refreshes judged, and those of them with nothing new.
    refreshes: u64,
    empty: u64,
    /// A refresh, as the compositor last named it.
    refresh: u64,
    /// The times from the window's present to the screen, and the longest.
    present: Spread<{ LONGEST * 2 + 1 }, 2>,
    longest: u64,
    /// The times from the guest's present to the screen.
    guest: Spread<{ LONGEST + 1 }, 1>,
}

impl Default for Pictures {
    fn default() -> Self {
        Pictures {
            tells: None,
            arrived: [(0, 0); ARRIVED],
            last: None,
            dropped: None,
            shown: 0,
            discarded: 0,
            together: 0,
            refreshes: 0,
            empty: 0,
            refresh: 0,
            present: Spread([0; LONGEST * 2 + 1]),
            longest: 0,
            guest: Spread([0; LONGEST + 1]),
        }
    }
}

impl Pictures {
    /// The window presents `picture` first now, `waited` after the guest did.
    pub(super) fn presented(&mut self, picture: u64, waited: u64) {
        if let Some(slot) = (self.arrived).get_mut((picture % ARRIVED.to_u64()).to_usize()) {
            *slot = (picture, waited);
        }
    }

    /// The next pictures go to the screen without the window's presents: the time to the next one
    /// told of is not judged.
    pub(super) fn elsewhere(&mut self) {
        self.last = self.last.map(|(picture, _)| (picture, 0));
    }

    /// The compositor said `said` of the frame after the one it told of last. The guest draws a
    /// picture each `pace`, where it draws steadily; a refresh is `screen` where the compositor
    /// names none.
    pub(super) fn said(&mut self, said: Screened, pace: Option<u64>, screen: u64) {
        let picture = said.picture;
        if self.last.is_some_and(|(last, _)| last >= picture) {
            // Shown already.
            return;
        }
        if self.dropped.is_some_and(|dropped| dropped != picture) {
            self.discarded += 1;
            self.dropped = None;
        }
        let Some((at, refresh)) = said.shown else {
            self.dropped = Some(picture);
            return;
        };
        self.dropped = None;
        self.shown += 1;
        if refresh != 0 {
            self.refresh = refresh;
        }
        let refresh = if refresh == 0 { screen } else { refresh };
        let took = at.saturating_sub(said.asked);
        self.present.add(took);
        self.longest = self.longest.max(took);
        let arrived = self.arrived.get((picture % ARRIVED.to_u64()).to_usize());
        if let Some(&(of, waited)) = arrived
            && of == picture
        {
            self.guest.add(took.saturating_add(waited));
        }
        let before = self.last.replace((picture, at)).map(|(_, at)| at);
        let Some(before) = before.filter(|&before| before != 0) else {
            return;
        };
        let apart = at.saturating_sub(before);
        self.together += u64::from(apart == 0);
        if let Some(pace) = pace
            && refresh != 0
            && apart < PAUSE
        {
            let apart = (apart + refresh / 2) / refresh;
            // A tenth of a refresh over is the presents' own unevenness.
            let every = (pace + refresh * 9 / 10) / refresh;
            self.refreshes += apart;
            self.empty += apart.saturating_sub(every.max(1));
        }
    }

    /// The line of what the compositor said since the last, for display `display`; `None` where it
    /// told of no picture.
    pub(super) fn line(&mut self, display: usize) -> Option<String> {
        if self.shown + self.discarded == 0 {
            return None;
        }
        let mut out = format!(
            "reims-vgpu: pictures of display {display} since the last ask, as the compositor says: \
             {} shown and {} discarded",
            self.shown, self.discarded
        );
        if self.refreshes > 0 {
            let _ = write!(
                out,
                "; {} of {} refreshes had nothing new while the guest drew steadily",
                self.empty, self.refreshes
            );
        }
        let _ = match self.refresh {
            0 => write!(out, "; it names no refresh"),
            refresh => write!(out, "; a refresh is {}", hertz(refresh)),
        };
        let _ = write!(
            out,
            "; from the present to the screen {} ms in the middle, {} ms at most; from the guest's \
             present to the screen, in ms:",
            ms(self.present.middle()),
            ms(self.longest)
        );
        for (place, &count) in self.guest.0.iter().enumerate() {
            if count > 0 {
                let over = if place == LONGEST { " or more" } else { "" };
                let _ = write!(out, " {place}{over}x{count}");
            }
        }
        if self.together > 0 {
            let _ = write!(
                out,
                "; {} shown at the time of the one before, so the driver commits in a way these \
                 counts do not follow",
                self.together
            );
        }
        out.push('\n');
        *self = Pictures {
            tells: self.tells,
            arrived: self.arrived,
            last: self.last,
            dropped: self.dropped,
            refresh: self.refresh,
            ..Pictures::default()
        };
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A refresh at 60 Hz, as a compositor names it.
    const HZ60: u64 = 16_666_667;

    const MS: u64 = 1_000_000;

    /// Picture `picture`, presented 10 ms before refresh `refresh` of the screen's, which showed it.
    fn at(picture: u64, refresh: u64) -> Screened {
        let shown = refresh * HZ60;
        Screened {
            picture,
            asked: shown - 10 * MS,
            shown: Some((shown, HZ60)),
        }
    }

    /// Picture `picture`, discarded.
    fn gone(picture: u64) -> Screened {
        Screened {
            picture,
            asked: 1,
            shown: None,
        }
    }

    /// A guest that draws each refresh, each fourth of whose pictures a later one replaces: they
    /// are discarded, a refresh had nothing new for each, and the times are the compositor's
    #[test]
    fn discarded_pictures_leave_refreshes_with_nothing_new() {
        let mut pictures = Pictures::default();
        for n in 1..=100u64 {
            pictures.presented(n, 3 * MS + (n % 2) * MS);
            let said = if n % 4 == 0 { gone(n) } else { at(n, n) };
            pictures.said(said, Some(HZ60), 0);
        }
        // The last is not known to be lost before a later one comes.
        assert_eq!((pictures.shown, pictures.discarded), (75, 24));
        assert_eq!((pictures.empty, pictures.refreshes), (24, 98));
        let line = pictures.line(0).expect("a line");
        assert_eq!(
            line,
            "reims-vgpu: pictures of display 0 since the last ask, as the compositor says: 75 shown \
             and 24 discarded; 24 of 98 refreshes had nothing new while the guest drew steadily; a \
             refresh is 60.00 Hz; from the present to the screen 10.0 ms in the middle, 10.0 ms at \
             most; from the guest's present to the screen, in ms: 13x25 14x50\n"
        );
        assert_eq!(pictures.line(0), None, "none since");
        pictures.said(at(101, 101), Some(HZ60), 0);
        assert_eq!((pictures.shown, pictures.discarded), (1, 1));
    }

    /// A picture drawn again for the cursor is one picture: shown at its first frame that is, and
    /// discarded only where none of its frames is shown
    #[test]
    fn a_picture_drawn_again_is_one_picture() {
        let mut pictures = Pictures::default();
        for said in [
            at(1, 1),
            gone(2),
            at(2, 2),
            at(2, 3),
            gone(2),
            gone(3),
            gone(3),
            at(4, 4),
        ] {
            pictures.said(said, Some(HZ60), 0);
        }
        assert_eq!((pictures.shown, pictures.discarded), (3, 1));
        assert_eq!((pictures.empty, pictures.refreshes), (1, 3));
    }

    /// A guest's own pace leaves no refresh out: a film of 30 pictures a second on 60 Hz, and 60 a
    /// second on 144 Hz, shown for two refreshes and three in turn. Pictures drawn unsteadily, and
    /// two apart by a pause or by frames that went another way, are not judged
    #[test]
    fn a_guest_slower_than_the_screen_leaves_none_out() {
        let mut film = Pictures::default();
        (1..50).for_each(|n| film.said(at(n, n * 2), Some(HZ60 * 2), 0));
        assert_eq!((film.empty, film.refreshes), (0, 96));
        film.said(at(50, 101), Some(HZ60 * 2), 0);
        assert_eq!(film.empty, 1, "three refreshes for one picture");

        let hz144 = 6_944_444;
        let mut fast = Pictures::default();
        for n in 1..200u64 {
            let refresh = (n * HZ60).div_ceil(hz144);
            let shown = Some((refresh * hz144, hz144));
            let said = Screened {
                picture: n,
                asked: n * HZ60,
                shown,
            };
            fast.said(said, Some(HZ60), 0);
        }
        assert_eq!(fast.empty, 0);

        let mut unsteady = Pictures::default();
        (1..50).for_each(|n| unsteady.said(at(n, n * 3), None, 0));
        assert_eq!(unsteady.refreshes, 0);
        unsteady.said(at(50, 250), Some(HZ60), 0);
        assert_eq!(unsteady.refreshes, 0, "a pause");
        unsteady.elsewhere();
        unsteady.said(at(51, 253), Some(HZ60), 0);
        assert_eq!(unsteady.refreshes, 0, "on the plane meanwhile");
    }

    /// Two pictures shown at one time are two asks for one commit, which the line says; a
    /// compositor that names no refresh is judged by the screen's, which it says too; and a time
    /// past the last place is counted in it
    #[test]
    fn what_the_counts_cannot_follow_is_said() {
        let unnamed = |picture, refresh| Screened {
            shown: Some((refresh * HZ60, 0)),
            ..at(picture, refresh)
        };
        let mut pictures = Pictures::default();
        pictures.presented(3, 200 * MS);
        for said in [unnamed(1, 1), unnamed(2, 1), unnamed(3, 3)] {
            pictures.said(said, Some(HZ60), HZ60);
        }
        assert_eq!((pictures.empty, pictures.refreshes), (1, 2));
        let line = pictures.line(1).expect("a line");
        assert!(line.contains("; it names no refresh; "), "{line}");
        assert!(
            line.contains(", in ms: 100 or morex1; 1 shown at the time of"),
            "{line}"
        );
    }
}
