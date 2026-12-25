//! Whether the link may be on a card beside the computer's own connection.
//!
//! No driver says so, and to try it costs what it asks about: on an Intel BE200 (iwlmld, firmware
//! 106, Linux 7.2.8) the firmware crashed 0.2 s after the link's interfaces came beside a connection
//! on 6 GHz, twice of two tries, and the computer was off its network for 9 s (measured). So a card
//! is tried, and has the link, beside a connection only where a run of this project has shown its
//! driver to keep one so. Any other has it while the computer uses the card for nothing.
//!
//! A run holds for the bands the connection was on: that Intel card stopped beside one on 6 GHz. And it
//! holds for a connection alone, not for a hotspot of the computer's.
//!
//! Where a connection comes while such a card has the link, the kernel's first word of it is that of
//! the access point's entry (net/mac80211/mlme.c, `ieee80211_prep_connection`, which gives the
//! interface its channel), and it holds its lock until the first authentication is on its way: the
//! link leaves only after that, and is beside the beginning of the connection for a moment.

use std::fmt;

/// A band of the computer's own connection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Band {
    /// 2.4 GHz.
    Two,
    /// 5 GHz.
    Five,
    /// 6 GHz.
    Six,
}

const EVERY: &[Band] = &[Band::Two, Band::Five, Band::Six];

/// The drivers that kept a connection beside the link, on which bands, and what showed it. A driver
/// comes in with a run on a real card that was connected all the while: runs on cards with no
/// connection say nothing here.
const SHOWN: &[(&str, &[Band], &str)] = &[(
    "mac80211_hwsim",
    EVERY,
    "the kernel's made-up card: tools/hwsim-guest.sh, case 9",
)];

impl Band {
    /// That of a channel at `mhz`.
    pub fn of(mhz: u32) -> Band {
        match mhz {
            ..3000 => Band::Two,
            3000..5925 => Band::Five,
            _ => Band::Six,
        }
    }
}

impl fmt::Display for Band {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Band::Two => "2.4",
            Band::Five => "5",
            Band::Six => "6",
        })
    }
}

/// How the computer uses a card itself: by an interface on this channel, which is that of a
/// connection to a network, or of something else, as a hotspot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Use {
    /// Whether it is a connection to a network.
    pub connection: bool,
    /// The channel's frequency.
    pub mhz: u32,
}

/// The bands on which `driver` was shown to keep a connection beside the link.
pub fn bands(driver: &str) -> &'static [Band] {
    let its = SHOWN.iter().find(|(name, ..)| *name == driver);
    its.map_or(&[], |(_, bands, _)| bands)
}

/// Whether `driver` was shown to keep one on any band there is.
pub fn on_every_band(driver: &str) -> bool {
    EVERY.iter().all(|band| bands(driver).contains(band))
}

/// Whether `driver` was shown to stand all these uses of its card.
pub fn keeps(driver: &str, uses: &[Use]) -> bool {
    uses.iter()
        .all(|u| u.connection && bands(driver).contains(&Band::of(u.mhz)))
}

/// The name to go by for a card's `driver`: Intel's is in two parts, and the second, of which there
/// is one for each kind of card, gives the firmware its orders. `loaded` says whether the kernel has
/// a module.
pub fn named(driver: &str, loaded: impl Fn(&str) -> bool) -> String {
    let parts = ["iwlmld", "iwlmvm", "iwldvm"];
    let part = (parts.into_iter()).find(|part| driver == "iwlwifi" && loaded(part));
    part.unwrap_or(driver).into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_real_card_s_driver_was_shown_yet() {
        assert!(on_every_band("mac80211_hwsim"));
        for driver in ["iwlmld", "iwlmvm", "iwlwifi", "mt7921e", "ath11k_pci", ""] {
            assert!(bands(driver).is_empty(), "{driver}");
        }
    }

    #[test]
    fn a_driver_is_shown_for_connections_on_the_bands_of_its_run() {
        let uses = |mhz: &[u32], connection| -> Vec<Use> {
            mhz.iter().map(|&mhz| Use { connection, mhz }).collect()
        };
        for mhz in [&[2437][..], &[5220], &[5745, 6295], &[]] {
            assert!(keeps("mac80211_hwsim", &uses(mhz, true)), "{mhz:?}");
            assert_eq!(keeps("iwlmld", &uses(mhz, true)), mhz.is_empty());
        }
        assert!(!keeps("mac80211_hwsim", &uses(&[2437], false)), "a hotspot");
        let bands = [2412, 2484, 5180, 5885, 5955, 7115].map(Band::of);
        let [two, five, six] = [Band::Two, Band::Five, Band::Six];
        assert_eq!(bands, [two, two, five, five, six, six]);
    }

    #[test]
    fn intel_s_driver_goes_by_its_second_part() {
        assert_eq!(named("iwlwifi", |m| m == "iwlmvm"), "iwlmvm");
        assert_eq!(named("iwlwifi", |m| m == "iwlmld"), "iwlmld");
        assert_eq!(named("iwlwifi", |_| false), "iwlwifi");
        assert_eq!(named("mt7921e", |_| true), "mt7921e");
    }
}
