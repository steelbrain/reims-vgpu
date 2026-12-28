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
//! On the Intel AX200 with iwlmvm (firmware 77.563a6e92.0, Linux 7.3.8), a connection on
//! channel 6 at 20 MHz stood beside the link in either order. Starting the link after the join,
//! the host received all 650 ping replies. Joining with the link up, it received all 300.
//! On channel 149 at 20 MHz the host received all 1,577 replies with the connection first and
//! all 440 with the link first. An earlier join timed out while scanning. A join with a fresh
//! list succeeded. With the service, a search for a network missing from that list paused the
//! link on 6. It resumed on 149 and the host received all 510 replies. The listener received
//! AWDL broadcasts in both orders (measured).
//!
//! With the same primary, 149, on an 80 MHz network centered on 5775 MHz, the station kept the
//! full width while the link used 20 MHz. The host received all 360 replies through three starts
//! and stops of the link, and all 510 when it joined with the service already running (measured).
//! The wider testkit entry below is for trials alone.
//!
//! Intel's Wi-Fi 7 cards aren't told as `iwlmvm`'s where it has one (`WIFI_7`).
//!
//! Where a connection comes while a card has the link, the kernel's first word of it is that of
//! the access point's entry (net/mac80211/mlme.c, `ieee80211_prep_connection`, which gives the
//! interface its channel), and it holds its lock until the first authentication is on its way: the
//! link leaves only after that, and is beside the beginning of the connection for a moment.
//!
//! # The drivers that get no link
//!
//! A MediaTek MT7922 (`mt7921e`, Linux 7.3.1) stopped answering its driver as the computer joined a
//! network while the link was on the card (measured, once). The link had been up for some 3 s, on
//! channel 6, and the network was on channel 149, 80 MHz wide. The first order that got no answer is,
//! by the driver's source, one it sends as a station has just been associated. The driver's reset of
//! the card failed again and again, each time holding what the kernel needs for every network
//! interface, so the computer's other network programs stood still too. The card had joined four
//! networks before with no link on it, and had the link 28 times beside those, with nothing lost.
//!
//! What in that stopped it isn't known. The test had its link change its channel every 5 s, and one
//! such change was due within the join, so the two aren't told apart. The drivers of these cards share
//! their queues, resets and orders to the firmware (drivers/net/wireless/mediatek/mt76), and none of
//! them gets the link or is tried ([`stops`]), until that is explained.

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

/// All of them.
pub const EVERY: &[Band] = &[Band::Two, Band::Five, Band::Six];

/// The drivers that kept a connection beside the link, on which bands, and what showed it. A driver
/// comes in with a run on a real card that was connected all the while, and in which the computer
/// joined a network beside the link: runs on cards with no connection say nothing here.
const SHOWN: &[(&str, &[Band], &str)] = &[
    (
        "mac80211_hwsim",
        EVERY,
        "the kernel's made-up card: tools/hwsim-guest.sh, case 9",
    ),
    // For the run that is to show it, by a build that no host has.
    #[cfg(feature = "testkit")]
    (
        "iwlmvm",
        &[Band::Two, Band::Five],
        "not shown yet: one connected all the while was, and a join beside the link wasn't",
    ),
    #[cfg(test)]
    (
        tests::SOME,
        &[Band::Two, Band::Five],
        "the tests', for a driver that is shown on some bands",
    ),
];

/// Intel's Wi-Fi 7 cards, by the maker's and the device's numbers: the families Bz and Sc of the
/// kernel's table (drivers/net/wireless/intel/iwlwifi/pcie/drv.c, `iwl_hw_card_ids`, Linux 7.0). One
/// goes to `iwlmvm` where the kernel has no `iwlmld`, or where its radio is an older one (iwl-drv.c,
/// `iwl_drv_is_wifi7_supported`). The run of `iwlmvm` was on none of them, and one, the BE200, is the
/// card that crashed.
const WIFI_7: &[&str] = &[
    "0x8086:0x272b",
    "0x8086:0xa840",
    "0x8086:0x7740",
    "0x8086:0x4d40",
    "0x8086:0xe440",
    "0x8086:0xe340",
    "0x8086:0xd340",
    "0x8086:0x6e70",
    "0x8086:0xd240",
];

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

/// The widths the link has shared with a connection. A wider channel's middle
/// distinguishes it from another with the same primary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Width {
    /// One 20 MHz channel.
    Twenty,
    /// An 80 MHz channel, with its center frequency in MHz.
    Eighty(u32),
    /// Any other width, including one the driver left out.
    Other,
}

/// How the computer uses a card itself: by an interface on this channel, which is that of a
/// connection to a network, or of something else, as a hotspot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Use {
    /// Whether it is a connection to a network.
    pub connection: bool,
    /// The channel's frequency.
    pub mhz: u32,
    /// The width reported for this connection.
    pub width: Width,
}

/// Only this part of the iwlmvm family has been tried in both orders.
pub const AX200: &str = "iwlmvm-ax200";

/// Whether any connection can stay on this card while the link is up.
pub fn shares(driver: &str) -> bool {
    driver == AX200 || !bands(driver).is_empty()
}

/// Whether the host and the direct link at `mhz` may share this card now.
pub fn beside(driver: &str, uses: &[Use], mhz: u32) -> bool {
    if driver == AX200 && !uses.is_empty() {
        let [station] = uses else { return false };
        return station.connection
            && station.mhz == mhz
            && matches!(
                (mhz, station.width),
                (2437 | 5745, Width::Twenty) | (5745, Width::Eighty(5775))
            );
    }
    keeps(driver, uses)
}

/// The bands on which `driver` was shown to keep a connection beside the link.
pub fn bands(driver: &str) -> &'static [Band] {
    let its = SHOWN.iter().find(|(name, ..)| *name == driver);
    its.map_or(&[], |(_, bands, _)| bands)
}

/// Whether `driver` was shown to keep one on each of the bands a card `has`.
pub fn on_each_of(driver: &str, has: &[Band]) -> bool {
    !has.is_empty() && has.iter().all(|band| bands(driver).contains(band))
}

/// Whether `driver` was shown to stand all these uses of its card.
pub fn keeps(driver: &str, uses: &[Use]) -> bool {
    uses.iter()
        .all(|u| u.connection && bands(driver).contains(&Band::of(u.mhz)))
}

/// Whether a card with this `driver` gets no link and isn't tried, whatever the computer does with it:
/// it is one of MediaTek's on the kernel's `mt76`, whose names all begin with that or with `mt79`.
/// `mt7601u` is none of them, and has no interface for the link.
pub fn stops(driver: &str) -> bool {
    driver != "mt7601u" && ["mt76", "mt79"].iter().any(|of| driver.starts_with(of))
}

/// The name to go by for a card's `driver`: Intel's is in two parts, and the second, of which there
/// is one for each kind of card, gives the firmware its orders. `loaded` says whether the kernel has
/// a module. A Wi-Fi 7 card, by its `numbers`, is none that `iwlmvm` was shown on, and goes by the
/// first part's name there, which no run has shown.
pub fn named(driver: &str, numbers: &str, loaded: impl Fn(&str) -> bool) -> String {
    let parts = ["iwlmld", "iwlmvm", "iwldvm"];
    let part = (parts.into_iter()).find(|part| driver == "iwlwifi" && loaded(part));
    let part = part.filter(|part| *part != "iwlmvm" || !WIFI_7.contains(&numbers));
    if part == Some("iwlmvm") && numbers == "0x8086:0x2723" {
        return AX200.into();
    }
    part.unwrap_or(driver).into()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A driver that is shown on 2.4 and 5 GHz, and that no card has.
    pub(crate) const SOME: &str = "some-bands";

    #[test]
    fn the_drivers_shown_are_those_of_a_run_on_the_bands_of_its_connections() {
        assert!(on_each_of("mac80211_hwsim", EVERY));
        assert_eq!(bands(SOME), [Band::Two, Band::Five]);
        // A card that has no 6 GHz can be on no other band.
        assert!(!on_each_of(SOME, EVERY) && on_each_of(SOME, &EVERY[..2]));
        assert!(!on_each_of(SOME, &[]), "one of which nothing is known");
        // No real card's: none was shown to stand a join beside the link. The one that is to be shown
        // is in a run's build alone.
        let run = cfg!(feature = "testkit");
        assert_eq!(SHOWN.len(), if run { 3 } else { 2 });
        assert_eq!(!bands("iwlmvm").is_empty(), run);
        assert!(!on_each_of("iwlmvm", EVERY));
        for driver in ["iwlmld", "iwldvm", "iwlwifi", "ath11k_pci", ""] {
            assert!(bands(driver).is_empty(), "{driver}");
        }
    }

    /// By the names the kernel has for them (the drivers' `.name` and the Makefiles in
    /// drivers/net/wireless/mediatek/mt76, Linux 7.0).
    #[test]
    fn every_driver_on_mt76_gets_no_link() {
        for driver in [
            "mt7603e",
            "mt7615e",
            "mt7663s",
            "mt7663u",
            "mt76x0e",
            "mt76x0u",
            "mt76x2e",
            "mt76x2u",
            "mt7915e",
            "mt7915e_hif",
            "mt7921e",
            "mt7921s",
            "mt7921u",
            "mt7925e",
            "mt7925u",
            "mt7996e",
            "mt7996e_hif",
            "mt76_wmac",
            "mt7622-wmac",
            "mt798x-wmac",
        ] {
            let named = named(driver, "0x14c3:0x0616", |_| true);
            assert!(stops(&named) && bands(&named).is_empty(), "{driver}");
        }
        for (driver, ..) in SHOWN {
            assert!(!stops(driver), "{driver}");
        }
        for driver in [
            "iwlmvm",
            "iwlmld",
            "iwlwifi",
            "ath11k_pci",
            "rtw89_8852ce",
            "mt7601u",
            "",
        ] {
            assert!(!stops(driver), "{driver}");
        }
    }

    #[test]
    fn a_driver_is_shown_for_connections_on_the_bands_of_its_run() {
        let uses = |mhz: &[u32], connection| -> Vec<Use> {
            mhz.iter()
                .map(|&mhz| Use {
                    connection,
                    mhz,
                    width: Width::Twenty,
                })
                .collect()
        };
        for mhz in [&[2437][..], &[5220], &[5745, 6295], &[]] {
            assert!(keeps("mac80211_hwsim", &uses(mhz, true)), "{mhz:?}");
            assert_eq!(keeps("iwlmld", &uses(mhz, true)), mhz.is_empty());
        }
        for (mhz, stands) in [
            (&[][..], true),
            (&[2437], true),
            (&[5745], true),
            (&[2412, 5220], true),
            (&[6295], false),
            (&[5745, 6295], false),
        ] {
            assert_eq!(keeps(SOME, &uses(mhz, true)), stands, "{mhz:?}");
        }
        assert!(!keeps(SOME, &uses(&[5745], false)), "a hotspot");
        assert!(!keeps("mac80211_hwsim", &uses(&[2437], false)), "a hotspot");
        let bands = [2412, 2484, 5180, 5885, 5955, 7115].map(Band::of);
        let [two, five, six] = [Band::Two, Band::Five, Band::Six];
        assert_eq!(bands, [two, two, five, five, six, six]);
    }

    #[test]
    fn the_ax200_shares_only_a_single_connection_on_the_links_own_channel() {
        let on = Use {
            connection: true,
            mhz: 2437,
            width: Width::Twenty,
        };
        assert!(beside(AX200, &[], 5745));
        for mhz in [2437, 5745] {
            let station = Use { mhz, ..on };
            let wide = Use {
                width: Width::Other,
                ..station
            };
            let hotspot = Use {
                connection: false,
                ..station
            };
            assert!(beside(AX200, &[station], mhz), "{mhz} MHz");
            assert!(!beside(AX200, &[station, station], mhz));
            assert!(!beside(AX200, &[wide], mhz));
            assert!(!beside(AX200, &[hotspot], mhz));
            for other in [2412, 2437, 2462, 5220, 5745, 5765, 6695] {
                assert_eq!(beside(AX200, &[station], other), other == mhz);
            }
        }
        for mhz in [2412, 2462, 5220, 5765, 6695] {
            assert!(!beside(AX200, &[Use { mhz, ..on }], mhz));
        }
        for device in ["0x8086:0x272b", "0x8086:0x2725", ""] {
            assert_ne!(named("iwlwifi", device, |m| m == "iwlmvm"), AX200);
        }
    }

    #[test]
    fn intel_s_driver_goes_by_its_second_part() {
        let ax200 = "0x8086:0x2723";
        assert_eq!(named("iwlwifi", ax200, |m| m == "iwlmvm"), AX200);
        assert_eq!(named("iwlwifi", ax200, |m| m == "iwlmld"), "iwlmld");
        assert_eq!(named("iwlwifi", ax200, |_| false), "iwlwifi");
        assert_eq!(named("mt7921e", "0x14c3:0x0616", |_| true), "mt7921e");
    }

    #[test]
    fn a_wifi_7_card_of_intel_s_is_none_of_iwlmvm_s() {
        for numbers in WIFI_7 {
            for part in ["iwlmvm", "iwlmld"] {
                let driver = named("iwlwifi", numbers, |m| m == part);
                assert!(driver != "iwlmvm", "{numbers} with {part}: {driver}");
            }
        }
    }
}
