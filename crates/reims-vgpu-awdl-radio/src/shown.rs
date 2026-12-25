//! Whether the link may be on a card beside the computer's own connection.
//!
//! No driver says so, and to try it costs what it asks about: on an Intel BE200 (iwlmld, firmware
//! 106, Linux 7.2.8) the firmware crashed 0.2 s after the link's interfaces came beside a connection
//! on 6 GHz, twice of two tries, and the computer was off its network for 9 s (measured). So a card
//! is tried, and has the link, beside a connection only where a run of this project has shown its
//! driver to keep one so. Any other has it while the computer uses the card for nothing.
//!
//! Where a connection comes while such a card has the link, the kernel's first word of it is that of
//! the access point's entry (net/mac80211/mlme.c, `ieee80211_prep_connection`, which gives the
//! interface its channel), and it holds its lock until the first authentication is on its way: the
//! link leaves only after that, and is beside the beginning of the connection for a moment.

/// The drivers that kept a connection beside the link, and what showed it. A driver comes in with a
/// run on a real card that was connected all the while: runs on cards with no connection say nothing
/// here.
const SHOWN: &[(&str, &str)] = &[(
    "mac80211_hwsim",
    "the kernel's made-up card: tools/hwsim-guest.sh, case 9",
)];

/// Whether `driver` was shown to keep one.
pub fn keeps_a_connection(driver: &str) -> bool {
    SHOWN.iter().any(|(name, _)| *name == driver)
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
        assert!(keeps_a_connection("mac80211_hwsim"));
        for driver in ["iwlmld", "iwlmvm", "iwlwifi", "mt7921e", "ath11k_pci", ""] {
            assert!(!keeps_a_connection(driver), "{driver}");
        }
    }

    #[test]
    fn intel_s_driver_goes_by_its_second_part() {
        assert_eq!(named("iwlwifi", |m| m == "iwlmvm"), "iwlmvm");
        assert_eq!(named("iwlwifi", |m| m == "iwlmld"), "iwlmld");
        assert_eq!(named("iwlwifi", |_| false), "iwlwifi");
        assert_eq!(named("mt7921e", |_| true), "mt7921e");
    }
}
