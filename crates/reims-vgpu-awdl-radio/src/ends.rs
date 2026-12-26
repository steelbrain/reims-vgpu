//! How the host's own connection ended, as the kernel tells it: by the computer's or the network's
//! own choice, as where the user leaves, the computer goes to another access point or the network is
//! switched off, or for no reason that either gave, as where the card heard nothing more. Only the
//! second can be the link's doing.

use crate::attributes::{number, read};

/// The event of a connection's end, and its attributes (`enum nl80211_commands` and
/// `enum nl80211_attrs` in include/uapi/linux/nl80211.h).
const DISCONNECT: u8 = 48;
const CARD: u16 = 1;
const REASON: u16 = 54;
const BY_NETWORK: u16 = 71;
/// The reasons of one that leaves, or hands the other on (IEEE 802.11, table 9-49): 3 and 8, and 12
/// for a better access point.
const CHOSEN: [u16; 3] = [3, 8, 12];
/// "Unspecified", which Linux gives the old access point as the computer goes to another one
/// (net/mac80211/mlme.c, `ieee80211_mgd_auth` and `ieee80211_mgd_assoc`).
const UNSPECIFIED: u16 = 1;
/// "The authentication before isn't valid any more", which a program gives where the computer joins the
/// access point again that it is on: the kernel takes no other authentication there until the
/// connection ended (wpa_supplicant's src/drivers/driver_nl80211.c). The kernel gives it to none of its
/// own ends.
const AGAIN: u16 = 2;

/// The end of a connection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct End {
    /// The number of the card it was on.
    pub card: u32,
    /// Whether one side chose it.
    pub chosen: bool,
    /// The reason given (IEEE 802.11, table 9-49).
    pub reason: Option<u16>,
    /// Whether the network gave it.
    pub by_network: bool,
}

impl std::fmt::Display for End {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let how = if self.chosen { "ended" } else { "lost" };
        match (self.reason, self.by_network) {
            (None, _) => write!(f, "{how}, with no reason given"),
            (Some(reason), true) => write!(f, "{how}, reason {reason} from the network"),
            (Some(reason), false) => write!(f, "{how}, reason {reason} from this computer"),
        }
    }
}

/// The end that the event in `body` tells of.
pub fn end(body: &[u8]) -> Option<End> {
    let (head, attributes) = body.split_at_checked(4)?;
    if *head.first()? != DISCONNECT {
        return None;
    }
    let of = |wanted: u16| {
        let mut all = read(attributes).filter(move |(kind, _)| *kind == wanted);
        all.next().map(|(_, value)| value)
    };
    let reason = of(REASON).and_then(|r| r.first_chunk()).copied();
    let reason = reason.map(u16::from_ne_bytes);
    let by_network = of(BY_NETWORK).is_some();
    Some(End {
        card: of(CARD).and_then(number)?,
        // One with no reason says nothing against anyone.
        chosen: reason.is_none_or(|r| {
            CHOSEN.contains(&r) || [UNSPECIFIED, AGAIN].contains(&r) && !by_network
        }),
        reason,
        by_network,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attributes::Attributes;

    fn told(command: u8, reason: Option<u16>, by_network: bool) -> Option<End> {
        let mut a = Attributes::default().number(CARD, 7).number(3, 2);
        if let Some(reason) = reason {
            a = a.with(REASON, &reason.to_ne_bytes());
        }
        if by_network {
            a = a.with(BY_NETWORK, &[]);
        }
        end(&[&[command, 1, 0, 0][..], a.bytes()].concat())
    }

    #[test]
    fn a_connection_that_either_side_ends_is_nobody_s_loss() {
        for (reason, by_network) in [
            (Some(3), false), // the user leaves, or switches it off
            (Some(1), false), // the computer goes to another access point
            (Some(2), false), // it joins the same one again
            (Some(3), true),  // the access point is switched off
            (Some(12), true), // the network hands the computer on
            (None, false),
        ] {
            let chosen = End {
                card: 7,
                chosen: true,
                reason,
                by_network,
            };
            assert_eq!(told(DISCONNECT, reason, by_network), Some(chosen));
        }
    }

    #[test]
    fn one_that_nobody_chose_is_a_loss() {
        // The card heard nothing more; the network missed the computer; no word why.
        for (reason, by_network) in [(4, false), (4, true), (2, true), (1, true)] {
            let end = told(DISCONNECT, Some(reason), by_network).unwrap();
            assert!(!end.chosen, "{reason}");
        }
        let said = |reason, by_network| told(DISCONNECT, reason, by_network).unwrap().to_string();
        assert_eq!(said(Some(4), false), "lost, reason 4 from this computer");
        assert_eq!(said(Some(3), true), "ended, reason 3 from the network");
        assert_eq!(said(None, false), "ended, with no reason given");
    }

    #[test]
    fn nothing_else_is_an_end() {
        assert_eq!(told(46, Some(4), false), None);
        assert_eq!(end(&[DISCONNECT, 1, 0, 0]), None);
        assert_eq!(end(&[]), None);
    }
}
