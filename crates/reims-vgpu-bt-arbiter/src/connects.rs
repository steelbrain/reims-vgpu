//! How the guest's classic connects and pairings that came to nothing ended, for a report on them:
//! what ended each, the controller's status for it, and what else the adapter did as it began,
//! never whose device it was. The first [`LOGGED_MOST`] are logged as they come, as a person makes
//! them one at a time and their times tell; all are counted.

use std::collections::BTreeMap;

/// The most endings logged as they come, in the arbiter's life.
const LOGGED_MOST: u64 = 100;

/// What ended a connect of the guest's, or its pairing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Ending {
    /// The device has a link to the host, or one it asks for.
    HostHas,
    /// The host's own connect to the device is under way.
    HostConnects,
    /// The arbiter refused it for another reason.
    Refused,
    /// R refused it.
    RefusedByR,
    /// R's page of the device ended without a link.
    Failed,
    /// The arbiter cancelled it for the host's connect, to make it again after.
    GaveWay,
    /// The link's authentication failed.
    PairingFailed,
    /// The device refused the host's key; the guest then pairs by itself.
    KeyRefused,
    /// The link ended before any authentication on it did.
    LinkEnded,
}

impl Ending {
    /// What the log says of it.
    fn said(self) -> &'static str {
        match self {
            Ending::HostHas => "the guest's connect was refused: the host has the device",
            Ending::HostConnects => "the guest's connect was refused: the host connects the device",
            Ending::Refused => "the guest's connect was refused by the service",
            Ending::RefusedByR => "the guest's connect was refused by the adapter",
            Ending::Failed => "the guest's connect failed",
            Ending::GaveWay => "the guest's connect gave way to the host's",
            Ending::PairingFailed => "the guest's pairing failed",
            Ending::KeyRefused => "the device refused the host's key for the guest",
            Ending::LinkEnded => "the guest's link ended before a pairing on it",
        }
    }
}

/// What else the adapter did.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Beside {
    /// The host looks for devices, or did a moment ago.
    HostSearches,
    /// R reads a device's name.
    Name,
    /// R makes an LE link.
    LeConnect,
    /// Nothing that the arbiter knows of.
    Nothing,
}

impl Beside {
    /// What the log says of it.
    fn said(self) -> &'static str {
        match self {
            Beside::HostSearches => "while the host searched",
            Beside::Name => "while the adapter read a name",
            Beside::LeConnect => "while the adapter made an LE link",
            Beside::Nothing => "with nothing beside it",
        }
    }
}

/// The endings, by what the log says of each.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Connects {
    by: BTreeMap<(Ending, u8, Beside), u64>,
}

impl Connects {
    /// Counts one that ended so, with `status`, and logs it while few came: true where it did.
    pub fn note(&mut self, ending: Ending, status: u8, beside: Beside) -> bool {
        let logs = self.by.values().sum::<u64>() < LOGGED_MOST;
        let n = self.by.entry((ending, status, beside)).or_insert(0);
        *n = n.saturating_add(1);
        if logs {
            let (ending, beside) = (ending.said(), beside.said());
            log::info!("bt arbiter: {ending}, status 0x{status:02x}, {beside}");
        }
        logs
    }

    /// Each ending that came, in words, with its count.
    pub fn all(&self) -> Vec<(String, u64)> {
        let said = |(ending, status, beside): &(Ending, u8, Beside)| {
            let (ending, beside) = (ending.said(), beside.said());
            format!("{ending}, status 0x{status:02x}, {beside}")
        };
        self.by.iter().map(|(k, n)| (said(k), *n)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::{Beside, Connects, Ending, LOGGED_MOST};

    /// The same ending is one count, another status or time another; past the most, they are
    /// counted and no longer logged.
    #[test]
    fn endings_are_counted_by_what_the_log_says() {
        let mut c = Connects::default();
        for n in 0..LOGGED_MOST {
            let beside = if n % 2 == 0 {
                Beside::Nothing
            } else {
                Beside::HostSearches
            };
            assert!(c.note(Ending::Failed, 0x04, beside));
        }
        assert!(!c.note(Ending::HostHas, 0x0b, Beside::Nothing));
        let all = [
            (
                "the guest's connect was refused: the host has the device, status 0x0b, with \
                 nothing beside it",
                1,
            ),
            (
                "the guest's connect failed, status 0x04, while the host searched",
                50,
            ),
            (
                "the guest's connect failed, status 0x04, with nothing beside it",
                50,
            ),
        ];
        assert_eq!(c.all(), all.map(|(said, n)| (said.to_owned(), n)));
    }
}
