//! What the program says of this computer's Wi-Fi card: asked of the service, which has tried it,
//! or, where none runs, by what the driver says alone.

use std::io::{self, ErrorKind, Read, Write};
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::time::Duration;

use reims_vgpu_awdl::service::{Channels, Inbox, Order, Report};

use crate::card::{Card, Interface, LeftOut, No, NoSessions, place, sessions, too_wide};
use crate::kernel::Wifi;

/// The longest the service is waited for: longer than its try of a card that hangs.
const ANSWERS: Duration = Duration::from_secs(20);

/// What the service that listens at `path` says, as [`Says::lines`] has it, and whether the card can;
/// None where there is none, or none for this user.
///
/// # Errors
/// That it gave no answer.
pub fn ask(path: &Path) -> io::Result<Option<(String, bool)>> {
    let Ok(mut stream) = UnixStream::connect(path) else {
        return Ok(None);
    };
    stream.set_read_timeout(Some(ANSWERS))?;
    stream.write_all(&Order::Can.bytes())?;
    let mut inbox = Inbox::default();
    let mut buffer = [0; 512];
    loop {
        let len = stream.read(&mut buffer)?;
        if len == 0 {
            return Err(ErrorKind::UnexpectedEof.into());
        }
        inbox.take(buffer.get(..len).unwrap_or_default());
        if let Some(m) = inbox.message().map_err(|_| ErrorKind::InvalidData)? {
            return match Report::read(&m) {
                Some(Report::Can(can, says)) => Ok(Some((says, can))),
                _ => Err(ErrorKind::InvalidData.into()),
            };
        }
    }
}

/// What is said of this computer's Wi-Fi cards.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Says {
    /// Whether one can carry the link.
    pub says: String,
    /// Whether the link has a place on one at some time.
    pub can: bool,
    /// Whether a VM that starts now is offered to others for AirPlay, where the link has a place now.
    airplay: Option<Result<(), NoSessions>>,
}

impl Says {
    /// A line on the card, and one on AirPlay where there is something to say of it.
    pub fn lines(&self) -> String {
        let of = "for a VM that starts now";
        match self.airplay {
            None => self.says.clone(),
            Some(Ok(())) => format!(
                "{}\nThis computer's Wi-Fi can carry AirPlay {of}.",
                self.says
            ),
            Some(Err(why)) => format!(
                "{}\nThis computer's Wi-Fi can't carry AirPlay {of}: {why}.",
                self.says
            ),
        }
    }
}

/// What the drivers say of this computer's Wi-Fi cards, or of the one numbered `only`, each without
/// the channels that `leave_out` takes from it.
///
/// # Errors
/// The kernel's.
pub fn driver_s(
    only: Option<u32>,
    mut leave_out: impl FnMut(&mut Card, &mut Vec<Interface>),
) -> io::Result<Says> {
    let mut wifi = Wifi::new()?;
    let (mut cards, mut there) = (wifi.cards()?, wifi.interfaces()?);
    for card in &mut cards {
        leave_out(card, &mut there);
    }
    let of = |card: &Card| place(card, &there, Channels::ALL);
    let cards = || (cards.iter()).filter(|c| only.is_none_or(|n| n == c.number));
    let said: Vec<_> = cards().map(|c| (c.channels, of(c))).collect();
    let (says, can) = told(&said);
    let wide = cards().find_map(|c| too_wide(c, &there)).filter(|_| can);
    let says = match wide {
        Some(channel) => format!("{says} {}", LeftOut::Wide.says(channel)),
        None => says,
    };
    // As the service gives a guest the first card with a place.
    let its = cards().find(|c| of(c).is_ok());
    let airplay = its.map(|card| sessions(card, &there));
    Ok(Says { says, can, airplay })
}

/// How many channels a card has, and its place for the link or why it has none.
type Said = (u32, Result<(u8, u32), No>);

/// The line for these cards, and whether one of them can.
fn told(said: &[Said]) -> (String, bool) {
    if said.iter().any(|(channels, p)| p.is_ok() && *channels > 1) {
        let says =
            "This computer's Wi-Fi card can carry AirDrop for a VM beside its own connection.";
        (says.into(), true)
    } else if said.iter().any(|(_, p)| matches!(p, Ok(_) | Err(No::Now))) {
        let says = "This computer's Wi-Fi card can carry AirDrop for a VM only while the computer is \
                    connected on channel 6, 44 or 149, as the card has one channel.";
        (says.into(), true)
    } else if said.iter().any(|(_, p)| *p == Err(No::Channels)) {
        let says = "This computer's Wi-Fi card can't carry AirDrop for a VM here: it may start no \
                    link of its own on channel 6, 44 or 149.";
        (says.into(), false)
    } else if said.iter().any(|(_, p)| *p == Err(No::Listener)) {
        let says = "This computer's Wi-Fi card can't carry AirDrop for a VM: its driver doesn't let \
                    programs listen to other devices, which AirDrop needs.";
        (says.into(), false)
    } else if said.is_empty() {
        ("This computer has no Wi-Fi card.".into(), false)
    } else {
        let says = "This computer's Wi-Fi card can't carry AirDrop for a VM: its driver has no \
                    second link beside a connection.";
        (says.into(), false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_driver_that_keeps_the_listener_out_is_named_as_the_reason() {
        let (says, can) = told(&[(2, Err(No::Listener))]);
        assert!(!can && says.contains("listen to other devices"), "{says}");
        // Another card's reason, and one that can.
        assert!(told(&[(1, Err(No::Card))]).0.contains("second link"));
        assert!(told(&[(2, Err(No::Listener)), (2, Ok((6, 2437)))]).1);
    }

    #[test]
    fn a_second_line_says_whether_a_vm_is_offered_for_airplay_and_why_not() {
        let lines = |airplay| {
            let (says, can) = ("It can.".into(), true);
            Says { says, can, airplay }.lines()
        };
        assert_eq!(lines(None), "It can.");
        let can = "It can.\nThis computer's Wi-Fi can carry AirPlay for a VM that starts now.";
        assert_eq!(lines(Some(Ok(()))), can);
        for (no, why) in [
            (NoSessions::Channel, "a channel other than 149"),
            (NoSessions::No149, "can't start a link on channel 149"),
            (NoSessions::Several, "several channels at once"),
        ] {
            let says = lines(Some(Err(no)));
            assert!(
                says.contains("can't carry AirPlay") && says.contains(why),
                "{says}"
            );
            assert_eq!(says.lines().count(), 2);
        }
    }
}
