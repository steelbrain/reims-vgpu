//! What the program says of this computer's Wi-Fi card: asked of the service, which has tried it,
//! or, where none runs, by what the driver says alone.

use std::io::{self, ErrorKind, Read, Write};
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::time::Duration;

use reims_vgpu_awdl::service::{Channels, Inbox, Order, Report};

use crate::card::{Card, Interface, LeftOut, No, NoSessions, place, sessions, too_wide, uses};
use crate::host::Seat;
use crate::kernel::Wifi;
use crate::shown::{self, Band, Use};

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
/// the channels that `about` takes from it. That says too what is known of the card beside a
/// connection of the computer's.
///
/// # Errors
/// The kernel's.
pub fn driver_s(
    only: Option<u32>,
    mut about: impl FnMut(&mut Card, &mut Vec<Interface>) -> Stands,
) -> io::Result<Says> {
    let mut wifi = Wifi::new()?;
    let (mut cards, mut there) = (wifi.cards()?, wifi.interfaces()?);
    cards.retain(|c| only.is_none_or(|n| n == c.number));
    let about: Vec<_> = cards.iter_mut().map(|c| about(c, &mut there)).collect();
    let said: Vec<_> = (cards.iter().zip(about))
        .map(|(card, stands)| Said {
            channels: card.channels,
            bands: card.bands.clone(),
            place: place(card, &there, Channels::ALL),
            uses: uses(card, &there),
            stands,
        })
        .collect();
    let (says, can) = told(&said);
    let wide = cards
        .iter()
        .find_map(|c| too_wide(c, &there))
        .filter(|_| can);
    let says = match wide {
        Some(channel) => format!("{says} {}", LeftOut::Wide.says(channel)),
        None => says,
    };
    // As the service gives a guest the first card with a place.
    let its = cards.iter().zip(&said).find(|(_, s)| s.has_a_place());
    let airplay = its.map(|(card, _)| sessions(card, &there));
    Ok(Says { says, can, airplay })
}

/// [`driver_s`]'s `about` where nothing is known of the cards but their drivers.
pub fn by_its_driver(card: &mut Card, _: &mut Vec<Interface>) -> Stands {
    let driver = Seat::of(card.number).map_or_else(String::new, |seat| seat.driver);
    Stands { driver }
}

/// What is known of a card beside a connection of the computer's.
#[derive(Default)]
pub struct Stands {
    /// Its driver's name, by which a run may have shown it ([`shown`]). Empty where the kernel doesn't
    /// tell it.
    pub driver: String,
}

impl Stands {
    /// Whether it stands all these.
    fn all(&self, uses: &[Use], mhz: u32) -> bool {
        shown::beside(&self.driver, uses, mhz)
    }

    /// Whether the link stays off it altogether.
    fn stops(&self) -> bool {
        shown::stops(&self.driver)
    }
}

/// A driver's name, to be put behind "its driver"; nothing where the kernel doesn't tell it.
pub fn named(driver: &str) -> String {
    if driver.is_empty() {
        String::new()
    } else {
        format!(" {driver}")
    }
}

/// What there is to say of a card.
struct Said {
    /// How many channels it has.
    channels: u32,
    /// The bands it has.
    bands: Vec<Band>,
    /// Its place for the link, or why it has none.
    place: Result<(u8, u32), No>,
    /// How the computer uses the card itself, and what is known of it beside that.
    uses: Vec<Use>,
    stands: Stands,
}

impl Said {
    /// Whether the link has a place there now.
    fn has_a_place(&self) -> bool {
        !self.stands.stops()
            && self
                .place
                .is_ok_and(|(_, mhz)| self.stands.all(&self.uses, mhz))
    }

    /// Whether it carries the link beside a connection on every band it has.
    fn keeps(&self) -> bool {
        shown::on_each_of(&self.stands.driver, &self.bands)
            && shown::keeps(&self.stands.driver, &self.uses)
    }
}

/// The names of `bands`, for a sentence.
fn names(bands: &[Band]) -> String {
    let names: Vec<_> = bands.iter().map(Band::to_string).collect();
    names.join(" or ")
}

/// The line for these cards, and whether one of them can.
fn told(said: &[Said]) -> (String, bool) {
    // One that gets no link says nothing of another that can, or may.
    let others = || said.iter().filter(|s| !s.stands.stops());
    let one = |of: &dyn Fn(&Said) -> bool| others().find(|s| of(s));
    let kept = |of: &dyn Fn(&Said) -> bool| one(&|s| s.keeps() && of(s)).is_some();
    let shown = |s: &Said| shown::bands(&s.stands.driver);
    let no = |no: No| one(&|s| s.place == Err(no)).is_some();
    if kept(&|s| s.place.is_ok() && s.channels > 1) {
        let says =
            "This computer's Wi-Fi card can carry AirDrop for a VM beside its own connection.";
        (says.into(), true)
    } else if kept(&|s| matches!(s.place, Ok(_) | Err(No::Now)))
        || one(&|s| s.channels == 1 && !shown(s).is_empty() && s.has_a_place()).is_some()
    {
        let says = "This computer's Wi-Fi card can carry AirDrop for a VM only while the computer is \
                    connected on channel 6, 44 or 149, as the card has one channel.";
        (says.into(), true)
    } else if let Some(card) = one(&|s| s.has_a_place() && s.channels > 1 && !shown(s).is_empty()) {
        let says = format!(
            "This computer's Wi-Fi card can carry AirDrop for a VM, also while the computer is \
             connected on {} GHz.",
            names(shown(card))
        );
        (says, true)
    } else if one(&|s| s.stands.driver == shown::AX200 && s.has_a_place()).is_some() {
        let says = "This computer's Intel AX200 can carry AirDrop for a VM while idle or connected \
                    on channel 6 at 20 MHz or channel 149 at 20 or 80 MHz.";
        (says.into(), true)
    } else if one(&Said::has_a_place).is_some() {
        let says = "This computer's Wi-Fi card can carry AirDrop for a VM as long as the computer \
                    doesn't use that card itself, for a connection or a hotspot.";
        (says.into(), true)
    } else if let Some(card) = one(&|s| s.place.is_ok() && !shown(s).is_empty()) {
        let says = format!(
            "AirDrop for VMs is off for now while this computer uses its Wi-Fi card this way: we have \
             shown that the card's driver{} keeps a connection beside AirDrop's link on {} GHz, and \
             not on another band or with a hotspot. To use AirDrop, connect the computer there or by \
             cable, turn off its hotspot, and start the VM a minute later.",
            named(&card.stands.driver),
            names(shown(card))
        );
        (says, false)
    } else if one(&|s| s.stands.driver == shown::AX200 && s.place.is_ok()).is_some() {
        let says = "AirDrop for VMs is off. The Intel AX200 can share a single connection on \
                    channel 6 at 20 MHz or channel 149 at 20 or 80 MHz. A hotspot needs the \
                    card to itself.";
        (says.into(), false)
    } else if let Some(card) = one(&|s| s.place.is_ok()) {
        let says = format!(
            "AirDrop for VMs is off for now while this computer uses its Wi-Fi card: we haven't \
             shown yet that the card's driver{} keeps a connection beside AirDrop's link. To use \
             AirDrop, connect the computer by cable, disconnect it from Wi-Fi, turn off its \
             hotspot, and start the VM a minute later.",
            named(&card.stands.driver)
        );
        (says, false)
    } else if let Some(card) = one(&|s| s.place == Err(No::Now)) {
        let says = format!(
            "AirDrop for VMs is off for now on this computer's Wi-Fi card: the card has one channel, \
             and we haven't shown yet that its driver{} keeps a connection beside AirDrop's link.",
            named(&card.stands.driver)
        );
        (says, false)
    } else if no(No::Channels) {
        let says = "This computer's Wi-Fi card can't carry AirDrop for a VM here: it may start no \
                    link of its own on channel 6, 44 or 149.";
        (says.into(), false)
    } else if no(No::Listener) {
        let says = "This computer's Wi-Fi card can't carry AirDrop for a VM: its driver doesn't let \
                    programs listen to other devices, which AirDrop needs.";
        (says.into(), false)
    } else if let Some(card) = said.iter().find(|s| s.stands.stops()) {
        let says = format!(
            "AirDrop for VMs is off for now on this computer's Wi-Fi card, whether the computer uses \
             the card or not: in our test, a card whose driver is of the same family as this one's, \
             {}, stopped, didn't come back by itself and held up the computer's network. We haven't \
             found out why yet.",
            card.stands.driver
        );
        (says, false)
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
        let (says, can) = told(&[card(2, Err(No::Listener), false, true)]);
        assert!(!can && says.contains("listen to other devices"), "{says}");
        // Another card's reason, and one that can.
        let (says, _) = told(&[card(1, Err(No::Card), false, true)]);
        assert!(says.contains("second link"), "{says}");
        let two = [
            card(2, Err(No::Listener), false, true),
            card(2, PLACE, true, true),
        ];
        assert!(told(&two).1);
    }

    const PLACE: Result<(u8, u32), No> = Ok((6, 2437));

    /// One whose driver was `shown` for connections on every band, or for none, and which the computer
    /// uses for one on 6 GHz.
    fn card(channels: u32, place: Result<(u8, u32), No>, shown: bool, used: bool) -> Said {
        let six = Use {
            width: shown::Width::Twenty,
            connection: true,
            mhz: 6295,
        };
        Said {
            channels,
            bands: shown::EVERY.into(),
            place,
            uses: if used { vec![six] } else { Vec::new() },
            stands: Stands {
                driver: if shown { "mac80211_hwsim" } else { "iwlmld" }.into(),
            },
        }
    }

    #[test]
    fn the_ax200_reports_the_same_limit_the_service_applies() {
        let mut its = card(2, PLACE, false, false);
        its.stands.driver = shown::AX200.into();
        its.uses.push(Use {
            connection: true,
            mhz: 2437,
            width: shown::Width::Twenty,
        });
        for (channel, mhz) in [(6, 2437), (149, 5745)] {
            its.place = Ok((channel, mhz));
            its.uses[0].mhz = mhz;
            use shown::Width::{Eighty, Other, Twenty};
            for width in [Twenty, Eighty(5775), Other] {
                its.uses[0].width = width;
                let (says, can) = told(std::slice::from_ref(&its));
                assert_eq!(
                    can,
                    width == Twenty || channel == 149 && width == Eighty(5775)
                );
                assert!(says.contains("channel 6 at 20 MHz or channel 149 at 20 or 80 MHz"));
            }
        }
    }

    #[test]
    fn a_card_whose_driver_was_not_shown_can_only_while_the_computer_does_not_use_it() {
        for (channels, place, shown, used, can, part) in [
            (2, PLACE, true, true, true, "beside its own connection"),
            (2, PLACE, false, false, true, "doesn't use that card itself"),
            (2, PLACE, false, true, false, "off for now while"),
            (1, Err(No::Now), true, true, true, "one channel"),
            (1, Err(No::Now), false, false, false, "off for now on"),
            (1, PLACE, false, true, false, "off for now while"),
        ] {
            let said = card(channels, place, shown, used);
            let has = said.has_a_place();
            let (says, did) = told(&[said]);
            assert_eq!((did, says.contains(part)), (can, true), "{says}");
            assert!(can || !has, "{says}");
        }
        // One whose driver the kernel doesn't tell.
        let nameless = Said {
            stands: Stands::default(),
            ..card(2, PLACE, false, true)
        };
        let (says, can) = told(&[nameless]);
        assert!(
            !can && says.contains("the card's driver keeps a connection"),
            "{says}"
        );
        // One that was shown, beside a connection and beside a hotspot.
        for (connection, can, part) in [
            (true, true, "beside its own connection"),
            (
                false,
                false,
                "on 2.4 or 5 or 6 GHz, and not on another band",
            ),
        ] {
            let mut shown = card(2, PLACE, false, false);
            shown.stands.driver = "mac80211_hwsim".into();
            shown.uses = vec![Use {
                width: shown::Width::Twenty,
                connection,
                mhz: 2437,
            }];
            let (says, did) = told(&[shown]);
            assert_eq!((did, says.contains(part)), (can, true), "{says}");
        }
    }

    /// Connected or not.
    #[test]
    fn a_card_that_gets_no_link_is_told_as_that_and_hides_no_other() {
        let stops = |place, used| {
            let mut its = card(2, place, false, used);
            its.stands.driver = "mt7921e".into();
            its
        };
        for place in [PLACE, Err(No::Now), Err(No::Listener), Err(No::Card)] {
            for used in [true, false] {
                let its = stops(place, used);
                assert!(!its.has_a_place());
                let (says, can) = told(&[its]);
                let part = "whether the computer uses the card or not";
                assert!(!can && says.contains(part), "{says}");
                assert!(says.contains("this one's, mt7921e, stopped"), "{says}");
            }
        }
        let with = |other| told(&[stops(PLACE, false), other]);
        assert!(with(card(2, PLACE, false, false)).1);
        let (says, can) = with(card(2, PLACE, false, true));
        assert!(!can && says.contains("driver iwlmld keeps"), "{says}");
    }

    #[test]
    fn a_card_that_was_shown_on_some_bands_can_beside_a_connection_on_one_of_them() {
        let on = |mhz: &[u32], connection| {
            let mut its = card(2, PLACE, false, false);
            its.stands.driver = shown::tests::SOME.into();
            its.uses = mhz
                .iter()
                .map(|&mhz| Use {
                    connection,
                    mhz,
                    width: shown::Width::Twenty,
                })
                .collect();
            told(&[its])
        };
        for (mhz, connection, can) in [
            (&[][..], true, true),
            (&[2437], true, true),
            (&[5745], true, true),
            (&[6295], true, false),
            (&[5745, 6295], true, false),
            (&[5745], false, false),
        ] {
            let (says, did) = on(mhz, connection);
            let part = if can {
                "also while the computer is connected on 2.4 or 5 GHz."
            } else {
                "driver some-bands keeps a connection beside AirDrop's link on 2.4 or 5 GHz, and not on \
                 another band or with a hotspot"
            };
            assert_eq!((did, says.contains(part)), (can, true), "{mhz:?}: {says}");
        }
    }

    #[test]
    fn a_card_that_was_shown_on_every_band_it_has_is_told_as_one_that_can() {
        let mut its = card(2, PLACE, false, false);
        its.stands.driver = shown::tests::SOME.into();
        its.bands = vec![Band::Two, Band::Five];
        let (says, can) = told(&[its]);
        assert!(
            can && says.ends_with("beside its own connection."),
            "{says}"
        );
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
