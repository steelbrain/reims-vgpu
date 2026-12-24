//! What the radios of a host's own ([`Radio`]) have in common: how the station's calls reach the
//! radio's thread, how often a host on a network scans, and what a network's channel, width and
//! rate are told as.

use std::io;
use std::sync::Arc;
use std::sync::mpsc::Sender;
#[cfg(any(windows, test))]
use std::time::Duration;
use std::time::Instant;

use parking_lot::Mutex;

use super::{Band, Generation, Join, Name, Radio, Secret, Security};

/// What was asked last about scans.
pub(super) enum Look {
    For(Option<Name>),
    Stop,
}

/// What was asked last about joins.
pub(super) enum Way {
    To(Join),
    GiveUp,
}

/// What a radio was asked and its thread has not taken yet: the newest alone, which each time
/// makes up for the ones before it, so that a guest that asks without end fills no memory.
#[derive(Default)]
pub(super) struct Waiting {
    pub(super) look: Option<Look>,
    /// To leave, before `way`.
    pub(super) leave: bool,
    pub(super) way: Option<Way>,
}

/// What does on a radio's thread what the station asked, as [`Radio`] says it.
pub(super) trait Does {
    fn scan(&mut self, name: Option<&Name>, now: Instant);
    fn stop_scan(&mut self);
    fn join(&mut self, join: Join, now: Instant);
    fn give_up_join(&mut self, now: Instant);
    fn leave(&mut self, now: Instant);
}

impl Waiting {
    pub(super) fn is_empty(&self) -> bool {
        self.look.is_none() && !self.leave && self.way.is_none()
    }

    /// Any join is over with it.
    pub(super) fn leave(&mut self) {
        self.leave = true;
        self.way = None;
    }

    pub(super) fn carry_out(self, by: &mut impl Does, now: Instant) {
        match self.look {
            Some(Look::For(name)) => by.scan(name.as_ref(), now),
            Some(Look::Stop) => by.stop_scan(),
            None => {}
        }
        if self.leave {
            by.leave(now);
        }
        match self.way {
            Some(Way::To(join)) => by.join(join, now),
            Some(Way::GiveUp) => by.give_up_join(now),
            None => {}
        }
    }
}

/// What a radio's thread is told by its [`Asker`], among what else it hears.
pub(super) trait Word: Send + 'static {
    /// Something waits ([`Waiting`]) where nothing did.
    const ASKED: Self;
    /// The radio is let go.
    const END: Self;
}

/// The station's end of a radio whose work a thread of its own does. The thread ends once this is
/// dropped.
pub(super) struct Asker<T: Word> {
    told: Sender<T>,
    waiting: Arc<Mutex<Waiting>>,
}

impl<T: Word> Asker<T> {
    /// One for the thread that takes what waits in `waiting` and hears `told`.
    pub(super) fn new(told: Sender<T>, waiting: Arc<Mutex<Waiting>>) -> Asker<T> {
        Asker { told, waiting }
    }

    fn tell(&self, word: T) {
        // The thread outlives the radio.
        let _ = self.told.send(word);
    }

    fn ask(&self, ask: impl FnOnce(&mut Waiting)) {
        let mut waiting = self.waiting.lock();
        let first = waiting.is_empty();
        ask(&mut waiting);
        drop(waiting);
        if first {
            self.tell(T::ASKED);
        }
    }
}

impl<T: Word> Radio for Asker<T> {
    fn scan(&mut self, name: Option<&Name>) {
        self.ask(|waiting| waiting.look = Some(Look::For(name.cloned())));
    }

    fn stop_scan(&mut self) {
        self.ask(|waiting| waiting.look = Some(Look::Stop));
    }

    fn join(&mut self, join: Join) {
        self.ask(|waiting| waiting.way = Some(Way::To(join)));
    }

    fn give_up_join(&mut self) {
        self.ask(|waiting| waiting.way = Some(Way::GiveUp));
    }

    fn leave(&mut self) {
        self.ask(Waiting::leave);
    }
}

impl<T: Word> Drop for Asker<T> {
    fn drop(&mut self) {
        self.tell(T::END);
    }
}

/// While the host is on a network, its radio leaves the channel for each scan, and some lose the
/// link by it: an MT7921 did again and again, and had it back 7 s later each time. macOS asks for
/// scans at short intervals and in parts, so for this long after one it is answered with what is
/// known.
#[cfg(any(windows, test))]
const SCANS_APART: Duration = Duration::from_secs(60);

/// When the radio scans for the guest.
#[cfg(any(windows, test))]
#[derive(Default)]
pub(super) struct Scans {
    /// When the radio was last asked for a scan or ended one, whoever wanted it.
    scanned: Option<Instant>,
    /// The names the radio was asked to look for in the last [`SCANS_APART`], and when.
    sought: Vec<(Name, Instant)>,
    /// A scan has been answered with what is known, which the log says once.
    spared: bool,
}

#[cfg(any(windows, test))]
impl Scans {
    /// The radio has ended a scan, whoever wanted it.
    pub(super) fn ended(&mut self, now: Instant) {
        self.scanned = Some(now);
    }

    /// The radio did not take the last scan, or is another now: the next is asked for again.
    pub(super) fn forget(&mut self) {
        self.scanned = None;
        self.sought.clear();
    }

    /// Whether the radio is to scan for the guest, which then counts as asked for. Where not, the
    /// answer is what is known. While the host is `on` a network that is so for [`SCANS_APART`]
    /// after the last scan, unless the name is one that was neither `heard` nor looked for in that
    /// time: a person who joins a network that hides its name does not wait.
    pub(super) fn due(&mut self, on: bool, name: Option<&Name>, heard: bool, now: Instant) -> bool {
        let recent = |then: Instant| now.duration_since(then) < SCANS_APART;
        self.sought.retain(|(_, sought)| recent(*sought));
        let new = name.is_some_and(|name| {
            let sought = self.sought.iter().any(|(sought, _)| sought == name);
            !sought && !heard
        });
        if on && !new && self.scanned.is_some_and(recent) {
            if !std::mem::replace(&mut self.spared, true) {
                log::info!(target: "reims_vgpu::station",
                    "station: the host is on a network: it scans for the guest once a minute at most");
            }
            return false;
        }
        self.scanned = Some(now);
        self.sought.extend(name.map(|name| (name.clone(), now)));
        true
    }
}

pub(super) fn thread(name: &str, body: impl FnOnce() + Send + 'static) -> io::Result<()> {
    #[allow(
        clippy::disallowed_types,
        reason = "the radio's own threads, which call no driver"
    )]
    std::thread::Builder::new().name(name.into()).spawn(body)?;
    Ok(())
}

#[allow(
    clippy::disallowed_methods,
    reason = "the time a host's service takes, which no guest's clock knows of"
)]
pub(super) fn now() -> Instant {
    Instant::now()
}

/// Whether a network of the security `offered` lets in a station that comes with `asked`.
pub(super) fn admits(offered: Security, asked: Security) -> bool {
    offered == asked
        || offered == Security::Wpa2Wpa3 && asked != Security::Open
        || asked == Security::Wpa2Wpa3 && offered != Security::Open
}

/// The key as a host's service takes one that is no password: 64 hex digits.
pub(super) fn hex(key: &[u8]) -> Secret {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut text = Secret(Vec::with_capacity(2 * key.len()));
    for byte in key {
        text.0.push(DIGITS[usize::from(byte >> 4)]);
        text.0.push(DIGITS[usize::from(byte & 15)]);
    }
    text
}

/// The band and channel of `frequency` in MHz.
pub(super) fn channel(frequency: i64) -> Option<(Band, u8)> {
    let (band, channel) = match frequency {
        2412..=2472 => (Band::Two, (frequency - 2407) / 5),
        2484 => (Band::Two, 14),
        5160..=5885 => (Band::Five, (frequency - 5000) / 5),
        5935 => (Band::Six, 2),
        5955..=7115 => (Band::Six, (frequency - 5950) / 5),
        _ => return None,
    };
    Some((band, u8::try_from(channel).ok()?))
}

/// The width a network is told with, of the `width` it has, and the channel in its middle.
pub(super) fn block(band: Band, channel: u8, width: i64) -> (u16, u8) {
    // The first and last channels of the runs that wider blocks are cut from.
    let runs: &[(u8, u8)] = match band {
        Band::Two => &[],
        Band::Five => &[(36, 64), (100, 144), (149, 177)],
        Band::Six => &[(1, 233)],
    };
    let run = runs
        .iter()
        .find(|run| (run.0..=run.1).contains(&channel) && (channel - run.0).is_multiple_of(4));
    if let Some((first, last)) = run {
        for (told, channels) in [(160, 8), (80, 4), (40, 2)] {
            let lowest = first + (channel - first) / (4 * channels) * (4 * channels);
            let highest = u16::from(lowest) + 4 * (u16::from(channels) - 1);
            if width >= i64::from(told) && highest <= u16::from(*last) {
                return (told, lowest + 2 * (channels - 1));
            }
        }
    }
    (20, channel)
}

/// The modulation and coding index and the streams of `kbps`, with the short guard interval.
pub(super) fn coding(generation: Generation, width: u16, kbps: u32) -> (u8, u8) {
    // Six times the data bits a subcarrier carries in a symbol, by index.
    const BITS: [u32; 10] = [3, 6, 9, 12, 18, 24, 27, 30, 36, 40];
    let indices = match generation {
        Generation::Legacy => return (0, 1),
        Generation::N => 8,
        _ => 10,
    };
    let carriers = match width {
        ..40 => 52,
        40 => 108,
        80 => 234,
        _ => 468,
    };
    for streams in 1..=4 {
        for (mcs, bits) in BITS.iter().take(indices).enumerate() {
            // A symbol takes 3.6 µs. Rates are said rounded, so half a percent less is enough.
            let rate = carriers * bits * u32::from(streams) * 10_000 / 216;
            if rate + rate / 200 >= kbps {
                return (mcs as u8, streams);
            }
        }
    }
    (indices as u8 - 1, 4)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn channels_of_the_three_bands() {
        for (frequency, band, number) in [
            (2412, Band::Two, 1),
            (2472, Band::Two, 13),
            (2484, Band::Two, 14),
            (5180, Band::Five, 36),
            (5885, Band::Five, 177),
            (5955, Band::Six, 1),
            (7115, Band::Six, 233),
        ] {
            assert!(channel(frequency) == Some((band, number)), "{frequency}");
        }
        assert!(channel(0).is_none() && channel(4920).is_none() && channel(60_480).is_none());
    }

    /// The blocks of IEEE Std 802.11-2020, Annex E: 42, 106, 155 and so on are the middles
    #[test]
    fn width_and_its_middle() {
        for (band, primary, width, told) in [
            (Band::Two, 6, 40, (20, 6)),
            (Band::Five, 36, 20, (20, 36)),
            (Band::Five, 40, 40, (40, 38)),
            (Band::Five, 48, 80, (80, 42)),
            (Band::Five, 60, 160, (160, 50)),
            (Band::Five, 104, 80, (80, 106)),
            (Band::Five, 144, 160, (80, 138)),
            (Band::Five, 157, 80, (80, 155)),
            (Band::Five, 165, 0, (20, 165)),
            (Band::Six, 1, 160, (160, 15)),
            (Band::Six, 37, 320, (160, 47)),
            (Band::Six, 233, 80, (20, 233)),
            (Band::Six, 2, 20, (20, 2)),
        ] {
            assert_eq!(block(band, primary, width), told, "channel {primary}");
        }
    }

    /// 802.11n's 72.2 and 144.4, 802.11ac's 433.3 and 866.7 Mbit/s, and what no rate reaches
    #[test]
    fn coding_of_known_rates() {
        assert_eq!(coding(Generation::N, 20, 72_200), (7, 1));
        assert_eq!(coding(Generation::N, 20, 144_400), (7, 2));
        assert_eq!(coding(Generation::Ac, 80, 433_300), (9, 1));
        assert_eq!(coding(Generation::Ac, 80, 866_700), (9, 2));
        assert_eq!(coding(Generation::Ac, 160, 9_999_999), (9, 4));
        assert_eq!(coding(Generation::Legacy, 20, 54_000), (0, 1));
        assert_eq!(coding(Generation::N, 20, 0), (0, 1));
    }
}
