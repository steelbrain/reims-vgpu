//! What the radios of a host's own ([`Radio`]) have in common: how the station's calls reach the
//! radio's thread, how often a host on a network scans, which networks are shown in between, and
//! what a network's channel, width and rate are told as.

use std::io;
use std::sync::Arc;
use std::sync::mpsc::Sender;
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use super::{Band, Generation, Join, Name, Network, Radio, Secret, Security};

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
/// link by it: an MT7921 did by 10 scans of 11, and had it back 7 s later each time. macOS asks
/// for scans at short intervals and in parts, so for this long after one it is answered with what
/// is known.
const SCANS_APART: Duration = Duration::from_secs(60);
/// And for this long after one that broke the link, twice as long after the next, and so on. Each
/// one that does not break it halves the time again, so that a link lost by chance is made up for.
const BROKEN_APART: Duration = Duration::from_secs(10 * 60);
const BROKEN_APART_MAX: Duration = Duration::from_secs(4 * 60 * 60);
/// A link that breaks this long after a scan's end was broken by it: which of the two a host tells
/// first is not known.
const BREAKS_WITHIN: Duration = Duration::from_secs(2);

/// What became of the last scan for the guest while the host was on a network.
enum Last {
    Runs,
    Ended(Instant),
    /// It broke the host's link.
    Broke,
}

/// When the radio scans for the guest.
pub(super) struct Scans {
    /// What names the radio, which stays its own while it goes and comes back.
    radio: Option<Vec<u8>>,
    /// How long the radio is left alone after a scan while the host is on a network.
    apart: Duration,
    /// When the radio was last asked for a scan or ended one, whoever wanted it.
    scanned: Option<Instant>,
    /// The names the radio was asked to look for in the time `apart`, and when.
    sought: Vec<(Name, Instant)>,
    last: Option<Last>,
    /// What the log says once: a scan has been answered with what is known, and one has broken
    /// the host's link.
    spared: bool,
    broke: bool,
}

impl Default for Scans {
    fn default() -> Scans {
        Scans {
            radio: None,
            apart: SCANS_APART,
            scanned: None,
            sought: Vec::new(),
            last: None,
            spared: false,
            broke: false,
        }
    }
}

impl Scans {
    /// The radio is the one `radio` names. What scans did to another's link says nothing of its.
    pub(super) fn by(&mut self, radio: &[u8]) {
        if self.radio.as_deref() == Some(radio) {
            return;
        }
        if self.radio.replace(radio.to_vec()).is_some() {
            self.apart = SCANS_APART;
            self.forget();
        }
    }

    /// The radio has ended a scan, whoever wanted it.
    pub(super) fn ended(&mut self, now: Instant) {
        self.scanned = Some(now);
        if matches!(self.last, Some(Last::Runs)) {
            self.last = Some(Last::Ended(now));
        }
    }

    /// The host's link has broken, which neither its user nor the guest asked for: whether a scan
    /// for the guest did it.
    pub(super) fn broken(&mut self, now: Instant) -> bool {
        let by_it = match self.last {
            Some(Last::Runs) => true,
            Some(Last::Ended(end)) => now.duration_since(end) <= BREAKS_WITHIN,
            Some(Last::Broke) | None => false,
        };
        if !by_it {
            return false;
        }
        self.last = Some(Last::Broke);
        self.apart = (2 * self.apart).clamp(BROKEN_APART, BROKEN_APART_MAX);
        if !std::mem::replace(&mut self.broke, true) {
            log::info!(target: "reims_vgpu::station",
                "station: a scan for the guest broke the host's Wi-Fi link: it scans for the guest \
                 much less often while the host is on a network");
        }
        true
    }

    /// The radio did not take the last scan, or is another now: the next is asked for again.
    pub(super) fn forget(&mut self) {
        self.scanned = None;
        self.sought.clear();
        self.last = None;
    }

    /// Whether the radio is to scan for the guest, which then counts as asked for. Where not, the
    /// answer is what is known. While the host is `on` a network that is so for [`SCANS_APART`] or
    /// longer after the last scan, unless the name is one that was neither `heard` nor looked for
    /// in that time. While a file `goes` over the guest's direct link, even the first scan
    /// and a search by name would take the card off the link's channel. Answer from the host's
    /// list and leave the search due for when the guest asks again.
    pub(super) fn due(
        &mut self,
        on: bool,
        goes: bool,
        name: Option<&Name>,
        heard: bool,
        now: Instant,
    ) -> bool {
        if goes {
            log::debug!(target: "reims_vgpu::station",
                "station: a file goes over the direct link: the guest's scan is answered with what is known");
            return false;
        }
        let apart = self.apart;
        let recent = |then: Instant| now.duration_since(then) < apart;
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
        if matches!(self.last, Some(Last::Runs | Last::Ended(_))) {
            self.apart = (self.apart / 2).max(SCANS_APART);
        }
        self.last = on.then_some(Last::Runs);
        self.scanned = Some(now);
        self.sought.extend(name.map(|name| (name.clone(), now)));
        true
    }
}

/// What the radio has heard since a scan's end, while the host is on one network: the host forgets
/// networks, and the next scan can be hours away ([`Scans`]). NetworkManager does 250 s after it
/// heard one last; how long Windows knows one has not been measured.
#[derive(Default)]
pub(super) struct Kept(Vec<Network>);

impl Kept {
    /// Starts afresh, as a scan has ended or the host's connection has.
    pub(super) fn clear(&mut self) {
        self.0.clear();
    }

    /// The networks to show where the host knows those `heard` now, which are kept with the rest.
    /// The one it is `on` is told as it is now, or not at all.
    pub(super) fn with(&mut self, mut heard: Vec<Network>, on: Option<&Name>) -> Vec<Network> {
        for kept in self.0.drain(..) {
            if Some(&kept.name) != on && !heard.iter().any(|known| known.is(&kept)) {
                heard.push(kept);
            }
        }
        self.0.clone_from(&heard);
        heard
    }

    /// What is kept of the network `name`: nothing of the one the host is `on`.
    pub(super) fn of(&self, name: &Name, on: Option<&Name>) -> impl Iterator<Item = &Network> {
        let kept = if on == Some(name) {
            &[][..]
        } else {
            &self.0[..]
        };
        kept.iter().filter(move |kept| kept.name == *name)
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

    const fn minutes(minutes: u64) -> Duration {
        Duration::from_secs(60 * minutes)
    }

    /// Measured on an MT7921 whose host was on a network: when macOS asked for each scan, by the
    /// second, and when the scan broke the link where it did, or else ended. It broke by 11.
    #[test]
    fn a_radio_that_loses_its_link_by_each_scan_loses_it_once() {
        const ASKED: [(f64, bool, f64); 23] = [
            (52.4, true, 58.3),
            (58.3, false, 64.9),
            (64.9, false, 77.9),
            (80.9, true, 88.2),
            (88.3, false, 92.4),
            (92.4, false, 97.8),
            (102.1, true, 109.8),
            (109.8, false, 116.2),
            (116.3, false, 129.0),
            (133.3, true, 138.6),
            (138.7, false, 145.1),
            (145.2, true, 154.0),
            (158.4, false, 160.6),
            (160.6, true, 169.5),
            (169.6, false, 177.1),
            (181.4, true, 186.5),
            (195.1, true, 199.5),
            (199.6, false, 206.1),
            (210.5, true, 215.9),
            (216.0, false, 222.5),
            (222.6, true, 230.9),
            (235.2, false, 237.4),
            (237.4, true, 248.1),
        ];
        let start = now();
        let at = |second| start + Duration::from_secs_f64(second);
        // The scan's end is told before the link's or after it.
        for end_first in [true, false] {
            let mut scans = Scans::default();
            let (mut asked, mut broken) = (0, 0);
            for (ask, breaks, end) in ASKED {
                if !scans.due(true, false, None, false, at(ask)) {
                    continue;
                }
                asked += 1;
                if end_first {
                    scans.ended(at(end));
                }
                if breaks {
                    broken += 1;
                    scans.broken(at(end));
                }
                if !end_first {
                    scans.ended(at(end));
                }
            }
            assert_eq!((asked, broken), (1, 1));
        }
    }

    /// Asks at each minute from `now` on until a scan is due, and says after how many.
    fn wait(scans: &mut Scans, now: &mut Instant) -> u64 {
        let mut waited = 0;
        while !scans.due(true, false, None, false, *now) {
            *now += minutes(1);
            waited += 1;
        }
        waited
    }

    #[test]
    fn each_scan_that_breaks_the_link_doubles_the_wait_and_each_other_one_halves_it() {
        let mut scans = Scans::default();
        let mut time = now();
        assert_eq!(wait(&mut scans, &mut time), 0);
        for minutes in [10, 20, 40, 80, 160, 240, 240] {
            scans.broken(time);
            assert_eq!(wait(&mut scans, &mut time), minutes);
        }
        for minutes in [240, 120, 60, 30, 15] {
            scans.ended(time);
            assert_eq!(wait(&mut scans, &mut time), minutes);
        }
        // What nobody has asked the radio about before is looked for at once.
        let name = Name::new(b"Cellar").unwrap();
        assert!(scans.due(true, false, Some(&name), false, time));
        assert!(!scans.due(true, false, Some(&name), false, time + minutes(1)));
        // And a host on no network scans each time.
        assert!(
            scans.due(false, false, None, false, time)
                && scans.due(false, false, None, false, time)
        );
    }

    #[test]
    fn a_radio_that_comes_back_waits_on_and_another_does_not() {
        let mut scans = Scans::default();
        let mut time = now();
        scans.by(b"one");
        assert_eq!(wait(&mut scans, &mut time), 0);
        scans.broken(time);
        scans.by(b"one");
        assert_eq!(wait(&mut scans, &mut time), 10);
        scans.broken(time);
        scans.by(b"two");
        assert_eq!(wait(&mut scans, &mut time), 0);
        scans.ended(time);
        assert_eq!(wait(&mut scans, &mut time), 1);
    }

    #[test]
    fn even_the_first_scan_and_a_new_name_wait_while_a_file_goes() {
        let (mut scans, time) = (Scans::default(), now());
        let at = |s| time + Duration::from_secs(s);
        let name = Name::new(b"hidden").unwrap();
        for on in [false, true] {
            assert!(!scans.due(on, true, None, false, time));
            assert!(!scans.due(on, true, Some(&name), false, time));
        }
        assert!(scans.due(true, false, None, false, at(1)));
        scans.ended(at(2));
        assert!(!scans.due(true, true, Some(&name), true, at(600)));
        assert!(!scans.due(true, true, Some(&name), false, at(600)));
        assert!(scans.due(true, false, Some(&name), false, at(601)));
        assert!(!scans.due(true, false, Some(&name), false, at(602)));
    }

    #[test]
    fn a_link_that_breaks_by_itself_makes_no_scan_wait() {
        let mut scans = Scans::default();
        let mut time = now();
        scans.broken(time);
        assert!(scans.due(true, false, None, false, time));
        scans.ended(time);
        scans.broken(time + Duration::from_secs(3));
        assert_eq!(wait(&mut scans, &mut time), 1);
        // One that began on no network has no link to break.
        assert!(scans.due(false, false, None, false, time));
        scans.broken(time);
        assert_eq!(wait(&mut scans, &mut time), 1);
    }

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
