use std::mem::offset_of;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use super::made_up::MadeUp;
use super::wire::*;
use super::*;

/// What a radio was asked, in order; a join with its key's length.
#[derive(Clone, PartialEq, Debug)]
enum Asked {
    Scan(bool),
    StopScan,
    Join(usize),
    GiveUpJoin,
    Leave,
}

struct Scripted(Arc<Mutex<Vec<Asked>>>);

impl Radio for Scripted {
    fn scan(&mut self, name: Option<&Name>) {
        self.0.lock().push(Asked::Scan(name.is_some()));
    }
    fn stop_scan(&mut self) {
        self.0.lock().push(Asked::StopScan);
    }
    fn join(&mut self, join: Join) {
        let length = match &join.key {
            Key::None => 0,
            Key::Pmk(key) | Key::Password(key) => key.bytes().len(),
        };
        self.0.lock().push(Asked::Join(length));
    }
    fn give_up_join(&mut self) {
        self.0.lock().push(Asked::GiveUpJoin);
    }
    fn leave(&mut self) {
        self.0.lock().push(Asked::Leave);
    }
}

/// A station whose radio the test plays.
struct Played {
    station: Station,
    reports: Reports,
    asked: Arc<Mutex<Vec<Asked>>>,
    wakes: Arc<AtomicUsize>,
}

impl Played {
    fn new() -> Played {
        let asked = Arc::new(Mutex::new(Vec::new()));
        let wakes = Arc::new(AtomicUsize::new(0));
        let mut reports = None;
        let (to, count) = (asked.clone(), wakes.clone());
        let station = Station::new(
            move || {
                count.fetch_add(1, Ordering::SeqCst);
            },
            |r| {
                reports = Some(r);
                Ok(Box::new(Scripted(to)))
            },
        )
        .unwrap();
        Played {
            station,
            reports: reports.unwrap(),
            asked,
            wakes,
        }
    }

    fn on() -> Played {
        let played = Played::new();
        played.station.request(&power(true));
        played
    }

    fn report(&self, report: Report) {
        (self.reports)(report);
    }

    fn events(&self) -> Vec<Seen> {
        std::iter::from_fn(|| self.station.next_event(RWL_EVENT_MAX as usize))
            .map(|event| Seen::of(&event))
            .collect()
    }

    fn asked(&self) -> Vec<Asked> {
        std::mem::take(&mut *self.asked.lock())
    }

    /// The guest joins `name`, which the host then connects to.
    fn joined(name: &str) -> Played {
        let p = Played::on();
        p.station.request(&open(1, name));
        p.report(connection(name, 6));
        assert_eq!(p.asked(), [Asked::Join(0)]);
        assert_eq!(p.events(), [Seen::Up { id: 1, channel: 6 }]);
        p
    }

    /// The hold of a leave was due `late` ago, and the host takes events: what the radio is
    /// asked then.
    fn held(&self, late: Duration) -> Vec<Asked> {
        let mut state = self.station.shared.state.lock();
        state.hold = state.hold.map(|_| super::now() - late);
        drop(state);
        assert_eq!(self.events(), [], "a hold's end is nothing to the guest");
        self.asked()
    }
}

/// An event, as the guest reads it.
#[derive(Clone, PartialEq, Debug)]
enum Seen {
    Network { id: u32, channel: u8 },
    ScanDone { id: u32, status: u32, count: u32 },
    JoinFailed { id: u32, reason: u32 },
    Up { id: u32, channel: u8 },
    Down(u32),
    Quality { signal: i16 },
    Ready,
}

fn word(event: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(event[at..at + 4].try_into().unwrap())
}

impl Seen {
    fn of(event: &[u8]) -> Seen {
        assert_eq!(word(event, 4) as usize, event.len(), "the record's length");
        assert!(event.len() <= RWL_EVENT_MAX as usize);
        let id = word(event, 8);
        let elements = |at: usize, end: usize| {
            let length = word(event, at + offset_of!(RwlNetwork, elements_length)) as usize;
            assert_eq!(end + length, event.len(), "the elements end the record");
            event[at + offset_of!(RwlNetwork, channel)]
        };
        match word(event, 0) {
            RWL_EVENT_NETWORK => Seen::Network {
                id,
                channel: elements(16, 80),
            },
            RWL_EVENT_SCAN_DONE => Seen::ScanDone {
                id,
                status: word(event, 16),
                count: word(event, 20),
            },
            RWL_EVENT_JOIN_FAILED => Seen::JoinFailed {
                id,
                reason: word(event, 16),
            },
            RWL_EVENT_LINK if word(event, 16) == 1 => Seen::Up {
                id,
                channel: elements(24, 108),
            },
            RWL_EVENT_LINK => {
                assert_eq!((id, event.len()), (0, 108));
                Seen::Down(word(event, 20))
            }
            RWL_EVENT_QUALITY => Seen::Quality {
                signal: i16::from_le_bytes([event[24], event[25]]),
            },
            RWL_EVENT_READY => Seen::Ready,
            kind => panic!("event kind {kind}"),
        }
    }
}

fn record(kind: u32, id: u32, body: &[u8]) -> Vec<u8> {
    let length = 16 + body.len() as u32;
    let mut record: Vec<u8> = [kind, length, id, 0]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    record.extend_from_slice(body);
    record
}

pub(super) fn power(on: bool) -> Vec<u8> {
    record(RWL_REQUEST_POWER, 0, &u32::from(on).to_le_bytes())
}

pub(super) fn scan(id: u32, name: &str) -> Vec<u8> {
    let mut body = vec![0; 32];
    body[..name.len()].copy_from_slice(name.as_bytes());
    body.extend((name.len() as u32).to_le_bytes());
    record(RWL_REQUEST_SCAN, id, &body)
}

fn join(id: u32, name: &str, security: u8, kind: u8, key: &[u8]) -> Vec<u8> {
    let mut body = vec![0; 108];
    body[..name.len()].copy_from_slice(name.as_bytes());
    body[38..42].copy_from_slice(&[name.len() as u8, security, kind, key.len() as u8]);
    body[44..44 + key.len()].copy_from_slice(key);
    record(RWL_REQUEST_JOIN, id, &body)
}

pub(super) fn open(id: u32, name: &str) -> Vec<u8> {
    join(id, name, RWL_SECURITY_OPEN, RWL_KEY_NONE, &[])
}

/// A station whose guest's Wi-Fi is on, and what tells it of the host's radio.
pub(super) fn reported() -> (Station, Reports) {
    let mut reports = None;
    let station = Station::new(
        || {},
        |to| {
            reports = Some(to);
            Ok(Box::new(Scripted(Arc::default())))
        },
    )
    .unwrap();
    station.request(&power(true));
    (station, reports.unwrap())
}

/// The signal and the noise of each network, link and quality the guest is told next.
pub(super) fn noises(station: &Station) -> Vec<(i16, i16)> {
    let mut told = Vec::new();
    while let Some(event) = station.next_event(RWL_EVENT_MAX as usize) {
        let at = |at: usize| i16::from_le_bytes([event[at], event[at + 1]]);
        let network = |base: usize| {
            let signal = at(base + offset_of!(RwlNetwork, signal));
            (signal, at(base + offset_of!(RwlNetwork, noise)))
        };
        let quality = |base: usize| {
            let signal = at(base + offset_of!(RwlQuality, signal));
            (signal, at(base + offset_of!(RwlQuality, noise)))
        };
        match word(&event, 0) {
            RWL_EVENT_NETWORK => told.push(network(offset_of!(RwlNetworkEvent, network))),
            RWL_EVENT_LINK if word(&event, offset_of!(RwlLink, up)) == 1 => {
                told.push(network(offset_of!(RwlLink, network)));
                told.push(quality(offset_of!(RwlLink, quality)));
            }
            RWL_EVENT_QUALITY => told.push(quality(offset_of!(RwlQualityEvent, quality))),
            _ => {}
        }
    }
    told
}

#[test]
fn a_noise_the_host_says_is_told_as_it_is() {
    let (station, report) = reported();
    let mut home = network("home", 36);
    home.noise = -88;
    let quality = |signal: i16| Quality {
        noise: -88,
        ..quality(signal)
    };
    report(Report::Connection(Some(Connection {
        network: home.clone(),
        quality: quality(-50),
    })));
    assert_eq!(noises(&station), [(-50, -88); 2]);
    station.request(&scan(1, ""));
    report(Report::Networks(vec![home]));
    report(Report::Quality(quality(-60)));
    assert_eq!(noises(&station), [(-50, -88), (-60, -88)]);
}

#[test]
fn a_noise_the_host_does_not_say_is_3_db_under_a_weak_signal() {
    let (station, report) = reported();
    let heard = [(36, -91), (40, -92), (44, -93), (48, -95), (149, -97)];
    let heard = heard.map(|(channel, signal)| Network {
        signal,
        noise: 0,
        ..network("weak", channel)
    });
    station.request(&scan(1, ""));
    report(Report::Networks(heard.to_vec()));
    let told = [(-91, -95), (-92, -95), (-93, -96), (-95, -98), (-97, -100)];
    assert_eq!(noises(&station), told);
}

fn leave() -> Vec<u8> {
    record(RWL_REQUEST_LEAVE, 0, &[])
}

fn network(name: &str, channel: u8) -> Network {
    Network {
        name: Name::new(name.as_bytes()).unwrap(),
        bssid: [2, 0, 0, 0, 0, channel],
        band: if channel > 14 { Band::Five } else { Band::Two },
        channel,
        center: channel,
        width: 20,
        signal: -50,
        noise: -95,
        beacon_interval: 100,
        security: Security::Open,
        generation: Generation::Ac,
    }
}

fn quality(signal: i16) -> Quality {
    Quality {
        transmit_kbps: 173_300,
        receive_kbps: 173_300,
        signal,
        noise: -95,
        width: 20,
        generation: Generation::Ac,
        mcs: 8,
        streams: 2,
        short_guard: true,
    }
}

fn connection(name: &str, channel: u8) -> Report {
    Report::Connection(Some(Connection {
        network: network(name, channel),
        quality: quality(-50),
    }))
}

#[test]
fn the_host_s_connection_is_told_as_the_guest_turns_its_wifi_on() {
    let p = Played::new();
    p.report(connection("home", 36));
    p.report(Report::Quality(quality(-60)));
    assert_eq!(p.events(), [], "nothing for a guest whose Wi-Fi is off");
    p.station.request(&power(true));
    assert_eq!(p.events(), [Seen::Up { id: 0, channel: 36 }]);
    p.station.request(&power(true));
    p.report(connection("home", 36));
    assert_eq!(p.events(), [], "what the guest knows is not told again");
    p.report(Report::Quality(quality(-61)));
    assert_eq!(p.events(), [Seen::Quality { signal: -61 }]);
}

#[test]
fn turning_wifi_off_leaves_the_host_s_connection_alone() {
    let p = Played::on();
    p.report(connection("home", 36));
    p.station.request(&power(false));
    assert_eq!(
        p.events(),
        [Seen::Up { id: 0, channel: 36 }, Seen::Down(RWL_DOWN_POWER)]
    );
    assert_eq!(p.asked(), []);
    p.station.request(&power(true));
    assert_eq!(p.events(), [Seen::Up { id: 0, channel: 36 }]);
}

#[test]
fn turning_wifi_off_ends_the_guest_s_own_scan_and_join() {
    let p = Played::on();
    p.station.request(&scan(3, ""));
    p.station.request(&open(4, "cafe"));
    p.station.request(&power(false));
    assert_eq!(
        p.events(),
        [
            Seen::ScanDone {
                id: 3,
                status: RWL_SCAN_FAILED,
                count: 0
            },
            Seen::JoinFailed {
                id: 4,
                reason: RWL_JOIN_FAILED_REPLACED
            },
        ]
    );
    assert_eq!(
        p.asked(),
        [
            Asked::Scan(false),
            Asked::Join(0),
            Asked::StopScan,
            Asked::GiveUpJoin
        ]
    );
    p.station.request(&scan(5, ""));
    p.station.request(&open(6, "cafe"));
    assert_eq!(
        p.events(),
        [
            Seen::ScanDone {
                id: 5,
                status: RWL_SCAN_FAILED,
                count: 0
            },
            Seen::JoinFailed {
                id: 6,
                reason: RWL_JOIN_FAILED_OTHER
            },
        ],
        "with Wi-Fi off nothing reaches the radio"
    );
    assert_eq!(p.asked(), []);
}

#[test]
fn a_scan_is_answered_by_its_networks_and_its_end() {
    let p = Played::on();
    let air = || Report::Networks(vec![network("home", 36), network("cafe", 6)]);
    p.station.request(&scan(7, ""));
    p.report(air());
    assert_eq!(
        p.events(),
        [
            Seen::Network { id: 7, channel: 36 },
            Seen::Network { id: 7, channel: 6 },
            Seen::ScanDone {
                id: 7,
                status: RWL_SCAN_OK,
                count: 2
            },
        ]
    );
    p.report(air());
    assert_eq!(p.events(), [], "networks of no scan of the guest's");
    p.station.request(&scan(8, "cafe"));
    p.report(air());
    assert_eq!(
        p.events(),
        [
            Seen::Network { id: 8, channel: 6 },
            Seen::ScanDone {
                id: 8,
                status: RWL_SCAN_OK,
                count: 1
            },
        ]
    );
    p.station.request(&scan(9, ""));
    p.report(Report::ScanFailed);
    p.station.request(&scan(10, ""));
    p.station.request(&record(RWL_REQUEST_SCAN_STOP, 0, &[]));
    p.report(air());
    assert_eq!(
        p.events(),
        [Seen::ScanDone {
            id: 9,
            status: RWL_SCAN_FAILED,
            count: 0
        }]
    );
    assert_eq!(
        p.asked(),
        [
            Asked::Scan(false),
            Asked::Scan(true),
            Asked::Scan(false),
            Asked::Scan(false),
            Asked::StopScan
        ]
    );
}

#[test]
fn a_scan_that_runs_answers_a_newer_one_for_the_same() {
    let p = Played::on();
    for id in 1..100 {
        p.station.request(&scan(id, ""));
    }
    assert_eq!(p.asked(), [Asked::Scan(false)]);
    let done = |id| Seen::ScanDone {
        id,
        status: RWL_SCAN_OK,
        count: 1,
    };
    p.report(Report::Networks(vec![network("cafe", 6)]));
    assert_eq!(p.events(), [Seen::Network { id: 99, channel: 6 }, done(99)]);
    // A name is looked for by itself.
    p.station.request(&scan(100, ""));
    p.station.request(&scan(101, "cafe"));
    p.station.request(&scan(102, "cafe"));
    assert_eq!(p.asked(), [Asked::Scan(false), Asked::Scan(true)]);
    p.report(Report::Networks(vec![network("cafe", 6)]));
    assert_eq!(
        p.events(),
        [
            Seen::Network {
                id: 102,
                channel: 6
            },
            done(102)
        ]
    );
    p.station.request(&scan(103, "cafe"));
    assert_eq!(p.asked(), [Asked::Scan(true)], "that one has ended");
}

#[test]
fn a_join_is_answered_by_its_link_or_its_failure() {
    crate::test_log::start();
    let p = Played::on();
    p.station.request(&open(1, "cafe"));
    p.report(connection("cafe", 6));
    p.station.request(&open(2, "home"));
    p.report(Report::Connection(None));
    p.report(Report::JoinFailed(JoinFailure::Key));
    assert_eq!(
        p.events(),
        [
            Seen::Up { id: 1, channel: 6 },
            Seen::Down(RWL_DOWN_HOST),
            Seen::JoinFailed {
                id: 2,
                reason: RWL_JOIN_FAILED_KEY
            },
        ]
    );
    p.report(Report::JoinFailed(JoinFailure::Key));
    assert_eq!(p.events(), [], "the failure of no join of the guest's");
    p.report(connection("cafe", 6));
    assert_eq!(p.events(), [Seen::Up { id: 0, channel: 6 }]);
    // The log has each result, and no network's name.
    assert_eq!(
        crate::test_log::lines(),
        [
            "station: the guest's Wi-Fi driver made its first request",
            "station: the guest joined a network",
            "station: the guest's link ended: the host's connection ended or moved",
            "station: the guest's join failed: the network refused the key",
        ]
    );
}

#[test]
fn a_join_of_the_network_the_guest_is_on_is_answered() {
    let p = Played::on();
    p.report(connection("cafe", 6));
    p.station.request(&open(1, "cafe"));
    p.report(connection("cafe", 6));
    assert_eq!(
        p.events(),
        [
            Seen::Up { id: 0, channel: 6 },
            Seen::Down(RWL_DOWN_HOST),
            Seen::Up { id: 1, channel: 6 },
        ]
    );
    assert_eq!(p.asked(), [], "the host is there already");
}

#[test]
fn a_newer_join_or_the_host_itself_replaces_a_join() {
    let p = Played::on();
    p.station.request(&open(1, "cafe"));
    p.station.request(&open(2, "home"));
    p.report(connection("work", 40));
    assert_eq!(
        p.events(),
        [
            Seen::JoinFailed {
                id: 1,
                reason: RWL_JOIN_FAILED_REPLACED
            },
            Seen::JoinFailed {
                id: 2,
                reason: RWL_JOIN_FAILED_REPLACED
            },
            Seen::Up { id: 0, channel: 40 },
        ]
    );
    p.report(connection("home", 36));
    assert_eq!(
        p.events(),
        [Seen::Down(RWL_DOWN_HOST), Seen::Up { id: 0, channel: 36 }],
        "a link goes down before another comes up"
    );
}

#[test]
fn a_link_s_end_says_who_ended_it() {
    let p = Played::joined("cafe");
    p.station.request(&leave());
    assert_eq!(p.events(), [Seen::Down(RWL_DOWN_LEFT)], "at once");
    p.report(Report::Connection(None));
    p.report(connection("cafe", 6));
    p.report(Report::Connection(None));
    p.report(Report::Connection(None));
    let up = Seen::Up { id: 0, channel: 6 };
    assert_eq!(p.events(), [up, Seen::Down(RWL_DOWN_HOST)]);
    // A leave with no connection says nothing about the next one.
    p.station.request(&leave());
    p.report(connection("cafe", 6));
    p.report(Report::Connection(None));
    assert_eq!(p.events().last(), Some(&Seen::Down(RWL_DOWN_HOST)));
}

#[test]
fn a_leave_of_the_host_s_own_connection_only_hides_it() {
    let p = Played::on();
    let leaves = || {
        p.events();
        p.station.request(&leave());
        assert_eq!(p.events(), [Seen::Down(RWL_DOWN_LEFT)]);
        assert_eq!(p.held(Duration::ZERO), []);
    };
    p.report(connection("home", 36));
    leaves();
    p.report(connection("home", 36));
    p.report(connection("home", 40));
    p.report(Report::Quality(quality(-60)));
    p.station.request(&leave());
    assert_eq!(p.events(), [], "what the guest has left is not told");

    p.station.request(&open(3, "home"));
    assert_eq!(p.events(), [Seen::Up { id: 3, channel: 40 }]);
    leaves();
    p.station.request(&power(false));
    p.station.request(&power(true));
    assert_eq!(p.events(), [Seen::Up { id: 0, channel: 40 }]);
    leaves();
    p.station.reset();
    p.station.request(&power(true));
    assert_eq!(p.events(), [Seen::Up { id: 0, channel: 40 }]);
    leaves();
    p.report(connection("work", 44));
    assert_eq!(p.events(), [Seen::Up { id: 0, channel: 44 }]);
    leaves();
    p.report(Report::Connection(None));
    p.report(connection("work", 44));
    assert_eq!(p.events(), [Seen::Up { id: 0, channel: 44 }]);
    assert_eq!(p.asked(), [], "the radio is asked for nothing in all this");
}

#[test]
fn a_leave_of_a_network_the_guest_joined_ends_it() {
    let p = Played::joined("cafe");
    p.station.request(&leave());
    p.station.request(&leave());
    assert_eq!(p.events(), [Seen::Down(RWL_DOWN_LEFT)]);
    assert_eq!(p.asked(), [], "not before the hold is over");
    assert_eq!(p.held(Duration::ZERO), [Asked::Leave]);
    assert_eq!(p.held(Duration::ZERO), []);
    p.report(Report::Connection(None));
    // Where the host's user connects to it next, it is the host's.
    p.report(connection("cafe", 6));
    p.station.request(&leave());
    p.events();
    assert_eq!(p.held(Duration::ZERO), []);
}

#[test]
fn a_leave_the_host_could_not_carry_out_is_shown() {
    let p = Played::joined("cafe");
    p.station.request(&leave());
    p.events();
    assert_eq!(p.held(Duration::ZERO), [Asked::Leave]);
    p.report(connection("cafe", 6));
    assert_eq!(p.events(), [Seen::Up { id: 0, channel: 6 }]);
}

/// What a guest that sleeps, stops or changes networks does after its leave.
#[test]
fn what_follows_a_leave_shows_that_it_was_not_meant() {
    let after = |request: &dyn Fn(&Played), asked: &[Asked]| {
        let p = Played::joined("cafe");
        p.station.request(&leave());
        request(&p);
        assert!(p.station.shared.state.lock().hold.is_none());
        p.events();
        assert_eq!(p.asked(), asked);
        assert_eq!(p.held(Duration::ZERO), []);
        p
    };
    let up = |p: &Played| {
        p.station.request(&power(true));
        assert_eq!(p.events(), [Seen::Up { id: 0, channel: 6 }]);
        // It is the guest's still.
        p.station.request(&leave());
        p.events();
        assert_eq!(p.held(Duration::ZERO), [Asked::Leave]);
    };
    up(&after(&|p| p.station.request(&power(false)), &[]));
    up(&after(&|p| p.station.reset(), &[]));
    after(&|p| p.station.request(&open(2, "home")), &[Asked::Join(0)]);
    after(&|p| p.station.request(&open(2, "cafe")), &[]);
    after(&|p| p.report(Report::Connection(None)), &[]);
}

#[test]
fn a_leave_with_wifi_off_is_none() {
    let p = Played::joined("cafe");
    p.station.request(&power(false));
    p.station.request(&leave());
    assert_eq!(p.events(), [Seen::Down(RWL_DOWN_POWER)]);
    assert_eq!(p.held(Duration::ZERO), []);
}

#[test]
fn a_pause_of_the_vm_ends_no_connection() {
    // The hold was due while the host took no events: it starts again.
    let p = Played::joined("cafe");
    p.station.request(&leave());
    p.events();
    assert_eq!(p.held(LATE), []);
    let hold = p.station.shared.state.lock().hold;
    assert!(hold.is_some_and(|due| due > super::now()));
    p.station.request(&power(false));
    assert_eq!(p.held(Duration::ZERO), []);

    // macOS, which heard nothing of its link meanwhile, leaves by itself, before it takes the
    // events that wait or after.
    let p = Played::joined("cafe");
    p.report(Report::Quality(quality(-60)));
    p.station.shared.state.lock().waiting = Some(super::now() - SILENT);
    p.station.request(&leave());
    p.events();
    assert_eq!(p.held(Duration::ZERO), []);
    let p = Played::joined("cafe");
    let silent = |time: Duration| {
        p.report(Report::Quality(quality(-60)));
        p.station.shared.state.lock().waiting = Some(super::now() - time);
        assert_eq!(p.events(), [Seen::Quality { signal: -60 }]);
    };
    silent(SILENT);
    p.station.request(&leave());
    assert_eq!(p.events(), [Seen::Down(RWL_DOWN_LEFT)]);
    assert_eq!(p.held(Duration::ZERO), []);
    // A person's leave, a while later.
    p.station.request(&open(2, "cafe"));
    p.events();
    p.station.shared.state.lock().awake = Some(super::now() - AWAKE);
    silent(Duration::from_secs(5));
    p.station.request(&leave());
    p.events();
    assert_eq!(p.held(Duration::ZERO), [Asked::Leave]);
}

#[test]
fn a_connection_made_again_after_a_failed_join_is_whose_it_was() {
    let fails = |p: &Played, name: &str| {
        p.station.request(&open(7, "work"));
        p.report(Report::Connection(None));
        p.report(Report::JoinFailed(JoinFailure::Key));
        p.report(connection(name, 6));
        assert_eq!(p.events().last(), Some(&Seen::Up { id: 0, channel: 6 }));
        assert_eq!(p.asked(), [Asked::Join(0)]);
        p.station.request(&leave());
        p.events();
        p.held(Duration::ZERO)
    };
    let p = Played::joined("cafe");
    assert_eq!(fails(&p, "cafe"), [Asked::Leave]);
    // The host went back to one of its own.
    let p = Played::joined("cafe");
    assert_eq!(fails(&p, "home"), []);
}

#[test]
fn a_join_the_guest_gives_up_costs_no_connection() {
    let p = Played::joined("cafe");
    let abort = |id| p.station.request(&record(RWL_REQUEST_LEAVE, id, &[]));
    let given_up = |id| {
        let reason = RWL_JOIN_FAILED_REPLACED;
        assert_eq!(p.events(), [Seen::JoinFailed { id, reason }]);
        assert_eq!(p.asked(), [Asked::Join(0), Asked::GiveUpJoin]);
        assert_eq!(p.held(Duration::ZERO), []);
    };
    p.station.request(&open(2, "home"));
    p.station.request(&leave());
    given_up(2);
    p.station.request(&open(3, "home"));
    abort(2);
    assert_eq!(p.events(), [], "that join is over");
    abort(3);
    given_up(3);
    // Its failure and the guest's own end of it can cross.
    abort(3);
    assert_eq!((p.events(), p.held(Duration::ZERO)), (vec![], vec![]));
    // A join of a kind the host has not takes the place of one that runs.
    p.station.request(&open(4, "home"));
    p.station.request(&join(5, "home", 3, RWL_KEY_NONE, &[]));
    assert_eq!(p.asked(), [Asked::Join(0), Asked::GiveUpJoin]);
    assert_eq!(p.events().len(), 2);
}

#[test]
fn what_is_told_of_the_old_connection_ends_no_join() {
    let p = Played::joined("cafe");
    p.station.request(&open(2, "home"));
    p.report(connection("cafe", 11));
    p.report(Report::Connection(None));
    p.report(connection("home", 36));
    assert_eq!(
        p.events(),
        [
            Seen::Up { id: 0, channel: 11 },
            Seen::Down(RWL_DOWN_HOST),
            Seen::Up { id: 2, channel: 36 }
        ]
    );
}

/// The host's user has taken the host off "cafe", which the guest had joined.
fn taken_off() -> Played {
    let p = Played::joined("cafe");
    p.report(Report::Connection(None));
    p.report(Report::Left);
    assert_eq!(p.events(), [Seen::Down(RWL_DOWN_HOST)]);
    p
}

fn refused(id: u32) -> Seen {
    Seen::JoinFailed {
        id,
        reason: RWL_JOIN_FAILED_OTHER,
    }
}

/// The guest's join of "cafe", which is carried out.
fn joins_cafe(p: &Played) {
    p.station.request(&open(9, "cafe"));
    assert_eq!(p.asked(), [Asked::Join(0)]);
    p.report(connection("cafe", 6));
    assert_eq!(p.events().last(), Some(&Seen::Up { id: 9, channel: 6 }));
}

#[test]
fn a_disconnect_by_the_host_s_user_lasts() {
    // Of the network it was on, and of the others macOS knows and tries too. The same holds where
    // they chose another network which then does not come up.
    let p = taken_off();
    for (id, name) in [(2, "cafe"), (3, "work"), (4, "cafe")] {
        p.station.request(&open(id, name));
        assert_eq!(p.events(), [refused(id)]);
    }
    assert_eq!(p.asked(), [], "the host stays where its user put it");
    let lasts = matches!(p.station.shared.state.lock().choice, Some(Choice::Off));
    assert!(lasts, "no time ends it");

    // The guest's user turns its Wi-Fi off and on.
    p.station.request(&power(false));
    p.station.request(&open(5, "cafe"));
    assert_eq!(p.events(), [refused(5)]);
    p.station.request(&power(true));
    joins_cafe(&p);
    // The guest starts again.
    let p = taken_off();
    p.station.reset();
    p.station.request(&power(true));
    joins_cafe(&p);
    // The host is on a network again, that one or another, and loses it.
    for (name, channel) in [("cafe", 6), ("work", 6)] {
        let p = taken_off();
        p.report(connection(name, channel));
        p.report(Report::Connection(None));
        p.station.request(&open(6, "home"));
        assert_eq!(p.asked(), [Asked::Join(0)], "after {name}");
    }
}

#[test]
fn a_network_the_host_s_user_chose_stays_after_the_settling_time() {
    let p = taken_off();
    p.report(connection("home", 36));
    // The one it was on, another that macOS knows, and the new one.
    p.station.request(&open(4, "cafe"));
    p.station.request(&open(5, "work"));
    p.station.request(&open(6, "home"));
    assert_eq!(
        p.events(),
        [
            Seen::Up { id: 0, channel: 36 },
            refused(4),
            refused(5),
            Seen::Down(RWL_DOWN_HOST),
            Seen::Up { id: 6, channel: 36 },
        ]
    );
    assert_eq!(p.asked(), [], "the host stays where its user put it");
    // Each that is refused makes the time longer, and more of the same connection does not.
    let passes = |time| {
        let mut state = p.station.shared.state.lock();
        if let Some(Choice::On { until, .. }) = &mut state.choice {
            *until -= time;
        }
    };
    for id in 7..10 {
        passes(SETTLES - Duration::from_secs(1));
        p.station.request(&open(id, "work"));
        assert_eq!(p.events(), [refused(id)]);
    }
    passes(SETTLES);
    p.report(connection("home", 36));
    p.station.request(&open(10, "cafe"));
    assert_eq!(p.events(), [refused(10)]);
    assert_eq!(p.asked(), []);
}

#[test]
fn an_automatic_join_cannot_replace_the_network_the_host_was_already_on() {
    let p = Played::on();
    p.report(connection("home", 36));
    p.events();
    for id in 1..=2 {
        p.station.request(&leave());
        p.station.request(&open(id, "cafe"));
        assert_eq!(
            p.events(),
            [
                Seen::Down(RWL_DOWN_LEFT),
                refused(id),
                Seen::Up { id: 0, channel: 36 },
            ]
        );
        assert_eq!(p.held(Duration::ZERO), []);
        p.station.request(&power(false));
        p.station.request(&power(true));
        p.events();
    }
    p.report(Report::Connection(None));
    joins_cafe(&p);
}

#[test]
fn the_host_reconnecting_to_another_network_keeps_it() {
    let p = Played::joined("cafe");
    p.report(Report::Connection(None));
    p.report(connection("home", 36));
    p.events();
    p.station.request(&open(3, "work"));
    assert_eq!(p.events(), [refused(3)]);
    assert_eq!(p.asked(), []);
    p.station.request(&leave());
    assert_eq!(
        p.events(),
        [Seen::Down(RWL_DOWN_LEFT), Seen::Up { id: 0, channel: 36 }]
    );
    assert_eq!(p.held(Duration::ZERO), []);
}

#[test]
fn the_host_taking_back_a_guest_network_cancels_a_pending_leave() {
    let p = Played::joined("cafe");
    p.station.request(&leave());
    p.report(Report::Left);
    assert_eq!(p.events(), [Seen::Down(RWL_DOWN_LEFT)]);
    assert_eq!(p.held(Duration::ZERO), []);
    p.station.request(&power(false));
    p.station.request(&power(true));
    p.events();
    p.station.request(&open(3, "work"));
    assert_eq!(p.events(), [refused(3)]);
    assert_eq!(p.asked(), []);
}

/// As macOS 26 does it: the link to the network before ends, and it leaves while it asks for that
/// one again.
#[test]
fn a_guest_that_leaves_as_it_is_refused_is_shown_the_chosen_network_again() {
    let p = taken_off();
    p.report(connection("home", 36));
    p.station.request(&leave());
    let up = Seen::Up { id: 0, channel: 36 };
    assert_eq!(p.events(), [up.clone(), Seen::Down(RWL_DOWN_LEFT)]);
    p.station.request(&open(2, "cafe"));
    assert_eq!(p.events(), [refused(2), up], "the end of the join first");
    p.station.request(&open(3, "cafe"));
    assert_eq!(p.events(), [refused(3)], "it knows");
    assert_eq!(p.held(Duration::ZERO), [], "the host leaves nothing");
}

/// As macOS 15 does it: told of the host's network again, it leaves that too, with no join after it
/// that would have it told once more. After a choice of the host's user and after a move alike.
#[test]
fn a_leave_just_after_a_refused_join_hides_nothing() {
    let chosen = taken_off();
    chosen.report(connection("home", 36));
    // A network the guest joined itself, whose connection a leave ends.
    let moved = Played::joined("home");
    moved.report(connection("home", 36));
    for (p, what) in [(chosen, "a choice"), (moved, "a move")] {
        p.events();
        p.station.request(&open(2, "cafe"));
        assert_eq!(p.events(), [refused(2)], "after {what}");
        for _ in 0..2 {
            p.station.request(&leave());
            let again = Seen::Up { id: 0, channel: 36 };
            assert_eq!(
                p.events(),
                [Seen::Down(RWL_DOWN_LEFT), again],
                "after {what}"
            );
        }
        assert_eq!(p.held(HOLD), [], "the host leaves nothing after {what}");
        // Later it is a person's, and no leave before it put that time off.
        let mut state = p.station.shared.state.lock();
        state.refused = state.refused.map(|at| at - CLEARS);
        drop(state);
        p.station.request(&leave());
        assert_eq!(p.events(), [Seen::Down(RWL_DOWN_LEFT)], "after {what}");
    }
}

/// Where the radio tells of the other network first, the guest is not kept from it for good.
#[test]
fn a_choice_of_the_host_s_user_told_late_is_one_too() {
    let p = Played::joined("cafe");
    p.station.request(&open(2, "work"));
    p.report(connection("home", 36));
    p.report(Report::Left);
    p.events();
    p.station.request(&open(3, "cafe"));
    assert_eq!(p.events(), [refused(3)]);
    assert_eq!(p.asked(), [Asked::Join(0)], "of the first");
    // The time is no hold on a network that is lost.
    p.report(Report::Connection(None));
    joins_cafe(&p);
}

/// As macOS does it: its link ends with the host's move, and it joins the next network it knows.
#[test]
fn a_host_that_moves_inside_its_network_is_not_taken_to_another() {
    let choice_ends_in = |p: &Played| match p.station.shared.state.lock().choice {
        Some(Choice::On { until, .. }) => until.saturating_duration_since(super::now()),
        _ => Duration::ZERO,
    };
    let over = |p: &Played| {
        if let Some(Choice::On { until, .. }) = &mut p.station.shared.state.lock().choice {
            *until -= MOVES;
        }
    };
    let tries = |p: &Played, id: u32| {
        p.events();
        for id in id..id + 2 {
            p.station.request(&open(id, "work"));
            assert_eq!(p.events(), [refused(id)]);
        }
        assert_eq!(p.asked(), [], "the host stays on its network");
        let left = choice_ends_in(p);
        assert!(!left.is_zero() && left <= MOVES, "not for long: {left:?}");
    };
    // Whoever joined the network.
    let hosts = Played::on();
    hosts.report(connection("cafe", 6));
    for (p, guest) in [(Played::joined("cafe"), true), (hosts, false)] {
        // To another access point and back, and to one after a loss.
        p.events();
        p.report(connection("cafe", 36));
        assert_eq!(p.events(), [Seen::Up { id: 0, channel: 36 }], "no end");
        tries(&p, 2);
        // The network it is on is no other.
        p.station.request(&open(4, "cafe"));
        assert_eq!(p.events().last(), Some(&Seen::Up { id: 4, channel: 36 }));
        p.report(connection("cafe", 6));
        tries(&p, 5);
        over(&p);
        p.report(Report::Connection(None));
        p.report(connection("cafe", 36));
        tries(&p, 7);
        // More of the same connection is no move.
        over(&p);
        p.report(connection("cafe", 36));
        // Only a network joined in the guest can be replaced there.
        p.station.request(&open(9, "work"));
        if guest {
            assert_eq!(p.asked(), [Asked::Join(0)]);
        } else {
            assert_eq!(p.asked(), []);
            assert_eq!(p.events(), [refused(9)]);
        }
    }
}

/// None of these is a move that ended macOS's link.
#[test]
fn what_is_no_move_keeps_no_join_back() {
    let joins = |p: &Played, what: &str| {
        p.asked();
        p.station.request(&open(20, "work"));
        assert_eq!(p.asked(), [Asked::Join(0)], "{what}");
    };
    // The key was wrong, and the person has another.
    let p = Played::joined("cafe");
    p.station.request(&open(2, "work"));
    p.report(Report::Connection(None));
    p.report(Report::JoinFailed(JoinFailure::Key));
    p.report(connection("cafe", 6));
    joins(&p, "after a join that failed");
    let p = Played::joined("cafe");
    p.report(Report::Connection(None));
    p.station.request(&open(2, "work"));
    p.report(Report::JoinFailed(JoinFailure::Key));
    p.report(connection("cafe", 6));
    joins(&p, "after a loss and a join that failed");
    let p = Played::joined("cafe");
    p.station.request(&leave());
    p.report(connection("cafe", 36));
    joins(&p, "while the guest has left its own network");
}

/// A choice of the host's user lasts longer than a move, which does not end it early.
#[test]
fn a_move_after_a_choice_of_the_host_s_user_makes_it_no_shorter() {
    let p = taken_off();
    p.report(connection("home", 36));
    p.report(connection("home", 40));
    p.events();
    let mut state = p.station.shared.state.lock();
    let Some(Choice::On { until, lasts }) = &mut state.choice else {
        panic!("no choice stands");
    };
    assert_eq!(*lasts, SETTLES);
    *until -= MOVES;
    drop(state);
    p.station.request(&open(2, "work"));
    assert_eq!(p.events(), [refused(2)]);
}

#[test]
fn a_join_that_is_refused_ends_the_one_that_runs() {
    let p = Played::joined("cafe");
    p.station.request(&open(2, "work"));
    p.report(Report::Connection(None));
    p.report(Report::Left);
    p.events();
    p.station.request(&open(3, "home"));
    assert_eq!(p.asked(), [Asked::Join(0), Asked::GiveUpJoin]);
    let replaced = Seen::JoinFailed {
        id: 2,
        reason: RWL_JOIN_FAILED_REPLACED,
    };
    assert_eq!(p.events(), [replaced, refused(3)]);
}

#[test]
fn what_is_lost_or_left_by_the_guest_can_be_joined_at_once() {
    let p = Played::joined("cafe");
    p.report(Report::Connection(None));
    joins_cafe(&p);
    let p = Played::joined("cafe");
    p.station.request(&open(2, "home"));
    p.report(Report::Connection(None));
    p.report(connection("home", 36));
    assert_eq!(p.asked(), [Asked::Join(0)]);
    joins_cafe(&p);
    p.station.request(&leave());
    p.events();
    assert_eq!(p.held(Duration::ZERO), [Asked::Leave]);
    p.report(Report::Connection(None));
    joins_cafe(&p);
}

/// What a radio that hangs leaves unanswered: the station's own time for it was up `by` ago, as
/// its clock finds it.
fn passes(p: &Played, by: Duration) {
    let mut state = p.station.shared.state.lock();
    let due = super::now() - by;
    if let Some(scan) = &mut state.scanning {
        scan.due = due;
    }
    if let Some(join) = &mut state.joining {
        join.due = due;
    }
    state.wind();
}

/// The next events, once there are any: the station's clock runs on a thread of its own.
fn next(p: &Played) -> Vec<Seen> {
    let began = super::now();
    loop {
        let events = p.events();
        if !events.is_empty() {
            return events;
        }
        assert!(began.elapsed() < Duration::from_secs(20), "no event came");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// One stuck in a call of the host's never says that its own time is up. macOS is answered all the
/// same, and what it asks next reaches the radio.
#[test]
fn a_radio_that_stays_silent_after_a_join_holds_nothing_up() {
    let p = Played::on();
    let failed = |id| Seen::ScanDone {
        id,
        status: RWL_SCAN_FAILED,
        count: 0,
    };
    let timeout = |id| Seen::JoinFailed {
        id,
        reason: RWL_JOIN_FAILED_TIMEOUT,
    };
    p.station.request(&open(1, "cafe"));
    p.station.request(&scan(2, ""));
    assert_eq!(p.asked(), [Asked::Join(0), Asked::Scan(false)]);
    let state = p.station.shared.state.lock();
    let left = |due: Instant| due.saturating_duration_since(super::now());
    let join = left(state.joining.as_ref().unwrap().due);
    let scan_for = left(state.scanning.as_ref().unwrap().due);
    drop(state);
    assert!(join <= Duration::from_secs(9), "before macOS gives up");
    assert!(scan_for <= Duration::from_secs(22), "before the kext does");
    assert_eq!(p.events(), [], "each has its time");
    p.wakes.store(0, Ordering::SeqCst);
    passes(&p, Duration::ZERO);
    assert_eq!(next(&p), [failed(2), timeout(1)]);
    assert_eq!(
        p.wakes.load(Ordering::SeqCst),
        1,
        "the host is woken for it"
    );
    assert_eq!(p.asked(), [Asked::StopScan, Asked::GiveUpJoin]);

    // The radio is asked anew, for the same as well.
    p.station.request(&scan(3, ""));
    p.station.request(&open(4, "cafe"));
    assert_eq!(p.asked(), [Asked::Scan(false), Asked::Join(0)]);
    p.report(Report::Networks(vec![network("cafe", 6)]));
    p.report(connection("cafe", 6));
    let done = Seen::ScanDone {
        id: 3,
        status: RWL_SCAN_OK,
        count: 1,
    };
    let found = Seen::Network { id: 3, channel: 6 };
    assert_eq!(p.events(), [found, done, Seen::Up { id: 4, channel: 6 }]);
}

/// As on a Windows host whose driver failed in the middle of a join: no word for a while, then no
/// network at all for a minute, and then the radio is back.
#[test]
fn a_radio_that_comes_back_from_a_failure_goes_on() {
    let p = Played::on();
    let done = |id, count| Seen::ScanDone {
        id,
        status: RWL_SCAN_OK,
        count,
    };
    p.station.request(&open(1, "cafe"));
    passes(&p, Duration::ZERO);
    let reason = RWL_JOIN_FAILED_TIMEOUT;
    assert_eq!(next(&p), [Seen::JoinFailed { id: 1, reason }]);
    assert_eq!(p.asked(), [Asked::Join(0), Asked::GiveUpJoin]);
    for id in 2..20 {
        p.station.request(&scan(id, "cafe"));
        p.report(Report::Networks(vec![]));
        assert_eq!(p.asked(), [Asked::Scan(true)], "each is asked for");
        assert_eq!(p.events(), [done(id, 0)]);
    }
    // What it still says of the first join is nobody's.
    p.report(Report::JoinFailed(JoinFailure::Other));
    p.report(Report::JoinLate);
    assert_eq!(p.events(), []);
    p.station.request(&scan(20, "cafe"));
    p.report(Report::Networks(vec![network("cafe", 6)]));
    let found = Seen::Network { id: 20, channel: 6 };
    assert_eq!(p.events(), [found, done(20, 1)]);
    p.station.request(&open(21, "cafe"));
    p.report(connection("cafe", 6));
    assert_eq!(p.events(), [Seen::Up { id: 21, channel: 6 }]);
}

/// Scans of one name that come while one runs are answered with it, and do not put its end off.
#[test]
fn a_scan_asked_for_again_ends_no_later() {
    let p = Played::on();
    let due = || {
        let state = p.station.shared.state.lock();
        state.scanning.as_ref().unwrap().due
    };
    p.station.request(&scan(1, ""));
    let first = due();
    p.station.request(&scan(2, ""));
    assert!(due() == first);
    p.station.request(&scan(3, "cafe"));
    assert!(due() >= first);
    assert_eq!(p.asked(), [Asked::Scan(false), Asked::Scan(true)]);
}

/// A host that waits for its address: macOS hears of a failure in time, and then of the link.
#[test]
fn a_late_join_comes_up_after_its_failure() {
    let late = || {
        let p = Played::on();
        p.station.request(&open(1, "cafe"));
        p.report(Report::JoinLate);
        let reason = RWL_JOIN_FAILED_TIMEOUT;
        assert_eq!(p.events(), [Seen::JoinFailed { id: 1, reason }]);
        assert_eq!(p.asked(), [Asked::Join(0)], "the radio goes on");
        p
    };
    let p = late();
    p.report(connection("cafe", 6));
    assert_eq!(p.events(), [Seen::Up { id: 0, channel: 6 }]);
    p.station.request(&leave());
    assert_eq!(p.events(), [Seen::Down(RWL_DOWN_LEFT)]);
    assert_eq!(p.held(Duration::ZERO), [Asked::Leave], "it is the guest's");

    // Whatever ends a join ends this one too, once.
    for ends in [leave(), power(false)] {
        let p = late();
        p.station.request(&ends);
        assert_eq!((p.asked(), p.events()), (vec![Asked::GiveUpJoin], vec![]));
        p.station.request(&power(false));
        assert_eq!(p.asked(), []);
    }
    let p = late();
    p.station.reset();
    assert_eq!(p.asked(), [Asked::GiveUpJoin]);
    // The radio takes a new join over from it at once.
    let p = late();
    p.station.request(&open(2, "attic"));
    assert_eq!(p.asked(), [Asked::Join(0)]);
    p.report(connection("attic", 36));
    assert_eq!(p.events(), [Seen::Up { id: 2, channel: 36 }]);
    // One that fails after all is nothing new to the guest.
    let p = late();
    p.report(Report::JoinFailed(JoinFailure::Other));
    p.station.request(&leave());
    assert_eq!((p.asked(), p.events()), (vec![], vec![]));
}

/// By the clock, as QEMU does it: it takes events as it is woken.
#[test]
fn a_hold_wakes_the_host() {
    let p = Played::joined("cafe");
    p.station.request(&leave());
    p.events();
    p.wakes.store(0, Ordering::SeqCst);
    let began = super::now();
    // Under load the first wake may be taken late, as after a pause, and another one comes.
    loop {
        assert!(began.elapsed() < Duration::from_secs(20), "no wake came");
        std::thread::sleep(Duration::from_millis(5));
        if p.wakes.swap(0, Ordering::SeqCst) == 0 {
            continue;
        }
        assert!(began.elapsed() > HOLD / 2);
        assert_eq!(p.asked(), [], "nothing before the host takes events");
        p.events();
        match p.asked().as_slice() {
            [] => {}
            asked => return assert_eq!(asked, [Asked::Leave]),
        }
    }
}

#[test]
fn a_reset_forgets_the_guest_and_keeps_the_connection() {
    let p = Played::joined("home");
    p.station.request(&scan(1, ""));
    p.station.request(&open(2, "cafe"));
    p.station.reset();
    p.report(Report::Networks(vec![network("home", 36)]));
    assert_eq!(p.events(), []);
    assert_eq!(
        p.asked(),
        [
            Asked::Scan(false),
            Asked::Join(0),
            Asked::StopScan,
            Asked::GiveUpJoin
        ]
    );
    p.station.request(&power(true));
    assert_eq!(p.events(), [Seen::Up { id: 0, channel: 6 }]);
}

#[test]
fn a_join_s_security_and_key_go_together() {
    let password = [b'p'; 64];
    let ask = |security, kind, length: usize| {
        let p = Played::on();
        p.station
            .request(&join(1, "home", security, kind, &password[..length]));
        (p.asked(), p.events())
    };
    for (security, kind, length) in [
        (RWL_SECURITY_OPEN, RWL_KEY_NONE, 0),
        (RWL_SECURITY_WPA2, RWL_KEY_PMK, 32),
        (RWL_SECURITY_WPA2, RWL_KEY_PASSWORD, 8),
        (RWL_SECURITY_WPA2, RWL_KEY_PASSWORD, 63),
        (RWL_SECURITY_WPA3, RWL_KEY_PASSWORD, 1),
    ] {
        assert_eq!(
            ask(security, kind, length),
            (vec![Asked::Join(length)], vec![])
        );
    }
    let refused = Seen::JoinFailed {
        id: 1,
        reason: RWL_JOIN_FAILED_SECURITY,
    };
    for (security, kind, length) in [
        (RWL_SECURITY_OPEN, RWL_KEY_PASSWORD, 8),
        (RWL_SECURITY_WPA2, RWL_KEY_NONE, 0),
        (RWL_SECURITY_WPA2, RWL_KEY_PMK, 31),
        (RWL_SECURITY_WPA2, RWL_KEY_PASSWORD, 7),
        (RWL_SECURITY_WPA3, RWL_KEY_PMK, 32),
        (RWL_SECURITY_WPA3, RWL_KEY_PASSWORD, 0),
        (3, RWL_KEY_NONE, 0),
        (RWL_SECURITY_WPA2, 3, 32),
    ] {
        assert_eq!(ask(security, kind, length), (vec![], vec![refused.clone()]));
    }
}

/// Whatever the guest writes, a record is read whole or not at all.
#[test]
fn a_malformed_request_is_dropped() {
    let p = Played::on();
    let good = [
        scan(1, "home"),
        join(2, "home", RWL_SECURITY_WPA2, RWL_KEY_PMK, &[7; 32]),
        power(false),
        record(RWL_REQUEST_ADDRESS, 0, &[2, 0, 0, 0, 0, 1, 0, 0]),
        leave(),
    ];
    for request in &good {
        for length in 0..request.len() {
            // Cut short, and with the length it then has.
            let mut cut = request[..length].to_vec();
            p.station.request(&cut);
            if length >= 8 {
                cut[4..8].copy_from_slice(&(length as u32).to_le_bytes());
                // A join's key and what follows it may be cut where the key ends before.
                if word(&cut, 0) != RWL_REQUEST_JOIN || length < 92 {
                    p.station.request(&cut);
                }
            }
        }
    }
    let patched = |mut request: Vec<u8>, at: usize, byte: u8| {
        request[at] = byte;
        p.station.request(&request);
    };
    patched(scan(1, "home"), offset_of!(RwlScan, ssid_length), 33);
    patched(scan(1, "home"), offset_of!(RwlHeader, id), 0);
    patched(open(1, "home"), offset_of!(RwlJoin, ssid_length), 33);
    patched(open(1, "home"), offset_of!(RwlJoin, ssid_length), 0);
    patched(open(1, "home"), offset_of!(RwlJoin, key_length), 65);
    patched(open(1, "home"), offset_of!(RwlHeader, id), 0);
    patched(power(false), offset_of!(RwlHeader, length), 0);
    patched(power(false), offset_of!(RwlHeader, kind), 99);
    assert_eq!(p.asked(), []);
    assert_eq!(p.events(), []);
    p.report(connection("home", 36));
    assert_eq!(p.events().len(), 1, "Wi-Fi is still on");
}

#[test]
fn the_host_is_woken_for_the_first_event_that_waits() {
    let p = Played::on();
    let wakes = || p.wakes.swap(0, Ordering::SeqCst);
    assert_eq!(wakes(), 0);
    p.report(connection("home", 36));
    p.report(Report::Quality(quality(-60)));
    assert_eq!(wakes(), 1);
    assert!(
        p.station.next_event(100).is_none(),
        "one longer than the room stays"
    );
    assert_eq!(p.events().len(), 2);
    p.report(Report::Quality(quality(-60)));
    assert_eq!(wakes(), 1);
    p.station.announce_ready();
    assert_eq!(wakes(), 0);
    assert_eq!(p.events().last(), Some(&Seen::Ready));
    let (reports, wakes) = (p.reports.clone(), p.wakes.clone());
    drop(p);
    reports(Report::Connection(None));
    assert_eq!(
        wakes.load(Ordering::SeqCst),
        0,
        "a dropped station wakes no one"
    );
}

/// A guest that takes no events costs the host a bounded queue.
#[test]
fn events_the_guest_does_not_take_are_bounded() {
    let p = Played::on();
    p.report(connection("home", 36));
    for id in 1..5000 {
        p.report(Report::Quality(quality(-60)));
        p.station.request(&open(id, "cafe"));
    }
    let events = p.events();
    assert!(events.len() <= EVENTS_MAX + 1, "{} events", events.len());
    p.station.request(&scan(9, ""));
    assert_eq!(
        p.asked().last(),
        Some(&Asked::Scan(false)),
        "it goes on from there"
    );
}

/// The elements of `network`, by their numbers.
fn elements(network: &Network) -> Vec<(u8, Vec<u8>)> {
    let bytes = super::elements::of(network);
    assert!(bytes.len() <= RWL_ELEMENTS_MAX as usize);
    let mut rest = bytes.as_slice();
    let mut out = Vec::new();
    while let [id, length, tail @ ..] = rest {
        let (body, tail) = tail.split_at(usize::from(*length));
        out.push((*id, body.to_vec()));
        rest = tail;
    }
    assert!(rest.is_empty());
    out
}

#[test]
fn a_network_s_elements_say_its_security_and_speed() {
    let of = |id: u8, network: &Network| {
        elements(network)
            .into_iter()
            .find(|element| element.0 == id)
            .map(|element| element.1)
    };
    let mut n = network("home", 44);
    n.width = 80;
    n.center = 42;
    assert_eq!(of(0, &n), Some(b"home".to_vec()));
    assert_eq!(of(48, &n), None, "an open network has no security element");
    assert_eq!(of(61, &n).map(|body| body[..2].to_vec()), Some(vec![44, 5]));
    assert_eq!(of(192, &n), Some(vec![1, 42, 0, 0xfa, 0xff]));
    n.width = 160;
    n.center = 50;
    assert_eq!(of(192, &n), Some(vec![1, 42, 50, 0xfa, 0xff]));
    n.channel = 64;
    assert_eq!(of(192, &n), Some(vec![1, 58, 50, 0xfa, 0xff]));
    assert_eq!(of(61, &n).map(|body| body[..2].to_vec()), Some(vec![64, 7]));
    n.security = Security::Wpa2;
    let ccmp = [0x00, 0x0f, 0xac, 4];
    let wpa2 = [
        &[1, 0][..],
        &ccmp,
        &[1, 0],
        &ccmp,
        &[1, 0, 0x00, 0x0f, 0xac, 2, 0, 0],
    ]
    .concat();
    assert_eq!(of(48, &n), Some(wpa2));
    n.security = Security::Wpa3;
    let wpa3 = of(48, &n).unwrap();
    assert_eq!(wpa3[12..18], [1, 0, 0x00, 0x0f, 0xac, 8]);
    assert_eq!(wpa3[18..], [0xc0, 0, 0, 0, 0x00, 0x0f, 0xac, 6]);
    let slow = network("cafe", 6);
    assert_eq!(of(3, &slow), Some(vec![6]));
    assert_eq!(of(191, &slow), None);
    assert_eq!(of(3, &n), None);
}

/// macOS 15 saves a network as hidden where the elements of the one it joined name no traffic map,
/// which tells a beacon's from a probe response's.
#[test]
fn a_network_s_elements_are_a_beacon_s() {
    for channel in [6, 44] {
        let all = elements(&network("home", channel));
        assert_eq!(all[0], (0, b"home".to_vec()), "the name comes first");
        assert!(all.contains(&(5, vec![0, 1, 0, 0])));
        assert!(all.is_sorted_by_key(|element| element.0));
    }
}

fn six(address: u8, width: u16) -> Network {
    Network {
        bssid: [2, 0, 0, 0, 6, address],
        band: Band::Six,
        channel: 37,
        center: 47,
        width,
        security: Security::Wpa3,
        generation: Generation::Ax,
        ..network("home", 36)
    }
}

/// The band, channel, middle, width and address's end of the networks and links the guest is
/// told of, and the width of a link's quality.
fn told(p: &Played) -> Vec<(u8, [u8; 2], u16, u8, u16)> {
    let half = |event: &[u8], at: usize| u16::from_le_bytes(event[at..at + 2].try_into().unwrap());
    std::iter::from_fn(|| p.station.next_event(RWL_EVENT_MAX as usize))
        .filter_map(|event| {
            let link = word(&event, 0) == RWL_EVENT_LINK;
            let at = match word(&event, 0) {
                RWL_EVENT_NETWORK => offset_of!(RwlNetworkEvent, network),
                RWL_EVENT_LINK if word(&event, offset_of!(RwlLink, up)) != 0 => {
                    offset_of!(RwlLink, network)
                }
                _ => return None,
            };
            let quality = offset_of!(RwlLink, quality) + offset_of!(RwlQuality, width);
            Some((
                event[at + offset_of!(RwlNetwork, band)],
                [
                    event[at + offset_of!(RwlNetwork, channel)],
                    event[at + offset_of!(RwlNetwork, center)],
                ],
                half(&event, at + offset_of!(RwlNetwork, width)),
                event[at + offset_of!(RwlNetwork, bssid) + 5],
                if link { half(&event, quality) } else { 0 },
            ))
        })
        .collect()
}

#[test]
fn an_access_point_on_6_ghz_is_told_on_5_ghz_while_the_host_is_on_it() {
    let on = |network: &Network| {
        let mut quality = quality(-50);
        quality.width = network.width;
        Report::Connection(Some(Connection {
            network: network.clone(),
            quality,
        }))
    };
    let (five, near) = (RWL_BAND_5, six(1, 160));
    let p = Played::on();
    // The host is on it already, and no scan has shown the network on 5 GHz.
    p.report(on(&near));
    assert_eq!(told(&p), [(five, [36, 42], 80, 1, 80)]);
    let mut wide = network("home", 100);
    (wide.width, wide.center) = (160, 114);
    let air = || vec![near.clone(), six(2, 80), wide.clone(), network("home", 6)];
    let heard = |p: &Played| {
        p.station.request(&scan(7, ""));
        p.report(Report::Networks(air()));
        told(p)
    };
    // It keeps its channel in a scan, and the other one on 6 GHz stays what it is.
    let others = [
        (RWL_BAND_6, [37, 47], 80, 2, 0),
        (five, [100, 114], 160, 100, 0),
        (RWL_BAND_2, [6, 6], 20, 6, 0),
    ];
    let mut all = vec![(five, [36, 42], 80, 1, 0)];
    all.extend(others);
    assert_eq!(heard(&p), all);
    p.report(on(&near));
    assert_eq!(told(&p), [], "nothing new");
    // To the next one, and to 5 GHz and back: told once each.
    p.report(on(&six(2, 80)));
    assert_eq!(told(&p), [(five, [100, 106], 80, 2, 80)]);
    p.report(on(&wide));
    assert_eq!(told(&p), [(five, [100, 114], 160, 100, 160)]);
    p.report(on(&near));
    assert_eq!(told(&p), [(five, [100, 106], 80, 1, 80)]);
    all[0] = (five, [100, 106], 80, 1, 0);
    assert_eq!(heard(&p), all);
    // A join of its name is answered by it, and one that leads there too.
    p.station.request(&open(8, "home"));
    assert_eq!(told(&p), [(five, [100, 106], 80, 1, 80)]);
    p.report(Report::Connection(None));
    p.station.request(&open(9, "home"));
    p.report(on(&near));
    assert_eq!(told(&p), [(five, [100, 106], 80, 1, 80)]);
    // Off it, it is one of the others.
    p.report(Report::Connection(None));
    all[0] = (RWL_BAND_6, [37, 47], 160, 1, 0);
    assert_eq!(heard(&p), all);
}

#[test]
fn a_network_on_6_ghz_alone_is_told_on_5_ghz() {
    let p = Played::on();
    let named = |name: &str, network: Network| Network {
        name: Name::new(name.as_bytes()).unwrap(),
        ..network
    };
    let heard = |air: Vec<Network>| {
        p.station.request(&scan(7, ""));
        p.report(Report::Networks(air));
        told(&p)
    };
    let alone = || vec![named("attic", six(1, 160)), named("attic", six(2, 20))];
    let mut air = alone();
    air.extend([six(3, 80), network("home", 6)]);
    assert_eq!(
        heard(air),
        [
            (RWL_BAND_5, [36, 42], 80, 1, 0),
            (RWL_BAND_5, [36, 36], 20, 2, 0),
            (RWL_BAND_6, [37, 47], 80, 3, 0),
            (RWL_BAND_2, [6, 6], 20, 6, 0),
        ],
        "one that is on 2.4 GHz too is chosen there"
    );
    // The guest joins it, and it stays on the channel it was chosen by.
    let key = join(8, "attic", RWL_SECURITY_WPA3, RWL_KEY_PASSWORD, b"long one");
    p.station.request(&key);
    assert_eq!(p.asked().last(), Some(&Asked::Join(8)));
    p.report(Report::Connection(Some(Connection {
        network: named("attic", six(1, 160)),
        quality: quality(-50),
    })));
    assert_eq!(told(&p), [(RWL_BAND_5, [36, 42], 80, 1, 20)]);
    assert_eq!(heard(alone())[0], (RWL_BAND_5, [36, 42], 80, 1, 0));
}

/// The Wi-Fi comes on under a kext that tells macOS of 6 GHz networks.
fn power_six() -> Vec<u8> {
    let bits = RWL_POWER_ON | RWL_POWER_SIX;
    record(RWL_REQUEST_POWER, 0, &bits.to_le_bytes())
}

#[test]
fn a_kext_that_tells_macos_of_6_ghz_is_told_of_it() {
    let p = Played::new();
    let on = |width: u16| {
        let mut quality = quality(-50);
        quality.width = width;
        Report::Connection(Some(Connection {
            network: six(1, width),
            quality,
        }))
    };
    let heard = |p: &Played| {
        p.station.request(&scan(7, ""));
        p.report(Report::Networks(vec![six(1, 160), network("home", 36)]));
        told(p)
    };
    // The host was on it before the guest was there.
    p.report(on(160));
    p.station.request(&power_six());
    assert_eq!(told(&p), [(RWL_BAND_6, [37, 47], 160, 1, 160)]);
    let as_it_is = [
        (RWL_BAND_6, [37, 47], 160, 1, 0),
        (RWL_BAND_5, [36, 36], 20, 36, 0),
    ];
    assert_eq!(heard(&p), as_it_is);
    p.report(Report::Connection(None));
    assert_eq!(heard(&p), as_it_is, "heard on 5 GHz too, and not joined");
    // Another kext after a stop, or the same after an off, says for itself.
    p.report(on(80));
    assert_eq!(told(&p), [(RWL_BAND_6, [37, 47], 80, 1, 80)]);
    p.station.reset();
    p.station.request(&power(true));
    assert_eq!(told(&p), [(RWL_BAND_5, [36, 36], 20, 1, 20)]);
    p.station.request(&power(false));
    p.station.request(&power_six());
    assert_eq!(told(&p), [(RWL_BAND_6, [37, 47], 80, 1, 80)]);
}

#[test]
fn a_network_on_6_ghz_has_802_11ax_s_elements() {
    let of = |network: &Network| {
        elements(network)
            .into_iter()
            .filter(|(id, _)| ![0, 1, 5, 48].contains(id))
            .collect::<Vec<_>>()
    };
    // By IEEE Std 802.11ax-2021, 9.4.2.248, 9.4.2.249 and 9.4.2.263.
    let streams = [0xfa, 0xff];
    let capabilities = |widths: u8, times: usize| {
        let mut body = vec![35, 1, 0, 0, 0, 0, 0, widths, 0x20];
        body.extend([0; 9]);
        body.extend(streams.repeat(times));
        (255, body)
    };
    let operation = |place: [u8; 4]| {
        let mut body = vec![36, 0xf0, 0x3f, 0x03, 0x80, 0xfc, 0xff];
        body.extend(place);
        body.push(6);
        (255, body)
    };
    let hash = (244, vec![0x20]);
    let band = (255, vec![59, 0x3d, 0x06]);
    let mut n = six(1, 160);
    let mut all = vec![
        hash,
        capabilities(0x0c, 4),
        operation([37, 3, 39, 47]),
        band,
    ];
    assert_eq!(of(&n), all);
    n.channel = 49;
    all[2] = operation([49, 3, 55, 47]);
    assert_eq!(of(&n), all);
    (n.channel, n.center, n.width) = (37, 39, 80);
    all[1] = capabilities(0x04, 2);
    all[2] = operation([37, 2, 39, 0]);
    assert_eq!(of(&n), all);
    (n.center, n.width) = (35, 40);
    all[2] = operation([37, 1, 35, 0]);
    assert_eq!(of(&n), all);
    (n.center, n.width) = (37, 20);
    all[1] = capabilities(0, 2);
    all[2] = operation([37, 0, 37, 0]);
    assert_eq!(of(&n), all);
    n.security = Security::Open;
    assert_eq!(of(&n), all[1..], "no key, and no way to prove one");
}

/// A station on the made-up radio, and what the guest sees of it.
struct Aired {
    station: Station,
    made_up: MadeUp,
}

impl Aired {
    fn new(networks: &str) -> Aired {
        let mut made_up = None;
        let station = Station::new(
            || {},
            |reports| {
                let (radio, commands) = MadeUp::start(reports)?;
                made_up = Some(commands);
                Ok(radio)
            },
        )
        .unwrap();
        let made_up = made_up.unwrap();
        made_up.command(networks).unwrap();
        station.request(&power(true));
        Aired { station, made_up }
    }

    /// The next event, which the radio's thread makes within a moment.
    #[allow(
        clippy::disallowed_methods,
        reason = "a bound on another thread's work"
    )]
    fn event(&self) -> Seen {
        let until = Instant::now() + Duration::from_secs(20);
        loop {
            if let Some(event) = self.station.next_event(RWL_EVENT_MAX as usize) {
                return Seen::of(&event);
            }
            assert!(Instant::now() < until, "no event came");
            std::thread::sleep(Duration::from_millis(5));
        }
    }
}

#[test]
fn the_made_up_radio_scans_joins_and_leaves() {
    let pmk = "5a".repeat(32);
    let a = Aired::new(&format!(
        "net name=made%20up channel=6; net name=home channel=36 width=80 security=wpa2 pmk={pmk}"
    ));
    a.station.request(&scan(1, ""));
    assert_eq!(a.event(), Seen::Network { id: 1, channel: 6 });
    assert_eq!(a.event(), Seen::Network { id: 1, channel: 36 });
    assert_eq!(
        a.event(),
        Seen::ScanDone {
            id: 1,
            status: RWL_SCAN_OK,
            count: 2
        }
    );
    a.station.request(&open(2, "made up"));
    assert_eq!(a.event(), Seen::Up { id: 2, channel: 6 });
    a.station.request(&leave());
    assert_eq!(a.event(), Seen::Down(RWL_DOWN_LEFT));
    let home = |id, key: &[u8]| join(id, "home", RWL_SECURITY_WPA2, RWL_KEY_PMK, key);
    a.station.request(&home(3, &[1; 32]));
    assert_eq!(
        a.event(),
        Seen::JoinFailed {
            id: 3,
            reason: RWL_JOIN_FAILED_KEY
        }
    );
    a.station.request(&home(4, &[0x5a; 32]));
    assert_eq!(a.event(), Seen::Up { id: 4, channel: 36 });
    // A join given up is answered by nothing more, and costs no connection.
    a.station.request(&open(6, "made up"));
    a.station.request(&leave());
    assert_eq!(
        a.event(),
        Seen::JoinFailed {
            id: 6,
            reason: RWL_JOIN_FAILED_REPLACED
        }
    );
    a.station.request(&open(5, "nowhere"));
    assert_eq!(
        a.event(),
        Seen::JoinFailed {
            id: 5,
            reason: RWL_JOIN_FAILED_NOT_FOUND
        }
    );
}

#[test]
fn a_made_up_join_lands_on_6_ghz() {
    let six = "02:00:00:00:06:01";
    let key = "security=wpa3 password=long%20one";
    let a = Aired::new(&format!(
        "net name=home channel=149 width=80 bssid=02:00:00:00:05:01 {key}; \
         net name=home channel=37 band=6 width=160 bssid={six} lands=1 {key}"
    ));
    a.station.request(&scan(1, ""));
    let seen = [a.event(), a.event(), a.event()];
    assert_eq!(seen[1], Seen::Network { id: 1, channel: 37 });
    let sae = join(2, "home", RWL_SECURITY_WPA3, RWL_KEY_PASSWORD, b"long one");
    a.station.request(&sae);
    assert_eq!(
        a.event(),
        Seen::Up {
            id: 2,
            channel: 149
        }
    );
    let connect = |bssid: &str| {
        let command = format!("connect name=home bssid={bssid}");
        a.made_up.command(&command).unwrap();
        a.event()
    };
    let up = Seen::Up {
        id: 0,
        channel: 149,
    };
    assert_eq!(connect("02:00:00:00:05:01"), up);
    assert_eq!(connect(six), up);
}

#[test]
fn the_made_up_host_connects_by_itself() {
    let a = Aired::new("net name=home channel=44 width=80 security=wpa3 password=long%20one");
    a.made_up.command("connect name=home").unwrap();
    assert_eq!(a.event(), Seen::Up { id: 0, channel: 44 });
    a.made_up.command("lose").unwrap();
    assert_eq!(a.event(), Seen::Down(RWL_DOWN_HOST));
    let sae = |id, key: &[u8]| join(id, "home", RWL_SECURITY_WPA3, RWL_KEY_PASSWORD, key);
    a.made_up.command("fail reason=timeout").unwrap();
    a.station.request(&sae(1, b"long one"));
    assert_eq!(
        a.event(),
        Seen::JoinFailed {
            id: 1,
            reason: RWL_JOIN_FAILED_TIMEOUT
        }
    );
    a.made_up.command("fail reason=none; anykey on=1").unwrap();
    a.station.request(&sae(2, b"wrong"));
    assert_eq!(a.event(), Seen::Up { id: 2, channel: 44 });
    a.made_up.command("gone name=home").unwrap();
    assert_eq!(a.event(), Seen::Down(RWL_DOWN_HOST));
}

/// What macOS does by itself as a link ends: it joins the network again, 0.4 s after.
#[test]
fn what_the_made_up_host_s_user_does_stands() {
    let a = Aired::new("net name=home channel=44; net name=cafe channel=6");
    a.station.request(&open(1, "home"));
    assert_eq!(a.event(), Seen::Up { id: 1, channel: 44 });
    a.made_up.command("connect name=cafe").unwrap();
    assert_eq!(a.event(), Seen::Down(RWL_DOWN_HOST));
    assert_eq!(a.event(), Seen::Up { id: 0, channel: 6 });
    a.station.request(&open(2, "home"));
    assert_eq!(a.event(), refused(2));
    a.made_up.command("disconnect").unwrap();
    assert_eq!(a.event(), Seen::Down(RWL_DOWN_HOST));
    for (id, name) in [(3, "cafe"), (4, "home")] {
        a.station.request(&open(id, name));
        assert_eq!(a.event(), refused(id));
    }
    a.station.request(&power(false));
    a.station.request(&power(true));
    a.station.request(&open(5, "cafe"));
    assert_eq!(a.event(), Seen::Up { id: 5, channel: 6 });
    // A lost connection is no choice of theirs.
    a.made_up.command("lose").unwrap();
    assert_eq!(a.event(), Seen::Down(RWL_DOWN_HOST));
    a.station.request(&open(6, "cafe"));
    assert_eq!(a.event(), Seen::Up { id: 6, channel: 6 });
}

/// Each word of the guest's driver is a line of its own, and any other is told as unknown;
/// reims-ctl reads the lines, and by none of them takes the card for used
/// (crates/reims-ctl/src/logs/wireless/glance.rs).
#[test]
fn the_drivers_word_is_told_in_a_line() {
    let a = Aired::new("");
    crate::test_log::start();
    let words = [
        RWL_DRIVER_STARTS,
        RWL_DRIVER_SAME_TYPES,
        RWL_DRIVER_OTHER_TYPES,
        RWL_DRIVER_NO_TYPES,
        0,
        5,
        u32::MAX,
    ];
    for word in words {
        a.station.driver(word);
    }
    let lines: Vec<String> = crate::test_log::lines()
        .iter()
        .filter_map(|l| l.strip_prefix("station: the driver of the card says: "))
        .map(str::to_owned)
        .collect();
    assert_eq!(
        lines,
        [
            "it knows this macOS, and has started",
            "it does not know this macOS, whose Wi-Fi types it knows, and does not start",
            "it does not know this macOS, which has other Wi-Fi types, and does not start",
            "it does not know this macOS, could not compare its Wi-Fi types, and does not start",
            "nothing yet, as the VM starts again",
            "a word this reims-vgpu does not know",
            "a word this reims-vgpu does not know",
        ]
    );
}

#[test]
fn a_command_that_is_none_changes_nothing() {
    let a = Aired::new("");
    for wrong in [
        "dance",
        "net name=x",
        "net name=x channel=15",
        "net name=x channel=165 width=80",
        "net name=x channel=36 width=30",
        "net name=x channel=36 pmk=5a",
        "net name=x channel=36 colour=red",
        "net name=x%2 channel=36",
        "net name=x channel=36 band=6",
        "net name=x channel=37 band=7",
        "net name=x channel=36 lands=yes",
        "connect",
        "connect name=x bssid=02:00",
        "fail reason=bad",
        "disconnect now",
        "lose name=y",
    ] {
        let all = format!("net name=y channel=1; {wrong}");
        assert_eq!(a.made_up.command(&all), Err(wrong.to_owned()));
    }
    a.station.request(&scan(1, ""));
    assert_eq!(
        a.event(),
        Seen::ScanDone {
            id: 1,
            status: RWL_SCAN_OK,
            count: 0
        }
    );
}
