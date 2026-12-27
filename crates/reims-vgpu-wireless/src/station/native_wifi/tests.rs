//! The radio against a Windows the tests play: it answers the calls and gives its notices in the
//! order the Native Wifi API's documentation has them. How a real Windows behaves is not checked
//! here: no service, DLL or radio is used.

use std::collections::HashMap;
use std::time::Instant;

use super::super::host::Look;
use super::super::tests::{noises, open, power, reported, scan};
use super::super::{Band, Join, JoinFailure, Key, Name, Report, Secret, Security, Station};
use super::calls::*;
use super::points::tests::{point, rsn};
use super::*;

const RADIO: Id = 3;
const SECOND: Id = 12;
const GONE: Code = 1062;

/// `WLAN_REASON_CODE`s, by the names the tests need.
const KEY_REFUSED: u32 = 0x4_8014;
const LOST: u32 = 0x3_800b;
const NO_ANSWER: u32 = 0x3_8003;

/// The Windows, and what it was asked.
#[derive(Default)]
struct World {
    adapters: Vec<(Id, bool)>,
    points: Vec<Point>,
    link: Option<Link>,
    /// The number of the link's channel.
    number: u32,
    profiles: Vec<(String, String)>,
    asked: Vec<String>,
    /// The XML of the last profile given with a connect.
    given: String,
    /// The calls that fail, by their names, and "all".
    fails: HashMap<&'static str, Code>,
    /// What came of the acts, which the radio is told next.
    acted: Vec<Acted>,
    /// Windows is still at the try before, and takes no act: the last one waits.
    busy: bool,
    waits: Option<(Act, u32)>,
}

impl World {
    /// Does what the radio had it asked to, unless it is busy.
    fn take(&mut self) {
        let Some((act, number)) = self.waits.take_if(|_| !self.busy) else {
            return;
        };
        let (call, what) = match &act {
            Act::By(profile) => ("connect", profile.as_str()),
            Act::ByNew(xml) => {
                self.given = String::from_utf8(xml.bytes().to_vec()).unwrap();
                ("connect new", "")
            }
            Act::End => ("disconnect", ""),
        };
        self.asked
            .push(format!("{call} {what}").trim_end().to_owned());
        let code = self.fails.get(call).or(self.fails.get("all")).copied();
        self.acted.push(Acted {
            number,
            name: act.name(),
            took: Duration::ZERO,
            result: code.map_or(Ok(()), Err),
        });
    }
}

struct Service(Arc<Mutex<World>>);

impl Service {
    fn asked<T>(
        &self,
        call: &'static str,
        what: &str,
        answer: impl FnOnce(&mut World) -> Result<T, Code>,
    ) -> Result<T, Code> {
        let mut world = self.0.lock();
        if ![
            "link", "signal", "adapters", "points", "profiles", "profile",
        ]
        .contains(&call)
        {
            let asked = format!("{call} {what}");
            world.asked.push(asked.trim_end().to_owned());
        }
        let code = world.fails.get(call).or(world.fails.get("all")).copied();
        code.map_or_else(|| answer(&mut world), Err)
    }
}

impl Calls for Service {
    fn adapters(&mut self) -> Result<Vec<Adapter>, Code> {
        self.asked("adapters", "", |world| {
            let adapter = |(id, connected): &(Id, bool)| Adapter {
                id: *id,
                connected: *connected,
            };
            Ok(world.adapters.iter().map(adapter).collect())
        })
    }

    fn scan(&mut self, _: Id, name: Option<&[u8]>) -> Result<(), Code> {
        let name = String::from_utf8_lossy(name.unwrap_or_default());
        self.asked("scan", &name, |_| Ok(()))
    }

    fn points(&mut self, _: Id) -> Result<Vec<Point>, Code> {
        self.asked("points", "", |world| Ok(world.points.clone()))
    }

    fn link(&mut self, _: Id) -> Result<Link, Code> {
        self.asked("link", "", |world| world.link.clone().ok_or(NOT_CONNECTED))
    }

    fn signal(&mut self, _: Id) -> Result<i32, Code> {
        self.asked("signal", "", |world| {
            world.link.as_ref().map(|_| -60).ok_or(NOT_CONNECTED)
        })
    }

    fn channel(&mut self, _: Id) -> Result<u32, Code> {
        self.asked("channel", "", |world| Ok(world.number))
    }

    fn profiles(&mut self, _: Id) -> Result<Vec<String>, Code> {
        self.asked("profiles", "", |world| {
            Ok(world
                .profiles
                .iter()
                .map(|(name, _)| name.clone())
                .collect())
        })
    }

    fn profile(&mut self, _: Id, profile: &str) -> Result<String, Code> {
        self.asked("profile", profile, |world| {
            let mut profiles = world.profiles.iter();
            let found = profiles.find(|(name, _)| name == profile);
            found.map(|(_, xml)| xml.clone()).ok_or(NOT_FOUND)
        })
    }

    fn act(&mut self, _: Id, act: Act, number: u32) {
        let mut world = self.0.lock();
        world.waits = Some((act, number));
        world.take();
    }

    fn keep(&mut self, _: Id, profile: &str) -> Result<(), Code> {
        self.asked("keep", profile, |world| {
            world
                .profiles
                .insert(0, (profile.into(), world.given.clone()));
            Ok(())
        })
    }
}

fn show(report: &Report) -> String {
    let text = |name: &Name| String::from_utf8_lossy(name.bytes()).into_owned();
    match report {
        Report::Networks(networks) => {
            let mut names: Vec<_> = networks.iter().map(|n| text(&n.name)).collect();
            names.sort();
            format!("heard {}", names.join(" "))
        }
        Report::ScanFailed => "scan failed".into(),
        Report::JoinFailed(reason) => format!(
            "join failed: {}",
            match reason {
                JoinFailure::Other => "other",
                JoinFailure::Key => "key",
                JoinFailure::NotFound => "not found",
                JoinFailure::Timeout => "timeout",
                JoinFailure::Security => "security",
            }
        ),
        Report::JoinLate => "join late".into(),
        Report::Connection(None) => "down".into(),
        Report::Connection(Some(on)) if on.network.band == Band::Six => {
            format!("up {} on 6 GHz", text(&on.network.name))
        }
        Report::Connection(Some(on)) => format!("up {}", text(&on.network.name)),
        Report::Left => "left".into(),
        Report::Quality(quality) => format!(
            "quality {} dBm {} kbit/s",
            quality.signal, quality.transmit_kbps
        ),
    }
}

/// The access point of the network `name`, whose address goes by its first letter.
fn heard(name: &str, ways: &[u8]) -> Point {
    let elements = if ways.is_empty() {
        vec![]
    } else {
        vec![rsn(ways)]
    };
    point(name, name.as_bytes()[0], !ways.is_empty(), &elements)
}

fn link(name: &str, profile: &str, mode: Mode) -> Link {
    Link {
        mode,
        profile: profile.into(),
        name: name.into(),
        bssid: heard(name, &[]).bssid,
        phy: 8,
        auth: 7,
        signal: 80,
        receive_kbps: 780_000,
        transmit_kbps: 866_700,
    }
}

fn profile(name: &str, network: &str, login: &str) -> (String, String) {
    let hex: String = network.bytes().map(|b| format!("{b:02X}")).collect();
    let xml = format!(
        "<WLANProfile><name>{name}</name><SSIDConfig><SSID><hex>{hex}</hex>\
         <name>{network}</name></SSID></SSIDConfig><connectionType>ESS</connectionType>\
         <MSM><security><authEncryption><authentication>{login}</authentication>\
         <encryption>AES</encryption></authEncryption></security></MSM></WLANProfile>"
    );
    (name.into(), xml)
}

fn attempt(name: &str, profile: &str, mode: Mode, reason: u32) -> Attempt {
    Attempt {
        mode,
        profile: profile.into(),
        name: name.into(),
        reason,
    }
}

/// The radio's side and Windows'.
struct Played {
    follower: Follower,
    world: Arc<Mutex<World>>,
    reports: Arc<Mutex<Vec<String>>>,
    now: Instant,
}

/// A Windows that hears three networks and has a profile for two of them: Attic, which it is on
/// where `connected`, and Loft.
fn world(connected: bool) -> World {
    World {
        adapters: vec![(RADIO, connected)],
        points: vec![
            heard("Attic", &[2]),
            heard("Loft", &[2]),
            heard("Shed", &[]),
        ],
        link: connected.then(|| link("Attic", "Attic", Mode::Auto)),
        number: 11,
        profiles: vec![
            profile("Attic", "Attic", "WPA2PSK"),
            profile("Loft", "Loft", "WPA2PSK"),
        ],
        ..World::default()
    }
}

impl Played {
    /// The radio, started on `world`.
    fn with(world: World) -> Played {
        Played::telling(world, None)
    }

    /// One that tells a station too, where one is given.
    fn telling(world: World, station: Option<Reports>) -> Played {
        let world = Arc::new(Mutex::new(world));
        let reports: Arc<Mutex<Vec<String>>> = Arc::default();
        let (opens, keeps) = (world.clone(), reports.clone());
        let mut follower = Follower::new(
            Arc::new(move |report| {
                keeps.lock().push(show(&report));
                if let Some(station) = &station {
                    station(report);
                }
            }),
            Files::default(),
            Box::new(move || {
                let all = opens.lock().fails.get("all").copied();
                let service: Box<dyn Calls> = Box::new(Service(opens.clone()));
                all.map_or(Ok(service), Err)
            }),
        );
        #[allow(clippy::disallowed_methods, reason = "a time to start from")]
        let now = Instant::now();
        assert!(follower.begin(now).is_ok());
        Played {
            follower,
            world,
            reports,
            now,
        }
    }

    fn on(connected: bool) -> Played {
        let played = Played::with(world(connected));
        let told: &[&str] = if connected { &["up Attic"] } else { &[] };
        assert_eq!(played.reports(), told);
        played
    }

    fn reports(&self) -> Vec<String> {
        std::mem::take(&mut *self.reports.lock())
    }

    fn asked(&self) -> Vec<String> {
        std::mem::take(&mut self.world.lock().asked)
    }

    fn notice(&mut self, notice: Notice) {
        self.follower.notice(RADIO, notice, self.now);
        self.settle();
    }

    /// The radio hears what came of what it had Windows do.
    fn settle(&mut self) {
        loop {
            let acted = std::mem::take(&mut self.world.lock().acted);
            if acted.is_empty() {
                return;
            }
            for acted in acted {
                self.follower.notice(RADIO, Notice::Acted(acted), self.now);
            }
        }
    }

    fn later(&mut self, seconds: u64) {
        self.now += Duration::from_secs(seconds);
        self.follower.due(self.now);
        self.settle();
    }

    fn scan(&mut self) {
        self.follower.scan(None, self.now);
        self.settle();
    }

    fn give_up_join(&mut self) {
        self.follower.give_up_join(self.now);
        self.settle();
    }

    fn leave(&mut self) {
        self.follower.leave(self.now);
        self.settle();
    }

    /// Windows is done with the try before, and does what it was asked last.
    fn is_free(&mut self) {
        let mut world = self.world.lock();
        world.busy = false;
        world.take();
        drop(world);
        self.settle();
    }

    fn join(&mut self, name: &str, security: Security, key: Key) {
        let join = Join {
            name: Name::new(name.as_bytes()).unwrap(),
            bssid: None,
            security,
            key,
        };
        self.follower.join(join, self.now);
        self.settle();
    }

    /// Joins a network with a key made of the guest's password.
    fn join_with_key(&mut self, name: &str) {
        self.join(name, Security::Wpa2, Key::Pmk(Secret::new(&[1; 32])));
    }

    fn started(&mut self, name: &str, profile: &str, mode: Mode) {
        self.notice(Notice::Started(attempt(name, profile, mode, 0)));
    }

    /// The host is on another network now, or on none.
    fn is_on(&self, link: Option<Link>) {
        let mut world = self.world.lock();
        world.adapters[0].1 = link.is_some();
        world.link = link;
    }

    fn ended(&mut self, name: &str, reason: u32) {
        self.is_on(None);
        let ended = attempt(name, name, Mode::Saved, reason);
        self.notice(Notice::Disconnected(ended));
    }

    fn connected(&mut self, name: &str, profile: &str, mode: Mode) {
        self.is_on(Some(link(name, profile, mode)));
        self.notice(Notice::Completed(attempt(name, profile, mode, 0)));
    }

    fn failed(&mut self, name: &str, profile: &str, mode: Mode, reason: u32) {
        self.notice(Notice::Completed(attempt(name, profile, mode, reason)));
    }
}

const NOTHING: [&str; 0] = [];

#[test]
fn a_scan() {
    let mut played = Played::on(false);
    let mut points = played.world.lock().points.clone();
    points.push(heard("Works", &[1]));
    points.push(heard("Attic", &[2]));
    played.world.lock().points = points;
    played.scan();
    assert_eq!(played.asked(), ["scan"]);
    assert_eq!(played.reports(), NOTHING);
    played.notice(Notice::Scanned);
    assert_eq!(played.reports(), ["heard Attic Loft Shed"], "once each");
    played.notice(Notice::Scanned);
    assert_eq!(played.reports(), NOTHING, "one the guest did not ask for");

    let name = Name::new(b"Attic").unwrap();
    played.follower.scan(Some(&name), played.now);
    assert_eq!(played.asked(), ["scan Attic"]);
    // What Windows knows answers one that fails too.
    played.notice(Notice::ScanFailed(1));
    assert_eq!(played.reports(), ["heard Attic Loft Shed"]);

    played.scan();
    played.follower.stop_scan();
    played.notice(Notice::Scanned);
    assert_eq!(played.reports(), NOTHING);

    // Windows tells nothing: what is known answers it.
    played.scan();
    played.later(4);
    assert_eq!(played.reports(), NOTHING);
    played.later(6);
    assert_eq!(played.reports()[0], "heard Attic Loft Shed");
}

/// A scan takes the radio off its channel, and some lose the link by it
#[test]
fn a_host_on_a_network_scans_for_the_guest_once_a_minute_at_most() {
    let mut played = Played::on(true);
    let asks = |played: &mut Played, name: Option<&str>| {
        let name = name.map(|name| Name::new(name.as_bytes()).unwrap());
        played.follower.scan(name.as_ref(), played.now);
        let asked = played.asked().len();
        if asked == 1 {
            played.notice(Notice::Scanned);
        }
        let answer = ["heard Attic Loft Shed"];
        assert_eq!(played.reports(), answer, "each has its answer");
        asked
    };
    // macOS asks in parts, one after the other.
    let first: Vec<usize> = (0..5)
        .map(|_| {
            played.now += Duration::from_secs(10);
            asks(&mut played, None)
        })
        .collect();
    assert_eq!(first, [1, 0, 0, 0, 0]);
    // One that hides its name is looked for at once, and then no more often than the rest.
    assert_eq!(asks(&mut played, Some("Cellar")), 1);
    assert_eq!(asks(&mut played, Some("Loft")), 0, "one that is heard");
    assert_eq!(asks(&mut played, Some("Barn")), 1, "another");
    played.now += Duration::from_secs(59);
    assert_eq!(asks(&mut played, Some("Cellar")), 0);
    assert_eq!(asks(&mut played, None), 0);
    played.now += Duration::from_secs(1);
    assert_eq!(asks(&mut played, None), 1);

    // Another program's scan counts too, also one that failed.
    for notice in [Notice::Scanned, Notice::ScanFailed(0)] {
        played.now += Duration::from_secs(50);
        played.notice(notice);
        played.now += Duration::from_secs(50);
        assert_eq!(asks(&mut played, None), 0);
    }
    // A network known from the list alone is joined.
    played.join_with_key("Loft");
    assert_eq!(played.asked(), ["connect Loft"]);
}

#[test]
fn a_scan_that_breaks_the_hosts_link_is_the_last_for_ten_minutes() {
    // The link is lost, and the host's user ends it.
    for (reason, waits) in [(LOST, 10), (0, 1)] {
        let mut played = Played::on(true);
        played.scan();
        assert_eq!(played.asked(), ["scan"]);
        played.ended("Attic", reason);
        played.connected("Attic", "Attic", Mode::Auto);
        for minute in 1..=waits {
            played.now += Duration::from_secs(60);
            played.scan();
            assert_eq!(played.asked().len(), usize::from(minute == waits));
        }
    }
}

#[test]
fn a_network_the_host_forgets_between_scans_is_shown_and_joined() {
    let hears = |played: &Played, names: &[&str]| {
        let points = names.iter().map(|name| heard(name, &[2]));
        played.world.lock().points = points.collect();
    };
    let scan = |played: &mut Played| {
        played.scan();
        if played.asked() == ["scan"] {
            played.notice(Notice::Scanned);
        }
        played.reports()
    };
    let mut played = Played::on(true);
    assert_eq!(scan(&mut played), ["heard Attic Loft Shed"]);
    hears(&played, &["Attic"]);
    assert_eq!(scan(&mut played), ["heard Attic Loft Shed"]);
    // What is heard meanwhile comes to it, also by a scan the guest did not ask for.
    hears(&played, &["Attic", "Barn"]);
    played.notice(Notice::Scanned);
    assert_eq!(scan(&mut played), ["heard Attic Barn Loft Shed"]);
    hears(&played, &["Attic"]);
    assert_eq!(scan(&mut played), ["heard Attic Barn Loft Shed"]);
    // The guest's next scan starts afresh.
    played.now += Duration::from_secs(60);
    assert_eq!(scan(&mut played), ["heard Attic"]);

    // The host's own network is never one that was kept.
    hears(&played, &["Attic", "Loft"]);
    assert_eq!(scan(&mut played), ["heard Attic Loft"]);
    hears(&played, &[]);
    assert_eq!(scan(&mut played), ["heard Loft"]);
    played.join_with_key("Loft");
    assert_eq!(played.asked(), ["connect Loft"]);

    // Nothing is kept past the host's connection.
    let mut played = Played::on(true);
    assert_eq!(scan(&mut played), ["heard Attic Loft Shed"]);
    hears(&played, &["Attic"]);
    played.now += Duration::from_secs(10);
    played.ended("Attic", LOST);
    played.connected("Attic", "Attic", Mode::Auto);
    assert_eq!(played.reports(), ["down", "up Attic"]);
    assert_eq!(scan(&mut played), ["heard Attic"]);
}

/// Such a scan hears the host's network alone, and the next is far away: what was kept stays, but
/// not for another network the host is on after it
#[test]
fn what_was_kept_stays_where_a_scan_breaks_the_hosts_link() {
    for (next, shows) in [
        ("Attic", "heard Attic Loft Shed"),
        ("Loft", "heard Attic Loft"),
    ] {
        let mut played = Played::on(true);
        played.scan();
        played.notice(Notice::Scanned);
        assert_eq!(played.reports()[0], "heard Attic Loft Shed");
        played.now += Duration::from_secs(60);
        played.scan();
        assert_eq!(played.asked(), ["scan", "scan"]);
        played.world.lock().points = vec![heard("Attic", &[2])];
        played.ended("Attic", LOST);
        played.notice(Notice::Scanned);
        assert_eq!(played.reports(), ["down", "heard Attic Loft Shed"]);
        played.world.lock().points.push(heard("Loft", &[2]));
        played.connected(next, next, Mode::Auto);
        played.scan();
        assert_eq!(played.asked(), NOTHING);
        assert_eq!(played.reports()[1], shows);
    }
    // The next scan of the radio's starts afresh, also while the host is on no network.
    let mut played = Played::on(true);
    played.scan();
    played.ended("Attic", LOST);
    played.notice(Notice::Scanned);
    played.world.lock().points = vec![heard("Loft", &[2])];
    played.scan();
    played.notice(Notice::Scanned);
    assert_eq!(played.reports()[2..], ["heard Loft"]);
}

/// A scan for it could cost the host its link, and macOS asks for a WPA3 this radio may be without
#[test]
fn a_network_the_host_forgot_is_known_by_its_name_and_security() {
    let mut played = Played::on(true);
    let points = vec![heard("Attic", &[2]), heard("Loft", &[2, 8])];
    played.world.lock().points = points;
    played.world.lock().profiles.truncate(1);
    played.scan();
    played.notice(Notice::Scanned);
    played.world.lock().points.clear();
    assert_eq!(played.asked(), ["scan"]);
    assert_eq!(played.reports(), ["heard Attic Loft"]);
    let looks = |played: &mut Played, name: &str| {
        let name = Name::new(name.as_bytes()).unwrap();
        played.follower.scan(Some(&name), played.now);
        played.asked()
    };
    assert_eq!(looks(&mut played, "Loft"), NOTHING);
    assert_eq!(played.reports(), ["heard Loft"]);
    assert_eq!(
        looks(&mut played, "Attic"),
        ["scan Attic"],
        "not the host's own"
    );
    assert_eq!(looks(&mut played, "Cellar"), ["scan Cellar"]);
    let password = Key::Password(Secret::new(b"correct horse"));
    played.join("Loft", Security::Wpa3, password);
    assert_eq!(played.asked(), ["connect new"]);
    assert!(played.world.lock().given.contains(">WPA2PSK<"));
}

#[test]
fn a_radio_that_comes_back_waits_on_and_another_does_not() {
    for (radio, waits) in [(RADIO, 10), (SECOND, 1)] {
        let mut played = Played::on(true);
        played.scan();
        played.notice(Notice::Scanned);
        played.ended("Attic", LOST);
        assert_eq!(played.asked(), ["scan"]);
        assert_eq!(played.reports(), ["heard Attic Loft Shed", "down"]);
        played.world.lock().adapters.clear();
        played.notice(Notice::Went);
        let mut world = played.world.lock();
        world.adapters = vec![(radio, true)];
        world.link = Some(link("Attic", "Attic", Mode::Auto));
        drop(world);
        played.follower.notice(radio, Notice::Came, played.now);
        assert_eq!(played.reports(), ["up Attic"]);
        played.scan();
        assert_eq!(played.asked(), ["scan"]);
        for minute in 1..=waits {
            played.now += Duration::from_secs(60);
            played.scan();
            assert_eq!(played.asked().len(), usize::from(minute == waits));
        }
    }
}

#[test]
fn a_host_on_no_network_scans_each_time() {
    let mut played = Played::on(false);
    for _ in 0..3 {
        played.scan();
        assert_eq!(played.asked(), ["scan"]);
        played.notice(Notice::Scanned);
        assert_eq!(played.reports(), ["heard Attic Loft Shed"]);
    }
}

#[test]
fn a_scan_windows_refused_is_asked_for_again() {
    let mut played = Played::on(true);
    played.world.lock().fails.insert("scan", 87);
    for _ in 0..2 {
        played.scan();
        assert_eq!(played.asked(), ["scan"]);
        assert_eq!(
            played.reports(),
            ["heard Attic Loft Shed"],
            "what Windows knows"
        );
    }
    // Nothing is known: macOS goes by what it has itself.
    let mut nothing = Played::on(false);
    nothing.world.lock().points.clear();
    nothing.world.lock().fails.insert("scan", 87);
    nothing.scan();
    assert_eq!(nothing.reports(), ["scan failed"]);
}

/// A network macOS could not ask the key of is shown where the host is on it, and only there
#[test]
fn a_network_with_a_login_is_shown_while_the_host_is_on_it() {
    let mut with = world(true);
    with.points[0] = heard("Attic", &[1]);
    let mut played = Played::with(with);
    assert_eq!(played.reports(), ["up Attic"]);
    played.scan();
    played.notice(Notice::Scanned);
    assert_eq!(played.reports(), ["heard Attic Loft Shed"]);
    played.ended("Attic", LOST);
    played.scan();
    played.notice(Notice::Scanned);
    assert_eq!(played.reports(), ["down", "heard Loft Shed"]);
}

/// A scan's failure is in the log once for each code, and so is each change between some networks
/// and none.
#[test]
fn the_log_tells_why_nothing_is_heard() {
    let mut played = Played::on(false);
    crate::test_log::start();
    for code in [87, 87, 31, 87] {
        played.world.lock().fails.insert("scan", code);
        played.scan();
    }
    let codes = ["error 87", "error 31"];
    let lines = crate::test_log::lines();
    assert_eq!(lines.len(), codes.len(), "{lines:?}");
    assert!(
        lines
            .iter()
            .zip(codes)
            .all(|(line, code)| line.contains(code))
    );
    played.world.lock().fails.clear();
    let points = std::mem::take(&mut played.world.lock().points);
    let mut heard = |points: Vec<Point>| {
        played.world.lock().points = points;
        played.scan();
        played.notice(Notice::Scanned);
    };
    heard(points.clone());
    assert_eq!(
        crate::test_log::lines().len(),
        2,
        "networks are what a scan hears"
    );
    heard(Vec::new());
    heard(Vec::new());
    heard(points);
    let lines = crate::test_log::lines();
    let [.., gone, back] = &lines[..] else {
        panic!("{lines:?}");
    };
    assert_eq!(lines.len(), 4, "{lines:?}");
    assert!(gone.contains("no network near") && back.contains("a network near"));
}

/// A radio whose scans go on failing, as one whose driver has failed, is named in the log once, and
/// once more when it is well again. The guest's scans go on as before, and work at once then.
#[test]
fn a_radio_that_hears_nothing_for_minutes() {
    let mut played = Played::on(false);
    played.world.lock().points.clear();
    crate::test_log::start();
    let told = || {
        let mut lines = crate::test_log::lines();
        lines.retain(|line| line.contains("this computer's Wi-Fi"));
        lines
    };
    // One that fails alone is nothing to tell the user.
    played.notice(Notice::ScanFailed(0xc000_0001));
    played.later(600);
    played.notice(Notice::Scanned);
    for minute in 0..5 {
        assert_eq!(told().len(), usize::from(minute > 2), "{minute}");
        played.reports();
        played.scan();
        played.notice(Notice::ScanFailed(0xc000_0001));
        assert_eq!(played.reports(), ["scan failed"]);
        played.later(60);
    }
    let lines = told();
    assert!(lines[0].ends_with("every scan of Windows has failed, reason 0xc0000001"));
    for _ in 0..2 {
        played.scan();
        played.notice(Notice::Scanned);
        assert_eq!(told().len(), 2);
    }
    assert!(told()[1].ends_with("this computer's Wi-Fi looks for networks again"));
    assert_ne!(played.reports(), ["scan failed", "scan failed"]);
}

/// What the log was told of whether Windows lets this process see networks.
fn told() -> Vec<&'static str> {
    let lines = crate::test_log::lines();
    let told = lines.iter().filter_map(|line| {
        let no = line.contains("Windows doesn't let this process see Wi-Fi networks");
        let yes = line.contains("Windows lets this process see Wi-Fi networks now");
        no.then_some("no").or(yes.then_some("yes"))
    });
    told.collect()
}

#[test]
fn no_location() {
    let mut with = world(true);
    for call in ["scan", "points", "link"] {
        with.fails.insert(call, DENIED);
    }
    crate::test_log::start();
    let mut played = Played::with(with);
    assert_eq!(played.reports(), NOTHING, "a connection that is not known");
    played.scan();
    played.scan();
    assert_eq!(played.reports(), ["scan failed", "scan failed"]);
    let lines = crate::test_log::lines();
    let [line] = &lines[..] else {
        panic!("{lines:?}");
    };
    assert!(line.contains("Windows doesn't let this process see Wi-Fi networks"));
    // Its connection is asked for again, and a scan each time the guest does.
    played.later(5);
    assert_eq!(played.reports(), NOTHING);
    played.asked();
    played.world.lock().fails.clear();
    played.later(5);
    assert_eq!(played.reports(), ["up Attic"]);
    played.scan();
    assert_eq!(played.asked(), ["scan"]);
    assert_eq!(told(), ["no"], "nothing heard yet");
    played.notice(Notice::Scanned);
    assert_eq!(played.reports(), ["heard Attic Loft Shed"]);
    // The log is told of each change once.
    played.scan();
    assert_eq!(told(), ["no", "yes"]);
    played.world.lock().fails.insert("points", DENIED);
    played.scan();
    played.scan();
    assert_eq!(told(), ["no", "yes", "no"]);

    // A radio that is on no network has nothing to be asked for again.
    let mut with = world(false);
    with.fails.insert("link", DENIED);
    assert!(Played::with(with).follower.next().is_none());
}

#[test]
fn a_join_by_the_users_own_profile() {
    let mut played = Played::on(false);
    played.join_with_key("Loft");
    assert_eq!(played.asked(), ["connect Loft"]);
    played.started("Loft", "Loft", Mode::Saved);
    assert_eq!(played.reports(), NOTHING);
    played.connected("Loft", "Loft", Mode::Saved);
    assert_eq!(played.reports(), ["up Loft"]);
    assert_eq!(played.asked(), NOTHING, "nothing is saved again");
    // Of the network the host is on already: answered at once.
    played.join_with_key("Loft");
    assert_eq!(played.reports(), ["up Loft"]);
    assert_eq!(played.asked(), NOTHING);
}

#[test]
fn a_join_by_a_new_profile() {
    let mut played = Played::on(false);
    played.join("Shed", Security::Open, Key::None);
    assert_eq!(played.asked(), ["connect new"]);
    let given = played.world.lock().given.clone();
    assert!(given.contains("<authentication>open<") && given.contains("<hex>53686564<"));
    assert!(given.contains("<connectionMode>auto<") && !given.contains("sharedKey"));
    played.started("Shed", "Shed", Mode::Given);
    played.connected("Shed", "Shed", Mode::Given);
    assert_eq!(played.reports(), ["up Shed"]);
    assert_eq!(played.asked(), ["keep Shed"]);

    // It is saved by a name that is free, and the host goes back to it by that.
    let mut with = world(false);
    with.profiles.push(profile("shed", "Else", "WPA2PSK"));
    let mut played = Played::with(with);
    played.join("Shed", Security::Open, Key::None);
    played.started("Shed", "Shed 2", Mode::Given);
    played.connected("Shed", "Shed 2", Mode::Given);
    assert_eq!(played.asked(), ["connect new", "keep Shed 2"]);
    played.join_with_key("Loft");
    played.started("Loft", "Loft", Mode::Saved);
    played.ended("Shed", 0);
    played.failed("Loft", "Loft", Mode::Saved, NO_ANSWER);
    assert_eq!(played.asked(), ["connect Loft", "connect Shed 2"]);
    let told = ["up Shed", "down", "join failed: timeout"];
    assert_eq!(played.reports(), told);
}

/// A guest that does WPA3 asks for it where the network has WPA2 too, which this radio may be
/// without
#[test]
fn a_password_opens_a_network_of_both_by_wpa2() {
    let tried = |points: Vec<Point>, saved: &[&str]| {
        let mut with = world(false);
        with.points = points;
        let own = saved.iter().map(|login| profile("Loft", "Loft", login));
        with.profiles = own.collect();
        let mut played = Played::with(with);
        let password = Key::Password(Secret::new(b"correct horse"));
        played.join("Loft", Security::Wpa3, password);
        let given = played.world.lock().given.clone();
        let mut logins = ["WPA2PSK", "WPA3SAE"].into_iter();
        let login = logins.find(|login| given.contains(&format!(">{login}<")));
        (played.asked().join(", "), login.unwrap_or_default())
    };
    let joined = |ways: &[u8], saved: &[&str]| tried(vec![heard("Loft", ways)], saved);
    let new = |login| ("connect new".to_owned(), login);
    let own = || ("connect Loft".to_owned(), "");
    assert_eq!(joined(&[2, 8], &[]), new("WPA2PSK"));
    assert_eq!(joined(&[8], &[]), new("WPA3SAE"));
    // The user's own profile for it fits either way.
    assert_eq!(joined(&[2, 8], &["WPA2PSK"]), own());
    assert_eq!(joined(&[2, 8], &["WPA3SAE"]), own());
    assert_eq!(joined(&[8], &["WPA2PSK"]), new("WPA3SAE"));
    // A radio that hears it on 6 GHz too does WPA3.
    let mut six = heard("Loft", &[8]);
    six.khz = 5_955_000;
    let both = || vec![heard("Loft", &[2, 8]), six.clone()];
    assert_eq!(tried(both(), &[]), new("WPA3SAE"));
    assert_eq!(tried(both(), &["WPA2PSK"]), own());
}

/// An open network that has the name of the user's own is not one the host joins by itself
#[test]
fn a_network_named_as_the_users_own() {
    let mut with = world(false);
    with.points = vec![heard("Loft", &[])];
    let mut played = Played::with(with);
    played.join("Loft", Security::Open, Key::None);
    assert_eq!(
        played.asked(),
        ["connect new"],
        "not by the profile with a key"
    );
    let given = played.world.lock().given.clone();
    assert!(given.contains("<connectionMode>manual<"));
    // And one whose kind of security is not what macOS saw is not joined at all.
    played.join_with_key("Loft");
    assert_eq!(
        played.asked()[0],
        "connect Loft",
        "by the user's own profile"
    );
    played.world.lock().profiles.clear();
    played.join_with_key("Loft");
    assert_eq!(played.reports(), ["join failed: security"]);
}

#[test]
fn a_wrong_key() {
    let mut played = Played::on(false);
    played.world.lock().profiles.clear();
    played.join_with_key("Loft");
    assert_eq!(played.asked(), ["connect new"]);
    played.started("Loft", "Loft", Mode::Given);
    let tried = attempt("Loft", "Loft", Mode::Given, KEY_REFUSED);
    played.notice(Notice::TryFailed(tried));
    assert_eq!(played.reports(), NOTHING, "Windows may try again");
    // The end alone may not say why.
    played.failed("Loft", "Loft", Mode::Given, 0x3_8002);
    assert_eq!(played.reports(), ["join failed: key"]);
    assert_eq!(played.asked(), NOTHING);

    // The user's own profile has an old key: the guest's is tried.
    let mut played = Played::on(false);
    played.join_with_key("Loft");
    played.started("Loft", "Loft", Mode::Saved);
    played.failed("Loft", "Loft", Mode::Saved, KEY_REFUSED);
    assert_eq!(played.asked(), ["connect Loft", "connect new"]);
    assert_eq!(played.reports(), NOTHING);
    // What is told late of the first is not of the second.
    played.failed("Loft", "Loft", Mode::Saved, KEY_REFUSED);
    played.started("Loft", "Loft 2", Mode::Given);
    played.connected("Loft", "Loft 2", Mode::Given);
    assert_eq!(played.reports(), ["up Loft"]);
    assert_eq!(played.asked(), ["keep Loft 2"]);
}

/// A network of WPA2 and WPA3 that a new profile for WPA2 does not open is tried by one for WPA3, in
/// the same join; and a wrong password is told as one, whatever the second try came to
#[test]
fn a_network_of_both_is_tried_by_wpa3_too() {
    const CANCELLED: u32 = 0x3_8001;
    const NOT_THERE: u32 = 0x2_8002;
    const INCOMPATIBLE: u32 = 0x2_0001;
    let password = || Key::Password(Secret::new(b"correct horse"));
    let login = |played: &Played| {
        let given = played.world.lock().given.clone();
        assert!(!given.contains("transitionMode"));
        assert!(given.contains(">WPA2PSK<") != given.contains(">WPA3SAE<"));
        given.contains(">WPA3SAE<")
    };
    let joins = |connected, ways: &[u8]| {
        let mut with = world(connected);
        with.points = vec![heard("Loft", ways), heard("Attic", &[2])];
        with.profiles.retain(|(name, _)| name != "Loft");
        let mut played = Played::with(with);
        played.reports();
        // As the guest asks for it, which does WPA3 where the network has it.
        let asks = if ways.contains(&8) {
            Security::Wpa3
        } else {
            Security::Wpa2
        };
        played.join("Loft", asks, password());
        played.started("Loft", "Loft", Mode::Given);
        played
    };
    let by_wpa2 = |reason| {
        let mut played = joins(false, &[2, 8]);
        assert!(!login(&played), "by WPA2 first, which every radio has");
        played.failed("Loft", "Loft", Mode::Given, reason);
        assert_eq!(played.asked(), ["connect new", "connect new"]);
        assert_eq!(played.reports(), NOTHING);
        assert!(login(&played), "and by WPA3 alone");
        played
    };

    // It opens the network, and is saved then and not before.
    let mut played = by_wpa2(KEY_REFUSED);
    played.started("Loft", "Loft", Mode::Given);
    played.connected("Loft", "Loft", Mode::Given);
    assert_eq!(played.reports(), ["up Loft"]);
    assert_eq!(played.asked(), ["keep Loft"]);

    // It fails too: there is no third try, and the guest hears of a key where either named one.
    for (first, second, told) in [
        (KEY_REFUSED, KEY_REFUSED, "key"),
        (KEY_REFUSED, INCOMPATIBLE, "key"),
        (KEY_REFUSED, NO_ANSWER, "key"),
        (KEY_REFUSED, NOT_THERE, "key"),
        (KEY_REFUSED, CANCELLED, "key"),
        (INCOMPATIBLE, KEY_REFUSED, "key"),
        (INCOMPATIBLE, NO_ANSWER, "security"),
    ] {
        let mut played = by_wpa2(first);
        played.started("Loft", "Loft", Mode::Given);
        played.failed("Loft", "Loft", Mode::Given, second);
        assert_eq!(played.reports(), [format!("join failed: {told}")]);
        assert_eq!(played.asked(), NOTHING);
        assert!(played.follower.next().is_none());
    }
    // The two have the time of one join.
    let mut played = joins(false, &[2, 8]);
    played.later(5);
    played.failed("Loft", "Loft", Mode::Given, KEY_REFUSED);
    played.started("Loft", "Loft", Mode::Given);
    played.later(3);
    assert_eq!(played.reports(), NOTHING, "Windows may say why, for 1.2 s");
    played.later(2);
    assert_eq!(played.reports(), ["join failed: key"]);
    let asked = ["connect new", "connect new", "disconnect"];
    assert_eq!(played.asked(), asked);
    // It came about as its end was on the way: the password is right.
    let mut played = by_wpa2(KEY_REFUSED);
    played.started("Loft", "Loft", Mode::Given);
    played.later(8);
    played.connected("Loft", "Loft", Mode::Given);
    assert_eq!(played.reports(), ["join failed: timeout"]);

    // A radio without WPA3, for which Windows refuses the second profile; and the network has none
    // by then.
    for refused in [true, false] {
        let mut played = joins(true, &[2, 8]);
        played.ended("Attic", 0);
        let mut world = played.world.lock();
        if refused {
            world.fails.insert("connect new", BAD_PROFILE);
        } else {
            world.points = vec![heard("Loft", &[])];
        }
        drop(world);
        played.failed("Loft", "Loft", Mode::Given, KEY_REFUSED);
        assert_eq!(played.reports(), ["down", "join failed: key"]);
        let asked = played.asked();
        assert_eq!(asked.last().unwrap(), "connect Attic", "the way back");
        assert_eq!(asked.len(), if refused { 3 } else { 2 });
    }

    // There is no second try where the network has one of the two, or was not there.
    for (ways, reason, told) in [
        (&[2][..], KEY_REFUSED, "key"),
        (&[8], KEY_REFUSED, "key"),
        (&[2, 8], NOT_THERE, "not found"),
    ] {
        let mut played = joins(false, ways);
        assert_eq!(login(&played), ways == [8], "WPA3 alone is never made WPA2");
        let tried = attempt("Loft", "Loft", Mode::Given, KEY_REFUSED);
        played.notice(Notice::TryFailed(tried));
        played.failed("Loft", "Loft", Mode::Given, reason);
        assert_eq!(played.asked(), ["connect new"]);
        assert_eq!(played.reports(), [format!("join failed: {told}")]);
    }
}

/// What Windows saves for a network of WPA2 and WPA3 is the user's profile for it where the guest
/// has a key made of the password too, which WPA3 has no use for
#[test]
fn the_users_profile_for_wpa2_and_wpa3() {
    let mut with = world(false);
    let (name, xml) = profile("Loft", "Loft", "WPA3SAE");
    let mode = "</encryption><transitionMode xmlns=\"http://www.microsoft.com/networking/WLAN/\
                profile/v4\">true</transitionMode>";
    let both = xml.replace("</encryption>", mode);
    for (xml, asked) in [(both, "connect Loft"), (xml, "connect new")] {
        with.profiles = vec![(name.clone(), xml)];
        let mut played = Played::with(std::mem::replace(&mut with, world(false)));
        played.join_with_key("Loft");
        assert_eq!(played.asked(), [asked]);
    }
}

#[test]
fn why_a_join_fails() {
    for (reason, told) in [
        (0x3_8006, "key"),
        (0x3_8007, "key"),
        (0x2_800d, "key"),
        (0x4_8005, "key"),
        (0x2_8002, "not found"),
        (0x3_8014, "not found"),
        (NO_ANSWER, "timeout"),
        (0x3_0002, "security"),
        (0x2_0001, "security"),
        (0x1_0001, "other"),
    ] {
        let mut played = Played::on(false);
        played.join("Shed", Security::Open, Key::None);
        // Of an earlier try of the same network, before Windows takes this one up.
        played.failed("Shed", "Shed", Mode::Given, 0x1_0001);
        assert_eq!(played.reports(), NOTHING);
        played.started("Shed", "Shed", Mode::Given);
        played.failed("Shed", "Shed", Mode::Given, reason);
        assert_eq!(played.reports(), [format!("join failed: {told}")]);
    }
    for (code, told) in [(BAD_PROFILE, "security"), (87, "other")] {
        let mut played = Played::on(false);
        played.world.lock().fails.insert("connect new", code);
        played.join("Shed", Security::Open, Key::None);
        assert_eq!(played.reports(), [format!("join failed: {told}")]);
        assert!(played.follower.next().is_none());
    }
    // Windows says nothing at all.
    let mut played = Played::on(false);
    played.join("Shed", Security::Open, Key::None);
    played.later(7);
    assert_eq!(played.reports(), NOTHING);
    played.later(1);
    assert_eq!(played.reports(), ["join failed: timeout"]);
    assert_eq!(played.asked(), ["connect new", "disconnect"]);
}

/// What a Windows 11 PC did with a join of a network that has WPA2 and WPA3, whose driver failed in
/// the second try: its log has the times
#[test]
fn a_driver_that_fails_in_a_join() {
    const CANCELLED: u32 = 0x3_8001;
    const NOT_THERE: u32 = 0x2_800b;
    let mut with = world(false);
    with.profiles.clear();
    with.points = vec![heard("Loft", &[2, 8]), heard("Shed", &[])];
    let mut played = Played::with(with);
    let join = |played: &mut Played| {
        let password = Key::Password(Secret::new(b"correct horse"));
        played.join("Loft", Security::Wpa2Wpa3, password);
    };
    let named = |played: &mut Played| {
        let name = Name::new(b"Loft").unwrap();
        played.follower.scan(Some(&name), played.now);
        played.settle();
    };
    played.scan();
    played.notice(Notice::Scanned);
    assert_eq!(played.reports(), ["heard Loft Shed"]);

    join(&mut played);
    played.started("Loft", "Loft", Mode::Given);
    assert_eq!(played.asked(), ["scan", "connect new"]);
    played.later(3);
    let tried = attempt("Loft", "Loft", Mode::Given, 0);
    played.notice(Notice::TryFailed(tried));
    // From here on Windows takes nothing more, and the driver hears nothing.
    played.world.lock().busy = true;
    played.world.lock().points.clear();
    played.later(4);
    assert_eq!(played.reports(), NOTHING);
    played.later(1);
    assert_eq!(played.reports(), NOTHING, "Windows may say why, for 1.2 s");
    played.later(2);
    assert_eq!(played.reports(), ["join failed: timeout"]);

    // macOS looks and asks once more: each has its answer, and nothing waits for Windows.
    named(&mut played);
    assert_eq!(played.reports(), ["heard Loft Shed"], "at once");
    join(&mut played);
    played.later(8);
    assert_eq!(played.reports(), ["join failed: timeout"]);
    join(&mut played);
    played.later(4);
    played.give_up_join();
    assert_eq!(played.asked(), NOTHING);

    // 33 s after its start the first is over: of all that was asked meanwhile the end alone is left.
    played.later(11);
    played.failed("Loft", "Loft", Mode::Given, CANCELLED);
    played.is_free();
    assert_eq!(played.asked(), ["disconnect"]);
    assert_eq!(played.reports(), NOTHING);

    // Each scan fails, for a minute.
    for _ in 0..4 {
        played.later(20);
        named(&mut played);
        assert_eq!(played.asked(), ["scan Loft"]);
        played.notice(Notice::ScanFailed(1));
        assert_eq!(
            played.reports(),
            ["scan failed"],
            "it was heard too long ago"
        );
    }
    join(&mut played);
    played.started("Loft", "Loft", Mode::Given);
    played.failed("Loft", "Loft", Mode::Given, NOT_THERE);
    assert_eq!(played.reports(), ["join failed: not found"]);
    assert_eq!(played.asked(), ["connect new"]);

    // The driver is back, with the radio or without a word of it.
    for goes in [true, false] {
        let mut world = played.world.lock();
        world.points = vec![heard("Loft", &[2, 8])];
        let adapters = if goes { vec![] } else { world.adapters.clone() };
        let there = std::mem::replace(&mut world.adapters, adapters);
        drop(world);
        if goes {
            played.notice(Notice::Went);
            played.scan();
            assert_eq!(played.reports(), ["scan failed"]);
            played.world.lock().adapters = there;
            played.follower.notice(RADIO, Notice::Came, played.now);
        }
        played.scan();
        played.notice(Notice::Scanned);
        assert_eq!(played.reports(), ["heard Loft"]);
        join(&mut played);
        played.started("Loft", "Loft", Mode::Given);
        played.connected("Loft", "Loft", Mode::Given);
        assert_eq!(played.reports(), ["up Loft"]);
        assert_eq!(played.asked(), ["scan", "connect new", "keep Loft"]);
        played.world.lock().profiles.clear();
        played.leave();
        played.ended("Loft", 0);
        assert_eq!(played.reports(), ["down"]);
        assert_eq!(played.asked(), ["disconnect"]);
    }
}

/// Windows says of a join that is over what it says of a connection its user makes
#[test]
fn what_windows_says_of_a_join_that_is_over() {
    // Given up before it began: the next is not taken for the host's own.
    let mut played = Played::on(false);
    played.join("Shed", Security::Open, Key::None);
    played.join_with_key("Loft");
    played.started("Shed", "Shed", Mode::Given);
    played.failed("Shed", "Shed", Mode::Given, 0x3_8001);
    assert_eq!(played.reports(), NOTHING);
    played.started("Loft", "Loft", Mode::Saved);
    played.connected("Loft", "Loft", Mode::Saved);
    assert_eq!(played.reports(), ["up Loft"]);

    // And after it no join is refused for a choice nobody made.
    let mut played = Played::on(false);
    played.join("Shed", Security::Open, Key::None);
    played.give_up_join();
    played.started("Shed", "Shed", Mode::Given);
    played.join_with_key("Loft");
    assert_eq!(played.reports(), NOTHING);
    assert_eq!(
        played.asked(),
        ["connect new", "disconnect", "connect Loft"]
    );

    // It comes about after all, while its end is on the way or later: the host does not stay there.
    for more in [0, 2] {
        let mut played = Played::on(false);
        played.join("Shed", Security::Open, Key::None);
        played.started("Shed", "Shed", Mode::Given);
        played.later(8);
        played.later(more);
        played.connected("Shed", "Shed", Mode::Given);
        played.ended("Shed", 0);
        assert_eq!(played.reports(), ["join failed: timeout"]);
        assert_eq!(played.asked(), ["connect new", "disconnect", "disconnect"]);
        // One the host's user makes later is theirs.
        played.started("Shed", "Shed", Mode::Saved);
        played.connected("Shed", "Shed", Mode::Saved);
        assert_eq!(played.reports(), ["up Shed"]);
    }
}

/// A real Windows and its driver were still at a join with a wrong password after 8 s, and named
/// the reason 0.6 s after the try was ended
#[test]
fn a_key_that_is_refused_as_the_time_is_over() {
    const CANCELLED: u32 = 0x3_8001;
    let refused = |played: &mut Played, mode| {
        played.started("Loft", "Loft", mode);
        played.later(8);
        assert_eq!(played.reports(), NOTHING);
        let tried = attempt("Loft", "Loft", mode, KEY_REFUSED);
        played.notice(Notice::TryFailed(tried));
        played.failed("Loft", "Loft", mode, CANCELLED);
    };
    let mut with = world(false);
    with.profiles.clear();
    let mut played = Played::with(with);
    for _ in 0..2 {
        played.join_with_key("Loft");
        refused(&mut played, Mode::Given);
        assert_eq!(played.reports(), ["join failed: key"]);
        assert_eq!(played.asked(), ["connect new", "disconnect"]);
        assert!(played.follower.next().is_none(), "nothing is waited for");
    }

    // The key was that of the user's profile: the guest is not told that its own is wrong, and has
    // it tried when it asks again, as macOS does by itself.
    let mut played = Played::on(false);
    played.join_with_key("Loft");
    refused(&mut played, Mode::Saved);
    assert_eq!(played.reports(), ["join failed: timeout"]);
    assert_eq!(played.asked(), ["connect Loft", "disconnect"]);
    played.join_with_key("Loft");
    played.started("Loft", "Loft", Mode::Given);
    played.connected("Loft", "Loft", Mode::Given);
    assert_eq!(played.asked()[0], "connect new");
    assert_eq!(played.reports(), ["up Loft"]);
}

#[test]
fn a_join_that_fails_has_the_earlier_connection_made_again() {
    let mut played = Played::on(true);
    played.join_with_key("Loft");
    played.ended("Attic", 0);
    assert_eq!(played.reports(), ["down"], "the guest's own doing");
    played.started("Loft", "Loft", Mode::Saved);
    played.later(8);
    assert_eq!(played.reports(), NOTHING);
    assert_eq!(played.asked(), ["connect Loft", "connect Attic"]);
    // The join's own end, then the way back.
    played.failed("Loft", "Loft", Mode::Saved, 0x3_8001);
    assert_eq!(played.reports(), ["join failed: timeout"]);
    played.started("Attic", "Attic", Mode::Saved);
    played.connected("Attic", "Attic", Mode::Saved);
    assert_eq!(played.reports(), ["up Attic"]);

    // Given up before Windows has ended anything; its end is still the guest's doing.
    played.join_with_key("Loft");
    played.give_up_join();
    played.ended("Attic", 0);
    played.started("Attic", "Attic", Mode::Saved);
    played.connected("Attic", "Attic", Mode::Saved);
    assert_eq!(played.asked(), ["connect Loft", "connect Attic"]);
    assert_eq!(played.reports(), ["down", "up Attic"]);

    // A second join while the host is on its way back goes back to the same.
    played.join_with_key("Loft");
    played.ended("Attic", 0);
    played.started("Loft", "Loft", Mode::Saved);
    played.failed("Loft", "Loft", Mode::Saved, NO_ANSWER);
    played.join("Shed", Security::Open, Key::None);
    played.started("Shed", "Shed", Mode::Given);
    played.failed("Shed", "Shed", Mode::Given, NO_ANSWER);
    let asked = [
        "connect Loft",
        "connect Attic",
        "connect new",
        "connect Attic",
    ];
    assert_eq!(played.asked(), asked);
}

/// A join that is refused before Windows is asked leaves the connection, and what it was refused
/// for is not gone back to later
#[test]
fn a_join_of_a_network_that_is_not_heard_costs_no_connection() {
    let mut played = Played::on(true);
    played.join("Cellar", Security::Open, Key::None);
    assert_eq!(played.reports(), ["join failed: not found"]);
    assert_eq!(played.asked(), NOTHING);
    played.ended("Attic", 0);
    assert_eq!(played.reports(), ["down", "left"]);
    played.join("Shed", Security::Open, Key::None);
    played.started("Shed", "Shed", Mode::Given);
    played.failed("Shed", "Shed", Mode::Given, NO_ANSWER);
    assert_eq!(played.asked(), ["connect new"], "not to what the user left");

    // While the host is on none it is tried: the network may hide its name.
    played.join("Cellar", Security::Open, Key::None);
    assert_eq!(played.asked(), ["connect new"]);
    let given = played.world.lock().given.clone();
    assert!(given.contains("<nonBroadcast>true<"));
    // One that takes its place and is refused ends it.
    played.world.lock().fails.insert("connect new", 87);
    played.join("Shed", Security::Open, Key::None);
    assert_eq!(played.asked(), ["connect new", "disconnect"]);
}

#[test]
fn a_leave() {
    let mut played = Played::on(true);
    played.leave();
    assert_eq!(played.asked(), ["disconnect"]);
    assert_eq!(played.reports(), NOTHING);
    played.ended("Attic", 0);
    assert_eq!(played.reports(), ["down"], "and it is not the user's");
    played.leave();
    assert_eq!(played.asked(), NOTHING, "there is nothing to leave");

    // A join is over with it, and the host does not go back.
    let mut played = Played::on(true);
    played.join_with_key("Loft");
    played.leave();
    played.ended("Attic", 0);
    played.failed("Loft", "Loft", Mode::Saved, 0x3_8001);
    assert_eq!(played.asked(), ["connect Loft", "disconnect"]);
    assert_eq!(played.reports(), ["down"]);

    // Where Windows refuses it, the connection is told of again.
    let mut played = Played::on(true);
    played.world.lock().fails.insert("disconnect", DENIED);
    played.leave();
    assert_eq!(played.reports(), ["up Attic"]);
    played.ended("Attic", 0);
    assert_eq!(played.reports(), ["down", "left"]);
}

#[test]
fn what_the_hosts_user_does() {
    // They disconnect.
    let mut played = Played::on(true);
    played.ended("Attic", 0);
    assert_eq!(played.reports(), ["down", "left"]);
    // They choose a network; a join of the guest's is refused until that is over.
    played.started("Loft", "Loft", Mode::Saved);
    played.join("Shed", Security::Open, Key::None);
    assert_eq!(played.reports(), ["join failed: other"]);
    assert_eq!(played.asked(), NOTHING);
    played.connected("Loft", "Loft", Mode::Saved);
    assert_eq!(played.reports(), ["up Loft"]);

    // They choose another, and Windows tells of no end between.
    played.started("Attic", "Attic", Mode::Saved);
    played.connected("Attic", "Attic", Mode::Saved);
    assert_eq!(played.reports(), ["down", "up Attic", "left"]);
    // Windows itself takes a better one.
    played.started("Loft", "Loft", Mode::Auto);
    played.connected("Loft", "Loft", Mode::Auto);
    assert_eq!(played.reports(), ["down", "up Loft"]);

    // They choose another while a join of the guest's runs: theirs counts.
    played.join_with_key("Attic");
    played.ended("Loft", 0);
    played.started("Attic", "Attic", Mode::Saved);
    played.started("Shed", "Shed", Mode::Auto);
    assert_eq!(played.reports(), ["down"]);
    played.started("Shed", "Shed", Mode::Other);
    assert_eq!(played.reports(), ["join failed: other"]);
    played.connected("Shed", "Shed", Mode::Other);
    assert_eq!(played.reports(), ["up Shed", "left"]);
    assert_eq!(played.asked(), ["connect Attic"], "and nothing goes back");

    // A choice of theirs that Windows says nothing more of does not hold the guest for good.
    played.started("Loft", "Loft", Mode::Saved);
    played.ended("Shed", 0);
    played.later(30);
    played.reports();
    played.join_with_key("Loft");
    assert_eq!(played.asked(), ["connect Loft"]);
}

#[test]
fn a_network_that_is_lost() {
    let mut played = Played::on(true);
    played.ended("Attic", LOST);
    assert_eq!(played.reports(), ["down"]);
    played.started("Attic", "Attic", Mode::Auto);
    played.connected("Attic", "Attic", Mode::Auto);
    assert_eq!(played.reports(), ["up Attic"]);
    // The end of a connection the station was not told of is nothing to it.
    let other = attempt("Loft", "Loft", Mode::Saved, 0);
    played.notice(Notice::Disconnected(other));
    assert_eq!(played.reports(), NOTHING);
    // An end Windows did not tell of is found by the clock.
    played.is_on(None);
    played.later(5);
    assert_eq!(played.reports(), ["down"]);
    assert!(played.follower.next().is_none());
}

#[test]
fn how_a_connection_does() {
    let mut played = Played::on(true);
    played.later(4);
    assert_eq!(played.reports(), NOTHING);
    played.later(1);
    assert_eq!(played.reports(), ["quality -60 dBm 866700 kbit/s"]);
    // A radio that does not say its signal: the guest hears of the link all the same.
    played.world.lock().fails.insert("signal", 50);
    played.later(5);
    assert_eq!(played.reports(), ["quality -60 dBm 866700 kbit/s"]);
    // Of its access point Windows has no beacon: the connection itself says what there is.
    let mut with = world(true);
    with.points.clear();
    let played = Played::with(with);
    assert_eq!(played.reports(), ["up Attic"]);
    assert_eq!(played.asked(), ["channel"]);
}

/// Windows says no noise: macOS is told a usual one, or one 3 dB under a weaker signal
#[test]
fn macos_is_told_a_noise_under_every_signal() {
    for listed in [true, false] {
        let mut with = world(true);
        with.points[0].signal = -42;
        with.points[1].signal = -110;
        with.points[2].signal = -70;
        if !listed {
            with.points.remove(0);
        }
        let (station, reports) = reported();
        let mut played = Played::telling(with, Some(reports));
        let signal = if listed { -42 } else { -60 };
        assert_eq!(noises(&station), [(signal, -95); 2], "the link");
        station.request(&scan(1, ""));
        played.scan();
        played.notice(Notice::Scanned);
        let heard = [(-42, -95), (-110, -113), (-70, -95)];
        assert_eq!(noises(&station), heard[usize::from(!listed)..]);
        played.later(5);
        assert_eq!(noises(&station), [(-60, -95)], "how the link does");
    }
}

/// The host's access point on 6 GHz, in Windows' list and missing from it
#[test]
fn a_host_on_6_ghz() {
    for listed in [true, false] {
        let mut with = world(true);
        with.points[0].khz = 6_135_000;
        with.number = 37;
        if !listed {
            with.points.remove(0);
        }
        let played = Played::with(with);
        assert_eq!(played.reports(), ["up Attic on 6 GHz"], "listed: {listed}");
    }
}

#[test]
fn the_service_stops() {
    let mut played = Played::on(true);
    played.scan();
    played.join_with_key("Loft");
    played.world.lock().fails.insert("all", GONE);
    played.later(5);
    let told = ["scan failed", "join failed: other", "down"];
    assert_eq!(played.reports(), told);
    played.scan();
    played.join_with_key("Loft");
    assert_eq!(played.reports(), ["scan failed", "join failed: other"]);
    played.later(5);
    played.later(5);
    assert_eq!(played.reports(), NOTHING);
    played.world.lock().fails.clear();
    played.later(5);
    assert_eq!(played.reports(), ["up Attic"]);

    // As a new connection is read: the join has its one answer.
    for call in ["link", "points", "keep"] {
        let mut played = Played::on(false);
        played.join("Shed", Security::Open, Key::None);
        played.started("Shed", "Shed", Mode::Given);
        played.world.lock().fails.insert(call, GONE);
        played.connected("Shed", "Shed", Mode::Given);
        let told: &[&str] = match call {
            "keep" => &["up Shed", "down"],
            _ => &["join failed: other"],
        };
        assert_eq!(played.reports(), told, "{call}");
        assert!(played.follower.next().is_some(), "it is looked for again");
    }
}

#[test]
fn radios_come_and_go() {
    let mut played = Played::on(true);
    played.follower.notice(SECOND, Notice::Came, played.now);
    played.world.lock().adapters = vec![(SECOND, false)];
    played.is_on(None);
    played.notice(Notice::Went);
    assert_eq!(played.reports(), ["down"]);
    played.scan();
    assert_eq!(played.asked(), ["scan"], "by the one that is left");
    // A notice of the one that is gone is nothing.
    played.notice(Notice::Scanned);
    assert_eq!(played.reports(), NOTHING);
    played.follower.notice(SECOND, Notice::Scanned, played.now);
    assert_eq!(played.reports().len(), 1);

    played.world.lock().adapters.clear();
    played.follower.notice(SECOND, Notice::Went, played.now);
    played.scan();
    assert_eq!(played.reports(), ["scan failed"]);
    played.world.lock().adapters = vec![(RADIO, false)];
    played.notice(Notice::Came);
    played.scan();
    played.notice(Notice::Scanned);
    assert_eq!(played.reports(), ["heard Attic Loft Shed"]);

    // Another radio is connected while this one is idle.
    let mut world = played.world.lock();
    world.adapters = vec![(RADIO, false), (SECOND, true)];
    world.link = Some(link("Loft", "Loft", Mode::Auto));
    drop(world);
    let on = attempt("Loft", "Loft", Mode::Auto, 0);
    played
        .follower
        .notice(SECOND, Notice::Completed(on), played.now);
    assert_eq!(played.reports(), ["up Loft"]);
}

#[test]
fn of_what_waits_the_newest_is_done() {
    let mut played = Played::on(true);
    let mut waiting = Waiting {
        look: Some(Look::For(None)),
        ..Waiting::default()
    };
    waiting.leave();
    waiting.carry_out(&mut played.follower, played.now);
    assert_eq!(played.asked(), ["scan", "disconnect"]);
}

/// Opens a service of the tests' own on the radio's thread, and gives its notices.
fn opens(
    world: Arc<Mutex<World>>,
    told: mpsc::Sender<Tell>,
) -> impl Fn(&Tell) -> Result<Box<dyn Calls>, Code> + Send + 'static {
    move |tell| {
        let _ = told.send(tell.clone());
        let all = world.lock().fails.get("all").copied();
        let service: Box<dyn Calls> = Box::new(Service(world.clone()));
        all.map_or(Ok(service), Err)
    }
}

const WAIT: Duration = Duration::from_secs(60);

/// The station on this radio: where the host's user has ended the connection no join of the guest
/// reaches Windows, nor for a while after they have chosen another network; where it was lost one
/// does
#[test]
fn a_station_on_the_radio() {
    for (reason, by_user) in [(0, true), (LOST, false)] {
        let world = Arc::new(Mutex::new(world(true)));
        let (told, tells) = mpsc::channel();
        let (reports, hears) = mpsc::channel();
        let opened = opens(world.clone(), told);
        let make = |to: Reports| {
            let to: Reports = Arc::new(move |report| {
                let shown = show(&report);
                to(report);
                let _ = reports.send(shown);
            });
            on(to, Files::default(), opened)
        };
        let station = Station::new(|| {}, make).unwrap();
        let hear = || hears.recv_timeout(WAIT).unwrap();
        assert_eq!(hear(), "up Attic");
        let tell = tells.recv_timeout(WAIT).unwrap();
        station.request(&power(true));
        world.lock().link = None;
        let ended = attempt("Attic", "Attic", Mode::Saved, reason);
        tell(RADIO, Notice::Disconnected(ended));
        assert_eq!(hear(), "down");
        if by_user {
            assert_eq!(hear(), "left");
            station.request(&open(7, "Shed"));
            world.lock().link = Some(link("Loft", "Loft", Mode::Saved));
            let on = attempt("Loft", "Loft", Mode::Saved, 0);
            tell(RADIO, Notice::Completed(on));
            assert_eq!(hear(), "up Loft");
        }
        station.request(&open(8, "Shed"));
        // The radio does what waits before it ends, and then drops where it reports to. Nothing
        // is told of the join, which is given up at the end.
        drop(station);
        assert!(hears.recv_timeout(WAIT).is_err());
        let asked: &[&str] = if by_user {
            &[]
        } else {
            &["connect new", "disconnect"]
        };
        assert_eq!(world.lock().asked, asked);
    }
}

#[test]
fn a_host_without_a_radio() {
    let refused = |with: World| {
        let (told, _) = mpsc::channel();
        let world = Arc::new(Mutex::new(with));
        let started = on(Arc::new(|_| {}), Files::default(), opens(world, told));
        let error = started.err().unwrap();
        let refusal = *error.get_ref().unwrap().downcast_ref::<Refusal>().unwrap();
        (error.kind(), refusal)
    };
    let mut none = world(false);
    none.adapters.clear();
    let not_found = io::ErrorKind::NotFound;
    assert_eq!(refused(none), (not_found, Refusal::NoRadio));
    let mut stopped = world(false);
    stopped.fails.insert("all", GONE);
    assert_eq!(refused(stopped), (not_found, Refusal::NoService));
}

#[test]
fn nothing_secret_is_logged() {
    crate::test_log::start();
    let mut played = Played::on(true);
    for (call, code) in [("connect", 87), ("disconnect", 87), ("keep", 87)] {
        played.world.lock().fails.insert(call, code);
    }
    played.join("Shed", Security::Open, Key::None);
    played.started("Shed", "Shed", Mode::Given);
    played.connected("Shed", "Shed", Mode::Given);
    played.join_with_key("Loft");
    played.world.lock().fails.insert("all", GONE);
    played.later(5);
    let lines = crate::test_log::lines();
    assert!(lines.len() >= 2, "{lines:?}");
    for line in lines {
        for name in ["Attic", "Loft", "Shed"] {
            assert!(!line.contains(name), "{line}");
        }
    }
}

/// A join that fails is explained by the log: each step Windows tells of, and each call
#[test]
fn the_log_has_the_steps_of_a_join() {
    let mut played = Played::on(false);
    crate::test_log::start();
    played.join("Shed", Security::Open, Key::None);
    played.started("Shed", "Shed", Mode::Given);
    let tried = attempt("Shed", "Shed", Mode::Given, 0x3_8003);
    played.notice(Notice::TryFailed(tried));
    played.failed("Shed", "Shed", Mode::Given, 0x3_8001);
    played.scan();
    played.notice(Notice::ScanFailed(9));
    played.scan();
    played.notice(Notice::ScanFailed(9));
    let lines = crate::test_log::lines();
    let said = [
        "took 0 ms for a join by a new profile: error 0",
        "says that a connection begins, reason 0x0",
        "says that a try of a connection failed, reason 0x38003",
        "says that a connection failed, reason 0x38001",
        "says that a scan failed, reason 0x9",
    ];
    assert_eq!(lines.len(), said.len(), "{lines:?}");
    for (line, said) in lines.iter().zip(said) {
        assert!(line.ends_with(said), "{line}");
    }
}
