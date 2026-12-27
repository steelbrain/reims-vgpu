//! The radio against a NetworkManager the tests play over a socket pair: its objects' properties
//! have the names and types of its published interfaces (`introspection/*.xml`), and its states
//! come in the order of its source (`_set_state_full`, `nm_device_queue_activation`), 1.58.1.
//! No bus, no NetworkManager and no radio is used, but by the tests that are ignored.

use std::io::Write;
use std::mem::offset_of;
use std::os::unix::net::UnixListener;

use super::super::tests::{noises, reported, scan};
use super::super::{JoinFailure, Key, Report, Secret, Security, Station, wire};
use super::bus::{Arg, Head, Value};
use super::*;

mod trial;

const NM: &str = "org.freedesktop.NetworkManager";
const ROOT: &str = "/org/freedesktop";
const OWNER: &str = ":1.7";
const DEVICE: &str = "org.freedesktop.NetworkManager.Device";
const WIRELESS: &str = "org.freedesktop.NetworkManager.Device.Wireless";
const POINT: &str = "org.freedesktop.NetworkManager.AccessPoint";
const ACTIVE: &str = "org.freedesktop.NetworkManager.Connection.Active";
const PROFILE: &str = "org.freedesktop.NetworkManager.Settings.Connection";
const PROPERTIES: &str = "org.freedesktop.DBus.Properties";
const OBJECTS: &str = "org.freedesktop.DBus.ObjectManager";

const RADIO: &str = "/org/freedesktop/NetworkManager/Devices/3";
const SECOND: &str = "/org/freedesktop/NetworkManager/Devices/12";
const ATTIC: &str = "/org/freedesktop/NetworkManager/AccessPoint/1";
const LOFT: &str = "/org/freedesktop/NetworkManager/AccessPoint/2";
const SIX: &str = "/org/freedesktop/NetworkManager/AccessPoint/6";
const HOME: &str = "/org/freedesktop/NetworkManager/ActiveConnection/1";
const JOINED: &str = "/org/freedesktop/NetworkManager/ActiveConnection/2";
const LATER: &str = "/org/freedesktop/NetworkManager/ActiveConnection/3";
const HOME_PROFILE: &str = "/org/freedesktop/NetworkManager/Settings/1";
const NEW_PROFILE: &str = "/org/freedesktop/NetworkManager/Settings/9";
const NEXT_PROFILE: &str = "/org/freedesktop/NetworkManager/Settings/10";
const LOFT_PROFILE: &str = "/org/freedesktop/NetworkManager/Settings/2";

const YES: [&str; 4] = ["yes", "yes", "yes", "auth"];

type Group<'a> = Vec<(&'a str, Arg<'a>)>;
type Groups<'a> = Vec<(&'a str, Group<'a>)>;

/// The radio's side and NetworkManager's.
struct Played {
    follower: Follower,
    files: Files,
    asked: Incoming,
    says: UnixStream,
    reports: Arc<Mutex<Vec<String>>>,
    now: Instant,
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
        Report::Connection(Some(on)) => format!("up {}", text(&on.network.name)),
        Report::Left => "left".into(),
        Report::Quality(quality) => {
            format!(
                "quality {} dBm {} kbit/s",
                quality.signal, quality.transmit_kbps
            )
        }
    }
}

fn point<'a>(name: &'a str, address: &'a str, rsn: u32) -> Groups<'a> {
    vec![(
        POINT,
        vec![
            ("Flags", Arg::Word(u32::from(rsn != 0))),
            ("WpaFlags", Arg::Word(0)),
            ("RsnFlags", Arg::Word(rsn)),
            ("Ssid", Arg::Bytes(name.as_bytes())),
            ("Frequency", Arg::Word(5180)),
            ("HwAddress", Arg::Text(address)),
            ("Mode", Arg::Word(2)),
            ("MaxBitrate", Arg::Word(866_700)),
            ("Bandwidth", Arg::Word(80)),
            ("Strength", Arg::Byte(80)),
            ("LastSeen", Arg::Int(100)),
        ],
    )]
}

/// A network as NetworkManager has it from iwd: with an address, a channel and a rate it makes up,
/// and of its security that it takes a key, but not in `Flags`.
fn iwds_point<'a>(name: &'a str, address: &'a str, rsn: u32) -> Groups<'a> {
    let mut point = point(name, address, rsn);
    for (name, value) in &mut point[0].1 {
        match *name {
            "Flags" => *value = Arg::Word(0),
            "Frequency" => *value = Arg::Word(2417),
            "MaxBitrate" => *value = Arg::Word(65_000),
            "Bandwidth" => *value = Arg::Word(20),
            _ => {}
        }
    }
    point
}

/// WPA2 with a shared key and CCMP, WPA3's password, and both.
const WPA2: u32 = 0x188;
const WPA3: u32 = 0x488;
const BOTH: u32 = 0x588;

fn device<'a>(name: &'a str, state: u32, active: &'a str, on: &'a str) -> Groups<'a> {
    vec![
        (
            DEVICE,
            vec![
                ("DeviceType", Arg::Word(2)),
                ("Managed", Arg::Bool(true)),
                ("Interface", Arg::Text(name)),
                ("State", Arg::Word(state)),
                ("StateReason", Arg::Pair(state, 0)),
                ("ActiveConnection", Arg::Path(active)),
            ],
        ),
        (
            WIRELESS,
            vec![
                ("Mode", Arg::Word(2)),
                ("PermHwAddress", Arg::Text("02:00:00:00:00:01")),
                ("Bitrate", Arg::Word(433_300)),
                ("ActiveAccessPoint", Arg::Path(on)),
                ("AccessPoints", Arg::Paths(&[ATTIC, LOFT])),
                ("LastScan", Arg::Long(5000)),
            ],
        ),
    ]
}

fn active<'a>(profile: &'a str, state: u32) -> Groups<'a> {
    let active = vec![
        ("Connection", Arg::Path(profile)),
        ("State", Arg::Word(state)),
    ];
    vec![(ACTIVE, active)]
}

fn profile() -> Groups<'static> {
    vec![(PROFILE, vec![("Unsaved", Arg::Bool(false))])]
}

/// The objects of a host whose radio hears Attic and Loft, and is on Attic where `on`.
fn host(on: bool) -> Vec<(&'static str, Groups<'static>)> {
    let radio = if on {
        device("wlan0", 100, HOME, ATTIC)
    } else {
        device("wlan0", 30, "/", "/")
    };
    let mut objects = vec![
        (RADIO, radio),
        (ATTIC, point("Attic", "02:00:00:00:0A:01", WPA2)),
        (LOFT, point("Loft", "02:00:00:00:0A:02", WPA2)),
        (HOME_PROFILE, profile()),
    ];
    if on {
        objects.push((HOME, active(HOME_PROFILE, 2)));
    }
    objects
}

impl Played {
    fn new() -> Played {
        Played::telling(None)
    }

    /// One that tells a station too, where one is given.
    fn telling(station: Option<Reports>) -> Played {
        let (ours, theirs) = UnixStream::pair().unwrap();
        let reports = Arc::new(Mutex::new(Vec::new()));
        let to = reports.clone();
        let told = move |report: Report| {
            to.lock().push(show(&report));
            if let Some(station) = &station {
                station(report);
            }
        };
        let files = Files::default();
        let user = Some("sam".into());
        let mut follower = Follower::new(Arc::new(told), files.clone(), user, false);
        follower.begin(ours);
        Played {
            follower,
            files,
            asked: Incoming::new(theirs.try_clone().unwrap()),
            says: theirs,
            reports,
            now: now(),
        }
    }

    /// One whose NetworkManager has said all it has: `rights` to connect, to scan, to add
    /// profiles of one's own and for all.
    fn with(rights: [&str; 4], objects: &[(&str, Groups<'_>)]) -> Played {
        let mut played = Played::new();
        assert!(played.follower.ready().is_none());
        played.answer_all(rights, objects);
        played
    }

    fn on(on: bool) -> Played {
        let played = Played::with(YES, &host(on));
        assert!(played.follower.ready() == Some(Ok(())));
        played
    }

    fn answer_all(&mut self, rights: [&str; 4], objects: &[(&str, Groups<'_>)]) {
        let calls = self.calls();
        let names = [
            "org.freedesktop.NetworkManager.network-control",
            "org.freedesktop.NetworkManager.wifi.scan",
            "org.freedesktop.NetworkManager.settings.modify.own",
            "org.freedesktop.NetworkManager.settings.modify.system",
        ];
        let rights: Vec<_> = names.into_iter().zip(rights).collect();
        self.answer(&calls, "GetPermissions", &[Arg::Words(&rights)]);
        let objects: Vec<_> = objects.iter().map(|(p, g)| (*p, Arg::Groups(g))).collect();
        self.answer(&calls, "GetManagedObjects", &[Arg::Objects(&objects)]);
    }

    /// What the radio has asked since the last time.
    fn calls(&mut self) -> Vec<Message> {
        self.asked.wait(Some(Duration::from_millis(5))).unwrap();
        std::iter::from_fn(|| self.asked.next().ok()).collect()
    }

    /// The calls' names, and the calls.
    fn named(&mut self) -> (Vec<String>, Vec<Message>) {
        let calls = self.calls();
        let names = calls.iter().map(|call| call.head.member.clone().unwrap());
        (names.collect(), calls)
    }

    fn hear(&mut self, kind: u8, head: Head, args: &[Arg<'_>]) {
        let bytes = bus::write(kind, 1, &head, args);
        self.says.write_all(bytes.bytes()).unwrap();
        // Through the socket the radio reads: the same bytes a bus would give it.
        let mut ours = Incoming::new(self.follower_end());
        ours.wait(Some(Duration::from_secs(5))).unwrap();
        self.follower.message(&ours.next().unwrap(), self.now);
    }

    fn follower_end(&self) -> UnixStream {
        self.follower.stream().unwrap().try_clone().unwrap()
    }

    fn reply(&mut self, serial: u32, args: &[Arg<'_>]) {
        let head = Head {
            reply: Some(serial),
            sender: Some(OWNER.into()),
            ..Head::default()
        };
        self.hear(bus::RETURN, head, args);
    }

    fn refuse(&mut self, serial: u32, error: &str) {
        let head = Head {
            reply: Some(serial),
            sender: Some(OWNER.into()),
            error: Some(error.into()),
            ..Head::default()
        };
        self.hear(
            bus::ERROR,
            head,
            &[Arg::Text("Attic is named in this text")],
        );
    }

    fn answer(&mut self, calls: &[Message], member: &str, args: &[Arg<'_>]) {
        self.reply(find(calls, member).serial, args);
    }

    fn signal(&mut self, path: &str, interface: &str, member: &str, args: &[Arg<'_>]) {
        self.signal_of(OWNER, path, interface, member, args);
    }

    fn signal_of(
        &mut self,
        sender: &str,
        path: &str,
        interface: &str,
        member: &str,
        args: &[Arg<'_>],
    ) {
        let head = Head {
            path: Some(path.into()),
            interface: Some(interface.into()),
            member: Some(member.into()),
            sender: Some(sender.into()),
            ..Head::default()
        };
        self.hear(bus::SIGNAL, head, args);
    }

    fn change(&mut self, path: &str, interface: &str, values: &[(&str, Arg<'_>)]) {
        let args = [Arg::Text(interface), Arg::Map(values), Arg::Texts(&[])];
        self.signal(path, PROPERTIES, "PropertiesChanged", &args);
    }

    fn add(&mut self, path: &str, groups: &[(&str, Group<'_>)]) {
        let args = [Arg::Path(path), Arg::Groups(groups)];
        self.signal(ROOT, OBJECTS, "InterfacesAdded", &args);
    }

    fn remove(&mut self, path: &str, interface: &str) {
        let args = [Arg::Path(path), Arg::Texts(&[interface])];
        self.signal(ROOT, OBJECTS, "InterfacesRemoved", &args);
    }

    fn state(&mut self, state: u32, reason: u32) {
        self.change(RADIO, DEVICE, &[("State", Arg::Word(state))]);
        self.change(RADIO, DEVICE, &[("StateReason", Arg::Pair(state, reason))]);
        let args = [Arg::Word(state), Arg::Word(0), Arg::Word(reason)];
        self.signal(RADIO, DEVICE, "StateChanged", &args);
    }

    /// NetworkManager answers the call `member` with a connection of its own, `path`, and starts
    /// on it, ending the one there was, `old`.
    fn starts(&mut self, member: &str, path: &str, profile: &str, old: Option<&str>) {
        let calls = self.calls();
        self.add(path, &active(profile, 1));
        if old.is_some() {
            self.state(110, 60);
        }
        if member == "ActivateConnection" {
            self.answer(&calls, member, &[Arg::Path(path)]);
        } else {
            let passing = [("Unsaved", Arg::Bool(true)), ("Flags", Arg::Word(1 | 4))];
            self.add(profile, &[(PROFILE, passing.into())]);
            let args = [Arg::Path(profile), Arg::Path(path), Arg::Map(&[])];
            self.answer(&calls, member, &args);
        }
        if let Some(old) = old {
            self.change(RADIO, DEVICE, &[("ActiveConnection", Arg::Path("/"))]);
            self.state(30, 60);
            self.change(old, ACTIVE, &[("State", Arg::Word(4))]);
            self.remove(old, ACTIVE);
        }
        self.change(RADIO, DEVICE, &[("ActiveConnection", Arg::Path(path))]);
        // It fetches the profile's own key before it tries it.
        for state in [40, 50, 60, 40, 50] {
            self.state(state, 0);
        }
    }

    /// The network lets the host in, which then asks for an address.
    fn associates(&mut self, point: &str) {
        let on = [("ActiveAccessPoint", Arg::Path(point))];
        self.change(RADIO, WIRELESS, &on);
        self.state(70, 0);
    }

    /// The network takes the radio in, checks the key for about three seconds, and ends the link.
    fn lets_in(&mut self) {
        for flags in [0x1_0003, 1] {
            self.change(RADIO, DEVICE, &[("InterfaceFlags", Arg::Word(flags))]);
            self.after(Duration::from_secs(3));
        }
    }

    fn connects(&mut self, path: &str, point: &str) {
        self.associates(point);
        self.change(path, ACTIVE, &[("State", Arg::Word(2))]);
        self.state(100, 0);
    }

    fn reports(&self) -> Vec<String> {
        std::mem::take(&mut *self.reports.lock())
    }

    fn after(&mut self, time: Duration) {
        self.now += time;
        self.follower.due(self.now);
    }

    fn join(&mut self, name: &str, security: Security, key: Key) {
        let join = Join {
            name: Name::new(name.as_bytes()).unwrap(),
            bssid: None,
            security,
            key,
        };
        self.follower.join(join, self.now);
    }

    /// NetworkManager asks for the key of `profile`: the error it is answered with.
    fn wants_key(&mut self, profile: &str, flags: u32) -> Option<String> {
        let settings = saved("Loft");
        let args = [
            Arg::Groups(&settings),
            Arg::Path(profile),
            Arg::Text("802-11-wireless-security"),
            Arg::Texts(&[]),
            Arg::Word(flags),
        ];
        self.asks("GetSecrets", &args)
    }

    /// NetworkManager calls `member` of the radio as one that is asked for keys: the error it is
    /// answered with.
    fn asks(&mut self, member: &str, args: &[Arg<'_>]) -> Option<String> {
        self.calls();
        let agent = "org.freedesktop.NetworkManager.SecretAgent";
        let head = |sender: &str| Head {
            path: Some("/org/freedesktop/NetworkManager/SecretAgent".into()),
            interface: Some(agent.into()),
            member: Some(member.into()),
            sender: Some(sender.into()),
            ..Head::default()
        };
        self.hear(bus::CALL, head(":1.9"), args);
        assert!(self.calls().is_empty(), "nobody else is answered");
        self.hear(bus::CALL, head(OWNER), args);
        let answers = self.calls();
        let [answer] = &answers[..] else {
            panic!("{} answers", answers.len());
        };
        assert_eq!(answer.head.destination.as_deref(), Some(OWNER));
        assert_eq!(answer.head.reply, Some(1));
        assert_eq!(answer.kind == bus::ERROR, answer.head.error.is_some());
        answer.head.error.clone()
    }

    /// Joins Loft by WPA2, with one saved profile whose settings are `settings`.
    fn join_loft(&mut self, settings: &[(&str, Group<'_>)]) {
        self.join("Loft", Security::Wpa2, Key::Pmk(Secret::new(&[0xab; 32])));
        let calls = self.calls();
        assert_eq!(calls.len(), 1);
        self.answer(&calls, "GetSettings", &[Arg::Groups(settings)]);
    }
}

fn find<'a>(calls: &'a [Message], member: &str) -> &'a Message {
    let named = |call: &&Message| call.head.member.as_deref() == Some(member);
    calls.iter().find(named).expect("a call of that name")
}

fn saved(name: &'static str) -> Groups<'static> {
    vec![
        (
            "connection",
            vec![
                ("type", Arg::Text("802-11-wireless")),
                ("autoconnect-priority", Arg::Int(3)),
                ("timestamp", Arg::Long(77)),
            ],
        ),
        (
            "802-11-wireless",
            vec![
                ("ssid", Arg::Bytes(name.as_bytes())),
                ("mode", Arg::Text("infrastructure")),
            ],
        ),
        (
            "802-11-wireless-security",
            vec![("key-mgmt", Arg::Text("wpa-psk"))],
        ),
    ]
}

/// A value of a new profile's settings, by its group and name.
fn setting<'a>(args: &'a [Value], group: &str, name: &str) -> Option<&'a Value> {
    args[0].at(group)?.at(name)
}

#[test]
fn it_starts_with_the_connection_the_host_has() {
    let mut played = Played::new();
    let (names, calls) = played.named();
    assert_eq!(
        names,
        [
            "Hello",
            "AddMatch",
            "AddMatch",
            "GetPermissions",
            "GetManagedObjects",
            "Register"
        ]
    );
    for call in &calls[3..] {
        assert_eq!(call.head.destination.as_deref(), Some(NM));
    }
    let mut played = Played::on(true);
    assert_eq!(played.reports(), ["up Attic"]);
    assert!(played.calls().is_empty(), "following asks for nothing more");
    assert_eq!(Played::on(false).reports(), [""; 0]);
}

#[test]
fn a_host_without_a_usable_radio_is_refused_by_its_reason() {
    let mut played = Played::new();
    let calls = played.calls();
    let objects = find(&calls, "GetManagedObjects").serial;
    played.refuse(objects, "org.freedesktop.DBus.Error.ServiceUnknown");
    assert!(played.follower.ready() == Some(Err(Refusal::NoNetworkManager)));

    for rights in [
        ["auth", "yes", "yes", "no"],
        ["yes", "auth", "yes", "no"],
        ["no"; 4],
    ] {
        let played = Played::with(rights, &host(false));
        assert!(played.follower.ready() == Some(Err(Refusal::NotPermitted)));
    }
    let mut unmanaged = host(false);
    unmanaged[0].1[0].1[1].1 = Arg::Bool(false);
    let mut wired = host(false);
    wired[0].1[0].1[0].1 = Arg::Word(1);
    for objects in [unmanaged, wired, Vec::new()] {
        let played = Played::with(YES, &objects);
        assert!(played.follower.ready() == Some(Err(Refusal::NoRadio)));
    }
}

#[test]
fn a_scan_is_answered_as_the_hosts_ends() {
    let mut played = Played::on(false);
    let wep = "/org/freedesktop/NetworkManager/AccessPoint/7";
    let mut old = point("Cellar", "02:00:00:00:0A:07", 0);
    old[0].1[0].1 = Arg::Word(1);
    played.add(wep, &old);
    let awaited = "/org/freedesktop/NetworkManager/AccessPoint/8";
    played.add(awaited, &point("Shed", "00:00:00:00:00:00", WPA2));
    let points = [("AccessPoints", Arg::Paths(&[ATTIC, LOFT, wep, awaited]))];
    played.change(RADIO, WIRELESS, &points);

    played
        .follower
        .scan(Name::new(b"Shed").as_ref(), played.now);
    let calls = played.calls();
    let args = find(&calls, "RequestScan").args().unwrap();
    let names = args[0].at("ssids").unwrap().list();
    assert_eq!(names[0].bytes(), Some(&b"Shed"[..]));
    // One that ended before NetworkManager took this one.
    played.change(RADIO, WIRELESS, &[("LastScan", Arg::Long(6000))]);
    played.answer(&calls, "RequestScan", &[]);
    assert_eq!(played.reports(), [""; 0]);
    played.change(RADIO, WIRELESS, &[("LastScan", Arg::Long(7000))]);
    assert_eq!(
        played.reports(),
        ["heard Attic Loft"],
        "and neither the WEP one nor one without an address"
    );
    played.change(RADIO, WIRELESS, &[("LastScan", Arg::Long(8000))]);
    assert_eq!(played.reports(), [""; 0], "nobody asked");
}

#[test]
fn the_hosts_first_scan_ever_ends_with_its_second_time() {
    let mut objects = host(false);
    objects[0].1[1].1[5].1 = Arg::Long(-1);
    let mut played = Played::with(YES, &objects);
    played.follower.scan(None, played.now);
    let calls = played.calls();
    played.answer(&calls, "RequestScan", &[]);
    played.change(RADIO, WIRELESS, &[("LastScan", Arg::Long(10))]);
    assert_eq!(played.reports(), [""; 0]);
    played.change(RADIO, WIRELESS, &[("LastScan", Arg::Long(3000))]);
    assert_eq!(played.reports(), ["heard Attic Loft"]);
}

#[test]
fn a_scan_that_fails_stops_or_never_ends() {
    let mut played = Played::on(false);
    played.follower.scan(None, played.now);
    let calls = played.calls();
    let serial = find(&calls, "RequestScan").serial;
    played.refuse(serial, "org.freedesktop.NetworkManager.Device.NotAllowed");
    assert_eq!(played.reports(), ["scan failed"]);

    played.follower.scan(None, played.now);
    played.follower.stop_scan();
    let calls = played.calls();
    played.answer(&calls, "RequestScan", &[]);
    played.change(RADIO, WIRELESS, &[("LastScan", Arg::Long(6000))]);
    assert_eq!(played.reports(), [""; 0]);

    played.follower.scan(None, played.now);
    let calls = played.calls();
    played.answer(&calls, "RequestScan", &[]);
    played.after(Duration::from_secs(20));
    assert_eq!(played.reports(), ["heard Attic Loft"], "what is known");

    played.follower.scan(None, played.now);
    played.after(Duration::from_secs(20));
    assert_eq!(played.reports(), ["scan failed"], "never answered");
}

/// A scan takes the radio off the direct link's channel too.
#[test]
fn no_scan_for_the_guest_starts_while_a_file_goes_over_its_direct_link() {
    let mut played = Played::on(false);
    let asks = |played: &mut Played| {
        played.follower.scan(None, played.now);
        let (names, calls) = played.named();
        let asked = names.iter().any(|name| name == "RequestScan");
        if asked {
            played.answer(&calls, "RequestScan", &[]);
            played.change(RADIO, WIRELESS, &[("LastScan", Arg::Long(6000))]);
        }
        assert_eq!(
            played.reports(),
            ["heard Attic Loft"],
            "each has its answer"
        );
        asked
    };
    // A packet can arrive after the station took the time of the request.
    played.files.went(played.now + Duration::from_millis(1));
    assert!(!asks(&mut played), "even before the first scan");
    played.now += Duration::from_millis(1);
    assert!(!asks(&mut played));
    played.now += Duration::from_secs(2);
    assert!(asks(&mut played), "once the file is there");
    played.files.went(played.now);
    assert!(!asks(&mut played), "with a previous scan too");
}

/// A scan takes the radio off its channel, and some lose the link by it.
#[test]
fn a_host_on_a_network_scans_for_the_guest_once_a_minute_at_most() {
    let mut played = Played::on(true);
    played.reports();
    let asks = |played: &mut Played, name: Option<&[u8]>| {
        let name = name.map(|name| Name::new(name).unwrap());
        played.follower.scan(name.as_ref(), played.now);
        let (names, calls) = played.named();
        let asked = names.iter().filter(|name| *name == "RequestScan").count();
        if asked == 1 {
            played.answer(&calls, "RequestScan", &[]);
            played.change(RADIO, WIRELESS, &[("LastScan", Arg::Long(6000))]);
        }
        assert_eq!(
            played.reports(),
            ["heard Attic Loft"],
            "each has its answer"
        );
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
    assert_eq!(asks(&mut played, Some(b"Shed")), 1);
    assert_eq!(asks(&mut played, Some(b"Loft")), 0, "one that is heard");
    assert_eq!(asks(&mut played, Some(b"Barn")), 1, "another");
    played.now += Duration::from_secs(59);
    assert_eq!(asks(&mut played, Some(b"Shed")), 0);
    assert_eq!(asks(&mut played, None), 0);
    played.now += Duration::from_secs(1);
    assert_eq!(asks(&mut played, None), 1);

    // Another program's scan counts too, and so does one that found the link gone.
    played.now += Duration::from_secs(50);
    played.change(RADIO, WIRELESS, &[("LastScan", Arg::Long(7000))]);
    played.now += Duration::from_secs(50);
    played.change(RADIO, WIRELESS, &[("ActiveAccessPoint", Arg::Path("/"))]);
    played.reports();
    assert_eq!(asks(&mut played, None), 0);

    // A network known from the list alone is joined.
    played.join_loft(&saved("Attic"));
    let (names, _) = played.named();
    assert_eq!(names, ["AddAndActivateConnection2"]);
}

#[test]
fn a_scan_that_breaks_the_hosts_link_is_the_last_for_ten_minutes() {
    let mut played = Played::on(true);
    let up = [("InterfaceFlags", Arg::Word(0x1_0003))];
    let lost = [("InterfaceFlags", Arg::Word(1))];
    played.change(RADIO, DEVICE, &up);
    played.reports();
    // Asks for a scan after so many seconds, and says whether the radio was asked.
    let asks = |played: &mut Played, seconds| {
        played.now += Duration::from_secs(seconds);
        played.follower.scan(None, played.now);
        let (names, calls) = played.named();
        let asked = names.iter().any(|name| name == "RequestScan");
        if asked {
            played.answer(&calls, "RequestScan", &[]);
        }
        asked
    };
    let ends = [("LastScan", Arg::Long(6000))];
    // The host tells the scan's end before the link's.
    assert!(asks(&mut played, 0));
    played.change(RADIO, WIRELESS, &ends);
    played.change(RADIO, DEVICE, &lost);
    played.change(RADIO, DEVICE, &up);
    assert_eq!(played.reports(), ["heard Attic Loft"], "and no end");
    assert!(!asks(&mut played, 599) && asks(&mut played, 1));
    // Or after it.
    played.change(RADIO, DEVICE, &lost);
    played.change(RADIO, WIRELESS, &ends);
    played.change(RADIO, DEVICE, &up);
    assert!(!asks(&mut played, 1199) && asks(&mut played, 1));
    // The host's user ends the connection: the radio's state changes first. The next network's
    // scans come as before, here half as rarely after one that broke nothing.
    played.state(110, 39);
    played.change(RADIO, DEVICE, &lost);
    played.change(RADIO, WIRELESS, &ends);
    played.change(RADIO, DEVICE, &up);
    played.state(100, 0);
    assert!(!asks(&mut played, 1199) && asks(&mut played, 1));
    played.change(RADIO, WIRELESS, &ends);
    assert!(!asks(&mut played, 599) && asks(&mut played, 1));
}

#[test]
fn a_network_the_host_forgets_between_scans_is_shown_and_joined() {
    let scan = |played: &mut Played| {
        played.follower.scan(None, played.now);
        let calls = played.calls();
        if calls
            .iter()
            .any(|call| call.head.member.as_deref() == Some("RequestScan"))
        {
            played.answer(&calls, "RequestScan", &[]);
            played.change(RADIO, WIRELESS, &[("LastScan", Arg::Long(6000))]);
        }
        played.reports()
    };
    let hears = |played: &mut Played, points: &[&str]| {
        played.change(RADIO, WIRELESS, &[("AccessPoints", Arg::Paths(points))]);
    };
    let mut played = Played::on(true);
    played.reports();
    assert_eq!(scan(&mut played), ["heard Attic Loft"]);
    hears(&mut played, &[ATTIC]);
    assert_eq!(scan(&mut played), ["heard Attic Loft"]);
    // What is heard meanwhile comes to it, and the next scan starts afresh.
    played.add(SIX, &point("Shed", "02:00:00:00:0A:06", WPA2));
    hears(&mut played, &[ATTIC, SIX]);
    assert_eq!(scan(&mut played), ["heard Attic Loft Shed"]);
    hears(&mut played, &[ATTIC]);
    assert_eq!(scan(&mut played), ["heard Attic Loft Shed"]);
    played.now += Duration::from_secs(60);
    assert_eq!(scan(&mut played), ["heard Attic"]);

    // A scan that broke the host's link heard the host's network alone: what was kept stays.
    hears(&mut played, &[ATTIC, LOFT]);
    assert_eq!(scan(&mut played), ["heard Attic Loft"]);
    played.now += Duration::from_secs(60);
    played.follower.scan(None, played.now);
    let calls = played.calls();
    played.answer(&calls, "RequestScan", &[]);
    played.change(RADIO, DEVICE, &[("InterfaceFlags", Arg::Word(1))]);
    hears(&mut played, &[ATTIC]);
    played.change(RADIO, WIRELESS, &[("LastScan", Arg::Long(6000))]);
    assert_eq!(played.reports(), ["heard Attic Loft"]);
    played.change(RADIO, DEVICE, &[("InterfaceFlags", Arg::Word(0x1_0003))]);
    assert_eq!(scan(&mut played), ["heard Attic Loft"]);

    // The host's own network is never one that was kept.
    hears(&mut played, &[ATTIC, LOFT]);
    assert_eq!(scan(&mut played), ["heard Attic Loft"]);
    hears(&mut played, &[]);
    assert_eq!(scan(&mut played), ["heard Loft"]);
    played.join_loft(&saved("Attic"));
    let (names, _) = played.named();
    assert_eq!(names, ["AddAndActivateConnection2"]);

    // Nothing is kept past the host's connection.
    let mut played = Played::on(true);
    played.reports();
    assert_eq!(scan(&mut played), ["heard Attic Loft"]);
    hears(&mut played, &[ATTIC]);
    played.state(30, 39);
    played.reports();
    assert_eq!(scan(&mut played), ["heard Attic"]);
}

/// A scan for it could cost the host its link, and macOS asks for a WPA3 this radio may be without
#[test]
fn a_network_the_host_forgot_is_known_by_its_name_and_security() {
    let mut objects = host(true);
    objects[2].1 = point("Loft", "02:00:00:00:0A:02", BOTH);
    let mut played = Played::with(YES, &objects);
    played.follower.scan(None, played.now);
    let calls = played.calls();
    played.answer(&calls, "RequestScan", &[]);
    played.change(RADIO, WIRELESS, &[("LastScan", Arg::Long(6000))]);
    assert_eq!(played.reports(), ["up Attic", "heard Attic Loft"]);
    played.change(RADIO, WIRELESS, &[("AccessPoints", Arg::Paths(&[]))]);
    let looks = |played: &mut Played, name: &str| {
        let name = Name::new(name.as_bytes()).unwrap();
        played.follower.scan(Some(&name), played.now);
        let (names, calls) = played.named();
        if !names.is_empty() {
            played.answer(&calls, "RequestScan", &[]);
        }
        names
    };
    assert_eq!(looks(&mut played, "Loft"), [""; 0]);
    assert_eq!(played.reports(), ["heard Loft"]);
    assert_eq!(
        looks(&mut played, "Attic"),
        ["RequestScan"],
        "not the host's own"
    );
    assert_eq!(looks(&mut played, "Cellar"), ["RequestScan"]);
    let password = Key::Password(Secret::new(b"correct horse"));
    played.join("Loft", Security::Wpa3, password);
    let calls = played.calls();
    played.answer(&calls, "GetSettings", &[Arg::Groups(&saved("Attic"))]);
    let calls = played.calls();
    let args = find(&calls, "AddAndActivateConnection2").args().unwrap();
    let way = setting(&args, "802-11-wireless-security", "key-mgmt");
    assert_eq!(way.and_then(Value::text), Some("wpa-psk"));
}

#[test]
fn a_radio_that_comes_back_waits_on_and_another_does_not() {
    for (address, asked) in [("02:00:00:00:00:01", false), ("02:00:00:00:00:02", true)] {
        let mut played = Played::on(true);
        played.change(RADIO, DEVICE, &[("InterfaceFlags", Arg::Word(0x1_0003))]);
        played.follower.scan(None, played.now);
        let calls = played.calls();
        played.answer(&calls, "RequestScan", &[]);
        played.change(RADIO, DEVICE, &[("InterfaceFlags", Arg::Word(1))]);
        played.remove(RADIO, DEVICE);
        played.remove(RADIO, WIRELESS);
        // Under another path, as each time it comes.
        let mut radio = device("wlan1", 100, HOME, ATTIC);
        radio[1].1[1] = ("PermHwAddress", Arg::Text(address));
        played.add(SECOND, &radio);
        played.calls();
        played.now += Duration::from_secs(60);
        played.follower.scan(None, played.now);
        let (names, _) = played.named();
        assert_eq!(names.iter().any(|name| name == "RequestScan"), asked);
    }
}

#[test]
fn a_host_on_no_network_scans_each_time() {
    let mut played = Played::on(false);
    for _ in 0..3 {
        played.follower.scan(None, played.now);
        let calls = played.calls();
        played.answer(&calls, "RequestScan", &[]);
        played.change(RADIO, WIRELESS, &[("LastScan", Arg::Long(6000))]);
        assert_eq!(played.reports(), ["heard Attic Loft"]);
    }
}

#[test]
fn a_scan_the_host_refused_is_asked_for_again() {
    let mut played = Played::on(true);
    played.reports();
    for _ in 0..2 {
        played.follower.scan(None, played.now);
        let calls = played.calls();
        let serial = find(&calls, "RequestScan").serial;
        played.refuse(serial, "org.freedesktop.NetworkManager.Device.NotAllowed");
        assert_eq!(played.reports(), ["scan failed"]);
    }
}

/// NetworkManager takes no name to look for where its Wi-Fi runs on iwd.
#[test]
fn a_scan_for_a_name_that_the_host_takes_none_of_is_one_for_all() {
    let not_allowed = "org.freedesktop.NetworkManager.Device.NotAllowed";
    let mut played = Played::on(false);
    let loft = Name::new(b"Loft");
    played.follower.scan(loft.as_ref(), played.now);
    let calls = played.calls();
    let named = find(&calls, "RequestScan");
    assert!(named.args().unwrap()[0].at("ssids").is_some());
    played.refuse(named.serial, not_allowed);
    assert_eq!(played.reports(), [""; 0]);
    let calls = played.calls();
    let open = find(&calls, "RequestScan");
    assert!(open.args().unwrap()[0].at("ssids").is_none());
    played.answer(&calls, "RequestScan", &[]);
    played.change(RADIO, WIRELESS, &[("LastScan", Arg::Long(6000))]);
    assert_eq!(played.reports(), ["heard Attic Loft"]);

    // One it refuses for another reason is refused without a name too, and then over.
    played.follower.scan(loft.as_ref(), played.now);
    for reports in [&[][..], &["scan failed"]] {
        let calls = played.calls();
        played.refuse(find(&calls, "RequestScan").serial, not_allowed);
        assert_eq!(played.reports(), reports);
    }
    assert!(played.calls().is_empty());
}

/// iwd has the radio: NetworkManager says the time a scan starts, never its end, and has the
/// networks a scan heard all at once as it ends.
#[test]
fn a_scan_by_iwd_ends_as_the_networks_come() {
    let mut objects = host(true);
    objects[0].1[1]
        .1
        .push(("WirelessCapabilities", Arg::Word(0x68)));
    let mut played = Played::with(YES, &objects);
    played.reports();
    let scans = |played: &mut Played| {
        played.now += Duration::from_secs(120);
        played.follower.scan(None, played.now);
        let calls = played.calls();
        played.answer(&calls, "RequestScan", &[]);
        played.change(RADIO, WIRELESS, &[("LastScan", Arg::Long(6000))]);
        assert_eq!(played.reports(), [""; 0], "it only starts");
    };
    scans(&mut played);
    played.after(Duration::from_secs(2));
    // The one the radio is on is measured without a scan too.
    played.change(ATTIC, POINT, &[("Strength", Arg::Byte(60))]);
    played.after(Duration::from_secs(1));
    let heard = |played: &Played| {
        let reports = played.reports();
        reports.iter().filter(|r| r.starts_with("heard")).count()
    };
    assert_eq!(heard(&played), 0);
    played.change(LOFT, POINT, &[("Strength", Arg::Byte(30))]);
    played.after(Duration::from_millis(300));
    assert_eq!(heard(&played), 1, "a strength");

    scans(&mut played);
    let points = [("AccessPoints", Arg::Paths(&[ATTIC]))];
    played.change(RADIO, WIRELESS, &points);
    played.after(Duration::from_millis(300));
    assert_eq!(heard(&played), 1, "one network less");

    // Where all is as it was, nothing is said. A scan of every band takes some 11 s, and one that is
    // answered before its end has none of what it hears.
    scans(&mut played);
    played.after(Duration::from_secs(11));
    assert_eq!(heard(&played), 0, "it may still run");
    played.after(Duration::from_secs(1));
    assert_eq!(heard(&played), 1, "nothing new");
}

/// iwd asks for a password once after a key was wrong, and refuses a master key for one.
#[test]
fn a_master_key_iwd_wants_a_password_for_is_tried_once_more() {
    let member = "AddAndActivateConnection2";
    let played = |reason| {
        let master = Key::Pmk(Secret::new(&[0xab; 32]));
        let mut played = joins_by_iwd(Security::Wpa2, master);
        if reason == 7 {
            played.lets_in();
        }
        played.state(120, reason);
        played
    };
    let mut again = played(10);
    assert_eq!(again.reports(), [""; 0]);
    again.starts(member, LATER, NEXT_PROFILE, Some(JOINED));
    again.state(120, 10);
    assert_eq!(again.reports(), ["join failed: other"], "once");
    assert!(!again.named().0.iter().any(|call| call == member));

    let mut wrong = played(7);
    assert_eq!(wrong.reports(), ["join failed: key"]);
    assert!(!wrong.named().0.iter().any(|call| call == member));
}

/// A host whose Wi-Fi iwd has, on no network, that starts on a join of Loft.
fn joins_by_iwd(security: Security, key: Key) -> Played {
    let mut objects = host(false);
    objects[2].1 = iwds_point("Loft", "00:01:02:00:00:05", WPA2);
    let can = ("WirelessCapabilities", Arg::Word(0x68));
    objects[0].1[1].1.push(can);
    objects.truncate(3);
    let mut played = Played::with(["yes"; 4], &objects);
    played.change(RADIO, DEVICE, &[("InterfaceFlags", Arg::Word(1))]);
    played.join("Loft", security, key);
    played.starts("AddAndActivateConnection2", JOINED, NEW_PROFILE, None);
    played
}

fn a_password() -> Key {
    Key::Password(Secret::new(b"correct horse"))
}

/// NetworkManager has the reason 7, no secrets, for whatever iwd says of a join but that it
/// failed. The network took the radio in before it could refuse the key.
#[test]
fn iwds_network_that_let_the_host_in_refused_the_key() {
    let master = Key::Pmk(Secret::new(&[0xab; 32]));
    for (security, key) in [(Security::Wpa2, master), (Security::Wpa2Wpa3, a_password())] {
        let mut played = joins_by_iwd(security, key);
        played.lets_in();
        assert_eq!(played.reports(), [""; 0]);
        played.state(120, 7);
        assert_eq!(played.reports(), ["join failed: key"]);
    }
}

/// The link can come up before NetworkManager has answered that it connects.
#[test]
fn iwds_link_counts_for_its_join_before_the_answer_too() {
    let mut objects = host(false);
    objects[2].1 = iwds_point("Loft", "00:01:02:00:00:05", WPA2);
    objects.truncate(3);
    let mut played = Played::with(["yes"; 4], &objects);
    played.change(RADIO, DEVICE, &[("InterfaceFlags", Arg::Word(1))]);
    played.join("Loft", Security::Wpa2Wpa3, a_password());
    let calls = played.calls();
    played.add(JOINED, &active(NEW_PROFILE, 1));
    played.change(RADIO, DEVICE, &[("ActiveConnection", Arg::Path(JOINED))]);
    played.state(50, 0);
    played.lets_in();
    let args = [Arg::Path(NEW_PROFILE), Arg::Path(JOINED), Arg::Map(&[])];
    played.answer(&calls, "AddAndActivateConnection2", &args);
    played.state(120, 7);
    assert_eq!(played.reports(), ["join failed: key"]);
}

/// A network that answers nobody. WPA3 checks the password before it lets anyone in, so that a
/// wrong one looks the same from here.
#[test]
fn iwds_network_that_did_not_let_the_host_in_refused_no_key() {
    let mut played = joins_by_iwd(Security::Wpa2Wpa3, a_password());
    played.state(120, 7);
    assert_eq!(played.reports(), ["join failed: other"]);
}

/// NetworkManager has no access point of iwd's to connect to, or iwd none of the network's.
#[test]
fn iwds_network_out_of_reach_refused_no_key() {
    let mut played = joins_by_iwd(Security::Wpa2Wpa3, a_password());
    played.remove(LOFT, POINT);
    played.state(120, 10);
    assert_eq!(played.reports(), ["join failed: other"]);
}

/// NetworkManager says the same of a network that goes in the middle of the key's check as of a
/// wrong key. One that goes later has taken the key.
#[test]
fn iwds_network_that_goes_in_the_middle() {
    let mut played = joins_by_iwd(Security::Wpa2Wpa3, a_password());
    played.lets_in();
    played.state(120, 7);
    assert_eq!(played.reports(), ["join failed: key"]);

    let mut played = joins_by_iwd(Security::Wpa2Wpa3, a_password());
    played.lets_in();
    played.state(120, 8);
    assert_eq!(played.reports(), ["join failed: other"]);
}

/// The link of the connection a join replaces is not the join's own.
#[test]
fn the_link_before_a_join_on_iwd_says_nothing_of_its_key() {
    let mut objects = host(true);
    for (at, name) in [(1, "Attic"), (2, "Loft")] {
        objects[at].1 = iwds_point(name, "00:01:02:00:00:05", WPA2);
    }
    let mut played = Played::with(["yes"; 4], &objects);
    let flags = |flags| [("InterfaceFlags", Arg::Word(flags))];
    played.change(RADIO, DEVICE, &flags(0x1_0003));
    played.reports();
    played.join("Loft", Security::Wpa2Wpa3, a_password());
    let calls = played.calls();
    played.answer(&calls, "GetSettings", &[Arg::Groups(&saved("Attic"))]);
    let member = "AddAndActivateConnection2";
    played.starts(member, JOINED, NEW_PROFILE, Some(HOME));
    played.change(RADIO, DEVICE, &flags(1));
    played.state(120, 7);
    assert_eq!(played.reports(), ["down", "join failed: other"]);
}

/// The user's own profile may have an old WPA3 password, which iwd does not say: the guest's is
/// tried, as after any other key that is refused.
#[test]
fn an_unclear_end_of_the_users_own_profile_on_iwd_has_the_guests_key_tried() {
    let mut objects = host(false);
    objects[2].1 = iwds_point("Loft", "00:01:02:00:00:05", BOTH);
    let mut played = Played::with(["yes"; 4], &objects);
    played.change(RADIO, DEVICE, &[("InterfaceFlags", Arg::Word(1))]);
    played.join("Loft", Security::Wpa2Wpa3, a_password());
    let calls = played.calls();
    played.answer(&calls, "GetSettings", &[Arg::Groups(&saved("Loft"))]);
    played.starts("ActivateConnection", JOINED, HOME_PROFILE, None);
    played.state(120, 7);
    assert_eq!(played.reports(), [""; 0]);
    let member = "AddAndActivateConnection2";
    played.starts(member, LATER, NEXT_PROFILE, Some(JOINED));
    played.state(120, 7);
    assert_eq!(played.reports(), ["join failed: other"]);
}

/// iwd takes WPA2's master key from its own file for the network alone, which NetworkManager
/// writes for a profile that is everybody's, and iwd has no other kind.
#[test]
fn a_master_key_reaches_iwd_by_a_profile_for_everybody() {
    let joined = |system, point: Groups<'static>, security, key| {
        let mut objects = host(false);
        objects[2].1 = point;
        objects.truncate(3);
        let mut played = Played::with(["yes", "yes", "yes", system], &objects);
        played.join("Loft", security, key);
        let calls = played.calls();
        let made = calls.first().map(|call| {
            let args = call.args().unwrap();
            let of = |name| setting(&args, "802-11-wireless-security", name);
            let way = of("key-mgmt").and_then(Value::text).map(str::to_owned);
            assert!(of("pmf").is_none());
            let owned = setting(&args, "connection", "permissions").is_some();
            (owned, way.unwrap())
        });
        (made, played.reports())
    };
    let master = || Key::Pmk(Secret::new(&[0xab; 32]));
    let iwds = || iwds_point("Loft", "00:01:02:00:00:05", WPA2);
    let made = |owned| (Some((owned, "wpa-psk".to_owned())), vec![]);
    assert_eq!(joined("yes", iwds(), Security::Wpa2, master()), made(false));
    // Without the right to that, the join has no way.
    let refused = vec!["join failed: security".to_owned()];
    assert_eq!(
        joined("auth", iwds(), Security::Wpa2, master()),
        (None, refused)
    );
    // A password goes through NetworkManager itself, and the profile stays this user's. A guest
    // that has WPA3 gives one, as iwd's network is told as one of WPA2 and WPA3.
    let password = Key::Password(Secret::new(b"correct horse"));
    assert_eq!(joined("auth", iwds(), Security::Wpa3, password), made(true));
    let supplicants = point("Loft", "02:00:00:00:0A:02", WPA2);
    assert_eq!(
        joined("yes", supplicants, Security::Wpa2, master()),
        made(true)
    );
}

/// A server's root has no session, and NetworkManager shows a user's network only in one.
#[test]
fn a_network_that_root_joins_is_no_users_own() {
    assert_eq!(owner(0), None);
    // SAFETY: it only reads the process's own user id.
    let own = unsafe { libc::geteuid() };
    // A machine may know the tests' user by its number alone.
    // SAFETY: of what it gives, only whether there is any is read.
    let known = own != 0 && !unsafe { libc::getpwuid(own) }.is_null();
    assert_eq!(owner(own).is_some(), known);
}

#[test]
fn a_new_network_is_joined_by_a_profile_that_is_saved_once_it_is_up() {
    let mut played = Played::on(false);
    played.join_loft(&saved("Attic"));
    let calls = played.calls();
    let args = find(&calls, "AddAndActivateConnection2").args().unwrap();
    let text = |group, name| setting(&args, group, name).and_then(Value::text);
    assert_eq!(text("connection", "type"), Some("802-11-wireless"));
    let owners = setting(&args, "connection", "permissions").unwrap().list();
    assert_eq!(owners[0].text(), Some("user:sam:"));
    let name = setting(&args, "802-11-wireless", "ssid").unwrap().bytes();
    assert_eq!(name, Some(&b"Loft"[..]));
    assert_eq!(
        text("802-11-wireless-security", "key-mgmt"),
        Some("wpa-psk")
    );
    assert!(text("802-11-wireless-security", "psk") == Some("ab".repeat(32).as_str()));
    assert!(setting(&args, "802-11-wireless-security", "pmf").is_none());
    assert_eq!((args[1].text(), args[2].text()), (Some(RADIO), Some(LOFT)));
    assert_eq!(
        args[3].at("persist").and_then(Value::text),
        Some("volatile")
    );
    assert!(args[3].at("bind-activation").is_none());

    // The same calls again, for `starts` to answer.
    let mut played = Played::on(false);
    played.join_loft(&saved("Attic"));
    played.starts("AddAndActivateConnection2", JOINED, NEW_PROFILE, None);
    assert_eq!(played.reports(), [""; 0]);
    played.connects(JOINED, LOFT);
    assert_eq!(played.reports(), ["up Loft"]);
    let calls = played.calls();
    let keep = find(&calls, "Update2");
    assert_eq!(keep.head.path.as_deref(), Some(NEW_PROFILE));
    let args = keep.args().unwrap();
    assert_eq!(args[1].number(), Some(1), "to disk");
    assert_eq!(calls.len(), 1);
    played.after(Duration::from_secs(60));
    assert!(
        !played
            .reports()
            .iter()
            .any(|report| report.contains("failed"))
    );
}

#[test]
fn a_key_is_given_as_its_network_takes_it() {
    let joined = |rsn, security, key| {
        let mut objects = host(false);
        objects[2].1 = point("Loft", "02:00:00:00:0A:02", rsn);
        objects.truncate(3);
        let mut played = Played::with(YES, &objects);
        played.join("Loft", security, key);
        let calls = played.calls();
        let args = find(&calls, "AddAndActivateConnection2").args().unwrap();
        let get = |name| setting(&args, "802-11-wireless-security", name);
        let text = |name| get(name).and_then(Value::text).map(str::to_owned);
        let frames = get("pmf").and_then(Value::number);
        (text("key-mgmt"), text("psk"), frames)
    };
    let password = |text: &str| Key::Password(Secret::new(text.as_bytes()));
    let psk: Option<String> = Some("wpa-psk".into());
    let sae: Option<String> = Some("sae".into());
    let long = Some("correct horse".to_owned());
    let alone = joined(WPA3, Security::Wpa3, password("correct horse"));
    assert!(alone == (sae.clone(), long.clone(), None));
    let both = joined(BOTH, Security::Wpa3, password("correct horse"));
    assert!(both == (psk.clone(), long, None), "as the radio can");
    let short = joined(BOTH, Security::Wpa3, password("horse"));
    assert!(
        short == (sae, Some("horse".into()), None),
        "too short for WPA2"
    );
    let hex = Some("01".repeat(32));
    let key = || Key::Pmk(Secret::new(&[1; 32]));
    assert!(joined(WPA2, Security::Wpa2, key()) == (psk.clone(), hex.clone(), None));
    assert!(joined(BOTH, Security::Wpa2, key()) == (psk, hex, Some(1)));
    assert!(joined(0, Security::Open, Key::None) == (None, None, None));
}

#[test]
fn a_refused_key_ends_the_join_and_what_was_tried() {
    let mut played = Played::on(false);
    played.join_loft(&saved("Attic"));
    played.starts("AddAndActivateConnection2", JOINED, NEW_PROFILE, None);
    // NetworkManager asks for another key from here on.
    played.state(60, 8);
    assert_eq!(played.reports(), ["join failed: key"]);
    let calls = played.calls();
    let args = find(&calls, "DeactivateConnection").args().unwrap();
    assert_eq!(args[0].text(), Some(JOINED));
    assert_eq!(calls.len(), 1, "and nothing is saved");
    played.after(Duration::from_secs(60));
    assert_eq!(played.reports(), [""; 0]);
}

/// As a radio, an access point and NetworkManager were seen to: a wrong key, and then the right
/// one while the first join's profile is still there.
#[test]
fn a_key_counts_as_refused_only_once_the_network_was_asked() {
    let mut played = Played::on(false);
    played.join_loft(&saved("Attic"));
    played.starts("AddAndActivateConnection2", JOINED, NEW_PROFILE, None);
    assert_eq!(played.reports(), [""; 0], "the key is only fetched");
    assert!(played.calls().is_empty());
    played.after(Duration::from_secs(3));
    played.state(60, 8);
    assert_eq!(played.reports(), ["join failed: key"]);
    assert_eq!(played.named().0, ["DeactivateConnection"]);

    // Of the profiles only the user's own is looked at, not the one with the refused key.
    played.join_loft(&saved("Attic"));
    let member = "AddAndActivateConnection2";
    played.starts(member, LATER, NEXT_PROFILE, Some(JOINED));
    played.remove(NEW_PROFILE, PROFILE);
    assert_eq!(played.reports(), [""; 0]);
    assert!(played.calls().is_empty());
    played.connects(LATER, LOFT);
    assert_eq!(played.reports(), ["up Loft"]);
    let calls = played.calls();
    let keep = find(&calls, "Update2");
    assert_eq!(keep.head.path.as_deref(), Some(NEXT_PROFILE));
    assert_eq!(calls.len(), 1);
}

#[test]
fn a_join_after_a_failed_one_does_not_go_back_to_what_that_one_tried() {
    let mut played = Played::on(false);
    played.join_loft(&saved("Attic"));
    played.starts("AddAndActivateConnection2", JOINED, NEW_PROFILE, None);
    played.state(60, 8);
    assert_eq!(played.named().0, ["DeactivateConnection"]);
    played.join_loft(&saved("Attic"));
    let member = "AddAndActivateConnection2";
    played.starts(member, LATER, NEXT_PROFILE, Some(JOINED));
    played.state(60, 8);
    assert_eq!(played.named().0, ["DeactivateConnection"]);
    assert_eq!(played.reports(), ["join failed: key", "join failed: key"]);
}

#[test]
fn a_key_the_network_refuses_is_asked_for_by_no_window_of_the_hosts() {
    const LET_ASK: u32 = 1;
    const NEW: u32 = 2;
    let canceled = Some("org.freedesktop.NetworkManager.SecretAgent.UserCanceled".to_owned());
    let not_here = Some("org.freedesktop.NetworkManager.SecretAgent.NoSecrets".to_owned());
    let failed = Some("org.freedesktop.NetworkManager.SecretAgent.Failed".to_owned());
    let mut played = Played::on(false);
    played.join_loft(&saved("Attic"));
    played.starts("AddAndActivateConnection2", JOINED, NEW_PROFILE, None);
    played.state(60, 8);
    // The join is over, and what it tried not yet ended.
    assert_eq!(played.wants_key(NEW_PROFILE, LET_ASK | NEW), canceled);
    assert_eq!(played.wants_key(NEW_PROFILE, LET_ASK), not_here);
    assert_eq!(played.asks("SaveSecrets", &[]), failed);
    assert_eq!(played.asks("CancelGetSecrets", &[]), None);
    // What the user connects by hand is between them and their desktop, and so is the profile
    // tried once the join's connection has ended.
    assert_eq!(played.wants_key(HOME_PROFILE, LET_ASK | NEW), not_here);
    played.change(RADIO, DEVICE, &[("ActiveConnection", Arg::Path("/"))]);
    assert_eq!(played.wants_key(NEW_PROFILE, LET_ASK | NEW), not_here);

    // The key of a saved profile may be in the user's own key store, which is another agent's;
    // a new one is not asked for.
    let mut played = Played::on(false);
    played.join_loft(&saved("Loft"));
    played.starts("ActivateConnection", JOINED, HOME_PROFILE, None);
    assert_eq!(played.wants_key(HOME_PROFILE, LET_ASK), not_here);
    assert_eq!(played.wants_key(HOME_PROFILE, LET_ASK | NEW), canceled);
}

#[test]
fn a_failed_join_gives_the_host_its_connection_back() {
    let mut played = Played::on(true);
    played.join_loft(&saved("Attic"));
    played.starts("AddAndActivateConnection2", JOINED, NEW_PROFILE, Some(HOME));
    assert_eq!(played.reports(), ["up Attic", "down"]);
    played.state(60, 8);
    assert_eq!(played.reports(), ["join failed: key"]);
    let calls = played.calls();
    let args = find(&calls, "ActivateConnection").args().unwrap();
    assert_eq!(
        (args[0].text(), args[1].text()),
        (Some(HOME_PROFILE), Some(RADIO))
    );
    assert_eq!(calls.len(), 1);
    // Where NetworkManager will not, what was tried still ends.
    let serial = calls[0].serial;
    played.refuse(serial, "org.freedesktop.NetworkManager.UnknownConnection");
    assert_eq!(played.named().0, ["DeactivateConnection"]);
}

#[test]
fn the_hosts_connection_is_gone_back_to_after_a_second_failed_join_too() {
    let member = "AddAndActivateConnection2";
    let goes_back = |played: &mut Played| {
        let calls = played.calls();
        let args = find(&calls, "ActivateConnection").args().unwrap();
        assert_eq!(args[0].text(), Some(HOME_PROFILE));
        assert_eq!(calls.len(), 1);
    };
    // The host's connection is not being made again yet as the second join starts.
    let mut played = Played::on(true);
    played.join_loft(&saved("Attic"));
    played.starts(member, JOINED, NEW_PROFILE, Some(HOME));
    played.state(60, 8);
    goes_back(&mut played);
    played.join_loft(&saved("Attic"));
    played.starts(member, LATER, NEXT_PROFILE, Some(JOINED));
    played.reports();
    played.after(Duration::from_secs(15));
    assert_eq!(played.reports(), ["join failed: timeout"]);
    goes_back(&mut played);

    // The same where the first join tried a profile of the user's own.
    let mut played = Played::on(true);
    played.join("Loft", Security::Wpa2, Key::None);
    let calls = played.calls();
    played.answer(&calls, "GetSettings", &[Arg::Groups(&saved("Loft"))]);
    played.add(LOFT_PROFILE, &profile());
    played.starts("ActivateConnection", JOINED, LOFT_PROFILE, Some(HOME));
    played.state(60, 8);
    goes_back(&mut played);
    played.remove(LOFT_PROFILE, PROFILE);
    played.join_loft(&saved("Attic"));
    played.starts(member, LATER, NEXT_PROFILE, Some(JOINED));
    played.state(60, 8);
    goes_back(&mut played);

    // Not once the guest has left.
    played.follower.leave();
    assert_eq!(played.named().0, ["Disconnect"]);
    played.join_loft(&saved("Attic"));
    played.starts(member, JOINED, NEW_PROFILE, Some(LATER));
    played.state(60, 8);
    assert_eq!(played.named().0, ["DeactivateConnection"]);

    // Nor once the host was connected again.
    let mut played = Played::on(true);
    played.join_loft(&saved("Attic"));
    played.starts(member, JOINED, NEW_PROFILE, Some(HOME));
    played.connects(JOINED, LOFT);
    played.change(RADIO, DEVICE, &[("ActiveConnection", Arg::Path("/"))]);
    played.state(30, 39);
    assert_eq!(played.named().0, ["Update2"]);
    played.join_loft(&saved("Attic"));
    played.starts(member, LATER, NEXT_PROFILE, None);
    played.state(60, 8);
    assert_eq!(played.named().0, ["DeactivateConnection"]);
}

#[test]
fn a_connection_made_again_is_told_as_the_hosts() {
    let mut played = Played::on(true);
    played.join_loft(&saved("Attic"));
    played.starts("AddAndActivateConnection2", JOINED, NEW_PROFILE, Some(HOME));
    played.state(120, 53);
    played.starts("ActivateConnection", LATER, HOME_PROFILE, Some(JOINED));
    played.connects(LATER, ATTIC);
    assert_eq!(
        played.reports(),
        ["up Attic", "down", "join failed: not found", "up Attic"]
    );
}

#[test]
fn the_users_own_profile_comes_first_and_then_the_guests_key() {
    let mut played = Played::on(false);
    played.join_loft(&saved("Loft"));
    let calls = played.calls();
    let args = find(&calls, "ActivateConnection").args().unwrap();
    let args: Vec<_> = args.iter().map(Value::text).collect();
    assert_eq!(args, [Some(HOME_PROFILE), Some(RADIO), Some("/")]);
    played.add(JOINED, &active(HOME_PROFILE, 1));
    played.answer(&calls, "ActivateConnection", &[Arg::Path(JOINED)]);
    played.change(RADIO, DEVICE, &[("ActiveConnection", Arg::Path(JOINED))]);
    played.state(50, 0);
    // The key is in the user's own key store, which NetworkManager asks.
    played.state(60, 0);
    played.state(50, 0);
    assert_eq!(played.reports(), [""; 0]);
    assert!(played.calls().is_empty());
    played.state(60, 8);
    let calls = played.calls();
    let args = find(&calls, "AddAndActivateConnection2").args().unwrap();
    let priority = setting(&args, "connection", "autoconnect-priority").unwrap();
    assert_eq!(priority.number(), Some(3), "level with the user's own");
    assert_eq!(played.reports(), [""; 0]);
    // The new one is refused too: the saved one's attempt ends with the join.
    let serial = calls[0].serial;
    played.refuse(serial, "org.freedesktop.NetworkManager.PermissionDenied");
    assert_eq!(played.reports(), ["join failed: other"]);
    assert_eq!(played.named().0, ["DeactivateConnection"]);
}

/// Whether the host joins by itself what the guest joined, and at which priority, where the
/// user has these profiles of its name.
#[test]
fn a_network_that_only_has_the_name_of_the_users_own_ranks_below_it() {
    let own = |priority, way: Option<&'static str>, interface| {
        let mut settings = saved("Loft");
        settings[0].1[1].1 = Arg::Int(priority);
        settings[0].1.push(("interface-name", Arg::Text(interface)));
        match way {
            Some(way) => settings[2].1[0].1 = Arg::Text(way),
            None => settings.truncate(2),
        }
        settings
    };
    let joined = |security, own: &[Groups<'static>]| {
        let mut objects = host(false);
        let (rsn, key) = match security {
            Security::Open => (0, Key::None),
            Security::Wpa3 => (WPA3, Key::Password(Secret::new(b"correct horse"))),
            _ => (WPA2, Key::Pmk(Secret::new(&[1; 32]))),
        };
        objects[2].1 = point("Loft", "02:00:00:00:0A:02", rsn);
        objects.truncate(3);
        for path in [HOME_PROFILE, LOFT_PROFILE].into_iter().take(own.len()) {
            objects.push((path, profile()));
        }
        let mut played = Played::with(YES, &objects);
        played.join("Loft", security, key);
        let calls = played.calls();
        for (call, own) in calls.iter().zip(own) {
            played.reply(call.serial, &[Arg::Groups(own)]);
        }
        let calls = if own.is_empty() {
            calls
        } else {
            played.calls()
        };
        let args = find(&calls, "AddAndActivateConnection2").args().unwrap();
        let get = |name| setting(&args, "connection", name);
        let by_itself = get("autoconnect").and_then(Value::truth);
        let priority = get("autoconnect-priority").and_then(Value::number);
        (priority.unwrap(), by_itself.unwrap_or(true))
    };
    let (open, wpa2, wpa3) = (Security::Open, Security::Wpa2, Security::Wpa3);
    // None of these profiles fits: they are of another security, or for another radio.
    let psk = Some("wpa-psk");
    let far = "wlan7";
    assert_eq!(joined(open, &[]), (0, true));
    assert_eq!(joined(open, &[own(3, psk, "")]), (0, true));
    assert_eq!(joined(open, &[own(0, psk, "")]), (-1, true));
    assert_eq!(joined(open, &[own(-999, psk, "")]), (-999, false));
    assert_eq!(joined(open, &[own(3, Some("wpa-eap"), "")]), (0, true));
    assert_eq!(joined(wpa2, &[own(3, None, "")]), (0, true));
    assert_eq!(joined(wpa2, &[own(3, Some("sae"), far)]), (0, true));
    assert_eq!(joined(wpa2, &[own(3, Some("wpa-eap"), far)]), (0, true));
    assert_eq!(joined(wpa3, &[own(3, psk, far)]), (0, true));
    assert_eq!(joined(open, &[own(3, Some("owe"), far)]), (3, true));
    assert_eq!(joined(wpa2, &[own(3, psk, far)]), (3, true));
    assert_eq!(joined(wpa2, &[own(-4, psk, far)]), (-4, true));
    let both = [own(5, psk, far), own(3, None, "")];
    assert_eq!(joined(wpa2, &both), (2, true));
    let both = [own(1, psk, far), own(3, None, "")];
    assert_eq!(joined(wpa2, &both), (1, true));
}

#[test]
fn profiles_that_do_not_fit_are_left_alone() {
    let used = |change: &dyn Fn(&mut Groups<'static>)| {
        let mut settings = saved("Loft");
        change(&mut settings);
        let mut played = Played::on(false);
        played.join_loft(&settings);
        played.named().0 == ["ActivateConnection"]
    };
    assert!(used(&|_| {}));
    assert!(used(&|s| s[1]
        .1
        .push(("mac-address", Arg::Bytes(&[2, 0, 0, 0, 0, 1])))));
    assert!(!used(&|s| s[1]
        .1
        .push(("mac-address", Arg::Bytes(&[2, 0, 0, 0, 0, 9])))));
    assert!(!used(&|s| s[0]
        .1
        .push(("interface-name", Arg::Text("wlan7")))));
    assert!(!used(&|s| s[1].1[1].1 = Arg::Text("ap")), "a hotspot");
    assert!(!used(&|s| s.truncate(2)), "an open one of that name");

    let mut settings = saved("Loft");
    settings[1]
        .1
        .push(("bssid", Arg::Bytes(&[2, 0, 0, 0, 10, 9])));
    let mut played = Played::on(false);
    let join = Join {
        name: Name::new(b"Loft").unwrap(),
        bssid: Some([2, 0, 0, 0, 10, 2]),
        security: Security::Wpa2,
        key: Key::Pmk(Secret::new(&[1; 32])),
    };
    played.follower.join(join, played.now);
    let calls = played.calls();
    played.answer(&calls, "GetSettings", &[Arg::Groups(&settings)]);
    assert_eq!(played.named().0, ["AddAndActivateConnection2"]);
}

#[test]
fn a_join_of_the_hosts_own_network_leaves_its_connection_alone() {
    let mut played = Played::on(true);
    played.join("Attic", Security::Wpa2, Key::Pmk(Secret::new(&[9; 32])));
    assert_eq!(played.reports(), ["up Attic", "up Attic"]);
    assert!(played.calls().is_empty());
}

#[test]
fn a_connection_is_not_given_up_for_what_cannot_be_joined() {
    let mut played = Played::on(true);
    played.reports();
    let key = || Key::Pmk(Secret::new(&[9; 32]));
    played.join("Shed", Security::Wpa2, key());
    assert_eq!(played.reports(), ["join failed: not found"]);
    assert!(played.calls().is_empty());

    let password = Key::Password(Secret::new(b"correct horse"));
    played.join("Loft", Security::Wpa3, password);
    let calls = played.calls();
    played.answer(&calls, "GetSettings", &[Arg::Groups(&saved("Attic"))]);
    assert_eq!(played.reports(), ["join failed: security"], "Loft is WPA2");
    assert!(played.calls().is_empty());

    // Where there is nothing to lose, NetworkManager looks for it.
    let mut played = Played::on(false);
    played.join("Shed", Security::Wpa2, key());
    let calls = played.calls();
    played.answer(&calls, "GetSettings", &[Arg::Groups(&saved("Attic"))]);
    assert_eq!(played.named().0, ["AddAndActivateConnection2"]);
}

/// NetworkManager may never say how a join ends, nor answer the call at all: the guest has its
/// answer before macOS gives up, and what is tried ends later.
#[test]
fn a_join_without_an_end_is_over_in_time() {
    for (on, within) in [(false, 28), (true, 15)] {
        let mut played = Played::on(on);
        played.join_loft(&saved("Attic"));
        let old = on.then_some(HOME);
        played.starts("AddAndActivateConnection2", JOINED, NEW_PROFILE, old);
        played.reports();
        played.after(Duration::from_secs(7));
        assert_eq!(played.reports(), [""; 0]);
        played.after(Duration::from_secs(1));
        assert_eq!(played.reports(), ["join late"]);
        played.after(Duration::from_secs(within - 9));
        assert!(played.reports().is_empty() && played.calls().is_empty());
        played.after(Duration::from_secs(1));
        assert_eq!(played.reports(), ["join failed: timeout"]);
        let back = if on {
            "ActivateConnection"
        } else {
            "DeactivateConnection"
        };
        assert_eq!(played.named().0, [back]);
    }
}

/// The guest scans on, and joins another network, while NetworkManager has not answered the call.
#[test]
fn a_join_nobody_answers_holds_nothing_up() {
    let mut played = Played::on(false);
    played.join_loft(&saved("Attic"));
    let unanswered = played.calls();
    played.after(Duration::from_secs(8));
    assert_eq!(played.reports(), ["join late"]);
    let now = played.now;
    played.follower.scan(None, now);
    let calls = played.calls();
    let serial = find(&calls, "RequestScan").serial;
    played.refuse(serial, "org.freedesktop.NetworkManager.Device.NotAllowed");
    assert_eq!(played.reports(), ["heard Attic Loft"], "what is known");
    played.join("Attic", Security::Wpa2, Key::Pmk(Secret::new(&[1; 32])));
    let args = [Arg::Path(NEXT_PROFILE), Arg::Path(LATER), Arg::Map(&[])];
    played.answer(&unanswered, "AddAndActivateConnection2", &args);
    let calls = played.calls();
    find(&calls, "GetSettings");
    let ended = find(&calls, "DeactivateConnection").args().unwrap();
    assert_eq!(ended[0].text(), Some(LATER), "what comes of the first");
}

/// By a slow radio the key is still being checked: the guest is not kept, and the connection comes
/// up all the same.
#[test]
fn a_late_join_goes_on() {
    let waits = || {
        let mut played = Played::on(false);
        played.join_loft(&saved("Attic"));
        played.starts("AddAndActivateConnection2", JOINED, NEW_PROFILE, None);
        played.after(Duration::from_secs(8));
        assert_eq!(played.reports(), ["join late"]);
        assert!(played.calls().is_empty());
        played
    };
    let mut played = waits();
    played.after(Duration::from_secs(4));
    played.associates(LOFT);
    assert_eq!(played.reports(), ["up Loft"]);
    // A wrong key is told as soon as NetworkManager says so.
    let mut played = waits();
    played.after(Duration::from_secs(1));
    played.state(60, 8);
    assert_eq!(played.reports(), ["join failed: key"]);
    assert_eq!(played.named().0, ["DeactivateConnection"]);

    // macOS asks again by itself: that is the same join, and it has as long again.
    let mut played = waits();
    let key = || Key::Pmk(Secret::new(&[0xab; 32]));
    played.join("Loft", Security::Wpa2, key());
    assert!(played.calls().is_empty());
    played.after(Duration::from_secs(8));
    assert_eq!(played.reports(), ["join late"]);
    played.after(Duration::from_secs(12));
    assert_eq!(
        played.reports(),
        ["join failed: timeout"],
        "28 s from its start"
    );
    assert_eq!(played.named().0, ["DeactivateConnection"]);

    // Another key or network is another join, at once.
    let mut played = waits();
    played.join("Loft", Security::Wpa2, Key::Pmk(Secret::new(&[1; 32])));
    assert_eq!(played.named().0[0], "DeactivateConnection");
    // And one that is given up connects the host no more.
    let mut played = waits();
    played.follower.give_up_join();
    assert_eq!(played.named().0, ["DeactivateConnection"]);
}

#[test]
fn a_join_is_told_as_the_network_lets_the_host_in() {
    let mut played = Played::on(false);
    played.join_loft(&saved("Attic"));
    played.starts("AddAndActivateConnection2", JOINED, NEW_PROFILE, None);
    played.associates(LOFT);
    assert_eq!(played.reports(), ["up Loft"]);
    // The host's DHCP takes its time, longer than any bound on a join.
    played.after(Duration::from_secs(40));
    assert_eq!(played.reports(), ["quality -52 dBm 433300 kbit/s"]);
    assert!(played.calls().is_empty(), "saved only once it stands");
    played.state(100, 0);
    assert_eq!(played.reports(), [""; 0]);
    assert_eq!(played.named().0, ["Update2"]);
    played.state(120, 5);
    assert_eq!(played.reports(), ["down"]);
    assert!(
        played.calls().is_empty(),
        "NetworkManager goes on by itself"
    );
}

/// macOS joins a network again at once where the link ends, and later each time a join fails.
#[test]
fn a_network_without_addresses_is_told_as_up_once() {
    let member = "AddAndActivateConnection2";
    let mut played = Played::on(true);
    played.join_loft(&saved("Attic"));
    played.starts(member, JOINED, NEW_PROFILE, Some(HOME));
    played.associates(LOFT);
    assert_eq!(played.reports(), ["up Attic", "down", "up Loft"]);
    played.state(120, 5);
    assert_eq!(played.reports(), ["down"], "and no failed join");
    let calls = played.calls();
    let args = find(&calls, "ActivateConnection").args().unwrap();
    assert_eq!(args[0].text(), Some(HOME_PROFILE), "back where it was");
    assert_eq!(calls.len(), 1, "and nothing is saved");

    played.join_loft(&saved("Attic"));
    played.starts(member, LATER, NEXT_PROFILE, Some(JOINED));
    played.associates(LOFT);
    assert_eq!(played.reports(), [""; 0]);
    played.after(Duration::from_secs(8));
    assert_eq!(played.reports(), ["join late"]);
    played.after(Duration::from_secs(7));
    assert_eq!(played.reports(), ["join failed: timeout"]);
    let calls = played.calls();
    let args = find(&calls, "ActivateConnection").args().unwrap();
    assert_eq!(args[0].text(), Some(HOME_PROFILE));

    // Once the host has an address there, the network is like any other.
    played.join_loft(&saved("Attic"));
    played.starts(member, JOINED, NEW_PROFILE, Some(LATER));
    played.connects(JOINED, LOFT);
    assert_eq!(played.reports(), ["up Loft"]);
    played.change(RADIO, DEVICE, &[("ActiveConnection", Arg::Path("/"))]);
    played.state(30, 39);
    played.calls();
    played.join_loft(&saved("Attic"));
    played.starts(member, LATER, NEXT_PROFILE, None);
    played.associates(LOFT);
    assert_eq!(played.reports(), ["down", "up Loft"]);
}

#[test]
fn leaving_while_the_host_waits_for_an_address_ends_the_connection() {
    let member = "AddAndActivateConnection2";
    let mut played = Played::on(false);
    played.join_loft(&saved("Attic"));
    played.starts(member, JOINED, NEW_PROFILE, None);
    played.associates(LOFT);
    played.follower.leave();
    assert_eq!(played.named().0, ["Disconnect"]);
    played.state(110, 39);
    played.change(RADIO, DEVICE, &[("ActiveConnection", Arg::Path("/"))]);
    played.state(30, 39);
    played.remove(JOINED, ACTIVE);
    assert_eq!(played.reports(), ["up Loft", "down"]);
    assert!(played.calls().is_empty(), "nothing is saved");
    // That was the guest's doing, not the network's.
    played.join_loft(&saved("Attic"));
    played.starts(member, LATER, NEXT_PROFILE, None);
    played.associates(LOFT);
    assert_eq!(played.reports(), ["up Loft"]);
}

#[test]
fn a_join_in_place_of_one_without_an_address_yet_goes_back_past_it() {
    let shed = "/org/freedesktop/NetworkManager/AccessPoint/3";
    let mut played = Played::on(true);
    played.add(shed, &point("Shed", "02:00:00:00:0A:03", WPA2));
    let points = [("AccessPoints", Arg::Paths(&[ATTIC, LOFT, shed]))];
    played.change(RADIO, WIRELESS, &points);
    played.join("Loft", Security::Wpa2, Key::None);
    let calls = played.calls();
    played.answer(&calls, "GetSettings", &[Arg::Groups(&saved("Loft"))]);
    played.add(LOFT_PROFILE, &profile());
    played.starts("ActivateConnection", JOINED, LOFT_PROFILE, Some(HOME));
    played.associates(LOFT);
    played.remove(LOFT_PROFILE, PROFILE);
    played.join("Shed", Security::Wpa2, Key::Pmk(Secret::new(&[1; 32])));
    let calls = played.calls();
    played.answer(&calls, "GetSettings", &[Arg::Groups(&saved("Attic"))]);
    let member = "AddAndActivateConnection2";
    played.starts(member, LATER, NEW_PROFILE, Some(JOINED));
    played.state(60, 8);
    let told = ["up Attic", "down", "up Loft", "down", "join failed: key"];
    assert_eq!(played.reports(), told);
    let calls = played.calls();
    let args = find(&calls, "ActivateConnection").args().unwrap();
    assert_eq!(args[0].text(), Some(HOME_PROFILE));
}

#[test]
fn a_join_given_up_ends_alone() {
    // Before NetworkManager has answered.
    let mut played = Played::on(true);
    played.reports();
    played.join_loft(&saved("Attic"));
    played.follower.give_up_join();
    played.starts("AddAndActivateConnection2", JOINED, NEW_PROFILE, Some(HOME));
    assert_eq!(played.reports(), ["down"], "no failure is made up");
    let calls = played.calls();
    let args = find(&calls, "ActivateConnection").args().unwrap();
    assert_eq!(args[0].text(), Some(HOME_PROFILE));

    // After it.
    let mut played = Played::on(false);
    played.join_loft(&saved("Attic"));
    played.starts("AddAndActivateConnection2", JOINED, NEW_PROFILE, None);
    played.follower.give_up_join();
    assert_eq!(played.reports(), [""; 0]);
    assert_eq!(played.named().0, ["DeactivateConnection"]);

    // Before it has been asked for anything but the profiles.
    let mut played = Played::on(true);
    played.reports();
    played.join("Loft", Security::Wpa2, Key::Pmk(Secret::new(&[1; 32])));
    let calls = played.calls();
    played.follower.give_up_join();
    played.answer(&calls, "GetSettings", &[Arg::Groups(&saved("Attic"))]);
    assert_eq!(played.reports(), [""; 0]);
    assert!(played.calls().is_empty());
}

#[test]
fn a_join_given_up_while_its_second_key_is_tried_leaves_nothing_running() {
    let mut played = Played::on(false);
    played.join_loft(&saved("Loft"));
    played.starts("ActivateConnection", JOINED, HOME_PROFILE, None);
    played.state(60, 8);
    played.follower.give_up_join();
    let calls = played.calls();
    let serial = find(&calls, "AddAndActivateConnection2").serial;
    played.refuse(serial, "org.freedesktop.NetworkManager.PermissionDenied");
    let calls = played.calls();
    let args = find(&calls, "DeactivateConnection").args().unwrap();
    assert_eq!(args[0].text(), Some(JOINED), "the saved profile's attempt");
    assert_eq!(played.reports(), [""; 0]);
}

#[test]
fn leaving_is_the_hosts_disconnect() {
    let mut played = Played::on(true);
    played.reports();
    played.follower.leave();
    let calls = played.calls();
    assert_eq!(find(&calls, "Disconnect").head.path.as_deref(), Some(RADIO));
    assert_eq!(calls.len(), 1);
    played.answer(&calls, "Disconnect", &[]);
    played.state(110, 39);
    assert_eq!(played.reports(), ["down"]);

    let mut played = Played::on(true);
    played.reports();
    played.follower.leave();
    let calls = played.calls();
    let serial = calls[0].serial;
    played.refuse(
        serial,
        "org.freedesktop.NetworkManager.Device.PermissionDenied",
    );
    assert_eq!(played.reports(), ["up Attic"], "it is still there");
}

#[test]
fn what_the_host_does_by_itself_is_told() {
    let mut played = Played::on(false);
    played.add(HOME, &active(HOME_PROFILE, 1));
    played.change(RADIO, DEVICE, &[("ActiveConnection", Arg::Path(HOME))]);
    played.state(50, 0);
    played.associates(ATTIC);
    assert_eq!(played.reports(), [""; 0], "only once it stands");
    played.connects(HOME, ATTIC);
    assert_eq!(played.reports(), ["up Attic"]);
    // Another access point of the same connection comes without an end between.
    let far = "/org/freedesktop/NetworkManager/AccessPoint/5";
    played.add(far, &point("Attic", "02:00:00:00:0A:05", WPA2));
    played.change(RADIO, WIRELESS, &[("ActiveAccessPoint", Arg::Path("/"))]);
    assert_eq!(played.reports(), [""; 0], "none for a moment");
    let address = |text| [("HwAddress", Arg::Text(text))];
    played.change(far, POINT, &address("00:00:00:00:00:00"));
    played.change(RADIO, WIRELESS, &[("ActiveAccessPoint", Arg::Path(far))]);
    assert_eq!(played.reports(), [""; 0], "its address is not known yet");
    played.change(far, POINT, &address("02:00:00:00:0A:05"));
    assert_eq!(played.reports(), ["up Attic"]);
    played.state(110, 39);
    assert_eq!(played.reports(), ["down", "left"]);
}

/// NetworkManager's reasons as its source gives them: 39 for "Disconnect" and a connection that is
/// deactivated, 38 for one whose profile is removed, 60 for one another takes the place of.
#[test]
fn an_end_by_the_hosts_user_is_told_apart_from_a_loss() {
    let ends: [(u32, u32, &[&str]); 7] = [
        (110, 39, &["down", "left"]),
        (110, 38, &["down", "left"]),
        (110, 60, &["down", "left"]),
        (120, 53, &["down"]),
        (120, 8, &["down"]),
        (110, 37, &["down"]),
        (20, 42, &["down"]),
    ];
    for (state, reason, told) in ends {
        let mut played = Played::on(true);
        played.reports();
        played.state(state, reason);
        played.change(RADIO, DEVICE, &[("ActiveConnection", Arg::Path("/"))]);
        played.state(30, reason);
        assert_eq!(played.reports(), told, "state {state}, reason {reason}");
    }

    // One the guest has left is not, but the next one is again.
    let mut played = Played::on(true);
    played.follower.leave();
    played.state(110, 39);
    played.change(RADIO, DEVICE, &[("ActiveConnection", Arg::Path("/"))]);
    played.state(30, 39);
    played.change(RADIO, DEVICE, &[("ActiveConnection", Arg::Path(HOME))]);
    played.connects(HOME, ATTIC);
    played.state(110, 39);
    let told = ["up Attic", "down", "up Attic", "down", "left"];
    assert_eq!(played.reports(), told);
    // Nor is it where NetworkManager did not carry the leave out.
    let mut played = Played::on(true);
    played.follower.leave();
    let serial = played.calls()[0].serial;
    played.refuse(serial, "org.freedesktop.NetworkManager.Failed");
    played.reports();
    played.state(110, 39);
    assert_eq!(played.reports(), ["down", "left"]);
}

/// NetworkManager sends the state as a property first (`_set_state_full`).
#[test]
fn an_end_is_told_before_its_reason_whatever_comes_first() {
    for reason in [39, 60] {
        let mut played = Played::on(true);
        played.reports();
        let args = [Arg::Word(110), Arg::Word(100), Arg::Word(reason)];
        played.signal(RADIO, DEVICE, "StateChanged", &args);
        assert_eq!(played.reports(), ["down", "left"], "reason {reason}");
        let pair = Arg::Pair(110, reason);
        played.change(RADIO, DEVICE, &[("StateReason", pair)]);
        played.change(RADIO, DEVICE, &[("State", Arg::Word(110))]);
        assert_eq!(played.reports(), [""; 0], "reason {reason}");
    }
}

#[test]
fn a_network_the_hosts_user_chooses_is_not_taken_from_them_by_a_join() {
    let mut played = Played::on(true);
    played.reports();
    played.add(LOFT_PROFILE, &profile());
    played.add(JOINED, &active(LOFT_PROFILE, 1));
    played.state(110, 60);
    played.change(RADIO, DEVICE, &[("ActiveConnection", Arg::Path("/"))]);
    played.state(30, 60);
    played.change(RADIO, DEVICE, &[("ActiveConnection", Arg::Path(JOINED))]);
    assert_eq!(played.reports(), ["down", "left"]);
    // 60: its user is asked for the key.
    for state in [40, 50, 60, 50, 70] {
        played.state(state, 0);
        // The second time as the first.
        for _ in 0..2 {
            played.join("Attic", Security::Wpa2, Key::Pmk(Secret::new(&[1; 32])));
            assert_eq!(played.reports(), ["join failed: other"], "state {state}");
        }
    }
    assert!(played.calls().is_empty(), "the host is left alone");
    played.connects(JOINED, LOFT);
    assert_eq!(played.reports(), ["up Loft"]);
    // Then the guest may choose.
    played.join("Attic", Security::Wpa2, Key::Pmk(Secret::new(&[1; 32])));
    assert_eq!(played.named().0, ["GetSettings", "GetSettings"]);
}

#[test]
fn the_guests_own_way_from_one_network_to_another_is_not_the_hosts_users() {
    let member = "AddAndActivateConnection2";
    let mut played = Played::on(false);
    played.join_loft(&saved("Loft"));
    played.starts("ActivateConnection", JOINED, HOME_PROFILE, None);
    played.connects(JOINED, LOFT);
    for (name, point, path, old) in [("Attic", ATTIC, LATER, JOINED), ("Loft", LOFT, HOME, LATER)] {
        played.reports();
        played.join(name, Security::Wpa2, Key::Pmk(Secret::new(&[1; 32])));
        let calls = played.calls();
        for call in &calls {
            played.reply(call.serial, &[Arg::Groups(&saved("Shed"))]);
        }
        played.starts(member, path, NEW_PROFILE, Some(old));
        played.connects(path, point);
        let up = format!("up {name}");
        assert_eq!(played.reports(), ["down", up.as_str()]);
        played.calls();
    }
}

#[test]
fn a_connection_says_every_five_seconds_how_it_does() {
    let mut played = Played::on(true);
    played.reports();
    assert_eq!(
        played.follower.next(),
        Some(played.now + Duration::from_secs(5))
    );
    played.after(Duration::from_secs(5));
    // 80 % of the link is -40 dBm.
    assert_eq!(played.reports(), ["quality -40 dBm 433300 kbit/s"]);
    played.change(ATTIC, POINT, &[("Strength", Arg::Byte(50))]);
    played.change(RADIO, WIRELESS, &[("Bitrate", Arg::Word(0))]);
    assert_eq!(played.reports(), [""; 0]);
    played.after(Duration::from_secs(5));
    // One weak figure may be one weak frame.
    assert_eq!(played.reports(), ["quality -40 dBm 866700 kbit/s"]);
    played.after(Duration::from_secs(5));
    assert_eq!(played.reports(), ["quality -70 dBm 866700 kbit/s"]);

    // The access point is not heard any more, which NetworkManager says 15 s later; and here it
    // comes back.
    let flags = |flags| [("InterfaceFlags", Arg::Word(flags))];
    played.change(RADIO, DEVICE, &flags(1));
    played.after(Duration::from_secs(10));
    assert_eq!(played.reports(), [""; 0], "neither old figures nor an end");
    played.change(RADIO, DEVICE, &flags(0x1_0003));
    played.after(Duration::from_secs(5));
    assert_eq!(played.reports(), ["quality -70 dBm 866700 kbit/s"]);
    assert!(
        Played::on(false).follower.next().is_none(),
        "nothing to wake for"
    );
}

#[test]
fn network_manager_goes_and_comes_back() {
    let owner = |played: &mut Played, new: &str| {
        let args = [Arg::Text(NM), Arg::Text(OWNER), Arg::Text(new)];
        let bus = bus::BUS;
        played.signal_of(bus, "/org/freedesktop/DBus", bus, "NameOwnerChanged", &args);
    };
    let mut played = Played::on(true);
    played.join_loft(&saved("Attic"));
    played.follower.scan(None, played.now);
    played.calls();
    owner(&mut played, "");
    assert_eq!(
        played.reports(),
        ["up Attic", "scan failed", "join failed: other", "down"]
    );
    played.follower.scan(None, played.now);
    played.join("Attic", Security::Open, Key::None);
    played.follower.leave();
    assert_eq!(played.reports(), ["scan failed", "join failed: other"]);
    assert!(played.calls().is_empty());
    assert!(played.follower.next().is_none());
    owner(&mut played, OWNER);
    played.answer_all(YES, &host(true));
    assert_eq!(played.reports(), ["up Attic"]);
}

#[test]
fn of_what_a_guest_asks_without_end_the_newest_waits() {
    let mut played = Played::on(false);
    let waiting = Mutex::new(Waiting::default());
    let mut stuck = None;
    // The calls of the login that the test left without an answer.
    let login = 4;
    let loft = || Join {
        name: Name::new(b"Loft").unwrap(),
        bssid: None,
        security: Security::Wpa2,
        key: Key::Pmk(Secret::new(&[1; 32])),
    };
    for n in 0..1000 {
        let name = Name::new(format!("Shed {n}").as_bytes());
        waiting.lock().look = Some(Look::For(name));
        waiting.lock().way = Some(Way::To(loft()));
        serve(&waiting, &mut played.follower, &mut stuck, played.now);
    }
    let calls = played.calls();
    assert_eq!(calls.len(), 32 - login, "with no answer to any");
    for call in calls {
        played.reply(call.serial, &[]);
    }
    assert!(played.follower.takes_more());
    assert_eq!(played.named().0, ["AddAndActivateConnection2"]);
    serve(&waiting, &mut played.follower, &mut stuck, played.now);
    assert!(stuck.is_none());
    let (names, calls) = played.named();
    assert_eq!(names, ["RequestScan", "GetSettings"]);
    let args = calls[0].args().unwrap();
    let names = args[0].at("ssids").unwrap().list();
    assert_eq!(names[0].bytes(), Some(&b"Shed 999"[..]));
    assert!(waiting.lock().is_empty());
}

#[test]
fn what_waits_for_a_network_manager_that_never_answers_is_refused() {
    let mut played = Played::on(true);
    while played.follower.takes_more() {
        played.follower.scan(None, played.now);
        played.now += Duration::from_secs(60);
    }
    played.follower.stop_scan();
    played.calls();
    played.reports();
    let mut stuck = None;
    let waiting = Mutex::new(Waiting {
        look: Some(Look::For(None)),
        leave: false,
        way: Some(Way::To(Join {
            name: Name::new(b"Loft").unwrap(),
            bssid: None,
            security: Security::Open,
            key: Key::None,
        })),
    });
    serve(&waiting, &mut played.follower, &mut stuck, played.now);
    assert_eq!(stuck, Some(played.now + Duration::from_secs(20)));
    played.now += Duration::from_secs(19);
    serve(&waiting, &mut played.follower, &mut stuck, played.now);
    assert_eq!(played.reports(), [""; 0]);
    played.now += Duration::from_secs(1);
    serve(&waiting, &mut played.follower, &mut stuck, played.now);
    assert_eq!(played.reports(), ["scan failed", "join failed: timeout"]);
    assert!(stuck.is_none() && waiting.lock().is_empty());
    assert!(played.calls().is_empty(), "and nothing more is asked");

    // A leave is not lost.
    waiting.lock().leave();
    serve(&waiting, &mut played.follower, &mut stuck, played.now);
    played.now += Duration::from_secs(20);
    serve(&waiting, &mut played.follower, &mut stuck, played.now);
    assert_eq!(played.named().0, ["Disconnect"]);
}

#[test]
fn a_leave_that_waits_is_carried_out_before_a_later_join() {
    let loft = || Join {
        name: Name::new(b"Loft").unwrap(),
        bssid: None,
        security: Security::Open,
        key: Key::None,
    };
    let mut played = Played::on(true);
    let mut waiting = Waiting::default();
    waiting.leave();
    waiting.way = Some(Way::To(loft()));
    waiting.carry_out(&mut played.follower, played.now);
    assert_eq!(played.named().0, ["Disconnect", "GetSettings"]);

    let mut played = Played::on(true);
    let mut waiting = Waiting {
        way: Some(Way::To(loft())),
        ..Waiting::default()
    };
    waiting.leave();
    waiting.carry_out(&mut played.follower, played.now);
    assert_eq!(played.named().0, ["Disconnect"], "and the join is over");

    // What the station asks as the guest gives up a join or leaves during it.
    let waiting = Waiting {
        way: Some(Way::GiveUp),
        ..Waiting::default()
    };
    waiting.carry_out(&mut played.follower, played.now);
    assert!(played.calls().is_empty());
}

#[test]
fn nobody_but_network_manager_is_believed() {
    let mut played = Played::on(true);
    played.reports();
    let state = [("State", Arg::Word(30))];
    let args = [Arg::Text(DEVICE), Arg::Map(&state), Arg::Texts(&[])];
    played.signal_of(":1.99", RADIO, PROPERTIES, "PropertiesChanged", &args);
    let gone = [Arg::Text(NM), Arg::Text(OWNER), Arg::Text("")];
    played.signal_of(":1.99", ROOT, bus::BUS, "NameOwnerChanged", &gone);
    assert_eq!(played.reports(), [""; 0]);
}

#[test]
fn permission_taken_away_asks_the_hosts_user_nothing() {
    let mut played = Played::on(true);
    played.reports();
    let manager = "/org/freedesktop/NetworkManager";
    played.signal(manager, NM, "CheckPermissions", &[]);
    let calls = played.calls();
    let rights = [
        ("org.freedesktop.NetworkManager.network-control", "auth"),
        ("org.freedesktop.NetworkManager.wifi.scan", "auth"),
    ];
    played.answer(&calls, "GetPermissions", &[Arg::Words(&rights)]);
    played.follower.scan(None, played.now);
    played.join("Loft", Security::Wpa2, Key::Pmk(Secret::new(&[1; 32])));
    played.follower.leave();
    assert_eq!(
        played.reports(),
        ["scan failed", "join failed: other", "up Attic"]
    );
    assert!(played.calls().is_empty());
}

/// Stands in for a radio whose follower a test plays.
struct Idle;

impl Radio for Idle {
    fn scan(&mut self, _: Option<&Name>) {}
    fn stop_scan(&mut self) {}
    fn join(&mut self, _: Join) {}
    fn give_up_join(&mut self) {}
    fn leave(&mut self) {}
}

/// NetworkManager says no noise: macOS is told a usual one, or one 3 dB under a weaker signal.
#[test]
fn macos_is_told_a_noise_under_every_signal() {
    let (station, reports) = reported();
    let mut played = Played::telling(Some(reports));
    let mut objects = host(true);
    // Loft is as weak as NetworkManager says it.
    objects[2].1[0].1[9].1 = Arg::Byte(0);
    played.answer_all(YES, &objects);
    assert_eq!(noises(&station), [(-40, -95); 2], "the link");
    station.request(&scan(1, ""));
    played.follower.scan(None, played.now);
    let calls = played.calls();
    played.answer(&calls, "RequestScan", &[]);
    played.change(RADIO, WIRELESS, &[("LastScan", Arg::Long(6000))]);
    assert_eq!(noises(&station), [(-40, -95), (-100, -103)]);
    played.after(Duration::from_secs(5));
    assert_eq!(noises(&station), [(-40, -95)], "how the link does");
}

/// NetworkManager's figure of the access point the host is on, which it makes of the link's last
/// frame, and of others by what a scan heard.
#[test]
fn the_links_signal_is_told_in_every_place_and_one_weak_frame_in_none() {
    crate::test_log::start();
    let (station, reports) = reported();
    let mut played = Played::telling(Some(reports));
    played.answer_all(YES, &host(true));
    let strength = |played: &mut Played, percent: u8| {
        played.change(ATTIC, POINT, &[("Strength", Arg::Byte(percent))]);
        played.after(Duration::from_secs(5));
    };
    for percent in [60, 35, 60, 60, 35, 60] {
        strength(&mut played, percent);
    }
    let signals = |station: &Station| -> Vec<i16> {
        let told = noises(station).into_iter();
        told.map(|(signal, _)| signal).collect()
    };
    let link = [-40, -40];
    assert_eq!(signals(&station), [&link[..], &[-60; 6]].concat());
    // In the list of networks too, beside Loft's 80 %, which a scan heard.
    strength(&mut played, 35);
    station.request(&scan(1, ""));
    played.follower.scan(None, played.now);
    let calls = played.calls();
    played.answer(&calls, "RequestScan", &[]);
    played.change(RADIO, WIRELESS, &[("LastScan", Arg::Long(6000))]);
    assert_eq!(signals(&station), [-60, -60, -52]);
    // The log has it once, and again as it has changed for good.
    for _ in 0..12 {
        strength(&mut played, 40);
    }
    assert_eq!(signals(&station).last(), Some(&-80));
    let lines = crate::test_log::lines();
    let said: Vec<&String> = lines.iter().filter(|l| l.contains("signal")).collect();
    assert!(said[0].contains("is -60 dBm") && said[1].contains("is -80 dBm"));
    assert_eq!(said.len(), 2);
}

/// A link's first figure is a scan's, until NetworkManager writes the link's.
#[test]
fn a_new_links_signal_is_what_a_scan_heard_of_it() {
    let mut played = Played::on(false);
    played.join_loft(&saved("Loft"));
    played.starts("ActivateConnection", JOINED, HOME_PROFILE, None);
    played.connects(JOINED, LOFT);
    played.reports();
    // 80 % heard, and then 68 % of the link.
    let told = ["quality -52 dBm 433300 kbit/s"];
    played.after(Duration::from_secs(5));
    assert_eq!(played.reports(), told);
    played.change(LOFT, POINT, &[("Strength", Arg::Byte(68))]);
    for _ in 0..3 {
        played.after(Duration::from_secs(5));
        assert_eq!(played.reports(), told);
    }
}

/// NetworkManager on 6 GHz, and what the station's guest is told: a link's join, channel and
/// address, on 5 GHz each time.
#[test]
fn a_host_on_6_ghz_is_told_to_the_guest_on_5_ghz() {
    let guest = |on: bool| {
        let mut reports = None;
        let station = Station::new(
            || {},
            |to| {
                reports = Some(to);
                Ok(Box::new(Idle))
            },
        )
        .unwrap();
        let request = |kind: u32, id: u32, body: &[u8]| {
            let head = [kind, 16 + body.len() as u32, id, 0];
            let head = head.into_iter().flat_map(u32::to_le_bytes);
            station.request(&head.chain(body.iter().copied()).collect::<Vec<u8>>());
        };
        request(wire::RWL_REQUEST_POWER, 0, &[1, 0, 0, 0]);
        let mut played = Played::telling(reports);
        let mut six = point("Loft", "02:00:00:00:0A:06", WPA3);
        for value in &mut six[0].1 {
            match value.0 {
                "Frequency" => value.1 = Arg::Word(6135),
                "Bandwidth" => value.1 = Arg::Word(160),
                _ => {}
            }
        }
        let mut objects = host(false);
        if on {
            objects[0].1 = device("wlan0", 100, HOME, SIX);
            objects.push((HOME, active(HOME_PROFILE, 2)));
        }
        objects[0].1[1].1[4].1 = Arg::Paths(&[LOFT, SIX]);
        objects.push((SIX, six));
        played.answer_all(YES, &objects);
        (station, played)
    };
    let links = |station: &Station| -> Vec<(u8, u8, u8, u8)> {
        let event = || station.next_event(wire::RWL_EVENT_MAX as usize);
        let at = offset_of!(wire::RwlLink, network);
        std::iter::from_fn(event)
            .filter(|event| u32::from(event[0]) == wire::RWL_EVENT_LINK)
            .filter(|event| event[offset_of!(wire::RwlLink, up)] != 0)
            .map(|event| {
                (
                    event[offset_of!(wire::RwlHeader, id)],
                    event[at + offset_of!(wire::RwlNetwork, band)],
                    event[at + offset_of!(wire::RwlNetwork, channel)],
                    event[at + offset_of!(wire::RwlNetwork, bssid) + 5],
                )
            })
            .collect()
    };
    let join = |station: &Station, id: u32| {
        let mut record = vec![0; size_of::<wire::RwlJoin>()];
        let length = record.len() as u32;
        record[..4].copy_from_slice(&wire::RWL_REQUEST_JOIN.to_le_bytes());
        record[4..8].copy_from_slice(&length.to_le_bytes());
        record[8..12].copy_from_slice(&id.to_le_bytes());
        let name = offset_of!(wire::RwlJoin, ssid);
        record[name..name + 4].copy_from_slice(b"Loft");
        record[offset_of!(wire::RwlJoin, ssid_length)] = 4;
        record[offset_of!(wire::RwlJoin, security)] = wire::RWL_SECURITY_OPEN;
        record[offset_of!(wire::RwlJoin, key_kind)] = wire::RWL_KEY_NONE;
        station.request(&record);
    };
    let five = wire::RWL_BAND_5;

    // The host is there already, and a join of that name is answered by it.
    let (station, mut played) = guest(true);
    assert_eq!(links(&station), [(0, five, 36, 6)]);
    join(&station, 3);
    assert_eq!(links(&station), [(3, five, 36, 6)]);
    // It moves to 5 GHz and back: one link each time.
    for (path, address) in [(LOFT, 2), (SIX, 6)] {
        let on = [("ActiveAccessPoint", Arg::Path(path))];
        played.change(RADIO, WIRELESS, &on);
        assert_eq!(links(&station), [(0, five, 36, address)]);
        played.change(path, POINT, &[("Strength", Arg::Byte(50))]);
        assert_eq!(links(&station), []);
    }

    // The guest's join leads there.
    let (station, mut played) = guest(false);
    join(&station, 4);
    played.join_loft(&saved("Attic"));
    played.starts("AddAndActivateConnection2", JOINED, NEW_PROFILE, None);
    played.connects(JOINED, SIX);
    assert_eq!(links(&station), [(4, five, 36, 6)]);
}

#[test]
fn a_hotspot_of_the_hosts_own_is_no_connection_and_is_left_alone() {
    let mut objects = host(true);
    objects[0].1[1].1[0].1 = Arg::Word(3);
    let mut played = Played::with(YES, &objects);
    played.follower.scan(None, played.now);
    played.join("Loft", Security::Wpa2, Key::Pmk(Secret::new(&[1; 32])));
    played.follower.leave();
    assert_eq!(played.reports(), ["scan failed", "join failed: other"]);
    assert!(played.calls().is_empty());
}

#[test]
fn of_two_radios_the_connected_one_and_then_the_other() {
    let mut objects = host(true);
    objects[0].1 = device("wlan0", 30, "/", "/");
    objects.push((SECOND, device("wlan1", 100, HOME, ATTIC)));
    let mut played = Played::with(YES, &objects);
    assert_eq!(played.reports(), ["up Attic"]);
    played.remove(SECOND, DEVICE);
    played.remove(SECOND, WIRELESS);
    assert_eq!(played.reports(), ["down"]);
    played.follower.scan(None, played.now);
    let calls = played.calls();
    assert_eq!(
        find(&calls, "RequestScan").head.path.as_deref(),
        Some(RADIO)
    );
    // Of two idle ones the first by number, not by its text ("12" before "3").
    objects.pop();
    objects.push((SECOND, device("wlan1", 30, "/", "/")));
    let mut played = Played::with(YES, &objects);
    played.follower.scan(None, played.now);
    let calls = played.calls();
    assert_eq!(
        find(&calls, "RequestScan").head.path.as_deref(),
        Some(RADIO)
    );
}

#[test]
fn no_name_or_key_is_logged() {
    crate::test_log::start();
    let mut played = Played::on(true);
    played.join_loft(&saved("Loft"));
    let calls = played.calls();
    played.refuse(
        calls[0].serial,
        "org.freedesktop.NetworkManager.UnknownDevice",
    );
    let calls = played.calls();
    played.refuse(calls[0].serial, "org.freedesktop.NetworkManager.Failed");
    let lines = crate::test_log::lines();
    assert_eq!(lines.len(), 2);
    for line in lines {
        assert!(line.contains("org.freedesktop.NetworkManager."));
        assert!(!line.contains("Attic") && !line.contains("Loft") && !line.contains("abab"));
    }
}

/// A place for a socket, removed with it.
struct Place(PathBuf);

impl Place {
    fn new(name: &str) -> Place {
        let name = format!("reims-nm-{}-{name}", std::process::id());
        let place = crate::test_socket::path(&name);
        std::fs::create_dir(&place).unwrap();
        Place(place)
    }
}

impl Drop for Place {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A bus at `path` with a NetworkManager whose radio is on Attic, for one connection: what it
/// was called for, in order, once that ends.
fn played_bus(path: &Path) -> Receiver<Vec<String>> {
    use std::io::{BufRead, BufReader};
    let listener = UnixListener::bind(path).unwrap();
    let (done, names) = mpsc::channel();
    thread("played-bus", move || {
        let (stream, _) = listener.accept().unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        let mut login = BufReader::new(stream.try_clone().unwrap());
        for expected in ["\0AUTH EXTERNAL\r\n", "DATA\r\n", "BEGIN\r\n"] {
            let mut line = String::new();
            login.read_line(&mut line).unwrap();
            assert_eq!(line, expected);
        }
        let mut says = stream;
        says.write_all(b"DATA\r\nOK 0123456789abcdef0123456789abcdef\r\n")
            .unwrap();
        let mut asked = Incoming::of(login);
        let mut names = Vec::new();
        let objects = host(true);
        let objects: Vec<_> = objects.iter().map(|(p, g)| (*p, Arg::Groups(g))).collect();
        let rights = [("org.freedesktop.NetworkManager.network-control", "yes")];
        while let Ok(call) = asked.next() {
            let member = call.head.member.clone().unwrap();
            let args = match member.as_str() {
                "GetPermissions" => vec![Arg::Words(&rights)],
                "GetManagedObjects" => vec![Arg::Objects(&objects)],
                _ => Vec::new(),
            };
            let head = Head {
                reply: Some(call.serial),
                sender: Some(OWNER.into()),
                ..Head::default()
            };
            let reply = bus::write(bus::RETURN, 1, &head, &args);
            // Nobody waits for the answer to what the radio asks last.
            let _ = says.write_all(reply.bytes());
            names.push(member);
        }
        done.send(names).unwrap();
    })
    .unwrap();
    names
}

/// The radio's own threads, from the login on: the test is the bus and NetworkManager.
#[test]
fn it_logs_in_runs_and_ends_with_its_handle() {
    let place = Place::new("whole");
    let path = place.0.join("bus");
    let names = played_bus(&path);
    let (to, reported) = mpsc::channel();
    let reports: Reports = Arc::new(move |report| to.send(show(&report)).unwrap_or(()));
    let mut radio = NetworkManager::on(path, reports, Files::default(), false).unwrap();
    assert_eq!(reported.try_recv().as_deref(), Ok("up Attic"));
    // With no join there is nothing to give up.
    radio.give_up_join();
    radio.leave();
    drop(radio);
    let names = names.recv_timeout(Duration::from_secs(20)).unwrap();
    assert_eq!(names[names.len() - 2..], ["Register", "Disconnect"]);
    // Its end hangs up and drops the way to report.
    assert!(reported.recv_timeout(Duration::from_secs(10)).is_err());
}

/// The station over the radio: what the guest does to a connection of the host's own reaches no
/// NetworkManager.
#[test]
fn nothing_the_guest_does_ends_the_hosts_own_connection() {
    let place = Place::new("station");
    let path = place.0.join("bus");
    let names = played_bus(&path);
    let started = |reports| NetworkManager::on(path, reports, Files::default(), false);
    let station = Station::new(|| {}, started).unwrap();
    let request = |kind: u32, body: &[u8]| {
        let head = [kind, 16 + body.len() as u32, 0, 0];
        let head = head.into_iter().flat_map(u32::to_le_bytes);
        station.request(&head.chain(body.iter().copied()).collect::<Vec<u8>>());
    };
    let kinds = || {
        let event = || station.next_event(wire::RWL_EVENT_MAX as usize);
        std::iter::from_fn(event)
            .map(|event| event[0])
            .collect::<Vec<u8>>()
    };
    let link = wire::RWL_EVENT_LINK as u8;
    let (on, off) = (1u32.to_le_bytes(), 0u32.to_le_bytes());
    request(wire::RWL_REQUEST_POWER, &on);
    assert_eq!(kinds(), [link], "it is up");
    request(wire::RWL_REQUEST_LEAVE, &[]);
    assert_eq!(kinds(), [link], "and down");
    request(wire::RWL_REQUEST_POWER, &off);
    request(wire::RWL_REQUEST_POWER, &on);
    assert_eq!(kinds(), [link]);
    request(wire::RWL_REQUEST_LEAVE, &[]);
    std::thread::sleep(Duration::from_millis(2500));
    kinds();
    station.reset();
    drop(station);
    let names = names.recv_timeout(Duration::from_secs(20)).unwrap();
    assert_eq!(names.last().map(String::as_str), Some("Register"));
}

#[test]
fn a_bus_that_is_not_there_or_does_not_answer_is_no_hang() {
    let place = Place::new("silent");
    let path = place.0.join("bus");
    let start = |path: &Path| {
        let error = NetworkManager::on(path.into(), Arc::new(|_| {}), Files::default(), false)
            .err()
            .unwrap();
        *error.get_ref().unwrap().downcast_ref::<Refusal>().unwrap()
    };
    assert_eq!(start(&path), Refusal::NoBus);
    let _listener = UnixListener::bind(&path).unwrap();
    let began = now();
    assert_eq!(start(&path), Refusal::NoBus);
    assert!(began.elapsed() < Duration::from_secs(10));
}

/// The login and the messages against dbus-daemon, a bus of the test's own with nothing on it.
#[test]
#[ignore = "runs the host's dbus-daemon, on a bus of its own"]
fn a_real_bus_takes_the_login_and_the_calls() {
    let place = Place::new("daemon");
    let path = place.0.join("bus");
    let mut daemon = std::process::Command::new("dbus-daemon")
        .args(["--session", "--nofork", "--nopidfile"])
        .arg(format!("--address=unix:path={}", path.display()))
        .spawn()
        .unwrap();
    let until = now() + Duration::from_secs(10);
    while !path.exists() && now() < until {
        std::thread::sleep(Duration::from_millis(20));
    }
    let started = NetworkManager::on(path, Arc::new(|_| {}), Files::default(), false);
    daemon.kill().unwrap();
    daemon.wait().unwrap();
    let error = started.err().unwrap();
    let refusal = error.get_ref().and_then(|e| e.downcast_ref::<Refusal>());
    assert_eq!(refusal, Some(&Refusal::NoNetworkManager));
}

/// What the host's own NetworkManager says, read alone: nothing is scanned, joined or changed,
/// and nothing of it but whether the radio could start is printed.
#[test]
#[ignore = "reads the host's NetworkManager"]
fn the_hosts_network_manager_is_read() {
    let mut follower = Follower::new(Arc::new(|_| {}), Files::default(), user(), true);
    let read = connect(Path::new(SYSTEM_BUS), &mut follower);
    assert!(read.is_ok());
    println!("the radio: {:?}", follower.ready());
    assert!(follower.ready() != Some(Err(Refusal::NoNetworkManager)));
}
