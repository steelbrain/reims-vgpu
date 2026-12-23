//! The radio on two real hosts, by hand (the ignored tests here): one host's idle Wi-Fi is the
//! access point of a made-up network, and another's joins it. Each needs NetworkManager's network
//! control: the user has it where they are at the host's own seat, and else root runs it.
//!
//! What they make takes no routes and no IPv4 address, is never on disk or connected by itself,
//! and is bound to this process's own connection to the bus: NetworkManager ends it and drops it
//! as the process ends, however it ends. Only [`a_station_goes_back`] makes a profile that
//! outlives its connection, in memory, which it deletes at each of its ends but a kill of its
//! own; whoever started it chose the profile's UUID, and deletes it then.
//!
//! Standard input gives one line: the networks' master key in 64 hex digits, the seconds an
//! access point stays once a station has come, the seconds after which the process ends by
//! itself, the kept profile's UUID, and the made-up networks' names. Whoever started it then
//! holds the input open: the process ends as it closes. Nothing of any other network is printed.

use std::io::{Read, Write};
use std::sync::Arc;

use parking_lot::Mutex;

use super::super::super::{JoinFailure, Key, Report, Secret, Security};
use super::super::bus::{Arg, Head, Value};
use super::super::*;

const NM: &str = "org.freedesktop.NetworkManager";
const NM_PATH: &str = "/org/freedesktop/NetworkManager";
const DEVICE: &str = "org.freedesktop.NetworkManager.Device";
const ACTIVE: &str = "org.freedesktop.NetworkManager.Connection.Active";
const PROPERTIES: &str = "org.freedesktop.DBus.Properties";
const PROFILE: &str = "org.freedesktop.NetworkManager.Settings.Connection";
const SETTINGS: &str = "org.freedesktop.NetworkManager.Settings";
const SETTINGS_PATH: &str = "/org/freedesktop/NetworkManager/Settings";

/// Two jobs start their sides of a trial within this time of each other.
const MEET: Duration = Duration::from_secs(480);

struct Given {
    key: String,
    hold: Duration,
    uuid: String,
    names: Vec<String>,
}

fn say(what: &str) {
    println!("TRIAL {what}");
}

/// What standard input says. From here on the process ends after its time, and as nobody holds
/// its standard input any more.
fn given() -> Given {
    let mut line = String::new();
    std::io::stdin().read_line(&mut line).unwrap();
    let mut words = line.split_whitespace().map(str::to_owned);
    let mut word = || {
        words
            .next()
            .expect("a key, a hold, a time, a UUID and names")
    };
    let key = word();
    let [hold, time] = [word(), word()].map(|word| Duration::from_secs(word.parse().unwrap()));
    let uuid = word();
    let names: Vec<String> = words.collect();
    assert!(!names.is_empty(), "no name");
    let ours = uuid.clone();
    let end = move |why: &str, code: i32| {
        say(why);
        let (done, swept) = mpsc::channel();
        let ours = ours.clone();
        let sweeping = thread("trial-sweep", move || {
            sweep(&ours);
            let _ = done.send(());
        });
        // However that goes, the process ends.
        let _ = sweeping.map(|()| swept.recv_timeout(Duration::from_secs(20)));
        std::process::exit(code);
    };
    let over = end.clone();
    thread("trial-time", move || {
        std::thread::sleep(time);
        over("its time is over", 3);
    })
    .unwrap();
    thread("trial-hold", move || {
        let mut rest = Vec::new();
        let _ = std::io::stdin().read_to_end(&mut rest);
        end("let go", 4);
    })
    .unwrap();
    Given {
        key,
        hold,
        uuid,
        names,
    }
}

/// Deletes the kept profile where there is one, which ends its connection too.
fn sweep(uuid: &str) {
    let mut caller = Caller::new();
    let args = [Arg::Text(uuid)];
    let kept = caller.ask(NM, SETTINGS_PATH, SETTINGS, "GetConnectionByUuid", &args);
    if let Ok(kept) = kept {
        caller.call(kept[0].text().unwrap(), PROFILE, "Delete", &[]);
    }
}

/// Says each state the radio goes through, by NetworkManager's numbers, and its reason: 60 is
/// where NetworkManager asks for a key. And as the kernel has the link or loses it.
fn watch(radio: &str) {
    let mut caller = Caller::new();
    for (interface, member) in [(DEVICE, "StateChanged"), (PROPERTIES, "PropertiesChanged")] {
        let rule =
            format!("type='signal',interface='{interface}',member='{member}',path='{radio}'");
        let args = [Arg::Text(&rule)];
        let root = "/org/freedesktop/DBus";
        let watching = caller.ask(bus::BUS, root, bus::BUS, "AddMatch", &args);
        watching.unwrap();
    }
    caller.incoming.wait(None).unwrap();
    let began = now();
    let mut linked = None;
    thread("trial-watch", move || {
        while let Ok(message) = caller.incoming.next() {
            let at = began.elapsed().as_millis();
            let args = message.args().unwrap_or_default();
            match &args[..] {
                [Value::Number(state), _, Value::Number(reason)]
                    if message.head.member.as_deref() == Some("StateChanged") =>
                {
                    say(&format!("  at {at} ms state {state}, reason {reason}"));
                }
                [_, changed, _] => {
                    let flags = changed.at("InterfaceFlags").and_then(Value::number);
                    let link = flags.map(|flags| flags & 2 != 0);
                    if link.is_some() && link != linked {
                        linked = link;
                        say(&format!("  at {at} ms the link is there: {}", link == Some(true)));
                    }
                }
                _ => {}
            }
        }
    })
    .unwrap();
}

/// Whom the trial's own profiles belong to: nobody where root runs it.
fn owner() -> Option<String> {
    user().map(|user| format!("user:{user}:"))
}

/// [`sweep`], however the test ends.
struct Swept(String);

impl Drop for Swept {
    fn drop(&mut self) {
        sweep(&self.0);
    }
}

/// Calls NetworkManager and waits for the answers.
struct Caller {
    bus: UnixStream,
    incoming: Incoming,
    serial: u32,
}

impl Caller {
    fn new() -> Caller {
        let (bus, incoming) = bus::open(Path::new(SYSTEM_BUS), BUS_WITHIN).unwrap();
        incoming.wait(Some(Duration::from_secs(10))).unwrap();
        let mut caller = Caller {
            bus,
            incoming,
            serial: 0,
        };
        let hello = caller.ask(bus::BUS, "/org/freedesktop/DBus", bus::BUS, "Hello", &[]);
        hello.unwrap();
        caller
    }

    fn call(&mut self, path: &str, interface: &str, member: &str, args: &[Arg<'_>]) -> Vec<Value> {
        let answer = self.ask(NM, path, interface, member, args);
        answer.unwrap_or_else(|error| panic!("{member}: {error}"))
    }

    /// The answer, or the name of the error.
    fn ask(
        &mut self,
        to: &str,
        path: &str,
        interface: &str,
        member: &str,
        args: &[Arg<'_>],
    ) -> Result<Vec<Value>, String> {
        self.serial += 1;
        let head = Head {
            path: Some(path.into()),
            interface: Some(interface.into()),
            member: Some(member.into()),
            destination: Some(to.into()),
            ..Head::default()
        };
        let message = bus::write(bus::CALL, self.serial, &head, args);
        self.bus.write_all(message.bytes()).unwrap();
        loop {
            let answer = self.incoming.next().unwrap();
            if answer.head.reply == Some(self.serial) {
                if answer.kind != bus::RETURN {
                    return Err(answer.head.error.unwrap_or_default());
                }
                return Ok(answer.args().unwrap());
            }
        }
    }

    fn property(&mut self, path: &str, interface: &str, name: &str) -> Value {
        let args = [Arg::Text(interface), Arg::Text(name)];
        self.call(path, PROPERTIES, "Get", &args).remove(0)
    }

    fn objects(&mut self) -> Vec<(String, Value)> {
        let manager = "org.freedesktop.DBus.ObjectManager";
        let all = self.call("/org/freedesktop", manager, "GetManagedObjects", &[]);
        all.into_iter().next().unwrap().entries().collect()
    }

    /// The one idle Wi-Fi radio, and how many profiles there are.
    fn idle(&mut self) -> (String, usize) {
        let objects = self.objects();
        let number = |object: &Value, name| object.at(DEVICE)?.at(name)?.number();
        let radio = objects.iter().find(|(_, object)| {
            number(object, "DeviceType") == Some(2) && number(object, "State") == Some(30)
        });
        let profiles = objects
            .iter()
            .filter(|(_, object)| object.at(PROFILE).is_some());
        (radio.expect("an idle radio").0.clone(), profiles.count())
    }
}

#[test]
#[ignore = "makes the host's idle Wi-Fi an access point"]
fn an_access_point() {
    let Given {
        key, hold, names, ..
    } = given();
    let name = &names[0];
    let mut caller = Caller::new();
    let (radio, _) = caller.idle();
    let interface = caller.property(&radio, DEVICE, "Interface");
    let counter = format!(
        "/sys/class/net/{}/statistics/rx_packets",
        interface.text().unwrap()
    );
    let received = || -> u64 {
        let text = std::fs::read_to_string(&counter).unwrap();
        text.trim().parse().unwrap()
    };
    let owner = owner();
    let owner: Vec<&str> = owner.iter().map(String::as_str).collect();
    let settings = [
        (
            "connection",
            vec![
                ("type", Arg::Text("802-11-wireless")),
                ("autoconnect", Arg::Bool(false)),
                ("permissions", Arg::Texts(&owner)),
            ],
        ),
        (
            "802-11-wireless",
            vec![
                ("ssid", Arg::Bytes(name.as_bytes())),
                ("mode", Arg::Text("ap")),
                ("band", Arg::Text("bg")),
                ("channel", Arg::Word(6)),
            ],
        ),
        (
            "802-11-wireless-security",
            vec![
                ("key-mgmt", Arg::Text("wpa-psk")),
                ("proto", Arg::Texts(&["rsn"])),
                ("pairwise", Arg::Texts(&["ccmp"])),
                ("group", Arg::Texts(&["ccmp"])),
                ("psk", Arg::Text(&key)),
            ],
        ),
        (
            "ipv4",
            vec![
                ("method", Arg::Text("disabled")),
                ("never-default", Arg::Bool(true)),
            ],
        ),
        (
            "ipv6",
            vec![
                ("method", Arg::Text("link-local")),
                ("never-default", Arg::Bool(true)),
            ],
        ),
    ];
    let options = [
        ("persist", Arg::Text("volatile")),
        ("bind-activation", Arg::Text("dbus-client")),
    ];
    let args = [
        Arg::Groups(&settings),
        Arg::Path(&radio),
        Arg::Path("/"),
        Arg::Map(&options),
    ];
    let made = caller.call(NM_PATH, NM, "AddAndActivateConnection2", &args);
    let active = made[1].text().unwrap().to_owned();
    let until = now() + Duration::from_secs(40);
    while caller.property(&active, ACTIVE, "State").number() != Some(2) {
        assert!(now() < until, "no access point in 40 s");
        std::thread::sleep(Duration::from_millis(500));
    }
    say("the access point is up");
    // A station that is let in says so to the IPv6 routers and neighbours there might be.
    let (none, until) = (received(), now() + MEET);
    while received() == none {
        assert!(now() < until, "no station came");
        std::thread::sleep(Duration::from_secs(1));
    }
    say("a station came");
    std::thread::sleep(hold);
    // The end of this process ends it; asking says that NetworkManager takes that.
    caller.call(NM_PATH, NM, "DeactivateConnection", &[Arg::Path(&active)]);
    say("the access point is down");
}

struct Station {
    radio: Box<dyn Radio>,
    reported: Receiver<Report>,
}

impl Station {
    fn new() -> Station {
        let (to, reported) = mpsc::channel();
        let to = Mutex::new(to);
        let reports: Reports = Arc::new(move |report| to.lock().send(report).unwrap_or(()));
        let radio = NetworkManager::on(SYSTEM_BUS.into(), reports, true).unwrap();
        say("the radio started");
        Station { radio, reported }
    }

    /// Scans until the network `name` is heard.
    fn find(&mut self, name: &str) {
        let ours = Name::new(name.as_bytes()).unwrap();
        let until = now() + MEET;
        let heard = loop {
            assert!(now() < until, "the network is not heard");
            self.radio.scan(Some(&ours));
            let networks = self.wait(25, "a scan ended", |report| match report {
                Report::Networks(networks) => Some(networks),
                Report::ScanFailed => panic!("the scan failed"),
                _ => None,
            });
            if let Some(heard) = networks.into_iter().find(|network| network.name == ours) {
                break heard;
            }
            std::thread::sleep(Duration::from_secs(5));
        };
        say(&format!(
            "heard on channel {}, {} MHz, {} dBm, {}",
            heard.channel,
            heard.width,
            heard.signal,
            match heard.security {
                Security::Open => "open",
                Security::Wpa2 => "WPA2",
                Security::Wpa3 => "WPA3",
                Security::Wpa2Wpa3 => "WPA2 and WPA3",
            }
        ));
    }

    fn refused(&self, seconds: u64, reason: JoinFailure, what: &str) {
        self.wait(seconds, what, |report| match report {
            Report::JoinFailed(told) => {
                assert!(told == reason, "for another reason");
                Some(())
            }
            Report::Connection(Some(_)) => panic!("{what}: it joined"),
            _ => None,
        });
    }

    /// The first report that `is` takes, within `seconds`, and the milliseconds it took.
    fn wait<T>(&self, seconds: u64, what: &str, is: impl Fn(Report) -> Option<T>) -> T {
        let began = now();
        loop {
            let left = Duration::from_secs(seconds).saturating_sub(began.elapsed());
            let report = self.reported.recv_timeout(left);
            let report = report.unwrap_or_else(|_| panic!("not in {seconds} s: {what}"));
            if let Some(taken) = is(report) {
                say(&format!("{what} after {} ms", began.elapsed().as_millis()));
                return taken;
            }
        }
    }

    fn join(&mut self, name: &str, key: &[u8]) {
        self.radio.join(Join {
            name: Name::new(name.as_bytes()).unwrap(),
            bssid: None,
            security: Security::Wpa2,
            key: Key::Pmk(Secret::new(key)),
        });
    }

    fn up(&self, name: &str, seconds: u64, what: &str) {
        let ours = Name::new(name.as_bytes());
        self.wait(seconds, what, |report| match report {
            Report::Connection(Some(on)) => {
                assert!(Some(on.network.name) == ours, "another network");
                Some(())
            }
            Report::JoinFailed(_) => panic!("{what}: the join failed"),
            _ => None,
        });
    }

    fn down(&self, seconds: u64, what: &str) {
        self.wait(seconds, what, |report| {
            matches!(report, Report::Connection(None)).then_some(())
        });
    }
}

/// The master key's bytes, and one that is wrong.
fn keys(key: &str) -> (Vec<u8>, Vec<u8>) {
    let byte = |at: usize| u8::from_str_radix(&key[2 * at..2 * at + 2], 16).unwrap();
    let key: Vec<u8> = (0..32).map(byte).collect();
    let mut wrong = key.clone();
    wrong[0] ^= 1;
    (key, wrong)
}

#[test]
#[ignore = "joins the trial's access point by the host's idle Wi-Fi"]
fn a_station() {
    let Given {
        key, hold, names, ..
    } = given();
    let name = &names[0];
    let (key, wrong) = keys(&key);
    let (radio, profiles) = Caller::new().idle();
    watch(&radio);
    let mut station = Station::new();
    station.find(name);

    station.join(name, &wrong);
    station.refused(29, JoinFailure::Key, "the wrong key was refused as one");
    station.join(name, &key);
    station.up(name, 29, "joined");
    for _ in 0..2 {
        station.wait(6, "a quality report", |report| match report {
            Report::Quality(quality) => {
                say(&format!(
                    "{} dBm, {} kbit/s",
                    quality.signal, quality.transmit_kbps
                ));
                Some(())
            }
            _ => None,
        });
    }
    station.join(name, &wrong);
    station.up(name, 1, "answered with the connection there is");
    station.join("reims-trial-nowhere", &key);
    station.wait(
        1,
        "a network not heard was refused",
        |report| match report {
            Report::JoinFailed(reason) => {
                assert!(reason == JoinFailure::NotFound, "for another reason");
                Some(())
            }
            Report::Connection(None) => panic!("it cost the connection"),
            _ => None,
        },
    );
    station.radio.leave();
    station.down(10, "left");
    station.join(name, &key);
    station.up(name, 29, "joined again");
    station.down(hold.as_secs() + 60, "the access point's end was told");
    drop(station);
    // NetworkManager drops the last profile as its connection ends.
    std::thread::sleep(Duration::from_secs(3));
    let (_, left) = Caller::new().idle();
    assert_eq!(left, profiles, "as many profiles as before");
    say("nothing is left");
}

/// Two access points: a join that fails costs the host its connection for a moment alone. The
/// first network is one the host knew before, by the kept profile.
#[test]
#[ignore = "joins the trial's two access points by the host's idle Wi-Fi"]
fn a_station_goes_back() {
    let Given {
        key, uuid, names, ..
    } = given();
    let [first, second] = &names[..] else {
        panic!("two names");
    };
    let mut caller = Caller::new();
    let (radio, profiles) = caller.idle();
    watch(&radio);
    let swept = Swept(uuid.clone());
    let owner = owner();
    let owner: Vec<&str> = owner.iter().map(String::as_str).collect();
    let settings = [
        (
            "connection",
            vec![
                ("permissions", Arg::Texts(&owner)),
                ("type", Arg::Text("802-11-wireless")),
                ("id", Arg::Text(first)),
                ("uuid", Arg::Text(&uuid)),
                ("autoconnect", Arg::Bool(false)),
            ],
        ),
        (
            "802-11-wireless",
            vec![("ssid", Arg::Bytes(first.as_bytes()))],
        ),
        (
            "802-11-wireless-security",
            vec![("key-mgmt", Arg::Text("wpa-psk")), ("psk", Arg::Text(&key))],
        ),
        (
            "ipv4",
            vec![
                ("method", Arg::Text("disabled")),
                ("never-default", Arg::Bool(true)),
            ],
        ),
        (
            "ipv6",
            vec![
                ("method", Arg::Text("link-local")),
                ("never-default", Arg::Bool(true)),
            ],
        ),
    ];
    // NMSettingsAddConnection2Flags.
    const IN_MEMORY: u32 = 2;
    let args = [Arg::Groups(&settings), Arg::Word(IN_MEMORY), Arg::Map(&[])];
    caller.call(SETTINGS_PATH, SETTINGS, "AddConnection2", &args);
    let (key, wrong) = keys(&key);
    let mut station = Station::new();
    station.find(first);
    station.find(second);

    station.join(first, &key);
    station.up(first, 29, "joined the first");
    station.join(second, &wrong);
    station.down(5, "the first ended for the second");
    station.refused(16, JoinFailure::Key, "the second refused the wrong key");
    // At once, before NetworkManager has begun to go back to the first.
    station.join(second, &wrong);
    station.refused(16, JoinFailure::Key, "the second refused it once more");
    station.up(first, 20, "back on the first");

    station.join(second, &key);
    station.down(5, "the first ended for the second");
    station.up(second, 16, "joined the second");
    // By the kept profile, whatever key the guest gives.
    station.join(first, &wrong);
    station.down(5, "the second ended for the first");
    station.up(first, 16, "joined the first again");
    station.radio.leave();
    station.down(10, "left");
    drop(station);
    drop(swept);
    std::thread::sleep(Duration::from_secs(3));
    let (_, left) = caller.idle();
    assert_eq!(left, profiles, "as many profiles as before");
    say("nothing is left");
}
