//! The radio on two real hosts, by hand (the ignored tests here): one host's idle Wi-Fi is the
//! access point of a made-up network, and another's joins it. Each needs NetworkManager's network
//! control: the user has it where they are at the host's own seat, and else root runs it, as it
//! does the access point, which hears and answers its one station's DHCP.
//!
//! What they make takes no routes but to that network, is never on disk or connected by itself,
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
use std::net::Ipv4Addr;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

use super::super::super::{JoinFailure, Key, Network, Report, Secret, Security};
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

/// The access point's address and its one station's: of the block for
/// benchmarks (RFC 2544), which no network uses.
const POINT_ADDRESS: Ipv4Addr = Ipv4Addr::new(198, 18, 77, 1);
const STATION_ADDRESS: Ipv4Addr = Ipv4Addr::new(198, 18, 77, 2);

struct Given {
    key: String,
    hold: Duration,
    /// When this process ends itself.
    until: Instant,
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
    let until = now() + time;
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
        until,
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
                        say(&format!(
                            "  at {at} ms the link is there: {}",
                            link == Some(true)
                        ));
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

/// The sum IP's and UDP's checksums are made of, over `bytes`.
fn sum(bytes: &[u8]) -> u32 {
    let word = |pair: &[u8]| {
        let low = pair.get(1).copied().unwrap_or(0);
        u32::from(u16::from_be_bytes([pair[0], low]))
    };
    bytes.chunks(2).map(word).sum()
}

fn checksum(mut sum: u32) -> [u8; 2] {
    while sum > 0xffff {
        sum = (sum & 0xffff) + (sum >> 16);
    }
    (!sum as u16).to_be_bytes()
}

// DHCP's messages.
const DISCOVER: u8 = 1;
const OFFER: u8 = 2;
const REQUEST: u8 = 3;
const ACK: u8 = 5;

/// The answer to the IP packet `heard` where that asks for an address by DHCP: which message it
/// is, and its packet. It gives the one address, a mask and no router: the station gets no route
/// but to this network.
fn address_for(heard: &[u8]) -> Option<(u8, Vec<u8>)> {
    const UDP: u8 = 17;
    const SERVER: u16 = 67;
    const CLIENT: u16 = 68;
    const COOKIE: [u8; 4] = [99, 130, 83, 99];
    const MASK: Ipv4Addr = Ipv4Addr::new(255, 255, 255, 0);
    let (ip, rest) = heard.split_at_checked(4 * usize::from(heard.first()? & 15))?;
    let (udp, rest) = rest.split_at_checked(8)?;
    let (asked, mut options) = rest.split_at_checked(240)?;
    if *ip.get(9)? != UDP || udp[2..4] != SERVER.to_be_bytes() {
        return None;
    }
    if asked[0] != 1 || asked[236..] != COOKIE {
        return None;
    }
    let kind = loop {
        match options {
            [0, rest @ ..] => options = rest,
            [53, 1, kind, ..] => break *kind,
            [1..=254, length, rest @ ..] => options = rest.get(usize::from(*length)..)?,
            _ => return None,
        }
    };
    let kind = match kind {
        DISCOVER => OFFER,
        REQUEST => ACK,
        _ => return None,
    };
    let mut told = vec![0; 240];
    told[0] = 2;
    told[1..3].copy_from_slice(&asked[1..3]); // the kind of hardware address
    told[4..8].copy_from_slice(&asked[4..8]); // the exchange
    told[10..12].copy_from_slice(&asked[10..12]);
    told[16..20].copy_from_slice(&STATION_ADDRESS.octets());
    told[20..24].copy_from_slice(&POINT_ADDRESS.octets());
    told[28..44].copy_from_slice(&asked[28..44]); // the hardware address
    told[236..].copy_from_slice(&COOKIE);
    told.extend([53, 1, kind, 54, 4]);
    told.extend(POINT_ADDRESS.octets());
    told.extend([51, 4]);
    told.extend(3600_u32.to_be_bytes());
    told.extend([1, 4]);
    told.extend(MASK.octets());
    told.push(255);
    told.resize(300, 0);

    let length = 8 + told.len() as u16;
    let mut udp = [SERVER, CLIENT, length, 0].map(u16::to_be_bytes).concat();
    let mut ip = vec![0x45, 0];
    ip.extend((20 + length).to_be_bytes());
    ip.extend([0, 0, 0, 0, 64, UDP, 0, 0]);
    ip.extend(POINT_ADDRESS.octets());
    ip.extend(Ipv4Addr::BROADCAST.octets());
    let over = sum(&ip[12..]) + u32::from(UDP) + u32::from(length);
    let checked = checksum(over + sum(&udp) + sum(&told));
    udp[6..].copy_from_slice(&checked);
    let checked = checksum(sum(&ip));
    ip[10..12].copy_from_slice(&checked);
    Some((kind, [ip, udp, told].concat()))
}

#[test]
fn a_station_that_asks_is_offered_the_address() {
    let mut asked = vec![0x45, 0, 1, 24, 0, 0, 0, 0, 64, 17, 0, 0];
    asked.extend([0, 0, 0, 0, 255, 255, 255, 255]);
    asked.extend([0, 68, 0, 67, 1, 4, 0, 0]);
    asked.extend([1, 1, 6, 0, 0xde, 0xad, 0xbe, 0xef]);
    asked.resize(28 + 236, 7);
    asked.extend([99, 130, 83, 99, 0, 61, 2, 53, 53, 53, 1, DISCOVER, 255]);
    let (kind, offer) = address_for(&asked).unwrap();
    assert_eq!(kind, OFFER);
    assert_eq!(offer.len(), 20 + 8 + 300);
    assert_eq!(offer[2..4], 328_u16.to_be_bytes());
    // A packet's own checksum included, the sum comes out as none.
    assert_eq!(checksum(sum(&offer[..20])), [0, 0]);
    let over = sum(&offer[12..20]) + 17 + 308;
    assert_eq!(checksum(over + sum(&offer[20..])), [0, 0]);
    assert_eq!(offer[28 + 4..28 + 8], [0xde, 0xad, 0xbe, 0xef]);
    assert_eq!(offer[28 + 16..28 + 20], STATION_ADDRESS.octets());
    assert_eq!(offer[28 + 28..28 + 44], [7; 16]);
    let at = asked.len() - 2;
    asked[at] = REQUEST;
    assert_eq!(address_for(&asked).unwrap().0, ACK);
    asked[23] = 68;
    assert!(address_for(&asked).is_none(), "to another port");
    assert!(address_for(&asked[..40]).is_none());
    assert!(address_for(&[]).is_none());
}

/// Answers DHCP on `interface` alone, on a socket that hears and sends whole packets there: no
/// packet filter of the host's is asked or changed. Root's, or CAP_NET_RAW's. An offer comes
/// `late` after the station first asked for one.
fn give_address(interface: &str, late: Duration) {
    const IP: u16 = libc::ETH_P_IP as u16;
    let name = std::ffi::CString::new(interface).unwrap();
    // SAFETY: `name` ends with its NUL.
    let index = unsafe { libc::if_nametoindex(name.as_ptr()) };
    assert_ne!(index, 0, "the radio's interface");
    // SAFETY: no pointers.
    let socket = unsafe {
        libc::socket(
            libc::AF_PACKET,
            libc::SOCK_DGRAM | libc::SOCK_CLOEXEC,
            i32::from(IP.to_be()),
        )
    };
    assert!(socket >= 0, "a packet socket takes root");
    // SAFETY: a socket just made, which nothing else has.
    let socket = unsafe { OwnedFd::from_raw_fd(socket) };
    // SAFETY: plain numbers, of which 0 is one.
    let mut here: libc::sockaddr_ll = unsafe { std::mem::zeroed() };
    here.sll_family = libc::AF_PACKET as u16;
    here.sll_protocol = IP.to_be();
    here.sll_ifindex = index as i32;
    const SIZE: libc::socklen_t = size_of::<libc::sockaddr_ll>() as libc::socklen_t;
    // SAFETY: `here` is a whole link-layer address, of the size given.
    let bound = unsafe { libc::bind(socket.as_raw_fd(), (&raw const here).cast(), SIZE) };
    assert_eq!(bound, 0, "the socket is this interface's");
    let wait = libc::timeval {
        tv_sec: 0,
        tv_usec: 200_000,
    };
    // SAFETY: the option's value is a whole timeval, of the size given.
    let bounded = unsafe {
        libc::setsockopt(
            socket.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_RCVTIMEO,
            (&raw const wait).cast(),
            size_of::<libc::timeval>() as libc::socklen_t,
        )
    };
    assert_eq!(bounded, 0, "the socket's wait is bounded");
    thread("trial-address", move || {
        let mut heard = [0; 2000];
        // The station's last request, since when it asks, and its answer.
        let mut asked: Option<(Instant, u8, Vec<u8>, libc::sockaddr_ll)> = None;
        loop {
            let (mut from, mut size) = (here, SIZE);
            // SAFETY: both buffers are writable for the sizes given.
            let length = unsafe {
                libc::recvfrom(
                    socket.as_raw_fd(),
                    heard.as_mut_ptr().cast(),
                    heard.len(),
                    0,
                    (&raw mut from).cast(),
                    &raw mut size,
                )
            };
            let length = usize::try_from(length).unwrap_or(0);
            if let Some((kind, answer)) = address_for(&heard[..length]) {
                let since = asked.take().map_or_else(now, |(since, ..)| since);
                if kind == OFFER {
                    say("a station asks for an address");
                }
                asked = Some((since, kind, answer, from));
            }
            let due = asked.take_if(|asked| asked.1 == ACK || asked.0.elapsed() >= late);
            let Some((_, kind, answer, to)) = due else {
                continue;
            };
            // To the station alone.
            // SAFETY: `answer` and `to` are readable for the sizes given.
            let sent = unsafe {
                libc::sendto(
                    socket.as_raw_fd(),
                    answer.as_ptr().cast(),
                    answer.len(),
                    0,
                    (&raw const to).cast(),
                    SIZE,
                )
            };
            say(match kind {
                _ if sent < 0 => "the answer was not sent",
                ACK => "the station has an address",
                _ => "it is offered one",
            });
        }
    })
    .unwrap();
}

#[test]
#[ignore = "makes the host's idle Wi-Fi an access point that gives addresses, as root"]
fn an_access_point() {
    access_point(Duration::ZERO);
}

/// macOS gives a join up after 10 s, and this host has its address only later.
#[test]
#[ignore = "makes the host's idle Wi-Fi an access point slow to give addresses, as root"]
fn an_access_point_with_late_addresses() {
    access_point(Duration::from_secs(15));
}

fn access_point(late: Duration) {
    let Given {
        key,
        hold,
        until,
        names,
        ..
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
    let address = POINT_ADDRESS.to_string();
    let address = [("address", Arg::Text(&address)), ("prefix", Arg::Word(24))];
    let given = [&address[..]];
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
                ("method", Arg::Text("manual")),
                ("address-data", Arg::Maps(&given)),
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
    let until_up = now() + Duration::from_secs(40);
    while caller.property(&active, ACTIVE, "State").number() != Some(2) {
        assert!(now() < until_up, "no access point in 40 s");
        std::thread::sleep(Duration::from_millis(500));
    }
    give_address(interface.text().unwrap(), late);
    say("the access point is up");
    // A station that is let in says so to the IPv6 routers and neighbours there might be.
    let (none, until_met) = (received(), now() + MEET);
    while received() == none {
        assert!(now() < until_met, "no station came");
        std::thread::sleep(Duration::from_secs(1));
    }
    say("a station came");
    let left = until.saturating_duration_since(now());
    std::thread::sleep(hold.min(left.saturating_sub(Duration::from_secs(20))));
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
        let radio = NetworkManager::on(SYSTEM_BUS.into(), reports, Files::default(), true).unwrap();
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
        describe("heard", &heard);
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
        self.join_by(name, Security::Wpa2, Key::Pmk(Secret::new(key)));
    }

    fn join_by(&mut self, name: &str, security: Security, key: Key) {
        self.radio.join(Join {
            name: Name::new(name.as_bytes()).unwrap(),
            bssid: None,
            security,
            key,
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

fn describe(what: &str, network: &Network) {
    say(&format!(
        "{what} on channel {}, {} MHz, {} dBm, {}",
        network.channel,
        network.width,
        network.signal,
        match network.security {
            Security::Open => "open",
            Security::Wpa2 => "WPA2",
            Security::Wpa3 => "WPA3",
            Security::Wpa2Wpa3 => "WPA2 and WPA3",
        }
    ));
}

/// Waits for the host's address of the access point, which its guest is told of nothing.
fn addressed(caller: &mut Caller, radio: &str) {
    const IPV4: &str = "org.freedesktop.NetworkManager.IP4Config";
    let began = now();
    let ours = STATION_ADDRESS.to_string();
    let mut given = move || {
        let config = caller.property(radio, DEVICE, "Ip4Config");
        let path = config.text().unwrap();
        path != "/" && {
            let given = caller.property(path, IPV4, "AddressData");
            let given = given.list().first().and_then(|given| given.at("address"));
            given.and_then(Value::text) == Some(ours.as_str())
        }
    };
    while !given() {
        assert!(began.elapsed() < Duration::from_secs(20), "no address");
        std::thread::sleep(Duration::from_millis(50));
    }
    say(&format!(
        "the host has its address {} ms after that",
        began.elapsed().as_millis()
    ));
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
    let mut caller = Caller::new();
    let (radio, profiles) = caller.idle();
    watch(&radio);
    let mut station = Station::new();
    station.find(name);

    station.join(name, &wrong);
    station.refused(29, JoinFailure::Key, "the wrong key was refused as one");
    station.join(name, &key);
    station.up(name, 29, "joined");
    addressed(&mut caller, &radio);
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
    addressed(&mut caller, &radio);
    station.down(hold.as_secs() + 60, "the access point's end was told");
    drop(station);
    // NetworkManager drops the last profile as its connection ends.
    std::thread::sleep(Duration::from_secs(3));
    let (_, left) = caller.idle();
    assert_eq!(left, profiles, "as many profiles as before");
    say("nothing is left");
}

#[test]
#[ignore = "joins the trial's access point by its password with the host's idle Wi-Fi"]
fn a_station_with_a_password() {
    a_station_by_password(JoinFailure::Key);
}

/// iwd does not say that a network refused a WPA3 password.
#[test]
#[ignore = "joins the trial's WPA3 access point by iwd with the host's idle Wi-Fi"]
fn a_station_with_a_wpa3_password_on_iwd() {
    a_station_by_password(JoinFailure::Other);
}

/// As a guest that has WPA3 joins, which gives the password itself: the word in the key's place.
/// The host has `reason` for a wrong one.
fn a_station_by_password(reason: JoinFailure) {
    let Given {
        key: password,
        names,
        ..
    } = given();
    let name = &names[0];
    let mut caller = Caller::new();
    let (radio, profiles) = caller.idle();
    watch(&radio);
    let mut station = Station::new();
    station.find(name);
    let key = |word: &str| Key::Password(Secret::new(word.as_bytes()));
    station.join_by(name, Security::Wpa3, key("not this one"));
    station.refused(29, reason, "the wrong password had its answer");
    station.join_by(name, Security::Wpa3, key(&password));
    station.up(name, 29, "joined");
    addressed(&mut caller, &radio);
    station.radio.leave();
    station.down(10, "left");
    drop(station);
    // NetworkManager drops the last profile as its connection ends.
    std::thread::sleep(Duration::from_secs(3));
    assert_eq!(caller.idle().1, profiles, "as many profiles as before");
    say("nothing is left");
}

/// The access point is heard and answers nobody, for as long as whoever started this holds it from
/// one line of the two to the other: the guest has its answer in time, scans go on, and so does
/// the join once the access point is back.
#[test]
#[ignore = "joins the trial's access point, which falls silent, by the host's idle Wi-Fi"]
fn a_station_of_a_silent_network() {
    let Given { key, names, .. } = given();
    let name = &names[0];
    let (key, _) = keys(&key);
    let mut caller = Caller::new();
    let (radio, profiles) = caller.idle();
    watch(&radio);
    let mut station = Station::new();
    station.find(name);
    say("the network is to fall silent");
    std::thread::sleep(Duration::from_secs(3));
    station.join(name, &key);
    station.wait(9, "the guest had its answer", |report| match report {
        Report::JoinLate => {
            say("the join is late");
            Some(())
        }
        // iwd gives such a network up by itself, within a second.
        Report::JoinFailed(reason) => {
            assert!(reason != JoinFailure::Key, "told as a wrong key");
            say("the host gave it up");
            Some(())
        }
        Report::Connection(Some(_)) => panic!("it joined"),
        _ => None,
    });
    station.find(name);
    say("the network is to answer again");
    // As macOS asks again: the same join, which goes on where it is late. The host may wait before
    // it tries once more, and be out of time by then: the next join starts afresh.
    station.join(name, &key);
    let up = station.wait(29, "the join had its end", |report| match report {
        Report::Connection(Some(_)) => Some(true),
        Report::JoinFailed(_) => Some(false),
        _ => None,
    });
    if up {
        say("the late join or a new one came up");
    } else {
        say("the late join was out of time");
        station.find(name);
        station.join(name, &key);
        station.up(name, 9, "the next one joined");
    }
    addressed(&mut caller, &radio);
    station.radio.leave();
    station.down(10, "left");
    drop(station);
    // NetworkManager drops the last profile as its connection ends.
    std::thread::sleep(Duration::from_secs(3));
    assert_eq!(caller.idle().1, profiles, "as many profiles as before");
    say("nothing is left");
}

/// The host is on the trial's network already as the radio starts.
#[test]
#[ignore = "reads the connection the host has to the trial's network, and scans"]
fn a_station_that_is_there_already() {
    let Given { names, .. } = given();
    let ours = Name::new(names[0].as_bytes()).unwrap();
    let mut station = Station::new();
    let on = station.wait(1, "told of the connection", |report| match report {
        Report::Connection(on) => on,
        _ => None,
    });
    assert!(on.network.name == ours, "another network");
    describe("on it", &on.network);
    for _ in 0..3 {
        station.radio.scan(None);
        let heard = station.wait(25, "a scan ended", |report| match report {
            Report::Networks(networks) => Some(networks),
            Report::ScanFailed => panic!("the scan failed"),
            _ => None,
        });
        let own = heard.iter().find(|network| network.name == ours);
        say(&format!("{} networks heard", heard.len()));
        describe(
            "ours",
            own.expect("the network the host is on is not heard"),
        );
        std::thread::sleep(Duration::from_secs(4));
    }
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
            vec![
                ("key-mgmt", Arg::Text("wpa-psk")),
                ("psk", Arg::Text(&key)),
                // As the radio's own: the access point offers WPA3 too, which would be chosen,
                // and which this key is none of.
                ("pmf", Arg::Int(1)),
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
