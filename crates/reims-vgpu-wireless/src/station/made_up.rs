//! A radio with made-up networks, which a harness names and moves by commands: for the tests, and
//! for the proof boots of a guest, where no host's Wi-Fi may be touched. It behaves as a host's
//! radio does from the guest's side: a scan and a join take a moment, a join is refused where the
//! key is wrong, and a connection says how it does every 5 s.
//!
//! The commands ([`MadeUp::command`]), one or more with `;` between them, each a word and then
//! `name=value` parts with spaces between them; `%` and two hex digits stand for a byte of a
//! value:
//! - `net name=N channel=C [band=6] [width=W] [bssid=xx:xx:xx:xx:xx:xx] [signal=DBM]
//!   [security=open|wpa2|wpa3|wpa2wpa3] [pmk=HEX] [password=P] [lands=1]`: a network from now
//!   on, in place of one of the same address; WPA2 takes the master key alone, WPA3 the password.
//!   Without `band` it is on 2.4 GHz up to channel 14 and on 5 GHz above. Where it `lands`, every
//!   join of its name gets onto it, as a host's own Wi-Fi may choose another access point than
//!   the guest did;
//! - `gone name=N`: no such network from now on; a connection to it ends;
//! - `connect name=N [bssid=...]`: the host's user connects it to that network, and a join is
//!   over; or it moves to that access point of the network it is on;
//! - `disconnect`: the host's user ends its connection;
//! - `lose`: the host's connection ends as where its network is out of reach;
//! - `fail reason=key|timeout|other|none`: every join fails so, until `none`;
//! - `anykey on=1|0`: whether a join is let in whatever its key.

use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::time::{Duration, Instant};

use super::{
    Band, Connection, Generation, Join, JoinFailure, Key, Name, Network, Quality, Radio, Report,
    Reports, Secret, Security,
};

const SCAN_TAKES: Duration = Duration::from_millis(300);
const JOIN_TAKES: Duration = Duration::from_millis(400);
const QUALITY_EVERY: Duration = Duration::from_secs(5);

/// A made-up network and what opens it.
struct Made {
    network: Network,
    pmk: Option<Secret>,
    password: Option<Secret>,
    /// Every join of its name gets onto it.
    lands: bool,
}

/// One command, read.
enum Command {
    Net(Made),
    Gone(Name),
    Connect(Name, Option<[u8; 6]>),
    Disconnect,
    Lose,
    Fail(Option<JoinFailure>),
    AnyKey(bool),
}

/// What the radio's thread is told.
enum Told {
    Scan,
    StopScan,
    Join(Join),
    GiveUpJoin,
    Leave,
    Command(Command),
}

/// The made-up radio's commands.
#[derive(Clone)]
pub struct MadeUp {
    told: Sender<Told>,
}

impl MadeUp {
    /// The radio, whose thread ends with its last handle, and the way to command it.
    ///
    /// # Errors
    /// Where the host starts no thread for it.
    pub fn start(reports: Reports) -> std::io::Result<(Box<dyn Radio>, MadeUp)> {
        let (told, hears) = mpsc::channel();
        #[allow(
            clippy::disallowed_types,
            reason = "the stand-in radio's own thread, which calls no driver"
        )]
        std::thread::Builder::new()
            .name("reims-vgpu.station-made-up".into())
            .spawn(move || {
                Air {
                    reports,
                    networks: Vec::new(),
                    connection: None,
                    fail: None,
                    any_key: false,
                    scan: None,
                    join: None,
                    quality: None,
                }
                .run(&hears);
            })?;
        let made_up = MadeUp { told };
        Ok((Box::new(made_up.clone()), made_up))
    }

    /// Carries out `commands`; nothing of them where one is not a command.
    ///
    /// # Errors
    /// The first text that is no command.
    pub fn command(&self, commands: &str) -> Result<(), String> {
        let read: Result<Vec<Command>, String> = commands
            .split(';')
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map(|text| parse(text).ok_or_else(|| text.to_owned()))
            .collect();
        for command in read? {
            self.tell(Told::Command(command));
        }
        Ok(())
    }

    fn tell(&self, told: Told) {
        // The thread outlives every handle.
        let _ = self.told.send(told);
    }
}

impl Radio for MadeUp {
    fn scan(&mut self, _: Option<&Name>) {
        self.tell(Told::Scan);
    }

    fn stop_scan(&mut self) {
        self.tell(Told::StopScan);
    }

    fn join(&mut self, join: Join) {
        self.tell(Told::Join(join));
    }

    fn give_up_join(&mut self) {
        self.tell(Told::GiveUpJoin);
    }

    fn leave(&mut self) {
        self.tell(Told::Leave);
    }
}

/// The radio's thread: the networks in the air, and what is due when.
struct Air {
    reports: Reports,
    networks: Vec<Made>,
    connection: Option<Network>,
    fail: Option<JoinFailure>,
    any_key: bool,
    scan: Option<Instant>,
    join: Option<(Instant, Join)>,
    quality: Option<Instant>,
}

#[allow(
    clippy::disallowed_methods,
    reason = "a stand-in for a radio, which takes real time"
)]
impl Air {
    fn run(mut self, hears: &Receiver<Told>) {
        loop {
            let join = self.join.as_ref().map(|(due, _)| *due);
            let next = [self.scan, join, self.quality].into_iter().flatten().min();
            let told = match next {
                None => hears.recv().map_err(|_| RecvTimeoutError::Disconnected),
                Some(due) => hears.recv_timeout(due.saturating_duration_since(Instant::now())),
            };
            match told {
                Ok(told) => self.take(told),
                Err(RecvTimeoutError::Timeout) => self.due(Instant::now()),
                Err(RecvTimeoutError::Disconnected) => return,
            }
        }
    }

    fn take(&mut self, told: Told) {
        match told {
            Told::Scan => self.scan = Some(Instant::now() + SCAN_TAKES),
            Told::StopScan => self.scan = None,
            Told::Join(join) => self.join = Some((Instant::now() + JOIN_TAKES, join)),
            Told::GiveUpJoin => self.join = None,
            Told::Command(Command::Disconnect) => {
                self.join = None;
                let left = self.connection.is_some();
                self.disconnect();
                if left {
                    (self.reports)(Report::Left);
                }
            }
            Told::Leave | Told::Command(Command::Lose) => {
                self.join = None;
                self.disconnect();
            }
            Told::Command(Command::Net(made)) => {
                self.networks
                    .retain(|old| old.network.bssid != made.network.bssid);
                self.networks.push(made);
            }
            Told::Command(Command::Gone(name)) => {
                self.networks.retain(|made| made.network.name != name);
                if self.connection.as_ref().is_some_and(|on| on.name == name) {
                    self.disconnect();
                }
            }
            Told::Command(Command::Connect(name, bssid)) => {
                if let Some(made) = self.find(&name, bssid) {
                    let network = made.network.clone();
                    self.join = None;
                    let on = self.connection.as_ref();
                    let left = on.is_some_and(|on| on.name != network.name);
                    self.connect(network);
                    if left {
                        (self.reports)(Report::Left);
                    }
                }
            }
            Told::Command(Command::Fail(reason)) => self.fail = reason,
            Told::Command(Command::AnyKey(on)) => self.any_key = on,
        }
    }

    fn due(&mut self, now: Instant) {
        if self.scan.take_if(|due| *due <= now).is_some() {
            let heard = self.networks.iter().map(|made| made.network.clone());
            (self.reports)(Report::Networks(heard.collect()));
        }
        if let Some((_, join)) = self.join.take_if(|(due, _)| *due <= now) {
            match self.admit(&join) {
                Ok(network) => self.connect(network),
                Err(reason) => (self.reports)(Report::JoinFailed(reason)),
            }
        }
        if self.quality.is_some_and(|due| due <= now) {
            if let Some(network) = &self.connection {
                (self.reports)(Report::Quality(quality(network)));
            }
            self.quality = Some(now + QUALITY_EVERY);
        }
    }

    fn find(&self, name: &Name, bssid: Option<[u8; 6]>) -> Option<&Made> {
        self.networks.iter().find(|made| {
            made.network.name == *name && bssid.is_none_or(|bssid| made.network.bssid == bssid)
        })
    }

    /// The network `join` gets onto.
    fn admit(&self, join: &Join) -> Result<Network, JoinFailure> {
        if let Some(reason) = self.fail {
            return Err(reason);
        }
        let lands = |made: &&Made| made.lands && made.network.name == join.name;
        let made = self
            .networks
            .iter()
            .find(lands)
            .or_else(|| self.find(&join.name, join.bssid))
            .ok_or(JoinFailure::NotFound)?;
        let secured = made.network.security != Security::Open;
        let opens = |key: &Secret, lock: &Option<Secret>| {
            lock.as_ref()
                .is_some_and(|lock| lock.bytes() == key.bytes())
        };
        let right = match &join.key {
            Key::None => !secured,
            Key::Pmk(key) => secured && opens(key, &made.pmk),
            Key::Password(key) => secured && opens(key, &made.password),
        };
        if right || self.any_key {
            Ok(made.network.clone())
        } else {
            Err(JoinFailure::Key)
        }
    }

    fn connect(&mut self, network: Network) {
        let quality = quality(&network);
        self.connection = Some(network.clone());
        self.quality = Some(Instant::now() + QUALITY_EVERY);
        (self.reports)(Report::Connection(Some(Connection { network, quality })));
    }

    fn disconnect(&mut self) {
        self.quality = None;
        if self.connection.take().is_some() {
            (self.reports)(Report::Connection(None));
        }
    }
}

/// How a link to a made-up network does: two streams at 802.11ac's index 9, or what its width
/// and generation leave of that.
fn quality(network: &Network) -> Quality {
    let kbps = match network.width {
        ..40 => 173_300,
        40 => 400_000,
        80 => 866_700,
        _ => 1_733_300,
    };
    Quality {
        transmit_kbps: kbps,
        receive_kbps: kbps,
        signal: network.signal,
        noise: network.noise,
        width: network.width,
        generation: network.generation,
        mcs: 9,
        streams: 2,
        short_guard: true,
    }
}

fn parse(text: &str) -> Option<Command> {
    let mut words = text.split_ascii_whitespace();
    let verb = words.next()?;
    let mut parts = Vec::new();
    for word in words {
        let (name, value) = word.split_once('=')?;
        parts.push((name, plain(value)?));
    }
    // Takes the part `name`; what is left at the end is no part of the command.
    let mut take = |name: &str| {
        let at = parts.iter().position(|part| part.0 == name)?;
        Some(parts.swap_remove(at).1)
    };
    let command = match verb {
        "net" => Command::Net(net(&mut take)?),
        "gone" => Command::Gone(Name::new(&take("name")?)?),
        "connect" => {
            let name = Name::new(&take("name")?)?;
            let bssid = match take("bssid") {
                Some(bssid) => Some(address(&bssid)?),
                None => None,
            };
            Command::Connect(name, bssid)
        }
        "disconnect" => Command::Disconnect,
        "lose" => Command::Lose,
        "fail" => Command::Fail(match take("reason")?.as_slice() {
            b"key" => Some(JoinFailure::Key),
            b"timeout" => Some(JoinFailure::Timeout),
            b"other" => Some(JoinFailure::Other),
            b"none" => None,
            _ => return None,
        }),
        "anykey" => Command::AnyKey(match take("on")?.as_slice() {
            b"1" => true,
            b"0" => false,
            _ => return None,
        }),
        _ => return None,
    };
    parts.is_empty().then_some(command)
}

/// The network of a `net` command.
fn net(take: &mut impl FnMut(&str) -> Option<Vec<u8>>) -> Option<Made> {
    let name = Name::new(&take("name")?)?;
    let channel: u8 = number(&take("channel")?)?;
    let band = match take("band").as_deref() {
        None if channel > 14 => Band::Five,
        None => Band::Two,
        Some(b"6") => Band::Six,
        Some(_) => return None,
    };
    let lands = match take("lands").as_deref() {
        None => false,
        Some(b"1") => true,
        Some(_) => return None,
    };
    let width: u16 = match take("width") {
        Some(width) => number(&width)?,
        None => 20,
    };
    let signal = match take("signal") {
        Some(signal) => number(&signal)?,
        None => -50,
    };
    let bssid = match take("bssid") {
        Some(bssid) => address(&bssid)?,
        // A local address of its own, made of the channel and the name.
        None => {
            let sum = name.bytes().iter().fold(0x811c_9dc5_u32, |sum, byte| {
                (sum ^ u32::from(*byte)).wrapping_mul(0x0100_0193)
            });
            let [a, b, c, d] = sum.to_le_bytes();
            [0x02, channel, a, b, c, d]
        }
    };
    let security = match take("security").as_deref() {
        None | Some(b"open") => Security::Open,
        Some(b"wpa2") => Security::Wpa2,
        Some(b"wpa3") => Security::Wpa3,
        Some(b"wpa2wpa3") => Security::Wpa2Wpa3,
        Some(_) => return None,
    };
    let pmk = match take("pmk") {
        Some(pmk) => {
            let pmk = hex(std::str::from_utf8(&pmk).ok()?)?;
            (pmk.len() == 32).then(|| Some(Secret::new(&pmk)))?
        }
        None => None,
    };
    let password = take("password").map(|password| Secret::new(&password));
    Some(Made {
        network: Network {
            name,
            bssid,
            band,
            channel,
            center: center(band, channel, width)?,
            width,
            signal,
            noise: -95,
            beacon_interval: 100,
            security,
            generation: match band {
                Band::Two => Generation::N,
                Band::Five => Generation::Ac,
                Band::Six => Generation::Ax,
            },
        },
        pmk,
        password,
        lands,
    })
}

/// The channel at the middle of a network's width, where its primary channel has that width.
fn center(band: Band, channel: u8, width: u16) -> Option<u8> {
    match (channel, width) {
        (1..=233, 20 | 40 | 80 | 160) if band == Band::Six => {
            let parts = (width / 20) as u8;
            let first = 1 + (channel - 1) / (4 * parts) * (4 * parts);
            let whole = u16::from(first) + 4 * (u16::from(parts) - 1) <= 233;
            (channel % 4 == 1 && whole).then(|| first + 2 * (parts - 1))
        }
        (1..=14, 20) => Some(channel),
        (1..=9, 40) => Some(channel + 2),
        (10..=13, 40) => Some(channel - 2),
        (36..=64 | 100..=144 | 149..=165, 20 | 40 | 80 | 160) => {
            let base = match channel {
                ..=64 => 36,
                65..=144 => 100,
                145.. => 149,
            };
            let parts = (width / 20) as u8;
            let place = channel - base;
            let first = base + place / (4 * parts) * (4 * parts);
            let last = first + 4 * (parts - 1);
            // The widths the bands hold: 144 has no 160 MHz of its own, nor 165 more than 20.
            let whole = match channel {
                ..=64 => last <= 64,
                65..=144 => last <= 144,
                145.. => last <= if parts == 1 { 165 } else { 161 },
            };
            (place % 4 == 0 && whole).then(|| first + 2 * (parts - 1))
        }
        _ => None,
    }
}

/// An access point's address, `xx:xx:xx:xx:xx:xx`.
fn address(text: &[u8]) -> Option<[u8; 6]> {
    let bytes = std::str::from_utf8(text).ok()?.replace(':', "");
    hex(&bytes)?.try_into().ok()
}

fn number<T: std::str::FromStr>(text: &[u8]) -> Option<T> {
    std::str::from_utf8(text).ok()?.parse().ok()
}

fn hex(text: &str) -> Option<Vec<u8>> {
    let digits: Option<Vec<u32>> = text.chars().map(|c| c.to_digit(16)).collect();
    let digits = digits?;
    let (pairs, odd) = digits.as_chunks::<2>();
    odd.is_empty().then(|| {
        let byte = |&[high, low]: &[u32; 2]| (high * 16 + low) as u8;
        pairs.iter().map(byte).collect()
    })
}

/// A value's bytes, `%xx` taken for the byte it names.
fn plain(value: &str) -> Option<Vec<u8>> {
    let mut parts = value.split('%');
    let mut out = parts.next()?.as_bytes().to_vec();
    for part in parts {
        out.extend(hex(part.get(..2)?)?);
        out.extend_from_slice(part.get(2..)?.as_bytes());
    }
    Some(out)
}
