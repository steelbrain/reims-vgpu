//! What the radio does with what NetworkManager says and what the station asks: plain state, on
//! one thread, whose time is given with each call. It writes its calls to the bus and does not
//! wait: an answer is a message like any other ([`Follower::message`]).

use std::collections::HashMap;
use std::io::Write;
use std::net::Shutdown;
use std::os::unix::net::UnixStream;
use std::time::{Duration, Instant};

use super::super::host::{Kept, Scans, admits, hex};
use super::super::{
    Connection, Join, JoinFailure, Key, Name, Network, Quality, Report, Reports, Secret, Security,
};
use super::Refusal;
use super::bus::{self, Arg, BUS, Head, Message, Value};
use super::networks::{self, Heard, MODE_STATION};
use super::objects::{ACCESS_POINT, ACTIVE, DEVICE, Objects, PROFILE, WIRELESS};
use super::strength::Strength;
use crate::awdl::Files;

/// NetworkManager's name, and its main interface's.
pub(super) const MANAGER: &str = "org.freedesktop.NetworkManager";
const MANAGER_PATH: &str = "/org/freedesktop/NetworkManager";
/// The object whose tree is all of NetworkManager's.
const ROOT: &str = "/org/freedesktop";
const OBJECT_MANAGER: &str = "org.freedesktop.DBus.ObjectManager";
const PROPERTIES: &str = "org.freedesktop.DBus.Properties";
const AGENTS: &str = "org.freedesktop.NetworkManager.AgentManager";
const AGENTS_PATH: &str = "/org/freedesktop/NetworkManager/AgentManager";
/// What NetworkManager asks for keys, by its own name and at a path of its own.
const AGENT: &str = "org.freedesktop.NetworkManager.SecretAgent";

/// A scan is answered after this long with what is known: NetworkManager starts one up to 8 s
/// after it is asked while connected, and the guest's kext waits for 25 s.
const SCAN_WITHIN: Duration = Duration::from_secs(20);
/// Where the radio is iwd's, NetworkManager says no scan's end. It has what the scan heard then, all
/// at once: a scan is answered this long after the first of it.
const IWD_SETTLES: Duration = Duration::from_millis(200);
/// And after this long where nothing it hears has changed, which is longer than a scan of every
/// band takes.
const IWD_SCANS: Duration = Duration::from_secs(12);
/// The guest has its answer to a join after this long: macOS gives one up 10.2 s after it asked
/// (**measured**, on 26.7.2 alone). A slow radio may need longer, so the join goes on.
const ANSWERS_WITHIN: Duration = Duration::from_secs(8);
/// A join has failed after this long: NetworkManager's own bound on reaching a network is 25 s,
/// after which it says why.
const JOIN_WITHIN: Duration = Duration::from_secs(28);
/// And after this long where the join costs the host a connection, which NetworkManager ends as
/// the new one starts: longer than a network that is heard takes to let a station in, which is a
/// matter of seconds, and no longer than the host has to be without.
const REPLACE_WITHIN: Duration = Duration::from_secs(15);
const QUALITY_EVERY: Duration = Duration::from_secs(5);
/// The log is told of the link's signal where it has changed by this many dB, and not so soon after
/// it was told last.
const SAID_BY: u16 = 6;
const SAID_APART: Duration = Duration::from_secs(60);

/// While this many calls have no answer, nothing more is asked for the guest: NetworkManager and
/// the bus, which has a bound of its own on them, are the host's too.
const CALLS_MAX: usize = 32;

/// NetworkManager's lowest autoconnect-priority.
const PRIORITY_MIN: i64 = -999;

/// NMDeviceType's Wi-Fi.
const WIFI: i64 = 2;
// NMDeviceState.
const DISCONNECTED: i64 = 30;
const NEEDS_KEY: i64 = 60;
/// The Wi-Fi link is up from here on, the key taken; the rest is the host's addresses.
const ADDRESSING: i64 = 70;
const CONNECTED: i64 = 100;
const ENDING: i64 = 110;
const FAILED: i64 = 120;
/// NMActiveConnectionState's end.
const DEACTIVATED: i64 = 4;
// NMDeviceStateReason.
const NO_SECRETS: i64 = 7;
const SUPPLICANT_DISCONNECT: i64 = 8;
const SUPPLICANT_CONFIG_FAILED: i64 = 9;
const SUPPLICANT_FAILED: i64 = 10;
const SUPPLICANT_TIMEOUT: i64 = 11;
const PROFILE_REMOVED: i64 = 38;
const USER_REQUESTED: i64 = 39;
const SSID_NOT_FOUND: i64 = 53;
const OTHER_CHOSEN: i64 = 60;

/// What a call was made for.
enum Call {
    /// Nothing waits for its answer.
    Told,
    Rights,
    Objects,
    Scan,
    /// The settings of the profile at this path, for a join.
    Settings {
        join: u64,
        path: String,
    },
    /// A saved profile's activation, for a join.
    Activate {
        join: u64,
    },
    /// A new profile's.
    Add {
        join: u64,
    },
    /// The connection from before a join that failed, made again in place of the join's
    /// connection that is still being tried.
    Back {
        tried: Option<String>,
    },
    Leave,
    Keep,
    /// To be asked for keys.
    Agent,
}

/// What polkit lets this process do without asking anybody.
#[derive(Clone, Copy, Default)]
struct Rights {
    control: bool,
    scan: bool,
    /// Add profiles that are this user's alone.
    own: bool,
    /// Add profiles for every user.
    system: bool,
}

struct Scan {
    serial: u32,
    /// It names a network to look for.
    named: bool,
    /// NetworkManager has taken the request.
    asked: bool,
    due: Instant,
}

/// A saved profile that fits a join: NetworkManager's own order, the highest first.
struct Saved {
    priority: i64,
    used: i64,
    path: String,
}

enum Step {
    /// The saved profiles are read: how many have not answered, and the best so far.
    Choosing { left: usize, best: Option<Saved> },
    /// NetworkManager has been asked to connect.
    Asked,
    /// It has answered: it connects, or it refused.
    Answered,
}

struct Joining {
    id: u64,
    join: Join,
    /// When the guest is to have its answer; None once it has heard that the join is late.
    answer: Option<Instant>,
    due: Instant,
    /// The highest priority of the user's profiles for a network of this name and security.
    level: Option<i64>,
    /// The lowest of those for one of this name and another security.
    other: Option<i64>,
    step: Step,
    /// The connection NetworkManager tries for it.
    active: Option<String>,
    /// The profile made for it.
    made: Option<String>,
    /// NetworkManager has fetched the key of the profile it connects by.
    asked_key: bool,
    /// iwd has wanted a password for the master key, and the join is made again.
    again: bool,
}

impl Joining {
    /// The priority of a new profile: level with the user's own for this network, of which
    /// NetworkManager then takes the one used last; and below any for a network that only has the
    /// same name. An open network named as the user's own must not be the one the host joins by
    /// itself. None where there is no room below: the host is not to join it by itself at all.
    fn priority(&self) -> Option<i64> {
        let level = self.level.unwrap_or(0);
        let priority = self.other.map_or(level, |other| level.min(other - 1));
        (priority >= PRIORITY_MIN).then_some(priority)
    }
}

/// The connection the station was told of.
struct Told {
    network: Network,
    active: String,
}

/// The connection as NetworkManager's objects have it.
enum Standing {
    Up {
        heard: Heard,
        active: String,
    },
    /// It is up, but its access point is not known yet or for a moment.
    Unclear,
    Down,
}

pub(super) struct Follower {
    reports: Reports,
    files: Files,
    /// The user new profiles belong to, by name.
    user: Option<String>,
    /// A trial's connections take no routes, are never made by themselves, are never saved, and
    /// end with this process.
    trial: bool,
    bus: Option<UnixStream>,
    serial: u32,
    calls: HashMap<u32, Call>,
    /// NetworkManager's address on the bus, once its objects are read; nobody else's signals count.
    owner: Option<String>,
    absent: bool,
    rights: Option<Rights>,
    objects: Objects,
    /// The Wi-Fi device followed.
    radio: Option<String>,
    told: Option<Told>,
    /// The connection last told of, up or not.
    last: Option<String>,
    /// The guest has left it: its end is not the host's user's doing.
    leaving: bool,
    /// A join's connection whose Wi-Fi link is up while the host waits for its addresses, and its
    /// network's name.
    early: Option<(String, Name)>,
    /// The networks whose connection ended before the host had an address: a join of one is told
    /// of only once it stands. macOS joins again at once where a link ends, and would do so for
    /// good, but waits longer each time a join fails.
    addressless: Vec<Name>,
    quality: Option<Instant>,
    /// The host's Wi-Fi link is up ([`Follower::linked`]).
    link: bool,
    /// The connection whose link came up last: its network took the radio in, and the two were to
    /// prove the key to each other next.
    let_in: Option<String>,
    /// The signal of that link, while the radio is connected.
    strength: Option<Strength>,
    /// NetworkManager's objects have just been read: a link among them is not new.
    read: bool,
    /// The signal the log has, and since when.
    said: Option<(Instant, i16)>,
    scan: Option<Scan>,
    scans: Scans,
    kept: Kept,
    join: Option<Joining>,
    joins: u64,
    /// The join given up before NetworkManager answered what was last asked for it.
    given_up: Option<Joining>,
    /// The profile of the connection the host had before the guest's joins, to go back to where
    /// they fail. It is kept until the host is connected again or the guest leaves, as a join may
    /// follow a failed one before the host is back.
    earlier: Option<String>,
    /// A connection made for the guest and its profile, which is saved once it is up.
    unsaved: Option<(String, String)>,
    /// The connection last tried for a join.
    tried: Option<String>,
}

impl Follower {
    pub(super) fn new(
        reports: Reports,
        files: Files,
        user: Option<String>,
        trial: bool,
    ) -> Follower {
        Follower {
            reports,
            files,
            user,
            trial,
            bus: None,
            serial: 0,
            calls: HashMap::new(),
            owner: None,
            absent: false,
            rights: None,
            objects: Objects::default(),
            radio: None,
            told: None,
            last: None,
            leaving: false,
            early: None,
            addressless: Vec::new(),
            quality: None,
            link: false,
            let_in: None,
            strength: None,
            read: false,
            said: None,
            scan: None,
            scans: Scans::default(),
            kept: Kept::default(),
            join: None,
            joins: 0,
            given_up: None,
            earlier: None,
            unsaved: None,
            tried: None,
        }
    }

    /// Starts on a new connection to the bus: names it, and asks for NetworkManager's signals and
    /// then for all it has.
    pub(super) fn begin(&mut self, bus: UnixStream) {
        self.bus = Some(bus);
        self.serial = 0;
        let root = "/org/freedesktop/DBus";
        self.call_to(BUS, Call::Told, root, BUS, "Hello", &[]);
        for rule in [
            "type='signal',sender='org.freedesktop.NetworkManager',\
             path_namespace='/org/freedesktop'",
            "type='signal',sender='org.freedesktop.DBus',interface='org.freedesktop.DBus',\
             member='NameOwnerChanged',arg0='org.freedesktop.NetworkManager'",
        ] {
            self.call_to(BUS, Call::Told, root, BUS, "AddMatch", &[Arg::Text(rule)]);
        }
        self.read();
    }

    /// Asks for what NetworkManager has: the objects last, as every signal behind their answer
    /// tells of a change to them.
    fn read(&mut self) {
        self.absent = false;
        self.read_rights();
        self.call(
            Call::Objects,
            ROOT,
            OBJECT_MANAGER,
            "GetManagedObjects",
            &[],
        );
        // One user has each name once.
        let name = format!("reims-vgpu.{}", std::process::id());
        let args = [Arg::Text(&name)];
        self.call(Call::Agent, AGENTS_PATH, AGENTS, "Register", &args);
    }

    fn read_rights(&mut self) {
        self.call(Call::Rights, MANAGER_PATH, MANAGER, "GetPermissions", &[]);
    }

    /// Whether the radio can be used; None while NetworkManager has not said all.
    pub(super) fn ready(&self) -> Option<Result<(), Refusal>> {
        if self.absent {
            return Some(Err(Refusal::NoNetworkManager));
        }
        let rights = self.rights?;
        self.owner.as_ref()?;
        Some(if !(rights.control && rights.scan) {
            Err(Refusal::NotPermitted)
        } else if self.radio.is_none() {
            Err(Refusal::NoRadio)
        } else {
            Ok(())
        })
    }

    /// NetworkManager or the bus is gone, and every call's answer with it.
    pub(super) fn gone(&mut self) {
        self.calls.clear();
        self.owner = None;
        self.absent = true;
        self.rights = None;
        self.objects = Objects::default();
        self.radio = None;
        self.early = None;
        self.unsaved = None;
        self.given_up = None;
        self.earlier = None;
        self.tried = None;
        self.let_in = None;
        if self.scan.take().is_some() {
            (self.reports)(Report::ScanFailed);
        }
        if self.join.take().is_some() {
            (self.reports)(Report::JoinFailed(JoinFailure::Other));
        }
        self.down();
    }

    /// Whether the radio takes what the guest asks next, or answers it at once.
    pub(super) fn takes_more(&self) -> bool {
        self.calls.len() < CALLS_MAX
    }

    /// The connection to the bus, for a test that plays the bus.
    #[cfg(test)]
    pub(super) fn stream(&self) -> Option<&UnixStream> {
        self.bus.as_ref()
    }

    /// Lets go of the bus.
    pub(super) fn hang_up(&mut self) {
        if let Some(bus) = self.bus.take() {
            // Where it is closed already there is nothing to do.
            let _ = bus.shutdown(Shutdown::Both);
        }
    }

    fn call(
        &mut self,
        call: Call,
        path: &str,
        interface: &str,
        member: &str,
        args: &[Arg<'_>],
    ) -> u32 {
        self.call_to(MANAGER, call, path, interface, member, args)
    }

    fn call_to(
        &mut self,
        destination: &str,
        call: Call,
        path: &str,
        interface: &str,
        member: &str,
        args: &[Arg<'_>],
    ) -> u32 {
        let serial = self.following();
        let message = write_call(serial, destination, path, interface, member, args);
        self.send(serial, call, &message);
        serial
    }

    /// The serial of the next call; 0 is none.
    fn following(&self) -> u32 {
        self.serial.checked_add(1).unwrap_or(1)
    }

    fn send(&mut self, serial: u32, call: Call, message: &Secret) {
        self.calls.insert(serial, call);
        self.put(serial, message);
    }

    fn put(&mut self, serial: u32, message: &Secret) {
        self.serial = serial;
        if let Some(bus) = &mut self.bus
            && bus.write_all(message.bytes()).is_err()
        {
            // Its reading end then says that the bus is lost.
            let _ = bus.shutdown(Shutdown::Both);
        }
    }

    /// Takes a message from the bus.
    pub(super) fn message(&mut self, message: &Message, now: Instant) {
        match message.kind {
            bus::RETURN | bus::ERROR => {
                let call = message
                    .head
                    .reply
                    .and_then(|serial| self.calls.remove(&serial).map(|call| (serial, call)));
                if let Some((serial, call)) = call {
                    self.answer(serial, call, message, now);
                }
            }
            bus::SIGNAL => self.signal(message, now),
            bus::CALL => self.asked(message),
            _ => {}
        }
        self.look(now);
    }

    /// NetworkManager asks this process for keys, as it does the desktop's own agents, which open
    /// a window for them or have the user's key store. It asks an agent in the process whose
    /// connection it is about first, and the next one after each error but one.
    fn asked(&mut self, message: &Message) {
        let head = &message.head;
        if self.owner.is_none()
            || head.sender != self.owner
            || head.interface.as_deref() != Some(AGENT)
        {
            return;
        }
        let error = match head.member.as_deref() {
            // After this one nobody else is asked: the guest asks for its own key again.
            Some("GetSecrets") if self.refused_key(message) => Some("UserCanceled"),
            Some("GetSecrets") => Some("NoSecrets"),
            // Without an error, the key would count as saved.
            Some("SaveSecrets") => Some("Failed"),
            _ => None,
        };
        let kind = if error.is_some() {
            bus::ERROR
        } else {
            bus::RETURN
        };
        let head = Head {
            reply: Some(message.serial),
            destination: head.sender.clone(),
            error: error.map(|error| format!("{AGENT}.{error}")),
            ..Head::default()
        };
        let serial = self.following();
        self.put(serial, &bus::write(kind, serial, &head, &[]));
    }

    /// Whether `message` asks for another key for what a join tried, in place of one the network
    /// refused.
    fn refused_key(&self, message: &Message) -> bool {
        const NEW: i64 = 2;
        let args = message.args_behind_settings().unwrap_or_default();
        let [Value::Text(profile), _, _, Value::Number(flags)] = args.as_slice() else {
            return false;
        };
        self.tried.as_deref().is_some_and(|active| {
            flags & NEW != 0
                && self.active() == Some(active)
                && self.objects.object(active, ACTIVE, "Connection") == Some(profile.as_str())
        })
    }

    fn answer(&mut self, serial: u32, call: Call, message: &Message, now: Instant) {
        let answer = if message.kind == bus::RETURN {
            message.args().ok_or("an answer that cannot be read")
        } else {
            Err(message.head.error.as_deref().unwrap_or("an unnamed error"))
        };
        match call {
            Call::Told => {}
            Call::Rights => self.rights = Some(answer.map_or_else(|_| Rights::default(), rights)),
            Call::Objects => match answer.ok().and_then(|args| args.into_iter().next()) {
                Some(objects) => {
                    self.objects = Objects::all(objects);
                    self.read = true;
                    self.owner = message.head.sender.clone();
                }
                None => self.absent = true,
            },
            Call::Scan => {
                let failed = answer.is_err();
                // Where its Wi-Fi runs on iwd, NetworkManager takes no name to look for.
                let takes_no_name = answer
                    .as_ref()
                    .is_err_and(|error| error.ends_with(".NotAllowed"));
                if takes_no_name
                    && let Some(scan) = &self.scan
                    && scan.serial == serial
                    && scan.named
                    && let Some(radio) = self.radio.clone()
                {
                    let due = scan.due;
                    self.ask_scan(&radio, None, due);
                    return;
                }
                let by_iwd = self.on_iwd();
                if let Some(scan) = self.scan.as_mut().filter(|scan| scan.serial == serial) {
                    scan.asked = true;
                    if by_iwd {
                        scan.due = scan.due.min(now + IWD_SCANS);
                    }
                    if failed {
                        self.scan = None;
                        self.scans.forget();
                        if self.join.is_some() {
                            // It may scan for no one while it connects.
                            self.networks();
                        } else {
                            (self.reports)(Report::ScanFailed);
                        }
                    }
                }
            }
            Call::Settings { join, path } => {
                let settings = answer.ok().and_then(|args| args.into_iter().next());
                self.saved(join, path, settings.as_ref(), now);
            }
            Call::Activate { join } => match answer.as_deref() {
                Ok([Value::Text(active)]) => self.connecting(join, active, None),
                Ok(_) => {}
                // The user's own profile cannot be used here and now: the guest's key may do.
                Err(error) => {
                    say("a saved connection was not taken", error);
                    if self.refused(join) {
                        self.make(now);
                    }
                }
            },
            Call::Add { join } => match answer.as_deref() {
                Ok([Value::Text(profile), Value::Text(active), ..]) => {
                    self.connecting(join, active, Some(profile.clone()));
                }
                Ok(_) => {}
                Err(error) => {
                    say("a new connection was not taken", error);
                    if self.refused(join) {
                        self.fail(refusal(error));
                    }
                }
            },
            Call::Back { tried } => {
                if let Err(error) = answer {
                    say("the connection from before was not taken", error);
                    if let Some(tried) = tried {
                        self.deactivate(&tried);
                    }
                }
            }
            Call::Leave => {
                if let Err(error) = answer {
                    self.leaving = false;
                    if self.told.is_some() {
                        say("the connection was not ended", error);
                        self.tell();
                    }
                }
            }
            Call::Agent => {
                if let Err(error) = answer
                    && !self.absent
                {
                    say("the host may ask for a key the guest mistyped", error);
                }
            }
            Call::Keep => {
                if let Err(error) = answer {
                    say("a joined network was not saved", error);
                }
            }
        }
    }

    /// NetworkManager refused what it was asked for the join `id`: whether that one still runs.
    fn refused(&mut self, id: u64) -> bool {
        match self.join.as_mut().filter(|joining| joining.id == id) {
            Some(joining) => joining.step = Step::Answered,
            None => {
                if let Some(over) = self.given_up.take_if(|over| over.id == id) {
                    self.over(over.active.as_deref());
                }
                return false;
            }
        }
        true
    }

    fn signal(&mut self, message: &Message, now: Instant) {
        let head = &message.head;
        let (Some(member), Some(path), Some(sender)) = (&head.member, &head.path, &head.sender)
        else {
            return;
        };
        let interface = head.interface.as_deref();
        if sender == BUS && member == "NameOwnerChanged" {
            let args = message.args().unwrap_or_default();
            if let [Value::Text(name), _, Value::Text(owner)] = args.as_slice()
                && name == MANAGER
            {
                self.moved_on(owner);
            }
            return;
        }
        if self.owner.as_ref() != Some(sender) {
            return;
        }
        if interface == Some(MANAGER) && member == "CheckPermissions" {
            self.read_rights();
            return;
        }
        let Some(args) = message.args() else {
            return;
        };
        let mut args = args.into_iter();
        let (first, second) = (args.next(), args.next());
        match (interface, member.as_str(), first, second) {
            (Some(OBJECT_MANAGER), "InterfacesAdded", Some(Value::Text(path)), Some(added)) => {
                self.objects.added(path, added);
            }
            (Some(OBJECT_MANAGER), "InterfacesRemoved", Some(Value::Text(path)), Some(names)) => {
                self.objects.removed(&path, names.list());
            }
            (Some(PROPERTIES), "PropertiesChanged", Some(Value::Text(of)), Some(values)) => {
                let scanned = of == WIRELESS
                    && self.radio.as_ref() == Some(path)
                    && values.at("LastScan").is_some();
                // Before NetworkManager's first scan ever it says -1, and then the time the
                // scan starts; each time after that is a scan's end.
                let first = self.objects.number(path, WIRELESS, "LastScan") == Some(-1);
                if of == ACCESS_POINT
                    && values.at("Strength").is_some()
                    && let Some(strength) = self.strength.as_mut().filter(|s| s.point == *path)
                {
                    strength.written();
                }
                let link = (self.radio.as_ref())
                    .and_then(|radio| self.objects.object(radio, WIRELESS, "ActiveAccessPoint"));
                let news = match &*of {
                    WIRELESS => {
                        self.radio.as_ref() == Some(path) && values.at("AccessPoints").is_some()
                    }
                    // The signal of the link itself is measured without a scan too.
                    ACCESS_POINT => values.at("Strength").is_some() && link != Some(path.as_str()),
                    _ => false,
                };
                self.objects.changed(path, &of, values);
                if scanned {
                    self.scan_ended(now);
                }
                let by_iwd = self.on_iwd();
                let Some(scan) = self.scan.as_mut().filter(|scan| scan.asked) else {
                    return;
                };
                if by_iwd && news {
                    scan.due = scan.due.min(now + IWD_SETTLES);
                } else if !by_iwd && scanned && !first {
                    self.scan = None;
                    self.networks();
                }
            }
            (Some(DEVICE), "StateChanged", Some(state), _) if self.radio.as_ref() == Some(path) => {
                let reason = args.next().and_then(|reason| reason.number());
                let number = state.number().unwrap_or(0);
                // NetworkManager sends the property first, and the station goes by that order: a
                // connection's end comes before what is said of it.
                self.objects.set(path, DEVICE, "State", state);
                self.look(now);
                self.device_is(number, reason.unwrap_or(0), now);
            }
            _ => {}
        }
    }

    /// NetworkManager's name has a new `owner`, or none.
    fn moved_on(&mut self, owner: &str) {
        self.gone();
        if owner.is_empty() {
            log::warn!(target: "reims_vgpu::station",
                "station: the host's NetworkManager stopped: no Wi-Fi until it is back");
        } else {
            log::info!(target: "reims_vgpu::station", "station: the host's NetworkManager is back");
            self.read();
        }
    }

    // The radio and its connection.

    fn device(&self, name: &str) -> i64 {
        let number = |radio: &String| self.objects.number(radio, DEVICE, name);
        self.radio.as_ref().and_then(number).unwrap_or(0)
    }

    /// The active connection of the radio, where it has one.
    fn active(&self) -> Option<&str> {
        self.objects
            .object(self.radio.as_ref()?, DEVICE, "ActiveConnection")
    }

    /// Whether `radio` is one NetworkManager manages, and whether it is connected to a network.
    fn usable(&self, radio: &str) -> Option<bool> {
        let managed = self
            .objects
            .get(radio, DEVICE, "Managed")
            .and_then(Value::truth);
        let number = |of, name| self.objects.number(radio, of, name);
        let usable = self.objects.has(radio, WIRELESS)
            && number(DEVICE, "DeviceType") == Some(WIFI)
            && managed == Some(true);
        usable.then(|| {
            number(DEVICE, "State") == Some(CONNECTED)
                && number(WIRELESS, "Mode") == Some(MODE_STATION)
        })
    }

    /// The radio to follow: the one followed as long as it is there, unless it is idle while
    /// another is connected; else a connected one, and among equals the one NetworkManager found
    /// first.
    fn choose(&mut self) {
        let followed = self.radio.as_ref().and_then(|radio| self.usable(radio));
        let busy = self.join.is_some() || self.told.is_some();
        if followed == Some(true) || followed.is_some() && busy {
            return;
        }
        let order = |radio: &&str| {
            let number = radio.rsplit('/').next().and_then(|n| n.parse::<u64>().ok());
            (self.usable(radio) != Some(true), number)
        };
        let usable = self
            .objects
            .with(DEVICE)
            .filter(|radio| self.usable(radio).is_some());
        let best = usable.min_by_key(order).map(str::to_owned);
        let connected = best.as_ref().and_then(|radio| self.usable(radio)) == Some(true);
        if followed.is_none() || connected {
            self.radio = best;
        }
        // Its lasting address, as its path is another when it comes back.
        let text = |of, name| {
            let text = self.objects.get(self.radio.as_ref()?, of, name)?.text()?;
            (!text.is_empty()).then_some(text)
        };
        let lasting = text(WIRELESS, "PermHwAddress");
        if let Some(radio) = lasting.or_else(|| text(DEVICE, "Interface")) {
            self.scans.by(radio.as_bytes());
        }
    }

    /// Whether the host uses the radio for something else than a station: an access point of its
    /// own, or a network without one.
    fn elsewhere(&self) -> bool {
        let mode = self
            .radio
            .as_ref()
            .and_then(|r| self.objects.number(r, WIRELESS, "Mode"));
        let state = self.device("State");
        state > DISCONNECTED && state <= CONNECTED && mode != Some(MODE_STATION)
    }

    fn standing(&self) -> Standing {
        let (Some(radio), Some(active)) = (&self.radio, self.active()) else {
            return Standing::Down;
        };
        let state = self.device("State");
        let up =
            state == CONNECTED || self.is_early(active) && (ADDRESSING..CONNECTED).contains(&state);
        if !up || self.elsewhere() {
            return Standing::Down;
        }
        let point = self.objects.object(radio, WIRELESS, "ActiveAccessPoint");
        match point.and_then(|point| self.point(point)) {
            Some(heard) if !heard.network.name.bytes().is_empty() => Standing::Up {
                heard,
                active: active.to_owned(),
            },
            _ => Standing::Unclear,
        }
    }

    fn is_early(&self, active: &str) -> bool {
        self.early
            .as_ref()
            .is_some_and(|(early, _)| early == active)
    }

    /// Takes the join's connection as one from its Wi-Fi link on: macOS gives a join up after
    /// 10 s, and a host can wait longer for its addresses, which the guest needs none of.
    fn associated(&mut self) {
        let state = self.device("State");
        if let Some(joining) = &self.join
            && let Some(active) = &joining.active
            && self.active() == Some(active.as_str())
            && (ADDRESSING..CONNECTED).contains(&state)
            && !self.addressless.contains(&joining.join.name)
        {
            self.early = Some((active.clone(), joining.join.name.clone()));
        }
    }

    /// Goes by what NetworkManager's objects are now.
    fn look(&mut self, now: Instant) {
        if self.owner.is_none() {
            return;
        }
        self.choose();
        self.on(now);
        // A link its user ends, or that makes way for another, has the radio's state change first.
        let link = self.linked();
        let had = std::mem::replace(&mut self.link, link);
        if had && self.link_lost() {
            self.scans.broken(now);
        }
        if link && !had {
            self.let_in = self.active().map(str::to_owned);
        }
        if let Some(Joining {
            step: Step::Answered,
            active: Some(active),
            ..
        }) = &self.join
        {
            let state = self.objects.number(active, ACTIVE, "State");
            if state.is_none_or(|state| state == DEACTIVATED) {
                self.fail(JoinFailure::Other);
            }
        }
        self.associated();
        match self.standing() {
            Standing::Up { heard, active } => {
                let name = heard.network.name.clone();
                self.up(heard, active, now);
                if self.device("State") == CONNECTED {
                    self.early = None;
                    self.addressless.retain(|without| *without != name);
                    if self.join.is_none() && self.given_up.is_none() {
                        self.earlier = None;
                    }
                }
            }
            Standing::Down => self.down(),
            Standing::Unclear => {}
        }
        self.save();
    }

    fn up(&mut self, heard: Heard, active: String, now: Instant) {
        let ours = |joining: &&Joining| joining.active.as_ref() == Some(&active);
        let joined = self.join.as_ref().filter(ours).is_some_and(|joining| {
            if let Some(profile) = &joining.made {
                self.unsaved = Some((active.clone(), profile.clone()));
            }
            true
        });
        let same = |told: &Told| told.active == active && told.network.is(&heard.network);
        if !joined && self.told.as_ref().is_some_and(same) {
            return;
        }
        // The station goes by this order: a connection that takes another's place comes after the
        // end of that one, and only a change of its access point comes without.
        if self.told.as_ref().is_some_and(|told| told.active != active) {
            self.down();
        }
        if joined {
            self.join = None;
        }
        self.quality = Some(now + QUALITY_EVERY);
        self.last = Some(active.clone());
        self.leaving = false;
        self.told = Some(Told {
            network: heard.network.clone(),
            active,
        });
        self.tell();
    }

    /// Reports the connection as it is told of, with how it does.
    fn tell(&self) {
        if let Some(told) = &self.told
            && let Some(quality) = self.quality_now()
        {
            (self.reports)(Report::Connection(Some(Connection {
                network: told.network.clone(),
                quality,
            })));
        }
    }

    /// Whether the radio hears the access point it is on. NetworkManager holds the connection for
    /// 15 s after it does not, for the access point may come back, and has its last figures
    /// until then. That is not told as an end: macOS takes a network's addresses away at once.
    fn linked(&self) -> bool {
        // NMDeviceInterfaceFlags.
        const LOWER_UP: i64 = 2;
        let radio = self.radio.as_deref().unwrap_or_default();
        let flags = self.objects.number(radio, DEVICE, "InterfaceFlags");
        flags.is_none_or(|flags| flags & LOWER_UP != 0)
    }

    /// The host's Wi-Fi link is gone, and NetworkManager holds its connection for it to come back.
    fn link_lost(&self) -> bool {
        !self.linked() && self.device("State") == CONNECTED
    }

    /// Goes by the access point the radio is on, once it is connected.
    fn on(&mut self, now: Instant) {
        let old = std::mem::take(&mut self.read);
        let radio = self.radio.as_ref();
        let point = radio
            .filter(|_| self.device("State") == CONNECTED)
            .and_then(|radio| self.objects.object(radio, WIRELESS, "ActiveAccessPoint"));
        if point != self.strength.as_ref().map(|strength| &strength.point[..]) {
            self.strength = point.map(|point| Strength::new(point, old, now));
        }
    }

    fn percent(&self, point: &str) -> i64 {
        let percent = self.objects.number(point, ACCESS_POINT, "Strength");
        percent.unwrap_or(0)
    }

    /// The access point `path`, with the link's signal where the radio is on it.
    fn point(&self, path: &str) -> Option<Heard> {
        let mut heard = networks::heard(&self.objects, path)?;
        if let Some(strength) = self.strength.as_ref().filter(|s| s.point == path) {
            heard.network.signal = strength.signal(self.percent(path));
        }
        Some(heard)
    }

    /// Reads the link's signal, which the log is told of as it changes.
    fn measure(&mut self, now: Instant) {
        let Some(mut strength) = self.strength.take() else {
            return;
        };
        let percent = self.percent(&strength.point);
        strength.read(percent, now);
        let signal = strength.signal(percent);
        self.strength = Some(strength);
        let known = self.said.is_some_and(|(then, said)| {
            now.duration_since(then) < SAID_APART || said.abs_diff(signal) < SAID_BY
        });
        if !known {
            self.said = Some((now, signal));
            log::info!(target: "reims_vgpu::station",
                "station: the signal of the host's Wi-Fi link is {signal} dBm");
        }
    }

    fn quality_now(&self) -> Option<Quality> {
        let radio = self.radio.as_ref()?;
        let point = self.objects.object(radio, WIRELESS, "ActiveAccessPoint")?;
        let heard = self.point(point)?;
        let rate = self.objects.number(radio, WIRELESS, "Bitrate").unwrap_or(0);
        Some(networks::quality(&heard, rate))
    }

    fn down(&mut self) {
        self.quality = None;
        self.kept.clear();
        if self.told.take().is_some() {
            (self.reports)(Report::Connection(None));
        }
    }

    /// Saves the profile made for the guest once its connection is up; until then NetworkManager
    /// drops it by itself as the connection ends.
    fn save(&mut self) {
        let Some((active, profile)) = &self.unsaved else {
            return;
        };
        if !self.objects.has(active, ACTIVE) {
            self.unsaved = None;
        } else if self.active() == Some(active.as_str()) && self.device("State") == CONNECTED {
            const TO_DISK: u32 = 1;
            let profile = profile.clone();
            self.unsaved = None;
            if !self.trial {
                // No settings: those it has.
                let args = [Arg::Groups(&[]), Arg::Word(TO_DISK), Arg::Map(&[])];
                self.call(Call::Keep, &profile, PROFILE, "Update2", &args);
            }
        }
    }

    // Scans.

    /// Looks for networks, for the one named `name` too where it hides its name, or answers with
    /// what is known ([`Scans::due`]).
    pub(super) fn scan(&mut self, name: Option<&Name>, now: Instant) {
        self.scan = None;
        let allowed = self.rights.is_some_and(|rights| rights.scan);
        let radio = self.radio.clone().filter(|_| allowed && !self.elsewhere());
        let Some(radio) = radio else {
            (self.reports)(Report::ScanFailed);
            return;
        };
        let on = !matches!(self.standing(), Standing::Down);
        let heard = name.is_some_and(|name| {
            let mut heard = self.points().filter(|(_, heard)| heard.offered);
            heard.any(|(_, heard)| heard.network.name == *name)
                || self.kept_of(name).next().is_some()
        });
        let goes = self.files.go(now);
        if !self.scans.due(on, goes, name, heard, now) {
            self.networks();
            return;
        }
        self.ask_scan(&radio, name, now + SCAN_WITHIN);
    }

    /// Has `radio` scan, for the network named `name` too, to be answered by `due`.
    fn ask_scan(&mut self, radio: &str, name: Option<&Name>, due: Instant) {
        let names: Vec<&[u8]> = name.into_iter().map(Name::bytes).collect();
        let named = [("ssids", Arg::Blobs(&names))];
        let options: &[(&str, Arg<'_>)] = if names.is_empty() { &[] } else { &named };
        let args = [Arg::Map(options)];
        let serial = self.call(Call::Scan, radio, WIRELESS, "RequestScan", &args);
        self.scan = Some(Scan {
            serial,
            named: name.is_some(),
            asked: false,
            due,
        });
    }

    /// The radio has ended a scan, or iwd started one: what it hears then is what it has heard.
    fn scan_ended(&mut self, now: Instant) {
        self.scans.ended(now);
        // One that broke the link has heard little.
        if !self.link_lost() {
            self.kept.clear();
            self.kept.with(self.heard(), None);
        }
    }

    /// Whether NetworkManager has the radio from iwd: it knows the bands of every other.
    fn on_iwd(&self) -> bool {
        const BANDS_KNOWN: i64 = 0x100;
        let radio = self.radio.as_ref();
        let can = radio.and_then(|r| self.objects.number(r, WIRELESS, "WirelessCapabilities"));
        can.is_some_and(|can| can != 0 && can & BANDS_KNOWN == 0)
            || self.points().any(|(_, heard)| heard.of_iwd)
    }

    pub(super) fn stop_scan(&mut self) {
        self.scan = None;
    }

    /// Answers a scan that cannot be asked for, and the one that runs, as failed.
    pub(super) fn refuse_scan(&mut self) {
        self.scan = None;
        (self.reports)(Report::ScanFailed);
    }

    /// The access points the radio hears, by their paths.
    fn points(&self) -> impl Iterator<Item = (&str, Heard)> {
        let points = self
            .radio
            .as_ref()
            .and_then(|radio| self.objects.get(radio, WIRELESS, "AccessPoints"));
        points
            .map_or(&[][..], Value::list)
            .iter()
            .filter_map(|point| {
                let path = point.text()?;
                Some((path, self.point(path)?))
            })
    }

    /// The networks NetworkManager knows now.
    fn heard(&self) -> Vec<Network> {
        let radio = self.radio.as_ref();
        let on = radio.and_then(|r| self.objects.object(r, WIRELESS, "ActiveAccessPoint"));
        let mut networks: Vec<Network> = Vec::new();
        for (path, heard) in self.points() {
            let known = networks.iter().any(|known| known.is(&heard.network));
            if (heard.offered || on == Some(path)) && !known {
                networks.push(heard.network);
            }
        }
        networks
    }

    /// What is kept of the network `name`: nothing of the one the host is on.
    fn kept_of(&self, name: &Name) -> impl Iterator<Item = &Network> {
        let on = self.told.as_ref().map(|told| &told.network.name);
        self.kept.of(name, on)
    }

    fn networks(&mut self) {
        let on = self.told.as_ref().map(|told| &told.network.name);
        let networks = self.kept.with(self.heard(), on);
        (self.reports)(Report::Networks(networks));
    }

    // Joins.

    /// Joins, by the user's own profile for the network where there is one that fits. Not while the
    /// host connects by itself: that would end what its user has just chosen.
    pub(super) fn join(&mut self, join: Join, now: Instant) {
        if self.hosts_turn() {
            (self.reports)(Report::JoinFailed(JoinFailure::Other));
            return;
        }
        // macOS asks again by itself after a failure.
        if let Some(late) = self.join.as_mut().filter(|late| late.answer.is_none())
            && late.join.is(&join)
        {
            late.answer = Some(now + ANSWERS_WITHIN);
            return;
        }
        self.earlier = self.before();
        if let Some(Joining {
            active: Some(active),
            ..
        }) = self.join.take()
        {
            self.deactivate(&active);
        }
        self.joins += 1;
        let id = self.joins;
        let replaces = self.told.is_some() || self.earlier.is_some();
        let within = if replaces {
            REPLACE_WITHIN
        } else {
            JOIN_WITHIN
        };
        // One that goes with its connection is no profile the user saved: the one made for a
        // join just refused is there for a moment more, with the key that was refused.
        let saved = |path: &&str| !self.passing(path);
        let profiles = self.objects.with(PROFILE).filter(saved);
        let profiles: Vec<String> = profiles.map(str::to_owned).collect();
        let joining = self.join.insert(Joining {
            id,
            join,
            answer: Some(now + ANSWERS_WITHIN),
            due: now + within,
            level: None,
            other: None,
            step: Step::Choosing {
                left: profiles.len(),
                best: None,
            },
            active: None,
            made: None,
            asked_key: false,
            again: false,
        });
        let name = joining.join.name.clone();
        let allowed = self.rights.is_some_and(|rights| rights.control);
        if self.radio.is_none()
            || !allowed
            || self.elsewhere()
            || self.device("State") < DISCONNECTED
        {
            self.fail(JoinFailure::Other);
            return;
        }
        if let Some(told) = &self.told {
            if told.network.name == name && matches!(self.standing(), Standing::Up { .. }) {
                // The host is there already: its connection is left as it is.
                self.join = None;
                self.tell();
                return;
            }
            // A connection is not given up for a network the radio does not hear. One that hides
            // its name is heard once the guest has looked for it by its name.
            let kept = self.kept_of(&name).next();
            if kept.is_none() && !self.points().any(|(_, heard)| heard.network.name == name) {
                self.fail(JoinFailure::NotFound);
                return;
            }
        }
        for path in &profiles {
            let call = Call::Settings {
                join: id,
                path: path.clone(),
            };
            self.call(call, path, PROFILE, "GetSettings", &[]);
        }
        if profiles.is_empty() {
            self.make(now);
        }
    }

    /// Takes a profile's settings, and once all have come connects.
    fn saved(&mut self, id: u64, path: String, settings: Option<&Value>, now: Instant) {
        let radio = self.radio.clone().unwrap_or_default();
        let text = |of, name| self.objects.get(&radio, of, name).and_then(Value::text);
        let device = (text(DEVICE, "Interface"), text(WIRELESS, "PermHwAddress"));
        let Some(joining) = self.join.as_mut().filter(|joining| joining.id == id) else {
            return;
        };
        let Step::Choosing { left, best } = &mut joining.step else {
            return;
        };
        *left -= 1;
        if let Some(settings) = settings
            && let Some((priority, used)) = is_for(settings, &joining.join.name)
        {
            if key_management(settings) == way(joining.join.security) {
                joining.level = joining.level.max(Some(priority));
            } else {
                let other = joining.other.map_or(priority, |other| other.min(priority));
                joining.other = Some(other);
            }
            let better = best
                .as_ref()
                .is_none_or(|best| (priority, used) > (best.priority, best.used));
            if better && fits(settings, &joining.join, device) {
                *best = Some(Saved {
                    priority,
                    used,
                    path,
                });
            }
        }
        if *left > 0 {
            return;
        }
        match best.take() {
            Some(saved) => {
                joining.step = Step::Asked;
                // No access point: which one to use is the profile's to say.
                self.activate(Call::Activate { join: id }, &saved.path);
            }
            None => self.make(now),
        }
    }

    /// Connects by a saved profile. Which access point to use is the profile's to say.
    fn activate(&mut self, call: Call, profile: &str) {
        let radio = self.radio.clone().unwrap_or_default();
        let args = [Arg::Path(profile), Arg::Path(&radio), Arg::Path("/")];
        self.call(call, MANAGER_PATH, MANAGER, "ActivateConnection", &args);
    }

    /// Connects by a new profile, with the guest's key.
    fn make(&mut self, now: Instant) {
        let Some(joining) = &mut self.join else {
            return;
        };
        joining.step = Step::Asked;
        let id = joining.id;
        let serial = self.following();
        match self.new_profile(serial, now) {
            Ok(message) => self.send(serial, Call::Add { join: id }, &message),
            Err(failure) => {
                self.refused(id);
                self.fail(failure);
            }
        }
    }

    /// The call that makes a profile for the join and connects by it. NetworkManager drops the
    /// profile by itself where the connection does not come up ("volatile").
    fn new_profile(&self, serial: u32, now: Instant) -> Result<Secret, JoinFailure> {
        let joining = self.join.as_ref().ok_or(JoinFailure::Other)?;
        let radio = self.radio.as_deref().ok_or(JoinFailure::Other)?;
        if joining.due <= now {
            return Err(JoinFailure::Timeout);
        }
        let join = &joining.join;
        let points: Vec<(&str, Heard)> = self
            .points()
            .filter(|(_, heard)| heard.network.name == join.name)
            .collect();
        let fitting = points
            .iter()
            .filter(|(_, heard)| heard.offered && admits(heard.network.security, join.security));
        let point = fitting.max_by_key(|(_, heard)| {
            let asked = join.bssid == Some(heard.network.bssid);
            (asked, heard.network.signal)
        });
        if point.is_none() && !points.is_empty() {
            return Err(JoinFailure::Security);
        }
        let rights = self.rights.unwrap_or_default();
        let on_iwd = self.on_iwd();
        // iwd asks NetworkManager for a password and refuses a master key. That one it takes from
        // its own file for the network alone, which NetworkManager writes for a profile that is
        // everybody's, as every network iwd knows is.
        let by_file = on_iwd && matches!(join.key, Key::Pmk(_));
        if by_file && !rights.system {
            log::warn!(target: "reims_vgpu::station",
                "station: the host's Wi-Fi runs on iwd, which takes the key macOS gives only where \
                 this user may add networks for everybody: join the network on the host first");
            return Err(JoinFailure::Security);
        }
        let owner = match &self.user {
            _ if by_file => None,
            // One of this user alone, as the desktops make: that takes no administrator.
            Some(user) if rights.own => Some(format!("user:{user}:")),
            _ if rights.system => None,
            _ => {
                log::warn!(target: "reims_vgpu::station",
                    "station: the host lets this user save no network: only saved ones are joined");
                return Err(JoinFailure::Other);
            }
        };
        let key = match &join.key {
            Key::None => None,
            Key::Pmk(key) => Some(hex(key.bytes())),
            Key::Password(key) => Some(Secret::new(key.bytes())),
        };
        let key = match &key {
            // NetworkManager takes text alone.
            Some(key) => match std::str::from_utf8(key.bytes()) {
                Ok(key) if !key.contains('\0') => Some(key),
                _ => return Err(JoinFailure::Other),
            },
            None => None,
        };
        let priority = joining.priority();
        let mut connection = vec![
            ("type", Arg::Text("802-11-wireless")),
            (
                "autoconnect-priority",
                Arg::Int(priority.unwrap_or(PRIORITY_MIN) as i32),
            ),
        ];
        if priority.is_none() || self.trial {
            connection.push(("autoconnect", Arg::Bool(false)));
        }
        let owners = owner.as_deref().map(|owner| [owner]);
        if let Some(owners) = &owners {
            connection.push(("permissions", Arg::Texts(owners)));
        }
        let mut settings = vec![(
            "802-11-wireless",
            vec![("ssid", Arg::Bytes(join.name.bytes()))],
        )];
        if let Some(key) = key {
            let both = |network: &Network| network.security == Security::Wpa2Wpa3;
            let mixed = match point {
                Some((_, heard)) => both(&heard.network),
                None => self.kept_of(&join.name).any(both),
            };
            // A password that WPA2 takes too opens a network of both by whichever this radio has:
            // the guest cannot tell that it has no WPA3.
            let either =
                mixed && matches!(join.key, Key::Password(_)) && (8..=63).contains(&key.len());
            let security = if either {
                Security::Wpa2Wpa3
            } else {
                join.security
            };
            let way = way(security).ok_or(JoinFailure::Security)?;
            let mut security = vec![("key-mgmt", Arg::Text(way)), ("psk", Arg::Text(key))];
            if mixed && !on_iwd && matches!(join.key, Key::Pmk(_)) {
                // Without protected management frames NetworkManager offers no WPA3, which would
                // be chosen here, and which takes the password that WPA2's key was made of.
                const DISABLE: i32 = 1;
                security.push(("pmf", Arg::Int(DISABLE)));
            }
            settings.push(("802-11-wireless-security", security));
        }
        let mut options = vec![("persist", Arg::Text("volatile"))];
        if self.trial {
            for (family, method) in [("ipv4", "auto"), ("ipv6", "link-local")] {
                let ways = vec![
                    ("method", Arg::Text(method)),
                    ("never-default", Arg::Bool(true)),
                ];
                settings.push((family, ways));
            }
            options.push(("bind-activation", Arg::Text("dbus-client")));
        }
        settings.push(("connection", connection));
        let args = [
            Arg::Groups(&settings),
            Arg::Path(radio),
            Arg::Path(point.map_or("/", |(path, _)| *path)),
            Arg::Map(&options),
        ];
        let member = "AddAndActivateConnection2";
        let message = write_call(serial, MANAGER, MANAGER_PATH, MANAGER, member, &args);
        Ok(message)
    }

    /// NetworkManager connects for the join `id`.
    fn connecting(&mut self, id: u64, active: &str, made: Option<String>) {
        self.tried = Some(active.to_owned());
        if let Some(joining) = self.join.as_mut().filter(|joining| joining.id == id) {
            joining.step = Step::Answered;
            joining.active = Some(active.to_owned());
            joining.made = made;
            joining.asked_key = false;
            return;
        }
        // Given up since; a newer join goes back for itself.
        if self.given_up.as_ref().is_some_and(|over| over.id == id) {
            self.given_up = None;
        }
        self.over(Some(active));
    }

    /// NetworkManager has answered for a join that was given up; a newer one that runs goes back
    /// for itself.
    fn over(&mut self, tried: Option<&str>) {
        if self.join.is_none() {
            self.back(tried);
        } else if let Some(tried) = tried {
            self.deactivate(tried);
        }
    }

    /// Whether the host connects by itself, not for the guest: its user may have chosen a network,
    /// and be typing its key still.
    fn hosts_turn(&self) -> bool {
        let Some(active) = self.active() else {
            return false;
        };
        let profile = self.objects.object(active, ACTIVE, "Connection");
        (DISCONNECTED + 1..CONNECTED).contains(&self.device("State"))
            && self.told.is_none()
            && self.join.is_none()
            && self.given_up.is_none()
            && self.tried.as_deref() != Some(active)
            && (self.earlier.is_none() || profile != self.earlier.as_deref())
    }

    /// Reports it where the connection the station was told of ends by the host's user: they
    /// ended it, removed its profile, or chose another network.
    fn left(&mut self, reason: i64) {
        let guests = match reason {
            USER_REQUESTED | PROFILE_REMOVED => std::mem::take(&mut self.leaving),
            OTHER_CHOSEN => self.join.is_some() || self.given_up.is_some(),
            _ => return,
        };
        if !guests && self.last.is_some() && self.active() == self.last.as_deref() {
            (self.reports)(Report::Left);
        }
    }

    /// The radio went into `state`.
    fn device_is(&mut self, state: i64, reason: i64, now: Instant) {
        if state == ENDING {
            self.left(reason);
        }
        let on = self.active().map(str::to_owned);
        let on_iwd = self.on_iwd();
        if state == FAILED
            && let Some(ended) = on.as_deref().filter(|on| self.is_early(on))
            && let Some((_, name)) = self.early.take()
        {
            log::warn!(target: "reims_vgpu::station", reason:% = reason;
                "station: the host's connection to a network the guest joined ended before the \
                 host had an address there, for NetworkManager's reason {reason}");
            if !self.addressless.contains(&name) {
                self.addressless.push(name);
            }
            self.down();
            if self.join.is_none() {
                self.back(Some(ended));
                return;
            }
        }
        let Some(joining) = &mut self.join else {
            return;
        };
        if on.is_none() || on != joining.active || !matches!(joining.step, Step::Answered) {
            return;
        }
        let failure = match state {
            // NetworkManager gives this reason for every join that iwd says failed, one of a
            // network that never answered among them.
            FAILED if on_iwd && reason == NO_SECRETS && self.let_in != on => JoinFailure::Other,
            FAILED => match reason {
                // Of iwd's, the link came up first: the network answered, and the check of the
                // key had no good end. A network that went away in the middle of the check ends
                // the same way, and is told as a wrong key too (**measured**).
                NO_SECRETS => JoinFailure::Key,
                SUPPLICANT_TIMEOUT => JoinFailure::Timeout,
                SSID_NOT_FOUND => JoinFailure::NotFound,
                SUPPLICANT_CONFIG_FAILED => JoinFailure::Security,
                _ => JoinFailure::Other,
            },
            // NetworkManager goes into this state on the way to every network with a key, to
            // fetch the profile's own, from itself or the user's key store: no key was tried yet.
            // A key the network then refuses does not end the connecting: NetworkManager asks for
            // another ([`Follower::asked`]), as it does where a network did not answer in time.
            NEEDS_KEY => {
                let first = !std::mem::replace(&mut joining.asked_key, true);
                if first && reason != SUPPLICANT_DISCONNECT {
                    return;
                }
                JoinFailure::Key
            }
            _ => return,
        };
        log::info!(target: "reims_vgpu::station",
            "station: the host's connection for a join of the guest failed, for NetworkManager's \
             reason {reason}");
        // iwd asks for a password once after a key was wrong, whatever its file has by then, and
        // NetworkManager gives it the master key, which is none.
        let wants_password = on_iwd
            && reason == SUPPLICANT_FAILED
            && joining.asked_key
            && matches!(joining.join.key, Key::Pmk(_));
        let again = wants_password && std::mem::replace(&mut joining.again, true);
        if again {
            log::warn!(target: "reims_vgpu::station",
                "station: iwd wants the password itself, as for a network that offers WPA3, and \
                 this macOS gives only the key: join the network on the host first");
        }
        let own = joining.made.is_none();
        // The user's profile may hold a key that is not the network's any more. iwd does not say
        // so of a WPA3 password, nor where the profile has no key to give.
        let refused = failure == JoinFailure::Key || (on_iwd && reason == NO_SECRETS);
        let old_key = refused && own && !matches!(joining.join.key, Key::None);
        if old_key || (wants_password && !again && !own) {
            self.make(now);
        } else {
            self.fail(failure);
        }
    }

    fn fail(&mut self, failure: JoinFailure) {
        if self.join.is_some() {
            (self.reports)(Report::JoinFailed(failure));
            self.give_up_join();
        }
    }

    /// Answers a join that cannot be asked for, and the one it was to replace, as failed.
    pub(super) fn refuse_join(&mut self) {
        (self.reports)(Report::JoinFailed(JoinFailure::Timeout));
        self.give_up_join();
    }

    /// Ends the join that runs, and nothing else; nothing is reported of it. A connection from
    /// before that is still up stays, and one the join has taken the place of is made again.
    pub(super) fn give_up_join(&mut self) {
        let Some(joining) = self.join.take() else {
            return;
        };
        if matches!(joining.step, Step::Asked) {
            self.given_up = Some(joining);
        } else {
            self.back(joining.active.as_deref());
        }
    }

    /// The profile of the host's connection, up or being made, before a join; where another join
    /// has taken its place, running or failed, the one from before that.
    fn before(&self) -> Option<String> {
        let stands = self.told.is_some() && self.early.is_none();
        let tried = self.tried.as_deref().filter(|_| !stands);
        let on = self.active().filter(|on| tried != Some(*on));
        on.and_then(|on| self.objects.object(on, ACTIVE, "Connection"))
            .filter(|profile| !self.passing(profile))
            .map(str::to_owned)
            .or_else(|| self.earlier.clone())
    }

    /// Whether NetworkManager removes this profile as its connection ends.
    fn passing(&self, profile: &str) -> bool {
        const VOLATILE: i64 = 4;
        let flags = self.objects.number(profile, PROFILE, "Flags");
        flags.is_some_and(|flags| flags & VOLATILE != 0)
    }

    /// Ends what NetworkManager still tries for a join that is over, and makes the connection by
    /// the earlier profile again. NetworkManager ends a radio's connection as another one
    /// starts, and then goes by the profiles it may use unasked: it would not come back to one
    /// whose autoconnect is off, nor to this one where another in reach has a higher priority or
    /// was used later. Where the host has gone elsewhere since, it is left there.
    fn back(&mut self, tried: Option<&str>) {
        let before = self.earlier.clone();
        let on = self.active();
        let profile = on.and_then(|on| self.objects.object(on, ACTIVE, "Connection"));
        // The earlier one still ends to make room for the join's.
        let ending = self.device("State") == ENDING && profile == before.as_deref();
        let free = on.is_none() || on == tried || ending;
        match before {
            Some(before) if free && self.told.is_none() => {
                let tried = tried.map(str::to_owned);
                self.activate(Call::Back { tried }, &before);
            }
            _ => {
                if let Some(tried) = tried {
                    self.deactivate(tried);
                }
            }
        }
    }

    fn deactivate(&mut self, active: &str) {
        let args = [Arg::Path(active)];
        let member = "DeactivateConnection";
        self.call(Call::Told, MANAGER_PATH, MANAGER, member, &args);
    }

    /// Ends the connection, and any join, as a user does by hand: the radio then stays off every
    /// network until somebody joins one.
    pub(super) fn leave(&mut self) {
        self.join = None;
        self.given_up = None;
        self.earlier = None;
        self.addressless.clear();
        let allowed = self.rights.is_some_and(|rights| rights.control);
        let radio = self.radio.clone().filter(|_| allowed && !self.elsewhere());
        if let Some(radio) = radio {
            self.leaving = true;
            self.call(Call::Leave, &radio, DEVICE, "Disconnect", &[]);
        } else {
            // The guest is to hear of a connection that is still there.
            self.tell();
        }
    }

    // Time.

    /// When [`Follower::due`] has something to do.
    pub(super) fn next(&self) -> Option<Instant> {
        let scan = self.scan.as_ref().map(|scan| scan.due);
        let answer = self.join.as_ref().and_then(|join| join.answer);
        let join = self.join.as_ref().map(|join| join.due);
        let all = [scan, answer, join, self.quality];
        all.into_iter().flatten().min()
    }

    pub(super) fn due(&mut self, now: Instant) {
        if let Some(scan) = self.scan.take_if(|scan| scan.due <= now) {
            if scan.asked {
                if self.on_iwd() {
                    self.scan_ended(now);
                }
                self.networks();
            } else {
                (self.reports)(Report::ScanFailed);
            }
        }
        let answers = |join: &mut Joining| join.answer.take_if(|due| *due <= now);
        if self.join.as_ref().is_some_and(|join| join.due <= now) {
            self.fail(JoinFailure::Timeout);
        } else if self.join.as_mut().and_then(answers).is_some() {
            (self.reports)(Report::JoinLate);
        }
        if self.quality.is_some_and(|due| due <= now) {
            self.quality = Some(now + QUALITY_EVERY);
            if self.linked() {
                self.measure(now);
                if let Some(quality) = self.quality_now() {
                    (self.reports)(Report::Quality(quality));
                }
            }
        }
    }
}

fn write_call(
    serial: u32,
    destination: &str,
    path: &str,
    interface: &str,
    member: &str,
    args: &[Arg<'_>],
) -> Secret {
    let head = Head {
        path: Some(path.to_owned()),
        interface: Some(interface.to_owned()),
        member: Some(member.to_owned()),
        destination: Some(destination.to_owned()),
        ..Head::default()
    };
    bus::write(bus::CALL, serial, &head, args)
}

/// Says a refusal of the host's by its D-Bus name: its text may quote a network's name.
fn say(what: &str, error: &str) {
    log::warn!(target: "reims_vgpu::station", kind:% = error; "station: {what}: {error}");
}

/// GetPermissions' answer.
fn rights(args: Vec<Value>) -> Rights {
    let args = args.first();
    let says = |action: &str| {
        let name = format!("{MANAGER}.{action}");
        args.and_then(|rights| rights.at(&name)?.text())
    };
    Rights {
        control: says("network-control") == Some("yes"),
        // A NetworkManager that does not know the action lets everybody scan.
        scan: says("wifi.scan").is_none_or(|answer| answer == "yes"),
        own: says("settings.modify.own") == Some("yes"),
        system: says("settings.modify.system") == Some("yes"),
    }
}

/// Why a new profile was refused, by the error's last part.
fn refusal(error: &str) -> JoinFailure {
    match error.rsplit('.').next() {
        Some("InvalidProperty" | "InvalidSetting" | "MissingProperty" | "InvalidConnection") => {
            JoinFailure::Security
        }
        Some("SpecificObjectNotFound") => JoinFailure::NotFound,
        _ => JoinFailure::Other,
    }
}

/// Whether a profile is for the network `name`: its priority and the time it was last used, by
/// which NetworkManager puts profiles in order. The host's own hotspots and networks without
/// access points are not.
fn is_for(settings: &Value, name: &Name) -> Option<(i64, i64)> {
    let connection = settings.at("connection")?;
    let wireless = settings.at("802-11-wireless")?;
    let mode = wireless.at("mode").and_then(Value::text);
    if wireless.at("ssid")?.bytes()? != name.bytes()
        || !matches!(mode, None | Some("infrastructure"))
    {
        return None;
    }
    let number = |name| connection.at(name).and_then(Value::number).unwrap_or(0);
    Some((number("autoconnect-priority"), number("timestamp")))
}

/// How a profile gets into its network, by NetworkManager's name for it; None for an open one,
/// Enhanced Open among them.
fn key_management(settings: &Value) -> Option<&str> {
    let way = settings.at("802-11-wireless-security")?.at("key-mgmt")?;
    way.text().filter(|way| *way != "owe")
}

/// How a new profile for a network of this security gets into it.
fn way(security: Security) -> Option<&'static str> {
    match security {
        Security::Open => None,
        Security::Wpa2 | Security::Wpa2Wpa3 => Some("wpa-psk"),
        Security::Wpa3 => Some("sae"),
    }
}

/// Whether a profile for the network is one this join can use on `device`, given by its
/// interface's name and its lasting address: not one bound to another radio or to another access
/// point than the join's, nor one with a key where the network has none or the other way round.
fn fits(settings: &Value, join: &Join, device: (Option<&str>, Option<&str>)) -> bool {
    let get = |group, name| settings.at(group).and_then(|group| group.at(name));
    let interface = get("connection", "interface-name").and_then(Value::text);
    let address = |name| get("802-11-wireless", name).and_then(Value::bytes);
    let ours = |address: &[u8]| {
        let text: Vec<String> = address.iter().map(|byte| format!("{byte:02X}")).collect();
        device
            .1
            .is_some_and(|own| own.eq_ignore_ascii_case(&text.join(":")))
    };
    let open = key_management(settings).is_none();
    interface.is_none_or(|name| name.is_empty() || Some(name) == device.0)
        && address("mac-address").is_none_or(|bound| bound.is_empty() || ours(bound))
        && address("bssid")
            .is_none_or(|bound| bound.is_empty() || join.bssid.is_none_or(|bssid| bound == bssid))
        && open == (join.security == Security::Open)
}
