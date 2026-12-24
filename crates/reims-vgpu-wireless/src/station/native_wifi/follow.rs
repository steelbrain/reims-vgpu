//! What the radio does with what Windows says and what the station asks: plain state, on one
//! thread, whose time is given with each call. A call to Windows is answered at once, and what
//! comes of it is a notice ([`Follower::notice`]).

use std::time::{Duration, Instant};

use super::super::host::{Does, Kept, Scans, admits};
use super::super::{
    Band, Connection, Join, JoinFailure, Key, Name, Network, Quality, Report, Reports, Security,
};
use super::Refusal;
use super::calls::{
    Adapter, Attempt, BAD_PROFILE, Calls, Code, DENIED, Id, Link, Mode, NOT_CONNECTED, Notice,
    is_gone,
};
use super::points::{self, Heard, Ways, dbm, heard};
use super::profile::{New, Saved, free_name};

/// A scan is answered after this long with what is known: a driver is to be done within 4 s, by
/// the documentation of `WlanScan`.
const SCAN_WITHIN: Duration = Duration::from_secs(10);
/// A join has failed after this long: the guest's kext waits for 30 s.
const JOIN_WITHIN: Duration = Duration::from_secs(28);
/// And after this long where the join costs the host a connection: longer than a network that is
/// heard takes to let a station in, and no longer than the host has to be without.
const REPLACE_WITHIN: Duration = Duration::from_secs(15);
const QUALITY_EVERY: Duration = Duration::from_secs(5);
/// A connection Windows starts by itself is over or up after this long.
const HOSTS_WITHIN: Duration = Duration::from_secs(30);
/// What Windows does not say is asked for again after this long: the connection, where its
/// location setting has kept it back, and the service, where that has stopped.
const AGAIN: Duration = Duration::from_secs(5);

// WLAN_REASON_CODE.
const SUCCESS: u32 = 0;
const NETWORK_NOT_COMPATIBLE: u32 = 0x2_0001;
const PROFILE_NOT_COMPATIBLE: u32 = 0x2_0002;
const NOT_VISIBLE: u32 = 0x2_8002;
const NETWORK_NOT_AVAILABLE: u32 = 0x2_800b;
const KEY_MISMATCH: u32 = 0x2_800d;
const UNSUPPORTED_SECURITY_BY_OS: u32 = 0x3_0001;
const UNSUPPORTED_SECURITY: u32 = 0x3_0002;
const ASSOCIATION_TIMEOUT: u32 = 0x3_8003;
const SECURITY_FAILURE: u32 = 0x3_8006;
const SECURITY_TIMEOUT: u32 = 0x3_8007;
const ROAMING_FAILURE: u32 = 0x3_8008;
const ROAMING_SECURITY_FAILURE: u32 = 0x3_8009;
const DRIVER_DISCONNECTED: u32 = 0x3_800b;
const DRIVER_OPERATION_FAILURE: u32 = 0x3_800c;
const DISCONNECT_TIMEOUT: u32 = 0x3_800f;
const NO_VISIBLE_AP: u32 = 0x3_8014;
const KEY_SUCCESS_TIMEOUT: u32 = 0x4_8005;
const PSK_MISMATCH_SUSPECTED: u32 = 0x4_8014;

/// Opens Windows' Wi-Fi service.
pub(super) type Open = Box<dyn FnMut() -> Result<Box<dyn Calls>, Code>>;

/// What a join connects by.
enum Way {
    /// The user's own profile.
    Saved(String),
    /// A new one with the guest's key, to be saved by this name.
    New(String),
}

struct Joining {
    join: Join,
    due: Instant,
    way: Way,
    /// Windows has started on it: what it told before was of another.
    started: bool,
    /// Why a try of it failed.
    reason: u32,
}

impl Joining {
    fn is(&self, attempt: &Attempt) -> bool {
        match &self.way {
            Way::Saved(profile) => attempt.mode != Mode::Given && attempt.profile == *profile,
            Way::New(_) => attempt.mode == Mode::Given && attempt.name == self.join.name.bytes(),
        }
    }
}

/// The connection the station was told of.
struct Told {
    connection: Connection,
    /// The profile it was made by.
    profile: String,
}

pub(super) struct Follower {
    reports: Reports,
    open: Open,
    /// None while the service is gone.
    calls: Option<Box<dyn Calls>>,
    /// When to look for the service, or for a connection Windows did not tell of.
    again: Option<Instant>,
    radio: Option<Id>,
    told: Option<Told>,
    quality: Option<Instant>,
    /// Whether Windows' location setting lets this process see networks, once a call has shown it.
    seen: Option<bool>,
    /// The other codes a scan failed with, which the log has once each.
    codes: Vec<Code>,
    /// Whether the last scan heard any network, once one was read.
    any: Option<bool>,
    /// When the scan that runs is answered with what is known.
    scan: Option<Instant>,
    scans: Scans,
    kept: Kept,
    /// The network the last scan for the guest broke the link to, until the host is on one again.
    broken: Option<Name>,
    join: Option<Joining>,
    /// The profile of the connection the host had before the guest's joins, to go back to where
    /// they fail. It is kept until the host is connected again or the guest leaves, as a join may
    /// follow a failed one before the host is back.
    earlier: Option<String>,
    /// The connection by `earlier` is being made again, until then.
    back: Option<Instant>,
    /// Windows connects by itself, or for its user, until then.
    hosts: Option<Instant>,
    /// The host's user has chosen another network in place of the guest's join.
    chosen: bool,
    /// The guest has left the connection: its end is not the host's user's doing.
    leaving: bool,
}

impl Follower {
    pub(super) fn new(reports: Reports, open: Open) -> Follower {
        Follower {
            reports,
            open,
            calls: None,
            again: None,
            radio: None,
            told: None,
            quality: None,
            seen: None,
            codes: Vec::new(),
            any: None,
            scan: None,
            scans: Scans::default(),
            kept: Kept::default(),
            broken: None,
            join: None,
            earlier: None,
            back: None,
            hosts: None,
            chosen: false,
            leaving: false,
        }
    }

    fn report(&self, report: Report) {
        (self.reports)(report);
    }

    /// Opens the service, takes a radio and reports its connection.
    pub(super) fn begin(&mut self, now: Instant) -> Result<(), Refusal> {
        self.calls = Some((self.open)().map_err(|code| {
            log::warn!(target: "reims_vgpu::station", code:% = code;
                "station: Windows' Wi-Fi service does not open: error {code}");
            Refusal::NoService
        })?);
        self.choose(now);
        if self.calls.is_none() {
            return Err(Refusal::NoService);
        }
        self.radio.map(|_| ()).ok_or(Refusal::NoRadio)
    }

    /// Asks Windows about or of the radio. What fails with the service ends all there is.
    fn ask<T>(
        &mut self,
        now: Instant,
        ask: impl FnOnce(&mut dyn Calls, Id) -> Result<T, Code>,
    ) -> Result<T, Code> {
        let (Some(calls), Some(radio)) = (&mut self.calls, self.radio) else {
            return Err(NOT_CONNECTED);
        };
        let answer = ask(calls.as_mut(), radio);
        if let Err(code) = answer
            && is_gone(code)
        {
            log::warn!(target: "reims_vgpu::station", code:% = code;
                "station: Windows' Wi-Fi service is gone: no Wi-Fi until it is back");
            self.calls = None;
            self.lose();
            self.again = Some(now + AGAIN);
        }
        answer
    }

    /// The radio is gone, or the service, and all that ran on it.
    fn lose(&mut self) {
        self.radio = None;
        self.earlier = None;
        self.back = None;
        self.hosts = None;
        self.again = None;
        self.scans.forget();
        if self.scan.take().is_some() {
            self.report(Report::ScanFailed);
        }
        if self.join.take().is_some() {
            self.report(Report::JoinFailed(JoinFailure::Other));
        }
        self.down();
    }

    /// Takes a radio: the one there is, unless it is idle and another is connected; else a
    /// connected one before an idle one.
    fn choose(&mut self, now: Instant) {
        let Some(calls) = &mut self.calls else {
            return;
        };
        match calls.adapters() {
            Ok(adapters) => {
                let ours = |adapter: &&Adapter| self.radio == Some(adapter.id);
                let used = |adapter: &&Adapter| adapter.connected || self.join.is_some();
                let all = || adapters.iter();
                let radio = (all().filter(ours).find(used))
                    .or(all().find(|adapter| adapter.connected))
                    .or(all().find(ours))
                    .or(adapters.first());
                let id = radio.map(|adapter| adapter.id);
                if id != self.radio {
                    self.lose();
                    self.radio = id;
                }
                if let Some(id) = id {
                    self.scans.by(&id.to_le_bytes());
                }
                if radio.is_some_and(|radio| radio.connected) {
                    self.look(now);
                }
            }
            Err(code) => {
                if is_gone(code) {
                    self.calls = None;
                    self.lose();
                }
                self.again = Some(now + AGAIN);
            }
        }
    }

    /// Says once that Windows' location setting is in the way, and again where it was not since.
    fn denied(&mut self) {
        if self.seen.replace(false) != Some(false) {
            log::warn!(target: "reims_vgpu::station",
                "station: Windows doesn't let this process see Wi-Fi networks: its location setting \
                 is off for desktop apps");
        }
    }

    /// Says that the setting is no longer in the way, where the log has that it is: at the same
    /// level, as reims-ctl warns by the later of the two lines.
    fn allowed(&mut self) {
        if self.seen.replace(true) == Some(false) {
            log::warn!(target: "reims_vgpu::station",
                "station: Windows lets this process see Wi-Fi networks now");
        }
    }

    // The connection.

    /// Reads the connection and tells of it where it is another.
    fn look(&mut self, now: Instant) {
        self.again = None;
        match self.ask(now, |calls, radio| calls.link(radio)) {
            Ok(link) => self.up(&link, now),
            Err(code) if is_gone(code) => {}
            Err(NOT_CONNECTED) => self.down(),
            Err(code) => {
                // Once scans show it, the log goes by them alone.
                if code == DENIED && self.seen.is_none() {
                    self.denied();
                }
                // A connection that is not known cannot be told of, one made for a join neither.
                if self.join.as_ref().is_some_and(|joining| joining.started) {
                    self.fail(JoinFailure::Other, now);
                }
                self.again = Some(now + AGAIN);
            }
        }
    }

    fn up(&mut self, link: &Link, now: Instant) {
        let Some(network) = self.network(link, now) else {
            self.again = Some(now + AGAIN);
            return;
        };
        let joined = self
            .join
            .as_ref()
            .is_some_and(|joining| joining.started && joining.join.name == network.name);
        let told = self.told.as_ref();
        if !joined && told.is_some_and(|told| told.connection.network.is(&network)) {
            return;
        }
        // The station goes by this order: a connection that takes another's place comes after the
        // end of that one, and only a change of its access point comes without.
        let other = told.is_some_and(|told| told.connection.network.name != network.name);
        if other {
            self.down();
        }
        let left = (other || self.chosen) && !joined && link.mode != Mode::Auto;
        self.chosen = false;
        self.leaving = false;
        self.back = None;
        let made = match self.join.take_if(|_| joined).map(|joining| joining.way) {
            Some(Way::New(name)) => Some(name),
            _ => None,
        };
        if self.join.is_none() {
            self.earlier = None;
        }
        let quality = points::quality(&network, link);
        let quality = Quality {
            signal: network.signal,
            ..quality
        };
        // What was kept is of the place the host was in.
        if self.broken.take().is_some_and(|name| name != network.name) {
            self.kept.clear();
        }
        self.quality = Some(now + QUALITY_EVERY);
        self.told = Some(Told {
            connection: Connection { network, quality },
            profile: made.clone().unwrap_or_else(|| link.profile.clone()),
        });
        self.tell();
        if left {
            self.report(Report::Left);
        }
        if let Some(name) = made {
            self.keep(&name, now);
        }
    }

    /// The access point of a connection, as the radio hears it or else as the connection has it.
    fn network(&mut self, link: &Link, now: Instant) -> Option<Network> {
        let points = self.ask(now, |calls, radio| calls.points(radio));
        let on = points.unwrap_or_default().into_iter().find(|point| {
            point.bssid == link.bssid && (point.name == link.name || point.name.is_empty())
        });
        let on = on.and_then(|mut point| {
            point.name.clone_from(&link.name);
            Some(heard(&point)?.network)
        });
        if on.is_some() {
            return on;
        }
        let channel = self.ask(now, |calls, radio| calls.channel(radio)).ok()?;
        points::unheard(link, channel)
    }

    /// The name of the network the host is on.
    fn on(&self) -> Option<&Name> {
        self.told.as_ref().map(|told| &told.connection.network.name)
    }

    fn tell(&self) {
        if let Some(told) = &self.told {
            self.report(Report::Connection(Some(told.connection.clone())));
        }
    }

    fn down(&mut self) {
        self.quality = None;
        self.kept.clear();
        if self.told.take().is_some() {
            self.report(Report::Connection(None));
        }
    }

    /// Saves the new profile by which the host is connected now.
    fn keep(&mut self, profile: &str, now: Instant) {
        if let Err(code) = self.ask(now, |calls, radio| calls.keep(radio, profile)) {
            log::warn!(target: "reims_vgpu::station", code:% = code;
                "station: Windows did not save the network the guest joined: error {code}");
        }
    }

    // What Windows tells.

    /// Takes a notice of the radio `radio`.
    pub(super) fn notice(&mut self, radio: Id, notice: Notice, now: Instant) {
        if self.radio != Some(radio) {
            let another = match notice {
                Notice::Came => self.radio.is_none(),
                // Another radio is connected, and this one idle.
                Notice::Completed(attempt) => {
                    attempt.reason == SUCCESS && self.told.is_none() && self.join.is_none()
                }
                _ => false,
            };
            if another {
                self.choose(now);
            }
            return;
        }
        match notice {
            Notice::Scanned => {
                self.scans.ended(now);
                // Another's scan leaves what is kept: to read the networks each time would show
                // the user that the location is used, though the guest looks for none.
                if self.scan.take().is_some() {
                    // One that broke the link has heard little.
                    if self.broken.is_none() {
                        self.kept.clear();
                    }
                    self.networks(now);
                }
            }
            Notice::ScanFailed => {
                self.scans.ended(now);
                if self.scan.take().is_some() {
                    self.report(Report::ScanFailed);
                }
            }
            Notice::Started(attempt) => self.started(&attempt, now),
            Notice::TryFailed(attempt) => {
                if let Some(joining) = &mut self.join
                    && joining.started
                    && joining.is(&attempt)
                    && attempt.reason != SUCCESS
                {
                    joining.reason = attempt.reason;
                }
            }
            Notice::Completed(attempt) => self.completed(&attempt, now),
            Notice::Disconnected(attempt) => self.disconnected(&attempt, now),
            Notice::Came => {}
            Notice::Went => {
                self.lose();
                self.choose(now);
            }
        }
    }

    /// Whether the connection being made is the earlier one.
    fn is_back(&self, attempt: &Attempt) -> bool {
        self.back.is_some() && self.earlier.as_ref() == Some(&attempt.profile)
    }

    fn started(&mut self, attempt: &Attempt, now: Instant) {
        let back = self.is_back(attempt);
        match &mut self.join {
            Some(joining) if joining.is(attempt) => {
                joining.started = true;
                return;
            }
            // The join takes the place of what Windows starts by itself.
            Some(_) if attempt.mode == Mode::Auto => return,
            // The host's user has chosen another network: theirs is the one that counts.
            Some(_) => {
                self.join = None;
                self.report(Report::JoinFailed(JoinFailure::Other));
                self.chosen = true;
            }
            None if back => return,
            None => {}
        }
        self.earlier = None;
        self.back = None;
        self.hosts = Some(now + HOSTS_WITHIN);
    }

    fn completed(&mut self, attempt: &Attempt, now: Instant) {
        let up = attempt.reason == SUCCESS;
        let Some(joining) = &mut self.join else {
            self.hosts = None;
            if self.is_back(attempt) {
                self.back = None;
                self.earlier = None;
            }
            if up {
                self.look(now);
            } else {
                self.chosen = false;
            }
            return;
        };
        if !joining.is(attempt) {
            return;
        }
        if up {
            joining.started = true;
            self.look(now);
            return;
        }
        if !joining.started {
            return;
        }
        let failure = match failure(attempt.reason) {
            JoinFailure::Other => failure(joining.reason),
            failure => failure,
        };
        // The user's profile may hold a key that is not the network's any more.
        let other = matches!(joining.way, Way::Saved(_)) && !matches!(joining.join.key, Key::None);
        let joining = self.join.take_if(|_| other && failure == JoinFailure::Key);
        let made = match joining {
            Some(Joining { join, due, .. }) => self.make(join, due, now),
            None => Err(failure),
        };
        if let Err(failure) = made {
            self.join = None;
            self.report(Report::JoinFailed(failure));
            self.back(now);
        }
    }

    fn disconnected(&mut self, attempt: &Attempt, now: Instant) {
        let Some(told) = &self.told else {
            return;
        };
        if attempt.name != told.connection.network.name.bytes() && !attempt.name.is_empty() {
            return;
        }
        let name = told.connection.network.name.clone();
        let ours = std::mem::take(&mut self.leaving) || self.join.is_some() || self.back.is_some();
        let lost = !ours && is_loss(attempt.reason);
        if lost && self.scans.broken(now) {
            // The link comes back, and the next scan is far away: what was heard stays.
            let kept = std::mem::take(&mut self.kept);
            self.down();
            self.kept = kept;
            self.broken = Some(name);
        } else {
            self.down();
        }
        if !ours {
            self.earlier = None;
            if !lost {
                self.report(Report::Left);
            }
        }
    }

    // Scans.

    /// The access points the radio hears.
    fn points(&mut self, now: Instant) -> Result<Vec<Heard>, Code> {
        let points = self.ask(now, |calls, radio| calls.points(radio))?;
        Ok(points.iter().filter_map(heard).collect())
    }

    /// Answers a scan with what the radio has heard.
    fn networks(&mut self, now: Instant) {
        let points = match self.points(now) {
            Ok(points) => points,
            Err(code) => {
                self.unscanned(code);
                return;
            }
        };
        self.allowed();
        self.any(!points.is_empty());
        let on = self.told.as_ref().map(|told| &told.connection.network);
        let mut networks: Vec<Network> = Vec::new();
        for heard in points {
            let network = heard.network;
            let shown = heard.offered || on.is_some_and(|on| on.is(&network));
            if shown && !networks.iter().any(|known| known.is(&network)) {
                networks.push(network);
            }
        }
        let on = on.map(|on| &on.name);
        let networks = self.kept.with(networks, on);
        self.report(Report::Networks(networks));
    }

    fn unscanned(&mut self, code: Code) {
        if code == DENIED {
            self.denied();
        } else if !self.codes.contains(&code) {
            self.codes.push(code);
            log::warn!(target: "reims_vgpu::station", code:% = code;
                "station: Windows does not scan or tell what it heard: error {code}");
        }
        self.report(Report::ScanFailed);
    }

    /// Says when Windows starts and ends telling of no network at all: one that keeps them from
    /// this process without an error looks so.
    fn any(&mut self, any: bool) {
        if self.any.replace(any).unwrap_or(true) != any {
            log::info!(target: "reims_vgpu::station", any = any;
                "station: Windows tells of {} network near the host", if any { "a" } else { "no" });
        }
    }

    // Joins.

    /// Joins, by the user's own profile for the network where there is one that fits. Another
    /// connection may still be `running` that Windows makes for the guest.
    fn start(&mut self, mut join: Join, running: bool, now: Instant) -> Result<(), JoinFailure> {
        if let Some(told) = &self.told {
            self.earlier = Some(told.profile.clone());
            if told.connection.network.name == join.name && !running {
                // The host is there already: its connection is left as it is.
                self.earlier = None;
                self.tell();
                return Ok(());
            }
        }
        let points = self.points(now);
        if self.told.is_some() {
            // A connection is not given up for a network the radio does not hear. One that hides
            // its name is heard once the guest has looked for it by its name.
            let points = points.as_ref().map_err(|_| JoinFailure::Other)?;
            let kept = self.kept.of(&join.name, self.on()).next();
            if kept.is_none() && !points.iter().any(|heard| heard.network.name == join.name) {
                return Err(JoinFailure::NotFound);
            }
        }
        // A password opens a network of WPA2 and WPA3 by either, and the guest, which asks for
        // WPA3, cannot tell that this radio has none.
        let either =
            |network: &Network| network.name == join.name && network.security == Security::Wpa2Wpa3;
        if matches!(join.key, Key::Password(_))
            && (points.is_ok_and(|points| points.iter().any(|heard| either(&heard.network)))
                || self.kept.of(&join.name, self.on()).any(either))
        {
            join.security = Security::Wpa2Wpa3;
        }
        let within = match self.earlier {
            Some(_) => REPLACE_WITHIN,
            None => JOIN_WITHIN,
        };
        let due = now + within;
        let mut saved = self.saved(&join.name, now).into_iter();
        let fits = |saved: &(String, Option<Security>)| {
            saved
                .1
                .is_some_and(|security| admits(security, join.security))
        };
        let Some((profile, _)) = saved.find(fits) else {
            return self.make(join, due, now);
        };
        self.ask(now, |calls, radio| calls.connect(radio, &profile))
            .map_err(unmade)?;
        self.join = Some(Joining {
            join,
            due,
            way: Way::Saved(profile),
            started: false,
            reason: SUCCESS,
        });
        Ok(())
    }

    /// The user's profiles for a network, the one Windows likes best first, and how each gets in.
    fn saved(&mut self, name: &Name, now: Instant) -> Vec<(String, Option<Security>)> {
        let profiles = self.ask(now, |calls, radio| calls.profiles(radio));
        let mut saved = Vec::new();
        for profile in profiles.unwrap_or_default() {
            // One whose settings Windows does not show is not used.
            let xml = self.ask(now, |calls, radio| calls.profile(radio, &profile));
            if let Some(read) = xml.ok().and_then(|xml| Saved::read(&xml))
                && read.is_for(name)
            {
                saved.push((profile, read.security()));
            }
        }
        saved
    }

    /// Joins by a new profile with the guest's key.
    fn make(&mut self, mut join: Join, due: Instant, now: Instant) -> Result<(), JoinFailure> {
        let points = self.points(now).unwrap_or_default();
        let named: Vec<&Heard> = points
            .iter()
            .filter(|heard| heard.network.name == join.name)
            .collect();
        let fitting = named
            .iter()
            .filter(|heard| heard.offered && admits(heard.network.security, join.security));
        let nearest = fitting.max_by_key(|heard| {
            let asked = join.bssid == Some(heard.network.bssid);
            (asked, heard.network.signal)
        });
        if nearest.is_none() && !named.is_empty() {
            return Err(JoinFailure::Security);
        }
        let ways: Option<Ways> = nearest.map(|heard| heard.ways);
        // An open network named as the user's own must not be the one the host joins by itself.
        let another = |saved: &(String, Option<Security>)| {
            !saved
                .1
                .is_some_and(|security| admits(security, join.security))
        };
        let auto = !self.saved(&join.name, now).iter().any(another);
        // 6 GHz has WPA3 alone, so a radio that hears the network there does that, and a profile
        // for WPA2 would keep it from there.
        let six = |network: &Network| network.band == Band::Six;
        let six = named.iter().any(|heard| six(&heard.network))
            || self.kept.of(&join.name, self.on()).any(six);
        if six && join.security == Security::Wpa2Wpa3 {
            join.security = Security::Wpa3;
        }
        let taken = self
            .ask(now, |calls, radio| calls.profiles(radio))
            .map_err(|_| JoinFailure::Other)?;
        let name = free_name(&join.name, &taken);
        let xml = New {
            join: &join,
            name: &name,
            ways,
            auto,
        }
        .xml()?;
        self.ask(now, |calls, radio| calls.connect_by(radio, &xml))
            .map_err(unmade)?;
        self.join = Some(Joining {
            join,
            due,
            way: Way::New(name),
            started: false,
            reason: SUCCESS,
        });
        Ok(())
    }

    /// The join that runs has failed, and Windows still tries it.
    fn fail(&mut self, failure: JoinFailure, now: Instant) {
        if self.join.take().is_some() {
            self.report(Report::JoinFailed(failure));
            self.end(now);
        }
    }

    /// Ends what Windows makes for the guest, and goes back to the connection from before that.
    fn end(&mut self, now: Instant) {
        if self.earlier.is_some() {
            self.back(now);
        } else if let Err(code) = self.ask(now, |calls, radio| calls.disconnect(radio)) {
            log::warn!(target: "reims_vgpu::station", code:% = code;
                "station: Windows did not end a join that is over: error {code}");
        }
    }

    /// Makes the connection from before the joins again: Windows may not by itself, as where the
    /// user has it join that network by hand alone.
    fn back(&mut self, now: Instant) {
        let Some(profile) = self.earlier.clone() else {
            return;
        };
        match self.ask(now, |calls, radio| calls.connect(radio, &profile)) {
            Ok(()) => self.back = Some(now + HOSTS_WITHIN),
            Err(code) => {
                self.earlier = None;
                log::warn!(target: "reims_vgpu::station", code:% = code;
                    "station: Windows does not go back to the network it was on: error {code}");
            }
        }
    }

    // Time.

    /// When [`Follower::due`] has something to do.
    pub(super) fn next(&self) -> Option<Instant> {
        let join = self.join.as_ref().map(|joining| joining.due);
        [
            self.again,
            self.quality,
            self.scan,
            join,
            self.back,
            self.hosts,
        ]
        .into_iter()
        .flatten()
        .min()
    }

    pub(super) fn due(&mut self, now: Instant) {
        if self.again.take_if(|due| *due <= now).is_some() {
            if self.calls.is_none() {
                self.calls = (self.open)().ok();
            }
            if self.calls.is_none() {
                self.again = Some(now + AGAIN);
            } else {
                self.choose(now);
            }
        }
        if self.scan.take_if(|due| *due <= now).is_some() {
            self.networks(now);
        }
        if let Some(joining) = self.join.as_ref().filter(|joining| joining.due <= now) {
            // Windows may have told of a try that failed, and still make more.
            let failure = match failure(joining.reason) {
                JoinFailure::Other => JoinFailure::Timeout,
                failure => failure,
            };
            self.fail(failure, now);
        }
        if self.back.take_if(|due| *due <= now).is_some() {
            self.earlier = None;
        }
        self.hosts.take_if(|due| *due <= now);
        if self.quality.is_some_and(|due| due <= now) {
            self.quality = Some(now + QUALITY_EVERY);
            self.measure(now);
        }
    }

    /// Says how the connection does. The rates are those from its start: Windows shows that it
    /// uses the location as often as the connection itself is read.
    fn measure(&mut self, now: Instant) {
        let signal = self.ask(now, |calls, radio| calls.signal(radio));
        if signal == Err(NOT_CONNECTED) {
            // Its end was not told: nothing says whose doing it was.
            self.down();
            return;
        }
        let Some(told) = &mut self.told else {
            return;
        };
        if let Ok(signal) = signal {
            told.connection.quality.signal = dbm(signal);
        }
        let quality = told.connection.quality;
        self.report(Report::Quality(quality));
    }
}

impl Does for Follower {
    fn scan(&mut self, name: Option<&Name>, now: Instant) {
        self.scan = None;
        let name = name.filter(|name| !name.bytes().is_empty());
        // Also while it is about to be.
        let on = self.told.is_some()
            || self.join.is_some()
            || self.back.is_some()
            || self.hosts.is_some();
        let heard = name.is_some_and(|name| {
            let points = self.points(now).unwrap_or_default();
            let mut offered = points.iter().filter(|heard| heard.offered);
            offered.any(|heard| heard.network.name == *name)
                || self.kept.of(name, self.on()).next().is_some()
        });
        if !self.scans.due(on, name, heard, now) {
            self.networks(now);
            return;
        }
        self.broken = None;
        let name = name.map(Name::bytes);
        match self.ask(now, |calls, radio| calls.scan(radio, name)) {
            Ok(()) => self.scan = Some(now + SCAN_WITHIN),
            Err(code) => {
                self.scans.forget();
                self.unscanned(code);
            }
        }
    }

    fn stop_scan(&mut self) {
        self.scan = None;
    }

    fn join(&mut self, join: Join, now: Instant) {
        if self.hosts.is_some_and(|until| until > now) {
            // It would end what the host's user has just chosen.
            self.report(Report::JoinFailed(JoinFailure::Other));
            return;
        }
        let running = self.join.take().is_some() || self.back.take().is_some();
        let Err(failure) = self.start(join, running, now) else {
            return;
        };
        self.report(Report::JoinFailed(failure));
        if running {
            self.end(now);
        } else if self.told.is_some() {
            // The connection was not given up for it.
            self.earlier = None;
        } else {
            self.back(now);
        }
    }

    fn give_up_join(&mut self, now: Instant) {
        if self.join.take().is_some() {
            self.end(now);
        }
    }

    /// Ends the connection, and any join, as a user does by hand. One that Windows makes for the
    /// host's user is left alone.
    fn leave(&mut self, now: Instant) {
        let running = self.join.take().is_some() || self.back.take().is_some();
        self.earlier = None;
        self.leaving = self.told.is_some();
        if !running && !self.leaving {
            return;
        }
        if self
            .ask(now, |calls, radio| calls.disconnect(radio))
            .is_err()
        {
            self.leaving = false;
            // The guest is to hear of a connection that is still there.
            self.tell();
        }
    }
}

/// Why a join failed, by the reason Windows gives.
fn failure(reason: u32) -> JoinFailure {
    match reason {
        KEY_MISMATCH
        | PSK_MISMATCH_SUSPECTED
        | KEY_SUCCESS_TIMEOUT
        | SECURITY_FAILURE
        | SECURITY_TIMEOUT => JoinFailure::Key,
        NOT_VISIBLE | NO_VISIBLE_AP | NETWORK_NOT_AVAILABLE => JoinFailure::NotFound,
        ASSOCIATION_TIMEOUT => JoinFailure::Timeout,
        UNSUPPORTED_SECURITY
        | UNSUPPORTED_SECURITY_BY_OS
        | NETWORK_NOT_COMPATIBLE
        | PROFILE_NOT_COMPATIBLE => JoinFailure::Security,
        _ => JoinFailure::Other,
    }
}

/// Why Windows did not start on a join.
fn unmade(code: Code) -> JoinFailure {
    match code {
        BAD_PROFILE => JoinFailure::Security,
        _ => JoinFailure::Other,
    }
}

/// Whether the reason for a connection's end is that it was lost, and not that somebody ended it.
fn is_loss(reason: u32) -> bool {
    matches!(
        reason,
        ROAMING_FAILURE
            | ROAMING_SECURITY_FAILURE
            | DRIVER_DISCONNECTED
            | DRIVER_OPERATION_FAILURE
            | DISCONNECT_TIMEOUT
            | ASSOCIATION_TIMEOUT
            | SECURITY_FAILURE
            | SECURITY_TIMEOUT
            | NOT_VISIBLE
            | NO_VISIBLE_AP
            | NETWORK_NOT_AVAILABLE
    )
}
