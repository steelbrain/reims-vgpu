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
    Act, Acted, Adapter, Attempt, BAD_PROFILE, Calls, Code, DENIED, Id, Link, Mode, NOT_CONNECTED,
    Notice, is_gone,
};
use super::points::{self, Heard, Ways, dbm, heard};
use super::profile::{New, Saved, free_name};
use crate::awdl::Files;

/// A scan is answered after this long with what is known: a driver is to be done within 4 s, by
/// the documentation of `WlanScan`.
const SCAN_WITHIN: Duration = Duration::from_secs(10);
/// A join has failed after this long: macOS gives one up 10.2 s after it asked (**measured**, on
/// 26.7.2 alone), and the guest is to be told before. Windows' own second try of a network came 3.3 s
/// after the first (**measured**).
const JOIN_WITHIN: Duration = Duration::from_secs(8);
/// Then its try is ended, and Windows says why it had not come about within 0.6 s (**measured**, of a
/// key the network refused, which it says no earlier). The guest's answer waits for that, and is
/// still in time.
const REASON_WITHIN: Duration = Duration::from_millis(1200);
/// A join that is over is no more Windows' business after this long: a driver that had failed ended
/// one 33 s after its start (**measured**).
const ENDS_WITHIN: Duration = Duration::from_secs(40);
/// For this long after the radio heard a network last, a scan on no network that fails is answered
/// with it, and for as long after a join that failed one that misses it: after a join that a driver
/// failed in, the scans heard nothing (**measured**). It is no longer, as the network may be gone.
const HEARD_FOR: Duration = Duration::from_secs(30);
/// The log says that the radio finds no networks once its scans have failed for this long, none
/// between them well. Windows itself scans once a minute where it is on no network (**measured**).
const DEAF_AFTER: Duration = Duration::from_mins(2);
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

/// How a new profile handles WPA2/WPA3 transition-mode fallback on a mixed network.
#[derive(Clone, Copy)]
struct Fallback {
    transition: Option<bool>,
    allow_retry: bool,
    prior_failure: Option<JoinFailure>,
}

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
    /// It took the place of a try that Windows may still be at.
    over: bool,
    /// Windows has started on it: what it told before was of another.
    started: bool,
    /// Its time is over and its try is being ended: Windows is about to say why it failed.
    ending: bool,
    /// Why a try of it failed.
    reason: u32,
    /// Fallback `transitionMode` option to retry once if the first new-profile auth mode fails.
    fallback_transition: Option<bool>,
    /// Failure reported by the first attempt before retrying with `fallback_transition`.
    prior_failure: Option<JoinFailure>,
}

impl Joining {
    fn is(&self, attempt: &Attempt) -> bool {
        match &self.way {
            Way::Saved(profile) => attempt.mode != Mode::Given && attempt.profile == *profile,
            Way::New(profile) => {
                (attempt.mode == Mode::Given && attempt.name == self.join.name.bytes())
                    || (attempt.mode == Mode::Saved && attempt.profile == *profile)
            }
        }
    }

    /// Whether it is tried with the key of the user's profile, and the guest has one of its own.
    fn by_another_key(&self) -> bool {
        matches!(self.way, Way::Saved(_)) && !matches!(self.join.key, Key::None)
    }
}

/// What the last [`Act`] is for.
enum Doing {
    Join,
    /// The way back to the connection from before the joins.
    Back,
    /// The end of a join.
    End,
    /// The end of the connection, which the guest left.
    Leave,
}

/// The connection the station was told of.
struct Told {
    connection: Connection,
    /// The profile it was made by.
    profile: String,
}

pub(super) struct Follower {
    reports: Reports,
    files: Files,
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
    /// The errors of Windows' calls, and the reasons of scans that failed, which the log has once
    /// each.
    errors: Vec<(&'static str, Code)>,
    /// Whether the last scan heard any network, once one was read.
    any: Option<bool>,
    /// When the first scan failed since one ended well, and whether the log has been told
    /// ([`DEAF_AFTER`]).
    deaf: Option<(Instant, bool)>,
    /// When the scan that runs is answered with what is known.
    scan: Option<Instant>,
    scans: Scans,
    kept: Kept,
    /// What the radio has heard of the networks that are offered, and when Windows' list had it
    /// last.
    heard: Vec<(Network, Instant)>,
    /// Scans may miss a network until then, as a join has failed.
    misses: Option<Instant>,
    /// Profiles whose key a network refused so late that the guest's own could not be tried in the
    /// same join: the next is by the guest's.
    stale: Vec<String>,
    /// The network the last scan for the guest broke the link to, until the host is on one again.
    broken: Option<Name>,
    join: Option<Joining>,
    /// A join that is over while Windows is still at it, until then: what Windows tells of it is
    /// not its user's doing.
    ended: Option<(Joining, Instant)>,
    /// The last [`Act`], by its number.
    doing: Option<(u32, Doing)>,
    acts: u32,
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
    pub(super) fn new(reports: Reports, files: Files, open: Open) -> Follower {
        Follower {
            reports,
            files,
            open,
            calls: None,
            again: None,
            radio: None,
            told: None,
            quality: None,
            seen: None,
            errors: Vec::new(),
            any: None,
            deaf: None,
            scan: None,
            scans: Scans::default(),
            kept: Kept::default(),
            heard: Vec::new(),
            misses: None,
            stale: Vec::new(),
            broken: None,
            join: None,
            ended: None,
            doing: None,
            acts: 0,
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

    /// Asks Windows about or of the radio, for `what`. What fails with the service ends all there is.
    fn ask<T>(
        &mut self,
        what: &'static str,
        now: Instant,
        ask: impl FnOnce(&mut dyn Calls, Id) -> Result<T, Code>,
    ) -> Result<T, Code> {
        let (Some(calls), Some(radio)) = (&mut self.calls, self.radio) else {
            return Err(NOT_CONNECTED);
        };
        let answer = ask(calls.as_mut(), radio);
        if let Err(code) = answer
            && !self.gone(code, now)
            && !matches!(code, DENIED | NOT_CONNECTED)
            && self.is_new(what, code)
        {
            log::warn!(target: "reims_vgpu::station", code:% = code;
                "station: Windows did not answer for {what}: error {code}");
        }
        answer
    }

    /// Whether the log has not had this error of `what` yet.
    fn is_new(&mut self, what: &'static str, code: Code) -> bool {
        let new = !self.errors.contains(&(what, code));
        if new {
            self.errors.push((what, code));
        }
        new
    }

    /// Whether `code` says that the service is gone, which ends all there is.
    fn gone(&mut self, code: Code, now: Instant) -> bool {
        let gone = is_gone(code);
        if gone {
            log::warn!(target: "reims_vgpu::station", code:% = code;
                "station: Windows' Wi-Fi service is gone: no Wi-Fi until it is back");
            self.calls = None;
            self.lose();
            self.again = Some(now + AGAIN);
        }
        gone
    }

    /// Has Windows do `act`, in the place of what it has not begun. How that went comes as a notice
    /// ([`Follower::acted`]).
    fn act(&mut self, act: Act, doing: Doing) -> Result<(), JoinFailure> {
        let (Some(calls), Some(radio)) = (&mut self.calls, self.radio) else {
            return Err(JoinFailure::Other);
        };
        self.acts = self.acts.wrapping_add(1);
        self.doing = Some((self.acts, doing));
        calls.act(radio, act, self.acts);
        Ok(())
    }

    /// The radio is gone, or the service, and all that ran on it.
    fn lose(&mut self) {
        let old_radio = self.radio.take();
        self.earlier = None;
        self.back = None;
        self.hosts = None;
        self.again = None;
        self.ended = None;
        self.doing = None;
        self.heard.clear();
        self.scans.forget();
        if self.scan.take().is_some() {
            self.report(Report::ScanFailed);
        }
        if let Some(joining) = self.join.take() {
            if let (Some(calls), Some(radio), Way::New(profile)) =
                (&mut self.calls, old_radio, &joining.way)
            {
                let _ = calls.forget(radio, profile);
            }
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
        match self.ask("the connection", now, |calls, radio| calls.link(radio)) {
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
        if joined {
            self.ended = None;
        }
        self.misses = None;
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
        let points = self.ask("its networks", now, |calls, radio| calls.points(radio));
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
        let channel = self
            .ask("the channel", now, |calls, radio| calls.channel(radio))
            .ok()?;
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
        // Windows' error is in the log.
        let _ = self.ask("the saving of a joined network", now, |calls, radio| {
            calls.keep(radio, profile)
        });
    }

    /// Removes a temporary user profile after a failed or aborted join.
    fn forget(&mut self, profile: &str, now: Instant) {
        let _ = self.ask("removing a failed profile", now, |calls, radio| {
            calls.forget(radio, profile)
        });
    }

    fn forget_joining(&mut self, joining: &Joining, now: Instant) {
        if let Way::New(profile) = &joining.way {
            self.forget(profile, now);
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
        note(&notice);
        match notice {
            Notice::Scanned => {
                self.scans.ended(now);
                self.hears();
                // Another's scan leaves what is kept: to read the networks each time would show
                // the user that the location is used, though the guest looks for none.
                if self.scan.take().is_some() {
                    // One that broke the link has heard little.
                    if self.broken.is_none() {
                        self.kept.clear();
                    }
                    self.networks(true, now);
                }
            }
            Notice::ScanFailed(reason) => {
                self.scans.ended(now);
                if self.is_new("a scan", reason) {
                    log::warn!(target: "reims_vgpu::station", reason;
                        "station: Windows says that a scan failed, reason 0x{reason:x}");
                }
                self.hears_nothing(reason, now);
                if self.scan.take().is_some() {
                    self.networks(false, now);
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
            Notice::Acted(acted) => self.acted(&acted, now),
        }
    }

    /// Windows has begun what [`Follower::act`] asked, or has refused it.
    fn acted(&mut self, acted: &Acted, now: Instant) {
        let doing = self.doing.take_if(|(number, _)| *number == acted.number);
        let Err(code) = acted.result else {
            return;
        };
        if self.gone(code, now) {
            return;
        }
        match doing {
            Some((_, Doing::Join)) => {
                if let Some(joining) = self.join.take() {
                    self.forget_joining(&joining, now);
                    self.refuse(unmade(code), joining.over, now);
                }
            }
            Some((_, Doing::Back)) => {
                self.back = None;
                self.earlier = None;
            }
            // The guest is to hear of a connection that is still there.
            Some((_, Doing::Leave)) => {
                self.leaving = false;
                self.tell();
            }
            Some((_, Doing::End)) | None => {}
        }
    }

    /// Whether Windows may still be at a join that is over.
    fn ends(&self, now: Instant) -> bool {
        self.ended.as_ref().is_some_and(|(_, until)| now < *until)
    }

    /// Whether a notice is of that one.
    fn is_ended(&self, attempt: &Attempt, now: Instant) -> bool {
        let ended = self.ended.as_ref();
        self.ends(now) && ended.is_some_and(|(joining, _)| joining.is(attempt))
    }

    /// Whether the connection being made is the earlier one.
    fn is_back(&self, attempt: &Attempt) -> bool {
        self.back.is_some() && self.earlier.as_ref() == Some(&attempt.profile)
    }

    fn started(&mut self, attempt: &Attempt, now: Instant) {
        let back = self.is_back(attempt);
        if let Some(joining) = self.join.as_mut().filter(|joining| joining.is(attempt)) {
            joining.started = true;
            return;
        }
        match &self.join {
            // The join takes the place of what Windows starts by itself, and of the one before.
            Some(_) if attempt.mode == Mode::Auto || self.is_ended(attempt, now) => return,
            // The host's user has chosen another network: theirs is the one that counts.
            Some(_) => {
                if let Some(joining) = self.join.take() {
                    self.forget_joining(&joining, now);
                }
                self.report(Report::JoinFailed(JoinFailure::Other));
                self.chosen = true;
            }
            None if back || self.is_ended(attempt, now) => return,
            None => {}
        }
        self.earlier = None;
        self.back = None;
        self.hosts = Some(now + HOSTS_WITHIN);
    }

    fn completed(&mut self, attempt: &Attempt, now: Instant) {
        let up = attempt.reason == SUCCESS;
        if self.join.is_none() && self.is_ended(attempt, now) {
            self.ended = None;
            // It came about after all: the host is not to stay on it, whatever Windows did first.
            if up && self.back.is_none() {
                self.leaving = true;
                let _ = self.act(Act::End, Doing::End);
            }
            return;
        }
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
        if up && joining.ending {
            // It came about after all, as its end was on the way.
            self.fail(JoinFailure::Timeout, now);
            self.ended = None;
            if self.back.is_none() {
                self.leaving = true;
                let _ = self.act(Act::End, Doing::End);
            }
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
        if joining.ending {
            let failure = match failure {
                JoinFailure::Other => JoinFailure::Timeout,
                failure => failure,
            };
            self.fail(failure, now);
            self.ended = None;
            return;
        }
        // The user's profile may hold a key that is not the network's any more.
        let other = joining.by_another_key();
        let alt_transition = joining.fallback_transition;
        let retry_saved = other && failure == JoinFailure::Key;
        let retry_alt = !other
            && alt_transition.is_some()
            && matches!(failure, JoinFailure::Key | JoinFailure::Security)
            && now < joining.due;
        let joining = self.join.take_if(|_| retry_saved || retry_alt);
        let made = match joining {
            Some(Joining {
                join,
                due,
                way,
                fallback_transition,
                ..
            }) => {
                if let Way::New(profile) = &way {
                    self.forget(profile, now);
                }
                let fallback = Fallback {
                    transition: if retry_alt { fallback_transition } else { None },
                    allow_retry: retry_saved,
                    prior_failure: if retry_alt { Some(failure) } else { None },
                };
                self.make_with(join, due, false, fallback, now)
            }
            None => Err(failure),
        };
        if let Err(failure) = made {
            let reported = if let Some(joining) = self.join.take() {
                self.forget_joining(&joining, now);
                self.for_the_guest(&joining, failure)
            } else {
                failure
            };
            self.misses = Some(now + HEARD_FOR);
            self.report(Report::JoinFailed(reported));
            self.back(now);
        }
    }

    fn disconnected(&mut self, attempt: &Attempt, now: Instant) {
        let Some(told) = &self.told else {
            self.leaving = false;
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
        let points = self.ask("its networks", now, |calls, radio| calls.points(radio))?;
        Ok(points.iter().filter_map(heard).collect())
    }

    /// Answers a scan with what the radio has heard: in the scan, or before where that has failed.
    fn networks(&mut self, scanned: bool, now: Instant) {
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
        self.heard.retain(|(_, last)| now < *last + HEARD_FOR);
        for heard in points {
            let network = heard.network;
            if heard.offered {
                self.heard.retain(|(known, _)| !known.is(&network));
                self.heard.push((network.clone(), now));
            }
            let shown = heard.offered || on.is_some_and(|on| on.is(&network));
            if shown && !networks.iter().any(|known| known.is(&network)) {
                networks.push(network);
            }
        }
        if on.is_none() && (!scanned || self.misses.is_some_and(|until| now < until)) {
            let missed = |known: &&Network| !networks.iter().any(|network| network.is(known));
            let known = self.heard.iter().map(|(known, _)| known);
            let missed: Vec<Network> = known.filter(missed).cloned().collect();
            networks.extend(missed);
        }
        if on.is_some() || self.broken.is_some() {
            let on = on.map(|on| &on.name);
            networks = self.kept.with(networks, on);
        }
        self.report(if scanned || !networks.is_empty() {
            Report::Networks(networks)
        } else {
            Report::ScanFailed
        });
    }

    fn unscanned(&mut self, code: Code) {
        if code == DENIED {
            self.denied();
            self.heard.clear();
        }
        self.report(Report::ScanFailed);
    }

    /// A scan failed. Once they have for long, the log says so, once: a driver that had failed stayed
    /// so for 45 minutes, through Wi-Fi turned off and on in Windows' settings, until the adapter was
    /// disabled and enabled (**measured**).
    fn hears_nothing(&mut self, reason: Code, now: Instant) {
        let (since, said) = self.deaf.get_or_insert((now, false));
        if !*said && now.duration_since(*since) >= DEAF_AFTER {
            *said = true;
            log::warn!(target: "reims_vgpu::station", reason;
                "station: this computer's Wi-Fi can't look for networks: for two minutes every scan \
                 of Windows has failed, reason 0x{reason:x}");
        }
    }

    /// A scan ended well: said where the log has that they fail, at the same level, as reims-ctl
    /// warns by the later of the two lines.
    fn hears(&mut self) {
        if self.deaf.take().is_some_and(|(_, said)| said) {
            log::warn!(target: "reims_vgpu::station",
                "station: this computer's Wi-Fi looks for networks again");
        }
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
        let due = now + JOIN_WITHIN;
        let mut saved = self.saved(&join.name, now).into_iter();
        let keyed = !matches!(join.key, Key::None);
        let stale = std::mem::take(&mut self.stale);
        let fits = |saved: &(String, Option<Security>)| {
            let admits = |security| admits(security, join.security);
            saved.1.is_some_and(admits) && !(keyed && stale.contains(&saved.0))
        };
        let found = saved.find(fits);
        self.stale = stale;
        let Some((profile, _)) = found else {
            return self.make(join, due, running, now);
        };
        self.act(Act::By(profile.clone()), Doing::Join)?;
        self.join = Some(Joining {
            join,
            due,
            way: Way::Saved(profile),
            over: running,
            started: false,
            ending: false,
            reason: SUCCESS,
            fallback_transition: None,
            prior_failure: None,
        });
        Ok(())
    }

    /// The user's profiles for a network, the one Windows likes best first, and how each gets in.
    fn saved(&mut self, name: &Name, now: Instant) -> Vec<(String, Option<Security>)> {
        let profiles = self.ask("its profiles", now, |calls, radio| calls.profiles(radio));
        let mut saved = Vec::new();
        for profile in profiles.unwrap_or_default() {
            // One whose settings Windows does not show is not used.
            let xml = self.ask("a profile", now, |calls, radio| {
                calls.profile(radio, &profile)
            });
            if let Some(read) = xml.ok().and_then(|xml| Saved::read(&xml))
                && read.is_for(name)
            {
                saved.push((profile, read.security()));
            }
        }
        saved
    }

    /// Joins by a new profile with the guest's key.
    fn make(
        &mut self,
        join: Join,
        due: Instant,
        over: bool,
        now: Instant,
    ) -> Result<(), JoinFailure> {
        let fallback = Fallback {
            transition: None,
            allow_retry: true,
            prior_failure: None,
        };
        self.make_with(join, due, over, fallback, now)
    }

    fn make_with(
        &mut self,
        mut join: Join,
        due: Instant,
        over: bool,
        fallback: Fallback,
        now: Instant,
    ) -> Result<(), JoinFailure> {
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
            .ask("its profiles", now, |calls, radio| calls.profiles(radio))
            .map_err(|_| JoinFailure::Other)?;
        let name = free_name(&join.name, &taken);
        let has_password = matches!(join.key, Key::Password(_));
        let initial_transition = fallback.transition.unwrap_or(false);
        let fallback_transition =
            if fallback.allow_retry && has_password && join.security == Security::Wpa2Wpa3 {
                Some(!initial_transition)
            } else {
                None
            };
        let xml = New {
            join: &join,
            name: &name,
            ways,
            auto,
            transition: fallback.transition,
        }
        .xml()?;
        self.act(Act::ByNew(xml), Doing::Join)?;
        self.join = Some(Joining {
            join,
            due,
            way: Way::New(name),
            over,
            started: false,
            ending: false,
            reason: SUCCESS,
            fallback_transition,
            prior_failure: fallback.prior_failure,
        });
        Ok(())
    }

    /// The join that runs is over its time: ends its try, upon which Windows says why it failed.
    fn ask_why(&mut self, now: Instant) {
        if let Some(joining) = &mut self.join {
            joining.ending = true;
            joining.due = now + REASON_WITHIN;
        }
        self.end(now);
    }

    /// The join that runs has failed, and Windows still tries it.
    fn fail(&mut self, failure: JoinFailure, now: Instant) {
        if let Some(joining) = self.join.take() {
            let failure = self.for_the_guest(&joining, failure);
            self.forget_joining(&joining, now);
            self.report(Report::JoinFailed(failure));
            self.drop(joining, now);
        }
    }

    /// `failure` as the guest is to hear it. A key that was the user's profile's, and refused as the
    /// join's time was over, says nothing of the guest's own. Likewise, if a transition-mode retry
    /// fails with Security/Timeout after an initial `Key` failure, keep reporting `Key`.
    fn for_the_guest(&mut self, joining: &Joining, failure: JoinFailure) -> JoinFailure {
        match &joining.way {
            Way::Saved(profile) if failure == JoinFailure::Key && joining.by_another_key() => {
                if !self.stale.contains(profile) {
                    self.stale.push(profile.clone());
                }
                JoinFailure::Timeout
            }
            Way::New(_)
                if joining.prior_failure == Some(JoinFailure::Key)
                    && matches!(
                        failure,
                        JoinFailure::Security | JoinFailure::Timeout | JoinFailure::Other
                    ) =>
            {
                JoinFailure::Key
            }
            _ => failure,
        }
    }

    /// Windows is to make nothing of `joining`, which it may be at.
    fn drop(&mut self, joining: Joining, now: Instant) {
        let ending = joining.ending;
        self.ended = Some((joining, now + ENDS_WITHIN));
        self.misses = Some(now + HEARD_FOR);
        if !ending {
            self.end(now);
        }
    }

    /// A join that Windows was not asked for, or refused. Where it was to take the place of another
    /// one (`over`), that is over with it.
    fn refuse(&mut self, failure: JoinFailure, over: bool, now: Instant) {
        self.report(Report::JoinFailed(failure));
        if over {
            self.end(now);
        } else if self.told.is_some() {
            // The connection was not given up for it.
            self.earlier = None;
        } else {
            self.back(now);
        }
    }

    /// Ends what Windows makes for the guest, and goes back to the connection from before that.
    fn end(&mut self, now: Instant) {
        if self.earlier.is_some() {
            self.back(now);
        } else {
            // Without a service there is nothing to end.
            let _ = self.act(Act::End, Doing::End);
        }
    }

    /// Makes the connection from before the joins again: Windows may not by itself, as where the
    /// user has it join that network by hand alone.
    fn back(&mut self, now: Instant) {
        let Some(profile) = self.earlier.clone() else {
            return;
        };
        match self.act(Act::By(profile), Doing::Back) {
            Ok(()) => self.back = Some(now + HOSTS_WITHIN),
            Err(_) => self.earlier = None,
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
            self.networks(false, now);
        }
        if let Some(joining) = self.join.as_ref().filter(|joining| joining.due <= now) {
            // Windows may have told of a try that failed, and still make more.
            match failure(joining.reason) {
                JoinFailure::Other if joining.started && !joining.ending => self.ask_why(now),
                JoinFailure::Other => self.fail(JoinFailure::Timeout, now),
                failure => self.fail(failure, now),
            }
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
        let signal = self.ask("the signal", now, |calls, radio| calls.signal(radio));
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
        // Also while it is about to be, or Windows still ends a join.
        let on = self.told.is_some()
            || self.join.is_some()
            || self.back.is_some()
            || self.hosts.is_some()
            || self.ends(now);
        let heard = name.is_some_and(|name| {
            let points = self.points(now).unwrap_or_default();
            let mut offered = points.iter().filter(|heard| heard.offered);
            // Of the one the host is on, what was heard is not told.
            let last = |(known, last): &(Network, Instant)| {
                known.name == *name && now < *last + HEARD_FOR && self.on() != Some(name)
            };
            offered.any(|heard| heard.network.name == *name)
                || self.kept.of(name, self.on()).next().is_some()
                || self.heard.iter().any(last)
        });
        let goes = self.files.go(now);
        if !self.scans.due(on, goes, name, heard, now) {
            self.networks(true, now);
            return;
        }
        self.broken = None;
        let name = name.map(Name::bytes);
        match self.ask("a scan", now, |calls, radio| calls.scan(radio, name)) {
            Ok(()) => self.scan = Some(now + SCAN_WITHIN),
            Err(code) => {
                self.scans.forget();
                match code {
                    DENIED => self.unscanned(code),
                    _ => self.networks(false, now),
                }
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
        let before = self.join.take();
        let running = before.is_some() || self.back.take().is_some();
        if let Some(before) = before {
            self.forget_joining(&before, now);
            self.ended = Some((before, now + ENDS_WITHIN));
        }
        if let Err(failure) = self.start(join, running, now) {
            self.refuse(failure, running, now);
        }
    }

    fn give_up_join(&mut self, now: Instant) {
        if let Some(joining) = self.join.take() {
            self.forget_joining(&joining, now);
            self.drop(joining, now);
        }
    }

    /// Ends the connection, and any join, as a user does by hand. One that Windows makes for the
    /// host's user is left alone.
    fn leave(&mut self, now: Instant) {
        let joining = self.join.take();
        let running = joining.is_some() || self.back.take().is_some();
        if let Some(joining) = joining {
            self.forget_joining(&joining, now);
            self.ended = Some((joining, now + ENDS_WITHIN));
        }
        self.earlier = None;
        self.leaving = self.told.is_some();
        if running || self.leaving {
            // Without a service there is no connection either.
            let _ = self.act(Act::End, Doing::Leave);
        }
    }
}

/// Writes a notice of a connection to the log, by its kind and number: a join that fails is then
/// explained by the log.
fn note(notice: &Notice) {
    let (what, reason) = match notice {
        Notice::Started(attempt) => ("a connection begins", attempt.reason),
        Notice::TryFailed(attempt) => ("a try of a connection failed", attempt.reason),
        Notice::Completed(attempt) if attempt.reason == SUCCESS => ("a connection is up", SUCCESS),
        Notice::Completed(attempt) => ("a connection failed", attempt.reason),
        Notice::Disconnected(attempt) => ("a connection ended", attempt.reason),
        Notice::Came => ("the radio came", SUCCESS),
        Notice::Went => ("the radio went", SUCCESS),
        Notice::Acted(acted) => {
            let (name, ms) = (acted.name, acted.took.as_millis());
            let code = acted.result.err().unwrap_or(SUCCESS);
            log::info!(target: "reims_vgpu::station", code;
                "station: Windows took {ms} ms for {name}: error {code}");
            return;
        }
        // One failure of a scan of each reason is told where it is dealt with.
        Notice::Scanned | Notice::ScanFailed(_) => return,
    };
    log::info!(target: "reims_vgpu::station", reason;
        "station: Windows says that {what}, reason 0x{reason:x}");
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
