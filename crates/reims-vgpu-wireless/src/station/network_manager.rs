//! The host's own Wi-Fi radio, through the host's NetworkManager: a [`Radio`] on its D-Bus API
//! (NetworkManager 1.16 and later; what is said of it here was read in the source of 1.58.1).
//!
//! The radio keeps a copy of NetworkManager's objects by its signals and goes by that copy, so a
//! connection the host's user makes or ends reaches the guest as one the guest makes. It does
//! nothing by the clock but say every 5 s how a connection does, and end a scan or a join that
//! is not answered.
//!
//! **Which radio.** The first that NetworkManager manages, a connected one before an idle one. It
//! is kept while it is there, unless it is idle and another is connected. Where the host uses it
//! as an access point of its own, or in a network without one, it neither scans nor joins.
//!
//! **A join**, first to fit:
//! 1. of the network the host is on: answered at once, and the connection left alone;
//! 2. by the user's saved profile for the network, with its own key and settings: not a hotspot
//!    of the host's, and not one bound to another radio or access point;
//! 3. by a new profile with the guest's key, also where the network refused the saved one's.
//!    NetworkManager drops it by itself if the connection does not come up. Once that is up it is
//!    saved, as a network joined on the host is, for this user alone, and at the priority of the
//!    user's own profiles for the network: of those, NetworkManager uses the last that worked.
//!    Below a profile for a network of the same name and another security it always ranks: a
//!    guest's join of an open network must not have the host prefer it to the user's own.
//!
//! It is told as up once the network has let the host in, before the host has its own address:
//! macOS gives a join up after 10 s, a host's DHCP can take longer, and the guest's address is the
//! VM's network's to give. Where NetworkManager then ends the connection without one, after 45 s,
//! that is told as its end, and a later join of the same network is told only once the host has an
//! address there, since macOS would else join it again at once each time. The host's own
//! connections are told only once they stand.
//!
//! NetworkManager ends a radio's connection as it starts another. So a join that fails, or is
//! given up, has the earlier connection made again; it has less time than one that costs no
//! connection; and one of a network the radio does not hear is refused before it costs any.
//!
//! **No window of the host's.** A key the guest gives and the network refuses is asked for in the
//! guest again. NetworkManager would ask the desktop too, by its agents for keys, each of the
//! user's in turn and first one in the process whose connection it is. So the radio is such an
//! agent: for what it tried it says that the user wants none, which ends that, and all else it
//! leaves to the next. It has no keys and saves none.
//!
//! **A guest that asks without end** costs the host little: of what waits for the radio's thread
//! the newest is kept alone, and while NetworkManager owes many answers it is asked nothing more.
//!
//! **Leaving** is what "Disconnect" is on the host: the radio stays off every network until
//! somebody joins one, on the host or in the guest.
//!
//! **What the host's user does** comes first. Where they end the connection, remove its profile or
//! choose another network, NetworkManager gives that as the reason for the end, and the station is
//! told ([`Report::Left`](super::Report::Left)). A join is refused while the host connects by
//! itself, which its user may have asked for.
//!
//! **Permission.** NetworkManager asks polkit, which may ask the host's user for a password. The
//! radio starts only where scanning and connecting are allowed without that ([`Refusal`]), and
//! asks for neither while they are not.
//!
//! Names, addresses and keys are never logged; of NetworkManager's errors the D-Bus name alone
//! is, since their text may quote a network's name.

pub(crate) mod bus;
mod follow;
mod networks;
mod objects;
mod strength;
#[cfg(test)]
mod tests;

use std::ffi::CStr;
use std::io;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use self::bus::{Incoming, Message};
use self::follow::Follower;
use super::host::{Asker, Does, Look, Waiting, Way, Word, now, thread};
use super::{Join, Name, Radio, Reports};
use crate::awdl::Files;

/// The system bus.
pub(crate) const SYSTEM_BUS: &str = "/run/dbus/system_bus_socket";
/// NetworkManager has said all the radio needs to start after this long, or does not answer.
const START_WITHIN: Duration = Duration::from_secs(5);
/// The bus lets this process in, and takes each message, in less than this.
const BUS_WITHIN: Duration = Duration::from_secs(2);
/// What the guest asks waits this long at most for a NetworkManager that answers nothing: the
/// guest's kext waits 25 s for a scan and 30 s for a join.
const ASKED_WITHIN: Duration = Duration::from_secs(20);
/// How long the radio waits before it looks for a bus that was lost.
const BUS_AGAIN: Duration = Duration::from_secs(5);

/// Why the host gives no radio.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Refusal {
    /// There is no system bus, or it does not let this process in.
    NoBus,
    /// NetworkManager does not run.
    NoNetworkManager,
    /// NetworkManager manages no Wi-Fi radio.
    NoRadio,
    /// polkit refuses this session network control or Wi-Fi scans, or would ask for a password.
    NotPermitted,
    /// NetworkManager did not answer in time.
    NoAnswer,
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Refusal::NoBus => "the host's system bus cannot be reached",
            Refusal::NoNetworkManager => "the host runs no NetworkManager",
            Refusal::NoRadio => "the host's NetworkManager manages no Wi-Fi radio",
            Refusal::NotPermitted => {
                "the host does not let this session control its networks without a password"
            }
            Refusal::NoAnswer => "the host's NetworkManager does not answer",
        })
    }
}

impl std::error::Error for Refusal {}

impl From<Refusal> for io::Error {
    fn from(refusal: Refusal) -> io::Error {
        let kind = match refusal {
            Refusal::NoBus | Refusal::NoNetworkManager | Refusal::NoRadio => {
                io::ErrorKind::NotFound
            }
            Refusal::NotPermitted => io::ErrorKind::PermissionDenied,
            Refusal::NoAnswer => io::ErrorKind::TimedOut,
        };
        io::Error::new(kind, refusal)
    }
}

impl Does for Follower {
    fn scan(&mut self, name: Option<&Name>, now: Instant) {
        self.scan(name, now);
    }

    fn stop_scan(&mut self) {
        self.stop_scan();
    }

    fn join(&mut self, join: Join, now: Instant) {
        self.join(join, now);
    }

    fn give_up_join(&mut self, _: Instant) {
        self.give_up_join();
    }

    fn leave(&mut self, _: Instant) {
        self.leave();
    }
}

/// Answers a scan and a join that wait as failed. To leave or give up is no question, and is
/// done.
fn refuse(waits: Waiting, follower: &mut Follower, now: Instant) {
    let scans = matches!(waits.look, Some(Look::For(_)));
    let joins = matches!(waits.way, Some(Way::To(_)));
    let rest = Waiting {
        look: waits.look.filter(|_| !scans),
        leave: waits.leave,
        way: waits.way.filter(|_| !joins),
    };
    rest.carry_out(follower, now);
    if scans {
        follower.refuse_scan();
    }
    if joins {
        follower.refuse_join();
    }
}

/// Has `follower` do what waits, once it takes more. What waits for that too long, from the time
/// in `stuck` on, is refused: the guest is to hear of an end. The lock is not held meanwhile: a
/// report may take the station's, under which the station asks.
fn serve(
    waiting: &Mutex<Waiting>,
    follower: &mut Follower,
    stuck: &mut Option<Instant>,
    now: Instant,
) {
    let takes = follower.takes_more();
    let waits = {
        let mut waiting = waiting.lock();
        if waiting.is_empty() || takes {
            *stuck = None;
        } else if *stuck.get_or_insert(now + ASKED_WITHIN) > now {
            return;
        }
        std::mem::take(&mut *waiting)
    };
    if takes {
        waits.carry_out(follower, now);
    } else if stuck.take().is_some() {
        refuse(waits, follower, now);
    }
}

/// What the radio's thread is told.
enum Told {
    /// Something waits ([`Waiting`]) where nothing did.
    Asked,
    /// A message from the bus.
    Message(Box<Message>),
    /// The bus is lost.
    Lost,
    /// The radio is let go.
    End,
}

impl Word for Told {
    const ASKED: Told = Told::Asked;
    const END: Told = Told::End;
}

/// The host's radio.
pub struct NetworkManager;

impl NetworkManager {
    /// The host's radio, whose connection, where there is one, is reported before this returns.
    /// Its threads end once it is dropped. It scans less while one of `files` goes.
    ///
    /// # Errors
    /// A [`Refusal`], within 10 s, or the host's own where it starts no thread.
    pub fn start(reports: Reports, files: Files) -> io::Result<Box<dyn Radio>> {
        Self::on(PathBuf::from(SYSTEM_BUS), reports, files, false)
    }

    /// The radio by the bus at `path`. A trial's own connections take no routes and leave
    /// nothing behind ([`Follower::new`]).
    fn on(
        path: PathBuf,
        reports: Reports,
        files: Files,
        trial: bool,
    ) -> io::Result<Box<dyn Radio>> {
        let mut follower = Follower::new(reports, files, user(), trial);
        let incoming = connect(&path, &mut follower)?;
        // Only a session that has all it takes starts; later, what it lacks may come back.
        follower.ready().unwrap_or(Err(Refusal::NoAnswer))?;
        let (told, hears) = mpsc::channel();
        listen(incoming, told.clone())?;
        let again = told.clone();
        let waiting = Arc::new(Mutex::new(Waiting::default()));
        let waits = waiting.clone();
        thread("reims-vgpu.station-network-manager", move || {
            run(follower, &path, &hears, &again, &waits);
        })?;
        Ok(Box::new(Asker::new(told, waiting)))
    }
}

/// Connects `follower` to the bus and reads NetworkManager's state, or finds that it does not
/// run: [`Follower::ready`] says which.
fn connect(path: &Path, follower: &mut Follower) -> Result<Incoming, Refusal> {
    let until = now() + START_WITHIN;
    let lost = |_| Refusal::NoBus;
    let (bus, mut incoming): (UnixStream, Incoming) = bus::open(path, BUS_WITHIN).map_err(lost)?;
    follower.begin(bus);
    while follower.ready().is_none() {
        let left = until.saturating_duration_since(now());
        if left.is_zero() {
            return Err(Refusal::NoAnswer);
        }
        incoming.wait(Some(left)).map_err(lost)?;
        let message = incoming.next().map_err(|error| match error.kind() {
            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut => Refusal::NoAnswer,
            _ => Refusal::NoBus,
        })?;
        follower.message(&message, now());
    }
    incoming.wait(None).map_err(lost)?;
    Ok(incoming)
}

/// Hands on what comes in, until the bus is lost or hung up.
fn listen(mut incoming: Incoming, told: Sender<Told>) -> io::Result<()> {
    thread("reims-vgpu.station-bus", move || {
        while let Ok(message) = incoming.next() {
            if told.send(Told::Message(Box::new(message))).is_err() {
                return;
            }
        }
        let _ = told.send(Told::Lost);
    })
}

/// The radio's thread: `hears` what it is told, and `told` is for the thread that listens to a
/// bus found again.
fn run(
    mut follower: Follower,
    path: &Path,
    hears: &Receiver<Told>,
    told: &Sender<Told>,
    waiting: &Mutex<Waiting>,
) {
    // When to look for a lost bus.
    let mut again: Option<Instant> = None;
    // Until when what the guest asked waits for NetworkManager's answers.
    let mut stuck: Option<Instant> = None;
    loop {
        let due = [follower.next(), again, stuck];
        let heard = match due.into_iter().flatten().min() {
            None => hears.recv().map_err(|_| RecvTimeoutError::Disconnected),
            Some(due) => hears.recv_timeout(due.saturating_duration_since(now())),
        };
        match heard {
            Ok(Told::Asked) => {}
            Ok(Told::Message(message)) => {
                // A join that is over is so before NetworkManager says that it came about.
                serve(waiting, &mut follower, &mut stuck, now());
                follower.message(&message, now());
            }
            Ok(Told::Lost) => {
                log::warn!(target: "reims_vgpu::station",
                    "station: the host's system bus was lost: no Wi-Fi until it is back");
                follower.gone();
                follower.hang_up();
                again = Some(now() + BUS_AGAIN);
            }
            Ok(Told::End) | Err(RecvTimeoutError::Disconnected) => {
                let waits = std::mem::take(&mut *waiting.lock());
                waits.carry_out(&mut follower, now());
                follower.give_up_join();
                follower.hang_up();
                return;
            }
            Err(RecvTimeoutError::Timeout) => follower.due(now()),
        }
        serve(waiting, &mut follower, &mut stuck, now());
        if again.take_if(|due| *due <= now()).is_some() {
            let found = connect(path, &mut follower)
                .map_err(io::Error::from)
                .and_then(|incoming| listen(incoming, told.clone()));
            if found.is_err() {
                follower.gone();
                follower.hang_up();
                again = Some(now() + BUS_AGAIN);
            }
        }
    }
}

/// The name of the user this process acts as, whom NetworkManager knows a profile's owner by.
fn user() -> Option<String> {
    // SAFETY: it only reads the process's own user id.
    owner(unsafe { libc::geteuid() })
}

/// The name a profile that `user` makes has its owner by. None for root, who owns none:
/// NetworkManager shows a user's profile only while that user has a session, and lets root make one
/// for everybody.
fn owner(user: libc::uid_t) -> Option<String> {
    if user == 0 {
        return None;
    }
    let mut entry = std::mem::MaybeUninit::<libc::passwd>::uninit();
    let mut text = vec![0; 16 * 1024];
    let mut found = std::ptr::null_mut();
    // SAFETY: each pointer is to a live local of the type asked for, and `text` has the length
    // given with it.
    let status = unsafe {
        libc::getpwuid_r(
            user,
            entry.as_mut_ptr(),
            text.as_mut_ptr(),
            text.len(),
            &mut found,
        )
    };
    if status != 0 || found.is_null() {
        return None;
    }
    // SAFETY: with status 0 `found` is `entry`, filled, whose name is a C string in `text`.
    let name = unsafe { CStr::from_ptr((*found).pw_name) };
    name.to_str().ok().map(str::to_owned)
}
