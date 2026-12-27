//! The host's own Wi-Fi radio, through Windows' Native Wifi API: a [`Radio`] on wlanapi.dll,
//! which any user's process may use, on Windows 10 and later.
//!
//! **The location setting.** Windows tells networks only to a process its location setting lets have
//! the location, and answers the others `ERROR_ACCESS_DENIED`. A scan then fails, a connection that
//! stands is not told of, and both work once the setting lets this process. All the rest is to work
//! without it, the radio's start above all, so nothing here may ask for more than it needs: the
//! notices of Windows' media specific module (`WLAN_NOTIFICATION_SOURCE_MSM`), which would say how far
//! a join is, are refused then, and the others with them (**measured**, on Windows 11).
//!
//! Most of what is said here of Windows was read in its documentation. Two things it leaves open were
//! seen on one Windows 11 PC, with one driver (**measured**):
//! - *the reason Windows gives where a network refuses a key* is `0x48014`, with the notice of the try
//!   that failed; the last notice's is that the join was cancelled. The other documented ones that may
//!   say so are taken for that too (`follow`'s `failure`);
//! - *a network that is left stays left*: `WlanDisconnect` is what "Disconnect" is on the host, and
//!   for 6 s after it Windows joined none by itself.
//!
//! The radio's thread makes the calls, which may wait for Windows' service, and hears Windows'
//! notices, so a connection the host's user makes or ends reaches the guest as one the guest
//! makes. It does nothing by the clock but say every 5 s how a connection does, end a scan or a
//! join that is not answered, and look for a service that has stopped. A second thread has Windows
//! connect and disconnect (`acts`): those calls may wait for the try before, and what the
//! guest asks meanwhile is not to.
//!
//! **A scan** is the radio's own once a minute at most while the host is on a network, and else
//! answered with the networks Windows knows (`host`'s `Scans`): a scan costs some radios their
//! link, which was measured on a Linux host alone. Where one does here, the next waits much longer.
//!
//! **Which radio.** The first, a connected one before an idle one. It is kept while it is there,
//! unless it is idle and another is connected.
//!
//! **A join**, first to fit:
//! 1. of the network the host is on: answered at once, and the connection left alone;
//! 2. by the user's saved profile for the network, with its own key and settings;
//! 3. by a new profile with the guest's key, also where the network refused the saved one's.
//!    Windows saves it only once it has connected, as a network joined on the host is, for this
//!    user alone. Where the user has a profile for a network of the same name and another security
//!    Windows is not to join the new one by itself: a guest's join of an open network must not
//!    have the host prefer it to the user's own.
//!
//! A network the radio hears to take WPA2 and WPA3 is joined with the guest's password by the
//! user's profile for either, and by a new one for WPA2, which opens it also where the radio has
//! no WPA3. One that hears the network on 6 GHz has it, and the new profile is for WPA3. Where the
//! new one for WPA2 fails for the key or the kind of security, a new one for WPA3 is tried in what
//! is left of the join's time; where that fails too, a key that either try named is what the guest
//! is told of. A network that has WPA3 alone is never tried by WPA2.
//! That Windows takes a profile for WPA3 with the call that connects is documented and was not seen:
//! the joins on a real Windows were of WPA2, and those by WPA3 are the tests' own alone.
//!
//! Windows' list of profiles is never written before a join has come about: a new profile goes with
//! the call that connects, so a join that fails, or a process that dies in one, leaves none there,
//! and none has to be deleted.
//!
//! Which access point of the network to use, Windows chooses. It ends a radio's connection as it
//! starts another. So a join that fails, or is given up, has the earlier connection made again; and
//! one of a network the radio does not hear is refused before it costs any.
//!
//! **A join that fails** is over after 8 s, before macOS gives it up, and Windows is told to end it.
//! Its reason may come upon that alone: with a wrong password a driver of 2022 was at its one try
//! after 8 s, and 0.6 s after the end Windows named the key (**measured**, twice, on Windows 11). So
//! the guest's answer waits 1.2 s for it. Where the key was that of the user's saved profile, the
//! guest's own is tried by its next join.
//!
//! What Windows does with the network may take longer. Of a new profile for WPA2 it makes WPA3 where
//! the network has both, and tries WPA2 after that (**measured**, on Windows 11). There a driver of
//! 2022 failed in the second try. Windows ended that try 33 s after its start, had no answer for a
//! join meanwhile, and its scans found nothing for a minute and more after it. So a join does not
//! wait for the end of the one before, and a scan that fails or misses a network is answered with
//! what the radio heard in the last 30 s. The log has what each connection came to, by the numbers
//! Windows gives.
//!
//! **What the host's user does** comes first. Windows does not say who ended a connection: the
//! reason in the notice of an end is documented to tell nothing. So an end the radio did not ask
//! for is told as the user's ([`Report::Left`](super::Report::Left)), unless the notice does give
//! a reason that means the network was lost. The guest then joins none until the host is on one
//! again, which Windows sees to where a network was only lost. A join is refused while Windows
//! connects by itself, which its user may have asked for, and one that runs gives way to the
//! network the user chooses.
//!
//! **What is not told.** Windows tells of a change of the access point within a network by another
//! kind of notice, which is not asked for: the guest has the one the connection began with. The
//! rates are those from its start too, and the signal alone is read again: Windows shows its user
//! that the location is in use each time the connection itself is read.
//!
//! Names, addresses and keys are never logged; of Windows' errors the number is.

mod acts;
mod calls;
mod follow;
mod points;
mod profile;
#[cfg(test)]
mod tests;
#[cfg(windows)]
mod wlan;

use std::io;
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::time::Duration;

use parking_lot::Mutex;

use self::calls::{Calls, Code, Id, Notice};
use self::follow::Follower;
use super::host::{Asker, Does, Waiting, Word, now, thread};
use super::{Radio, Reports};
use crate::awdl::Files;

/// Windows has said all the radio needs to start after this long, or does not answer.
const START_WITHIN: Duration = Duration::from_secs(10);

/// Why the host gives no radio.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Refusal {
    /// Windows' Wi-Fi service does not run, or this Windows has none.
    NoService,
    /// There is no Wi-Fi radio.
    NoRadio,
    /// The service did not answer in time.
    NoAnswer,
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Refusal::NoService => "the host's WLAN AutoConfig service cannot be reached",
            Refusal::NoRadio => "the host has no Wi-Fi radio",
            Refusal::NoAnswer => "the host's WLAN AutoConfig service does not answer",
        })
    }
}

impl std::error::Error for Refusal {}

impl From<Refusal> for io::Error {
    fn from(refusal: Refusal) -> io::Error {
        let kind = match refusal {
            Refusal::NoService | Refusal::NoRadio => io::ErrorKind::NotFound,
            Refusal::NoAnswer => io::ErrorKind::TimedOut,
        };
        io::Error::new(kind, refusal)
    }
}

/// What the radio's thread is told.
enum Told {
    /// Something waits ([`Waiting`]) where nothing did.
    Asked,
    /// Windows says something of this radio.
    Notice(Id, Notice),
    /// The radio is let go.
    End,
}

impl Word for Told {
    const ASKED: Told = Told::Asked;
    const END: Told = Told::End;
}

/// Where a service's notices go, from any thread of Windows'.
type Tell = Arc<dyn Fn(Id, Notice) + Send + Sync>;

/// The host's radio.
pub struct NativeWifi;

impl NativeWifi {
    /// The host's radio, whose connection, where there is one, is reported before this returns.
    /// Its thread ends once it is dropped. It scans less while one of `files` goes.
    ///
    /// # Errors
    /// A [`Refusal`], within 10 s, or the host's own where it starts no thread.
    #[cfg(windows)]
    pub fn start(reports: Reports, files: Files) -> io::Result<Box<dyn Radio>> {
        on(reports, files, wlan::open)
    }
}

/// The radio by the service `open` gives, on the radio's own thread.
fn on(
    reports: Reports,
    files: Files,
    open: impl Fn(&Tell) -> Result<Box<dyn Calls>, Code> + Send + 'static,
) -> io::Result<Box<dyn Radio>> {
    let (told, hears) = mpsc::channel();
    let waiting = Arc::new(Mutex::new(Waiting::default()));
    let waits = waiting.clone();
    let (begun, begins) = mpsc::channel();
    let tells: Sender<Told> = told.clone();
    thread("reims-vgpu.station-native-wifi", move || {
        let tell: Tell = Arc::new(move |radio, notice| {
            // Told after the radio's end, it is for nobody.
            let _ = tells.send(Told::Notice(radio, notice));
        });
        let mut follower = Follower::new(reports, files, Box::new(move || open(&tell)));
        let ready = follower.begin(now());
        let started = ready.is_ok();
        // Nobody waits any more where Windows took too long.
        if begun.send(ready).is_ok() && started {
            run(follower, &hears, &waits);
        }
    })?;
    begins
        .recv_timeout(START_WITHIN)
        .unwrap_or(Err(Refusal::NoAnswer))?;
    Ok(Box::new(Asker::new(told, waiting)))
}

/// The radio's thread.
fn run(mut follower: Follower, hears: &Receiver<Told>, waiting: &Mutex<Waiting>) {
    loop {
        let heard = match follower.next() {
            None => hears.recv().map_err(|_| RecvTimeoutError::Disconnected),
            Some(due) => hears.recv_timeout(due.saturating_duration_since(now())),
        };
        // What the guest asked comes before what Windows says, so that a join which is given up does
        // not come about in between. The lock is not held meanwhile: a report may take the
        // station's, under which the station asks.
        let waits = std::mem::take(&mut *waiting.lock());
        waits.carry_out(&mut follower, now());
        let ends = match heard {
            Ok(Told::Asked) | Err(RecvTimeoutError::Timeout) => false,
            Ok(Told::Notice(radio, notice)) => {
                follower.notice(radio, notice, now());
                false
            }
            Ok(Told::End) | Err(RecvTimeoutError::Disconnected) => true,
        };
        follower.due(now());
        if ends {
            follower.give_up_join(now());
            return;
        }
    }
}
