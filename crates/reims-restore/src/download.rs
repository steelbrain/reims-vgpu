//! Downloading an IPSW, the current one Apple's catalog lists (catalog.rs) or an earlier one of
//! the tool's table (releases.rs), into a cache directory: from Apple's
//! CDN through the crate's one client (http.rs), into `<name>.part`, which a later download
//! continues by a ranged request, then checked against the SHA-1 the catalog or the table gives and
//! renamed to Apple's own name for the file, so the file is never at that name before it is
//! whole and checked. An IPSW already there is taken as it is: it was checked when it was
//! renamed into place.
//!
//! Before anything is fetched, Apple is asked whether it still signs the release (signed.rs):
//! one it doesn't can't be installed, and isn't downloaded.
//!
//! A download only ever appends to its `.part`: one it can't continue (longer than the file, or
//! where the CDN answers the whole file rather than the rest) is unlinked and a new one made, so
//! no file is truncated or rewritten in place, and another name for the same file (a hard link)
//! keeps what it holds. It learns the file's length first: a `.part` as long as the file is
//! only checked, never fetched over.
//!
//! A part holds the bytes of one file. Each answer of the CDN carries a validator of the file,
//! its ETag, else its Last-Modified date (`validator_of`), which the download keeps beside the
//! part (`validator_path`) and sends with each request that continues it (If-Range): the CDN
//! answers such a request for a file that has changed since with the whole new file, which
//! starts the part over. A part whose kept validator isn't the file's now is started over before
//! anything is fetched, and a range that names another length than the file's ends the
//! download, removing its part. Without that, a part went on with another file's bytes and
//! failed its SHA-1 at the end, all of it removed.
//!
//! One download of a file runs at a time: each holds a lock file beside it ([`lock_path`]), and
//! looks for the finished file again once it holds the lock, which the download that finished it
//! removes after the rename.
//!
//! A download reports its step and its progress, stops when its cancel flag is set (keeping
//! what it has and its validator, which the next continues) within `STOP_POLL`, however long a
//! request or a body stalls, since each runs on a thread of its own (`unless_stopped`,
//! `read_on_a_thread`), and before it fetches checks that the file system has
//! the space the rest of the file takes: the length Apple's CDN answers, less what is there. It
//! waits out an outage, the network down, the CDN out of reach, or the CDN answering 5xx or 429
//! (asking for fewer requests): it tries again after a wait that doubles from 2 s to 30 s, saying
//! each with what failed and how long the outage has lasted, until bytes come again or it is
//! stopped (`OUTAGE`). What waiting doesn't end ends it at once: a refusal of the file (another
//! 4xx, 403, 404 or 410 among them) with its status, and a certificate the client doesn't trust
//! (`is_bad_certificate`). A request that fails otherwise ends it after `TRIES` in a row.

use std::fs::{File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use sha1::{Digest as _, Sha1};

use crate::catalog::{self, Entry};
use crate::http::{Client, content_range};
use crate::pipeline::{Event, size};
use crate::tss::TssClient;
use crate::{releases, signed};

/// Tries of a request that fails other than by an outage ([`is_outage`]), in a row, before the
/// download gives up.
const TRIES: u32 = 5;

/// How long a download waits before it tries again after an outage ([`wait_out`]).
#[derive(Clone, Copy)]
struct Waits {
    /// The first wait, doubled at each failed try in a row.
    first: Duration,
    /// The longest.
    longest: Duration,
}

/// The waits after an outage, from 2 s to 30 s. The tests' are milliseconds, so a test of a long
/// outage takes no time.
#[cfg(not(test))]
const OUTAGE: Waits = Waits {
    first: Duration::from_secs(2),
    longest: Duration::from_secs(30),
};
#[cfg(test)]
const OUTAGE: Waits = Waits {
    first: Duration::from_millis(1),
    longest: Duration::from_millis(8),
};

/// Room left beyond the file, on top of its length.
const MARGIN: u64 = 64 << 20;

/// How often a download blocked on the network or waiting out an outage looks at its cancel
/// flag: a stop ends it within this.
const STOP_POLL: Duration = Duration::from_millis(100);

/// What a download that meets a certificate the client doesn't trust ends with.
const BAD_CERTIFICATE: &str = "Apple's CDN answered with a certificate that isn't valid";

/// Downloads `e`'s IPSW into `dir`, or finds it there; its path. One Apple no longer signs is
/// refused before any of it is fetched ([`signed`]), and so is one the guest's display driver shows
/// nothing on; one nobody tried it on is told of ([`releases::check_display`]).
pub fn download(
    client: &Client,
    e: &Entry,
    dir: &Path,
    events: &mut dyn FnMut(Event),
    cancel: &AtomicBool,
) -> Result<PathBuf> {
    if let Some(untried) = releases::check_display(&e.version)? {
        events(Event::Note(untried));
    }
    download_signed(
        client,
        &Arc::new(TssClient::new()),
        e,
        &releases::entries(),
        dir,
        events,
        cancel,
    )
}

/// [`download`], asking `tss`, with `older` the earlier releases a refusal names.
fn download_signed(
    client: &Client,
    tss: &Arc<TssClient>,
    e: &Entry,
    older: &[Entry],
    dir: &Path,
    events: &mut dyn FnMut(Event),
    cancel: &AtomicBool,
) -> Result<PathBuf> {
    if !dir.join(e.file_name()).is_file() {
        signed::check(client, tss, e, older, events, cancel)?;
    }
    download_with(client, e, dir, events, cancel, &crate::sys::free_space)
}

/// The download itself, with the space free where `dir` is from `free`.
fn download_with(
    client: &Client,
    e: &Entry,
    dir: &Path,
    events: &mut dyn FnMut(Event),
    cancel: &AtomicBool,
    free: &dyn Fn(&Path) -> Result<u64>,
) -> Result<PathBuf> {
    let name = e.file_name();
    // Apple's name, which is also a safe one: no directory in it
    ensure!(
        catalog::name_parts(name).is_some(),
        "Apple's catalog names the IPSW {name:?}, not UniversalMac_<version>_<build>_Restore.ipsw"
    );
    std::fs::create_dir_all(dir).with_context(|| format!("make {}", dir.display()))?;
    let done = dir.join(name);
    if done.is_file() {
        return Ok(done);
    }
    let _lock = lock(dir, name)?;
    // Finished by the download that held the lock before.
    if done.is_file() {
        return Ok(done);
    }
    let part_path = dir.join(format!("{name}.part"));
    let kept_path = validator_path(dir, name);
    let what = format!("Downloading macOS {} ({})", e.version, e.build);
    events(Event::Step(what.clone()));

    let mut at_length = Outage::default();
    let (total, mut validator) = length(client, &e.url, cancel, &mut |began, err| {
        wait_out(&mut at_length, began, err, events, cancel)
    })?;
    if let Some(size) = e.size {
        ensure!(
            total == size,
            "Apple's CDN has another file for macOS {} than the one known ({total} bytes, not \
             {size}): it was not downloaded",
            e.release()
        );
    }
    let mut part = match std::fs::metadata(&part_path) {
        Ok(m) if m.len() > total => {
            // longer than the file
            replace_part(&part_path)?
        }
        Ok(_) if another(kept_validator(&kept_path).as_deref(), validator.as_deref()) => {
            events(Event::Note(format!(
                "the IPSW on Apple's CDN changed since its part was downloaded: downloading {name} \
                 from its start"
            )));
            replace_part(&part_path)?
        }
        Ok(_) => OpenOptions::new()
            .append(true)
            .open(&part_path)
            .with_context(|| format!("open {}", part_path.display()))?,
        Err(_) => new_part(&part_path)?,
    };
    keep_validator(&kept_path, validator.as_deref())?;
    let mut have = part.metadata()?.len();
    let mut hash = Sha1::new();
    if have > 0 {
        hash_prefix(&part_path, have, &mut hash, cancel)?;
    }
    let need = total - have + MARGIN;
    let free = free(dir)?;
    if free < need {
        bail!(
            "downloading {name} needs {} free in {}, and there are {}",
            size(need),
            dir.display(),
            size(free)
        );
    }
    let (mut tries, mut outage) = (0, Outage::default());
    while have < total {
        ensure!(!cancel.load(Ordering::SeqCst), "the download was stopped");
        let request = {
            let (c, url) = (client.clone(), e.url.clone());
            let range = format!("bytes={have}-");
            // A request that continues the part is bound to the file its bytes came from.
            let bound = validator.clone().filter(|_| have > 0);
            move || c.get_if(&url, Some(&range), bound.as_deref())
        };
        let began = Instant::now();
        let r = match unless_stopped(cancel, request)? {
            Ok((_, r)) if is_outage_status(r.status().as_u16()) => {
                let err = anyhow::anyhow!("Apple's CDN answered {}", r.status());
                wait_out(&mut outage, began, err, events, cancel)?;
                continue;
            }
            Ok((_, r)) => r,
            Err(err) => {
                unanswered(err, &mut tries, |err| {
                    wait_out(&mut outage, began, err, events, cancel)
                })?;
                continue;
            }
        };
        match r.status().as_u16() {
            206 => {
                let cr = header(&r, "content-range").and_then(content_range);
                if let Some((_, _, now)) = cr
                    && now != total
                {
                    drop(part);
                    return Err(changed(&part_path, &kept_path, name, now, total));
                }
                if cr != Some((have, total - 1, total)) {
                    // another range: start over
                    part = start_over(&part_path, &mut have, &mut hash)?;
                    continue;
                }
            }
            200 => {
                // the whole file, not the rest: a file changed since the part's validator, or a
                // CDN that answers no range; start over, from this answer
                let len: Option<u64> = header(&r, "content-length").and_then(|v| v.parse().ok());
                if let Some(now) = len
                    && now != total
                {
                    drop(part);
                    return Err(changed(&part_path, &kept_path, name, now, total));
                }
                ensure!(
                    len == Some(total),
                    "Apple's CDN answered the IPSW without its length, then as {total} bytes"
                );
                if have > 0 {
                    part = start_over(&part_path, &mut have, &mut hash)?;
                }
                // the part holds this answer's file from here on
                validator = validator_of(&r);
                keep_validator(&kept_path, validator.as_deref())?;
            }
            s => bail!("Apple's CDN answered {s} for {}", e.url),
        }
        // ureq ends a body read at its limit with an error, not its end (ureq 3.5.1): the file
        // is whole when `have` reaches `total`, whichever the read answered.
        let pieces = read_on_a_thread(r.into_body(), total - have)?;
        // where an outage that cuts the body short began: at its last bytes
        let mut last = began;
        let read = loop {
            if cancel.load(Ordering::SeqCst) {
                part.flush()?;
                bail!("the download was stopped");
            }
            let piece = match pieces.recv_timeout(STOP_POLL) {
                Ok(Ok(piece)) => piece,
                Ok(Err(err)) => break Err(err),
                Err(RecvTimeoutError::Timeout) => continue,
                Err(RecvTimeoutError::Disconnected) => break Ok(()),
            };
            part.write_all(&piece)
                .with_context(|| format!("write {}", part_path.display()))?;
            hash.update(&piece);
            have += piece.len() as u64;
            (tries, outage, last) = (0, Outage::default(), Instant::now());
            events(Event::Progress {
                what: what.clone(),
                done: have,
                total,
            });
        };
        if have == total {
            break;
        }
        // the body stopped short: continue from where it stopped, once the CDN answers again
        let err = match read {
            Err(err) => anyhow::Error::from(err),
            Ok(()) => anyhow::anyhow!("Apple's CDN ended the IPSW at {have} of {total} bytes"),
        };
        wait_out(&mut outage, last, err, events, cancel)?;
    }
    drop(part);

    let got: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
    match &e.sha1 {
        Some(want) if *want != got => {
            let _ = std::fs::remove_file(&part_path);
            let _ = std::fs::remove_file(&kept_path);
            bail!(
                "the downloaded {name} isn't Apple's file, or was damaged on the way: its SHA-1 is \
                 {got}, and it should be {want}. It was removed: download it again"
            );
        }
        Some(_) => {}
        None => events(Event::Note(format!(
            "Apple's catalog gives no SHA-1 for {name}: it is kept unchecked"
        ))),
    }
    crate::sys::rename(&part_path, &done)
        .with_context(|| format!("rename {} to {name}", part_path.display()))?;
    let _ = std::fs::remove_file(&kept_path);
    // Held still, so a download that takes the lock after this finds the file.
    let _ = std::fs::remove_file(lock_path(dir, name));
    Ok(done)
}

/// The length of the file at `url`, from a request for its first byte, and its validator
/// ([`validator_of`]). A try that meets an outage ([`is_outage`], or a 5xx or 429) goes to
/// `outage`, with when the try began, which waits or gives up. Ends where `cancel` is set
/// meanwhile ([`unless_stopped`]).
fn length(
    client: &Client,
    url: &str,
    cancel: &AtomicBool,
    outage: &mut dyn FnMut(Instant, anyhow::Error) -> Result<()>,
) -> Result<(u64, Option<String>)> {
    let mut tries = 0;
    loop {
        let began = Instant::now();
        let (c, u) = (client.clone(), url.to_owned());
        let (_, r) = match unless_stopped(cancel, move || c.get(&u, Some("bytes=0-0")))? {
            Ok(a) => a,
            Err(err) => {
                unanswered(err, &mut tries, |err| outage(began, err))?;
                continue;
            }
        };
        let total = match r.status().as_u16() {
            206 => header(&r, "content-range")
                .and_then(content_range)
                .map(|c| c.2),
            200 => header(&r, "content-length").and_then(|v| v.parse().ok()),
            s if is_outage_status(s) => {
                outage(began, anyhow::anyhow!("Apple's CDN answered {s}"))?;
                continue;
            }
            s => bail!("Apple's CDN answered {s} for {url}"),
        };
        let total = total.context("Apple's CDN answered the IPSW without its length")?;
        return Ok((total, validator_of(&r)));
    }
}

/// What binds a request that continues a part to the file its bytes came from (RFC 9110's
/// If-Range): the answer's ETag where it is a strong one, as If-Range takes, else its
/// Last-Modified date; `None` where it gives neither.
fn validator_of(r: &ureq::http::Response<ureq::Body>) -> Option<String> {
    match header(r, "etag") {
        Some(t) if !t.starts_with("W/") => Some(t.to_owned()),
        _ => header(r, "last-modified").map(str::to_owned),
    }
}

/// The file beside a download's part that keeps the validator its bytes were fetched under
/// ([`validator_of`]): hidden, as the lock file is.
fn validator_path(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!(".{name}.validator"))
}

/// The validator kept beside a part ([`keep_validator`]), if any.
fn kept_validator(path: &Path) -> Option<String> {
    let v = std::fs::read_to_string(path).ok()?;
    let v = v.trim();
    (!v.is_empty()).then(|| v.to_owned())
}

/// Keeps `v` beside the part as the validator its bytes are fetched under, or none where the
/// CDN gives none: written aside and renamed, so a stop leaves no half of one, nor a power cut an
/// empty one, which would have the part go on as any file's.
fn keep_validator(path: &Path, v: Option<&str>) -> Result<()> {
    let Some(v) = v else {
        let _ = std::fs::remove_file(path);
        return Ok(());
    };
    crate::sys::put(path, format!("{v}\n").as_bytes())
        .with_context(|| format!("write {}", path.display()))
}

/// Whether the validator `kept` with a part names another file than the one Apple's CDN has
/// now, whose validator is `now`; a part kept without one, as an earlier reims-restore's, is
/// taken for the same file.
fn another(kept: Option<&str>, now: Option<&str>) -> bool {
    matches!((kept, now), (Some(k), Some(n)) if k != n)
}

/// The error that ends a download whose file Apple's CDN now answers as `now` bytes, where it
/// answered `was` as the download began: the file changed. The part and its validator, at
/// `part` and `kept`, are removed, since they are of a file the CDN no longer has.
fn changed(part: &Path, kept: &Path, name: &str, now: u64, was: u64) -> anyhow::Error {
    let _ = std::fs::remove_file(part);
    let _ = std::fs::remove_file(kept);
    anyhow::anyhow!(
        "Apple's CDN now answers {name} as {now} bytes, where it answered {was} as this \
         download began: the file changed. Its part was removed: download it again"
    )
}

/// A new, empty `.part`, made where none is.
fn new_part(path: &Path) -> Result<File> {
    OpenOptions::new()
        .create_new(true)
        .append(true)
        .open(path)
        .with_context(|| format!("make {}", path.display()))
}

/// Unlinks the `.part` at `path` and makes a new one in its place, to download the file from
/// its start: the old file is never truncated, so another name for it keeps what it holds.
fn replace_part(path: &Path) -> Result<File> {
    std::fs::remove_file(path).with_context(|| format!("remove {}", path.display()))?;
    new_part(path)
}

/// Replaces the `.part` at `path` ([`replace_part`]) with a download under way: `have` and
/// `hash`, its bytes held and their digest, start over too.
fn start_over(path: &Path, have: &mut u64, hash: &mut Sha1) -> Result<File> {
    let part = replace_part(path)?;
    *have = 0;
    *hash = Sha1::new();
    Ok(part)
}

/// What downloading `e`'s IPSW into `dir` still takes: the file's length on Apple's CDN, and how
/// much of it `dir` holds (all of it where the file is there; none of a part that the download
/// starts over).
pub fn remaining(client: &Client, e: &Entry, dir: &Path) -> Result<(u64, u64)> {
    let name = e.file_name();
    if let Ok(m) = std::fs::metadata(dir.join(name)) {
        return Ok((m.len(), m.len()));
    }
    let have = std::fs::metadata(dir.join(format!("{name}.part"))).map_or(0, |m| m.len());
    let mut tries = 0;
    let (total, now) = length(client, &e.url, &AtomicBool::new(false), &mut |_, err| {
        retry(&mut tries, err)
    })?;
    let kept = kept_validator(&validator_path(dir, name));
    // a part longer than the file, or of another file, is started over
    let stale = have > total || another(kept.as_deref(), now.as_deref());
    Ok((total, if stale { 0 } else { have }))
}

/// The lock file a download of `name` holds in its directory: hidden, so a listing of the
/// directory's files leaves it out.
pub fn lock_path(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!(".{name}.lock"))
}

/// Takes the lock of a download of `name` into `dir`, held until the file returned closes, or
/// says another download has it.
fn lock(dir: &Path, name: &str) -> Result<File> {
    let path = lock_path(dir, name);
    let f = OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&path)
        .with_context(|| format!("open {}", path.display()))?;
    if !matches!(try_lock_let_go(&f), Ok(true)) {
        bail!("another download of {name} is running");
    }
    Ok(f)
}

/// How long [`try_lock_let_go`] waits for a lock another holds before it takes it for a running
/// holder's: a few milliseconds is what a forked child holds a lock on for on a busy host.
pub const LOCK_LET_GO: Duration = Duration::from_secs(1);

/// Takes `f`'s lock (flock(LOCK_EX | LOCK_NB) on Unix, LockFileEx on Windows; it goes when the
/// file is closed), waiting up to [`LOCK_LET_GO`] where another holds it: `Ok(false)` where it is
/// held still, `Err` where the file takes no lock. flock's lock is the open file's, which a fork
/// shares: a lock its holder let go of, its file closed or its process ended, is held on by each
/// child that another thread of the holder's process forked before, until that child execs.
pub fn try_lock_let_go(f: &File) -> std::io::Result<bool> {
    try_lock_pausing(f, &mut || std::thread::sleep(Duration::from_millis(5)))
}

/// [`try_lock_let_go`], with `pause` between two looks at the lock: once at least, and with a look
/// after the last, so that a process that stood still for the whole wait looks again.
pub fn try_lock_pausing(f: &File, pause: &mut dyn FnMut()) -> std::io::Result<bool> {
    let since = std::time::Instant::now();
    let mut over = false;
    loop {
        match f.try_lock() {
            Ok(()) => return Ok(true),
            Err(std::fs::TryLockError::WouldBlock) if !over => {
                pause();
                over = since.elapsed() >= LOCK_LET_GO;
            }
            Err(std::fs::TryLockError::WouldBlock) => return Ok(false),
            Err(std::fs::TryLockError::Error(e)) => return Err(e),
        }
    }
}

/// Hashes the first `have` bytes of the file at `path` into `hash`, opening it to read alone.
fn hash_prefix(path: &Path, have: u64, hash: &mut Sha1, cancel: &AtomicBool) -> Result<()> {
    let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut r = f.take(have);
    let mut buf = vec![0u8; 1 << 20];
    loop {
        ensure!(!cancel.load(Ordering::SeqCst), "the download was stopped");
        let n = r.read(&mut buf)?;
        if n == 0 {
            return Ok(());
        }
        hash.update(&buf[..n]);
    }
}

/// What follows a request that ended in `err` with no answer: an outage goes to `outage`, which
/// waits or gives up, and another failure of the network's is counted in `tries` ([`retry`]).
/// Anything else ends the download, a certificate that isn't valid among it.
fn unanswered(
    err: anyhow::Error,
    tries: &mut u32,
    outage: impl FnOnce(anyhow::Error) -> Result<()>,
) -> Result<()> {
    if is_bad_certificate(&err) {
        Err(err.context(BAD_CERTIFICATE))
    } else if is_outage(&err) {
        outage(err)
    } else if is_network(&err) {
        retry(tries, err)
    } else {
        Err(err)
    }
}

/// Counts a try that failed other than by an outage, waiting before the next, or ends the
/// download with `err` after the last ([`TRIES`]).
fn retry(tries: &mut u32, err: anyhow::Error) -> Result<()> {
    *tries += 1;
    if *tries >= TRIES {
        return Err(err.context(format!("the download failed {TRIES} times in a row")));
    }
    std::thread::sleep(Duration::from_millis(250 << *tries));
    Ok(())
}

/// Whether `err` is the network's, which another try may not meet, rather than a refusal.
fn is_network(err: &anyhow::Error) -> bool {
    err.chain()
        .any(|c| c.downcast_ref::<ureq::Error>().is_some())
}

/// Whether `err` is an outage's, which waiting may end: the network down or Apple's CDN out of
/// reach (a connection refused, reset or cut, a timeout, a name that doesn't resolve).
fn is_outage(err: &anyhow::Error) -> bool {
    err.chain()
        .filter_map(|c| c.downcast_ref::<ureq::Error>())
        .any(is_outage_error)
}

/// Whether an answer's `status` is an outage's, which waiting may end: a server error (5xx), or
/// 429, the CDN asking for fewer requests.
fn is_outage_status(status: u16) -> bool {
    status >= 500 || status == 429
}

/// Whether `err` is a TLS certificate the client doesn't trust, which waiting doesn't end:
/// Apple's CDN's not valid, or another host's answering in its place. rustls's error comes
/// inside the I/O error ureq answers (rustls 0.23.46's `complete_io`, ureq 3.5.1), which
/// [`is_outage`] takes for an outage's.
fn is_bad_certificate(err: &anyhow::Error) -> bool {
    certificate_error(err).is_some()
}

/// What the client has against the TLS certificate `err` tells of, where it tells of one.
fn certificate_error(err: &anyhow::Error) -> Option<&rustls::CertificateError> {
    err.chain().find_map(|c| {
        let tls: Option<&rustls::Error> = match c.downcast_ref::<ureq::Error>() {
            Some(ureq::Error::Rustls(e)) => Some(e),
            Some(ureq::Error::Io(io)) => io.get_ref().and_then(|i| i.downcast_ref()),
            _ => None,
        };
        match tls {
            Some(rustls::Error::InvalidCertificate(e)) => Some(e),
            _ => None,
        }
    })
}

/// What to tell a person of `err`, a request's, where the certificate it met has expired or is not
/// valid yet by this computer's clock, which says `now`: every server's seems so where the clock is
/// wrong, as an old computer's is once its battery is empty. None for any other error.
pub fn wrong_clock(err: &anyhow::Error, now: &str) -> Option<String> {
    use rustls::CertificateError as E;
    let by_its_dates = matches!(
        certificate_error(err)?,
        E::Expired | E::ExpiredContext { .. } | E::NotValidYet | E::NotValidYetContext { .. }
    );
    by_its_dates.then(|| {
        format!(
            "This computer's date and time are {now}: if they are wrong, set them right and try \
             again"
        )
    })
}

/// Whether ureq's `e` is an outage's ([`is_outage`]).
fn is_outage_error(e: &ureq::Error) -> bool {
    use ureq::Error as E;
    matches!(
        e,
        E::Io(_) | E::Timeout(_) | E::HostNotFound | E::ConnectionFailed
    )
}

/// An outage a download is waiting out: the tries in a row that met it, and when the first of
/// them began.
#[derive(Default)]
struct Outage {
    tries: u32,
    since: Option<Instant>,
}

/// Waits out the outage `err` shows, met by a try that began at `began`: [`OUTAGE`]'s first
/// wait, doubled at each try in a row that meets it to its longest, said as a note with what
/// failed and how long the outage has lasted, from the start of its first try. Ends the
/// download where it is stopped meanwhile.
fn wait_out(
    outage: &mut Outage,
    began: Instant,
    err: anyhow::Error,
    events: &mut dyn FnMut(Event),
    cancel: &AtomicBool,
) -> Result<()> {
    outage.tries += 1;
    let since = *outage.since.get_or_insert(began);
    let doubled = OUTAGE.first.saturating_mul(1 << (outage.tries - 1).min(16));
    let wait = doubled.min(OUTAGE.longest);
    events(Event::Note(format!(
        "the download is waiting out an outage that has lasted {} ({err:#}): trying again in {} s",
        lasted(since.elapsed()),
        wait.as_secs()
    )));
    let until = Instant::now() + wait;
    loop {
        ensure!(!cancel.load(Ordering::SeqCst), "the download was stopped");
        let left = until.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Ok(());
        }
        std::thread::sleep(left.min(STOP_POLL));
    }
}

/// `d` as a log reads it plainly: seconds, then minutes and seconds, then hours and minutes.
fn lasted(d: Duration) -> String {
    let s = d.as_secs();
    match s {
        0..60 => format!("{s} s"),
        60..3600 => format!("{} min {} s", s / 60, s % 60),
        _ => format!("{} h {} min", s / 3600, s / 60 % 60),
    }
}

/// Runs `request`, which can block on the network as long as the client's timeouts allow (a
/// minute each), on a thread of its own, and waits for its answer while `cancel` is unset: a
/// stop ends the wait within [`STOP_POLL`], and the thread ends by itself at the answer or the
/// timeout, the answer dropped. Before, a stop waited for the answer or the minute.
fn unless_stopped<T: Send + 'static>(
    cancel: &AtomicBool,
    request: impl FnOnce() -> T + Send + 'static,
) -> Result<T> {
    let answer = unless_stopped_for(cancel, None, request)?;
    answer.context("the request ended unanswered")
}

/// [`unless_stopped`], waiting no longer than `limit` where one is given: `None` where no answer
/// came in it.
pub(crate) fn unless_stopped_for<T: Send + 'static>(
    cancel: &AtomicBool,
    limit: Option<Duration>,
    request: impl FnOnce() -> T + Send + 'static,
) -> Result<Option<T>> {
    let began = Instant::now();
    let (tx, rx) = mpsc::sync_channel(1);
    std::thread::Builder::new()
        .name("ipsw-request".into())
        .spawn(move || {
            let _ = tx.send(request());
        })
        .context("start a thread for the download's request")?;
    loop {
        ensure!(!cancel.load(Ordering::SeqCst), "the download was stopped");
        match rx.recv_timeout(STOP_POLL) {
            Ok(answer) => return Ok(Some(answer)),
            Err(RecvTimeoutError::Timeout) if limit.is_some_and(|l| began.elapsed() >= l) => {
                return Ok(None);
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => bail!("the request ended unanswered"),
        }
    }
}

/// Reads `body`, up to `limit` bytes, on a thread of its own, so a body that stalls keeps no
/// stop waiting: its pieces come on the receiver as they arrive, a read's error is the last,
/// and the receiver's disconnection is the body's end. The thread ends at its next piece where
/// the receiver is dropped, or at the client's timeout of a read.
fn read_on_a_thread(body: ureq::Body, limit: u64) -> Result<Receiver<io::Result<Vec<u8>>>> {
    let (tx, rx) = mpsc::sync_channel(4);
    std::thread::Builder::new()
        .name("ipsw-body".into())
        .spawn(move || {
            let mut r = body.into_with_config().limit(limit).reader();
            let mut buf = vec![0u8; 1 << 20];
            loop {
                let piece = match r.read(&mut buf) {
                    Ok(0) => return,
                    Ok(n) => Ok(buf[..n].to_vec()),
                    Err(err) => Err(err),
                };
                let last = piece.is_err();
                if tx.send(piece).is_err() || last {
                    return;
                }
            }
        })
        .context("start a thread for the download's body")?;
    Ok(rx)
}

fn header<'a>(r: &'a ureq::http::Response<ureq::Body>, name: &str) -> Option<&'a str> {
    r.headers().get(name).and_then(|v| v.to_str().ok())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_server::{HELD, HUNG, Reply, Seen, Server};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, AtomicUsize};

    const NAME: &str = "UniversalMac_31.0_30A100_Restore.ipsw";

    fn data() -> Vec<u8> {
        (0..3_000_000u32)
            .map(|i| (i.wrapping_mul(2654435761) >> 24) as u8)
            .collect()
    }

    fn sha1_hex(b: &[u8]) -> String {
        Sha1::digest(b).iter().map(|b| format!("{b:02x}")).collect()
    }

    /// The validator kept beside a part is on the disk before it takes its name: a power cut would
    /// else leave an empty one, which binds the part to no file.
    #[test]
    fn a_parts_validator_is_synced_before_its_name() {
        use crate::sys::syncs::{Holds, watch};
        let d = temp_dir("validator");
        std::fs::create_dir_all(&d).unwrap();
        let path = validator_path(&d, NAME);
        let (kept, synced) = watch(|| keep_validator(&path, Some("\"a\"")));
        kept.unwrap();
        assert_eq!(kept_validator(&path).as_deref(), Some("\"a\""));
        let first = synced.first().expect("it is synced");
        assert_eq!(first.holds, Holds::Bytes(b"\"a\"\n".to_vec()));
        assert_ne!(first.path.file_name(), path.file_name());
        std::fs::remove_dir_all(&d).unwrap();
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("reims-restore-dl-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    /// A CDN serving `data` at /NAME by ranges, or whole where `ignore_range`; its first answer
    /// to a request for more than the first byte (the length's) is cut off after `cut` bytes.
    fn cdn(data: Vec<u8>, cut: Option<usize>, ignore_range: bool) -> Server {
        let answers = AtomicUsize::new(0);
        Server::start(move |path, req| {
            if path != format!("/x/{NAME}") {
                return Reply::from((404, vec![], vec![]));
            }
            let len = data.len();
            let range = req.header("range").and_then(|r| r.strip_prefix("bytes="));
            if range == Some("0-0") && !ignore_range {
                return Reply::from((
                    206,
                    vec![("Content-Range".into(), format!("bytes 0-0/{len}"))],
                    data[..1].to_vec(),
                ));
            }
            let a: usize = range
                .and_then(|r| r.strip_suffix('-'))
                .map_or(0, |a| a.parse().unwrap());
            let first = range != Some("0-0") && answers.fetch_add(1, Ordering::SeqCst) == 0;
            let mut r = if ignore_range || range.is_none() {
                Reply::from((200, vec![], data.clone()))
            } else if a >= len {
                Reply::from((
                    416,
                    vec![("Content-Range".into(), format!("bytes */{len}"))],
                    vec![],
                ))
            } else {
                Reply::from((
                    206,
                    vec![(
                        "Content-Range".into(),
                        format!("bytes {a}-{}/{len}", len - 1),
                    )],
                    data[a..].to_vec(),
                ))
            };
            if first {
                r.cut = cut;
            }
            r
        })
    }

    /// A CDN's answer to `req` for the file `data` whose ETag is `etag`: the range asked for
    /// (206), with the ETag, unless the request's If-Range isn't that ETag, which gets the
    /// whole file (200), as does a request with no range.
    fn answer(data: &[u8], etag: Option<&str>, req: &Seen) -> Reply {
        let len = data.len();
        let mut h = Vec::new();
        if let Some(t) = etag {
            h.push(("ETag".to_owned(), t.to_owned()));
        }
        let stale = req.header("if-range").is_some_and(|v| Some(v) != etag);
        let range = req
            .header("range")
            .and_then(|r| r.strip_prefix("bytes="))
            .and_then(|r| r.split_once('-'));
        match range {
            Some((a, b)) if !stale => {
                let a: usize = a.parse().unwrap();
                let b: usize = b.parse().unwrap_or(len - 1);
                h.push(("Content-Range".into(), format!("bytes {a}-{b}/{len}")));
                Reply::from((206, h, data[a..=b].to_vec()))
            }
            _ => Reply::from((200, h, data.to_vec())),
        }
    }

    /// The notes among a download's events.
    fn notes(ev: &[Event]) -> Vec<&str> {
        let mut v = Vec::new();
        for e in ev {
            if let Event::Note(n) = e {
                v.push(n.as_str());
            }
        }
        v
    }

    /// Another file of `data`'s length, every byte of it different.
    fn other(data: &[u8]) -> Vec<u8> {
        data.iter().map(|b| b ^ 0x5a).collect()
    }

    fn entry(s: &Server, sha1: Option<String>) -> Entry {
        Entry {
            version: "31.0".into(),
            build: "30A100".into(),
            url: s.url(&format!("/x/{NAME}")),
            sha1,
            size: None,
        }
    }

    fn plenty(_: &Path) -> Result<u64> {
        Ok(u64::MAX / 2)
    }

    fn run(e: &Entry, dir: &Path, cancel: &AtomicBool) -> (Result<PathBuf>, Vec<Event>) {
        let mut seen = Vec::new();
        let r = download_with(
            &Client::local(),
            e,
            dir,
            &mut |ev| seen.push(ev),
            cancel,
            &plenty,
        );
        (r, seen)
    }

    /// A download of `e` into `dir` through `client` on a thread of its own, so a test can stop
    /// it while it blocks: its result comes on the receiver, and the bytes it has go to `have`
    /// as they come.
    fn spawn_run(
        client: Client,
        e: Entry,
        dir: PathBuf,
        cancel: Arc<AtomicBool>,
        have: Arc<AtomicU64>,
    ) -> Receiver<Result<PathBuf>> {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let r = download_with(
                &client,
                &e,
                &dir,
                &mut |ev| {
                    if let Event::Progress { done, .. } = ev {
                        have.store(done, Ordering::SeqCst);
                    }
                },
                &cancel,
                &plenty,
            );
            let _ = tx.send(r);
        });
        rx
    }

    /// Waits for `ready`, up to [`HUNG`].
    fn wait_for(what: &str, ready: impl Fn() -> bool) {
        let since = Instant::now();
        while !ready() {
            assert!(since.elapsed() < HUNG, "no {what} in {HUNG:?}");
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    /// Stops the download whose result `rx` gives, by `cancel`, as Ctrl-C or SIGTERM does
    /// (reims-ctl's and the CLI's handlers set the flag). What the download waits for is
    /// [`HELD`] back and its client waits as long, so only the stop ends it: one that waits for
    /// either is hung.
    fn stop(cancel: &AtomicBool, rx: &Receiver<Result<PathBuf>>) -> Result<PathBuf> {
        // The stop is looked for that often, so it ends the download within a second.
        const { assert!(STOP_POLL.as_millis() < 1000) }
        cancel.store(true, Ordering::SeqCst);
        rx.recv_timeout(HUNG)
            .expect("the stopped download waited on")
    }

    /// The notes of a download's waits for an outage to end.
    fn waits(ev: &[Event]) -> Vec<&str> {
        notes(ev)
            .into_iter()
            .filter(|n| n.contains("waiting out"))
            .collect()
    }

    /// A certificate for 127.0.0.1, made for these tests and trusted by no client, and its key.
    const UNTRUSTED_CERT: &str = "\
-----BEGIN CERTIFICATE-----\n\
MIIBbjCCARWgAwIBAgIUIHQGZ5wQlMIOtOnWKHds2/lYFgkwCgYIKoZIzj0EAwIw\n\
FDESMBAGA1UEAwwJMTI3LjAuMC4xMCAXDTI2MTIxNjIzNDkzMloYDzIxMjYxMTIy\n\
MjM0OTMyWjAUMRIwEAYDVQQDDAkxMjcuMC4wLjEwWTATBgcqhkjOPQIBBggqhkjO\n\
PQMBBwNCAATnSZysB1EOfrmTtD69UPw/WnQLFy0lZeCM6uT0dnN+QlCBxKajGU8a\n\
5iVJ3Djj1Z27ICQb8NmveixxIoOzd2U2o0MwQTAdBgNVHQ4EFgQUNxNyPGC64Yqj\n\
BkyHaCPCQrTweq8wDwYDVR0TAQH/BAUwAwEB/zAPBgNVHREECDAGhwR/AAABMAoG\n\
CCqGSM49BAMCA0cAMEQCICe8kE46m9aHIPxTXAG8cocdadWaQytWczp4o3eHjjMS\n\
AiBzCSrOjl9JlkO0Qzxsx2KNzumICymQDmIVMVPJYCo30g==\n\
-----END CERTIFICATE-----\n\
";
    const UNTRUSTED_KEY: &str = "\
-----BEGIN PRIVATE KEY-----\n\
MIGHAgEAMBMGByqGSM49AgEGCCqGSM49AwEHBG0wawIBAQQgmYmJK7Cv3ueguRke\n\
f3xY0h8nFIMEIeTpcclJLyDn9TihRANCAATnSZysB1EOfrmTtD69UPw/WnQLFy0l\n\
ZeCM6uT0dnN+QlCBxKajGU8a5iVJ3Djj1Z27ICQb8NmveixxIoOzd2U2\n\
-----END PRIVATE KEY-----\n\
";

    /// An HTTPS server on this host with [`UNTRUSTED_CERT`]: it counts the connections it takes
    /// in `connections` and ends each at its handshake. Its port.
    fn untrusted_https(connections: Arc<AtomicUsize>) -> u16 {
        use rustls::pki_types::pem::PemObject as _;
        use rustls::pki_types::{CertificateDer, PrivateKeyDer};
        let cert = CertificateDer::from_pem_slice(UNTRUSTED_CERT.as_bytes()).unwrap();
        let key = PrivateKeyDer::from_pem_slice(UNTRUSTED_KEY.as_bytes()).unwrap();
        let provider = Arc::new(rustls::crypto::ring::default_provider());
        let config = rustls::ServerConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_no_client_auth()
            .with_single_cert(vec![cert], key)
            .unwrap();
        let config = Arc::new(config);
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        std::thread::spawn(move || {
            for s in l.incoming() {
                let Ok(mut s) = s else { continue };
                connections.fetch_add(1, Ordering::SeqCst);
                let mut c = rustls::ServerConnection::new(config.clone()).unwrap();
                std::thread::spawn(
                    move || {
                        while c.is_handshaking() && c.complete_io(&mut s).is_ok() {}
                    },
                );
            }
        });
        port
    }

    /// A body that stops part way is continued by a ranged request from where it stopped, and
    /// the file, checked, takes Apple's name.
    #[test]
    fn a_download_continues_where_its_answer_stopped() {
        let d = data();
        let s = cdn(d.clone(), Some(1_000_000), false);
        let dir = temp_dir("resume");
        let (r, ev) = run(
            &entry(&s, Some(sha1_hex(&d))),
            &dir,
            &AtomicBool::new(false),
        );
        assert_eq!(r.unwrap(), dir.join(NAME));
        assert_eq!(std::fs::read(dir.join(NAME)).unwrap(), d);
        assert!(!dir.join(format!("{NAME}.part")).exists());
        // and its lock file is gone with it
        assert!(!lock_path(&dir, NAME).exists());
        let ranges: Vec<_> = s
            .requests()
            .iter()
            .map(|q| q.header("range").unwrap().to_owned())
            .collect();
        assert_eq!(ranges, ["bytes=0-0", "bytes=0-", "bytes=1000000-"]);
        assert_eq!(ev[0], Event::Step("Downloading macOS 31.0 (30A100)".into()));
        assert!(ev.contains(&Event::Progress {
            what: "Downloading macOS 31.0 (30A100)".into(),
            done: 3_000_000,
            total: 3_000_000
        }));
        // a second download finds it, and asks for nothing
        let (r, _) = run(
            &entry(&s, Some(sha1_hex(&d))),
            &dir,
            &AtomicBool::new(false),
        );
        assert_eq!(r.unwrap(), dir.join(NAME));
        assert_eq!(s.requests().len(), 3);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A `.part` left by an earlier run is continued; where the CDN answers the whole file
    /// instead of the range, it starts over; a `.part` as long as the file is only checked,
    /// with nothing fetched past the file's length.
    #[test]
    fn a_partial_file_is_continued_or_started_over() {
        let d = data();
        for (ignore_range, have, ranges) in [
            (false, 1_234_567, &["bytes=0-0", "bytes=1234567-"][..]),
            (true, 1_234_567, &["bytes=0-0", "bytes=1234567-"][..]),
            (false, 3_000_000, &["bytes=0-0"][..]),
        ] {
            let s = cdn(d.clone(), None, ignore_range);
            let dir = temp_dir("partial");
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join(format!("{NAME}.part")), &d[..have]).unwrap();
            let (r, _) = run(
                &entry(&s, Some(sha1_hex(&d))),
                &dir,
                &AtomicBool::new(false),
            );
            assert_eq!(r.unwrap(), dir.join(NAME), "{ignore_range} {have}");
            assert_eq!(std::fs::read(dir.join(NAME)).unwrap(), d);
            let asked: Vec<_> = s
                .requests()
                .iter()
                .map(|q| q.header("range").unwrap().to_owned())
                .collect();
            assert_eq!(asked, ranges);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// A `.part` that is another name for a file (a hard link) keeps that file as it was when
    /// the download starts over: the part is unlinked and made anew, never truncated or
    /// rewritten in place. So does a `.part` longer than the file.
    #[test]
    fn starting_over_leaves_another_name_for_the_part_as_it_was() {
        let d = data();
        for (ignore_range, kept) in [(true, vec![9u8; 1000]), (false, vec![9u8; 3_000_001])] {
            let s = cdn(d.clone(), None, ignore_range);
            let dir = temp_dir("links");
            std::fs::create_dir_all(&dir).unwrap();
            let other = dir.join("other.bin");
            std::fs::write(&other, &kept).unwrap();
            std::fs::hard_link(&other, dir.join(format!("{NAME}.part"))).unwrap();
            let (r, _) = run(
                &entry(&s, Some(sha1_hex(&d))),
                &dir,
                &AtomicBool::new(false),
            );
            assert_eq!(r.unwrap(), dir.join(NAME), "{ignore_range}");
            assert_eq!(std::fs::read(dir.join(NAME)).unwrap(), d);
            assert_eq!(std::fs::read(&other).unwrap(), kept, "{ignore_range}");
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// A file that changes on Apple's CDN while it downloads gets none of the new file's bytes
    /// added to the old one's: each request that continues the part carries the validator its
    /// bytes were fetched under (If-Range, the file's ETag), and the CDN's answer to a stale one,
    /// the whole new file, starts the part over from that answer. Before, the part went on with
    /// the new file's bytes, failed its SHA-1 and was removed, all of it.
    #[test]
    fn a_file_that_changes_mid_download_starts_its_part_over() {
        let b = other(&data());
        let (fa, fb) = (data(), b.clone());
        let answers = AtomicUsize::new(0);
        let s = Server::start(move |_, req| {
            // the length's answer and the first ranged one, cut part way, are the old file's
            match answers.fetch_add(1, Ordering::SeqCst) {
                0 => answer(&fa, Some("\"a\""), req),
                1 => Reply {
                    cut: Some(1_000_000),
                    ..answer(&fa, Some("\"a\""), req)
                },
                _ => answer(&fb, Some("\"b\""), req),
            }
        });
        let dir = temp_dir("changed");
        let (r, _) = run(
            &entry(&s, Some(sha1_hex(&b))),
            &dir,
            &AtomicBool::new(false),
        );
        assert_eq!(r.unwrap(), dir.join(NAME));
        assert_eq!(std::fs::read(dir.join(NAME)).unwrap(), b);
        let q = s.requests();
        assert_eq!(q.len(), 3);
        assert_eq!(q[2].header("range"), Some("bytes=1000000-"));
        assert_eq!(q[2].header("if-range"), Some("\"a\""));
        assert!(!dir.join(format!(".{NAME}.validator")).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A part an earlier download left of a file Apple's CDN no longer has (the validator kept
    /// beside it is not the file's now) is started over, not continued with the new file's
    /// bytes, and the download says why.
    #[test]
    fn a_part_of_a_file_the_cdn_no_longer_has_is_started_over() {
        let (a, b) = (data(), other(&data()));
        let fb = b.clone();
        let s = Server::start(move |_, req| answer(&fb, Some("\"b\""), req));
        let dir = temp_dir("stale-part");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(format!("{NAME}.part")), &a[..1_234_567]).unwrap();
        std::fs::write(dir.join(format!(".{NAME}.validator")), "\"a\"\n").unwrap();
        let (r, ev) = run(
            &entry(&s, Some(sha1_hex(&b))),
            &dir,
            &AtomicBool::new(false),
        );
        assert_eq!(r.unwrap(), dir.join(NAME));
        assert_eq!(std::fs::read(dir.join(NAME)).unwrap(), b);
        let asked: Vec<_> = s
            .requests()
            .iter()
            .map(|q| q.header("range").unwrap().to_owned())
            .collect();
        assert_eq!(asked, ["bytes=0-0", "bytes=0-"]);
        let notes = notes(&ev);
        assert!(
            notes.iter().any(|n| n.contains("changed since its part")),
            "{notes:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A file whose length changes on Apple's CDN mid-download, with no validator to bind its
    /// ranges, is refused at the first range that names the new length: its part is removed,
    /// and the error says why. Before, each such range started the part over, and the next did
    /// again, without end.
    #[test]
    fn a_file_whose_length_changes_mid_download_is_refused() {
        let a = data();
        let (fa, fb) = (a.clone(), a[..2_000_000].to_vec());
        let answers = AtomicUsize::new(0);
        let s = Server::start(move |_, req| match answers.fetch_add(1, Ordering::SeqCst) {
            0 => answer(&fa, None, req),
            1 => Reply {
                cut: Some(1_000_000),
                ..answer(&fa, None, req)
            },
            // past a few requests, a 404 ends a download that starts over without end
            2..=9 => answer(&fb, None, req),
            _ => Reply::from((404, vec![], vec![])),
        });
        let dir = temp_dir("length-changed");
        let (r, _) = run(
            &entry(&s, Some(sha1_hex(&a))),
            &dir,
            &AtomicBool::new(false),
        );
        let e = r.unwrap_err().to_string();
        assert!(
            e.contains("now answers") && e.contains("the file changed"),
            "{e}"
        );
        assert!(!dir.join(format!("{NAME}.part")).exists());
        assert_eq!(s.requests().len(), 3);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// An outage longer than the tries a failing request gets (Apple's CDN answering 503 seven
    /// times in a row) is waited out: the download goes on once the CDN answers again, and says
    /// each wait. Before, the fifth failure in a row ended it.
    #[test]
    fn a_download_waits_out_an_outage() {
        let d = data();
        let fd = d.clone();
        let answers = AtomicUsize::new(0);
        let s = Server::start(move |_, req| {
            if (1..=7).contains(&answers.fetch_add(1, Ordering::SeqCst)) {
                return Reply::from((503, vec![], vec![]));
            }
            answer(&fd, None, req)
        });
        let dir = temp_dir("outage");
        let (r, ev) = run(
            &entry(&s, Some(sha1_hex(&d))),
            &dir,
            &AtomicBool::new(false),
        );
        assert_eq!(r.unwrap(), dir.join(NAME));
        assert_eq!(std::fs::read(dir.join(NAME)).unwrap(), d);
        let notes = notes(&ev);
        let waits = notes
            .iter()
            .filter(|n| n.contains("trying again in"))
            .count();
        assert_eq!(waits, 7, "{notes:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Each server error is waited out as an outage, as 503 is.
    #[test]
    fn a_download_waits_out_each_server_error() {
        let d = data();
        let fd = d.clone();
        let answers = AtomicUsize::new(0);
        let s = Server::start(move |_, req| match answers.fetch_add(1, Ordering::SeqCst) {
            1 => Reply::from((500, vec![], vec![])),
            2 => Reply::from((502, vec![], vec![])),
            3 => Reply::from((504, vec![], vec![])),
            _ => answer(&fd, None, req),
        });
        let dir = temp_dir("server-errors");
        let (r, ev) = run(
            &entry(&s, Some(sha1_hex(&d))),
            &dir,
            &AtomicBool::new(false),
        );
        assert_eq!(r.unwrap(), dir.join(NAME));
        let waits = waits(&ev);
        assert_eq!(waits.len(), 3, "{waits:?}");
        for (n, status) in waits.iter().zip(["500", "502", "504"]) {
            assert!(n.contains(status), "{waits:?}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A CDN that answers 429, asking for fewer requests, is waited out, at the request for the
    /// file's length and at the one for its bytes. Before, a 429 ended the download.
    #[test]
    fn a_download_waits_out_a_cdn_that_asks_it_to_slow_down() {
        let d = data();
        let fd = d.clone();
        let answers = AtomicUsize::new(0);
        let s = Server::start(move |_, req| match answers.fetch_add(1, Ordering::SeqCst) {
            0 | 1 | 3 | 4 => Reply::from((429, vec![], vec![])),
            _ => answer(&fd, None, req),
        });
        let dir = temp_dir("slow-down");
        let (r, ev) = run(
            &entry(&s, Some(sha1_hex(&d))),
            &dir,
            &AtomicBool::new(false),
        );
        assert_eq!(r.unwrap(), dir.join(NAME));
        assert_eq!(std::fs::read(dir.join(NAME)).unwrap(), d);
        let waits = waits(&ev);
        assert_eq!(waits.len(), 4, "{waits:?}");
        assert!(waits.iter().all(|n| n.contains("429")), "{waits:?}");
        assert_eq!(s.requests().len(), 6);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A connection refused, the network down or the CDN out of reach, is waited out until the
    /// download is stopped.
    #[test]
    fn a_download_waits_out_a_refused_connection() {
        // a port nothing listens on
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let e = Entry {
            version: "31.0".into(),
            build: "30A100".into(),
            url: format!("http://127.0.0.1:{port}/x/{NAME}"),
            sha1: None,
            size: None,
        };
        let dir = temp_dir("refused-connection");
        let cancel = AtomicBool::new(false);
        let mut seen = Vec::new();
        let r = download_with(
            &Client::local(),
            &e,
            &dir,
            &mut |ev| {
                seen.push(ev);
                if waits(&seen).len() == 3 {
                    cancel.store(true, Ordering::SeqCst);
                }
            },
            &cancel,
            &plenty,
        );
        assert_eq!(r.unwrap_err().to_string(), "the download was stopped");
        assert_eq!(waits(&seen).len(), 3, "{seen:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// An answer that doesn't come within the client's time for one is waited out as an outage,
    /// and the next try goes on.
    #[test]
    fn a_download_waits_out_an_answer_that_stalls() {
        let d = data();
        let fd = d.clone();
        let answers = AtomicUsize::new(0);
        let s = Server::start(move |_, req| {
            if answers.fetch_add(1, Ordering::SeqCst) == 1 {
                std::thread::sleep(HELD);
            }
            answer(&fd, None, req)
        });
        let dir = temp_dir("stalled-answer");
        let mut seen = Vec::new();
        let r = download_with(
            &Client::local_timing_out(Duration::from_secs(3)),
            &entry(&s, Some(sha1_hex(&d))),
            &dir,
            &mut |ev| seen.push(ev),
            &AtomicBool::new(false),
            &plenty,
        );
        assert_eq!(r.unwrap(), dir.join(NAME));
        // One wait, and one more for each other answer a loaded host kept for the 3 s.
        let waits = waits(&seen);
        assert!(!waits.is_empty(), "nothing was waited out");
        assert!(waits.iter().all(|w| w.contains("timeout")), "{waits:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A refusal of the file (403, 404 or 410), at the request for its length or at the one for
    /// its bytes, ends the download at once with the status, waiting nothing out.
    #[test]
    fn a_refusal_ends_the_download_at_once() {
        let d = data();
        for status in [403u16, 404, 410] {
            for at in [0usize, 1] {
                let fd = d.clone();
                let answers = AtomicUsize::new(0);
                let s = Server::start(move |_, req| {
                    if answers.fetch_add(1, Ordering::SeqCst) == at {
                        return Reply::from((status, vec![], vec![]));
                    }
                    answer(&fd, Some("\"a\""), req)
                });
                let dir = temp_dir("refusal");
                let (r, ev) = run(&entry(&s, None), &dir, &AtomicBool::new(false));
                let e = format!("{:#}", r.unwrap_err());
                let want = format!("Apple's CDN answered {status}");
                assert!(e.contains(&want), "{e}");
                assert_eq!(s.requests().len(), at + 1, "{status} at {at}");
                assert!(notes(&ev).is_empty(), "{status} at {at}: {:?}", notes(&ev));
                let _ = std::fs::remove_dir_all(&dir);
            }
        }
    }

    /// A certificate the client doesn't trust ends the download at once, at the first
    /// connection, with what was wrong with it. Before, it was waited out as an outage, without
    /// end. rustls's reason is whichever check fails first: for [`UNTRUSTED_CERT`], a CA's
    /// certificate used as a server's, CaUsedAsEndEntity (measured, rustls 0.23.46), so the test
    /// holds rustls's class of error, not one reason.
    #[test]
    fn a_certificate_that_isnt_valid_ends_the_download_at_once() {
        let connections = Arc::new(AtomicUsize::new(0));
        let port = untrusted_https(connections.clone());
        let e = Entry {
            version: "31.0".into(),
            build: "30A100".into(),
            url: format!("https://127.0.0.1:{port}/x/{NAME}"),
            sha1: None,
            size: None,
        };
        let dir = temp_dir("certificate");
        let cancel = Arc::new(AtomicBool::new(false));
        let rx = spawn_run(
            Client::local_tls(),
            e,
            dir.clone(),
            cancel.clone(),
            Arc::default(),
        );
        let r = rx.recv_timeout(HUNG);
        // a download still trying ends with the test
        cancel.store(true, Ordering::SeqCst);
        let r = r.expect("the download went on");
        let e = format!("{:#}", r.unwrap_err());
        assert!(e.contains("certificate that isn't valid"), "{e}");
        assert!(e.contains("invalid peer certificate"), "{e}");
        assert_eq!(connections.load(Ordering::SeqCst), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A certificate refused for its dates names this computer's, whichever way ureq carries
    /// rustls's error; one refused for anything else, and an outage, don't.
    #[test]
    fn a_certificate_refused_for_its_dates_names_this_computers() {
        use rustls::CertificateError as E;
        let said = |e: ureq::Error| {
            let err = anyhow::Error::from(e).context("GET https://127.0.0.1/x");
            wrong_clock(&err.context(BAD_CERTIFICATE), "2019-01-01 00:12")
        };
        let refused = rustls::Error::InvalidCertificate;
        let in_io = |e: E| ureq::Error::Io(io::Error::new(io::ErrorKind::InvalidData, refused(e)));
        let clock = "This computer's date and time are 2019-01-01 00:12: if they are wrong, set \
                     them right and try again";
        let time = rustls::pki_types::UnixTime::since_unix_epoch(Duration::from_secs(1));
        let not_before = rustls::pki_types::UnixTime::since_unix_epoch(Duration::from_secs(2));
        for e in [
            E::NotValidYet,
            E::NotValidYetContext { time, not_before },
            E::Expired,
        ] {
            assert_eq!(said(in_io(e)).as_deref(), Some(clock));
        }
        let plain = ureq::Error::Rustls(refused(E::Expired));
        assert_eq!(said(plain).as_deref(), Some(clock));
        assert_eq!(said(in_io(E::UnknownIssuer)), None);
        assert_eq!(said(ureq::Error::HostNotFound), None);
    }

    /// Each wait for an outage to end says what failed and how long the outage has lasted, from
    /// the start of its first failed try, so a log of a run no one watched reads plainly.
    #[test]
    fn an_outages_wait_says_what_failed_and_how_long_it_has_lasted() {
        let d = data();
        let fd = d.clone();
        let answers = AtomicUsize::new(0);
        let s = Server::start(move |_, req| {
            if (1..=5).contains(&answers.fetch_add(1, Ordering::SeqCst)) {
                std::thread::sleep(Duration::from_millis(300));
                return Reply::from((503, vec![], vec![]));
            }
            answer(&fd, None, req)
        });
        let dir = temp_dir("outage-said");
        let (r, ev) = run(
            &entry(&s, Some(sha1_hex(&d))),
            &dir,
            &AtomicBool::new(false),
        );
        assert_eq!(r.unwrap(), dir.join(NAME));
        let waits = waits(&ev);
        assert_eq!(waits.len(), 5, "{waits:?}");
        assert!(waits.iter().all(|n| n.contains("503")), "{waits:?}");
        // Four more answers of 0.3 s each came between the first wait and the last: the time runs
        // on from the first try, however long a loaded host made any of them.
        let lasted = |n: &str| -> u64 {
            let said = n
                .split("has lasted ")
                .nth(1)
                .and_then(|n| n.split(" (").next());
            let words: Vec<&str> = said.unwrap().split(' ').collect();
            let units = words.chunks(2).map(|w| {
                let of = ["s", "min", "h"].iter().position(|u| *u == w[1]).unwrap();
                w[0].parse::<u64>().unwrap() * 60u64.pow(of as u32)
            });
            units.sum()
        };
        assert!(lasted(waits[4]) > lasted(waits[0]), "{waits:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A download stopped while it waits out an outage ends in that wait, keeping its part
    /// and the validator its bytes came under, and the next download continues the part, bound
    /// to that validator (If-Range), which the CDN answers with the rest (206).
    #[test]
    fn a_stop_during_an_outage_keeps_the_part_for_the_next_download() {
        let d = data();
        let fd = d.clone();
        let up = Arc::new(AtomicBool::new(false));
        let is_up = up.clone();
        let answers = AtomicUsize::new(0);
        let s = Server::start(move |_, req| match answers.fetch_add(1, Ordering::SeqCst) {
            0 => answer(&fd, Some("\"a\""), req),
            1 => Reply {
                cut: Some(1_000_000),
                ..answer(&fd, Some("\"a\""), req)
            },
            _ if !is_up.load(Ordering::SeqCst) => Reply::from((503, vec![], vec![])),
            _ => answer(&fd, Some("\"a\""), req),
        });
        let dir = temp_dir("stop-outage");
        let cancel = AtomicBool::new(false);
        let mut n = 0;
        let r = download_with(
            &Client::local(),
            &entry(&s, Some(sha1_hex(&d))),
            &dir,
            &mut |ev| {
                // stopped at the third wait
                if matches!(&ev, Event::Note(t) if t.contains("waiting out")) {
                    n += 1;
                    if n == 3 {
                        cancel.store(true, Ordering::SeqCst);
                    }
                }
            },
            &cancel,
            &plenty,
        );
        assert_eq!(r.unwrap_err().to_string(), "the download was stopped");
        assert_eq!(n, 3, "it tried again");
        assert_eq!(
            std::fs::read(dir.join(format!("{NAME}.part"))).unwrap(),
            d[..1_000_000]
        );
        assert_eq!(
            std::fs::read_to_string(dir.join(format!(".{NAME}.validator"))).unwrap(),
            "\"a\"\n"
        );
        up.store(true, Ordering::SeqCst);
        let (r, _) = run(
            &entry(&s, Some(sha1_hex(&d))),
            &dir,
            &AtomicBool::new(false),
        );
        assert_eq!(r.unwrap(), dir.join(NAME));
        assert_eq!(std::fs::read(dir.join(NAME)).unwrap(), d);
        let q = s.requests();
        let last = q.last().unwrap();
        assert_eq!(last.header("range"), Some("bytes=1000000-"));
        assert_eq!(last.header("if-range"), Some("\"a\""));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A download stopped while its request waits for an answer ends by the stop, not when the
    /// answer comes or the client's time for one runs out.
    #[test]
    fn a_stop_ends_a_download_whose_request_stalls() {
        let d = data();
        let s = Server::start(move |_, req| {
            if req.header("range") != Some("bytes=0-0") {
                std::thread::sleep(HELD);
            }
            answer(&d, Some("\"a\""), req)
        });
        let dir = temp_dir("stop-request");
        let cancel = Arc::new(AtomicBool::new(false));
        let rx = spawn_run(
            Client::local_timing_out(HELD),
            entry(&s, None),
            dir.clone(),
            cancel.clone(),
            Arc::default(),
        );
        wait_for("the ranged request", || s.requests().len() == 2);
        std::thread::sleep(Duration::from_millis(200));
        let r = stop(&cancel, &rx);
        assert_eq!(r.unwrap_err().to_string(), "the download was stopped");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A download stopped while its answer's body stalls part way ends by the stop, keeping the
    /// bytes it has and the validator they came under.
    #[test]
    fn a_stop_ends_a_download_whose_body_stalls_and_keeps_the_part() {
        let d = data();
        let fd = d.clone();
        let s = Server::start(move |_, req| {
            let r = answer(&fd, Some("\"a\""), req);
            if req.header("range") == Some("bytes=0-0") {
                return r;
            }
            Reply {
                cut: Some(1_000_000),
                hold: Some(HELD),
                ..r
            }
        });
        let dir = temp_dir("stop-body");
        let cancel = Arc::new(AtomicBool::new(false));
        let have = Arc::new(AtomicU64::new(0));
        let rx = spawn_run(
            Client::local_timing_out(HELD),
            entry(&s, None),
            dir.clone(),
            cancel.clone(),
            have.clone(),
        );
        let first = || have.load(Ordering::SeqCst) == 1_000_000;
        wait_for("the first bytes", first);
        std::thread::sleep(Duration::from_millis(200));
        let r = stop(&cancel, &rx);
        assert_eq!(r.unwrap_err().to_string(), "the download was stopped");
        assert_eq!(
            std::fs::read(dir.join(format!("{NAME}.part"))).unwrap(),
            d[..1_000_000]
        );
        assert_eq!(
            std::fs::read_to_string(dir.join(format!(".{NAME}.validator"))).unwrap(),
            "\"a\"\n"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// An outage's length reads plainly at each scale.
    #[test]
    fn an_outages_length_reads_plainly() {
        let said = |s| lasted(Duration::from_secs(s));
        assert_eq!(said(0), "0 s");
        assert_eq!(said(59), "59 s");
        assert_eq!(said(125), "2 min 5 s");
        assert_eq!(said(3600), "1 h 0 min");
        assert_eq!(said(7_380), "2 h 3 min");
    }

    /// A file whose SHA-1 isn't Apple's is removed, and the error says so.
    #[test]
    fn a_download_that_isnt_apples_file_is_removed() {
        let d = data();
        let s = cdn(d, None, false);
        let dir = temp_dir("digest");
        let wrong = "0".repeat(40);
        let (r, _) = run(
            &entry(&s, Some(wrong.clone())),
            &dir,
            &AtomicBool::new(false),
        );
        let e = r.unwrap_err().to_string();
        assert!(
            e.contains(&format!("and it should be {wrong}. It was removed")),
            "{e}"
        );
        assert!(!dir.join(NAME).exists());
        assert!(!dir.join(format!("{NAME}.part")).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A redirect off the allowed hosts is refused before anything is fetched there.
    #[test]
    fn a_redirect_off_apples_hosts_is_refused() {
        let s = Server::start(|_, _| {
            (
                302,
                vec![("Location".into(), format!("https://example.com/{NAME}"))],
                vec![],
            )
        });
        let dir = temp_dir("redirect");
        let (r, _) = run(&entry(&s, None), &dir, &AtomicBool::new(false));
        let e = format!("{:#}", r.unwrap_err());
        assert!(
            e.contains(&format!("https://example.com/{NAME} is not local")),
            "{e}"
        );
        assert_eq!(s.requests().len(), 1);
        assert!(!dir.join(NAME).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A stopped download keeps what it has, and the next continues it.
    #[test]
    fn a_stopped_download_keeps_its_part_for_the_next() {
        let d = data();
        let s = cdn(d.clone(), None, false);
        let dir = temp_dir("cancel");
        let cancel = Arc::new(AtomicBool::new(false));
        let mut events = 0;
        let stop = cancel.clone();
        let r = download_with(
            &Client::local(),
            &entry(&s, Some(sha1_hex(&d))),
            &dir,
            &mut |e| {
                if matches!(e, Event::Progress { .. }) {
                    events += 1;
                    stop.store(true, Ordering::SeqCst);
                }
            },
            &cancel,
            &plenty,
        );
        assert_eq!(r.unwrap_err().to_string(), "the download was stopped");
        assert_eq!(events, 1);
        let kept = std::fs::metadata(dir.join(format!("{NAME}.part")))
            .unwrap()
            .len();
        assert!(kept > 0 && kept < d.len() as u64, "{kept}");
        assert!(!dir.join(NAME).exists());
        let (r, _) = run(
            &entry(&s, Some(sha1_hex(&d))),
            &dir,
            &AtomicBool::new(false),
        );
        assert_eq!(r.unwrap(), dir.join(NAME));
        assert_eq!(std::fs::read(dir.join(NAME)).unwrap(), d);
        assert_eq!(
            s.requests().last().unwrap().header("range").unwrap(),
            format!("bytes={kept}-")
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The space the rest of the file takes is checked against what is free, from the length
    /// the CDN answers.
    #[test]
    fn a_download_checks_the_space_the_rest_of_the_file_takes() {
        let d = data();
        let s = cdn(d.clone(), None, false);
        let dir = temp_dir("space");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(format!("{NAME}.part")), &d[..1_000_000]).unwrap();
        let r = download_with(
            &Client::local(),
            &entry(&s, None),
            &dir,
            &mut |_| {},
            &AtomicBool::new(false),
            &|_| Ok(MARGIN + 1_999_999),
        );
        let e = r.unwrap_err().to_string();
        assert!(
            e.starts_with(&format!("downloading {NAME} needs 70 MB free in")),
            "{e}"
        );
        let r = download_with(
            &Client::local(),
            &entry(&s, None),
            &dir,
            &mut |_| {},
            &AtomicBool::new(false),
            &|_| Ok(MARGIN + 2_000_000),
        );
        assert_eq!(r.unwrap(), dir.join(NAME));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The download's requests carry the pinned headers and the range alone.
    #[test]
    fn a_download_sends_only_the_pinned_headers() {
        let d = data();
        let s = cdn(d.clone(), None, false);
        let dir = temp_dir("headers");
        let (r, _) = run(
            &entry(&s, Some(sha1_hex(&d))),
            &dir,
            &AtomicBool::new(false),
        );
        r.unwrap();
        for q in s.requests() {
            crate::sent_headers::assert_pinned(&q.headers, &["range"]);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// One download of a file at a time.
    #[test]
    fn only_one_download_of_a_file_runs_at_a_time() {
        let s = cdn(data(), None, false);
        let dir = temp_dir("lock");
        std::fs::create_dir_all(&dir).unwrap();
        let held = lock(&dir, NAME).unwrap();
        let (r, _) = run(&entry(&s, None), &dir, &AtomicBool::new(false));
        assert_eq!(
            r.unwrap_err().to_string(),
            format!("another download of {NAME} is running")
        );
        assert!(s.requests().is_empty());
        drop(held);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A lock its download let go of is held on by a child forked meanwhile, until the child
    /// execs (flock's lock is the open file's, which the fork shares): the next download waits
    /// for it rather than say another runs. A clone of the lock's descriptor, let go while the
    /// next one waits, stands in for the child.
    #[test]
    fn a_lock_a_forked_child_holds_on_is_waited_out() {
        let dir = temp_dir("lock-held");
        std::fs::create_dir_all(&dir).unwrap();
        let held = lock(&dir, NAME).unwrap();
        let mut child = Some(held.try_clone().unwrap());
        drop(held);
        let next = File::open(lock_path(&dir, NAME)).unwrap();
        let taken = try_lock_pausing(&next, &mut || drop(child.take()));
        assert!(matches!(taken, Ok(true)), "{taken:?}");
        assert!(child.is_none(), "the child held it on");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A release Apple no longer signs is refused before its IPSW is asked for: only its
    /// BuildManifest is read, by ranges, and nothing is written. One here already is taken with
    /// nothing asked.
    #[test]
    fn a_release_apple_no_longer_signs_isnt_downloaded() {
        let zip = crate::ipsw::tests::zip_with(&[(
            "BuildManifest.plist",
            &crate::tss::tests::manifest(),
            true,
        )]);
        let ipsw = std::fs::read(&zip.0).unwrap();
        let s = Server::start(move |_, req| answer(&ipsw, None, req));
        let tss = Server::start(|_, _| {
            let no = "STATUS=94&MESSAGE=This device isn't eligible for the requested build.";
            (200, vec![], no.as_bytes().to_vec())
        });
        let client = Arc::new(TssClient::with_url(tss.url("/")).retries(1, Duration::ZERO));
        let dir = temp_dir("not-signed");
        let e = entry(&s, None);
        let get = || {
            let cancel = AtomicBool::new(false);
            download_signed(
                &Client::local(),
                &client,
                &e,
                &[],
                &dir,
                &mut |_| {},
                &cancel,
            )
        };
        let err = get().unwrap_err().to_string();
        assert!(err.starts_with("Apple no longer lets macOS 31.0"), "{err}");
        assert!(!dir.exists());
        for r in s.requests() {
            let range = r.header("range").unwrap();
            assert!(
                !range.ends_with('-'),
                "the whole file was asked for: {range}"
            );
        }
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(NAME), b"x").unwrap();
        let (asked, read) = (tss.requests().len(), s.requests().len());
        assert_eq!(get().unwrap(), dir.join(NAME));
        assert_eq!((tss.requests().len(), s.requests().len()), (asked, read));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A file of another length than the table's is not the one known, and none of it is
    /// fetched.
    #[test]
    fn a_file_of_another_length_than_the_tables_isnt_downloaded() {
        let s = cdn(data(), None, false);
        let mut e = entry(&s, None);
        let dir = temp_dir("size");
        e.size = Some(2_999_999);
        let (r, _) = run(&e, &dir, &AtomicBool::new(false));
        assert_eq!(
            r.unwrap_err().to_string(),
            "Apple's CDN has another file for macOS 31.0 (30A100) than the one known (3000000 \
             bytes, not 2999999): it was not downloaded"
        );
        assert_eq!(s.requests().len(), 1);
        assert!(!dir.join(format!("{NAME}.part")).exists());
        e.size = Some(3_000_000);
        let (r, _) = run(&e, &dir, &AtomicBool::new(false));
        assert_eq!(r.unwrap(), dir.join(NAME));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// What a download still takes: the CDN's length, less what is here.
    #[test]
    fn what_a_download_still_takes() {
        let d = data();
        let s = cdn(d.clone(), None, false);
        let dir = temp_dir("remaining");
        let e = entry(&s, None);
        let c = Client::local();
        assert_eq!(remaining(&c, &e, &dir).unwrap(), (3_000_000, 0));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(format!("{NAME}.part")), &d[..1000]).unwrap();
        assert_eq!(remaining(&c, &e, &dir).unwrap(), (3_000_000, 1000));
        assert_eq!(s.requests()[0].header("range"), Some("bytes=0-0"));
        std::fs::write(dir.join(NAME), &d).unwrap();
        assert_eq!(remaining(&c, &e, &dir).unwrap(), (3_000_000, 3_000_000));
        assert_eq!(s.requests().len(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn only_apples_file_names_are_written() {
        let s = cdn(data(), None, false);
        let mut e = entry(&s, None);
        e.url = s.url("/x/../../etc/passwd");
        let dir = temp_dir("name");
        let (r, _) = run(&e, &dir, &AtomicBool::new(false));
        assert!(r.unwrap_err().to_string().contains("not UniversalMac_"));
        assert!(s.requests().is_empty());
    }
}
