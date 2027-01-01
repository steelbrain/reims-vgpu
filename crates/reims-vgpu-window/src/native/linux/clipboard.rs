//! Native X11 and Wayland clipboard connections. The SDL thread selects the backend
//! and posts jobs. Ownership survives keyboard focus changes. Selection I/O and
//! external offers never block event dispatch on SDL's connection.

mod wayland;
mod x11;

use std::ffi::CStr;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, mpsc};
use std::time::Duration;

use reims_vgpu_vulkan::core::platform::os::{Clock as _, MonoTime};
use reims_vgpu_vulkan::os::OsClock;
use sdl3_sys::everything::SDL_GetCurrentVideoDriver;

use crate::clipboard::{Format, Item};

static GENERATION: AtomicU64 = AtomicU64::new(1);

pub(crate) fn generation() -> u64 {
    GENERATION.load(Ordering::Acquire)
}

fn advance() -> u64 {
    GENERATION.fetch_add(1, Ordering::AcqRel).wrapping_add(1)
}

fn driver() -> Option<&'static CStr> {
    // SAFETY: SDL's video driver runs on this thread for the process's lifetime.
    let driver = unsafe { SDL_GetCurrentVideoDriver() };
    // SAFETY: SDL owns the driver's static C string.
    (!driver.is_null()).then(|| unsafe { CStr::from_ptr(driver) })
}

const PRIVATE: &CStr = c"x-kde-passwordManagerHint";
const TYPES: &[(Format, &CStr)] = &[
    (Format::Text, c"text/plain;charset=utf-8"),
    (Format::Text, c"text/plain;charset=UTF-8"),
    (Format::Text, c"UTF8_STRING"),
    (Format::Text, c"text/plain"),
    (Format::Url, c"text/uri-list"),
    (Format::Html, c"text/html"),
    (Format::Html, c"text/html;charset=utf-8"),
    (Format::Rtf, c"text/rtf"),
    (Format::Rtf, c"application/rtf"),
    (Format::Png, c"image/png"),
];

fn offers(item: &Item) -> impl Iterator<Item = (&'static CStr, &[u8])> {
    TYPES.iter().filter_map(|&(format, name)| {
        item.parts()
            .iter()
            .find(|(f, _)| *f == format)
            .map(|(_, bytes)| (name, bytes.as_slice()))
    })
}

/// text/uri-list permits comments and CRLF. The wire carries one URL.
fn add(item: &mut Item, room: &mut usize, format: Format, mut bytes: Vec<u8>) {
    if format == Format::Url {
        let Ok(list) = std::str::from_utf8(&bytes) else {
            return;
        };
        let Some(url) = list
            .lines()
            .find(|line| !line.is_empty() && !line.starts_with('#'))
        else {
            return;
        };
        bytes = url.as_bytes().to_vec();
        if !item.parts().iter().any(|(f, _)| *f == Format::Text)
            && item.add(Format::Text, bytes.clone())
        {
            *room -= bytes.len();
        }
    }
    let len = bytes.len();
    if len <= *room && item.add(format, bytes) {
        *room -= len;
    }
}

fn now() -> MonoTime {
    OsClock::new().now_mono()
}

fn deadline() -> MonoTime {
    now().saturating_add(Duration::from_secs(4))
}

// A slow, progressing conversion gets more than the idle timeout, but a
// trickle of bytes cannot keep an offer or a reader slot forever.
fn limit() -> MonoTime {
    now().saturating_add(Duration::from_secs(30))
}

/// Wait for a pipe or X connection, bounded over the entire item.
fn ready(fd: RawFd, events: i16, until: MonoTime) -> bool {
    let mut entry = libc::pollfd {
        fd,
        events,
        revents: 0,
    };
    loop {
        let left = until.saturating_duration_since(now());
        if left.is_zero() {
            return false;
        }
        // SAFETY: one descriptor, held open by the caller.
        let n = unsafe { libc::poll(&raw mut entry, 1, left.as_millis() as i32 + 1) };
        if n >= 0 || std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted {
            return n == 1 && entry.revents & (events | libc::POLLHUP) != 0;
        }
    }
}

type Read = Box<dyn FnOnce(crate::clipboard::ReadResult) + Send>;
type Allowed = Box<dyn FnOnce() -> bool + Send>;
type Published = Box<dyn FnOnce(Option<u64>) + Send>;

enum Job {
    Read(u64, Read),
    Write(u64, Arc<Item>, Allowed, Published),
}

impl Job {
    fn refuse(self) {
        match self {
            Self::Read(_, done) => done(Err(crate::clipboard::Busy)),
            Self::Write(_, _, _, done) => done(None),
        }
    }
}

struct Sender {
    tx: Option<mpsc::SyncSender<Job>>,
    wake: Arc<OwnedFd>,
}

impl Drop for Sender {
    fn drop(&mut self) {
        // The UI thread owns the sender. Wake a sleeping dispatch after
        // disconnecting it, even if no other compositor event ever arrives.
        self.tx.take();
        self.signal();
    }
}

impl Sender {
    fn signal(&self) {
        // SAFETY: the live event counter. A full counter is already readable.
        while unsafe { libc::eventfd_write(self.wake.as_raw_fd(), 1) } != 0
            && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted
        {}
    }

    fn start() -> Option<Self> {
        let serve = match driver()? {
            d if d == c"wayland" => wayland::serve,
            d if d == c"x11" => x11::serve,
            _ => return None,
        };
        // SAFETY: a new non-blocking event counter, closed on last release.
        let fd = unsafe { libc::eventfd(0, libc::EFD_NONBLOCK | libc::EFD_CLOEXEC) };
        if fd < 0 {
            return None;
        }
        // SAFETY: sole ownership of the new descriptor.
        let wake = Arc::new(unsafe { OwnedFd::from_raw_fd(fd) });
        let wait = wake.clone();
        let (tx, rx) = mpsc::sync_channel(4);
        // No graphics driver on this thread. It serves the system selection for
        // the lifetime of the UI, even after its source window loses focus.
        #[expect(clippy::disallowed_types, reason = "selection I/O calls no GPU driver")]
        std::thread::Builder::new()
            .name("reims-vgpu.selection".into())
            .spawn(move || {
                if serve(&wait, &rx).is_none() {
                    log::debug!("clipboard selection service is unavailable");
                    for job in rx {
                        job.refuse();
                    }
                }
            })
            .ok()?;
        Some(Self { tx: Some(tx), wake })
    }
}

fn submit(job: Job) {
    thread_local! {
        static SERVICE: Option<Sender> = Sender::start();
    }
    SERVICE.with(|service| {
        let Some(sender) = service else {
            return job.refuse();
        };
        let Some(tx) = &sender.tx else {
            return job.refuse();
        };
        match tx.try_send(job) {
            Ok(()) => sender.signal(),
            Err(mpsc::TrySendError::Full(job) | mpsc::TrySendError::Disconnected(job)) => {
                job.refuse()
            }
        }
    });
}

pub(crate) fn read(
    expected: u64,
    done: impl FnOnce(crate::clipboard::ReadResult) + Send + 'static,
) {
    if generation() == expected {
        submit(Job::Read(expected, Box::new(done)));
    } else {
        done(Ok(None));
    }
}

pub(crate) fn publish(
    expected: u64,
    item: Arc<Item>,
    allowed: impl FnOnce() -> bool + Send + 'static,
    done: impl FnOnce(Option<u64>) + Send + 'static,
) {
    submit(Job::Write(
        expected,
        item,
        Box::new(allowed),
        Box::new(done),
    ));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uri_list_supplies_text_but_never_replaces_an_existing_label() {
        for label in [None, Some(b"link".as_slice())] {
            let mut item = Item::default();
            let mut room = 64;
            if let Some(text) = label {
                add(&mut item, &mut room, Format::Text, text.to_vec());
            }
            let url = b"https://example.org/";
            let list = b"# note\r\nhttps://example.org/\r\nhttps://example.net/\r\n";
            add(&mut item, &mut room, Format::Url, list.to_vec());
            assert_eq!(item.parts()[0].1, label.unwrap_or(url));
            assert_eq!(item.parts()[1].1, url);
            assert_eq!(room, 64 - url.len() - label.unwrap_or(url).len());
        }
    }
}
