//! Transfer bytes on pipes outside both dispatch threads. An active offer may
//! have all five MIME types requested at once, but only two reads may assemble
//! complete items concurrently. Bound both idle time and total time.

use std::ffi::CStr;
use std::fs::File;
use std::io::{self, PipeReader, Read as _, Write as _};
use std::os::fd::{AsRawFd, OwnedFd};
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::super::{MonoTime, Read, add, deadline, ready};
use super::{Argument, Item, PRIVATE, State, TYPES, generation, offers};
use crate::clipboard::{Format, LIMIT};

struct Slot(&'static AtomicUsize);

impl Drop for Slot {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

fn reserve(counter: &'static AtomicUsize, max: usize) -> Option<Slot> {
    let slot = Slot(counter);
    (counter.fetch_add(1, Ordering::AcqRel) < max).then_some(slot)
}

pub(super) fn send(item: Arc<Item>, ty: &'static CStr, fd: OwnedFd) {
    static SENDS: AtomicUsize = AtomicUsize::new(0);
    let Some(slot) = reserve(&SENDS, 8) else {
        return;
    };
    // No graphics driver here: only the recipient's pipe and an immutable item.
    #[expect(clippy::disallowed_types, reason = "pipe writes call no GPU driver")]
    let _ = std::thread::Builder::new()
        .name("reims-vgpu.clipboard-send".into())
        .spawn(move || {
            let _slot = slot;
            let Some((_, mut bytes)) = offers(&item).find(|(name, _)| *name == ty) else {
                return;
            };
            let mut file = File::from(fd);
            let fd = file.as_raw_fd();
            // SAFETY: only this short-lived thread blocks SIGPIPE. The recipient
            // can close the pipe at any point. The FD stays open through the write.
            unsafe {
                let mut set = std::mem::zeroed();
                libc::sigemptyset(&raw mut set);
                libc::sigaddset(&raw mut set, libc::SIGPIPE);
                let flags = libc::fcntl(fd, libc::F_GETFL);
                if libc::pthread_sigmask(libc::SIG_BLOCK, &raw const set, ptr::null_mut()) != 0
                    || flags < 0
                    || libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) < 0
                {
                    return;
                }
            }
            let limit = super::super::limit();
            let mut until = deadline();
            while !bytes.is_empty() && ready(fd, libc::POLLOUT, until) {
                match file.write(bytes) {
                    Ok(0) => break,
                    Ok(n) => {
                        bytes = &bytes[n..];
                        until = deadline().min(limit);
                    }
                    Err(e)
                        if matches!(
                            e.kind(),
                            io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
                        ) => {}
                    Err(_) => break,
                }
            }
        });
}

fn preferred(types: &[&CStr]) -> Vec<(Format, &'static CStr)> {
    let mut selected = Vec::new();
    if !types.contains(&PRIVATE) {
        for &(format, ty) in TYPES {
            if types.contains(&ty) && !selected.iter().any(|(f, _)| *f == format) {
                selected.push((format, ty));
            }
        }
    }
    selected
}

fn request(state: &State) -> Option<Vec<(Format, PipeReader)>> {
    let mut requests = Vec::new();
    for (format, ty) in preferred(&state.types) {
        let (read, write) = io::pipe().ok()?;
        let mut args = [
            Argument { s: ty.as_ptr() },
            Argument {
                h: write.as_raw_fd(),
            },
        ];
        // SAFETY: receive(string, fd) on this generation's offer. libwayland
        // takes a duplicate before the local write end closes.
        unsafe { (state.client.marshal)(state.offer, 0, ptr::null(), 1, 0, args.as_mut_ptr()) };
        requests.push((format, read));
    }
    (!requests.is_empty()).then_some(requests)
}

fn assemble(
    requests: Vec<(Format, PipeReader)>,
    current: impl Fn() -> bool,
    mut until: MonoTime,
    mut room: usize,
) -> Option<Item> {
    // A producer can fill the last pipe before it touches the first. Drain
    // every ready descriptor, retaining bytes in format priority order.
    let limit = super::super::limit();
    let mut fds = Vec::new();
    let mut streams = Vec::new();
    let mut parts = Vec::new();
    for (format, pipe) in requests {
        fds.push(libc::pollfd {
            fd: pipe.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        });
        streams.push(Some(pipe));
        parts.push((format, Some(Vec::new())));
    }
    let mut held = 0;
    let mut buf = [0u8; 32 * 1024];
    while streams.iter().any(Option::is_some) {
        let left = until.saturating_duration_since(super::super::now());
        if left.is_zero() || !current() {
            return None;
        }
        // SAFETY: one descriptor per reader owned here. Negative FDs are ignored.
        let n = unsafe {
            libc::poll(
                fds.as_mut_ptr(),
                fds.len() as _,
                left.as_millis() as i32 + 1,
            )
        };
        if n < 0 && io::Error::last_os_error().kind() == io::ErrorKind::Interrupted {
            continue;
        }
        if n <= 0 {
            return None;
        }
        for i in 0..fds.len() {
            if fds[i].fd < 0 || fds[i].revents == 0 {
                continue;
            }
            if fds[i].revents & (libc::POLLERR | libc::POLLNVAL) != 0 {
                return None;
            }
            // A single reader owns each pipe, so no competing reader can
            // take its data between poll and read.
            let count = match streams[i].as_mut()?.read(&mut buf) {
                Ok(n) => n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => return None,
            };
            until = deadline().min(limit);
            if count == 0 {
                streams[i] = None;
                fds[i].fd = -1;
                continue;
            }
            // Drop lower-priority representations first and close their
            // pipes immediately. Never accumulate five times the item cap.
            if held + count > room {
                let earlier: usize = parts[..i]
                    .iter()
                    .filter_map(|p| p.1.as_ref())
                    .map(Vec::len)
                    .sum();
                let last = if earlier + parts[i].1.as_ref()?.len() + count > room {
                    i
                } else {
                    parts.len() - 1
                };
                for j in (i..=last).rev() {
                    if let Some(data) = parts[j].1.take() {
                        held -= data.len();
                        streams[j] = None;
                        fds[j].fd = -1;
                        log::debug!("clipboard representation exceeds the aggregate limit");
                    }
                    if held + count <= room {
                        break;
                    }
                }
            }
            if let Some(bytes) = &mut parts[i].1 {
                bytes.extend_from_slice(&buf[..count]);
                held += count;
            }
        }
    }
    if !current() || super::super::now() >= until {
        return None;
    }
    let mut item = Item::default();
    for (format, bytes) in parts {
        if let Some(bytes) = bytes
            && bytes.len() <= room
        {
            add(&mut item, &mut room, format, bytes);
        }
    }
    (!item.parts().is_empty()).then_some(item)
}

// Builder::spawn drops the closure on failure. Return its admission slot and
// tell the worker to retry without waiting for the transfer timeout.
struct Pending(Option<Read>);

impl Pending {
    fn finish(mut self, item: Option<Item>) {
        if let Some(done) = self.0.take() {
            done(Ok(item));
        }
    }
}

impl Drop for Pending {
    fn drop(&mut self) {
        if let Some(done) = self.0.take() {
            done(Err(crate::clipboard::Busy));
        }
    }
}

pub(super) fn receive(state: &State, expected: u64, done: Read) {
    static READS: AtomicUsize = AtomicUsize::new(0);
    if !state.selection.known {
        return done(Err(crate::clipboard::Busy));
    }
    if state.offer.is_null() {
        return done(Ok(Some(Item::default())));
    }
    let Some(slot) = reserve(&READS, 2) else {
        return done(Err(crate::clipboard::Busy));
    };
    let Some(requests) = request(state) else {
        return done(Ok(None));
    };
    let done = Pending(Some(done));
    // A reader only copies a selection from file descriptors. No GPU work.
    #[expect(clippy::disallowed_types, reason = "pipe reads call no GPU driver")]
    let _ = std::thread::Builder::new()
        .name("reims-vgpu.clipboard-read".into())
        .spawn(move || {
            let _slot = slot;
            done.finish(assemble(
                requests,
                || generation() == expected,
                deadline(),
                LIMIT,
            ));
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pipe(bytes: &[u8]) -> PipeReader {
        let (read, mut write) = io::pipe().unwrap();
        write.write_all(bytes).unwrap();
        read
    }

    #[test]
    fn reject_private_and_unsupported_offers_before_requesting_bytes() {
        assert!(preferred(&[c"text/plain", PRIVATE]).is_empty());
        assert!(preferred(&[c"application/custom"]).is_empty());
        let types = preferred(&[c"image/png", c"text/plain", c"UTF8_STRING"]);
        assert_eq!(types.len(), 2);
        assert_eq!(types[0].1, c"UTF8_STRING");
        assert_eq!(types[1].1, c"image/png");
    }

    #[test]
    fn serve_an_item_larger_than_the_pipe_after_its_owner_is_gone() {
        let mut item = Item::default();
        assert!(item.add(Format::Text, vec![b'x'; 1 << 20]));
        let (read, write) = io::pipe().unwrap();
        send(Arc::new(item), c"text/plain", write.into());
        let got = assemble(vec![(Format::Text, read)], || true, deadline(), LIMIT).unwrap();
        assert_eq!(got.parts()[0].1.len(), 1 << 20);
    }

    #[test]
    fn drain_a_later_large_offer_before_the_producer_starts_text() {
        let (text, mut first) = io::pipe().unwrap();
        let (png, mut second) = io::pipe().unwrap();
        #[expect(
            clippy::disallowed_methods,
            reason = "test-only producer writing to two pipes"
        )]
        let writer = std::thread::spawn(move || {
            second.write_all(&vec![1; 1 << 20]).unwrap();
            first.write_all(b"first").unwrap();
        });
        let item = assemble(
            vec![(Format::Text, text), (Format::Png, png)],
            || true,
            deadline(),
            LIMIT,
        )
        .unwrap();
        writer.join().unwrap();
        assert_eq!(item.parts()[0].1, b"first");
        assert_eq!(item.parts()[1].1.len(), 1 << 20);
    }

    #[test]
    fn preserve_text_when_the_image_does_not_fit() {
        let parts = vec![(Format::Text, pipe(b"a\nb")), (Format::Png, pipe(b"01234"))];
        let item = assemble(parts, || true, deadline(), 7).unwrap();
        assert_eq!(item.parts().len(), 1);
        assert_eq!(item.parts()[0].1, b"a\nb");
    }

    #[test]
    fn cancel_stale_and_stalled_reads_without_publishing_a_prefix() {
        let (stalled, _write) = io::pipe().unwrap();
        let parts = vec![(Format::Text, pipe(b"a")), (Format::Html, stalled)];
        let until = super::super::super::now().saturating_add(std::time::Duration::from_millis(10));
        assert!(assemble(parts, || true, until, LIMIT).is_none());
        let parts = vec![(Format::Text, pipe(b"a"))];
        let unchanged = std::cell::Cell::new(true);
        assert!(assemble(parts, || unchanged.replace(false), deadline(), LIMIT).is_none());
    }
}
