//! The host's GATT stand-in: a listening ATT channel, as BlueZ keeps one, which the kernel gives
//! a channel of on every new LE link, holding the link while that channel is open. Its thread
//! takes each channel and reads what the peer sends on it (the keyboard's reports), until the
//! link ends.

use std::fs::File;
use std::io::Read;
use std::os::fd::{AsRawFd, OwnedFd};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use super::sys;

/// The listening channel's thread, running.
#[derive(Debug)]
pub struct Holder {
    taken: Arc<AtomicU32>,
}

impl Holder {
    /// The channels it took so far: one for each LE link the kernel made since it began.
    pub fn taken(&self) -> u32 {
        self.taken.load(Ordering::Acquire)
    }
}

/// Starts listening.
pub fn hold() -> std::io::Result<Holder> {
    let listener = sys::att_listen()?;
    let taken = Arc::new(AtomicU32::new(0));
    let counted = Arc::clone(&taken);
    #[expect(clippy::disallowed_types, reason = "the harness calls no driver")]
    std::thread::Builder::new()
        .name("t2-att".into())
        .spawn(move || run(&listener, &counted))?;
    Ok(Holder { taken })
}

/// The thread: takes each channel and reads each until it ends.
fn run(listener: &OwnedFd, taken: &AtomicU32) {
    let mut open: Vec<File> = Vec::new();
    let mut buf = [0u8; 1024];
    loop {
        let fds: Vec<_> = std::iter::once(listener.as_raw_fd())
            .chain(open.iter().map(AsRawFd::as_raw_fd))
            .collect();
        let Ok(ready) = sys::ready(&fds, 1000) else {
            return;
        };
        let mut ready = ready.into_iter();
        let new = ready.next().unwrap_or(false);
        let mut kept = Vec::with_capacity(open.len());
        for (mut channel, r) in open.drain(..).zip(ready) {
            if !r || matches!(channel.read(&mut buf), Ok(n) if n > 0) {
                kept.push(channel);
            }
        }
        open = kept;
        if new && let Ok(fd) = sys::accept(listener.as_raw_fd()) {
            open.push(File::from(fd));
            taken.fetch_add(1, Ordering::AcqRel);
        }
    }
}
