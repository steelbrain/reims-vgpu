//! The system clipboard and keyboard focus. All displays of a VM share a listener.
//! No data is read until the guest client is connected and the host requests it.

use std::cell::RefCell;
use std::sync::{Arc, Weak};

#[cfg(target_os = "linux")]
use crate::native::linux::clipboard as linux;
#[cfg(target_os = "linux")]
use linux as os;
#[cfg(windows)]
mod windows;
#[cfg(windows)]
use windows as os;
#[cfg(target_os = "macos")]
mod macos;
#[cfg(target_os = "macos")]
use macos as os;

/// Aggregate size of all representations, excluding framing.
pub const LIMIT: usize = 64 * 1024 * 1024;

/// Temporary resource contention. A private or unsupported offer is instead Ok(None).
#[derive(Debug)]
pub struct Busy;

/// A completed read, an intentional skip, or a retryable failure.
pub type ReadResult = Result<Option<Item>, Busy>;

/// In priority order. No Debug implementation for clipboard bytes.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Format {
    /// UTF-8 text.
    Text = 1,
    /// UTF-8 URI.
    Url,
    /// UTF-8 HTML.
    Html,
    /// Rich text.
    Rtf,
    /// PNG image.
    Png,
}

/// Formats in wire order.
pub const FORMATS: [Format; 5] = [
    Format::Text,
    Format::Url,
    Format::Html,
    Format::Rtf,
    Format::Png,
];

/// A complete item. An empty collection means an explicit clear. Unsupported or
/// private contents are represented by the absence of an item.
#[derive(Default)]
pub struct Item {
    parts: Vec<(Format, Vec<u8>)>,
    size: usize,
}

impl Item {
    /// Adds a representation in priority order.
    pub fn add(&mut self, format: Format, bytes: Vec<u8>) -> bool {
        if bytes.len() > LIMIT - self.size {
            log::debug!("clipboard representation exceeds the aggregate limit");
            return false;
        }
        if self.parts.iter().any(|(f, _)| *f == format)
            || matches!(format, Format::Text | Format::Url | Format::Html)
                && std::str::from_utf8(&bytes).is_err()
        {
            return false;
        }
        self.size += bytes.len();
        self.parts.push((format, bytes));
        true
    }

    /// All representations belonging to this one copy.
    pub fn parts(&self) -> &[(Format, Vec<u8>)] {
        &self.parts
    }
}

/// Notifications carry generations only. A listener must never wait for guest I/O.
pub trait Listener: Send + Sync {
    /// Keyboard focus after all displays have processed their events.
    fn focus(&self, focused: bool, generation: u64);
    /// Another application changed the system clipboard.
    fn changed(&self, generation: u64);
}

#[derive(Default)]
struct Focus {
    next: Option<(u64, Weak<dyn Listener>)>,
    current: Option<Weak<dyn Listener>>,
    dirty: bool,
}

thread_local! {
    static FOCUS: RefCell<Focus> = RefCell::default();
}

pub(crate) fn focus(id: u64, callbacks: Option<crate::WindowCallbacks>, gained: bool) {
    FOCUS.with_borrow_mut(|state| {
        if gained {
            state.next = callbacks
                .and_then(|c| c.clipboard)
                .map(|c| (id, Arc::downgrade(&c)));
        } else if state.next.as_ref().is_some_and(|(window, _)| *window == id) {
            state.next = None;
        }
        state.dirty = true;
    });
}

pub(crate) fn settle() {
    settle_with(|| {
        #[cfg(windows)]
        windows::listen_on_ui();
        os::generation()
    });
}

fn settle_with(generation: impl FnOnce() -> u64) {
    let Some((before, after)) = FOCUS.with_borrow_mut(|state| {
        if !std::mem::take(&mut state.dirty) {
            return None;
        }
        let next = state.next.as_ref().map(|(_, listener)| listener.clone());
        if matches!((&state.current, &next), (Some(a), Some(b)) if a.ptr_eq(b)) {
            return None;
        }
        let before = state.current.take().and_then(|w| w.upgrade());
        state.current = next;
        Some((before, state.current.as_ref().and_then(Weak::upgrade)))
    }) else {
        return;
    };
    let generation = generation();
    if let Some(old) = before {
        old.focus(false, generation);
    }
    if let Some(new) = after {
        new.focus(true, generation);
    }
}

pub(crate) fn changed() {
    if let Some(listener) = FOCUS.with_borrow(|s| s.current.as_ref().and_then(Weak::upgrade)) {
        listener.changed(os::generation());
    }
}

/// Ask the UI for the current generation on re-enable or polling.
pub fn observe(done: impl FnOnce(u64) + Send + 'static) {
    crate::native::post_clipboard(move || done(os::generation()));
}

#[cfg(target_os = "macos")]
fn access(job: impl FnOnce() + Send + 'static) {
    // Serialize the general pasteboard with AppKit's own accesses.
    crate::native::post_clipboard(move || objc2::rc::autoreleasepool(|_| job()));
}

#[cfg(windows)]
use background as access;

#[cfg(any(windows, target_os = "macos"))]
fn background(job: impl FnOnce() + Send + 'static) {
    // Delayed rendering and image conversion must not block the ring consumer.
    use std::sync::{OnceLock, mpsc};
    type Job = Box<dyn FnOnce() + Send>;
    static IO: OnceLock<Option<mpsc::SyncSender<Job>>> = OnceLock::new();
    let io = IO.get_or_init(|| {
        let (tx, rx) = mpsc::sync_channel::<Job>(4);
        #[expect(
            clippy::disallowed_types,
            reason = "clipboard conversion does not use a GPU"
        )]
        std::thread::Builder::new()
            .name("reims-vgpu.clipboard-io".into())
            .spawn(move || {
                for run in rx {
                    run();
                }
            })
            .ok()?;
        Some(tx)
    });
    if let Some(tx) = io {
        if let Err(error) = tx.try_send(Box::new(job)) {
            match error {
                mpsc::TrySendError::Full(run) | mpsc::TrySendError::Disconnected(run) => run(),
            }
        }
    } else {
        job();
    }
}

/// Read only if this is still the generation the worker requested.
pub fn read(expected: u64, done: impl FnOnce(ReadResult) + Send + 'static) {
    #[cfg(target_os = "linux")]
    crate::native::post_clipboard(move || linux::read(expected, done));
    #[cfg(target_os = "macos")]
    access(move || macos::read(expected, done));
    #[cfg(windows)]
    access(move || {
        if os::generation() != expected {
            return done(Ok(None));
        }
        let item = os::read();
        done(item.map(|item| item.filter(|_| os::generation() == expected)));
    });
}

/// Check policy and native generation at the point of publication.
pub fn publish(
    expected: u64,
    item: Arc<Item>,
    allowed: impl FnOnce() -> bool + Send + 'static,
    done: impl FnOnce(Option<u64>) + Send + 'static,
) {
    let published = move |generation: Option<u64>| {
        done(generation);
        // The native listener may suppress our own writes. The current window
        // may now belong to a second VM that needs the first VM's final copy.
        if generation.is_some() {
            crate::native::post_clipboard(changed);
        }
    };
    #[cfg(target_os = "linux")]
    crate::native::post_clipboard(move || linux::publish(expected, item, allowed, published));
    #[cfg(not(target_os = "linux"))]
    access(move || published(os::write(expected, &item, allowed)));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    #[derive(Default)]
    struct Vm(AtomicU64);

    impl Listener for Vm {
        fn focus(&self, focused: bool, generation: u64) {
            self.0
                .store(generation * 2 + u64::from(focused), Ordering::Relaxed);
        }

        fn changed(&self, _: u64) {}
    }

    #[test]
    fn displays_share_focus_and_a_switch_samples_once() {
        let first = Arc::new(Vm::default());
        let second = Arc::new(Vm::default());
        let gain = |id, vm: &Arc<Vm>| {
            focus(
                id,
                Some(crate::WindowCallbacks {
                    clipboard: Some(vm.clone()),
                    ..Default::default()
                }),
                true,
            )
        };
        gain(1, &first);
        settle_with(|| 1);
        assert_eq!(first.0.load(Ordering::Relaxed), 3);
        gain(2, &first);
        focus(1, None, false);
        settle_with(|| 2);
        assert_eq!(first.0.load(Ordering::Relaxed), 3);
        focus(2, None, false);
        gain(3, &second);
        settle_with(|| 3);
        assert_eq!(first.0.load(Ordering::Relaxed), 6);
        assert_eq!(second.0.load(Ordering::Relaxed), 7);
        focus(3, None, false);
        settle_with(|| 4);
    }

    #[test]
    fn oversized_or_invalid_parts_leave_prior_formats_intact() {
        let mut item = Item::default();
        assert!(item.add(Format::Text, b"text".to_vec()));
        assert!(!item.add(Format::Text, b"duplicate".to_vec()));
        assert!(!item.add(Format::Html, vec![0xff]));
        assert!(!item.add(Format::Png, vec![0; LIMIT]));
        assert_eq!(item.parts().len(), 1);
        assert_eq!(item.parts()[0].1, b"text");
    }
}
