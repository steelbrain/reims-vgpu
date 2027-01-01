//! Own CLIPBOARD on a private connection. SDL queues XSetSelectionOwner until
//! its next flush and cannot serve INCR. A copy followed immediately by a paste
//! in another window must work even when SDL has gone to sleep.

use std::ffi::{c_int, c_ulong, c_void};
use std::os::fd::{AsRawFd, OwnedFd};
use std::sync::{Arc, mpsc};

use super::super::super::xlib::{quietly, symbol};
use super::super::{Allowed, Item, Job, MonoTime, advance, deadline, generation, now, offers};
use super::{PROPERTY_NOTIFY, Property, Reader, SELECTION_NOTIFY, Selection, XEvent};

const REQUEST: c_int = 30;
const PROPERTY_CHANGE: libc::c_long = 1 << 22;
// Less than the core X protocol's minimum maximum request size, including
// the property header. No dependency on the BIG-REQUESTS extension.
const CHUNK: usize = 16_000;

#[repr(C)]
struct Request {
    kind: c_int,
    serial: c_ulong,
    sent: c_int,
    display: *mut c_void,
    owner: c_ulong,
    requestor: c_ulong,
    selection: c_ulong,
    target: c_ulong,
    property: c_ulong,
    time: c_ulong,
}

#[repr(C)]
struct Change {
    kind: c_int,
    serial: c_ulong,
    sent: c_int,
    display: *mut c_void,
    window: c_ulong,
    subtype: c_int,
    owner: c_ulong,
    selection: c_ulong,
    timestamp: c_ulong,
    selection_timestamp: c_ulong,
}

// No additional copy of the item per recipient. A slow or vanished reader
// holds a slot only until the deadline or the next selection.
struct Transfer {
    window: c_ulong,
    property: c_ulong,
    target: c_ulong,
    offset: usize,
    until: MonoTime,
    limit: MonoTime,
}

struct Owner {
    connection: Reader,
    changed: c_int,
    targets: c_ulong,
    timestamp: c_ulong,
    acquired: c_ulong,
    types: Vec<c_ulong>,
    item: Option<Arc<Item>>,
    transfers: Vec<Transfer>,
    cleared: bool,
    clearing: bool,
}

impl Owner {
    fn open() -> Option<Self> {
        let c = Reader::open(generation())?;
        let (mut changed, mut error) = (0, 0);
        // SAFETY: signatures from Xfixes.h. Xlib retains the extension hooks
        // for the connection's lifetime, so keep this library loaded like Xlib.
        unsafe {
            let lib = libc::dlopen(
                c"libXfixes.so.3".as_ptr(),
                libc::RTLD_NOW | libc::RTLD_LOCAL,
            );
            let query = std::mem::transmute::<
                *mut c_void,
                unsafe extern "C" fn(*mut c_void, *mut c_int, *mut c_int) -> c_int,
            >(symbol(lib, c"XFixesQueryExtension")?);
            let select = std::mem::transmute::<
                *mut c_void,
                unsafe extern "C" fn(*mut c_void, c_ulong, c_ulong, c_ulong),
            >(symbol(lib, c"XFixesSelectSelectionInput")?);
            if query(c.display, &raw mut changed, &raw mut error) == 0 {
                return None;
            }
            // Owner changed, window destroyed, or client disconnected.
            select(c.display, c.window, c.clipboard, 1 | 2 | 4);
        }
        Some(Self {
            changed,
            targets: c.atom(c"TARGETS"),
            timestamp: c.atom(c"TIMESTAMP"),
            acquired: 0,
            connection: c,
            types: Vec::new(),
            item: None,
            transfers: Vec::new(),
            cleared: false,
            clearing: false,
        })
    }

    fn listen(&self, window: c_ulong, mask: libc::c_long) {
        let c = &self.connection;
        // SAFETY: the private connection selects only its own event mask.
        unsafe { (c.x.select_input)(c.display, window, mask) };
    }

    fn forget(&mut self, index: usize) {
        let window = self.transfers.swap_remove(index).window;
        if !self.transfers.iter().any(|t| t.window == window) {
            self.listen(window, 0);
        }
    }

    fn cancel(&mut self) {
        while !self.transfers.is_empty() {
            self.forget(0);
        }
        self.item = None;
        self.types.clear();
    }

    fn data(&self, target: c_ulong) -> Option<&[u8]> {
        let index = self.types.iter().position(|&ty| ty == target)?;
        offers(self.item.as_ref()?)
            .nth(index)
            .map(|(_, bytes)| bytes)
    }

    fn bytes(&self, window: c_ulong, property: c_ulong, target: c_ulong, bytes: &[u8]) {
        let c = &self.connection;
        // SAFETY: Xlib copies this bounded property before returning.
        unsafe {
            (c.x.change_property)(
                c.display,
                window,
                property,
                target,
                8,
                0,
                bytes.as_ptr(),
                bytes.len() as c_int,
            )
        };
    }

    fn words(&self, window: c_ulong, property: c_ulong, kind: c_ulong, words: &[c_ulong]) {
        let c = &self.connection;
        // SAFETY: Xlib's 32-bit property format consumes one long per word.
        unsafe {
            (c.x.change_property)(
                c.display,
                window,
                property,
                kind,
                32,
                0,
                words.as_ptr().cast(),
                words.len() as c_int,
            )
        };
    }

    fn request(&mut self, r: &Request) {
        if r.sent != 0
            || r.selection != self.connection.clipboard
            || r.owner != self.connection.window
        {
            return;
        }
        let window = r.requestor;
        let property = if r.property == 0 {
            r.target
        } else {
            r.property
        };
        let mut ok = false;
        if r.target == self.targets && self.item.is_some() {
            self.words(window, property, 4, &self.types); // XA_ATOM
            ok = true;
        } else if r.target == self.timestamp && self.item.is_some() {
            self.words(window, property, 19, &[self.acquired]); // XA_INTEGER
            ok = true;
        } else if let Some(bytes) = self.data(r.target) {
            if bytes.len() <= CHUNK {
                self.bytes(window, property, r.target, bytes);
                ok = true;
            } else if self.transfers.len() < 16
                && window != self.connection.window
                && !self
                    .transfers
                    .iter()
                    .any(|t| t.window == window && t.property == property)
            {
                self.listen(window, PROPERTY_CHANGE);
                self.words(
                    window,
                    property,
                    self.connection.incr,
                    &[bytes.len() as c_ulong],
                );
                self.transfers.push(Transfer {
                    window,
                    property,
                    target: r.target,
                    offset: 0,
                    until: deadline(),
                    limit: super::super::limit(),
                });
                ok = true;
            }
        }
        let c = &self.connection;
        let mut reply = XEvent::zeroed();
        // SAFETY: Selection is XSelectionEvent, a member of XEvent. A zero
        // property tells the requestor that conversion failed.
        unsafe {
            (&raw mut reply).cast::<Selection>().write(Selection {
                kind: SELECTION_NOTIFY,
                serial: 0,
                send_event: 1,
                display: c.display,
                requestor: window,
                selection: r.selection,
                target: r.target,
                property: if ok { property } else { 0 },
                time: r.time,
            });
            (c.x.send_event)(c.display, window, 0, 0, &raw mut reply);
        }
    }

    fn send_next(&mut self, event: &Property) {
        let Some(i) = self
            .transfers
            .iter()
            .position(|t| t.window == event.window && t.property == event.atom)
        else {
            return;
        };
        let t = &self.transfers[i];
        let Some(bytes) = self.data(t.target) else {
            return;
        };
        let end = bytes.len().min(t.offset + CHUNK);
        self.bytes(t.window, t.property, t.target, &bytes[t.offset..end]);
        if end == t.offset {
            self.forget(i); // Zero-length terminator.
        } else {
            self.transfers[i].offset = end;
            self.transfers[i].until = deadline().min(self.transfers[i].limit);
        }
    }

    // Drain XFixes before checking the generation. The PropertyNotify from
    // our own marker supplies server time for SetSelectionOwner, so a newer
    // owner between the check and the request keeps the selection.
    fn drain(&mut self) -> c_ulong {
        let mut time = 0;
        let mut event = XEvent::zeroed();
        loop {
            let c = &self.connection;
            // SAFETY: only this thread drains the connection. The event type
            // selects the matching member of the Xlib union.
            unsafe {
                if (c.x.pending)(c.display) == 0 {
                    break;
                }
                (c.x.next_event)(c.display, &raw mut event);
                let data = &raw const event;
                match *data.cast::<c_int>() {
                    REQUEST => self.request(&*data.cast::<Request>()),
                    PROPERTY_NOTIFY => {
                        let p = &*data.cast::<Property>();
                        if p.send_event == 0 && p.window == c.window && p.atom == c.property {
                            time = p.time;
                        } else if p.send_event == 0 && p.state == 1 {
                            self.send_next(p);
                        }
                    }
                    kind if kind == self.changed => {
                        let change = &*data.cast::<Change>();
                        if change.sent != 0
                            || change.selection != c.clipboard
                            || change.owner == c.window
                        {
                            continue;
                        }
                        self.cleared = change.owner == 0 && change.subtype == 0;
                        // An intervening claim with an equal or older server
                        // timestamp may already have lost to our new source.
                        if self.item.is_some() && c.owner() == c.window {
                            self.cleared = false;
                            continue;
                        }
                        self.cancel();
                        if !(self.clearing && self.cleared) {
                            advance();
                            crate::native::post_clipboard(crate::clipboard::changed);
                        }
                        self.clearing = false;
                    }
                    _ => {}
                }
            }
        }
        time
    }

    fn write(&mut self, expected: u64, item: Arc<Item>, allowed: Allowed) -> Option<u64> {
        let c = &self.connection;
        let mut types: Vec<_> = offers(&item).map(|(ty, _)| c.atom(ty)).collect();
        types.push(self.targets);
        types.push(self.timestamp);
        self.bytes(c.window, c.property, c.property, &[0]);
        // SAFETY: wait for our timestamp and all prior owner notifications.
        unsafe { (c.x.sync)(c.display, 0) };
        let time = self.drain();
        if time == 0 || generation() != expected || !allowed() {
            return None;
        }
        let c = &self.connection;
        let empty = item.parts().is_empty();
        let owner = if empty { 0 } else { c.window };
        // SAFETY: use our live window or None to release the selection.
        unsafe { (c.x.set_selection_owner)(c.display, c.clipboard, owner, time) };
        if c.owner() != owner {
            return None;
        }
        self.cancel();
        self.clearing = empty;
        self.acquired = time;
        self.cleared = empty;
        self.types = types;
        self.item = (!empty).then_some(item);
        self.drain();
        self.clearing = false;
        (generation() == expected).then(advance)
    }

    fn run(&mut self, wait: &OwnedFd, jobs: &mpsc::Receiver<Job>) -> Option<()> {
        let c = &self.connection;
        // SAFETY: this connection and the job counter stay open throughout.
        let fd = unsafe { (c.x.connection_number)(c.display) };
        let mut fds = [fd, wait.as_raw_fd()].map(|fd| libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        });
        loop {
            self.drain();
            let at = now();
            for i in (0..self.transfers.len()).rev() {
                if self.transfers[i].until <= at {
                    self.forget(i);
                }
            }
            let timeout = self
                .transfers
                .iter()
                .map(|t| t.until.saturating_duration_since(at).as_millis() as i32 + 1)
                .min()
                .unwrap_or(-1);
            // SAFETY: two live descriptors, only this thread reads either one.
            unsafe {
                if libc::poll(fds.as_mut_ptr(), 2, timeout) < 0 {
                    if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                        continue;
                    }
                    return None;
                }
                if fds[0].revents & (libc::POLLERR | libc::POLLHUP) != 0 {
                    return None;
                }
                if fds[1].revents == 0 {
                    continue;
                }
                let mut count = 0;
                libc::eventfd_read(wait.as_raw_fd(), &raw mut count);
            }
            loop {
                match jobs.try_recv() {
                    Ok(Job::Read(id, done)) => {
                        self.drain();
                        super::read(id, self.cleared, done);
                    }
                    Ok(Job::Write(id, item, allowed, done)) => done(self.write(id, item, allowed)),
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => return Some(()),
                }
            }
        }
    }
}

pub(in super::super) fn serve(wait: &OwnedFd, jobs: &mpsc::Receiver<Job>) -> Option<()> {
    let mut owner = Owner::open()?;
    // A peer can destroy its requestor at any time during a transfer.
    quietly(owner.connection.x, owner.connection.display, move || {
        owner.run(wait, jobs)
    })
}

/// A second X connection asks immediately, without a window or a pump of SDL events.
/// Exercise both directions of INCR and a second format alongside it.
#[test]
fn paste_immediately_after_claiming_selection() {
    use crate::clipboard::{self, Format};
    use crate::native::linux::x11_dnd::tests::on_xvfb;
    use crate::native::sdl_thread::ui::tests::serve_offscreen;
    use std::time::Duration;

    const TEST: &str =
        "native::linux::clipboard::x11::selection::paste_immediately_after_claiming_selection";
    const CHILD: &str = "RVG_X11_CLIPBOARD_TEST";
    if std::env::var(CHILD).as_deref() != Ok(TEST) {
        return on_xvfb(TEST, CHILD);
    }
    serve_offscreen();
    let write = |expected, item| {
        let (tx, rx) = mpsc::channel();
        clipboard::publish(
            expected,
            Arc::new(item),
            || true,
            move |g| tx.send(g).unwrap(),
        );
        rx.recv_timeout(Duration::from_secs(5)).unwrap()
    };
    let read = |expected| {
        let (tx, rx) = mpsc::channel();
        clipboard::read(expected, move |item| tx.send(item).unwrap());
        rx.recv_timeout(Duration::from_secs(5))
            .unwrap()
            .unwrap()
            .unwrap()
    };
    let initial = generation();
    let mut item = Item::default();
    let data = vec![b'x'; CHUNK * 64 + 1];
    assert!(item.add(Format::Text, data.clone()));
    assert!(item.add(Format::Html, b"<b>test</b>".to_vec()));
    let written = write(initial, item).unwrap();
    let copy = read(written);
    assert_eq!(copy.parts().len(), 2);
    assert!(copy.parts()[0].1 == data);
    assert!(copy.parts()[1].1 == b"<b>test</b>");
    assert_eq!(generation(), written);
    assert!(write(initial, Item::default()).is_none());
    let cleared = write(written, Item::default()).unwrap();
    assert!(read(cleared).parts().is_empty());
}
