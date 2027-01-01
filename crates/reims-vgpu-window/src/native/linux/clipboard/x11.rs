//! Read an X11 selection on a connection of the reader's own. A requestor window
//! lives for one item. Select PropertyChange before asking for the first target
//! so an INCR owner cannot outrun the reader. SDL keeps pumping the UI normally.

mod selection;

pub(super) use selection::serve;

use std::ffi::{CStr, c_int, c_ulong, c_void};
use std::ptr;
use std::sync::mpsc;

use super::super::xlib::{XEvent, Xlib, xlib};
use super::{Item, MonoTime, PRIVATE, Read, TYPES, add, deadline, generation, now, ready};
use crate::clipboard::LIMIT;

struct Request {
    expected: u64,
    cleared: bool,
    done: Read,
}

pub(super) fn read(expected: u64, cleared: bool, done: Read) {
    thread_local! {
        static REQUESTS: Option<mpsc::SyncSender<Request>> = start();
    }
    REQUESTS.with(|tx| {
        let Some(tx) = tx else {
            return done(Err(crate::clipboard::Busy));
        };
        let request = Request {
            expected,
            cleared,
            done,
        };
        if let Err(mpsc::TrySendError::Full(job) | mpsc::TrySendError::Disconnected(job)) =
            tx.try_send(request)
        {
            (job.done)(Err(crate::clipboard::Busy));
        }
    });
}

fn start() -> Option<mpsc::SyncSender<Request>> {
    let (tx, rx) = mpsc::sync_channel::<Request>(8);
    // This thread only talks to the X server, never to a graphics driver.
    #[expect(
        clippy::disallowed_types,
        reason = "X selection reads call no GPU driver"
    )]
    std::thread::Builder::new()
        .name("reims-vgpu.x11-clipboard".into())
        .spawn(move || {
            for job in rx {
                let result = if generation() == job.expected {
                    Reader::open(job.expected).and_then(|reader| reader.item(job.cleared))
                } else {
                    None
                };
                (job.done)(Ok(result.filter(|_| generation() == job.expected)));
            }
        })
        .ok()?;
    Some(tx)
}

const SELECTION_NOTIFY: c_int = 31;
const PROPERTY_NOTIFY: c_int = 28;

#[repr(C)]
struct Selection {
    kind: c_int,
    serial: c_ulong,
    send_event: c_int,
    display: *mut c_void,
    requestor: c_ulong,
    selection: c_ulong,
    target: c_ulong,
    property: c_ulong,
    time: c_ulong,
}

#[repr(C)]
struct Property {
    kind: c_int,
    serial: c_ulong,
    send_event: c_int,
    display: *mut c_void,
    window: c_ulong,
    atom: c_ulong,
    time: c_ulong,
    state: c_int,
}

struct Reader {
    x: &'static Xlib,
    display: *mut c_void,
    window: c_ulong,
    clipboard: c_ulong,
    property: c_ulong,
    incr: c_ulong,
    expected: u64,
    until: MonoTime,
    limit: MonoTime,
}

impl Drop for Reader {
    fn drop(&mut self) {
        // SAFETY: the private connection owns its window and every property on it.
        unsafe { (self.x.close_display)(self.display) };
    }
}

enum Chunk {
    Start,
    Targets(Vec<c_ulong>),
    Bytes(Vec<u8>),
    TooBig,
}

impl Reader {
    fn open(expected: u64) -> Option<Self> {
        let x = xlib()?;
        // SAFETY: Xlib opens the default display as SDL does.
        let display = unsafe { (x.open_display)(ptr::null()) };
        if display.is_null() {
            return None;
        }
        // SAFETY: a private 1x1 unmapped window on this connection and PropertyChangeMask.
        let window = unsafe {
            let window = (x.create_simple_window)(
                display,
                (x.default_root_window)(display),
                0,
                0,
                1,
                1,
                0,
                0,
                0,
            );
            (x.select_input)(display, window, 1 << 22);
            window
        };
        let mut reader = Reader {
            x,
            display,
            window,
            expected,
            until: deadline(),
            limit: super::limit(),
            clipboard: 0,
            property: 0,
            incr: 0,
        };
        reader.clipboard = reader.atom(c"CLIPBOARD");
        reader.property = reader.atom(c"REIMS_VGPU_CLIPBOARD");
        reader.incr = reader.atom(c"INCR");
        Some(reader)
    }

    fn atom(&self, name: &CStr) -> c_ulong {
        // SAFETY: the live connection and a C string.
        unsafe { (self.x.intern_atom)(self.display, name.as_ptr(), 0) }
    }

    fn owner(&self) -> c_ulong {
        // SAFETY: the live connection and its CLIPBOARD atom.
        unsafe { (self.x.get_selection_owner)(self.display, self.clipboard) }
    }

    fn item(mut self, cleared: bool) -> Option<Item> {
        let owner = self.owner();
        if owner == 0 {
            return cleared.then(Item::default);
        }
        let targets = self.atom(c"TARGETS");
        if !self.ask(targets)? {
            return None;
        }
        let Chunk::Targets(types) = self.chunk(0)? else {
            return None;
        };
        if types.contains(&self.atom(PRIVATE)) {
            return None;
        }
        let mut item = Item::default();
        let mut room = LIMIT;
        let mut omitted = Vec::new();
        'formats: for &(format, name) in TYPES {
            if omitted.contains(&format) || item.parts().iter().any(|(f, _)| *f == format) {
                continue;
            }
            let target = self.atom(name);
            if !types.contains(&target) {
                continue;
            }
            if !self.ask(target)? {
                continue;
            }
            let bytes = match self.chunk(room)? {
                Chunk::Bytes(bytes) => bytes,
                Chunk::Start => {
                    let mut bytes = Vec::new();
                    loop {
                        self.wait(None)?;
                        match self.chunk(room - bytes.len())? {
                            Chunk::Bytes(part) if part.is_empty() => break,
                            Chunk::Bytes(part) => bytes.extend_from_slice(&part),
                            Chunk::TooBig => {
                                self.renew(owner)?;
                                omitted.push(format);
                                continue 'formats;
                            }
                            _ => return None,
                        }
                    }
                    bytes
                }
                Chunk::TooBig => {
                    self.renew(owner)?;
                    omitted.push(format);
                    continue;
                }
                Chunk::Targets(_) => return None,
            };
            add(&mut item, &mut room, format, bytes);
        }
        (!item.parts().is_empty() && self.owner() == owner).then_some(item)
    }

    fn renew(&mut self, owner: c_ulong) -> Option<()> {
        // Closing the requestor cancels an outstanding INCR transaction.
        // A late part must not be mistaken for the next representation.
        log::debug!("clipboard representation exceeds the aggregate limit");
        let limit = self.limit;
        *self = Self::open(self.expected)?;
        self.limit = limit;
        self.until = self.until.min(limit);
        (self.owner() == owner && self.expected == generation()).then_some(())
    }

    fn ask(&mut self, target: c_ulong) -> Option<bool> {
        // SAFETY: live connection, its own atoms and requestor window, CurrentTime.
        unsafe {
            (self.x.convert_selection)(
                self.display,
                self.clipboard,
                target,
                self.property,
                self.window,
                0,
            );
        }
        self.wait(Some(target))
    }

    /// SelectionNotify for a conversion, then PropertyNewValue for each INCR chunk.
    fn wait(&mut self, target: Option<c_ulong>) -> Option<bool> {
        let mut event = XEvent::zeroed();
        // SAFETY: XNextEvent writes a union and its kind identifies the member.
        // No other reader can drain this connection between XPending and XNextEvent.
        unsafe {
            let fd = (self.x.connection_number)(self.display);
            while self.expected == generation() && now() < self.until {
                if (self.x.pending)(self.display) == 0 {
                    if !ready(fd, libc::POLLIN, self.until) {
                        break;
                    }
                    continue;
                }
                (self.x.next_event)(self.display, &raw mut event);
                let data = &raw const event;
                match (*data.cast::<c_int>(), target) {
                    (SELECTION_NOTIFY, Some(target)) => {
                        let s = &*data.cast::<Selection>();
                        if s.selection == self.clipboard
                            && s.target == target
                            && s.requestor == self.window
                        {
                            if s.property == 0 {
                                return Some(false);
                            }
                            self.until = deadline().min(self.limit);
                            return (s.property == self.property).then_some(true);
                        }
                    }
                    (PROPERTY_NOTIFY, None) => {
                        let p = &*data.cast::<Property>();
                        if p.window == self.window && p.atom == self.property && p.state == 0 {
                            self.until = deadline().min(self.limit);
                            return Some(true);
                        }
                    }
                    _ => {}
                }
            }
        }
        None
    }

    fn chunk(&self, room: usize) -> Option<Chunk> {
        let (mut kind, mut format, mut items, mut left) = (0, 0, 0, 0);
        let mut data = ptr::null_mut();
        // SAFETY: this reader's connection and window. A complete property is deleted
        // by the read, telling an INCR owner to transmit its next chunk.
        let status = unsafe {
            (self.x.get_window_property)(
                self.display,
                self.window,
                self.property,
                0,
                room.div_ceil(4).max(1024) as _,
                1,
                0,
                &raw mut kind,
                &raw mut format,
                &raw mut items,
                &raw mut left,
                &raw mut data,
            )
        };
        if status != 0 || data.is_null() {
            return None;
        }
        let len = items as usize;
        let chunk = match format {
            32 if kind == self.incr => Some(Chunk::Start),
            32 if kind == 4 && len <= 1024 && left == 0 => {
                // SAFETY: XA_ATOM, each 32-bit item occupies a long in Xlib.
                let words = unsafe { std::slice::from_raw_parts(data.cast::<c_ulong>(), len) };
                Some(Chunk::Targets(words.to_vec()))
            }
            8 if len > room || left > 0 => Some(Chunk::TooBig),
            8 => {
                // SAFETY: an 8-bit property of len bytes, copied before XFree.
                Some(Chunk::Bytes(
                    unsafe { std::slice::from_raw_parts(data, len) }.to_vec(),
                ))
            }
            _ => None,
        };
        // SAFETY: one XFree per allocation.
        unsafe { (self.x.free)(data.cast()) };
        chunk
    }
}
