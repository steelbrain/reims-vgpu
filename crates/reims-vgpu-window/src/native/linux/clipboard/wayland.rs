//! A dedicated connection for data-control. No window, keyboard serial or ordinary
//! drag-and-drop device is involved. Its thread sleeps on the compositor socket and
//! an eventfd. Only an explicit read for the current generation asks for bytes.
//! A compositor which offers neither protocol keeps its clipboard private.

mod pipes;
mod protocol;

use std::cell::RefCell;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::ptr;
use std::sync::{Arc, mpsc};

use super::super::feedback::{
    Argument, BIND, Client, Interface, MARSHAL_DESTROY, RegistryListener, client, global_remove,
    library, own_registry,
};
use super::{Allowed, Item, Job, PRIVATE, TYPES, advance, generation, offers};
use protocol::{ext, wlr};

type Proxy = *mut c_void;

#[derive(Default)]
struct Globals {
    ext: Option<u32>,
    wlr: Option<u32>,
    seat: Option<u32>,
}

unsafe extern "C" fn global(data: Proxy, _: Proxy, name: u32, interface: *const c_char, _: u32) {
    // SAFETY: the listener's Globals outlives the registry and this is the event's name.
    let (globals, kind) = unsafe { (&mut *data.cast::<Globals>(), CStr::from_ptr(interface)) };
    if kind == ext::NAME {
        globals.ext = Some(name);
    } else if kind == wlr::NAME {
        globals.wlr = Some(name);
    } else if kind == c"wl_seat" && globals.seat.is_none() {
        globals.seat = Some(name);
    }
}

static REGISTRY: RegistryListener = RegistryListener {
    global,
    global_remove,
};

struct Display {
    proxy: Proxy,
    disconnect: unsafe extern "C" fn(Proxy),
}

impl Drop for Display {
    fn drop(&mut self) {
        // SAFETY: this connection belongs exclusively to the clipboard thread.
        unsafe { (self.disconnect)(self.proxy) };
    }
}

struct Connection {
    client: &'static Client,
    // Dropped before display so the selection proxies still have a live display.
    state: Box<RefCell<State>>,
    display: Display,
    queue: Proxy,
    registry: Proxy,
    manager: Proxy,
    seat: Proxy,
    device: Proxy,
    source_type: *const Interface,
}

impl Drop for Connection {
    fn drop(&mut self) {
        // SAFETY: these are this connection's proxies. There is no more dispatch.
        unsafe {
            let state = self.state.get_mut();
            destroy(self.client, state.offer);
            destroy(self.client, state.source);
            for proxy in [self.device, self.seat, self.manager, self.registry] {
                if !proxy.is_null() {
                    (self.client.proxy_destroy)(proxy);
                }
            }
            (self.client.queue_destroy)(self.queue);
        }
    }
}

impl Connection {
    fn sync(&self) -> Option<()> {
        // SAFETY: the only dispatch thread for this display and its queue.
        (unsafe { (self.client.roundtrip_queue)(self.display.proxy, self.queue) } >= 0)
            .then_some(())
    }

    fn bind(&self, id: u32, name: &CStr, ty: *const Interface) -> Option<Proxy> {
        let mut args = [
            Argument { u: id },
            Argument { s: name.as_ptr() },
            Argument { u: 1 },
            Argument { o: ptr::null_mut() },
        ];
        // SAFETY: a listed v1 global, its matching name, interface and new proxy.
        let proxy =
            unsafe { (self.client.marshal)(self.registry, BIND, ty, 1, 0, args.as_mut_ptr()) };
        (!proxy.is_null()).then_some(proxy)
    }

    fn open(client: &'static Client, state: Box<RefCell<State>>) -> Option<Self> {
        let lib = library()?;
        // SAFETY: the symbols have these signatures in wayland-client-core.h.
        let (connect, disconnect) = unsafe {
            (
                std::mem::transmute::<Proxy, unsafe extern "C" fn(*const c_char) -> Proxy>(
                    lib.symbol(c"wl_display_connect")?,
                ),
                std::mem::transmute::<Proxy, unsafe extern "C" fn(Proxy)>(
                    lib.symbol(c"wl_display_disconnect")?,
                ),
            )
        };
        // Never take SDL's inherited socket.
        if std::env::var_os("WAYLAND_SOCKET").is_some() {
            return None;
        }
        // SAFETY: NULL selects the session compositor.
        let proxy = unsafe { connect(ptr::null()) };
        if proxy.is_null() {
            return None;
        }
        let display = Display { proxy, disconnect };
        // SAFETY: the live private connection.
        let (queue, registry) = unsafe { own_registry(client, proxy) }?;
        let mut conn = Self {
            client,
            state,
            display,
            queue,
            registry,
            seat: ptr::null_mut(),
            device: ptr::null_mut(),
            manager: ptr::null_mut(),
            source_type: ptr::null(),
        };
        let mut globals = Globals::default();
        // SAFETY: the registry listener is removed before globals goes out of scope.
        unsafe {
            (client.add_listener)(
                registry,
                (&raw const REGISTRY).cast(),
                (&raw mut globals).cast(),
            )
        };
        conn.sync()?;
        let device_type;
        if let Some(id) = globals.ext {
            conn.manager = conn.bind(id, ext::NAME, &raw const ext::MANAGER.0)?;
            device_type = &raw const ext::DEVICE.0;
            conn.source_type = &raw const ext::SOURCE.0;
        } else {
            conn.manager = conn.bind(globals.wlr?, wlr::NAME, &raw const wlr::MANAGER.0)?;
            device_type = &raw const wlr::DEVICE.0;
            conn.source_type = &raw const wlr::SOURCE.0;
        }
        conn.seat = conn.bind(
            globals.seat?,
            c"wl_seat",
            lib.symbol(c"wl_seat_interface")?.cast(),
        )?;
        // SAFETY: no further registry events needed. get_data_device(new_id, seat).
        unsafe {
            (client.proxy_destroy)(registry);
            conn.registry = ptr::null_mut();
            let mut args = [Argument { o: ptr::null_mut() }, Argument { o: conn.seat }];
            conn.device = (client.marshal)(conn.manager, 1, device_type, 1, 0, args.as_mut_ptr());
            if conn.device.is_null() {
                return None;
            }
            (client.add_listener)(
                conn.device,
                (&raw const DEVICE).cast(),
                ptr::from_ref(&*conn.state).cast_mut().cast(),
            );
        }
        conn.sync()?;
        Some(conn)
    }

    fn write(
        &self,
        state: &RefCell<State>,
        expected: u64,
        item: Arc<Item>,
        allowed: Allowed,
    ) -> Option<u64> {
        let empty = item.parts().is_empty();
        let mut source = ptr::null_mut();
        if !empty {
            // SAFETY: create_data_source(new_id) with this manager's source interface.
            let mut arg = Argument { o: ptr::null_mut() };
            source = unsafe {
                (self.client.marshal)(self.manager, 0, self.source_type, 1, 0, &raw mut arg)
            };
            if source.is_null() {
                return None;
            }
            // SAFETY: a newly created source and data valid throughout dispatch.
            unsafe {
                (self.client.add_listener)(
                    source,
                    (&raw const SOURCE).cast(),
                    ptr::from_ref(state).cast_mut().cast(),
                )
            };
            for name in offers(&item).map(|(name, _)| name).chain([ORIGIN]) {
                let mut arg = Argument { s: name.as_ptr() };
                // SAFETY: offer(string) before the first set_selection.
                unsafe { (self.client.marshal)(source, 0, ptr::null(), 1, 0, &raw mut arg) };
            }
        }
        if generation() != expected || !allowed() {
            destroy(self.client, source);
            return None;
        }
        let mut arg = Argument { o: source };
        // SAFETY: set_selection(source), NULL clears. The source is fresh.
        unsafe { (self.client.marshal)(self.device, 0, ptr::null(), 1, 0, &raw mut arg) };
        let mut state = state.borrow_mut();
        destroy(self.client, state.source);
        state.source = source;
        state.item = (!empty).then_some(item);
        state.selection.pending = Some(empty);
        Some(advance())
    }
}

const ORIGIN: &CStr = c"application/x-reims-clipboard";

/// Every source and offer has destroy at opcode 1.
fn destroy(client: &Client, proxy: Proxy) {
    if !proxy.is_null() {
        // SAFETY: a live clipboard source or offer, used no more.
        unsafe { (client.marshal)(proxy, 1, ptr::null(), 1, MARSHAL_DESTROY, ptr::null_mut()) };
    }
}

#[derive(Default)]
struct Selection {
    known: bool,
    initializing: bool,
    pending: Option<bool>,
}

impl Selection {
    /// Whether this event reports another application's copy. Only suppress an
    /// echo during the round trip which installed our own source.
    fn update(&mut self, empty: bool, ours: bool) -> bool {
        let initial = !self.known && self.initializing;
        self.known = true;
        let echo = match self.pending.take() {
            Some(true) => empty,
            Some(false) => !empty && ours,
            None => false,
        };
        !initial && !echo
    }
}

struct State {
    client: &'static Client,
    incoming: Vec<&'static CStr>,
    types: Vec<&'static CStr>,
    offer: Proxy,
    source: Proxy,
    item: Option<Arc<Item>>,
    selection: Selection,
    finished: bool,
}

// SAFETY: data is the private dispatch thread's RefCell<State> and outlives dispatch.
// Listeners never dispatch recursively.
unsafe fn state<'a>(data: Proxy) -> std::cell::RefMut<'a, State> {
    // SAFETY: each listener was passed the same cell by serve.
    unsafe { &*data.cast::<RefCell<State>>() }.borrow_mut()
}

unsafe extern "C" fn data_offer(data: Proxy, _: Proxy, offer: Proxy) {
    // SAFETY: this event introduces the offer, followed by its MIME events.
    unsafe { (state(data).client.add_listener)(offer, (&raw const OFFER).cast(), data) };
}

unsafe extern "C" fn mime(data: Proxy, _: Proxy, name: *const c_char) {
    // SAFETY: the event's C string and the listener's data.
    let (mut state, name) = unsafe { (state(data), CStr::from_ptr(name)) };
    if let Some(known) = TYPES
        .iter()
        .map(|(_, ty)| *ty)
        .chain([PRIVATE, ORIGIN])
        .find(|ty| *ty == name)
        && !state.incoming.contains(&known)
    {
        state.incoming.push(known);
    }
}

unsafe extern "C" fn selection(data: Proxy, _: Proxy, offer: Proxy) {
    // SAFETY: the device listener's data.
    let mut state = unsafe { state(data) };
    destroy(state.client, state.offer);
    state.offer = offer;
    state.types = std::mem::take(&mut state.incoming);
    let ours = state.types.contains(&ORIGIN) && !state.source.is_null();
    if state.selection.update(offer.is_null(), ours) {
        advance();
        crate::native::post_clipboard(crate::clipboard::changed);
    }
}

unsafe extern "C" fn primary(data: Proxy, _: Proxy, offer: Proxy) {
    // SAFETY: the device listener's data. Never read the primary selection.
    let mut state = unsafe { state(data) };
    state.incoming.clear();
    destroy(state.client, offer);
}

unsafe extern "C" fn finished(data: Proxy, _: Proxy) {
    // SAFETY: the device listener's data.
    unsafe { state(data) }.finished = true;
}

unsafe extern "C" fn send(data: Proxy, source: Proxy, name: *const c_char, fd: c_int) {
    // SAFETY: the event hands over the FD and borrows the MIME string for this callback.
    let (state, name, fd) =
        unsafe { (state(data), CStr::from_ptr(name), OwnedFd::from_raw_fd(fd)) };
    if source == state.source
        && let Some(item) = &state.item
        && let Some((ty, _)) = offers(item).find(|(ty, _)| *ty == name)
    {
        pipes::send(item.clone(), ty, fd);
    }
}

unsafe extern "C" fn cancelled(data: Proxy, source: Proxy) {
    // SAFETY: the source listener's data.
    let mut state = unsafe { state(data) };
    if source == state.source {
        state.source = ptr::null_mut();
        state.item = None;
        destroy(state.client, source);
    }
}

#[repr(C)]
struct DeviceListener {
    data_offer: unsafe extern "C" fn(Proxy, Proxy, Proxy),
    selection: unsafe extern "C" fn(Proxy, Proxy, Proxy),
    finished: unsafe extern "C" fn(Proxy, Proxy),
    primary: unsafe extern "C" fn(Proxy, Proxy, Proxy),
}
#[repr(C)]
struct OfferListener {
    mime: unsafe extern "C" fn(Proxy, Proxy, *const c_char),
}
#[repr(C)]
struct SourceListener {
    send: unsafe extern "C" fn(Proxy, Proxy, *const c_char, c_int),
    cancelled: unsafe extern "C" fn(Proxy, Proxy),
}
static DEVICE: DeviceListener = DeviceListener {
    data_offer,
    selection,
    finished,
    primary,
};
static OFFER: OfferListener = OfferListener { mime };
static SOURCE: SourceListener = SourceListener { send, cancelled };

pub(super) fn serve(wait: &OwnedFd, jobs: &mpsc::Receiver<Job>) -> Option<()> {
    let client = client()?;
    let state = Box::new(RefCell::new(State {
        client,
        incoming: Vec::new(),
        types: Vec::new(),
        offer: ptr::null_mut(),
        source: ptr::null_mut(),
        item: None,
        finished: false,
        selection: Selection {
            initializing: true,
            ..Selection::default()
        },
    }));
    let conn = Connection::open(client, state)?;
    let state = &*conn.state;
    state.borrow_mut().selection.initializing = false;
    let lib = library()?;
    // SAFETY: the symbols have these signatures in wayland-client-core.h.
    let (get_fd, dispatch, flush) = unsafe {
        (
            std::mem::transmute::<Proxy, unsafe extern "C" fn(Proxy) -> c_int>(
                lib.symbol(c"wl_display_get_fd")?,
            ),
            std::mem::transmute::<Proxy, unsafe extern "C" fn(Proxy, Proxy) -> c_int>(
                lib.symbol(c"wl_display_dispatch_queue")?,
            ),
            std::mem::transmute::<Proxy, unsafe extern "C" fn(Proxy) -> c_int>(
                lib.symbol(c"wl_display_flush")?,
            ),
        )
    };
    let display = conn.display.proxy;
    let mut fds = [
        // SAFETY: the private live display.
        libc::pollfd {
            fd: unsafe { get_fd(display) },
            events: libc::POLLIN,
            revents: 0,
        },
        libc::pollfd {
            fd: wait.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        },
    ];
    while !state.borrow().finished {
        // SAFETY: live display and two FDs owned by this thread.
        unsafe {
            fds[0].events = libc::POLLIN;
            if flush(display) < 0 {
                match std::io::Error::last_os_error().kind() {
                    std::io::ErrorKind::WouldBlock => fds[0].events |= libc::POLLOUT,
                    std::io::ErrorKind::Interrupted => continue,
                    _ => break,
                }
            }
            if libc::poll(fds.as_mut_ptr(), 2, -1) < 0 {
                if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                break;
            }
            if fds[0].revents & (libc::POLLERR | libc::POLLHUP | libc::POLLNVAL) != 0
                || fds[0].revents & libc::POLLIN != 0 && dispatch(display, conn.queue) < 0
            {
                break;
            }
        }
        if fds[1].revents != 0 {
            let mut count = 0;
            // SAFETY: only this thread drains the event counter.
            unsafe { libc::eventfd_read(wait.as_raw_fd(), &raw mut count) };
            loop {
                let job = match jobs.try_recv() {
                    Ok(job) => job,
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => return Some(()),
                };
                // Drain any preceding host generation before committing a guest copy.
                if conn.sync().is_none() || state.borrow().finished {
                    job.refuse();
                    return None;
                }
                if !state.borrow().selection.known {
                    // No selection notification is not the same as a NULL selection.
                    // Leave the clipboard untouched until we know the current owner.
                    job.refuse();
                    continue;
                }
                match job {
                    Job::Read(expected, done) => {
                        if generation() == expected {
                            pipes::receive(&state.borrow(), expected, done);
                        } else {
                            done(Ok(None));
                        }
                    }
                    Job::Write(expected, item, allowed, done) => {
                        let written = conn.write(state, expected, item, allowed);
                        let alive = conn.sync().is_some() && !state.borrow().finished;
                        state.borrow_mut().selection.pending = None;
                        done(written.filter(|g| alive && *g == generation()));
                        if !alive {
                            return None;
                        }
                    }
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_selection_event_never_means_clear() {
        let mut selection = Selection {
            initializing: true,
            ..Selection::default()
        };
        assert!(!selection.known);
        // Even when the first event arrives after an attempted read, retry it.
        selection.initializing = false;
        assert!(selection.update(true, false));
        assert!(selection.known);
    }

    #[test]
    fn final_copy_after_focus_loss_ignores_only_its_own_echo() {
        let mut selection = Selection {
            initializing: true,
            ..Selection::default()
        };
        assert!(!selection.update(false, false));
        selection.initializing = false;
        selection.pending = Some(false);
        assert!(!selection.update(false, true));
        // A second VM can advertise the same origin type. It is a new copy.
        assert!(selection.update(false, true));
        selection.pending = Some(false);
        assert!(selection.update(false, false));
        selection.pending = Some(true);
        assert!(!selection.update(true, false));
        assert!(selection.update(true, false));
    }
}
