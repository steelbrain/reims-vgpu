use std::mem::{offset_of, size_of};
use std::os::fd::AsRawFd;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use reims_vgpu_awdl::hub::Hub;
use reims_vgpu_awdl::{element, frame};

use super::*;
use crate::station::wire::*;

const ONE: [u8; 6] = [2, 0, 0, 0, 0, 1];
const TWO: [u8; 6] = [2, 0, 0, 0, 0, 2];
/// What the guests here are told.
fn on_44() -> Plan {
    Plan {
        channels: Channels::C44,
        ..Plan::default()
    }
}

/// Longer than anything here takes, on a machine that is busy with other tests.
const PATIENCE: Duration = Duration::from_secs(20);

/// A guest: its device's host side, and what its kext took from it.
struct Guest {
    awdl: Awdl,
    files: Files,
    woken: Arc<AtomicUsize>,
    events: Vec<Vec<u8>>,
}

impl Guest {
    fn new(connect: impl Fn() -> io::Result<Link> + Send + Sync + 'static) -> Guest {
        Guest::told(on_44(), connect)
    }

    fn told(plan: Plan, connect: impl Fn() -> io::Result<Link> + Send + Sync + 'static) -> Guest {
        let woken = Arc::new(AtomicUsize::new(0));
        let count = Arc::clone(&woken);
        let wake = move || {
            count.fetch_add(1, Ordering::Relaxed);
        };
        let files = Files::default();
        Guest {
            awdl: Awdl::new(wake, connect, plan, files.clone()).unwrap(),
            files,
            woken,
            events: Vec::new(),
        }
    }

    /// One on the made-up air, as its stream `number`, under 16, and as one 16 further on each time
    /// it turns AWDL on again: the stream before may still be ending then, and takes what has its
    /// number off the air.
    fn on(hub: &Hub, number: u32) -> Guest {
        let (hub, next) = (hub.clone(), AtomicU32::new(number));
        Guest::new(move || {
            let (ours, its) = UnixStream::pair()?;
            let hub = hub.clone();
            let number = next.fetch_add(16, Ordering::Relaxed);
            thread("test-air", move || hub.serve(number, its))?;
            let close = ours.try_clone()?;
            Ok(Link {
                read: Box::new(ours.try_clone()?),
                write: Box::new(ours),
                close: Box::new(move || drop(close.shutdown(std::net::Shutdown::Both))),
            })
        })
    }

    /// The first event of `kind` that `fits`, those before it kept too.
    fn event(&mut self, kind: u32, fits: impl Fn(&[u8]) -> bool) -> Vec<u8> {
        let end = now() + PATIENCE;
        while now() < end {
            while let Some(event) = self.awdl.next_event(RWL_AWDL_EVENT_MAX as usize) {
                assert_eq!(
                    word(&event, offset_of!(RwlHeader, length)),
                    event.len() as u32
                );
                self.events.push(event);
            }
            let found = |e: &&Vec<u8>| word(e, offset_of!(RwlHeader, kind)) == kind && fits(e);
            if let Some(event) = self.events.iter().find(found) {
                return event.clone();
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        panic!("no event {kind} came");
    }

    /// The state the guest is told next.
    fn state(&mut self) -> (u32, [u8; 6]) {
        let e = self.event(RWL_AWDL_EVENT_STATE, |_| true);
        self.events.clear();
        (
            word(&e, offset_of!(RwlAwdlState, state)),
            six(&e, offset_of!(RwlAwdlState, address)),
        )
    }

    fn turn_on(&mut self, address: [u8; 6]) {
        self.awdl.request(&power(1, address));
        assert_eq!(self.state(), (RWL_AWDL_ON, address));
    }

    fn frame(&self) -> Vec<u8> {
        let end = now() + PATIENCE;
        while now() < end {
            if let Some(frame) = self.awdl.receive(FRAME_MAX) {
                return frame;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        panic!("no Ethernet frame came");
    }

    /// Sends `frame` as the device does, which keeps one that finds no room until the next wake.
    fn sends(&self, frame: &[u8]) {
        let end = now() + PATIENCE;
        loop {
            let before = self.woken.load(Ordering::Relaxed);
            if self.awdl.send(frame) {
                return;
            }
            while self.woken.load(Ordering::Relaxed) == before {
                assert!(now() < end, "no wake came");
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }

    /// Sends packets to a node that isn't heard yet until one finds no room, and says which that
    /// was, and how often the host was woken before it. A frame the guest's template sends has a
    /// place too while the radio has it, so there can be room for fewer than [`MOST_WAITING`].
    fn fill(&self) -> (usize, usize) {
        let mut n = 0;
        loop {
            let before = self.woken.load(Ordering::Relaxed);
            if !self.awdl.send(&packet(TWO, n)) {
                assert!((MOST_WAITING / 2..=MOST_WAITING).contains(&n), "{n}");
                return (n, before);
            }
            n += 1;
        }
    }

    fn count(&self, what: &str) -> u64 {
        let all = self.awdl.shared.state.lock().left_out();
        all.iter().find(|(name, _)| *name == what).unwrap().1
    }
}

/// The Ethernet frame of [`ONE`]'s IPv6 packet numbered `n`.
fn packet(to: [u8; 6], n: usize) -> Vec<u8> {
    let mut f = [to, ONE].concat();
    f.extend(IPV6.to_be_bytes());
    f.extend([0x60; 60]);
    f[20..24].copy_from_slice(&(n as u32).to_be_bytes());
    f
}

fn word(record: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(record[at..at + 4].try_into().unwrap())
}

fn six(record: &[u8], at: usize) -> [u8; 6] {
    record[at..at + 6].try_into().unwrap()
}

/// A request as the kext writes it: `size` bytes with `fields` in them, and `after` behind.
fn request(kind: u32, id: u32, size: usize, fields: &[(usize, &[u8])], after: &[u8]) -> Vec<u8> {
    let mut r = vec![0; size];
    r.extend(after);
    let length = r.len() as u32;
    let head = [
        (offset_of!(RwlHeader, kind), kind),
        (offset_of!(RwlHeader, length), length),
        (offset_of!(RwlHeader, id), id),
    ];
    for (at, value) in head {
        r[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
    for (at, bytes) in fields {
        r[*at..*at + bytes.len()].copy_from_slice(bytes);
    }
    r
}

fn power(on: u32, address: [u8; 6]) -> Vec<u8> {
    let fields: [(usize, &[u8]); 2] = [
        (offset_of!(RwlAwdlPower, on), &on.to_le_bytes()),
        (offset_of!(RwlAwdlPower, address), &address),
    ];
    let size = size_of::<RwlAwdlPower>();
    request(RWL_AWDL_REQUEST_POWER, 0, size, &fields, &[])
}

/// The guest as a master with a metric of 520, in the election numbered 7.
fn role(address: [u8; 6]) -> Vec<u8> {
    let fields: [(usize, &[u8]); 8] = [
        (
            offset_of!(RwlAwdlRole, role),
            &RWL_AWDL_MASTER.to_le_bytes(),
        ),
        (offset_of!(RwlAwdlRole, master), &address),
        (offset_of!(RwlAwdlRole, top), &address),
        (offset_of!(RwlAwdlRole, top_metric), &520_u32.to_le_bytes()),
        (offset_of!(RwlAwdlRole, metric), &520_u32.to_le_bytes()),
        (offset_of!(RwlAwdlRole, election), &7_u16.to_le_bytes()),
        (offset_of!(RwlAwdlRole, depth), &[0]),
        (offset_of!(RwlAwdlRole, flags), &[1]),
    ];
    let size = size_of::<RwlAwdlRole>();
    request(RWL_AWDL_REQUEST_ROLE, 0, size, &fields, &[])
}

fn template(id: u32, elements: &[u8]) -> Vec<u8> {
    let fields: [(usize, &[u8]); 1] =
        [(offset_of!(RwlAwdlTemplate, period), &110_u32.to_le_bytes())];
    let size = size_of::<RwlAwdlTemplate>();
    request(RWL_AWDL_REQUEST_TEMPLATE, id, size, &fields, elements)
}

/// The guest would be on `channels`, a channel and its band in each window.
fn sequence(channels: [(u8, u8); SLOTS]) -> Vec<u8> {
    let at = |window| offset_of!(RwlAwdlSequence, windows) + window * size_of::<RwlAwdlChannel>();
    let places = channels.map(|(channel, band)| [channel, band]);
    let fields = places.iter().enumerate();
    let fields: Vec<(usize, &[u8])> = fields.map(|(n, p)| (at(n), &p[..])).collect();
    let size = size_of::<RwlAwdlSequence>();
    request(RWL_AWDL_REQUEST_SEQUENCE, 0, size, &fields, &[])
}

fn send(id: u32, to: [u8; 6], elements: &[u8]) -> Vec<u8> {
    let fields: [(usize, &[u8]); 2] = [
        (offset_of!(RwlAwdlSend, to), &to),
        (offset_of!(RwlAwdlSend, subtype), &[frame::FULL]),
    ];
    let size = size_of::<RwlAwdlSend>();
    request(RWL_AWDL_REQUEST_SEND, id, size, &fields, elements)
}

/// What a guest's macOS gives its card: no timers, no election's older form, no sequence.
fn elements(name: &[u8]) -> Vec<u8> {
    let mut b = Vec::new();
    element::add(&mut b, element::VERSION, &[0x34, 1]);
    element::add(&mut b, element::NAME, name);
    b
}

fn sent(event: &[u8]) -> u32 {
    word(event, offset_of!(RwlAwdlSent, result))
}

#[test]
fn two_guests_hear_each_other_s_frames_and_packets() {
    let hub = Hub::new(6, 0);
    meet(Guest::on(&hub, 1), Guest::on(&hub, 2));
}

/// The same two guests on the sockets of two radio services, each with a card of its own, as
/// `crates/reims-vgpu-awdl-radio/tools/hwsim.sh` has them.
#[test]
#[ignore = "needs RVG_AWDL_SERVICES, the paths of two radio services' sockets"]
fn two_guests_meet_over_two_cards() {
    let paths = std::env::var("RVG_AWDL_SERVICES").unwrap();
    let (one, two) = paths.split_once(' ').unwrap();
    meet(Guest::new(service_at(one)), Guest::new(service_at(two)));
}

fn meet(mut one: Guest, mut two: Guest) {
    one.turn_on(ONE);
    two.turn_on(TWO);
    let clock = one.event(RWL_AWDL_EVENT_CLOCK, |_| true);
    assert_eq!(six(&clock, offset_of!(RwlAwdlClock, master)), ONE);

    one.awdl.request(&role(ONE));
    one.awdl.request(&template(1, &elements(b"\x03\x03one")));
    two.awdl.request(&template(1, &elements(b"\x03\x03two")));
    // The other guest gets the frame whole: the card's elements, then macOS's own.
    let of_one = |e: &[u8]| six(e, offset_of!(RwlAwdlFrame, from)) == ONE;
    let heard = two.event(RWL_AWDL_EVENT_FRAME, of_one);
    let body = &heard[size_of::<RwlAwdlFrame>()..];
    let action = frame::action(Address::ALL, Address(ONE), body).unwrap();
    let kinds: Vec<u8> = action.elements.iter().map(|e| e.kind).collect();
    let card = [element::TIMERS, element::ELECTION_1, element::SEQUENCE];
    assert_eq!(kinds[..3], card);
    assert_eq!(kinds[3..], [element::VERSION, element::NAME]);
    let election = action.elements[1].value;
    assert_eq!((election[0], &election[1..3]), (1, &[7, 0][..]));
    assert_eq!(election[5..11], ONE);
    assert_eq!(election[11..15], 520_u32.to_le_bytes());

    // A frame for the other alone, and one for nobody.
    two.awdl.request(&send(5, ONE, &elements(b"\x03\x03two")));
    let answer = |id: u32| move |e: &[u8]| word(e, offset_of!(RwlHeader, id)) == id;
    let to_one = two.event(RWL_AWDL_EVENT_SENT, answer(5));
    assert_eq!(sent(&to_one), RWL_AWDL_SENT_OK);
    two.awdl
        .request(&send(6, [2, 0, 0, 0, 0, 9], &elements(b"\x03\x03two")));
    let to_nobody = two.event(RWL_AWDL_EVENT_SENT, answer(6));
    assert_eq!(sent(&to_nobody), RWL_AWDL_SENT_UNHEARD);

    // An IPv6 packet, once the guests know each other; one of another protocol goes nowhere.
    let of_two = |e: &[u8]| six(e, offset_of!(RwlAwdlFrame, from)) == TWO;
    one.event(RWL_AWDL_EVENT_FRAME, of_two);
    let ethernet = |protocol: u16, first: u8| {
        let mut f = [TWO, ONE].concat();
        f.extend(protocol.to_be_bytes());
        f.extend([first; 60]);
        f
    };
    assert!(one.awdl.send(&ethernet(0x0800, 0x45)));
    assert!(one.awdl.send(&ethernet(IPV6, 0x60)));
    assert_eq!(two.frame(), ethernet(IPV6, 0x60));
    assert!(two.woken.load(Ordering::Relaxed) > 0);

    one.awdl.request(&power(0, ONE));
    one.events.clear();
    assert_eq!(one.state(), (RWL_AWDL_OFF, ONE));
}

#[test]
fn a_file_is_noted_for_the_host_s_wi_fi_of_the_guest_it_goes_from() {
    let hub = Hub::new(6, 0);
    let (mut one, two) = (Guest::on(&hub, 1), Guest::on(&hub, 2));
    one.awdl.request(&power(1, ONE));
    assert_eq!(one.state(), (RWL_AWDL_ON, ONE));
    assert!(one.awdl.send(&packet(TWO, 0)));
    assert!(!one.files.go(now()), "one packet is no file");
    for n in 1..32 {
        assert!(one.awdl.send(&packet(TWO, n)));
    }
    assert!(one.files.go(now()));
    assert!(!one.files.go(now() + IDLE), "it is over");
    assert!(!two.files.go(now()), "another guest's");
}

#[test]
fn a_guest_with_no_service_is_told_so_and_can_ask_again() {
    let mut guest = Guest::new(|| Err(io::ErrorKind::NotFound.into()));
    for _ in 0..2 {
        guest.awdl.request(&power(1, ONE));
        assert_eq!(guest.state(), (RWL_AWDL_BUSY, [0; 6]));
    }
    // What needs a radio is refused by its number.
    guest.awdl.request(&template(3, &elements(b"\x03\x03one")));
    let answer = guest.event(RWL_AWDL_EVENT_SENT, |_| true);
    assert_eq!(word(&answer, offset_of!(RwlHeader, id)), 3);
    assert_eq!(sent(&answer), RWL_AWDL_SENT_REFUSED);
}

/// A socket's path of this test's own.
fn socket(name: &str) -> String {
    let name = format!("rvg-awdl-{}-{name}", std::process::id());
    crate::test_socket::path(&name).to_str().unwrap().into()
}

#[test]
fn a_service_that_takes_no_one_holds_up_neither_the_guest_nor_the_vm_s_start() {
    let path = socket("full");
    let listener = std::os::unix::net::UnixListener::bind(&path).unwrap();
    // SAFETY: the descriptor is the live listener's: its queue gets as short as it can be.
    assert_eq!(unsafe { libc::listen(listener.as_raw_fd(), 0) }, 0);
    let queue: Vec<_> = (0..1000).map_while(|_| connect(&path).ok()).collect();
    assert!((1..1000).contains(&queue.len()), "{}", queue.len());

    let start = now();
    assert_eq!(plan_at(&path), Plan::default());
    let mut guest = Guest::new(service_at(&path));
    for _ in 0..2 {
        guest.awdl.request(&power(1, ONE));
        assert_eq!(guest.state(), (RWL_AWDL_BUSY, [0; 6]));
    }
    assert!(start.elapsed() < JOINS, "{:?}", start.elapsed());
    assert_eq!(guest.awdl.shared.state.lock().warned.len(), 1, "said once");
    std::fs::remove_file(path).unwrap();
}

#[test]
fn a_service_that_never_answers_is_a_busy_one_after_a_while() {
    let path = socket("mute");
    let _listener = std::os::unix::net::UnixListener::bind(&path).unwrap();
    let mut guest = Guest::new(service_at(&path));
    let start = now();
    guest.awdl.request(&power(1, ONE));
    guest.awdl.request(&template(1, &elements(b"\x03\x03one")));
    assert!(guest.awdl.next_event(usize::MAX).is_none());
    assert_eq!(guest.state(), (RWL_AWDL_BUSY, [0; 6]));
    assert!(start.elapsed() >= JOINS);
    assert!(guest.awdl.shared.state.lock().write.is_none(), "the stream");
    std::fs::remove_file(path).unwrap();
}

#[test]
fn a_stream_that_takes_long_to_make_is_waited_for_by_no_one() {
    let hub = Hub::new(6, 0);
    let gate = Arc::new(Mutex::new(()));
    let shut = gate.lock();
    let (behind, tries) = (Arc::clone(&gate), AtomicUsize::new(0));
    let mut guest = Guest::new(move || {
        // Each is there after the guest has asked for the last.
        drop(behind.lock());
        let (ours, its) = UnixStream::pair()?;
        let hub = hub.clone();
        let number = tries.fetch_add(1, Ordering::Relaxed) as u32;
        thread("test-air", move || hub.serve(number, its))?;
        let close = ours.try_clone()?;
        Ok(Link {
            read: Box::new(ours.try_clone()?),
            write: Box::new(ours),
            close: Box::new(move || drop(close.shutdown(std::net::Shutdown::Both))),
        })
    });
    guest.awdl.request(&power(1, ONE));
    guest.awdl.request(&power(0, ONE));
    assert_eq!(guest.state(), (RWL_AWDL_OFF, ONE));
    guest.awdl.request(&power(1, ONE));
    guest.awdl.request(&power(1, TWO));
    drop(shut);
    assert_eq!(guest.state(), (RWL_AWDL_ON, TWO));
}

#[test]
fn a_service_that_ends_takes_awdl_off_and_a_new_one_brings_it_back() {
    let hub = Hub::new(6, 0);
    let mut guest = Guest::on(&hub, 1);
    guest.turn_on(ONE);
    // The service's end of the stream, as its process ends.
    let state = guest.awdl.shared.state.lock();
    (state.write.as_ref().unwrap().close)();
    drop(state);
    assert_eq!(guest.state(), (RWL_AWDL_BUSY, [0; 6]));
    guest.turn_on(TWO);
}

#[test]
fn what_the_guest_asks_before_the_radio_is_there_is_asked_after() {
    let hub = Hub::new(6, 0);
    let mut two = Guest::on(&hub, 2);
    two.turn_on(TWO);
    let one = Guest::on(&hub, 1);
    one.awdl.request(&power(1, ONE));
    one.awdl.request(&template(1, &elements(b"\x03\x03one")));
    two.event(RWL_AWDL_EVENT_FRAME, |_| true);
}

#[test]
fn the_service_is_told_where_the_guest_would_be_as_that_changes() {
    // What the service of a guest that was told `channels` reads after its join, until a frame.
    let told = |channels: u8| {
        let (give, take) = std::sync::mpsc::channel();
        let give = Mutex::new(give);
        let plan = Plan {
            channels: Channels(channels),
            ..Plan::default()
        };
        let mut guest = Guest::told(plan, move || {
            let (ours, its) = UnixStream::pair()?;
            let _ = give.lock().send(its);
            let close = ours.try_clone()?;
            Ok(Link {
                read: Box::new(ours.try_clone()?),
                write: Box::new(ours),
                close: Box::new(move || drop(close.shutdown(std::net::Shutdown::Both))),
            })
        });
        guest.awdl.request(&power(1, ONE));
        // Asked before the radio is there, and twice as macOS does every second.
        let of = |n: usize, there| if n % 8 == 0 { there } else { (0, 0) };
        let idle = sequence(std::array::from_fn(|n| of(n, (6, RWL_BAND_2))));
        guest.awdl.request(&idle);
        guest.awdl.request(&idle);
        let mut its = take.recv_timeout(PATIENCE).unwrap();
        its.set_read_timeout(Some(PATIENCE)).unwrap();
        let on = reims_vgpu_awdl::template::Served {
            channel: 6,
            slots: reims_vgpu_awdl::sequence::Slots::ALL,
        };
        its.write_all(&Report::Joined(on).bytes()).unwrap();
        assert_eq!(guest.state(), (RWL_AWDL_ON, ONE));
        // A session, with one window where no radio of the link can be.
        let session = |n| [(157, RWL_BAND_5), (37, RWL_BAND_6)][usize::from(n == 3)];
        guest.awdl.request(&sequence(std::array::from_fn(session)));
        guest.awdl.request(&idle);
        guest.awdl.request(&send(5, TWO, &elements(b"\x03\x03one")));
        let (mut inbox, mut buffer, mut plans) = (Inbox::default(), [0; 4096], Vec::new());
        loop {
            match inbox.message().unwrap().map(|m| Order::read(&m).unwrap()) {
                Some(Order::Plans(channels)) => plans.push(channels),
                Some(Order::Send { .. }) => return plans,
                Some(_) => {}
                None => {
                    let len = its.read(&mut buffer).unwrap();
                    inbox.take(&buffer[..len]);
                }
            }
        }
    };
    let idle = std::array::from_fn(|n| if n % 8 == 0 { 6 } else { 0 });
    let session = std::array::from_fn(|n| if n == 3 { 0 } else { 157 });
    assert_eq!(told(0x43), [idle, session, idle]);
    assert!(told(3).is_empty(), "it was told of no session");
}

#[test]
fn a_malformed_request_is_dropped() {
    let guest = Guest::new(|| panic!("a malformed request turned AWDL on"));
    let good = power(1, ONE);
    for len in 0..good.len() {
        guest.awdl.request(&good[..len]);
    }
    // A group's address, a length past the record, a kind not known, and too many elements.
    guest.awdl.request(&power(1, [0xff; 6]));
    let mut long = good.clone();
    long[offset_of!(RwlHeader, length)] += 1;
    guest.awdl.request(&long);
    let size = size_of::<RwlAwdlPower>();
    guest.awdl.request(&request(99, 1, size, &[], &[]));
    let many = vec![0; RWL_AWDL_TEMPLATE_MAX as usize + 1];
    guest.awdl.request(&template(1, &many));
    assert!(guest.awdl.next_event(usize::MAX).is_none());
    let warned = &guest.awdl.shared.state.lock().warned;
    assert_eq!(warned[..], ["a malformed request"], "said once");
}

#[test]
fn the_host_is_woken_for_events_while_frames_wait_and_for_what_the_link_held_back() {
    let hub = Hub::new(6, 0);
    let mut guest = Guest::on(&hub, 1);
    guest.turn_on(ONE);
    let woken = |guest: &Guest, before: usize| {
        let end = now() + PATIENCE;
        while guest.woken.load(Ordering::Relaxed) == before {
            assert!(now() < end, "no wake came");
            std::thread::sleep(Duration::from_millis(1));
        }
    };
    let drain = |guest: &Guest| while guest.awdl.next_event(usize::MAX).is_some() {};
    // A host that took the events and has yet to take a frame: the next event, the clock's.
    let fill = |guest: &Guest, frames: usize| {
        let mut state = guest.awdl.shared.state.lock();
        state.frames = vec![vec![0; 60]; frames].into();
        state.events.clear();
        guest.woken.load(Ordering::Relaxed)
    };
    let before = fill(&guest, 1);
    woken(&guest, before);
    // One whose guest had no room for a while, so that the link kept the rest.
    fill(&guest, MOST_READY);
    let end = now() + PATIENCE;
    while !guest.awdl.shared.state.lock().held {
        assert!(now() < end, "the link held nothing back");
        std::thread::sleep(Duration::from_millis(1));
    }
    drain(&guest);
    let before = guest.woken.load(Ordering::Relaxed);
    while guest.awdl.receive(FRAME_MAX).is_some() {}
    woken(&guest, before);
}

/// macOS's TCP sends a file in runs far longer than the queue: each packet past it is held back, as
/// a loss would slow the file down.
#[test]
fn a_file_longer_than_the_queue_loses_no_packet() {
    let hub = Hub::new(6, 0);
    let (mut one, mut two) = (Guest::on(&hub, 1), Guest::on(&hub, 2));
    one.turn_on(ONE);
    two.turn_on(TWO);
    one.awdl.request(&template(1, &elements(b"\x03\x03one")));
    let of_one = |e: &[u8]| six(e, offset_of!(RwlAwdlFrame, from)) == ONE;
    two.event(RWL_AWDL_EVENT_FRAME, of_one);

    // The other guest is heard of once the queue is full, as this air takes a frame at once.
    let all: Vec<_> = (0..4 * MOST_WAITING).map(|n| packet(TWO, n)).collect();
    let (first, _) = one.fill();
    two.awdl.request(&template(1, &elements(b"\x03\x03two")));
    let mut got = Vec::new();
    for frame in &all[first..] {
        one.sends(frame);
        got.extend(std::iter::from_fn(|| two.awdl.receive(FRAME_MAX)));
    }
    while got.len() < all.len() {
        got.push(two.frame());
    }
    assert!(got == all, "each packet, in order");
}

#[test]
fn packets_for_a_node_that_left_hold_up_the_others_for_a_while_alone() {
    let hub = Hub::new(6, 0);
    let mut guest = Guest::on(&hub, 1);
    guest.turn_on(ONE);
    guest.fill();
    guest.sends(&packet([0x33, 0x33, 0, 0, 0, 0xfb], 0));
    let late = guest.count("the guest's packets whose node didn't come");
    assert!(late >= MOST_WAITING as u64 / 2, "{late}");
}

#[test]
fn a_service_that_ends_takes_the_packets_that_had_no_room() {
    let hub = Hub::new(6, 0);
    let mut guest = Guest::on(&hub, 1);
    guest.turn_on(ONE);
    let (_, before) = guest.fill();
    let state = guest.awdl.shared.state.lock();
    (state.write.as_ref().unwrap().close)();
    drop(state);
    let end = now() + PATIENCE;
    while guest.awdl.shared.state.lock().turned_back
        || guest.woken.load(Ordering::Relaxed) == before
    {
        assert!(now() < end, "no wake came");
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(guest.awdl.send(&packet(TWO, 0)));
    assert_eq!(guest.count("the guest's frames while AWDL was off"), 1);
    assert_eq!(guest.state(), (RWL_AWDL_BUSY, [0; 6]));
}

#[test]
fn a_reset_forgets_that_a_packet_had_no_room() {
    let hub = Hub::new(6, 0);
    let mut guest = Guest::on(&hub, 1);
    guest.turn_on(ONE);
    guest.fill();
    assert!(guest.awdl.shared.state.lock().turned_back);
    guest.awdl.reset();
    assert!(!guest.awdl.shared.state.lock().turned_back);
    assert!(guest.awdl.send(&packet(TWO, 0)));
}

#[test]
fn a_guest_that_asks_and_never_listens_fills_no_memory() {
    let guest = Guest::new(|| Err(io::ErrorKind::NotFound.into()));
    for id in 0..2 * MOST_ANSWERS as u32 {
        guest.awdl.request(&template(id, &elements(b"\x03\x03one")));
    }
    let events = std::iter::from_fn(|| guest.awdl.next_event(usize::MAX));
    assert_eq!(events.count(), MOST_ANSWERS);
}

#[test]
fn a_guest_is_told_of_the_radio_s_channels_and_put_on_those_alone() {
    let clock_s = |channel: u8| {
        let mut guest = Guest::on(&Hub::new(channel, 0), 1);
        guest.awdl.request(&power(1, ONE));
        let (state, _) = guest.state();
        (state == RWL_AWDL_ON).then(|| {
            let clock = guest.event(RWL_AWDL_EVENT_CLOCK, |_| true);
            clock[offset_of!(RwlAwdlClock, windows) + offset_of!(RwlAwdlChannel, channel)]
        })
    };
    // The service's channels are the device's register's.
    let bits = [Channels::C44, Channels::C149].map(|c| u32::from(c.0));
    assert_eq!(bits, [RWL_AWDL_CHANNEL_44, RWL_AWDL_CHANNEL_149]);
    assert_eq!(u32::from(Channels::SOLO.0), RWL_AWDL_SOLO);
    // The guests here were told of 44.
    assert_eq!([6, 44, 149].map(clock_s), [Some(6), Some(44), None]);

    let path = &socket("plan");
    assert_eq!(plan_at(path), Plan::default(), "no service");
    let listener = std::os::unix::net::UnixListener::bind(path).unwrap();
    thread("test-air", move || {
        // One that ends at a question it doesn't know, and one that answers.
        drop(listener.accept());
        let _ = Hub::new(149, 0).listen(&listener);
    })
    .unwrap();
    assert_eq!(plan_at(path), Plan::default());
    assert_eq!(plan_at(path).channels, Channels::C149);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn a_reset_forgets_the_guest() {
    let hub = Hub::new(6, 0);
    let mut guest = Guest::on(&hub, 1);
    guest.turn_on(ONE);
    guest.event(RWL_AWDL_EVENT_CLOCK, |_| true);
    guest.awdl.request(&send(1, TWO, &elements(b"\x03\x03one")));
    guest.awdl.reset();
    assert!(guest.awdl.next_event(usize::MAX).is_none());
    assert!(guest.awdl.receive(usize::MAX).is_none());
    guest.events.clear();
    guest.turn_on(TWO);
}

#[test]
fn a_frame_left_out_is_counted_until_the_device_is_reset() {
    let counted = |guest: &Guest| {
        let state = guest.awdl.shared.state.lock();
        let now = state.left_out().into_iter().zip(state.before);
        now.filter(|((_, now), before)| now + before > 0)
            .map(|((what, now), before)| (what, now, before))
            .collect::<Vec<_>>()
    };
    let hub = Hub::new(6, 0);
    let mut guest = Guest::on(&hub, 1);
    let arp = [&TWO[..], &ONE[..], &[8, 6], &[0; 28]].concat();
    assert!(guest.awdl.send(&arp));
    let off = "the guest's frames while AWDL was off";
    assert_eq!(counted(&guest), [(off, 1, 0)]);
    guest.turn_on(ONE);
    assert!(guest.awdl.send(&arp));
    assert!(guest.awdl.send(&arp));
    let other = "the guest's frames that aren't plain IPv6";
    assert_eq!(counted(&guest), [(off, 0, 1), (other, 2, 0)]);
    guest.turn_on(TWO);
    assert_eq!(counted(&guest), [(off, 0, 1), (other, 0, 2)]);
    guest.awdl.reset();
    assert!(counted(&guest).is_empty());
}
