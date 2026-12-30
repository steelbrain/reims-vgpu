//! A session whose thread is held for longer than the guest waits for a reply, and the guest's
//! ears after it.

use std::collections::{HashMap, VecDeque};

use super::saves::comes;
use super::*;
use crate::core::runtime::MonoTime;

/// How long the guest waits for the reply to most of its messages: macOS 14's, the shortest.
const GUEST_WAITS: Duration = Duration::from_secs(1);
/// How long a decoder is held at a picture: past [`GUEST_WAITS`], and short of the 10 s the guest
/// has for a request of the host's.
const SLOW: Duration = Duration::from_secs(3);
/// How long in real time the process listens for the host's next message at a time.
const LISTENS: Duration = Duration::from_millis(10);

/// A process of the guest's, which reads the host's messages as the guest's VideoToolbox does: a
/// message wakes its reader only where it comes to an empty queue; the reader then takes each in
/// turn, but stops at a reply it can't place, with those behind it left in the queue.
struct Process<'a> {
    /// The guest, on the host it runs on now.
    guest: &'a Guest,
    time: &'a VirtualRuntime,
    queue: VecDeque<Vec<u8>>,
    /// The messages it waits for replies of, by identifier, and since when.
    waits: HashMap<u64, (FourCc, MonoTime)>,
    /// The kinds of those it gave up.
    gave_up: Vec<FourCc>,
    /// The reply it could not place, at which its reader stopped.
    unplaced: Option<(FourCc, u64)>,
    /// The frames that came to it landed.
    landed: Vec<i64>,
    /// Whether it lends each buffer as it is asked for one, and the asks it has not answered.
    lends: bool,
    asked: Vec<MessageHeader>,
    /// How many buffers it lent, and how many of their surfaces came back.
    lent: u8,
    given_back: usize,
}

impl<'a> Process<'a> {
    fn new(guest: &'a Guest, time: &'a VirtualRuntime) -> Self {
        Self {
            guest,
            time,
            queue: VecDeque::new(),
            waits: HashMap::new(),
            gave_up: Vec::new(),
            unplaced: None,
            landed: Vec::new(),
            lends: true,
            asked: Vec::new(),
            lent: 0,
            given_back: 0,
        }
    }

    /// The VM is saved once its session stands still, and goes on on `next`: what the host had sent
    /// by then is in the guest's memory, unread. `held`: the picture its decoder is held at, which
    /// it ends first.
    fn saved(&mut self, held: Option<&Held>, next: &'a Guest) {
        self.guest.host.stand();
        if let Some(held) = held {
            held.release.send(()).unwrap();
        }
        let sent = &self.guest.sent;
        let host = &self.guest.host;
        assert!(comes(|| host.sessions_at_work() == 0));
        let saved = host.saved().expect("a session a save can write");
        let woken = self.queue.is_empty();
        self.queue.extend(sent.try_iter());
        next.go_on_from(&saved);
        self.guest = next;
        if woken {
            self.reads();
        }
    }

    /// Lends a buffer for `ask`.
    fn lend(&mut self, ask: &MessageHeader) {
        self.lent += 1;
        let buffer = (GuestUuid([self.lent; 16]), u64::from(self.lent));
        self.guest.answer(ask, 0, Some(buffer));
    }

    fn waits_for(&mut self, kind: &[u8; 4], id: u64) {
        (self.waits).insert(id, (FourCc::new(*kind), self.time.now()));
    }

    /// Sends frame `frame`, asynchronous.
    fn sends_frame(&mut self, frame: i64) {
        self.waits_for(b"dfrm", 100 + frame as u64);
        let sample = one_sample(&SAMPLE, None, false);
        self.guest.frame(frame, DECODE_ASYNCHRONOUSLY, &sample);
    }

    fn sends(&mut self, kind: &[u8; 4], id: u64, fill: impl FnOnce(&mut MessageWriter)) {
        self.waits_for(kind, id);
        let flags = MessageFlags::GUEST_EXPECTS_REPLY;
        self.guest.send(kind, flags, id, Vec::new(), fill);
    }

    /// Sends two frames, the first of which holds its decoder at `held` and both of which are
    /// answered, and the end of the session behind them.
    fn ends_behind_two_frames(&mut self, held: &Held) {
        self.sends_frame(0);
        self.hears(|process| process.waits.is_empty());
        held.entered.recv_timeout(NO_HANG).expect("a decode held");
        self.sends_frame(1);
        self.passes(Duration::from_millis(400));
        self.hears(|process| process.waits.is_empty());
        self.sends(b"dinv", 7, |_| {});
    }

    /// Asks for the end of its frames, which the session's thread answers behind all it had to do:
    /// that answer is the next the host sends it. A `rels` is the kext's.
    fn hears_first_of_what_it_sends_now(&mut self) {
        self.sends(b"dfin", 8, |_| {});
        let mut sent = std::iter::repeat_with(|| self.guest.next());
        let next = sent.find_map(|message| read_header(&message, 0).ok());
        let next = next.unwrap();
        assert_eq!(
            (next.message_type, next.reply_id),
            (FourCc::new(*b"dfin"), 8)
        );
    }

    /// Lets `time` pass, and gives up the replies that have not come in it.
    fn passes(&mut self, time: Duration) {
        self.time.advance(time);
        let now = self.time.now();
        let late = |since: MonoTime| now.saturating_duration_since(since) > GUEST_WAITS;
        let mut late: Vec<u64> = (self.waits.iter())
            .filter(|(_, (_, since))| late(*since))
            .map(|(id, _)| *id)
            .collect();
        late.sort_unstable();
        for id in late {
            let (kind, _) = self.waits.remove(&id).unwrap();
            self.gave_up.push(kind);
        }
    }

    /// Hears the host until `heard`: each frame that landed is taken, and each buffer asked for lent
    /// where it `lends`.
    fn hears(&mut self, heard: impl Fn(&Self) -> bool) {
        let began = StdRuntime.now();
        while !heard(self) {
            assert!(
                StdRuntime.elapsed_since(began) < NO_HANG,
                "unheard: landed {:?}, waits for {:?}, gave up {:?}, with {} unread behind the \
                 reply {:?}",
                self.landed,
                self.waits,
                self.gave_up,
                self.queue.len(),
                self.unplaced
            );
            while let Ok(message) = self.guest.sent.recv_timeout(LISTENS) {
                let woken = self.queue.is_empty();
                self.queue.push_back(message);
                self.queue.extend(self.guest.sent.try_iter());
                if woken {
                    self.reads();
                }
            }
        }
    }

    fn reads(&mut self) {
        while let Some(message) = self.queue.pop_front() {
            // A `rels` is the kext's.
            let Ok(header) = read_header(&message, 0) else {
                self.given_back += (message.len() - 8) / 8;
                continue;
            };
            if header.flags.contains(MessageFlags::REPLY_TO_GUEST) {
                if self.waits.remove(&header.reply_id).is_none() {
                    self.unplaced = Some((header.message_type, header.reply_id));
                    return;
                }
                continue;
            }
            let read = Message::parse(&message).unwrap();
            let frame = read.s64(names::FRAME).unwrap();
            match &header.message_type.to_be_bytes() {
                b"Dbuf" if self.lends => self.lend(&header),
                b"Dbuf" => self.asked.push(header),
                b"Demt" => {
                    assert_eq!(status_of(&message), Some(0));
                    self.landed.extend(frame);
                    self.guest.answer(&header, 0, None);
                }
                _ => {}
            }
        }
    }
}

/// A guest whose decoders hold each picture, on virtual time, with no session yet, on a host that
/// keeps what a save writes.
fn unopened() -> (Guest, Arc<VirtualRuntime>, Held) {
    let time = Arc::<VirtualRuntime>::default();
    let (guest, held) = unopened_on(&time);
    (guest, time, held)
}

fn unopened_on(time: &Arc<VirtualRuntime>) -> (Guest, Held) {
    let (gate, held) = gate();
    let guest = Guest::unopened(
        Codec::H264,
        Ok(Decoded::Landed(LandedBy::Hardware)),
        None,
        |fake| Arc::new(fake),
        None,
        Some(gate),
        Arc::clone(time),
    );
    guest.host.keep_for_save();
    (guest, held)
}

/// [`unopened`], its session started.
fn started() -> (Guest, Arc<VirtualRuntime>, Held) {
    let (guest, time, held) = unopened();
    guest.open();
    guest.starts();
    (guest, time, held)
}

impl Guest {
    fn starts(&self) {
        self.start(&avcc(&SPS, 4));
        self.next_of(b"Dpba");
        self.next_of(b"dsta");
    }
}

/// A decoder that takes 3 s over a picture, as one that decodes a stream again after a load, or
/// one on a busy host, costs the guest neither a frame nor its ears: the frame behind it and a
/// question of a property are answered while the guest waits for them, and the end of the frames
/// asked for, which can't be, is not answered once the guest gave it up.
///
/// Named mistake (a macOS 26 guest, 12-27): each was answered as the picture was done. The guest
/// read no further than the first of the replies it had given up, and the video stood still for
/// good.
#[test]
fn a_slow_picture_leaves_the_guest_its_frames_and_its_ears() {
    let (guest, time, held) = started();
    let mut process = Process::new(&guest, &time);
    process.sends_frame(0);
    process.hears(|process| process.waits.is_empty());
    held.entered.recv_timeout(NO_HANG).expect("a decode held");

    process.sends_frame(1);
    process.sends(b"dcop", 6, |m| {
        m.property_list(names::PROPERTY_KEY, Some(&Value::string(REAL_TIME)));
    });
    process.passes(Duration::from_millis(400));
    process.hears(|process| process.waits.is_empty());
    process.sends(b"dfin", 7, |_| {});
    process.passes(SLOW);
    process.sends_frame(2);
    for _ in 0..3 {
        held.release.send(()).unwrap();
    }
    // The last surface goes back behind the last picture, by when the thread may lose its processor.
    process.hears(|process| process.waits.is_empty() && process.given_back == 3);
    assert_eq!(process.landed, [0, 1, 2]);
    assert_eq!(process.gave_up, [FourCc::new(*b"dfin")]);
    assert!(guest.quiet());
}

/// A guest that ends its session while a picture is slow, as a page closed on a busy host does, and
/// gives up waiting for that, hears nothing more of the session's frames: it forgot the session, and
/// its reader stops at a message for one it doesn't know as at a late reply.
///
/// Named mistake (12-27): each frame of the ended session went to the guest as its picture was
/// done, and no other video of its process would have played.
#[test]
fn an_end_the_guest_gave_up_is_the_last_it_hears_of() {
    let (guest, time, held) = started();
    let mut process = Process::new(&guest, &time);
    process.ends_behind_two_frames(&held);
    process.passes(SLOW);
    assert_eq!(process.gave_up, [FourCc::new(*b"dinv")]);
    for _ in 0..2 {
        held.release.send(()).unwrap();
    }
    process.hears_first_of_what_it_sends_now();
}

/// So does a guest whose VM is saved while it waits for that end, though the save doesn't write how
/// long it had waited.
#[test]
fn an_end_a_save_came_into_is_the_last_the_guest_hears_of() {
    let (guest, time, held) = started();
    let (loaded, _decodes) = unopened_on(&time);
    let mut process = Process::new(&guest, &time);
    process.ends_behind_two_frames(&held);
    process.passes(Duration::from_millis(900));
    process.saved(Some(&held), &loaded);
    process.passes(Duration::from_millis(200));
    assert_eq!(process.gave_up, [FourCc::new(*b"dinv")]);
    process.hears_first_of_what_it_sends_now();
}

/// A frame answered while the one before it was slow is not answered again by the session a save
/// made of it goes on in, and one that had waited for its reply as the VM was saved has it as the
/// session goes on, before any other frame is done.
#[test]
fn a_save_keeps_which_frames_were_answered() {
    let (guest, time, held) = started();
    let frame = |guest: &Guest, frame, nal| {
        let sample = one_sample(&[0, 0, 0, 2, nal, 0x80 + frame as u8], None, false);
        guest.frame(frame, DECODE_ASYNCHRONOUSLY, &sample);
    };
    frame(&guest, 0, 0x65);
    let (dbuf, _) = guest.next_of(b"Dbuf");
    guest.answer(&dbuf, 0, Some((GuestUuid([7; 16]), 7)));
    guest.next_of(b"dfrm");
    held.entered.recv_timeout(NO_HANG).expect("a decode held");
    frame(&guest, 1, 0x41);
    time.advance(Duration::from_millis(400));
    let (first, _) = guest.next_of(b"dfrm");
    assert_eq!(first.reply_id, 101);
    frame(&guest, 2, 0x41);
    guest.host.stand();
    held.release.send(()).unwrap();
    guest.next_of(b"Demt");
    guest.next();
    assert!(comes(|| guest.host.sessions_at_work() == 0));
    // However long the save takes, the guest's waits stand still with it.
    time.advance(SLOW);
    let saved = guest.host.saved().expect("a session a save can write");

    let (loaded, _time, held) = unopened();
    loaded.go_on_from(&saved);
    let heard = [loaded.next(), loaded.next()].map(|message| {
        let header = read_header(&message, 0).unwrap();
        (header.message_type, header)
    });
    let of = |kind: &[u8; 4]| {
        let kind = FourCc::new(*kind);
        (heard.iter().find(|(found, _)| *found == kind)).map(|(_, header)| *header)
    };
    assert_eq!(of(b"dfrm").expect("frame 2's reply").reply_id, 102);
    let surface = Some((GuestUuid([8; 16]), 8));
    loaded.answer(&of(b"Dbuf").expect("frame 1's ask"), 0, surface);
    // The IDR picture again, and frames 1 and 2.
    for _ in 0..3 {
        held.release.send(()).unwrap();
    }
    let (demt, _) = loaded.next_of(b"Demt");
    loaded.answer(&demt, 0, None);
    assert_eq!(loaded.next(), surface_release(&[8]));
    let (dbuf, _) = loaded.next_of(b"Dbuf");
    loaded.answer(&dbuf, 0, surface);
    let (demt, _) = loaded.next_of(b"Demt");
    loaded.answer(&demt, 0, None);
    assert_eq!(loaded.next(), surface_release(&[8]));
    assert!(loaded.quiet(), "no frame is answered twice");
}

/// When the guest answers the ask for a buffer that a save finds the session at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lends {
    /// Before the save, whose session is at the frame's decode.
    Before,
    /// After it, ahead of the ask for another of the session the save made.
    After,
    /// Once it has lent the buffer that was asked for again.
    Last,
}

/// Three saves, each while the session has been at one frame for 1.2 s, with another frame and a
/// question of a property behind it answered meanwhile and a third frame just sent, cost the guest
/// no frame and leave it its ears, in whatever order it lends the buffers it is asked for.
#[test]
fn saves_close_behind_each_other_leave_the_guest_its_frames_and_its_ears() {
    const ORDERS: [Lends; 3] = [Lends::Before, Lends::After, Lends::Last];
    for order in 0..27 {
        let order = [order / 9, order / 3 % 3, order % 3].map(|at: usize| ORDERS[at]);
        let time = Arc::<VirtualRuntime>::default();
        let vms = [(); 4].map(|()| unopened_on(&time));
        vms[0].0.open();
        vms[0].0.starts();
        let mut process = Process::new(&vms[0].0, &time);
        process.lends = false;
        process.sends_frame(0);
        let mut last = Vec::new();
        let (mut sent, mut question) = (1, 6);
        for ((_, held), ((next, _), lends)) in vms.iter().zip(vms[1..].iter().zip(order)) {
            // The frame sent last before a save has waited for 0.8 s, and is answered as the
            // session goes on, by a thread of its own, which the clock is not to run ahead of.
            let answered = |process: &Process<'_>| sent == 1 || process.waits.is_empty();
            process.hears(|process| process.asked.len() == 1 && answered(process));
            let ask = process.asked.pop().unwrap();
            let decodes = (lends == Lends::Before).then_some(held);
            if let Some(held) = decodes {
                process.lend(&ask);
                held.entered.recv_timeout(NO_HANG).expect("a decode held");
            }
            process.sends_frame(sent);
            process.sends(b"dcop", question, |m| {
                m.property_list(names::PROPERTY_KEY, Some(&Value::string(REAL_TIME)));
            });
            process.passes(Duration::from_millis(400));
            process.hears(|process| process.waits.is_empty());
            process.sends_frame(sent + 1);
            process.passes(Duration::from_millis(800));
            process.saved(decodes, next);
            for ask in std::mem::take(&mut last) {
                process.lend(&ask);
            }
            match lends {
                Lends::Before => {}
                Lends::After => process.lend(&ask),
                Lends::Last => last.push(ask),
            }
            (sent, question) = (sent + 2, question + 1);
        }
        for _ in 0..100 {
            vms[3].1.release.send(()).unwrap();
        }
        process.lends = true;
        for ask in std::mem::take(&mut process.asked).into_iter().chain(last) {
            process.lend(&ask);
        }
        process.hears(|process| process.waits.is_empty() && process.landed.len() == 7);
        assert_eq!(process.landed, [0, 1, 2, 3, 4, 5, 6], "{order:?}");
        assert_eq!(process.gave_up, [], "{order:?}");
        assert!(process.queue.is_empty(), "{order:?}");
    }
}

/// A synchronous frame's reply comes for as long as the guest waits for it, and no longer: 1 s on
/// macOS 14, as for any other message, and 10 s after it, which a save remembers.
#[test]
fn a_slow_synchronous_frame_is_answered_as_long_as_its_guest_waits() {
    for (version, loads, answered) in [
        (3, false, false),
        (3, true, false),
        (4, true, true),
        (6, false, true),
    ] {
        let (mut guest, time, mut held) = unopened();
        guest.open_as(version);
        guest.starts();
        if loads {
            guest.stand();
            let saved = guest.host.saved().unwrap();
            let next = unopened_on(&time);
            next.0.go_on_from(&saved);
            (guest, held) = next;
        }
        guest.frame(0, 0, &one_sample(&SAMPLE, None, false));
        let (dbuf, _) = guest.next_of(b"Dbuf");
        guest.answer(&dbuf, 0, Some((GuestUuid([7; 16]), 7)));
        held.entered.recv_timeout(NO_HANG).expect("a decode held");
        time.advance(SLOW);
        held.release.send(()).unwrap();
        let (demt, _) = guest.next_of(b"Demt");
        guest.answer(&demt, 0, None);
        assert_eq!(guest.next(), surface_release(&[7]));
        if answered {
            let (reply, _) = guest.next_of(b"dfrm");
            assert_eq!(reply.reply_id, 100);
        }
        assert!(guest.quiet(), "protocol {version}");
    }
}
