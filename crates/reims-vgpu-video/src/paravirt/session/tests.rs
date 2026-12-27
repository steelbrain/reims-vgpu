//! A host request's reply and what it lent, however late it comes, and the host's let-go of a
//! lent surface.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use super::*;
use crate::core::runtime::StdRuntime;
use crate::core::runtime::virtual_time::VirtualRuntime;

/// A link that keeps what the host sent on it.
#[derive(Default)]
struct Sent(Mutex<Vec<Vec<u8>>>);

impl Link for Sent {
    fn send(&self, message: &[u8]) -> bool {
        self.0.lock().push(message.to_vec());
        true
    }
}

/// A surface the guest lent, by its lend.
#[derive(Debug)]
struct Surface(u64);

impl LentSurface for Surface {
    fn id(&self) -> u64 {
        self.0
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn saved(&self) -> Vec<u8> {
        self.0.to_le_bytes().to_vec()
    }
}

/// A kind that says nothing of its messages but that they wait as most do.
struct Unlisted;

impl Arrivals for Unlisted {
    fn waits(&self, _: &Message<'_>) -> asks::Waits {
        asks::Waits::MOST
    }

    fn patience(&self) -> asks::Patience {
        asks::Patience::Short
    }
}

/// The `rels` boxes `sent` carried.
fn releases(sent: &Sent) -> Vec<Vec<u8>> {
    (sent.0.lock().iter())
        .filter(|message| message.get(4..8) == Some(b"rels".as_slice()))
        .cloned()
        .collect()
}

/// What tells a session's thread that something is ready reaches it in the order of the guest's
/// messages, and keeps no session: the thread ends with the session's handle though it is still
/// held, and a ring past that does nothing.
#[test]
fn a_ring_reaches_the_threads_queue_and_keeps_no_session() {
    let (said, heard) = channel();
    let runtime = StdRuntime::shared();
    let session = Session::start(
        GuestUuid([1; 16]),
        SessionKind::Decoder,
        Begin::default(),
        &runtime,
        Arc::new(Unlisted),
        None,
        move |shared, jobs| {
            said.send(Some(shared.ready())).unwrap();
            while let Ok(job) = jobs.recv() {
                assert!(matches!(job, Job::Ready));
                said.send(None).unwrap();
            }
        },
    )
    .expect("a session");
    // A guard against a hang alone, which a machine busy with a whole check does not reach.
    let within = Duration::from_secs(60);
    let ready = (heard.recv_timeout(within).unwrap()).expect("what to ring");
    ready.ring();
    assert!(heard.recv_timeout(within).unwrap().is_none());
    let ended = session.close();
    assert!(ended.wait_until(&*runtime, runtime.deadline_in(within)));
    ready.ring();
}

/// A reply that comes as its request's wait ends, after the wait gave up and before the request
/// stops waiting, is answered no more than a later one: the request fails, and the surface the
/// reply lent goes back, once.
#[test]
fn a_reply_that_comes_as_its_wait_ends_gives_back_what_it_lent_once() {
    let sent = Arc::new(Sent::default());
    let link: Arc<dyn Link> = Arc::clone(&sent) as Arc<dyn Link>;
    let shared = Shared::new(GuestUuid([1; 16]), Some(link));
    let (id, message) = shared.request_message(FourCc::new(*b"Dbuf"), |_| {});
    *shared.at_timeout.lock() = Some(Box::new(move |shared: &Shared| {
        shared.deliver_reply(id, &[], vec![Arc::new(Surface(7))]);
    }));
    let runtime = StdRuntime::shared();
    let answered = shared.request(
        &*runtime,
        id,
        &[],
        &message.finish(),
        Duration::from_millis(1),
    );
    assert_eq!(answered.err(), Some(status::PARAMETER));
    assert_eq!(releases(&sent), [surface_release(&[7])]);
}

/// Once the guest may have given up waiting for the end of its session, a decoder's or an
/// encoder's, nothing of the host's own goes to it, and a reply it waits for still does.
#[test]
fn nothing_goes_to_a_session_whose_end_the_guest_gave_up() {
    for end in [*b"dinv", *b"einv"] {
        let time = Arc::<VirtualRuntime>::default();
        let sent = Arc::new(Sent::default());
        let link: Arc<dyn Link> = Arc::clone(&sent) as Arc<dyn Link>;
        let mut shared = Shared::new(GuestUuid([1; 16]), Some(link));
        shared.asks = Asks::new(Arc::<VirtualRuntime>::clone(&time), false);
        let header = MessageHeader {
            message_type: FourCc::new(end),
            flags: MessageFlags::GUEST_EXPECTS_REPLY,
            guest_uuid: shared.uuid,
            reply_id: 7,
        };
        (shared.asks).note(&header, asks::Waits::MOST, Duration::ZERO);
        let (id, message) = shared.request_message(FourCc::new(*b"Demt"), |_| {});
        let message = message.finish();
        assert!(shared.send(&message));
        time.advance(Duration::from_millis(701));
        assert!(!shared.send(&message));
        let wait = Duration::from_secs(10);
        let answered = shared.request(&*time, id, &[], &message, wait);
        assert_eq!(answered.err(), Some(status::PARAMETER));
        shared.post_reply(&[1]);
        assert_eq!(*sent.0.lock(), [message, vec![1]]);
    }
}

/// A reply past its request's wait gives back what it lent, once.
#[test]
fn a_reply_past_its_wait_gives_back_what_it_lent_once() {
    let sent = Arc::new(Sent::default());
    let link: Arc<dyn Link> = Arc::clone(&sent) as Arc<dyn Link>;
    let shared = Shared::new(GuestUuid([1; 16]), Some(link));
    let (id, message) = shared.request_message(FourCc::new(*b"Dbuf"), |_| {});
    let runtime = StdRuntime::shared();
    let answered = shared.request(
        &*runtime,
        id,
        &[],
        &message.finish(),
        Duration::from_millis(1),
    );
    assert_eq!(answered.err(), Some(status::PARAMETER));
    shared.deliver_reply(id, &[], vec![Arc::new(Surface(8))]);
    assert_eq!(releases(&sent), [surface_release(&[8])]);
}

/// A reply that comes as its request's wait ends gets what its request left for a late reply,
/// before what it lent goes back.
#[test]
fn a_reply_that_comes_as_its_wait_ends_gets_what_its_request_left() {
    let sent = Arc::new(Sent::default());
    let link: Arc<dyn Link> = Arc::clone(&sent) as Arc<dyn Link>;
    let shared = Shared::new(GuestUuid([1; 16]), Some(link));
    let (id, message) = shared.request_message(FourCc::new(*b"Dbuf"), |_| {});
    *shared.at_timeout.lock() = Some(Box::new(move |shared: &Shared| {
        shared.deliver_reply(id, b"late", vec![Arc::new(Surface(9))]);
    }));
    let then: Late = Box::new(|shared: &Shared, reply: &GuestReply| {
        assert_eq!(reply.bytes, b"late");
        shared.send(b"then");
    });
    let runtime = StdRuntime::shared();
    let answered = shared.request_then(
        &*runtime,
        id,
        &[],
        &message.finish(),
        Duration::from_millis(1),
        Some(then),
    );
    assert_eq!(answered.err(), Some(NoReply::InTime));
    let sent = sent.0.lock();
    let after_request = &sent[1..];
    assert_eq!(after_request, [b"then".to_vec(), surface_release(&[9])]);
}

/// A surface the guest lent, which notes the host's let-go of it.
#[derive(Debug, Default)]
struct Noted(AtomicBool);

impl LentSurface for Noted {
    fn id(&self) -> u64 {
        5
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn saved(&self) -> Vec<u8> {
        self.id().to_le_bytes().to_vec()
    }

    fn letting_go(&self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

/// The host tells each surface it lets go of so, its `rels` sent or not, and no other
#[test]
fn a_surface_let_go_is_told_so_sent_or_not() {
    let sent = Arc::new(Sent::default());
    let link: Arc<dyn Link> = Arc::clone(&sent) as Arc<dyn Link>;
    let shared = Shared::new(GuestUuid([1; 16]), Some(link));
    let (gone, kept) = (Arc::new(Noted::default()), Arc::new(Noted::default()));
    shared.let_go(&[Arc::clone(&gone) as Arc<dyn LentSurface>]);
    assert!(gone.0.load(Ordering::SeqCst));
    assert!(!kept.0.load(Ordering::SeqCst));
    assert_eq!(releases(&sent), [surface_release(&[5])]);

    let unlinked = Shared::new(GuestUuid([2; 16]), None);
    let unsent = Arc::new(Noted::default());
    unlinked.let_go(&[Arc::clone(&unsent) as Arc<dyn LentSurface>]);
    assert!(unsent.0.load(Ordering::SeqCst), "with no link to send on");
}

/// A session that stands still waits for no reply, neither of a request already waiting nor of one
/// it sends from then on, and what each left for its late reply is kept for the reply the guest
/// gives once it goes on.
#[test]
fn a_session_that_stands_waits_for_no_reply_and_takes_each_late() {
    let sent = Arc::new(Sent::default());
    let link: Arc<dyn Link> = Arc::clone(&sent) as Arc<dyn Link>;
    let shared = Shared::new(GuestUuid([1; 16]), Some(link));
    let runtime = StdRuntime::shared();
    let asked = |kind: &[u8; 4]| {
        let (id, message) = shared.request_message(FourCc::new(*kind), |_| {});
        let then: Late = Box::new(|shared: &Shared, reply: &GuestReply| {
            shared.send(&reply.bytes);
        });
        let no_hang = Duration::from_secs(60);
        let message = message.finish();
        let answered = shared.request_then(&*runtime, id, &[], &message, no_hang, Some(then));
        assert_eq!(answered.err(), Some(NoReply::Standing));
        id
    };
    let waiting = std::thread::scope(|scope| {
        let waiting = scope.spawn(|| asked(b"Dbuf"));
        while shared.waiting.lock().is_empty() {
            std::thread::yield_now();
        }
        shared.standing.store(true, Ordering::SeqCst);
        shared.end_waits();
        waiting.join().unwrap()
    });
    let sent_since = asked(b"Dbuf");
    shared.standing.store(false, Ordering::SeqCst);
    for (id, lend) in [(waiting, 7), (sent_since, 8)] {
        shared.deliver_reply(id, b"late", vec![Arc::new(Surface(lend))]);
        let sent = sent.0.lock();
        assert_eq!(
            sent[sent.len() - 2..],
            [b"late".to_vec(), surface_release(&[lend])]
        );
    }
}
