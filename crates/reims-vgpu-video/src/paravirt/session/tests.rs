//! A host request's reply and what it lent, however late it comes.

use std::sync::Arc;
use std::time::Duration;

use super::*;
use crate::core::runtime::StdRuntime;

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
}

/// The `rels` boxes `sent` carried.
fn releases(sent: &Sent) -> Vec<Vec<u8>> {
    (sent.0.lock().iter())
        .filter(|message| message.get(4..8) == Some(b"rels".as_slice()))
        .cloned()
        .collect()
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
