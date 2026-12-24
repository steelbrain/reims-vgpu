//! A service with a made-up air in place of a radio ([`crate::service`]): each stream that
//! connects is a radio on it, all on channel 6 in every slot. Two guests on one computer meet over
//! it with no radio of the host's touched. The proof boots' and the tests'.

use std::collections::BTreeMap;
use std::io::{self, Read, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::sync::Arc;
use std::time::Duration;

use parking_lot::Mutex;

use crate::Address;
use crate::air::{Air, is_from};
use crate::end::Send;
use crate::sequence::Slots;
use crate::service::{Inbox, Order, Report};
use crate::template::Served;

/// What each radio serves.
pub const SERVED: Served = Served {
    channel: 6,
    slots: Slots::ALL,
};
/// The signal each frame is heard with, a node's in the same room.
const SIGNAL: i8 = -40;
/// How long a guest's process may leave its stream unread before it is let go of.
const UNREAD: Duration = Duration::from_millis(500);

/// What passed so far.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Passed {
    /// Frames sent.
    pub sent: u64,
    /// Those of them that no node heard, or that were lost.
    pub unheard: u64,
}

#[derive(Default)]
struct State {
    air: Air,
    streams: BTreeMap<u32, UnixStream>,
    addresses: BTreeMap<u32, Address>,
    passed: Passed,
}

/// The service.
#[derive(Clone, Default)]
pub struct Hub(Arc<Mutex<State>>);

impl Hub {
    /// A service whose air loses one frame in `lose_one_in`, or none where that is 0.
    pub fn new(lose_one_in: u32) -> Hub {
        let hub = Hub::default();
        hub.0.lock().air = Air::new(0, lose_one_in);
        hub
    }

    /// What passed so far.
    pub fn passed(&self) -> Passed {
        self.0.lock().passed
    }

    /// Serves each stream that connects, a thread each, until the listener fails.
    ///
    /// # Errors
    /// The listener's own, or the host's where it starts no thread.
    pub fn listen(&self, listener: &UnixListener) -> io::Result<()> {
        for number in 1.. {
            let (stream, _) = listener.accept()?;
            let hub = self.clone();
            #[allow(
                clippy::disallowed_types,
                reason = "a thread of the made-up air's, which calls no driver"
            )]
            std::thread::Builder::new()
                .name("reims-vgpu.awdl-air".into())
                .spawn(move || hub.serve(number, stream))?;
        }
        Ok(())
    }

    /// Serves one stream until it ends.
    pub fn serve(&self, number: u32, mut stream: UnixStream) {
        // Its end, whatever the cause, takes the radio off the air.
        let _ = self.talk(number, &mut stream);
        let mut s = self.0.lock();
        s.air.leave(number);
        s.streams.remove(&number);
        s.addresses.remove(&number);
    }

    fn talk(&self, number: u32, stream: &mut UnixStream) -> io::Result<()> {
        stream.set_write_timeout(Some(UNREAD))?;
        self.0.lock().streams.insert(number, stream.try_clone()?);
        let mut inbox = Inbox::default();
        let mut buffer = [0; 4096];
        loop {
            let len = stream.read(&mut buffer)?;
            if len == 0 {
                return Ok(());
            }
            inbox.take(buffer.get(..len).unwrap_or_default());
            while let Some(message) = inbox.message().map_err(|_| io::ErrorKind::InvalidData)? {
                let order = Order::read(&message).ok_or(io::ErrorKind::InvalidData)?;
                self.0.lock().order(number, order);
            }
        }
    }
}

impl State {
    /// Tells one guest's process, and lets go of one that doesn't read: its stream's own thread
    /// then ends.
    fn tell(&mut self, number: u32, report: &Report) {
        if let Some(stream) = self.streams.get_mut(&number)
            && stream.write_all(&report.bytes()).is_err()
        {
            let _ = stream.shutdown(std::net::Shutdown::Both);
            self.streams.remove(&number);
        }
    }

    fn order(&mut self, number: u32, order: Order) {
        match order {
            Order::Join(address) => {
                let joined =
                    address.is_one_node() && self.air.join(number, SERVED.channel, address);
                if joined {
                    self.addresses.insert(number, address);
                    self.tell(number, &Report::Joined(SERVED));
                } else {
                    self.tell(number, &Report::Refused);
                }
            }
            Order::Send {
                number: frame,
                one,
                bytes,
            } => {
                let own = self.addresses.get(&number);
                let ours = own.is_some_and(|a| is_from(&bytes, *a));
                let to = bytes
                    .get(4..10)
                    .and_then(|a| a.try_into().ok())
                    .map(Address);
                let send = Send {
                    number: frame,
                    one: to.filter(|_| one),
                    bytes,
                };
                let heard = ours && self.air.send(number, &send, 0);
                self.passed.sent = self.passed.sent.saturating_add(1);
                if !heard {
                    self.passed.unheard = self.passed.unheard.saturating_add(1);
                }
                let others: Vec<u32> = self.addresses.keys().copied().collect();
                for other in others {
                    while let Some((_, bytes)) = self.air.hear(other, 0) {
                        let heard = Report::Heard {
                            ago: 0,
                            exact: true,
                            signal: Some(SIGNAL),
                            bytes,
                        };
                        self.tell(other, &heard);
                    }
                }
                let sent = Report::Sent {
                    number: frame,
                    heard,
                };
                self.tell(number, &sent);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::write_data;

    /// A guest's process on the hub, joined at `address`.
    struct Guest {
        stream: UnixStream,
        inbox: Inbox,
    }

    impl Guest {
        fn new(hub: &Hub, number: u32) -> Guest {
            let (ours, its) = UnixStream::pair().unwrap();
            ours.set_read_timeout(Some(Duration::from_secs(10)))
                .unwrap();
            let hub = hub.clone();
            #[allow(
                clippy::disallowed_types,
                reason = "a test's thread, which calls no driver"
            )]
            std::thread::Builder::new()
                .spawn(move || hub.serve(number, its))
                .unwrap();
            Guest {
                stream: ours,
                inbox: Inbox::default(),
            }
        }

        fn say(&mut self, order: &Order) {
            self.stream.write_all(&order.bytes()).unwrap();
        }

        fn hear(&mut self) -> Option<Report> {
            loop {
                if let Some(m) = self.inbox.message().unwrap() {
                    return Report::read(&m);
                }
                let mut b = [0; 512];
                match self.stream.read(&mut b).unwrap() {
                    0 => return None,
                    n => self.inbox.take(&b[..n]),
                }
            }
        }
    }

    fn node(n: u8) -> Address {
        Address([2, 0, 0, 0, 0, n])
    }

    #[test]
    fn a_frame_goes_from_one_process_to_the_other() {
        let hub = Hub::new(0);
        let (mut a, mut b) = (Guest::new(&hub, 1), Guest::new(&hub, 2));
        a.say(&Order::Join(node(1)));
        assert_eq!(a.hear(), Some(Report::Joined(SERVED)));
        b.say(&Order::Join(node(1)));
        assert_eq!(b.hear(), Some(Report::Refused), "the address is taken");
        b.say(&Order::Join(node(2)));
        assert_eq!(b.hear(), Some(Report::Joined(SERVED)));
        let bytes = write_data(node(2), node(1), 0, &[0x60; 40]);
        let send = |number, bytes: &[u8]| Order::Send {
            number,
            one: true,
            bytes: bytes.to_vec(),
        };
        a.say(&send(5, &bytes));
        let heard = Report::Heard {
            ago: 0,
            exact: true,
            signal: Some(SIGNAL),
            bytes: bytes.clone(),
        };
        assert_eq!(b.hear(), Some(heard));
        let sent = |number, heard| Some(Report::Sent { number, heard });
        assert_eq!(a.hear(), sent(5, true));
        // From an address that isn't its own.
        b.say(&send(6, &bytes));
        assert_eq!(b.hear(), sent(6, false));
        assert_eq!(
            hub.passed(),
            Passed {
                sent: 2,
                unheard: 1
            }
        );
    }

    #[test]
    fn a_process_that_ends_or_says_nonsense_leaves_the_air() {
        let hub = Hub::new(0);
        let mut a = Guest::new(&hub, 1);
        a.say(&Order::Join(node(1)));
        a.hear();
        a.stream.write_all(&[0; 4]).unwrap();
        assert_eq!(a.hear(), None);
        let mut b = Guest::new(&hub, 2);
        b.say(&Order::Join(node(1)));
        assert_eq!(
            b.hear(),
            Some(Report::Joined(SERVED)),
            "its address is free"
        );
    }
}
