//! A service with a made-up air in place of a radio ([`crate::service`]): each stream that
//! connects is a radio on it, all on one channel in every slot. Two guests on one computer meet over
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
use crate::frame::copy_for;
use crate::sequence::Slots;
use crate::service::{Channels, Inbox, Order, Plan, Report};
use crate::template::Served;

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

struct State {
    air: Air,
    /// The channel every radio is on.
    channel: u8,
    /// What a guest is told to plan for.
    plan: Plan,
    /// Whether data for a group goes to each node by its own address.
    copies: bool,
    streams: BTreeMap<u32, UnixStream>,
    addresses: BTreeMap<u32, Address>,
    passed: Passed,
}

/// The service.
#[derive(Clone)]
pub struct Hub(Arc<Mutex<State>>);

impl Hub {
    /// A service with each radio on `channel`, whose air loses one frame in `lose_one_in`, or none
    /// where that is 0.
    pub fn new(channel: u8, lose_one_in: u32) -> Hub {
        Hub(Arc::new(Mutex::new(State {
            air: Air::new(0, lose_one_in),
            channel,
            plan: Plan {
                channels: Channels::of(channel),
                ..Plan::default()
            },
            copies: false,
            streams: BTreeMap::new(),
            addresses: BTreeMap::new(),
            passed: Passed::default(),
        })))
    }

    /// Has the guests that start from now on told that the radios hear 802.11n and, in the 5 GHz
    /// band, 802.11ac: each with two streams in 20 MHz, as many cards do.
    pub fn hears_more(&self) {
        let mut state = self.0.lock();
        // LDPC and the short guard interval, no saving of power, and the rates of two streams.
        state.plan.ht[..5].copy_from_slice(&[0x2d, 0, 0, 0xff, 0xff]);
        if state.channel != 6 {
            // LDPC, and for each way the rates 0 to 8 of two streams.
            state.plan.vht = [0x10, 0, 0, 0, 0xf5, 0xff, 0, 0, 0xf5, 0xff, 0, 0];
        }
    }

    /// Has data for a group go to each node as a copy for it alone, as the service of a host's own
    /// card sends it.
    pub fn copies(&self) {
        self.0.lock().copies = true;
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
            Order::Can => {
                let says = "This is the made-up air, which every computer can have.";
                self.tell(number, &Report::Can(true, says.into()));
            }
            Order::Which => {
                let plan = self.plan;
                self.tell(number, &Report::May(plan));
            }
            // A guest that doesn't plan for the channel would meet no one there.
            Order::Join(_, channels) if !channels.has(self.channel) => {
                self.tell(number, &Report::Busy);
            }
            Order::Join(address, _) => {
                if address.is_one_node() && self.air.join(number, self.channel, address) {
                    self.addresses.insert(number, address);
                    let slots = Slots::ALL;
                    let channel = self.channel;
                    self.tell(number, &Report::Joined(Served { channel, slots }));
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
                let mut sends = vec![Send {
                    number: frame,
                    one: to.filter(|_| one),
                    bytes,
                }];
                if self.copies {
                    let others = self.addresses.iter().filter(|(n, _)| **n != number);
                    let copies = others.filter_map(|(_, a)| {
                        Some(Send {
                            number: frame,
                            one: Some(*a),
                            bytes: copy_for(&sends.first()?.bytes, *a)?,
                        })
                    });
                    let copies: Vec<_> = copies.collect();
                    if !copies.is_empty() {
                        sends = copies;
                    }
                }
                let mut heard = false;
                for send in &sends {
                    heard |= ours && self.air.send(number, send, 0);
                }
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

    const SERVED: Served = Served {
        channel: 44,
        slots: Slots::ALL,
    };

    /// A guest's process on the hub.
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
        let hub = Hub::new(44, 0);
        let (mut a, mut b) = (Guest::new(&hub, 1), Guest::new(&hub, 2));
        a.say(&Order::Join(node(1), Channels::ALL));
        assert_eq!(a.hear(), Some(Report::Joined(SERVED)));
        b.say(&Order::Join(node(1), Channels::ALL));
        assert_eq!(b.hear(), Some(Report::Refused), "the address is taken");
        b.say(&Order::Join(node(2), Channels::ALL));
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
    fn data_for_a_group_goes_to_each_guest_by_its_own_address() {
        let hub = Hub::new(44, 0);
        hub.copies();
        let mut all: Vec<_> = (1..=3).map(|n| Guest::new(&hub, n)).collect();
        for (guest, n) in all.iter_mut().zip(1..) {
            guest.say(&Order::Join(node(n), Channels::ALL));
            assert_eq!(guest.hear(), Some(Report::Joined(SERVED)));
        }
        let group = Address([0x33, 0x33, 0, 0, 0, 0xfb]);
        let to = |to| write_data(to, node(1), 0, &[0x60; 40]);
        all[0].say(&Order::Send {
            number: 7,
            one: false,
            bytes: to(group),
        });
        let sent = Report::Sent {
            number: 7,
            heard: true,
        };
        assert_eq!(all[0].hear(), Some(sent));
        for (guest, n) in all.iter_mut().zip(1..).skip(1) {
            // Each hears the others' too, as a radio would, and leaves them.
            let copy = to(node(n));
            let mut heard = (0..2).filter_map(|_| guest.hear());
            assert!(heard.any(|r| matches!(r, Report::Heard { bytes, .. } if bytes == copy)));
        }
    }

    #[test]
    fn a_guest_is_told_the_radio_s_channel_and_is_on_none_it_does_not_know() {
        for channel in [6, 44, 149] {
            let mut a = Guest::new(&Hub::new(channel, 0), 1);
            a.say(&Order::Which);
            let told = Plan {
                channels: Channels::of(channel),
                ..Plan::default()
            };
            assert_eq!(a.hear(), Some(Report::May(told)));
        }
        let hub = Hub::new(6, 0);
        hub.hears_more();
        let mut a = Guest::new(&hub, 1);
        a.say(&Order::Which);
        let Some(Report::May(Plan { ht, vht, .. })) = a.hear() else {
            panic!("no plan");
        };
        assert_eq!((ht[3], ht[4], vht), (0xff, 0xff, [0; 12]));
        let hub = Hub::new(44, 0);
        let mut a = Guest::new(&hub, 1);
        a.say(&Order::Join(node(1), Channels::C149));
        assert_eq!(a.hear(), Some(Report::Busy));
        a.say(&Order::Join(node(1), Channels::C44));
        assert_eq!(a.hear(), Some(Report::Joined(SERVED)));
    }

    #[test]
    fn a_process_that_ends_or_says_nonsense_leaves_the_air() {
        let hub = Hub::new(44, 0);
        let mut a = Guest::new(&hub, 1);
        a.say(&Order::Join(node(1), Channels::ALL));
        a.hear();
        a.stream.write_all(&[0; 4]).unwrap();
        assert_eq!(a.hear(), None);
        let mut b = Guest::new(&hub, 2);
        b.say(&Order::Join(node(1), Channels::ALL));
        assert_eq!(
            b.hear(),
            Some(Report::Joined(SERVED)),
            "its address is free"
        );
    }
}
