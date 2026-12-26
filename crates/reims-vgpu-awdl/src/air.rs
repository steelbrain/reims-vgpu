//! A made-up air: what one radio sends, every other radio on its channel hears, after a while, but
//! for the frames it loses. It stands in for real radios in tests, and between guests on one
//! computer.

use std::collections::{BTreeMap, VecDeque};

use crate::bytes::{Address, Reader};
use crate::end::Send;

/// The most radios on it: more than the guests one computer runs.
pub const MOST_RADIOS: usize = 16;
/// The most frames on their way to one radio.
const MOST_ON_THE_WAY: usize = 256;

/// One radio.
#[derive(Clone, Debug)]
struct Radio {
    channel: u8,
    /// The address it acknowledges frames for.
    address: Address,
    /// What it will hear, and when.
    coming: VecDeque<(u64, Vec<u8>)>,
}

/// The air between some radios, each by the number its caller gives it.
#[derive(Clone, Debug, Default)]
pub struct Air {
    radios: BTreeMap<u32, Radio>,
    delay: u64,
    lose_one_in: u32,
    sent: u32,
}

impl Air {
    /// An air on which a frame is on its way for `delay` microseconds, and one frame of every
    /// `lose_one_in` is lost, or none where that is 0.
    pub fn new(delay: u64, lose_one_in: u32) -> Air {
        Air {
            delay,
            lose_one_in,
            ..Air::default()
        }
    }

    /// Puts a radio on `channel`, for a node at `address`, on the air, or moves it there. False
    /// where there is no room for it, or another radio has that address.
    pub fn join(&mut self, radio: u32, channel: u8, address: Address) -> bool {
        let others = |(n, r): (&u32, &Radio)| *n != radio && r.address == address;
        if self.radios.iter().any(others) {
            return false;
        }
        let is_new = !self.radios.contains_key(&radio);
        if is_new && self.radios.len() >= MOST_RADIOS {
            return false;
        }
        let coming = VecDeque::new();
        self.radios.insert(
            radio,
            Radio {
                channel,
                address,
                coming,
            },
        );
        true
    }

    /// The channel a radio is on, where it is on the air.
    pub fn channel(&self, radio: u32) -> Option<u8> {
        self.radios.get(&radio).map(|r| r.channel)
    }

    /// Takes a radio off the air.
    pub fn leave(&mut self, radio: u32) {
        self.radios.remove(&radio);
    }

    /// Sends a radio's frame at `now`, and says whether it was heard: by the node it is for, or,
    /// for a group, always, as no one acknowledges those.
    pub fn send(&mut self, radio: u32, frame: &Send, now: u64) -> bool {
        let Some(channel) = self.radios.get(&radio).map(|r| r.channel) else {
            return false;
        };
        self.sent = self.sent.wrapping_add(1);
        if self.sent.checked_rem(self.lose_one_in) == Some(0) {
            return frame.one.is_none();
        }
        let at = now.saturating_add(self.delay);
        let mut heard = frame.one.is_none();
        for (n, r) in &mut self.radios {
            if *n == radio || r.channel != channel {
                continue;
            }
            if r.coming.len() < MOST_ON_THE_WAY {
                r.coming.push_back((at, frame.bytes.clone()));
                heard |= frame.one == Some(r.address);
            }
        }
        heard
    }

    /// The next frame `radio` hears by `now`, and when it came.
    pub fn hear(&mut self, radio: u32, now: u64) -> Option<(u64, Vec<u8>)> {
        let coming = &mut self.radios.get_mut(&radio)?.coming;
        if coming.front()?.0 > now {
            return None;
        }
        coming.pop_front()
    }

    /// When the next frame on its way to `radio` arrives.
    pub fn next(&self, radio: u32) -> Option<u64> {
        self.radios.get(&radio)?.coming.front().map(|(at, _)| *at)
    }
}

/// Whether `bytes` say they are from `address`: what a radio's service checks of what it is given
/// to send.
pub fn is_from(bytes: &[u8], address: Address) -> bool {
    let mut r = Reader::new(bytes);
    r.take(10).is_some() && r.address() == Some(address)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::write_data;

    fn node(n: u8) -> Address {
        Address([2, 0, 0, 0, 0, n])
    }

    fn frame(from: u8, to: Address) -> Send {
        Send {
            number: 0,
            one: (!to.is_group()).then_some(to),
            bytes: write_data(to, node(from), 0, &[0x60; 40]),
        }
    }

    #[test]
    fn a_frame_reaches_the_radios_on_its_channel_after_the_delay() {
        let mut air = Air::new(50, 0);
        assert!(air.join(1, 6, node(1)) && air.join(2, 6, node(2)) && air.join(3, 44, node(3)));
        assert!(air.send(1, &frame(1, node(2)), 100));
        assert_eq!((air.next(2), air.hear(2, 149)), (Some(150), None));
        assert_eq!(air.hear(2, 150).unwrap().0, 150);
        assert_eq!((air.hear(1, 999), air.hear(3, 999)), (None, None));
        assert!(
            !air.send(1, &frame(1, node(3)), 100),
            "it is on another channel"
        );
        assert!(air.send(1, &frame(1, Address::ALL), 100));
    }

    #[test]
    fn a_lost_frame_is_not_acknowledged() {
        let mut air = Air::new(0, 2);
        air.join(1, 6, node(1));
        air.join(2, 6, node(2));
        let sent: Vec<_> = (0..4).map(|_| air.send(1, &frame(1, node(2)), 0)).collect();
        assert_eq!(sent, [true, false, true, false]);
        assert_eq!(std::iter::from_fn(|| air.hear(2, 0)).count(), 2);
    }

    #[test]
    fn two_radios_never_have_one_address_and_the_air_is_bounded() {
        let mut air = Air::default();
        assert!(air.join(1, 6, node(1)));
        assert!(!air.join(2, 6, node(1)));
        for n in 2..=16 {
            assert!(air.join(n, 6, node(n as u8)));
        }
        assert!(!air.join(17, 6, node(17)));
        for _ in 0..300 {
            air.send(1, &frame(1, Address::ALL), 0);
        }
        assert_eq!(std::iter::from_fn(|| air.hear(2, 0)).count(), 256);
        assert!(
            !air.send(1, &frame(1, node(3)), 0),
            "its radio holds no more"
        );
    }

    #[test]
    fn a_frame_says_whom_it_is_from() {
        let f = frame(1, node(2)).bytes;
        assert!(is_from(&f, node(1)) && !is_from(&f, node(2)));
        assert!(!is_from(&f[..15], node(1)));
    }
}
