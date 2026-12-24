//! An action frame's body, from the elements the guest writes once to what goes on the air each
//! time: its front, its times and its channel sequence are the radio's to write, the rest stays
//! the guest's.

use crate::bytes::{Address, put};
use crate::clock::{Clock, TIMERS_SEQUENCE};
use crate::element;
use crate::frame::{self, ELEMENTS_AT, Refused, SENT_AT};
use crate::sequence::{Sequence, Slots};

/// How a radio serves the link.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Served {
    /// The one channel it is on.
    pub channel: u8,
    /// The slots it is there in.
    pub slots: Slots,
}

/// A body to send again and again.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Template {
    /// The body, its sequences already the served ones.
    body: Vec<u8>,
    /// Where the timers' value is in it.
    timers: Option<(usize, usize)>,
    served: Served,
}

impl Template {
    /// Takes the guest's `elements` for an action frame of `kind`, for a radio that serves
    /// `served`. It is refused where the elements don't add up or don't fit a frame, or name a
    /// sequence in a form not known here, as a slot named and not served would lose the peers'
    /// frames.
    pub fn new(kind: u8, elements: &[u8], served: Served) -> Result<Template, Refused> {
        let mut body = frame::begin_body(kind);
        body.extend(elements);
        if body.len() > frame::LONGEST_BODY {
            return Err(Refused::Long);
        }
        let mut timers = None;
        for e in element::walk(elements)? {
            let at = ELEMENTS_AT.saturating_add(e.at);
            let skip = match e.kind {
                element::SEQUENCE => 0,
                element::TIMERS => {
                    timers = Some((at, e.value.len()));
                    TIMERS_SEQUENCE
                }
                _ => continue,
            };
            let named = e.value.get(skip..).and_then(Sequence::read);
            let sequence = named
                .ok_or(Refused::Elements)?
                .served(served.channel, served.slots);
            if !put(&mut body, at.saturating_add(skip), &sequence.bytes()) {
                return Err(Refused::Elements);
            }
        }
        Ok(Template {
            body,
            timers,
            served,
        })
    }

    /// As [`Template::new`], with timers of the radio's own before the guest's elements where
    /// those have none: a frame sent again and again is what others take their time from.
    pub fn timed(
        kind: u8,
        elements: &[u8],
        served: Served,
        master: Address,
    ) -> Result<Template, Refused> {
        if element::first(&element::walk(elements)?, element::TIMERS).is_some() {
            return Template::new(kind, elements, served);
        }
        let sequence = Sequence::one(served.channel, served.slots);
        let mut all = Vec::with_capacity(elements.len().saturating_add(80));
        element::add(
            &mut all,
            element::TIMERS,
            &Clock::timers(master, served.channel, &sequence),
        );
        all.extend(elements);
        Template::new(kind, &all, served)
    }

    /// The body as it is sent at `now`.
    pub fn at(&self, now: u64, clock: &Clock) -> Vec<u8> {
        let mut body = self.body.clone();
        // Both times are this moment: what the frame waits for the air after it, no program on
        // the host sees. A receiver takes their difference off (the paper, section 6.2).
        let stamp = u32::try_from(now & u64::from(u32::MAX)).unwrap_or(0);
        put(&mut body, SENT_AT, &stamp.to_le_bytes());
        put(&mut body, SENT_AT.saturating_add(4), &stamp.to_le_bytes());
        if let Some((at, len)) = self.timers
            && let Some(value) = body.get_mut(at..at.saturating_add(len))
        {
            clock.write(now, self.served.channel, value);
        }
        body
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::{SLOT, TU, Timers};

    const SERVED: Served = Served {
        channel: 6,
        slots: Slots(0b1_0000_0001),
    };

    /// A periodic frame's elements as a guest writes them: its timers zero, 44 and 6 in its
    /// sequence.
    fn elements() -> Vec<u8> {
        let mut wish = Sequence::one(44, Slots(0b111)).bytes();
        wish[6 + 16..][..2].copy_from_slice(&[6, 81]);
        let mut b = Vec::new();
        let mut timers = vec![0; TIMERS_SEQUENCE];
        timers.extend(&wish);
        timers.extend([0, 0]);
        element::add(&mut b, element::TIMERS, &timers);
        element::add(&mut b, element::NAME, b"\x03\x04name\xc0\x0c");
        wish.extend([0; 3]);
        element::add(&mut b, element::SEQUENCE, &wish);
        b
    }

    fn read(body: &[u8]) -> frame::Action<'_> {
        frame::action(Address::ALL, Address([2; 6]), body).unwrap()
    }

    #[test]
    fn a_sent_frame_has_the_time_and_the_served_slots_and_the_rest_is_the_guest_s() {
        let clock = Clock::new(0);
        let now = 5 * SLOT + 100;
        let sent = Template::new(frame::PERIODIC, &elements(), SERVED).unwrap();
        let sent = sent.at(now, &clock);
        let a = read(&sent);
        assert_eq!((u64::from(a.sent), a.written), (now, a.sent));
        let timers = element::first(&a.elements, element::TIMERS).unwrap().value;
        let read = Timers::read(timers).unwrap();
        assert_eq!((read.window, read.to_next), (20, 64));
        let own = Sequence::read(&timers[TIMERS_SEQUENCE..]).unwrap();
        let sequence = element::first(&a.elements, element::SEQUENCE).unwrap();
        for s in [own, Sequence::read(sequence.value).unwrap()] {
            assert_eq!(s.on(6), SERVED.slots);
            assert!(s.on(44).none(), "a slot the radio isn't there in");
        }
        let name = element::first(&a.elements, element::NAME).unwrap();
        assert_eq!(name.value, b"\x03\x04name\xc0\x0c");
        assert_eq!(sent.len(), ELEMENTS_AT + elements().len());
    }

    #[test]
    fn a_follower_of_the_sent_frame_has_the_same_time() {
        let clock = Clock::new(777);
        let sent = Template::new(frame::PERIODIC, &elements(), SERVED).unwrap();
        let sent = sent.at(900_000, &clock);
        let a = read(&sent);
        let value = element::first(&a.elements, element::TIMERS).unwrap().value;
        let mut c = Clock::new(0);
        c.follow(Timers::read(value).unwrap(), 0, 900_000);
        assert_eq!(c.at(950_000 + TU).window, clock.at(950_000).window);
    }

    #[test]
    fn elements_that_name_the_slots_in_no_known_form_are_refused() {
        let new = |b: &[u8]| Template::new(frame::FULL, b, SERVED).unwrap_err();
        let mut b = elements();
        let len = b.len();
        b[len - 41] = 9;
        assert_eq!(new(&b), Refused::Elements);
        // Timers cut before their sequence, a length past the end, and more than a frame holds.
        let mut b = Vec::new();
        element::add(&mut b, element::TIMERS, &[0; 33]);
        assert_eq!(new(&b), Refused::Elements);
        assert_eq!(new(&[element::NAME, 9, 0]), Refused::Elements);
        let mut b = Vec::new();
        element::add(&mut b, element::NAME, &[0; frame::LONGEST_BODY]);
        assert_eq!(new(&b), Refused::Long);
    }

    #[test]
    fn a_repeated_frame_has_timers_though_the_guest_wrote_none() {
        let mut b = Vec::new();
        element::add(&mut b, element::VERSION, &[0x34, 1]);
        let clock = Clock::new(0);
        let master = Address([2, 0, 0, 0, 0, 9]);
        let once = Template::new(frame::FULL, &b, SERVED).unwrap();
        let sent = once.at(SLOT, &clock);
        assert_eq!(
            read(&sent).elements.len(),
            1,
            "a single one is sent as it is"
        );
        let timed = Template::timed(frame::FULL, &b, SERVED, master).unwrap();
        let sent = timed.at(SLOT, &clock);
        let a = read(&sent);
        let kinds: Vec<_> = a.elements.iter().map(|e| e.kind).collect();
        assert_eq!(kinds, [element::TIMERS, element::VERSION]);
        let timers = Timers::read(a.elements[0].value).unwrap();
        assert_eq!((timers.window, timers.to_next), (4, 64));
        assert_eq!(timers.master, master);
    }
}
