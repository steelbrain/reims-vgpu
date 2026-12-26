//! What a transfer over the link was like, for the log: how much went and came, how often frames were
//! sent again, in how many slots the other node was on the link's channel, and whether it asked for
//! block acknowledgement. One that is slow is told from another by these, as nothing else of it is
//! kept. They are numbers alone.

use std::collections::BTreeMap;

use reims_vgpu_awdl::sequence::SLOTS;

use crate::radiotap::Got;
use crate::session::{self, Asked};

/// How many data frames within [`WHILE`] are a transfer's, as for the channel the link goes to
/// (`reims_vgpu_awdl::follow`): what finds a device and agrees with it is less.
const MANY: u32 = 16;
/// The time they are counted in, in microseconds.
const WHILE: u64 = 1_000_000;
/// How long after its last data frame a transfer is over, in microseconds.
const OVER: u64 = 5_000_000;
/// The classes of traffic a frame's four bits name.
const CLASSES: usize = 16;
/// The most plans of the other node's that are counted apart: anyone near can say many.
const PLANS: usize = 64;

/// Frames of data one way.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Data {
    frames: u64,
    bytes: u64,
    /// How many more times they were sent, or how many came as sent before.
    again: u64,
    /// Those sent that no node acknowledged.
    unheard: u64,
}

impl Data {
    fn add(&mut self, bytes: usize, again: u64, unheard: bool) {
        let more = |of: &mut u64, by: u64| *of = of.saturating_add(by);
        more(&mut self.frames, 1);
        more(&mut self.bytes, u64::try_from(bytes).unwrap_or(u64::MAX));
        more(&mut self.again, again);
        more(&mut self.unheard, u64::from(unheard));
    }
}

/// The slots of a round that the other node is on the link's channel in, by each word of its on that,
/// and how often it said each plan, which has a channel or 0 for every slot.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Here {
    words: u64,
    sum: u64,
    least: u32,
    most: u32,
    last: u32,
    changes: u64,
    plans: BTreeMap<[u8; SLOTS], u64>,
}

impl Here {
    fn add(&mut self, channel: u8, plan: [u8; SLOTS]) {
        if self.plans.len() < PLANS || self.plans.contains_key(&plan) {
            let times = self.plans.entry(plan).or_default();
            *times = times.saturating_add(1);
        }
        let slots = plan.iter().filter(|c| **c == channel).count();
        let slots = u32::try_from(slots).unwrap_or(u32::MAX);
        if self.words == 0 {
            (self.least, self.most) = (slots, slots);
        } else if self.last != slots {
            self.changes = self.changes.saturating_add(1);
        }
        (self.least, self.most) = (self.least.min(slots), self.most.max(slots));
        self.last = slots;
        self.words = self.words.saturating_add(1);
        self.sum = self.sum.saturating_add(slots.into());
    }
}

/// The requests for block acknowledgement.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Requests {
    asked: u64,
    /// Those with the class and the number of the one before.
    again: u64,
    last: Option<(u8, u8)>,
    /// The answers that the node acknowledged.
    answered: u64,
    /// Since when each class waits for its next data frame, and the longest that one did.
    since: [Option<u64>; CLASSES],
    longest: u64,
}

/// A transfer, or the few frames that may become one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Transfer {
    first: u64,
    last: u64,
    /// The data frames since a moment, and whether they were ever a transfer's.
    late: (u32, u64),
    is: bool,
    came: Data,
    went: Data,
    here: Here,
    requests: Requests,
}

impl Transfer {
    fn new(now: u64) -> Transfer {
        Transfer {
            first: now,
            last: now,
            late: (0, now),
            is: false,
            came: Data::default(),
            went: Data::default(),
            here: Here::default(),
            requests: Requests::default(),
        }
    }

    fn data(&mut self, now: u64) {
        self.last = now;
        if now.saturating_sub(self.late.1) >= WHILE {
            self.late = (0, now);
        }
        self.late.0 = self.late.0.saturating_add(1);
        self.is |= self.late.0 >= MANY;
    }
}

/// The class of a data frame for one node. None of another frame.
fn class(frame: &[u8]) -> Option<u8> {
    let kind = frame
        .first()
        .filter(|_| frame.get(4).is_some_and(|to| to & 1 == 0))?;
    match kind & 0x8c {
        0x08 => Some(0),
        0x88 => frame.get(24).map(|control| control & 0x0f),
        _ => None,
    }
}

/// The transfer that goes on now, if one does.
#[derive(Debug, Default)]
pub struct Transfers(Option<Transfer>);

impl Transfers {
    /// A frame for the guest came at `now`, or one of the guest's came back with its outcome.
    pub fn got(&mut self, got: &Got<'_>, now: u64) {
        let Some(class) = class(got.frame) else {
            if session::is(got.frame)
                && got.sent == Some(true)
                && let Some(transfer) = &mut self.0
            {
                let answered = &mut transfer.requests.answered;
                *answered = answered.saturating_add(1);
            }
            return;
        };
        let transfer = self.0.get_or_insert_with(|| Transfer::new(now));
        transfer.data(now);
        let len = got.frame.len();
        if let Some(heard) = got.sent {
            let again = got.retries.unwrap_or(0).into();
            transfer.went.add(len, again, !heard);
            return;
        }
        let again = got.frame.get(1).is_some_and(|flags| flags & 0x08 != 0);
        transfer.came.add(len, again.into(), false);
        let requests = &mut transfer.requests;
        let since = requests.since.get_mut(usize::from(class));
        if let Some(since) = since.and_then(Option::take) {
            requests.longest = requests.longest.max(now.saturating_sub(since));
        }
    }

    /// The other node `asked` for block acknowledgement. What it asks before a transfer is that one's.
    pub fn asked(&mut self, asked: &Asked, now: u64) {
        let transfer = self.0.get_or_insert_with(|| Transfer::new(now));
        transfer.last = now;
        let requests = &mut transfer.requests;
        requests.asked = requests.asked.saturating_add(1);
        let this = Some((asked.class, asked.number));
        let again = std::mem::replace(&mut requests.last, this) == this;
        requests.again = requests.again.saturating_add(again.into());
        if let Some(since) = requests.since.get_mut(usize::from(asked.class)) {
            since.get_or_insert(now);
        }
    }

    /// The other node says its `plan` for the slots, while the link is on `channel`.
    pub fn here(&mut self, channel: u8, plan: [u8; SLOTS]) {
        if let Some(transfer) = &mut self.0 {
            transfer.here.add(channel, plan);
        }
    }

    /// The one that is over at `now`, or that `ends` with the link.
    pub fn over(&mut self, now: u64, ends: bool) -> Option<Transfer> {
        let quiet = |t: &mut Transfer| ends || now.saturating_sub(t.last) >= OVER;
        self.0.take_if(quiet).filter(|transfer| transfer.is)
    }
}

impl std::fmt::Display for Transfer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Transfer {
            came, went, here, ..
        } = self;
        let ms = self.last.saturating_sub(self.first) / 1000;
        write!(
            f,
            "{ms} ms, {} KB came in {} frames, {} of them sent again, {} KB went in {} frames, {} \
             times again, {} of them not acknowledged; ",
            came.bytes / 1000,
            came.frames,
            came.again,
            went.bytes / 1000,
            went.frames,
            went.again,
            went.unheard
        )?;
        let mean = here.sum.checked_div(here.words).unwrap_or(0);
        write!(
            f,
            "the other device was there in {} to {} of {SLOTS} slots, {mean} in the mean, with {} \
             changes; ",
            here.least, here.most, here.changes
        )?;
        if let Some((plan, times)) = here.plans.iter().max_by_key(|(_, times)| **times) {
            write!(f, "its plan by slot was")?;
            plan.iter()
                .try_for_each(|channel| write!(f, " {channel}"))?;
            write!(f, " in {times} of {} words; ", here.words)?;
        }
        let asks = &self.requests;
        write!(
            f,
            "it asked for block acknowledgement {} times, {} of them again, took {} answers, and \
             waited {} ms at most with its data",
            asks.asked,
            asks.again,
            asks.answered,
            asks.longest / 1000
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: u64 = 1_000_000;
    const FROM_IT: Got<'_> = Got {
        time: None,
        signal: None,
        sent: None,
        rate: None,
        how: None,
        wide: None,
        speed: None,
        retries: None,
        frame: &[],
    };

    /// A data frame of 1000 bytes, of the class given.
    fn data(class: u8, again: bool) -> Vec<u8> {
        let mut frame = vec![0; 1000];
        (frame[0], frame[1], frame[24]) = (0x88, u8::from(again) << 3, class);
        frame
    }

    /// A plan with so many slots on 149, and then one on 6.
    fn plan(slots: usize) -> [u8; SLOTS] {
        std::array::from_fn(|slot| match slot.cmp(&slots) {
            std::cmp::Ordering::Less => 149,
            std::cmp::Ordering::Equal => 6,
            std::cmp::Ordering::Greater => 0,
        })
    }

    #[test]
    fn many_plans_fill_no_memory() {
        let mut here = Here::default();
        for n in 0..=255 {
            here.add(149, [n; SLOTS]);
        }
        here.add(149, [0; SLOTS]);
        assert_eq!((here.words, here.plans.len()), (257, PLANS));
        assert_eq!(here.plans.get(&[0; SLOTS]), Some(&2));
    }

    fn asked(class: u8, number: u8) -> Asked {
        Asked {
            by_network: true,
            class,
            number,
            answer: None,
        }
    }

    #[test]
    fn a_transfer_is_told_of_once_it_is_over() {
        let mut transfers = Transfers::default();
        // It asks before its first data, and again as no answer reached it.
        transfers.asked(&asked(0, 7), 10 * S);
        transfers.asked(&asked(0, 7), 10 * S + 4_000);
        let answer = [&[0xd0; 1][..], &[0; 23], &[3, 1, 7]].concat();
        let answer = Got {
            sent: Some(true),
            frame: &answer,
            ..FROM_IT
        };
        transfers.got(&answer, 10 * S + 5_000);
        let (first, again) = (data(0, false), data(0, true));
        for n in 0..100 {
            let now = 10 * S + 30_000 + n * 10_000;
            let frame = if n == 50 { &again } else { &first };
            transfers.got(&Got { frame, ..FROM_IT }, now);
            let sent = Got {
                sent: Some(n != 9),
                retries: Some(2),
                frame: &first[..100],
                ..FROM_IT
            };
            transfers.got(&sent, now);
            transfers.here(149, plan(if n < 60 { 4 } else { 11 }));
        }
        assert_eq!(transfers.over(15 * S, false), None);
        let over = transfers.over(17 * S, false).unwrap();
        assert_eq!(
            over.to_string(),
            "1020 ms, 100 KB came in 100 frames, 1 of them sent again, 10 KB went in 100 frames, 200 \
             times again, 1 of them not acknowledged; the other device was there in 4 to 11 of 16 \
             slots, 6 in the mean, with 1 changes; its plan by slot was 149 149 149 149 6 0 0 0 0 0 \
             0 0 0 0 0 0 in 60 of 100 words; it asked for block acknowledgement 2 times, 1 of them \
             again, took 1 answers, and waited 30 ms at most with its data"
        );
        assert_eq!(transfers.over(30 * S, true), None, "once");
    }

    #[test]
    fn a_wait_is_the_one_of_the_class_that_was_asked_for() {
        let mut transfers = Transfers::default();
        transfers.asked(&asked(5, 1), 0);
        let (other, its) = (data(0, false), data(5, false));
        for n in 0..20 {
            let frame = &other;
            transfers.got(&Got { frame, ..FROM_IT }, n * 1_000);
        }
        let frame = &its;
        transfers.got(&Got { frame, ..FROM_IT }, 700_000);
        transfers.got(&Got { frame, ..FROM_IT }, 2 * S);
        let over = transfers.over(2 * S, true).unwrap();
        assert_eq!(over.requests.longest, 700_000);
    }

    #[test]
    fn what_finds_a_device_is_no_transfer() {
        let mut transfers = Transfers::default();
        let frame = &data(0, false);
        for n in 0..100 {
            transfers.got(&Got { frame, ..FROM_IT }, n * 100_000);
            transfers.here(149, plan(5));
        }
        assert_eq!(transfers.over(20 * S, false), None);
        assert!(transfers.0.is_none(), "nor is any of it the next one's");
    }

    #[test]
    fn only_data_has_a_class() {
        assert_eq!(class(&data(6, false)), Some(6));
        assert_eq!(class(&[0x08; 24]), Some(0));
        for frame in [
            &[][..],
            &[0x88; 24],
            &[0xd0; 30],
            &[0x80; 30],
            &[0xb4; 30],
            &[0x09; 30],
        ] {
            assert_eq!(class(frame), None);
        }
    }
}
