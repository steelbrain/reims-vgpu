//! What a guest may put on the air. The service has rights its guests have not, so a guest that
//! was taken over must get nothing out of it but the link's own frames.

use reims_vgpu_awdl::Address;
use reims_vgpu_awdl::frame::{self, Is, LONGEST_BODY};

use crate::radiotap::GROUPS_RATE;

/// An action frame's type, and a data frame's without a priority: the two kinds that ends send.
const KINDS: [u8; 2] = [0xd0, 0x08];
/// The air that a guest's data may take ahead of its share while the host uses its own connection,
/// in microseconds, whatever the guest left unused before: a call of the host's would hear more.
/// What is with the card counts in it as sent at [`RATE`], and keeps a card busy that sends faster.
const AHEAD: u64 = 20_000;
/// The same while the host doesn't: a node that is on the channel in seven slots of 16 in a row gets
/// frames all that time, and the rest of the time pays for them.
const AHEAD_ALONE: u64 = 50_000;
/// The same for a frame that goes before others that wait, by which nodes find each other. Eight
/// that a node which is gone did not hear cost some 90 ms once the card has said so.
const AHEAD_OF_OTHERS: u64 = 100_000;

/// Whether an address is one a guest can be on the air with: one node's, made by software, and
/// none of those `taken` by the host itself or by an access point in reach, whose place it would
/// take for the devices around. A maker's address would be some other device's.
pub fn is_guests(address: Address, taken: &[Address]) -> bool {
    let [first, ..] = address.0;
    address.is_one_node() && first & 2 != 0 && !taken.contains(&address)
}

/// How often something may be done.
#[derive(Clone, Copy, Debug)]
pub struct Often {
    /// The microseconds between two in the long run, and how many may be so at once.
    every: u64,
    burst: u64,
    /// When all so far are paid for.
    paid: u64,
}

impl Often {
    /// Once in `every` microseconds, and `burst` times at once.
    pub fn new(every: u64, burst: u64) -> Often {
        let paid = 0;
        Often { every, burst, paid }
    }

    /// Whether it may be done at `now`. It counts then.
    pub fn may(&mut self, now: u64) -> bool {
        let paid = self.paid.max(now).saturating_add(self.every);
        let may = paid <= now.saturating_add(self.every.saturating_mul(self.burst));
        if may {
            self.paid = paid;
        }
        may
    }
}

/// Whom `bytes` is for, where the guest at `own` may send it: a whole frame of the link's, from
/// that address, with none of the bits that would have the card or a node treat it as more.
pub fn passes(bytes: &[u8], own: Address) -> Option<Address> {
    let [kind, flags, ..] = bytes else {
        return None;
    };
    if !KINDS.contains(kind) || *flags != 0 {
        return None;
    }
    let (to, from) = match frame::read(bytes).ok()?.is {
        Is::Action(a) => (a.to, a.from),
        Is::Data(d) => (d.packets.first()?.0, d.from),
    };
    (from == own && to != own && to != Address([0; 6])).then_some(to)
}

/// An action or data frame's header, and the most a driver takes after it: the longest frame that
/// is not several joined (IEEE80211_MAX_DATA_LEN).
const HEADER: usize = 24;
const MOST: usize = 2304;

/// What of `frame` a card's driver is not made for, None where nothing is. Every frame the service
/// sends goes by this, its own and a guest's, as mac80211 checks none that comes from a listener.
/// Intel's driver complains in the kernel's log, which stays marked until the host restarts, of one
/// for a node that the card doesn't have as one of the group owner's, `known`, and of one that is
/// too long (`iwl_mvm_get_ctrl_vif_queue` and `iwl_mvm_tx_skb_non_sta`, read in Linux 7.3), and of
/// a priority or a rate that these two kinds of frames can't have.
pub fn unfit(frame: &[u8], known: impl FnOnce(Address) -> bool) -> Option<&'static str> {
    let head = frame.first_chunk::<HEADER>();
    let Some([kind, flags, _, _, a, b, c, d, e, f, ..]) = head else {
        return Some("it is not whole");
    };
    let to = Address([*a, *b, *c, *d, *e, *f]);
    if !KINDS.contains(kind) || *flags != 0 {
        Some("it is of a kind the link has none of")
    } else if frame.len() > HEADER.saturating_add(MOST) {
        Some("it is too long")
    } else if to.is_one_node() && !known(to) {
        Some("it is for a node the card doesn't know")
    } else {
        None
    }
}

/// `frame` with nothing in the two fields that are the card's to write: how long everyone on the
/// channel is to stay silent for it, which a card may send as it stands, and its number.
pub fn cleared(mut frame: Vec<u8>) -> Vec<u8> {
    for field in [2..4, 22..24] {
        if let Some(field) = frame.get_mut(field) {
            field.fill(0);
        }
    }
    frame
}

/// Whether a frame heard is short enough for the guest's end, which ends the stream at a message
/// that is longer than its longest: an action frame's head and longest body.
fn carried(frame: &[u8]) -> bool {
    frame.len() <= LONGEST_BODY.saturating_add(24)
}

/// What the guest's end gets of a frame heard: the frame itself, or where that is too long, and
/// several packets are joined in it, a frame for each. Most cards take such a one apart themselves.
/// Nothing of another frame that is too long.
pub fn heard(frame: &[u8]) -> Vec<Vec<u8>> {
    if carried(frame) {
        return vec![frame.to_vec()];
    }
    let mut parts = frame::apart(frame).unwrap_or_default();
    parts.retain(|part| carried(part));
    parts
}

/// The rate that is taken for a frame for one node before the card says, 12 Mbit/s in halves of one.
const RATE: u8 = 24;
/// How many times a card sends a frame that no node acknowledges, where it doesn't say: more than
/// most do.
const TRIES: u64 = 10;

/// About how long a frame of `len` bytes keeps the air at `rate`, in halves of a Mbit/s, with its
/// acknowledgement, in microseconds.
fn once(len: usize, rate: u8) -> u64 {
    let bits = u64::try_from(len).unwrap_or(u64::MAX).saturating_mul(8);
    let bits = bits.saturating_mul(2);
    let rate = u64::from(rate.max(2));
    bits.checked_div(rate).unwrap_or(bits).saturating_add(150)
}

/// The same for a frame for one node that is still to go.
pub fn airtime(len: usize) -> u64 {
    once(len, RATE)
}

/// The same for a frame for a group, which goes out once. It is counted at the slowest rate it goes
/// out at, though a faster one may be named (`radiotap::for_all`).
pub fn airtime_for_all(len: usize) -> u64 {
    once(len, GROUPS_RATE)
}

/// How long a frame of `len` bytes kept the air once its outcome is there: every time that it was
/// sent, at the rate the card says. Where a card gives no number for one that no node `heard`, or
/// no outcome at all, it was sent as often as cards do.
pub fn kept(len: usize, rate: Option<u8>, retries: Option<u8>, heard: bool) -> u64 {
    let tries = match retries.unwrap_or(0) {
        0 if !heard => TRIES,
        more => u64::from(more).saturating_add(1),
    };
    once(len, rate.unwrap_or(RATE)).saturating_mul(tries)
}

/// A guest's share of the air: half of the time while the host uses its own connection on the card,
/// and nine tenths while it doesn't. Among others' devices the card waits its turn for each frame as
/// any does.
#[derive(Clone, Copy, Debug, Default)]
pub struct Share {
    /// When the frames sent so far are paid for.
    paid: u64,
    /// Whether the host leaves its own connection alone.
    alone: bool,
}

impl Share {
    /// Whether the host leaves its own connection alone from now on.
    pub fn is_alone(&mut self, alone: bool) {
        self.alone = alone;
    }

    /// The air that data may take ahead.
    fn ahead(&self) -> u64 {
        if self.alone { AHEAD_ALONE } else { AHEAD }
    }

    /// What a frame that lasts `lasts` is paid for with.
    fn cost(&self, lasts: u64) -> u64 {
        let more = if self.alone { lasts / 9 } else { lasts };
        lasts.saturating_add(more)
    }

    /// Whether a frame that lasts `lasts` may go at `now`, both in microseconds.
    pub fn take(&mut self, lasts: u64, now: u64) -> bool {
        self.within(self.ahead(), lasts, now)
    }

    /// The same for one that goes before others that wait: it may be further ahead.
    pub fn take_ahead(&mut self, lasts: u64, now: u64) -> bool {
        self.within(AHEAD_OF_OTHERS, lasts, now)
    }

    fn within(&mut self, ahead: u64, lasts: u64, now: u64) -> bool {
        let paid = self.after(lasts, now);
        let fits = paid <= now.saturating_add(self.cost(ahead));
        if fits {
            self.paid = paid;
        }
        fits
    }

    /// When all is paid for once a frame that lasts `lasts` went at `now`.
    fn after(&self, lasts: u64, now: u64) -> u64 {
        let paid = self.paid.max(now);
        paid.saturating_add(self.cost(lasts))
    }

    /// A frame that was taken for lasting `taken` lasted `kept`, as is known at `now`.
    pub fn settle(&mut self, taken: u64, kept: u64, now: u64) {
        self.paid = if kept >= taken {
            self.after(kept.saturating_sub(taken), now)
        } else {
            self.paid
                .saturating_sub(self.cost(taken.saturating_sub(kept)))
        };
    }

    /// How long from `now` until a frame that lasts `lasts` may go.
    pub fn wait(&self, lasts: u64, now: u64) -> u64 {
        let until = now.saturating_add(self.cost(self.ahead()));
        self.after(lasts, now).saturating_sub(until)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use reims_vgpu_awdl::frame::{NETWORK, begin_body, write_action, write_data};
    use reims_vgpu_awdl::service::{Inbox, LONGEST, Report};

    const ME: Address = Address([2, 0, 0, 0, 0, 1]);
    const PEER: Address = Address([2, 0, 0, 0, 0, 2]);

    fn action(to: Address, from: Address) -> Vec<u8> {
        write_action(to, from, &begin_body(0))
    }

    #[test]
    fn the_link_s_own_frames_pass() {
        assert_eq!(passes(&action(Address::ALL, ME), ME), Some(Address::ALL));
        let data = write_data(PEER, ME, 7, &[0x60; 60]);
        assert_eq!(passes(&data, ME), Some(PEER));
    }

    #[test]
    fn nothing_else_passes() {
        let good = action(PEER, ME);
        assert_eq!(passes(&good, PEER), None, "from another address");
        assert_eq!(passes(&action(ME, ME), ME), None, "for itself");
        assert_eq!(passes(&action(Address([0; 6]), ME), ME), None);
        for len in 0..good.len() {
            assert_eq!(passes(&good[..len], ME), None);
        }
        let changed = |at: usize, value: u8| {
            let mut b = good.clone();
            b[at] = value;
            passes(&b, ME)
        };
        // A deauthentication, a beacon, a control frame, one with a priority, and each flag.
        for kind in [0xc0, 0x80, 0xb4, 0x88, 0x00] {
            assert_eq!(changed(0, kind), None);
        }
        for bit in 0..8 {
            assert_eq!(changed(1, 1 << bit), None);
        }
        assert_eq!(changed(16, NETWORK.0[0] ^ 1), None, "another network");
        assert_eq!(changed(24, 4), None, "another vendor's or a public action");
        assert_eq!(changed(28, 9), None, "Apple's, but not the link's");
    }

    #[test]
    fn no_frame_goes_that_a_driver_is_not_made_for() {
        let all = |_: Address| true;
        let one = |to: Address| to == PEER;
        let data = write_data(PEER, ME, 7, &[0x60; 60]);
        for good in [action(Address::ALL, ME), action(PEER, ME), data.clone()] {
            assert_eq!(unfit(&good, one), None);
        }
        // For a node that was forgotten, or never known, whatever the frame. A group is no node.
        for lost in [action(PEER, ME), data.clone()] {
            assert!(unfit(&lost, |_| false).is_some());
        }
        assert_eq!(unfit(&action(Address::ALL, ME), |_| false), None);
        for len in 0..HEADER {
            assert!(unfit(&data[..len], all).is_some());
        }
        // One with a priority, which may be none there is or say that packets are joined, a control
        // frame, and one whose header is longer.
        for (at, value) in [(0, 0x88), (0, 0xb4), (1, 0x80), (1, 3)] {
            let mut bad = data.clone();
            bad[at] = value;
            assert!(unfit(&bad, all).is_some());
        }
        let long = |len: usize| [&data[..HEADER], &vec![0; len]].concat();
        assert_eq!(unfit(&long(MOST), all), None);
        assert!(unfit(&long(MOST + 1), all).is_some());
    }

    #[test]
    fn no_frame_silences_the_channel() {
        for good in [action(PEER, ME), write_data(PEER, ME, 7, &[0x60; 60])] {
            let mut bad = good.clone();
            bad[2..4].copy_from_slice(&0x7fff_u16.to_le_bytes());
            bad[22..24].copy_from_slice(&[0x31, 0x12]);
            assert_eq!(passes(&bad, ME), Some(PEER));
            let mut want = good;
            want[2..4].fill(0);
            want[22..24].fill(0);
            assert_eq!(cleared(bad), want);
        }
        assert_eq!(cleared(vec![1; 3]), [1; 3]);
    }

    #[test]
    fn no_frame_is_carried_that_the_guest_s_end_ends_the_stream_at() {
        let taken = |bytes: Vec<u8>| {
            let mut inbox = Inbox::default();
            inbox.take(&bytes);
            matches!(inbox.message(), Ok(Some(_)))
        };
        let message = |len: usize| {
            let mut m = u32::try_from(len).unwrap().to_le_bytes().to_vec();
            m.resize(len + 4, 0);
            m
        };
        assert!(taken(message(LONGEST)) && !taken(message(LONGEST + 1)));
        let heard = |len: usize| Report::Heard {
            ago: u32::MAX,
            exact: true,
            signal: Some(-1),
            bytes: vec![0; len],
        };
        let longest = (0..).take_while(|n| carried(&vec![0; *n])).last().unwrap();
        assert_eq!(longest, 2328);
        assert!(taken(heard(longest).bytes()));
        for longer in [LONGEST, LONGEST + 1, 7935] {
            assert!(!carried(&vec![0; longer]));
        }
    }

    #[test]
    fn a_joined_frame_that_is_too_long_reaches_the_guest_in_parts() {
        let packets = [[0x60; 1500], [0x61; 1500], [0x62; 1500]];
        let mut whole = write_data(ME, PEER, 0, &[])[..24].to_vec();
        whole[0] = 0x88;
        whole.extend([0x80, 0]);
        for packet in packets {
            whole.extend([ME.0, PEER.0].concat());
            whole.extend(1516_u16.to_be_bytes());
            whole.extend(&write_data(ME, PEER, 7, &packet)[24..]);
            whole.extend([0; 2]);
        }
        let parts = heard(&whole);
        let came = parts.iter().map(|p| match frame::read(p).unwrap().is {
            Is::Data(d) => d.packets,
            Is::Action(_) => panic!(),
        });
        assert!(parts.iter().all(|p| carried(p)));
        assert!(came.eq(packets.map(|p| vec![(ME, p.to_vec())])));
        assert_eq!(heard(&whole[..whole.len() - 3]), [[0; 0]; 0], "cut short");
        assert_eq!(heard(&whole[..2328]), [&whole[..2328]], "short enough");
        assert_eq!(heard(&[0xd0; 2329]), [[0; 0]; 0]);
    }

    #[test]
    fn a_guest_s_address_is_made_by_software_and_is_not_the_host_s() {
        assert!(is_guests(ME, &[PEER]));
        assert!(!is_guests(ME, &[PEER, ME]));
        assert!(!is_guests(Address([0, 0x25, 0, 1, 2, 3]), &[]));
        assert!(!is_guests(Address::ALL, &[]));
        assert!(!is_guests(Address([0; 6]), &[]));
    }

    #[test]
    fn what_is_limited_is_done_so_often() {
        let mut often = Often::new(50_000, 16);
        assert_eq!((0..100).filter(|_| often.may(5)).count(), 16);
        let more = (5..10_000_000).step_by(100).filter(|now| often.may(*now));
        assert!((199..=200).contains(&more.count()));
        assert_eq!((0..100).filter(|_| often.may(60_000_000)).count(), 16);
    }

    #[test]
    fn a_guest_that_sends_all_the_time_has_half_of_it_or_nearly_all_where_the_host_sends_nothing() {
        let mut share = Share::default();
        let mut sent = 0;
        for now in (0..10_000_000).step_by(100) {
            while share.take(1_000, now) {
                sent += 1_000;
            }
        }
        assert!((4_990_000..5_030_000).contains(&sent), "{sent}");
        // It saves nothing up in a quiet time but what a call doesn't hear.
        for (alone, at, most) in [(false, 60_000_000, 20), (true, 61_000_000, 50)] {
            share.is_alone(alone);
            assert_eq!((0..1_000).filter(|_| share.take(1_000, at)).count(), most);
        }
        // The host begins to use its connection: the guest waits until it is within its bound.
        share.is_alone(false);
        assert!(!share.take(1_000, 61_000_000) && share.wait(1_000, 61_000_000) < 20_000);
        let (mut share, mut sent) = (Share::default(), [0, 0]);
        for now in (0..20_000_000).step_by(100) {
            let host_sends = now >= 10_000_000;
            share.is_alone(!host_sends);
            while share.take(1_000, now) {
                sent[usize::from(host_sends)] += 1_000;
            }
        }
        assert!((8_990_000..9_060_000).contains(&sent[0]), "{sent:?}");
        // From the moment on that the host sends.
        assert!((4_990_000..5_030_000).contains(&sent[1]), "{sent:?}");
    }

    #[test]
    fn a_frame_costs_what_the_card_sent_for_it() {
        assert_eq!(kept(1400, None, None, true), airtime(1400));
        assert_eq!(kept(1400, Some(24), Some(2), true), 3 * airtime(1400));
        assert_eq!(kept(1400, None, Some(6), false), 7 * airtime(1400));
        for unsaid in [None, Some(0)] {
            assert_eq!(kept(1400, None, unsaid, false), 10 * airtime(1400));
        }
        assert!(kept(1400, Some(108), None, true) < airtime(1400) / 2);
        assert!(kept(1400, Some(0), None, true) > 0);
    }

    #[test]
    fn a_node_that_is_there_in_some_slots_gets_all_of_their_air_while_the_host_sends_nothing() {
        // A slot is 64 TU. The card has one frame after the other.
        let there = |slots: u64, now: u64| now / 65_536 % 16 < slots;
        let sent = |alone: bool, slots: u64| {
            let (mut share, mut free, mut sent) = (Share::default(), 0, 0);
            share.is_alone(alone);
            for now in (0..16 * 65_536 * 10).step_by(50) {
                if there(slots, now) && now >= free && share.take(350, now) {
                    (free, sent) = (now + 350, sent + 350);
                }
            }
            sent * 100 / (slots * 65_536 * 10)
        };
        assert!(sent(true, 5) >= 99 && sent(true, 7) >= 99);
        assert!((52..=62).contains(&sent(false, 5)));
    }

    #[test]
    fn nodes_can_still_find_each_other_after_eight_frames_that_no_node_heard() {
        for alone in [false, true] {
            let mut share = Share::default();
            share.is_alone(alone);
            let (taken, kept) = (airtime(1428), kept(1428, None, None, false));
            for _ in 0..8 {
                assert!(share.take(taken, 0));
            }
            for _ in 0..8 {
                share.settle(taken, kept, 0);
            }
            assert!(!share.take(taken, 0) && share.take_ahead(airtime(300), 0));
        }
    }

    #[test]
    fn frames_that_no_node_hears_have_half_of_the_time_too() {
        // Each lasts ten times what it is taken for, and its outcome comes that much later.
        let (mut share, mut free, mut sent) = (Share::default(), 0, 0);
        let (taken, kept) = (airtime(1400), kept(1400, None, None, false));
        for now in (0..20_000_000).step_by(100) {
            if now >= free && share.take(taken, now) {
                sent += kept;
                free = now + kept;
                share.settle(taken, kept, now);
            }
        }
        assert!((9_980_000..10_100_000).contains(&sent), "{sent}");
        // What cost less gives the rest back, and saves nothing up.
        let mut share = Share::default();
        assert!(share.take(20_000, 0) && !share.take(1, 0));
        share.settle(20_000, 2_000, 0);
        assert_eq!(share.after(0, 0), 4_000);
        share.settle(20_000, 0, 1_000_000);
        assert_eq!(share.after(0, 1_000_000), 1_000_000);
    }
}
