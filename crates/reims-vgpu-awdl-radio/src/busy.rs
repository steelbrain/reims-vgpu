//! Whether the host uses its own connection on the card, by the packets it sends there. What comes in
//! says less: a network's greetings to all come in on a connection that nobody uses. A download
//! shows too, as each few packets of it are acknowledged.

use std::collections::VecDeque;

/// How often the packets are counted, in microseconds.
const EVERY: u64 = 20_000;
/// How many of them are more than a connection sends by itself, and in what time, in microseconds: a
/// call has 5 and more.
const MANY: u64 = 3;
const SPAN: u64 = 100_000;
/// How long the host counts as using it after that, in microseconds: a call has shorter silences.
/// What a computer sends now and then by itself costs a VM's file no more than that.
const STAYS: u64 = 1_000_000;
/// The same where that isn't known.
const UNKNOWN: u64 = 200_000;

/// What was counted.
#[derive(Clone, Debug, Default)]
pub struct Busy {
    /// When, and how many the connection had sent by then: the last ones, and the one before them.
    seen: VecDeque<(u64, u64)>,
    /// Until when the host counts as using it.
    until: u64,
}

impl Busy {
    /// Whether it is time to count at `now`.
    pub fn is_due(&self, now: u64) -> bool {
        (self.seen.back()).is_none_or(|(at, _)| now.saturating_sub(*at) >= EVERY)
    }

    /// The connection has sent `packets` in all by `now`, None where the kernel doesn't say: the
    /// host comes first then.
    pub fn count(&mut self, packets: Option<u64>, now: u64) {
        let unknown = self.until.max(now.saturating_add(UNKNOWN));
        let Some(packets) = packets else {
            self.seen = VecDeque::from([(now, u64::MAX)]);
            self.until = unknown;
            return;
        };
        self.seen.push_back((now, packets));
        while (self.seen.get(1)).is_some_and(|(at, _)| now.saturating_sub(*at) >= SPAN) {
            self.seen.pop_front();
        }
        let Some((at, before)) = self.seen.front().copied().filter(|(at, _)| *at < now) else {
            self.until = unknown;
            return;
        };
        let (took, sent) = (now.saturating_sub(at), packets.saturating_sub(before));
        if sent.saturating_mul(SPAN) >= MANY.saturating_mul(took.max(SPAN)) {
            self.until = now.saturating_add(STAYS);
        } else if sent >= MANY && took >= SPAN.saturating_mul(2) {
            // After a while without a look: they may all have been sent just now.
            self.until = unknown;
        }
    }

    /// Whether the host uses it at `now`.
    pub fn is(&self, now: u64) -> bool {
        now < self.until
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whether the host counts as using a connection that sends a packet every so often, at each
    /// look from `from` to `to`.
    fn looks(busy: &mut Busy, every: u64, from: u64, to: u64) -> Vec<bool> {
        let mut said = Vec::new();
        for now in (from..to).step_by(5_000) {
            if busy.is_due(now) {
                busy.count(Some(now / every), now);
                said.push(busy.is(now));
            }
        }
        said
    }

    #[test]
    fn a_call_or_a_download_counts_and_what_a_connection_sends_by_itself_does_not() {
        let mut busy = Busy::default();
        let said = looks(&mut busy, 100_000, 1_000_000, 5_000_000);
        assert!(said[0] && !said[10..].contains(&true), "{said:?}");
        // A call: seen within 60 ms, and for 1 s after its end.
        let said = looks(&mut busy, 20_000, 5_000_000, 7_000_000);
        assert!(!said[3..].contains(&false), "{said:?}");
        let said = looks(&mut busy, u64::MAX, 7_000_000, 12_000_000);
        let stays = said.iter().take_while(|b| **b).count();
        assert!((48..=52).contains(&stays), "{said:?}");
        assert!(!said[stays..].contains(&true));
        // A download, at the first look.
        assert!(!busy.is(12_000_000));
        busy.count(Some(0), 12_000_000);
        busy.count(Some(4), 12_020_000);
        assert!(busy.is(12_020_000));
    }

    #[test]
    fn what_is_not_known_is_the_host_s() {
        let mut busy = Busy::default();
        busy.count(Some(5), 1_000_000);
        assert!(busy.is(1_100_000) && !busy.is(1_200_000));
        // A while without a look, in which next to nothing was sent, or more.
        busy.count(Some(7), 9_000_000);
        assert!(!busy.is(9_000_000));
        busy.count(Some(12), 19_000_000);
        assert!(busy.is(19_100_000) && !busy.is(19_200_000));
        busy.count(None, 20_000_000);
        assert!(busy.is(20_100_000));
        busy.count(Some(12), 20_100_000);
        assert!(busy.is(20_100_000) && !busy.is(20_200_000));
    }
}
