//! Whether the host uses its own connection on the card, by the packets it sends there: steadily, as
//! a call does with some 50 a second. A download shows too, as each few packets of it are
//! acknowledged. What a computer sends that nobody uses is a packet now and then, or some at once,
//! and doesn't count, and what comes in says less: a network's greetings to all.

use std::collections::VecDeque;

/// How often the packets are counted, in microseconds.
const EVERY: u64 = 20_000;
/// The time looked back on, in microseconds, and how much of it is to have packets, each of which
/// stands for so much: 25 a second are the fewest that count. Packets sent at once stand for no more
/// than one does.
const SPAN: u64 = 200_000;
const STEADY: u64 = 190_000;
const PACKET: u64 = 40_000;
/// How long the host counts as using it after that, in microseconds: a call has shorter silences.
const STAYS: u64 = 1_000_000;
/// The same where that isn't known.
const UNKNOWN: u64 = 200_000;

/// What was counted.
#[derive(Clone, Debug, Default)]
pub struct Busy {
    /// When it was counted last, and how many the connection had sent by then.
    last: Option<(u64, u64)>,
    /// The looks that found packets, and how much time those stand for.
    found: VecDeque<(u64, u64)>,
    /// Until when the host counts as using it.
    until: u64,
}

impl Busy {
    /// Whether it is time to count at `now`.
    pub fn is_due(&self, now: u64) -> bool {
        (self.last).is_none_or(|(at, _)| now.saturating_sub(at) >= EVERY)
    }

    /// The connection has sent `packets` in all by `now`, None where the kernel doesn't say: the
    /// host comes first then.
    pub fn count(&mut self, packets: Option<u64>, now: u64) {
        let unknown = self.until.max(now.saturating_add(UNKNOWN));
        let before = self.last.replace((now, packets.unwrap_or(u64::MAX)));
        let (Some(packets), Some((at, before))) = (packets, before) else {
            self.until = unknown;
            return;
        };
        let took = now.saturating_sub(at);
        let stands = packets.saturating_sub(before).saturating_mul(PACKET);
        if took >= SPAN {
            // After a while without a look: enough for all of it, or all at once.
            self.found.clear();
            if stands >= took {
                self.until = unknown;
            }
            return;
        }
        if stands > 0 {
            // They may have gone at any time since the last look.
            let most = took.saturating_add(PACKET.saturating_sub(EVERY));
            self.found.push_back((now, stands.min(most)));
        }
        self.found.retain(|(at, _)| now.saturating_sub(*at) < SPAN);
        if self.found.iter().map(|(_, stands)| stands).sum::<u64>() >= STEADY {
            self.until = now.saturating_add(STAYS);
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

    /// Whether the host counts as using its connection, on which it has sent as many packets as
    /// `sent` says, at each look from `from` to `to`, one every so often.
    fn looks(busy: &mut Busy, every: u64, from: u64, to: u64, sent: fn(u64) -> u64) -> Vec<bool> {
        let mut said = Vec::new();
        for now in (from..to).step_by(usize::try_from(every).unwrap()) {
            assert!(busy.is_due(now));
            busy.count(Some(sent(now)), now);
            said.push(busy.is(now));
        }
        said
    }

    /// One that has nothing to say of the time before.
    fn quiet() -> Busy {
        let mut busy = Busy::default();
        let said = looks(&mut busy, EVERY, 1_000_000, 2_000_000, |_| 0);
        assert!(said[0] && !said[10..].contains(&true), "{said:?}");
        busy
    }

    #[test]
    fn a_call_counts_and_for_a_second_after() {
        // 50 packets a second, and 25 of 40 ms each.
        for (sent, within) in [
            ((|now| now / 20_000) as fn(u64) -> u64, 6),
            (|now| now / 40_000, 11),
        ] {
            let mut busy = quiet();
            busy.count(Some(sent(2_000_000)), 2_000_000);
            let said = looks(&mut busy, EVERY, 2_020_000, 6_000_000, sent);
            assert!(!said[within..].contains(&false), "{said:?}");
            let ended = busy.last.unwrap().1;
            for now in (6_000_000..9_000_000).step_by(20_000) {
                busy.count(Some(ended), now);
                assert!(busy.is(now) || now >= 6_960_000, "{now}");
            }
            assert!(!busy.is(7_200_000));
        }
        // The same where the looks are further apart.
        let mut busy = quiet();
        busy.count(Some(100), 2_000_000);
        let said = looks(&mut busy, 50_000, 2_050_000, 6_000_000, |now| now / 20_000);
        assert!(!said[2..].contains(&false), "{said:?}");
    }

    #[test]
    fn a_download_counts_within_100_ms() {
        let mut busy = quiet();
        let sent = |now| (now - 2_000_000) / 400;
        let said = looks(&mut busy, EVERY, 2_000_000, 4_000_000, sent);
        assert_eq!(said.iter().position(|b| *b), Some(5));
        assert!(!said[5..].contains(&false), "{said:?}");
    }

    #[test]
    fn what_a_computer_sends_that_nobody_uses_does_not_count() {
        // A packet every 150 ms, and 12 within 30 ms every 1.5 s.
        let sent = |now: u64| {
            let (bursts, since) = (now / 1_500_000, now % 1_500_000);
            now / 150_000 + bursts * 12 + (since / 2_500).min(12)
        };
        for every in [EVERY, 30_000, 40_000] {
            let mut busy = quiet();
            busy.last = Some((2_000_000, sent(2_000_000)));
            let said = looks(&mut busy, every, 2_000_000 + every, 20_000_000, sent);
            assert!(!said.contains(&true), "{every}: {said:?}");
        }
    }

    #[test]
    fn what_is_not_known_is_the_host_s() {
        let mut busy = Busy::default();
        busy.count(Some(5), 1_000_000);
        assert!(busy.is(1_100_000) && !busy.is(1_200_000));
        // A while without a look, in which few were sent, or more.
        busy.count(Some(25), 9_000_000);
        assert!(!busy.is(9_000_000));
        busy.count(Some(75), 10_000_000);
        assert!(busy.is(10_100_000) && !busy.is(10_200_000));
        busy.count(None, 20_000_000);
        assert!(busy.is(20_100_000));
        busy.count(Some(12), 20_100_000);
        assert!(busy.is(20_100_000) && !busy.is(20_200_000));
    }
}
