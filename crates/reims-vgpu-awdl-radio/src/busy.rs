//! Whether the host uses its own connection on the card, by the packets it sends there. What comes in
//! says less: a network's greetings to all come in on a connection that nobody uses. A download
//! shows too, as each few packets of it are acknowledged.

/// How often the packets are counted, in microseconds.
const EVERY: u64 = 100_000;
/// How many of them in that time are more than a connection sends by itself: a call has 5 and more.
const MANY: u64 = 3;
/// How long the host counts as using it after that, in microseconds: a page is read meanwhile.
const STAYS: u64 = 2_000_000;

/// What was counted.
#[derive(Clone, Copy, Debug, Default)]
pub struct Busy {
    /// When, and how many the connection had sent by then.
    last: Option<(u64, u64)>,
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
        let Some(packets) = packets else {
            self.last = Some((now, u64::MAX));
            self.until = self.until.max(now.saturating_add(EVERY.saturating_mul(2)));
            return;
        };
        let (at, before) = self.last.replace((now, packets)).unwrap_or((0, 0));
        let took = now.saturating_sub(at);
        // After a while without a look nothing is known until the next one.
        if at == 0 || took >= EVERY.saturating_mul(4) {
            self.until = self.until.max(now.saturating_add(EVERY.saturating_mul(2)));
            return;
        }
        let sent = packets.saturating_sub(before);
        if sent.saturating_mul(EVERY) >= MANY.saturating_mul(took) {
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

    /// Whether the host counts as using a connection that sends a packet every so often, at each
    /// look from `from` to `to`.
    fn looks(busy: &mut Busy, every: u64, from: u64, to: u64) -> Vec<bool> {
        let mut said = Vec::new();
        for now in (from..to).step_by(10_000) {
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
        assert!(said[0] && !said[3..].contains(&true), "{said:?}");
        // A call: seen within two looks, and for 2 s after its end.
        let said = looks(&mut busy, 20_000, 5_000_000, 7_000_000);
        assert!(!said[2..].contains(&false), "{said:?}");
        let said = looks(&mut busy, u64::MAX, 7_000_000, 12_000_000);
        let stays = said.iter().take_while(|b| **b).count();
        assert!((19..=21).contains(&stays), "{said:?}");
        assert!(!said[stays..].contains(&true));
        // Nothing is known after a while without a look, so the host comes first.
        assert!(busy.is_due(60_000_000) && !busy.is(60_000_000));
        busy.count(Some(0), 60_000_000);
        assert!(busy.is(60_000_000) && !busy.is(60_300_000));
        busy.count(None, 60_300_000);
        assert!(busy.is(60_400_000));
        busy.count(Some(7), 60_400_000);
        assert!(busy.is(60_400_000) && !busy.is(60_600_000));
    }
}
