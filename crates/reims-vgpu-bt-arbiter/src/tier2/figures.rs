//! Tier 2's figures and the pass line of each item, as the planner set them: nearest-rank
//! percentiles of nanosecond samples, and each verdict from them. A run inside a VM can only add
//! time (a preempted vCPU, an IPI exit on a wakeup across vCPUs), so a p99 or a max read there is
//! an UPPER BOUND, and INCONCLUSIVE is never a pass.

/// One millisecond, in nanoseconds: the hop's pass line (hole 3(a)).
pub const MS: u64 = 1_000_000;

/// How long the host's create waits behind the guest's at most, in nanoseconds: the arbiter's
/// [`crate::arbiter::PREEMPT_MS`].
pub const PREEMPT_NS: u64 = crate::arbiter::PREEMPT_MS.saturating_mul(MS);

/// An item's verdict.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// Its pass line held.
    Pass,
    /// Its pass line failed where the run's layer cannot be the cause.
    Fail,
    /// Its pass line failed only where the VM's layer can add the difference: a bare run
    /// decides. Never a pass.
    Inconclusive,
    /// It did not run, with a reason.
    NotRun,
    /// The harness missed: neither a pass nor a fail.
    Void,
}

impl Verdict {
    /// The word printed for it.
    pub fn word(self) -> &'static str {
        match self {
            Verdict::Pass => "PASS",
            Verdict::Fail => "FAIL",
            Verdict::Inconclusive => "INCONCLUSIVE",
            Verdict::NotRun => "NOT RUN",
            Verdict::Void => "VOID",
        }
    }

    /// Both verdicts as one: the worse, in the order pass, inconclusive, fail.
    pub fn and(self, other: Verdict) -> Verdict {
        let rank = |v: Verdict| match v {
            Verdict::Pass => 0,
            Verdict::Inconclusive => 1,
            Verdict::NotRun => 2,
            Verdict::Fail => 3,
            Verdict::Void => 4,
        };
        if rank(other) > rank(self) {
            other
        } else {
            self
        }
    }
}

/// A sample's spread: its count, p50, p99 and max.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Spread {
    /// How many samples.
    pub n: usize,
    /// The median.
    pub p50: u64,
    /// The 99th percentile: an upper bound inside a VM.
    pub p99: u64,
    /// The largest: an upper bound inside a VM.
    pub max: u64,
}

/// The nearest-rank percentile `p` (1 to 100) of `sorted`, ascending.
pub fn percentile(sorted: &[u64], p: usize) -> Option<u64> {
    let n = sorted.len();
    if n == 0 || p == 0 || p > 100 {
        return None;
    }
    // ceil(p * n / 100), 1-based.
    let rank = p.checked_mul(n)?.checked_add(99)?.checked_div(100)?;
    sorted.get(rank.checked_sub(1)?).copied()
}

/// The spread of `samples`; None where there are none.
pub fn spread(samples: &[u64]) -> Option<Spread> {
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    Some(Spread {
        n: sorted.len(),
        p50: percentile(&sorted, 50)?,
        p99: percentile(&sorted, 99)?,
        max: *sorted.last()?,
    })
}

/// The gaps between consecutive `times`, in their order.
pub fn gaps(times: &[u64]) -> Vec<u64> {
    times
        .windows(2)
        .filter_map(|w| match w {
            [a, b] => Some(b.saturating_sub(*a)),
            _ => None,
        })
        .collect()
}

/// Nanoseconds as microseconds, for printing.
pub fn us(ns: u64) -> u64 {
    ns.checked_div(1000).unwrap_or(0)
}

/// R1's verdict: the host's keyboard reconnect with the guest idle (`alone`) and with the
/// guest's create to an absent peer pending (`beside`), `rtt` the host's command round trip
/// through the arbiter. PASS where both p50 and p99 beside stay within alone's plus
/// [`PREEMPT_NS`] and two round trips, and every round connected (`missed` none); else FAIL.
pub fn r1(alone: &Spread, beside: &Spread, rtt: u64, missed: usize) -> Verdict {
    let margin = PREEMPT_NS.saturating_add(rtt.saturating_mul(2));
    let within = beside.p50 <= alone.p50.saturating_add(margin)
        && beside.p99 <= alone.p99.saturating_add(margin);
    if within && missed == 0 {
        Verdict::Pass
    } else {
        Verdict::Fail
    }
}

/// Hole 3(a)'s verdict for one run of the hop's samples: FAIL where the p50 is 1 ms or more,
/// which the VM cannot add; PASS where the p99 and the max are both under 1 ms; else
/// INCONCLUSIVE (the p99 or the max over 1 ms, the p50 under it), which a bare run decides.
pub fn hop(s: &Spread) -> Verdict {
    if s.p50 >= MS {
        Verdict::Fail
    } else if s.p99 < MS && s.max < MS {
        Verdict::Pass
    } else {
        Verdict::Inconclusive
    }
}

/// Item 5's gap line: the flood run's worst gap against the idle run's. PASS where it is no
/// worse; INCONCLUSIVE where it is worse only in a second the guest's vCPUs lost time to the
/// host (`stolen`); else FAIL.
pub fn audio_gap(idle_worst: u64, flood_worst: u64, stolen: bool) -> Verdict {
    if flood_worst <= idle_worst {
        Verdict::Pass
    } else if stolen {
        Verdict::Inconclusive
    } else {
        Verdict::Fail
    }
}

/// Whether `seqs` are 0, 1, 2 ... `n - 1` in order: every packet numbered, none lost, none out of
/// order.
pub fn in_order(seqs: &[u32], n: usize) -> bool {
    seqs.len() == n
        && seqs
            .iter()
            .enumerate()
            .all(|(i, s)| usize::try_from(*s).is_ok_and(|s| s == i))
}
