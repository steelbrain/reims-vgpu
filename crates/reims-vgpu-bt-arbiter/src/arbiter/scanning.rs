//! The stacks' scans on R's one ([`crate::scan`]).
//!
//! - **Parameters** are each stack's own, kept here and refused here as a controller refuses
//!   them (7.8.10, 7.8.64); R is given the merged ones when a stack's scan starts or stops.
//! - **Enables** turn a stack's part of R's scan on or off: R's scan is turned off, given its
//!   new parameters and turned on again where the merged scan changed, and the stack's answer
//!   is R's last; where R refuses, the stack's scan is as it was. A stack starting to scan
//!   while R filters duplicates has R's scan started afresh, so that R's filter forgets what
//!   the other stack was told.
//! - **Durations and periods** are kept here, R scanning without them: a stack's duration ends
//!   its part, with LE Scan Timeout where it has no period, and its period starts it again,
//!   its duplicate filter afresh where it asked for that.
//! - **Reports** go to each stack scanning that takes them by its own filter policy, scan type
//!   and accept list entries, past its own duplicate filter, in its own form.
//! - **Accept-list creates** are scans: a stack's create on the filter accept list adds a
//!   passive scan over the stack's own entries to R's, and the first connectable advertising
//!   from one of them becomes the stack's create to that peer.

use super::{Arbiter, Stack, Step, Sync, Then};
use crate::conn::EXT_CREATE;
use crate::hci::{self, Command, u8_at, u16_at};
use crate::scan::{self, Enable, Merged, Params, Part, Phy, Report, Seen};

/// The kind counted where R refused a step of the arbiter's own making its scan again.
const SCAN_REFUSED: &str = "R refused the merged scan's parameters or enable";

/// A stack's scan, as it asked for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Share {
    /// Its parameters.
    pub(super) params: Params,
    /// Its last enable.
    pub(super) enable: Enable,
    /// Whether it enabled scanning with the extended command, so takes the extended reports.
    extended: bool,
    /// Whether it scans now: enabled, and within its duration.
    pub(super) running: bool,
    /// When its duration ends.
    ends: Option<u64>,
    /// When its next period starts.
    restarts: Option<u64>,
}

impl Default for Share {
    fn default() -> Share {
        Share {
            params: Params::DEFAULT,
            enable: Enable::default(),
            extended: false,
            running: false,
            ends: None,
            restarts: None,
        }
    }
}

/// A stack's scan and its duplicate filter.
#[derive(Clone, Debug)]
pub(super) struct StackScan {
    /// Its scan.
    pub(super) share: Share,
    /// Its duplicate filter, at most [`super::Config::seen`] advertisers.
    pub(super) seen: Seen,
}

impl StackScan {
    /// A stack not scanning, its filter remembering at most `seen` advertisers.
    pub(super) fn new(seen: usize) -> StackScan {
        StackScan {
            share: Share::default(),
            seen: Seen::new(seen),
        }
    }
}

/// R's scan, as its last answers left it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct RealScan {
    /// Whether R scans.
    pub(super) on: bool,
    /// Whether R filters duplicates.
    dups: bool,
    /// The parameters R took last, if any.
    params: Option<Params>,
    /// The parameters of the step in flight, R's once it takes them.
    sending: Option<Params>,
}

/// Whether accept-list create `c`'s scan timing is a create's (7.8.12, 7.8.66): interval and
/// window at least 4, the window no longer than the interval.
pub(super) fn seeks_validly(c: &Command) -> bool {
    let Some(part) = seek_part(c) else {
        return false;
    };
    [part.params.one_m, part.params.coded]
        .into_iter()
        .flatten()
        .all(|p| p.interval >= 0x0004 && (0x0004..=p.interval).contains(&p.window))
}

/// The scan an accept-list create `c` looks for its peer with: passive, on its scan timing (LE
/// Extended Create Connection's first PHY's, on LE Coded where it names only that), over the
/// stack's accept list. None where it names no PHY a scan has.
fn seek_part(c: &Command) -> Option<Part> {
    let p = &c.params;
    let (phys, interval, window) = if c.opcode == EXT_CREATE {
        (u8_at(p, 9), u16_at(p, 10), u16_at(p, 12))
    } else {
        (scan::PHY_1M, u16_at(p, 0), u16_at(p, 2))
    };
    let phy = Some(Phy {
        active: false,
        interval,
        window,
    });
    let (one_m, coded) = if phys & scan::PHY_1M != 0 {
        (phy, None)
    } else if phys & scan::PHY_CODED != 0 {
        (None, phy)
    } else {
        return None;
    };
    let params = Params {
        own: 0,
        policy: 0x01,
        one_m,
        coded,
    };
    Some(Part {
        params,
        dups_once: false,
    })
}

/// Accept-list create `c` made a create to `(kind, address)`: no filter accept list, that peer.
fn direct_create(c: &Command, kind: u8, address: [u8; 6]) -> Command {
    let mut c = c.clone();
    let (policy_at, peer_at): (usize, usize) = if c.opcode == EXT_CREATE {
        (0, 2)
    } else {
        (4, 5)
    };
    if let Some(policy) = c.params.get_mut(policy_at) {
        *policy = 0;
    }
    let peer = std::iter::once(kind).chain(address);
    for (i, b) in peer.enumerate() {
        if let Some(at) = c.params.get_mut(peer_at.saturating_add(i)) {
            *at = b;
        }
    }
    c
}

impl Arbiter {
    /// Whether R scans with the extended commands: R has them and took them at its init.
    fn ext_scan(&self) -> bool {
        self.claims.as_ref().is_some_and(|c| c.ext_scan)
    }

    /// R's scan as the stacks make it now: the parts of the stacks scanning and of their
    /// accept-list creates, under the host's own address type; none while a hold keeps it off.
    fn wanted_scan(&self) -> Option<Merged> {
        if self.holds != 0 {
            return None;
        }
        let mut parts = Vec::new();
        for stack in [Stack::Host, Stack::Guest] {
            let share = self.scans.get(stack).share;
            if share.running {
                parts.push(Part {
                    params: share.params,
                    dups_once: share.enable.dups == 1,
                });
            }
            if let Some(part) = self.seeking.get(stack).as_ref().and_then(seek_part) {
                parts.push(part);
            }
        }
        scan::merge(self.scans.host.share.params.own, &parts)
    }

    /// A stack's scan command, planned: true where `c` was one. Parameters are kept here;
    /// an enable goes onto R's merged scan.
    pub(super) fn plan_scan(&mut self, stack: Stack, c: &Command) -> bool {
        let op = c.opcode;
        let coded = self.claims.as_ref().is_some_and(|k| k.coded());
        let on = self.scans.get(stack).share.enable.on;
        match op {
            scan::PARAMS | scan::EXT_PARAMS if on => {
                // Not while scanning (7.8.10, 7.8.64).
                self.reply(stack, op, hci::COMMAND_DISALLOWED);
            }
            scan::PARAMS | scan::EXT_PARAMS => {
                let parsed = if op == scan::PARAMS {
                    scan::legacy_params(&c.params)
                } else {
                    scan::ext_params(&c.params, coded)
                };
                let status = match parsed {
                    Ok(params) => {
                        self.scans.get_mut(stack).share.params = params;
                        hci::SUCCESS
                    }
                    Err(status) => status,
                };
                self.reply(stack, op, status);
            }
            scan::ENABLE | scan::EXT_ENABLE => {
                let parsed = if op == scan::ENABLE {
                    scan::legacy_enable(&c.params)
                } else {
                    scan::ext_enable(&c.params)
                };
                match parsed {
                    Ok(e) => self.enable_scan(stack, op, e),
                    Err(status) => self.reply(stack, op, status),
                }
            }
            _ => return false,
        }
        true
    }

    /// `stack` enables or disables its scan with `e`, by `op`: its part of R's scan changes,
    /// and R's scan is made again; R's last answer is the stack's.
    fn enable_scan(&mut self, stack: Stack, op: u16, e: Enable) {
        let now = self.now;
        let s = self.scans.get_mut(stack);
        let prior = s.share;
        let starting = e.on && !prior.running;
        if e.on && !prior.enable.on {
            s.seen.clear();
        }
        let timed = e.on && e.duration != 0;
        s.share = Share {
            params: prior.params,
            enable: e,
            extended: op == scan::EXT_ENABLE,
            running: e.on,
            ends: timed.then(|| now.saturating_add(e.duration_ms())),
            restarts: (timed && e.period != 0).then(|| now.saturating_add(e.period_ms())),
        };
        let steps = vec![
            Step::sync(Sync::ScanOff(starting), Then::Needed(stack, op)),
            Step::sync(Sync::ScanParams, Then::Needed(stack, op)),
            Step::sync(Sync::ScanOn, Then::AnswerAs(stack, op)),
        ];
        let steps = steps
            .into_iter()
            .map(|step| step.reverting(stack, prior))
            .collect();
        if !self.script(stack, steps) {
            self.scans.get_mut(stack).share = prior;
            self.reply(stack, op, hci::COMMAND_DISALLOWED);
        }
    }

    /// R's scan is to follow what changed outside any stack's plan (a create's hold ended, an
    /// accept-list create came or went, a duration or period): steps of the arbiter's own,
    /// unless such steps are queued already.
    pub(super) fn rescan(&mut self) {
        let queued = self
            .own
            .iter()
            .any(|s| s.sync == Some(Sync::ScanOff(false)));
        if queued {
            return;
        }
        for sync in [Sync::ScanOff(false), Sync::ScanParams, Sync::ScanOn] {
            let step = Step::sync(sync, Then::Quiet(SCAN_REFUSED)).always();
            self.own_step(step);
        }
    }

    /// The command a scan step makes now, if any ([`Sync::ScanOff`], [`Sync::ScanParams`],
    /// [`Sync::ScanOn`]).
    pub(super) fn scan_sync(&mut self, sync: Sync) -> Option<Command> {
        let ext = self.ext_scan();
        let wanted = self.wanted_scan();
        let real = self.real_scan;
        match sync {
            Sync::ScanOff(afresh) => {
                let changed = wanted.is_none_or(|w| {
                    real.params != Some(w.params) || real.dups != w.dups || (afresh && real.dups)
                });
                (real.on && changed).then(|| scan::enable_command(ext, false, false))
            }
            Sync::ScanParams => {
                let w = wanted.filter(|w| !real.on && real.params != Some(w.params))?;
                self.real_scan.sending = Some(w.params);
                Some(scan::params_command(ext, &w))
            }
            Sync::ScanOn => {
                let w = wanted.filter(|w| !real.on && real.params == Some(w.params))?;
                Some(scan::enable_command(ext, true, w.dups))
            }
            _ => None,
        }
    }

    /// What R's answer to `step` changed of its scan.
    pub(super) fn scan_effects(&mut self, step: &Step, failed: bool) {
        let c = &step.command;
        match c.opcode {
            scan::PARAMS | scan::EXT_PARAMS => {
                let sent = self.real_scan.sending.take();
                if !failed {
                    self.real_scan.params = sent;
                }
            }
            scan::ENABLE | scan::EXT_ENABLE if !failed => {
                self.real_scan.on = u8_at(&c.params, 0) != 0;
                self.real_scan.dups = u8_at(&c.params, 1) != 0;
            }
            _ => {}
        }
    }

    /// Whether R's scan, as R last took its parameters, is filtered by the accept list.
    pub(super) fn real_scan_filtered(&self) -> bool {
        self.real_scan.params.is_some_and(|p| p.policy & 0x01 != 0)
    }

    /// When a stack's scan next starts or stops by its duration or period.
    pub(super) fn scan_deadline(&self) -> Option<u64> {
        [Stack::Host, Stack::Guest]
            .into_iter()
            .filter_map(|stack| {
                let s = self.scans.get(stack).share;
                if s.running {
                    s.ends
                } else if s.enable.on {
                    s.restarts
                } else {
                    None
                }
            })
            .min()
    }

    /// The stacks' durations and periods that are due: a scan whose duration ended stops,
    /// with LE Scan Timeout where it has no period; one whose period came starts again. True
    /// where one did.
    pub(super) fn scan_timers(&mut self) -> bool {
        let now = self.now;
        let mut moved = false;
        for stack in [Stack::Host, Stack::Guest] {
            let s = self.scans.get_mut(stack);
            let share = s.share;
            let mut timeout = false;
            if share.running && share.ends.is_some_and(|t| now >= t) {
                s.share.running = false;
                s.share.ends = None;
                if share.restarts.is_none() {
                    s.share.enable.on = false;
                    timeout = true;
                }
                moved = true;
            } else if !share.running && share.enable.on && share.restarts.is_some_and(|t| now >= t)
            {
                s.share.running = true;
                s.share.ends = Some(now.saturating_add(share.enable.duration_ms()));
                s.share.restarts = Some(now.saturating_add(share.enable.period_ms()));
                if share.enable.dups == 2 {
                    s.seen.clear();
                }
                moved = true;
            }
            if timeout {
                self.deliver_le(stack, &[scan::TIMEOUT]);
            }
        }
        if moved {
            self.rescan();
        }
        moved
    }

    /// R's advertising reports: each goes to an accept-list create looking for its
    /// advertiser, and to each stack scanning that takes it, in that stack's form.
    pub(super) fn reports(&mut self, params: &[u8]) {
        for r in scan::reports(params) {
            self.seek(&r);
            for stack in [Stack::Host, Stack::Guest] {
                self.report_to(stack, &r);
            }
        }
    }

    /// `stack` gets `r` where it scans and takes it: by its filter policy, its scan type and
    /// its accept list, then its duplicate filter.
    fn report_to(&mut self, stack: Stack, r: &Report) {
        let share = self.scans.get(stack).share;
        if !share.running {
            return;
        }
        let accepts = self.accept.holds(stack, r.kind, r.address);
        if !r.taken(share.params.policy, share.params.active(), accepts) {
            return;
        }
        if share.enable.dups != 0 && !self.scans.get_mut(stack).seen.fresh(r) {
            return;
        }
        let event = if share.extended {
            Some(r.extended())
        } else {
            r.legacy()
        };
        if let Some(e) = event {
            self.deliver_le(stack, &e);
        }
    }

    /// An accept-list create sees its peer: connectable advertising from an advertiser on the
    /// stack's own accept list. The create becomes one to that peer and waits for R as any
    /// create does; the host's first where both look for it.
    fn seek(&mut self, r: &Report) {
        if !r.connectable() || r.scan_response() {
            return;
        }
        for stack in [Stack::Host, Stack::Guest] {
            let looking = self.seeking.get(stack).is_some();
            if !looking || !self.accept.holds(stack, r.kind, r.address) {
                continue;
            }
            if let Some(c) = self.seeking.get_mut(stack).take() {
                self.wait_create(stack, direct_create(&c, r.kind, r.address));
                self.rescan();
            }
            return;
        }
    }
}

#[cfg(test)]
mod tests;
