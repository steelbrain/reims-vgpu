//! The stacks' lists and address resolution on R's ([`crate::lists`]), and the holds their
//! writes take of what R does for the other stack (R5).
//!
//! R refuses a write of a list while an operation uses it (volume 4, part E, 7.8.15 to 7.8.17,
//! 7.8.38 to 7.8.40, 7.8.44, 7.8.77). Where the writer's own scanning, advertising or create
//! uses it, the writer gets Command Disallowed, as from a controller of its own. Where only
//! the other stack's do, the arbiter holds R for the write: the write's plan goes onto R before
//! any other steps, pauses R's scan, the sets and the host's legacy advertising that use the
//! list (and on the resolving list with resolution on, or address resolution's switch, the
//! create on R, which waits again), makes the write, and puts back what it paused.
//!
//! Address resolution is on in R while either stack has it on, so a stack that turned it off
//! still gets the other stack's peers' identities resolved in R's events (R6, a divergence the
//! arbiter keeps, tested).

use super::le::{PAUSE_REFUSED, RESTORE_REFUSED};
use super::{Arbiter, HOLD_CREATE, Stack, Step, Sync, Then, Use, hold_bit};
use crate::adv::{SET_ENABLE, set_enables};
use crate::hci::{self, Command, u8_at};
use crate::lists::{self, Key, Write};

/// LE Clear Filter Accept List.
const ACCEPT_CLEAR: u16 = 0x2010;
/// LE Add Device To Filter Accept List.
const ACCEPT_ADD: u16 = 0x2011;
/// LE Remove Device From Filter Accept List.
const ACCEPT_REMOVE: u16 = 0x2012;
/// LE Add Device To Resolving List.
const RESOLVING_ADD: u16 = 0x2027;
/// LE Remove Device From Resolving List.
const RESOLVING_REMOVE: u16 = 0x2028;
/// LE Clear Resolving List.
const RESOLVING_CLEAR: u16 = 0x2029;
/// LE Read Peer Resolvable Address.
const PEER_RPA: u16 = 0x202b;
/// LE Read Local Resolvable Address.
const LOCAL_RPA: u16 = 0x202c;
/// LE Set Address Resolution Enable.
const RESOLUTION: u16 = 0x202d;
/// LE Set Privacy Mode.
const PRIVACY_MODE: u16 = 0x204e;
/// LE Create Connection Cancel.
const CREATE_CANCEL: u16 = 0x200e;
/// LE Set Advertising Enable.
const LEGACY_ENABLE: u16 = 0x200a;

/// The kind counted where a stack added a resolving entry for a peer the other stack holds with
/// other keys: R has one entry for a peer, which keeps the first's keys.
pub(super) const KEPT_FIRST_KEYS: &str =
    "a resolving entry for a peer the other stack holds with other keys: the first's kept";

/// The steps a hold puts around its write: five that pause, six that put back.
const HOLD_STEPS: usize = 11;

/// A list command's entry's parameters: its key, as the removals take it.
fn key_params((kind, address): Key) -> Vec<u8> {
    std::iter::once(kind).chain(address).collect()
}

impl Arbiter {
    /// A stack's command on R's lists or address resolution, planned: true where `c` was one.
    pub(super) fn plan_lists(&mut self, stack: Stack, c: &Command) -> bool {
        match c.opcode {
            ACCEPT_ADD | ACCEPT_REMOVE | ACCEPT_CLEAR => self.list_write(stack, c, Use::AcceptList),
            RESOLVING_ADD | RESOLVING_REMOVE | RESOLVING_CLEAR | PRIVACY_MODE => {
                self.list_write(stack, c, Use::Resolving);
            }
            PEER_RPA | LOCAL_RPA => self.rpa_read(stack, c),
            RESOLUTION => self.resolution_write(stack, c),
            _ => return false,
        }
        true
    }

    /// Whether `stack`'s own scanning, advertising or create uses what `u` names, so that a
    /// controller of its own would refuse its write of it.
    pub(super) fn own_view_uses(&self, stack: Stack, u: Use) -> bool {
        let share = self.scans.get(stack).share;
        let scanning = share.enable.on;
        let seeking = self.seeking.get(stack).is_some();
        let creating =
            seeking || self.waiting.get(stack).is_some() || self.creating_of() == Some(stack);
        let legacy = stack == Stack::Host && self.host_adv.is_some();
        let advertising = self.sets.any_enabled(stack) || legacy;
        match u {
            Use::AcceptList => {
                (scanning && share.params.policy & 0x01 != 0)
                    || seeking
                    || self.sets.any_filtered(stack)
                    || (legacy && self.host_adv_filter != 0)
            }
            Use::Resolving => *self.resolution.get(stack) && (scanning || creating || advertising),
            Use::Resolution => scanning || creating || advertising,
            Use::Random => scanning || creating || legacy,
        }
    }

    /// Whether `stack`'s write of what `u` names is refused as its own controller refuses it:
    /// its own scanning, advertising or create uses it. A stack's Reset ends those uses, so its
    /// writes while it resets are never refused for them ([`super::reset`]).
    fn refuses_own_use(&self, stack: Stack, u: Use) -> bool {
        !self.resetting(stack) && self.own_view_uses(stack, u)
    }

    /// A stack's write of a list: refused here where its own use holds the list; else its
    /// entries' holders change, and R is written where it must be, in a hold of what the other
    /// stack has R do with the list.
    fn list_write(&mut self, stack: Stack, c: &Command, u: Use) {
        let op = c.opcode;
        if self.refuses_own_use(stack, u) {
            return self.reply(stack, op, hci::COMMAND_DISALLOWED);
        }
        // The plan's room first, so that a write refused for it leaves the lists as they were:
        // a Clear removes at most the stack's entries one by one.
        let writes = match op {
            ACCEPT_CLEAR => self.accept.held_by(stack),
            RESOLVING_CLEAR => self.resolving.held_by(stack),
            _ => 1,
        };
        if !self.fits(stack, writes.saturating_add(HOLD_STEPS)) {
            return self.reply(stack, op, hci::COMMAND_DISALLOWED);
        }
        let key = lists::key(&c.params);
        let write = match op {
            ACCEPT_ADD => self.accept.add(stack, key, [0; 32]).0,
            ACCEPT_REMOVE => self.accept.remove(stack, key),
            ACCEPT_CLEAR => self.accept.clear(stack),
            RESOLVING_ADD => {
                let (write, differs) = self.resolving.add(stack, key, lists::irks(&c.params));
                if differs {
                    self.counts.note(KEPT_FIRST_KEYS);
                }
                write
            }
            RESOLVING_REMOVE => self.resolving.remove(stack, key),
            RESOLVING_CLEAR => self.resolving.clear(stack),
            _ => {
                // LE Set Privacy Mode, on an entry of the stack's own.
                let entry = self.resolving.get(&key);
                if entry.is_some_and(|e| e.holders.has(stack)) {
                    Write::Send
                } else {
                    Write::Answer(hci::UNKNOWN_CONNECTION)
                }
            }
        };
        let body = match write {
            Write::Answer(status) => return self.reply(stack, op, status),
            Write::Send => vec![Step::new(c.clone(), Then::Answer(stack))],
            Write::Clear(keys) => {
                let remove = if u == Use::AcceptList {
                    ACCEPT_REMOVE
                } else {
                    RESOLVING_REMOVE
                };
                let last = keys.len().saturating_sub(1);
                let step = |(i, k): (usize, &Key)| {
                    let then = if i == last {
                        Then::AnswerAs(stack, op)
                    } else {
                        Then::Needed(stack, op)
                    };
                    let command = Command {
                        opcode: remove,
                        params: key_params(*k),
                    };
                    Step::new(command, then)
                };
                keys.iter().enumerate().map(step).collect()
            }
        };
        if !self.held(stack, op, u, body) && matches!(op, ACCEPT_ADD | RESOLVING_ADD) {
            self.list_refused(stack, op, key);
        }
    }

    /// R did not take `stack`'s add `op` of `key`: the stack does not hold the entry.
    fn list_refused(&mut self, stack: Stack, op: u16, key: Key) {
        if op == ACCEPT_ADD {
            self.accept.refused(stack, key);
        } else {
            self.resolving.refused(stack, key);
        }
    }

    /// LE Read Peer or Local Resolvable Address: of an entry of the stack's own, R's answer;
    /// else Unknown Connection Identifier, as for an entry not in the list (7.8.42, 7.8.43).
    fn rpa_read(&mut self, stack: Stack, c: &Command) {
        let key = lists::key(&c.params);
        let held = self
            .resolving
            .get(&key)
            .is_some_and(|e| e.holders.has(stack));
        if !held {
            return self.reply(stack, c.opcode, hci::UNKNOWN_CONNECTION);
        }
        let step = Step::new(c.clone(), Then::Answer(stack));
        self.steps(stack, c.opcode, vec![step]);
    }

    /// LE Set Address Resolution Enable: the stack's own switch; R's is on while either stack's
    /// is, and changes in a hold of everything R advertises, scans or initiates.
    fn resolution_write(&mut self, stack: Stack, c: &Command) {
        let op = c.opcode;
        let on = u8_at(&c.params, 0);
        if c.params.is_empty() || on > 1 {
            return self.reply(stack, op, hci::INVALID_PARAMETERS);
        }
        if self.refuses_own_use(stack, Use::Resolution) {
            return self.reply(stack, op, hci::COMMAND_DISALLOWED);
        }
        *self.resolution.get_mut(stack) = on == 1;
        if self.wanted_resolution() == self.real_resolution {
            return self.reply(stack, op, hci::SUCCESS);
        }
        let write = Step::sync(Sync::Resolution, Then::AnswerAs(stack, op));
        if !self.held(stack, op, Use::Resolution, vec![write]) {
            *self.resolution.get_mut(stack) = self.real_resolution;
        }
    }

    /// R's address resolution as the stacks make it: on where either has it on.
    fn wanted_resolution(&self) -> bool {
        self.resolution.host || self.resolution.guest
    }

    /// `stack`'s write `body` for `op`, in a hold of what `u` names (R's scan, its sets, the
    /// host's legacy advertising and the create on R, as each uses it), then what was paused put
    /// back, which goes even where the write failed. False, keeping none, where the stack's
    /// steps have no room; the stack is then refused.
    pub(super) fn held(&mut self, stack: Stack, op: u16, u: Use, body: Vec<Step>) -> bool {
        let pause = |sync: Sync| Step::sync(sync, Then::Needed(stack, op));
        let mut steps = Vec::with_capacity(body.len().saturating_add(HOLD_STEPS));
        steps.extend([
            Step::sync(Sync::Hold(u), Then::Quiet(PAUSE_REFUSED)),
            pause(Sync::ScanOff(false)),
            pause(Sync::SetsOff(u)),
            pause(Sync::HostAdv),
            Step::sync(Sync::CreateOff(u), Then::Preempt),
        ]);
        steps.extend(body);
        let back = [
            Sync::Release,
            Sync::SetsOn,
            Sync::HostAdv,
            Sync::ScanOff(false),
            Sync::ScanParams,
            Sync::ScanOn,
        ];
        for sync in back {
            steps.push(Step::sync(sync, Then::Quiet(RESTORE_REFUSED)).always());
        }
        let fits = self.script(stack, steps);
        if !fits {
            self.reply(stack, op, hci::COMMAND_DISALLOWED);
        }
        fits
    }

    /// The hold of the plan of `of` ends (the guest's create's, for the arbiter's own).
    pub(super) fn release(&mut self, of: Option<Stack>) {
        match of {
            Some(stack) => {
                self.holds &= !hold_bit(stack);
                if self.holding == Some(stack) {
                    self.holding = None;
                }
            }
            None => self.holds &= !HOLD_CREATE,
        }
    }

    /// Whether R now does with `u`'s object what keeps its write from going: for the
    /// filter accept list, a scan filtered by it or the host's legacy advertising filtered by
    /// it; for the resolving list, anything while resolution is on; for resolution's switch and
    /// R's random address, anything.
    fn r_uses(&self, u: Use) -> bool {
        let scan = self.real_scan.on;
        match u {
            Use::AcceptList => {
                let filtered = self.real_scan_filtered();
                (scan && filtered) || (self.real_adv && self.host_adv_filter != 0)
            }
            Use::Resolving => self.real_resolution,
            Use::Resolution | Use::Random => true,
        }
    }

    /// The command a hold's step makes now, if any, for the plan of `of`.
    pub(super) fn hold_sync(&mut self, sync: Sync, of: Option<Stack>) -> Option<Command> {
        match sync {
            Sync::Hold(u) => {
                if let Some(stack) = of {
                    self.holding = Some(stack);
                    if self.r_uses(u) {
                        self.holds |= hold_bit(stack);
                    }
                }
                None
            }
            Sync::Release => {
                self.release(of);
                None
            }
            Sync::SetsOff(u) => {
                let rs = match u {
                    Use::AcceptList => self.sets.on_r(true),
                    Use::Resolving if self.real_resolution => self.sets.on_r(false),
                    Use::Resolution => self.sets.on_r(false),
                    _ => Vec::new(),
                };
                if rs.is_empty() {
                    return None;
                }
                let params = set_enables(false, rs.iter().map(|&r| (r, 0, 0)));
                self.paused = rs;
                Some(Command {
                    opcode: SET_ENABLE,
                    params,
                })
            }
            Sync::SetsOn => {
                let paused = std::mem::take(&mut self.paused);
                let back = self.sets.to_resume(&paused);
                if back.is_empty() {
                    return None;
                }
                Some(Command {
                    opcode: SET_ENABLE,
                    params: set_enables(true, back.into_iter()),
                })
            }
            Sync::HostAdv => {
                let wanted = self.holds == 0 && self.host_adv.is_some();
                if wanted == self.real_adv {
                    return None;
                }
                let off = Command {
                    opcode: LEGACY_ENABLE,
                    params: vec![0],
                };
                Some(if wanted {
                    self.host_adv.clone().unwrap_or(off)
                } else {
                    off
                })
            }
            Sync::CreateOff(u) => {
                let needs = match u {
                    Use::Resolving => self.real_resolution,
                    Use::Resolution => true,
                    _ => false,
                };
                let k = self.creating.as_mut().filter(|k| k.on_r && !k.cancelling);
                let k = k.filter(|_| needs)?;
                k.cancelling = true;
                Some(Command {
                    opcode: CREATE_CANCEL,
                    params: Vec::new(),
                })
            }
            Sync::Resolution => {
                let wanted = self.wanted_resolution();
                (wanted != self.real_resolution).then(|| Command {
                    opcode: RESOLUTION,
                    params: vec![u8::from(wanted)],
                })
            }
            Sync::ScanOff(_) | Sync::ScanParams | Sync::ScanOn => None,
        }
    }

    /// What R's answer to `step` changed of the lists and address resolution: an add R
    /// refused is not the stack's; resolution as R took it, or the stack's switch back where R
    /// refused it.
    pub(super) fn list_effects(&mut self, step: &Step, failed: bool) {
        let c = &step.command;
        let Some(stack) = step.of else {
            return;
        };
        match c.opcode {
            ACCEPT_ADD | RESOLVING_ADD if failed => {
                self.list_refused(stack, c.opcode, lists::key(&c.params));
            }
            RESOLUTION if failed => {
                *self.resolution.get_mut(stack) = self.real_resolution;
            }
            RESOLUTION => self.real_resolution = u8_at(&c.params, 0) != 0,
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests;
