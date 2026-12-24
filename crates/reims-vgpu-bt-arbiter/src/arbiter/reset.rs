//! A stack's Reset: it resets that stack's view of R alone, and R never sees it (R7). A
//! controller's Reset ends its links, its create, scan and advertising, empties its lists and
//! puts its masks back (volume 4, part E, 7.3.2); the arbiter undoes what the stack has on R,
//! each part as a command of the stack's own, planned as one, whose answer the stack never
//! hears:
//! - its links end: each is disconnected with reason 0x15, as for a device powering off
//!   (volume 1, part F), and is forgotten: R's events and data for it go to neither stack, and
//!   its Disconnection Complete frees it; its synchronous links go so too, before the ACL
//!   links they ride on, and R's synchronous requests that went to it end ([`crate::sco`]).
//!   Its packets still on R count against the stack's share until R frees them, so the
//!   stack's packets past its room meanwhile are held, in order, and its packets held before
//!   go ([`crate::buffers`]);
//! - its create that waits here ends; one on R is cancelled, and its completion goes to
//!   neither stack, a link it made being forgotten;
//! - its classic Create Connection still waiting here ends, and one R took and has not
//!   completed is cancelled ([`super::classic`]), its completion going to neither stack, a link
//!   it made being forgotten;
//! - its scan stops; its advertising sets stop and are removed, and the host's legacy
//!   advertising stops; its entries leave R's filter accept list and resolving list; its
//!   address resolution goes off; its LE event mask is the default again;
//! - what it wrote of BR/EDR's single-valued state goes, and R's is made again from the other
//!   stack's ([`super::bredr_state`]);
//! - its inquiry, periodic inquiry and remote name requests end, and R's inquiry stops where it
//!   served that stack alone ([`super::inquiry`]);
//! - for the host alone, which owns the rest of BR/EDR: page and inquiry scan go off, the event
//!   filter is cleared, and its Inquiry Cancel and Exit Periodic Inquiry Mode go as commands of
//!   its own, reaching R where R inquires for no one else.
//!
//! Nothing goes to the stack meanwhile, and its Reset is then answered with Command Complete. A
//! link R makes for the stack while it resets is forgotten and disconnected too. The other
//! stack's links, scan, advertising and entries stay as they were.
//!
//! A guest that goes (its end closed: its VM stopped, or its model let go) is detached
//! ([`Arbiter::detach_guest`]): its view resets as at its Reset, which no one hears. Its
//! packet partly read, its commands not yet planned and the packets waiting for it go at once;
//! a plan of its that R has a step of runs to its end, its answers going nowhere, and the
//! Reset follows. No guest attaches until that Reset ends ([`Arbiter::guest_may_attach`]), so
//! the next guest finds the view as at power-on and hears nothing of the last.
//!
//! A that is told to stop ends both views so ([`Arbiter::end`]): each peer hears its link end at
//! once, where it would else wait out its supervision timeout, and R scans and advertises for no
//! one. Neither stack is heard or told anything after, and once R has closed each link
//! ([`Arbiter::ended`]), R can go back to the kernel.
//!
//! The host's sleep entry ends the guest's classic links too ([`Arbiter::classic_sleep_entry`]):
//! each is disconnected with reason 0x15, its synchronous links before the ACL links they ride
//! on, by a command of the guest's own whose answer it never hears. Unlike at its Reset, the
//! guest's view stays live: R's Disconnection Complete for each link goes to the guest, so that
//! its links read as gone when the host resumes. Until the host resumes, a link R makes for the
//! guest is ended so too, and the guest's classic creates and accepts are refused with Command
//! Disallowed ([`super::bredr_state`]). The host's classic links are its own stack's to end.

use reims_vgpu_wireless::bluetooth::h4::{Limits, Splitter};

use super::le::{CREATE_CANCEL, SET_EVENT_MASK, command};
use super::scanning::StackScan;
use super::{Arbiter, End, Stack, Step, Then};
use crate::conn::DEFAULT_MASK;
use crate::hci::{self, Command};
use crate::owners::MAX_OWNED;

/// Disconnect.
const DISCONNECT: u16 = 0x0406;
/// Create Connection Cancel.
const CREATE_CONNECTION_CANCEL: u16 = 0x0408;
/// Inquiry Cancel.
const INQUIRY_CANCEL: u16 = 0x0402;
/// Exit Periodic Inquiry Mode.
const EXIT_PERIODIC_INQUIRY: u16 = 0x0404;
/// Set Event Filter.
const SET_EVENT_FILTER: u16 = 0x0c05;
/// Write Scan Enable.
const WRITE_SCAN_ENABLE: u16 = 0x0c1a;
/// LE Set Advertising Enable.
const LEGACY_ENABLE: u16 = 0x200a;
/// LE Clear Filter Accept List.
const ACCEPT_CLEAR: u16 = 0x2010;
/// LE Clear Resolving List.
const RESOLVING_CLEAR: u16 = 0x2029;
/// LE Set Address Resolution Enable.
const RESOLUTION: u16 = 0x202d;
/// LE Set Extended Advertising Enable.
const SET_ENABLE: u16 = 0x2039;
/// LE Clear Advertising Sets.
const SET_CLEAR: u16 = 0x203d;

/// The reason a link its stack's Reset ends is disconnected with: Remote Device Terminated
/// Connection due to Power Off, what the peer of a device powering off hears.
pub(super) const POWER_OFF: u8 = 0x15;

/// The kind counted where R refused the Disconnect of a link a stack's Reset ended.
pub(super) const DISCONNECT_REFUSED: &str = "R refused the Disconnect of a link a Reset ended";

/// The kind counted where a stack's Reset could not end a link of its own: R's links table had
/// no room for it ([`crate::buffers`]).
pub(super) const LINK_NOT_ENDED: &str = "a link past R's links table, not ended by its Reset";

/// The kind counted where R refused the Disconnect of a guest's link the sleep entry ended.
pub(super) const SLEEP_DISCONNECT_REFUSED: &str =
    "R refused the Disconnect of a link of G's the sleep entry ended";

/// What a stack's Reset undoes, each part where the stack has it, in order: what holds a list
/// or address resolution goes first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    /// Its create on R, cancelled.
    Create,
    /// The host's classic create on R, cancelled.
    Classic,
    /// Its advertising sets, off.
    SetsOff,
    /// Its advertising sets, removed.
    Sets,
    /// The host's legacy advertising, off.
    Legacy,
    /// Its filter accept list entries, out.
    Accept,
    /// Its resolving list entries, out.
    Resolving,
    /// Its address resolution, off.
    Resolution,
    /// Its LE event mask, the default.
    Mask,
    /// The host's page and inquiry scan, off.
    PageScan,
    /// The host's event filter, cleared.
    Filter,
    /// The host's inquiry, ended.
    Inquiry,
    /// The host's periodic inquiry, ended.
    Periodic,
}

/// The phases, in order.
const PHASES: [Phase; 13] = [
    Phase::Create,
    Phase::Classic,
    Phase::SetsOff,
    Phase::Sets,
    Phase::Legacy,
    Phase::Accept,
    Phase::Resolving,
    Phase::Resolution,
    Phase::Mask,
    Phase::PageScan,
    Phase::Filter,
    Phase::Inquiry,
    Phase::Periodic,
];

impl Arbiter {
    /// A guest attached: its model's first command may name the guest's LE identity
    /// ([`HELLO`](reims_vgpu_wireless::bluetooth::sharing::HELLO)), which the arbiter takes and
    /// never answers; the guest's identity is then that one, until the guest goes, and else
    /// [`super::Config::guest_address`]. It says too whether the guest uses advertising sets.
    pub fn attach_guest(&mut self) {
        self.hello_due = true;
        self.named = None;
        self.guest_uses_sets(false);
    }

    /// The attached guest uses advertising sets where `on`: it is told of LE Extended Advertising
    /// ([`crate::claims::Claims::uses_sets`]), and has its events whatever its mask
    /// ([`Arbiter::deliver_le`]).
    pub(super) fn guest_uses_sets(&mut self, on: bool) {
        self.uses_sets = on;
        if let Some(claims) = self.claims.as_mut() {
            claims.uses_sets = on;
        }
    }

    /// The guest's identity: the one its model named, else the configured one.
    pub(super) fn identity(&self) -> Option<[u8; 6]> {
        self.named.or(self.config.guest_address)
    }

    /// The guest went: its view resets, and no one hears it (see the module's documentation).
    pub fn detach_guest(&mut self) {
        self.detached = true;
        self.hello_due = false;
        self.named = None;
        self.guest_uses_sets(false);
        *self.splitters.get_mut(End::Guest) = Splitter::new(Limits::SPEC);
        self.out.get_mut(End::Guest).clear();
        self.queued.guest.clear();
        self.waiting.guest = None;
        self.pump();
    }

    /// Whether a guest may attach: no guest that went still has its view reset, and A does not
    /// end.
    pub fn guest_may_attach(&self) -> bool {
        !self.detached && !self.ending
    }

    /// A is to stop: both stacks' views reset, their links disconnected among them, and nothing
    /// is taken from either stack or sent to it after.
    pub fn end(&mut self) {
        if self.ending {
            return;
        }
        self.ending = true;
        self.host_leaves = true;
        self.queued.host.clear();
        self.waiting.host = None;
        self.detach_guest();
    }

    /// Whether A's end, once it began ([`Arbiter::end`]), is done: both views are reset and R has
    /// no link and no create of either stack's. An R whose init has not ended has none.
    pub fn ended(&self) -> bool {
        let resets = self.detached || self.host_leaves;
        let links = self.buffers.is_empty() && self.sco.is_empty() && self.creating.is_none();
        self.ending && (self.claims.is_none() || (!resets && links))
    }

    /// Whether `stack` went and its view is still to be reset: a guest that detached, or either
    /// stack once A ends.
    pub(super) fn leaving(&self, stack: Stack) -> bool {
        match stack {
            Stack::Host => self.host_leaves,
            Stack::Guest => self.detached,
        }
    }

    /// The host's live links on R.
    pub fn host_links(&self) -> usize {
        let hosts = |h: &u16| self.to_of(*h) == Some(Stack::Host);
        self.buffers.handles().filter(hosts).count()
    }

    /// `stack` sent Reset: its links are forgotten, its creates that wait here end, its scan
    /// stops, and what it wrote of BR/EDR's single-valued state and its inquiries and name
    /// requests go at once; the rest is undone a phase at a time while the stack is free
    /// ([`Arbiter::reset_step`]).
    pub(super) fn start_reset(&mut self, stack: Stack) {
        let mut mine = Vec::new();
        for h in self.buffers.handles() {
            // A peripheral link whose set's end has not come is no stack's yet.
            if self.owners.owner(h) == stack && !self.held.contains_key(&h) {
                mine.push(h);
            }
        }
        for h in mine {
            self.forget(h, stack);
        }
        self.buffers.flush(stack);
        *self.waiting.get_mut(stack) = None;
        *self.seeking.get_mut(stack) = None;
        if stack == Stack::Host {
            self.host_since = None;
        }
        self.sco.forget_all(stack);
        self.sco.reset(stack);
        *self.scans.get_mut(stack) = StackScan::new(self.config.seen);
        self.rescan();
        self.bredr_state_reset(stack);
        self.inquiry_reset(stack);
        self.classic_reset(stack);
        *self.resets.get_mut(stack) = Some(0);
    }

    /// Whether `stack` resets now.
    pub(super) fn resetting(&self, stack: Stack) -> bool {
        self.resets.get(stack).is_some()
    }

    /// The next phase of `stack`'s Reset with something to undo, planned as the stack's own
    /// command; with none left, the Reset is answered, but for a guest that went.
    pub(super) fn reset_step(&mut self, stack: Stack) {
        let mut at = self.resets.get(stack).unwrap_or(PHASES.len());
        while let Some(&phase) = PHASES.get(at) {
            at = at.saturating_add(1);
            if let Some(c) = self.undo(stack, phase) {
                *self.resets.get_mut(stack) = Some(at);
                return self.plan(stack, c);
            }
        }
        *self.resets.get_mut(stack) = None;
        if stack == Stack::Guest {
            self.guest_random = None;
            self.guest_legacy_own = 0;
        }
        let went = match stack {
            Stack::Host => std::mem::take(&mut self.host_leaves),
            Stack::Guest => std::mem::take(&mut self.detached),
        };
        if went {
            // No one hears its end.
            return;
        }
        let done = hci::command_complete(hci::RESET, &[hci::SUCCESS]);
        self.send(stack.end(), done);
    }

    /// The command of `stack`'s own that undoes `phase`, where its view has what it undoes.
    fn undo(&mut self, stack: Stack, phase: Phase) -> Option<Command> {
        let host = stack == Stack::Host;
        let (opcode, params) = match phase {
            Phase::Create => {
                let k = self.creating.as_mut().filter(|k| k.stack == stack)?;
                k.reset = true;
                (CREATE_CANCEL, Vec::new())
            }
            Phase::Classic => {
                let peer = self.reset_classic_create(stack)?;
                (CREATE_CONNECTION_CANCEL, peer.to_vec())
            }
            Phase::SetsOff if self.sets.any_enabled(stack) => (SET_ENABLE, vec![0, 0]),
            Phase::Sets if !self.sets.of(stack).is_empty() => (SET_CLEAR, Vec::new()),
            Phase::Legacy if host && self.host_adv.is_some() => (LEGACY_ENABLE, vec![0]),
            Phase::Accept if self.accept.held_by(stack) > 0 => (ACCEPT_CLEAR, Vec::new()),
            Phase::Resolving if self.resolving.held_by(stack) > 0 => (RESOLVING_CLEAR, Vec::new()),
            Phase::Resolution if *self.resolution.get(stack) => (RESOLUTION, vec![0]),
            Phase::Mask if *self.masks.get(stack) != DEFAULT_MASK => {
                (SET_EVENT_MASK, DEFAULT_MASK.to_le_bytes().to_vec())
            }
            Phase::PageScan if host => (WRITE_SCAN_ENABLE, vec![0]),
            Phase::Filter if host => (SET_EVENT_FILTER, vec![0]),
            Phase::Inquiry if host => (INQUIRY_CANCEL, Vec::new()),
            Phase::Periodic if host => (EXIT_PERIODIC_INQUIRY, Vec::new()),
            _ => return None,
        };
        Some(command(opcode, params))
    }

    /// The Disconnect of the next link `stack` forgot whose Disconnect has not gone, put in
    /// its plans with no answer for it: true where there was one.
    pub(super) fn disconnect_forgotten(&mut self, stack: Stack) -> bool {
        // Its synchronous links go first, before the ACL links they ride on.
        let sco = self.sco.to_disconnect(stack);
        let Some(handle) = sco.or_else(|| self.buffers.to_disconnect(stack)) else {
            return false;
        };
        let [lo, hi] = handle.to_le_bytes();
        let c = command(DISCONNECT, vec![lo, hi, POWER_OFF]);
        self.script(stack, vec![Step::new(c, Then::Quiet(DISCONNECT_REFUSED))]);
        true
    }

    /// The sleep entry's classic part, as the host is about to sleep: each of the guest's
    /// classic links ends, its synchronous links before the ACL links they ride on, R's
    /// Disconnection Complete for each going to the guest; until the host resumes
    /// ([`Arbiter::classic_resumed`]), a link R makes for the guest ends so too, and the guest's
    /// classic creates and accepts are refused.
    #[cfg_attr(not(test), expect(dead_code, reason = "the sleep entry is to call it"))]
    pub(super) fn classic_sleep_entry(&mut self) {
        self.bredr.asleep = true;
        let mut ending = self.sco.of(Stack::Guest);
        for h in self.buffers.handles() {
            let classic = self.buffers.is_le(h) == Some(false);
            if classic && self.owners.given(h) == Some(Stack::Guest) && !self.buffers.forgotten(h) {
                ending.push(h);
            }
        }
        for handle in ending {
            self.sleep_end(handle);
        }
    }

    /// Ends `handle`, a link of the guest's, for the sleep entry: its Disconnect goes as a
    /// command of the guest's own whose answer the guest never hears, and the sleep entry waits
    /// for R to close it ([`Arbiter::classic_sleep_ready`]).
    pub(super) fn sleep_end(&mut self, handle: u16) {
        let ending = &mut self.bredr.sleep_ending;
        if !ending.contains(&handle) && ending.len() < MAX_OWNED {
            ending.push(handle);
        }
        let [lo, hi] = handle.to_le_bytes();
        let c = command(DISCONNECT, vec![lo, hi, POWER_OFF]);
        let step = Step::new(c, Then::Quiet(SLEEP_DISCONNECT_REFUSED));
        self.script(Stack::Guest, vec![step]);
    }

    /// Whether the sleep entry's classic part is done: R closed each link of the guest's it
    /// ended.
    #[cfg_attr(not(test), expect(dead_code, reason = "the sleep entry is to call it"))]
    pub(super) fn classic_sleep_ready(&self) -> bool {
        self.bredr.sleep_ending.is_empty()
    }

    /// The host resumed: the guest's classic creates and accepts go as before.
    #[cfg_attr(not(test), expect(dead_code, reason = "the sleep entry is to call it"))]
    pub(super) fn classic_resumed(&mut self) {
        self.bredr.asleep = false;
        self.bredr.sleep_ending.clear();
    }

    /// `stack`'s Reset ended `handle`'s link, or a link R made for it as it reset: forgotten,
    /// to be disconnected.
    pub(super) fn forget(&mut self, handle: u16, stack: Stack) {
        if !self.buffers.forget(handle, stack) {
            self.counts.note(LINK_NOT_ENDED);
        }
    }

    /// The stack R's events and data for `handle` go to: its owner, or neither where its link
    /// was forgotten.
    pub(super) fn to_of(&self, handle: u16) -> Option<Stack> {
        let forgotten = self.buffers.forgotten(handle) || self.sco.forgotten(handle);
        (!forgotten).then(|| self.owners.owner(handle))
    }

    /// Whether `stack` may name `handle`: it owns it, and its link was not forgotten.
    pub(super) fn may_name(&self, stack: Stack, handle: u16) -> bool {
        let forgotten = self.buffers.forgotten(handle) || self.sco.forgotten(handle);
        self.owners.may_name(stack, handle) && !forgotten
    }
}

#[cfg(test)]
mod tests;
