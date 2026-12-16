//! A stack's Reset: it resets that stack's view of R alone, and R never sees it (R7). A
//! controller's Reset ends its links, its create, scan and advertising, empties its lists and
//! puts its masks back (volume 4, part E, 7.3.2); the arbiter undoes what the stack has on R,
//! each part as a command of the stack's own, planned as one, whose answer the stack never
//! hears:
//! - its links end: each is disconnected with reason 0x15, as for a device powering off
//!   (volume 1, part F), and is forgotten: R's events and data for it go to neither stack, and
//!   its Disconnection Complete frees it; the host's synchronous links go so too, before the
//!   ACL links they ride on ([`crate::sco`]). Its packets still on R count against the stack's
//!   share until R frees them, so the stack's packets past its room meanwhile are held, in
//!   order, and its packets held before go ([`crate::buffers`]);
//! - its create that waits here ends; one on R is cancelled, and its completion goes to
//!   neither stack, a link it made being forgotten;
//! - the host's classic Create Connection that R took and has not completed is cancelled
//!   ([`Arbiter::classic_effects`]), and its completion goes to neither stack, a link it made
//!   being forgotten;
//! - its scan stops; its advertising sets stop and are removed, and the host's legacy
//!   advertising stops; its entries leave R's filter accept list and resolving list; its
//!   address resolution goes off; its LE event mask is the default again;
//! - for the host alone, which owns BR/EDR: page and inquiry scan go off, the event filter is
//!   cleared, and an inquiry or periodic inquiry ends.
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

use reims_vgpu_wireless::bluetooth::h4::{Limits, Splitter};

use super::le::{CREATE_CANCEL, SET_EVENT_MASK, command};
use super::scanning::StackScan;
use super::{Arbiter, End, Stack, Step, Then};
use crate::claims::take;
use crate::conn::DEFAULT_MASK;
use crate::hci::{self, Command, Event};

/// Disconnect.
const DISCONNECT: u16 = 0x0406;
/// Create Connection, BR/EDR's.
const CREATE_CONNECTION: u16 = 0x0405;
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

/// Connection Complete's link type of an ACL link (volume 4, part E, 7.7.3).
const ACL_LINK: u8 = 0x01;
/// Connection Complete's link type of a SCO link.
const SCO_LINK: u8 = 0x00;

/// The kind counted where R refused the Disconnect of a link a stack's Reset ended.
pub(super) const DISCONNECT_REFUSED: &str = "R refused the Disconnect of a link a Reset ended";

/// The kind counted where a stack's Reset could not end a link of its own: R's links table had
/// no room for it ([`crate::buffers`]).
pub(super) const LINK_NOT_ENDED: &str = "a link past R's links table, not ended by its Reset";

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
    /// [`super::Config::guest_address`].
    pub fn attach_guest(&mut self) {
        self.hello_due = true;
        self.named = None;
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
        *self.splitters.get_mut(End::Guest) = Splitter::new(Limits::SPEC);
        self.out.get_mut(End::Guest).clear();
        self.queued.guest.clear();
        self.waiting.guest = None;
        self.pump();
    }

    /// Whether a guest may attach: no guest that went still has its view reset.
    pub fn guest_may_attach(&self) -> bool {
        !self.detached
    }

    /// `stack` sent Reset: its links are forgotten, its creates that wait here end and its scan
    /// stops at once; the rest is undone a phase at a time while the stack is free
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
            self.sco.forget_all();
        }
        *self.scans.get_mut(stack) = StackScan::new(self.config.seen);
        self.rescan();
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
            if std::mem::take(&mut self.detached) {
                // Its guest went: no one hears its end.
                return;
            }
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
            Phase::Classic if host => {
                let peer = self.classic_create.take()?;
                self.classic_cancelled = Some(peer);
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
        // The host's synchronous links go first, before the ACL links they ride on.
        let sco = match stack {
            Stack::Host => self.sco.to_disconnect(),
            Stack::Guest => None,
        };
        let Some(handle) = sco.or_else(|| self.buffers.to_disconnect(stack)) else {
            return false;
        };
        let [lo, hi] = handle.to_le_bytes();
        let c = command(DISCONNECT, vec![lo, hi, POWER_OFF]);
        self.script(stack, vec![Step::new(c, Then::Quiet(DISCONNECT_REFUSED))]);
        true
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

    /// What `step`'s answer changed in the host's classic create: R took the host's Create
    /// Connection, whose peer is kept until its completion. One is kept at most, a later one
    /// taking its place; the guest's never reaches R.
    pub(super) fn classic_effects(&mut self, step: &Step, failed: bool) {
        let host = step.then == Then::Answer(Stack::Host);
        if host && !failed && step.command.opcode == CREATE_CONNECTION {
            self.classic_create = Some(take(&step.command.params));
        }
    }

    /// R's Connection Complete (volume 4, part E, 7.7.3: the status, the handle, the peer's
    /// address, then the link type): an ACL link is one of R's, a SCO link one of its
    /// synchronous links ([`crate::sco`]), and the host's classic create to the peer has ended.
    /// Where the host's Reset cancelled that create, or the host resets now, it goes to neither
    /// stack, and a link it made is forgotten; else it is the host's.
    pub(super) fn classic_completed(&mut self, event: Event) {
        let p = &event.params;
        let success = hci::u8_at(p, 0) == hci::SUCCESS;
        let handle = hci::handle_at(p, 1);
        let peer: [u8; 6] = take(p.get(3..).unwrap_or(&[]));
        let link = success && hci::u8_at(p, 9) == ACL_LINK;
        let sco = success && hci::u8_at(p, 9) == SCO_LINK;
        if link {
            self.opened(handle, false);
        }
        if sco {
            self.sco_opened(handle, self.sco.legacy_air());
        }
        if self.classic_create == Some(peer) {
            self.classic_create = None;
        }
        let cancelled = self.classic_cancelled == Some(peer);
        if cancelled {
            self.classic_cancelled = None;
        }
        if cancelled || self.resetting(Stack::Host) {
            if link {
                self.forget(handle, Stack::Host);
            }
            if sco {
                self.sco.forget(handle);
            }
            return;
        }
        self.send(End::Host, event.h4());
    }
}

#[cfg(test)]
mod tests;
