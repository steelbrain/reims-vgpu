//! BR/EDR's ACL links: whose each is, from the create or accept that made it.
//!
//! The host owns all of BR/EDR: every classic link is the host's, the guest's classic commands
//! are refused as host state, and R's Connection Complete goes to the host. The arbiter keeps
//! the host's classic Create Connection that R took and has not completed, one at most, a
//! later one taking its place, so that the host's Reset cancels it ([`super::reset`]) and its
//! completion then goes to neither stack, a link it made being forgotten.
//!
//! A create or accept goes onto R after the steps the BR/EDR state modules put ahead of it
//! ([`Arbiter::before_link`]), and those modules hear of each create's or accept's end
//! ([`Arbiter::link_completed`]).

use super::{Arbiter, End, Stack, Step, Then};
use crate::claims::take;
use crate::hci::{self, Command, Event};

/// Create Connection, BR/EDR's.
const CREATE_CONNECTION: u16 = 0x0405;
/// Accept Connection Request.
const ACCEPT_CONNECTION: u16 = 0x0409;

/// Connection Complete's link type of an ACL link (volume 4, part E, 7.7.3).
const ACL_LINK: u8 = 0x01;
/// Connection Complete's link type of a SCO link.
const SCO_LINK: u8 = 0x00;

/// What the arbiter keeps of the stacks' classic creates.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Classic {
    /// The peer of the host's classic Create Connection that R took and has not completed: one
    /// at most, a later one taking its place.
    create: Option<[u8; 6]>,
    /// The peer of the host's classic create its Reset cancelled, whose completion goes to
    /// neither stack: one at most.
    cancelled: Option<[u8; 6]>,
}

impl Arbiter {
    /// Plans `stack`'s Create Connection or Accept Connection Request, behind the steps the
    /// BR/EDR state modules put ahead of it: true where `c` is one.
    pub(super) fn plan_classic(&mut self, stack: Stack, c: &Command) -> bool {
        if !matches!(c.opcode, CREATE_CONNECTION | ACCEPT_CONNECTION) {
            return false;
        }
        let peer = take(&c.params);
        let mut steps = self.before_link(stack, c.opcode, peer);
        steps.push(Step::new(c.clone(), Then::Answer(stack)));
        self.steps(stack, c.opcode, steps);
        true
    }

    /// What `step`'s answer changed in the stacks' classic creates: R took the host's Create
    /// Connection, whose peer is kept until its completion; R refused a create or accept, which
    /// ended without a link.
    pub(super) fn classic_effects(&mut self, step: &Step, failed: bool) {
        let opcode = step.command.opcode;
        if !matches!(opcode, CREATE_CONNECTION | ACCEPT_CONNECTION) {
            return;
        }
        let Then::Answer(stack) = step.then else {
            return;
        };
        let peer = take(&step.command.params);
        if failed {
            return self.link_completed(Some(stack), peer, None);
        }
        if stack == Stack::Host && opcode == CREATE_CONNECTION {
            self.classic.create = Some(peer);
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
        let acl = hci::u8_at(p, 9) == ACL_LINK;
        let link = success && acl;
        let sco = success && hci::u8_at(p, 9) == SCO_LINK;
        if link {
            self.opened(handle, false);
        }
        if sco {
            self.sco_opened(handle, self.sco.legacy_air());
        }
        if self.classic.create == Some(peer) {
            self.classic.create = None;
        }
        let cancelled = self.classic.cancelled == Some(peer);
        if cancelled {
            self.classic.cancelled = None;
        }
        let made = link.then_some(handle);
        if cancelled || self.resetting(Stack::Host) {
            if link {
                self.forget(handle, Stack::Host);
            }
            if sco {
                self.sco.forget(handle);
            }
            if acl {
                self.link_completed(None, peer, made);
            }
            return;
        }
        if acl {
            self.link_completed(Some(Stack::Host), peer, made);
        }
        self.send(End::Host, event.h4());
    }

    /// `stack`'s Reset, as it starts: what the classic links' owners keep of the stack's goes.
    /// They keep nothing of a stack's but the host's create, which a phase of its Reset
    /// cancels ([`Arbiter::reset_classic_create`]).
    pub(super) fn classic_reset(&mut self, _stack: Stack) {}

    /// The peer of `stack`'s classic create that R took and has not completed, for its Reset
    /// to cancel; its completion then goes to neither stack.
    pub(super) fn reset_classic_create(&mut self, stack: Stack) -> Option<[u8; 6]> {
        if stack != Stack::Host {
            return None;
        }
        let peer = self.classic.create.take()?;
        self.classic.cancelled = Some(peer);
        Some(peer)
    }
}
