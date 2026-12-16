//! BR/EDR's single-valued state on R: the scan enables, scan activity and type, the IAC LAPs,
//! the local name, class and EIR, the event masks, the default link policy, and the answers
//! kept for each stack's writes that do not reach R.
//!
//! The host owns all of it: its commands go to R as they are, the guest's are refused as host
//! state ([`super::HOST_STATE`]), and each stack hears every event R sends it. The arbiter
//! calls the module through its hooks ([`Arbiter::plan_bredr`] and those beside it), each of
//! which answers here as a module that takes nothing.

use super::{Arbiter, Stack, Step};
use crate::hci::{Command, Event};

/// What the module keeps of BR/EDR's single-valued state: nothing, as the host owns it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct BredrState {}

impl BredrState {
    /// When the module next needs the time: never, as it keeps no timer.
    fn deadline(&self) -> Option<u64> {
        None
    }

    /// Whether `stack` hears `packet`, which the arbiter sends it: every packet, as each
    /// stack's event masks are R's own.
    fn allows(&self, _stack: Stack, _packet: &[u8]) -> bool {
        true
    }
}

/// Whether the guest may send `opcode`, a command of R's single-valued state or BR/EDR's
/// ([`crate::classify::Class::HostOwned`]): none, each being the host's.
pub(super) fn guest_may(_opcode: u16) -> bool {
    false
}

impl Arbiter {
    /// Plans `stack`'s command `c` where the module answers it or makes its steps: true where
    /// it did. It does for none.
    pub(super) fn plan_bredr_state(&mut self, _stack: Stack, _c: &Command) -> bool {
        false
    }

    /// What `step`'s answer changed in BR/EDR's single-valued state, `failed` where R refused
    /// it.
    pub(super) fn bredr_state_effects(&mut self, _step: &Step, _failed: bool) {}

    /// An event of R's that the arbiter routes no other way: true where the module took it.
    /// It takes none.
    pub(super) fn bredr_state_event(&mut self, _event: &Event) -> bool {
        false
    }

    /// When the module next needs [`Arbiter::at`].
    pub(super) fn bredr_state_deadline(&self) -> Option<u64> {
        self.bredr.deadline()
    }

    /// What the module does at the time now, where there is one: true where it did one.
    pub(super) fn bredr_state_timers(&mut self) -> bool {
        false
    }

    /// The steps that go onto R ahead of `stack`'s classic create or accept, `opcode`, toward
    /// `peer`: none.
    pub(super) fn bredr_state_before_link(
        &mut self,
        _stack: Stack,
        _opcode: u16,
        _peer: [u8; 6],
    ) -> Vec<Step> {
        Vec::new()
    }

    /// A classic create or accept toward `peer` ended: with a link on `handle` where R made
    /// one, of `stack`, or of neither stack where its stack's Reset ended it.
    pub(super) fn bredr_state_link_completed(
        &mut self,
        _stack: Option<Stack>,
        _peer: [u8; 6],
        _handle: Option<u16>,
    ) {
    }

    /// R's link on `handle` ended (its Disconnection Complete of success), whichever kind it
    /// was.
    pub(super) fn bredr_state_link_closed(&mut self, _handle: u16) {}

    /// Why `stack`'s classic create or accept, `opcode`, is refused before it is queued, where
    /// R has no room for its link: the status it is answered with and the kind counted. None
    /// is refused.
    pub(super) fn bredr_state_link_refusal(
        &self,
        _stack: Stack,
        _opcode: u16,
    ) -> Option<(u8, &'static str)> {
        None
    }

    /// Whether `stack` hears `packet`, which the arbiter sends it ([`Arbiter::send`]).
    pub(super) fn mask_allows(&self, stack: Stack, packet: &[u8]) -> bool {
        self.bredr.allows(stack, packet)
    }
}
