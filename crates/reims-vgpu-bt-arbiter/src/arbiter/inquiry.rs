//! BR/EDR's inquiry for both stacks: one inquiry on R, each stack's results in its own mode
//! and its Inquiry Complete at its own length, R's inquiry paused for a create, periodic
//! inquiry as timed inquiries, and remote name requests.
//!
//! The host owns all of it: its commands go to R as they are, the guest's are refused as host
//! state ([`super::HOST_STATE`]), and R's inquiry results and name completions go to the host.
//! The arbiter calls the module through its hooks ([`Arbiter::plan_bredr`] and those beside
//! it), each of which answers here as a module that takes nothing.

use super::{Arbiter, Stack, Step};
use crate::hci::{Command, Event};

/// What the module keeps of the stacks' inquiries and name requests: nothing, as the host owns
/// them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Inquiry {}

impl Inquiry {
    /// When the module next needs the time: never, as it keeps no timer.
    fn deadline(&self) -> Option<u64> {
        None
    }
}

/// Whether the guest may send `opcode`, an inquiry or remote name command: none, each being
/// the host's.
pub(super) fn guest_may(_opcode: u16) -> bool {
    false
}

impl Arbiter {
    /// Plans `stack`'s command `c` where the module answers it or makes its steps: true where
    /// it did. It does for none.
    pub(super) fn plan_inquiry(&mut self, _stack: Stack, _c: &Command) -> bool {
        false
    }

    /// What `step`'s answer changed in R's inquiry and name requests, `failed` where R refused
    /// it.
    pub(super) fn inquiry_effects(&mut self, _step: &Step, _failed: bool) {}

    /// An event of R's that the arbiter routes no other way: true where the module took it.
    /// It takes none.
    pub(super) fn inquiry_event(&mut self, _event: &Event) -> bool {
        false
    }

    /// When the module next needs [`Arbiter::at`].
    pub(super) fn inquiry_deadline(&self) -> Option<u64> {
        self.inquiry.deadline()
    }

    /// What the module does at the time now, where there is one: true where it did one.
    pub(super) fn inquiry_timers(&mut self) -> bool {
        false
    }

    /// The steps that go onto R ahead of `stack`'s classic create or accept, `opcode`, toward
    /// `peer`: none.
    pub(super) fn inquiry_before_link(
        &mut self,
        _stack: Stack,
        _opcode: u16,
        _peer: [u8; 6],
    ) -> Vec<Step> {
        Vec::new()
    }

    /// A classic create or accept toward `peer` ended: with a link on `handle` where R made
    /// one, of `stack`, or of neither stack where its stack's Reset ended it.
    pub(super) fn inquiry_link_completed(
        &mut self,
        _stack: Option<Stack>,
        _peer: [u8; 6],
        _handle: Option<u16>,
    ) {
    }

    /// R's link on `handle` ended (its Disconnection Complete of success), whichever kind it
    /// was.
    pub(super) fn inquiry_link_closed(&mut self, _handle: u16) {}
}
