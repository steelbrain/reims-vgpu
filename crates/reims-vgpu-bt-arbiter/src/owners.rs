//! Which stack owns each connection handle R gave out. The guest owns the handles of the LE
//! connections it made or took; every other handle (the host's own, every BR/EDR link, and any
//! handle R names that no stack was given) is the host's, as the host owns R. So a stack may name
//! a handle when it owns it, and the guest may name no handle it was not given.

use crate::arbiter::Stack;
use crate::bounded::{Full, Table};
use crate::hci::MAX_HANDLE;

/// The most handles the table holds: every valid Connection_Handle, 0x000 to [`MAX_HANDLE`]
/// (the handle's 12 bits, past which the specification reserves them: volume 4, part E, 5.4.2).
/// A controller cannot have more connections at once than it has handles to name them by.
pub const MAX_OWNED: usize = 0x0f00;

/// Why a handle was not given an owner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    /// The handle is past [`MAX_HANDLE`]: no valid connection has it.
    Invalid,
    /// The table holds its capacity.
    Full,
}

impl From<Full> for Refused {
    fn from(_: Full) -> Refused {
        Refused::Full
    }
}

/// The handles' owners.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Owners {
    table: Table<u16, Stack>,
}

impl Owners {
    /// No owners yet, room for `capacity` of them ([`MAX_OWNED`] in use; a test fills a smaller
    /// one).
    pub fn new(capacity: usize) -> Owners {
        Owners {
            table: Table::new(capacity),
        }
    }

    /// Gives `handle` to `stack`.
    pub fn give(&mut self, handle: u16, stack: Stack) -> Result<(), Refused> {
        if handle > MAX_HANDLE {
            return Err(Refused::Invalid);
        }
        self.table.insert(handle, stack)?;
        Ok(())
    }

    /// The stack that owns `handle`: the one it was given to, else the host.
    pub fn owner(&self, handle: u16) -> Stack {
        self.table.get(&handle).copied().unwrap_or(Stack::Host)
    }

    /// The stack `handle` was given to, if it was given.
    pub fn given(&self, handle: u16) -> Option<Stack> {
        self.table.get(&handle).copied()
    }

    /// Whether `stack` may name `handle`.
    pub fn may_name(&self, stack: Stack, handle: u16) -> bool {
        handle <= MAX_HANDLE && self.owner(handle) == stack
    }

    /// `handle` is gone (its link ended): it has no owner until R gives it out again.
    pub fn free(&mut self, handle: u16) -> Option<Stack> {
        self.table.remove(&handle)
    }

    /// The handles `stack` was given.
    pub fn of(&self, stack: Stack) -> Vec<u16> {
        self.table
            .iter()
            .filter(|(_, s)| **s == stack)
            .map(|(h, _)| *h)
            .collect()
    }

    /// How many handles have an owner.
    pub fn len(&self) -> usize {
        self.table.len()
    }

    /// Whether no handle has one.
    pub fn is_empty(&self) -> bool {
        self.table.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::{MAX_OWNED, Owners, Refused};
    use crate::arbiter::Stack;
    use crate::hci::MAX_HANDLE;

    /// A table filled to its capacity refuses the next handle, and a handle past the valid range
    /// is refused whatever the room.
    #[test]
    fn owner_table_past_capacity_refuses() {
        let mut o = Owners::new(3);
        for h in 0..3 {
            assert_eq!(o.give(h, Stack::Guest), Ok(()));
        }
        assert_eq!(o.give(3, Stack::Guest), Err(Refused::Full));
        assert_eq!(o.owner(3), Stack::Host);
        assert_eq!(o.len(), 3);
        assert_eq!(o.free(1), Some(Stack::Guest));
        assert_eq!(o.give(3, Stack::Guest), Ok(()));
    }

    /// Every valid handle fits the table in use; past 0xEFF none is valid.
    #[test]
    fn handle_past_0xeff_is_refused() {
        let mut o = Owners::new(MAX_OWNED);
        for h in 0..=MAX_HANDLE {
            assert_eq!(o.give(h, Stack::Guest), Ok(()));
        }
        assert_eq!(o.len(), MAX_OWNED);
        assert_eq!(o.give(MAX_HANDLE + 1, Stack::Guest), Err(Refused::Invalid));
        assert!(!o.may_name(Stack::Host, MAX_HANDLE + 1));
        assert!(!o.may_name(Stack::Guest, 0x0fff));
    }

    /// A handle no stack was given is the host's: the host may name it and the guest may not.
    #[test]
    fn handles_nobody_was_given_are_the_hosts() {
        let mut o = Owners::new(MAX_OWNED);
        assert!(o.may_name(Stack::Host, 0x40));
        assert!(!o.may_name(Stack::Guest, 0x40));
        o.give(0x40, Stack::Guest).unwrap();
        assert!(!o.may_name(Stack::Host, 0x40));
        assert!(o.may_name(Stack::Guest, 0x40));
        assert_eq!(o.of(Stack::Guest), vec![0x40]);
    }
}
