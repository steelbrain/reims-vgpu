//! What processes share by a name of the kext's, with its names and its holders: the shared events
//! ([`shares`](super::shares)) and the shared textures' storages
//! ([`shared_textures`](super::shared_textures)). A holder is a context's object, by its id. What
//! is shared stays until its last holder and its last name have gone.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};

use reims_vgpu_vulkan::core::sync::Mutex;

use super::context_of;

/// One thing shared, a `T`, each of whose holders carries an `H`.
pub(super) struct Share<T, H> {
    pub(super) shared: T,
    /// Its holders' ids, in the order each last came.
    pub(super) holders: Vec<(u64, H)>,
    /// Its names, each held until its unname.
    pub(super) names: Vec<u64>,
}

/// [`Names`]' state.
pub(super) struct State<T, H> {
    /// By share number.
    shares: HashMap<u64, Share<T, H>>,
    /// The share each name names.
    by_name: HashMap<u64, u64>,
    /// The share each holder's id holds.
    by_obj: HashMap<u64, u64>,
    /// The next share's number.
    next: u64,
}

impl<T, H> Default for State<T, H> {
    fn default() -> Self {
        State {
            shares: HashMap::new(),
            by_name: HashMap::new(),
            by_obj: HashMap::new(),
            next: 1,
        }
    }
}

impl<T, H> State<T, H> {
    /// The number of a new share of `shared`, which nothing holds yet.
    pub(super) fn add(&mut self, shared: T) -> u64 {
        let number = self.next;
        self.next += 1;
        let share = Share {
            shared,
            holders: Vec::new(),
            names: Vec::new(),
        };
        self.shares.insert(number, share);
        number
    }

    /// The number of the share `name` names.
    pub(super) fn named(&self, name: u64) -> Option<u64> {
        self.by_name.get(&name).copied()
    }

    /// The number of the share `obj_id` holds.
    pub(super) fn held_by(&self, obj_id: u64) -> Option<u64> {
        self.by_obj.get(&obj_id).copied()
    }

    pub(super) fn share(&self, number: u64) -> Option<&Share<T, H>> {
        self.shares.get(&number)
    }

    pub(super) fn share_mut(&mut self, number: u64) -> Option<&mut Share<T, H>> {
        self.shares.get_mut(&number)
    }

    /// The shares, in the order they were made.
    pub(super) fn in_order(&self) -> Vec<(u64, &Share<T, H>)> {
        let mut shares: Vec<_> = (self.shares.iter()).map(|(&n, share)| (n, share)).collect();
        shares.sort_unstable_by_key(|&(number, _)| number);
        shares
    }

    /// The ids of `context` that hold a share.
    pub(super) fn ids_of(&self, context: u32) -> Vec<u64> {
        (self.by_obj.keys())
            .copied()
            .filter(|&id| context_of(id) == context)
            .collect()
    }

    /// Share `number` is named `name` too. A name given again (the kext numbers its names afresh
    /// after a device reset) names this share from now on: the one it named, where nothing holds
    /// that one any more.
    pub(super) fn give(&mut self, number: u64, name: u64) -> Option<T> {
        let old = self.by_name.insert(name, number).filter(|&n| n != number);
        let gone = old.and_then(|old| self.drop_name(old, name));
        if let Some(share) = self.shares.get_mut(&number)
            && !share.names.contains(&name)
        {
            share.names.push(name);
        }
        gone
    }

    /// `obj_id` holds share `number`, carrying `holder`. An id that held another share holds this
    /// one now: the other, where nothing holds it any more.
    pub(super) fn hold(&mut self, number: u64, obj_id: u64, holder: H) -> Option<T> {
        let other = self.held_by(obj_id).is_some_and(|n| n != number);
        let gone = if other { self.let_go(obj_id) } else { None };
        if let Some(share) = self.shares.get_mut(&number) {
            share.holders.retain(|&(id, _)| id != obj_id);
            share.holders.push((obj_id, holder));
            self.by_obj.insert(obj_id, number);
        }
        gone
    }

    /// Takes `obj_id`'s hold of its share: what was shared, where it was the last hold.
    pub(super) fn let_go(&mut self, obj_id: u64) -> Option<T> {
        let number = self.by_obj.remove(&obj_id)?;
        let share = self.shares.get_mut(&number)?;
        share.holders.retain(|&(id, _)| id != obj_id);
        self.forget_if_unheld(number)
    }

    /// The kext let go of `name`, which names nothing from now on: what it named, where it was
    /// the last hold.
    pub(super) fn unname(&mut self, name: u64) -> Option<T> {
        let number = self.by_name.remove(&name)?;
        self.drop_name(number, name)
    }

    fn drop_name(&mut self, number: u64, name: u64) -> Option<T> {
        self.shares.get_mut(&number)?.names.retain(|&n| n != name);
        self.forget_if_unheld(number)
    }

    fn forget_if_unheld(&mut self, number: u64) -> Option<T> {
        let share = self.shares.get(&number)?;
        if !share.holders.is_empty() || !share.names.is_empty() {
            return None;
        }
        Some(self.shares.remove(&number)?.shared)
    }
}

/// The shares, their names and their holders (the module doc).
pub(super) struct Names<T, H> {
    state: Mutex<State<T, H>>,
    /// The holders, read with no lock: none is the case of every object but a shared one.
    held: AtomicUsize,
}

impl<T, H> Default for Names<T, H> {
    fn default() -> Self {
        Names {
            state: Mutex::new(State::default()),
            held: AtomicUsize::new(0),
        }
    }
}

impl<T, H> Names<T, H> {
    /// `f` of the state, under its lock. What `f` answers, a share that went among it, is let go
    /// of outside the lock.
    pub(super) fn with<R>(&self, f: impl FnOnce(&mut State<T, H>) -> R) -> R {
        let mut state = self.state.lock();
        let answer = f(&mut state);
        self.held.store(state.by_obj.len(), Ordering::Release);
        answer
    }

    /// Whether no id holds a share, read with no lock.
    pub(super) fn none_held(&self) -> bool {
        self.held.load(Ordering::Acquire) == 0
    }

    /// The device's reset: every name and hold goes.
    pub(super) fn reset(&self) {
        drop(self.with(std::mem::take));
    }
}
