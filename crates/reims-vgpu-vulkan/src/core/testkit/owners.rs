//! Fake: who each texture, view, pipeline state and queue the fake platform made is made for
//! ([`Owner`]), for a test that asks whether the code under test named the right program.

use std::collections::BTreeMap;

use super::objects::{Fk, Kind, World};
use super::platform::FakePlatform;
use crate::core::platform::device::Owner;
use crate::core::platform::{Handle as _, ObjId};
use crate::core::sync::Mutex;

/// Who an object was made for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum MadeFor {
    /// The program of this identity ([`Owner::Program`]).
    Program(ObjId),
    /// The host ([`Owner::Host`]).
    Host,
    /// The device's own program, a test's call that named no owner ([`Owner::Device`]).
    Device,
}

impl From<Owner<'_, FakePlatform>> for MadeFor {
    fn from(by: Owner<'_, FakePlatform>) -> MadeFor {
        match by {
            Owner::Program(program) => MadeFor::Program(program.id()),
            Owner::Host => MadeFor::Host,
            Owner::Device => MadeFor::Device,
        }
    }
}

/// The owners of what the world made, by each object's identity, which no later object takes.
#[derive(Debug, Default)]
pub struct Owners(Mutex<BTreeMap<ObjId, MadeFor>>);

/// What a make answers: an object, or none.
pub trait Made {
    /// The object made, where one was.
    fn made(&self) -> Option<ObjId>;
}

impl<K: Kind> Made for Option<Fk<K>> {
    fn made(&self) -> Option<ObjId> {
        self.as_ref().map(Fk::id)
    }
}

impl<K: Kind, E> Made for Result<Fk<K>, E> {
    fn made(&self) -> Option<ObjId> {
        self.as_ref().ok().map(Fk::id)
    }
}

impl<K: Kind, E> Made for Result<Option<Fk<K>>, E> {
    fn made(&self) -> Option<ObjId> {
        self.as_ref().ok().and_then(Made::made)
    }
}

impl World {
    /// `made`, noted as made for `by`.
    pub(super) fn made_by<M: Made>(&self, by: Owner<'_, FakePlatform>, made: M) -> M {
        if let Some(id) = made.made() {
            self.owners.0.lock().insert(id, by.into());
        }
        made
    }

    /// Who the texture, view, pipeline state or queue `id` was made for; `None` for an object of
    /// another kind, and for one the fake made on its own.
    pub fn made_for(&self, id: ObjId) -> Option<MadeFor> {
        self.owners.0.lock().get(&id).copied()
    }
}
