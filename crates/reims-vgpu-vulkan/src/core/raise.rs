//! The raise channel: an exception as a plain value.
//!
//! [`Raise`] is what a raise carries and [`RaiseResult`] the channel. Each raise site decides its
//! raise ([`on_fault`]): `Err` where a handler is always live ([`raise!`](crate::raise!)`(id)`), a
//! death where none ever is ([`Raise::fatal`]), before any `Drop` runs, so lock guards stay held
//! and nothing more is sent or written, and its caller's [`OnFault`] where both are reached
//! ([`raise!`](crate::raise!)`(on => id)`). Deaths are [`death`], and the scope where a
//! death refuses its op instead [`refusals`].

pub mod death;
pub mod on_fault;
pub mod refusals;

use std::fmt;
use std::panic::Location;

pub use death::{DeathId, DeathKind, DeathSite, fatal};
pub use on_fault::OnFault;

/// A raise's identity: what raised and why.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RaiseId {
    /// An exception the platform raised at a send (a Metal or Foundation exception); the
    /// origin names the selector.
    Platform,
    /// [`RaiseId::Platform`]'s, where the platform refused the send for want of the device's or
    /// the host's memory: Metal ends a command buffer it has no memory for with
    /// `MTLCommandBufferErrorOutOfMemory`.
    Memory,
    /// A test's own raise, which dies uncaught at the site it names.
    #[cfg(any(test, feature = "testkit"))]
    Test {
        /// The site's name.
        name: &'static str,
    },
}

impl fmt::Display for RaiseId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            #[cfg(any(test, feature = "testkit"))]
            RaiseId::Test { name } => write!(f, "test.{name}"),
            RaiseId::Platform => f.write_str("platform.raised"),
            RaiseId::Memory => f.write_str("platform.out-of-memory"),
        }
    }
}

/// Where a raise came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Origin {
    /// Core's own raise, at this call.
    Core(&'static Location<'static>),
    /// An exception the platform caught at the send of this selector (or Metal C function,
    /// with `()`).
    Platform(&'static str),
    /// A foreign frame or send named by its site alone: a boundary's frame (Metal's resolver
    /// callback), or a send named by its selector (a fake platform's).
    Boundary(&'static str),
}

/// A raise: its identity, an optional detail (diagnostics only) and its origin. A plain value:
/// building one decides nothing, so tests build them freely.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Raise {
    id: RaiseId,
    detail: Option<Box<str>>,
    origin: Origin,
}

/// The raise channel. There is no `From` between it and an expected error or a death.
pub type RaiseResult<T> = Result<T, Raise>;

impl Raise {
    /// A raise of `id` at the caller. Pure.
    #[track_caller]
    pub fn new(id: impl Into<RaiseId>) -> Raise {
        Raise {
            id: id.into(),
            detail: None,
            origin: Origin::Core(Location::caller()),
        }
    }

    /// An exception the platform raised at the send of `sel` (the message layer's raise).
    pub fn platform(sel: &'static str) -> Raise {
        Raise {
            id: RaiseId::Platform,
            detail: None,
            origin: Origin::Platform(sel),
        }
    }

    /// [`Raise::platform`]'s, for want of memory ([`RaiseId::Memory`]).
    pub fn memory(sel: &'static str) -> Raise {
        Raise {
            id: RaiseId::Memory,
            ..Raise::platform(sel)
        }
    }

    /// An exception foreign code raised at `site`, named by its selector alone: it dies at
    /// `site` as [`Raise::platform`]'s does at its selector.
    pub fn foreign(site: &'static str) -> Raise {
        Raise {
            id: RaiseId::Platform,
            detail: None,
            origin: Origin::Boundary(site),
        }
    }

    /// The same raise with its detail.
    pub fn with_detail(mut self, detail: impl fmt::Display) -> Raise {
        self.detail = Some(detail.to_string().into_boxed_str());
        self
    }

    /// Its identity.
    pub fn id(&self) -> RaiseId {
        self.id
    }

    /// Its detail, if it has one.
    pub fn detail(&self) -> Option<&str> {
        self.detail.as_deref()
    }

    /// Where it came from.
    pub fn origin(&self) -> Origin {
        self.origin
    }

    /// The test capture's site of this raise's death when nothing catches it.
    pub fn site(&self) -> DeathSite {
        death_site(self.id, self.origin)
    }

    /// Dies with this raise, even under a handler: a frame that cannot carry a raise.
    pub fn fatal(self) -> ! {
        let id = DeathId::Raised {
            id: self.id,
            origin: self.origin,
        };
        death::die(id, self.detail())
    }

    /// This raise in a log line: its detail, empty when it has none.
    pub fn exception(&self) -> &str {
        self.detail().unwrap_or("")
    }
}

/// The test capture's site of an uncaught raise of `id` from `origin`: the selector at line 0 for
/// the platform's, the Rust site for one core raised, the boundary's name for one met there, and a
/// test's name for a test's.
pub(crate) fn death_site(id: RaiseId, origin: Origin) -> DeathSite {
    match (id, origin) {
        (_, Origin::Platform(sel)) => DeathSite {
            kind: DeathKind::UncaughtObjc,
            file: sel,
            line: 0,
        },
        #[cfg(any(test, feature = "testkit"))]
        (RaiseId::Test { name }, _) => DeathSite {
            kind: DeathKind::UnhandledRaise,
            file: name,
            line: 0,
        },
        (RaiseId::Platform | RaiseId::Memory, Origin::Core(at)) => DeathSite {
            kind: DeathKind::UncaughtObjc,
            file: at.file(),
            line: at.line(),
        },
        (RaiseId::Platform | RaiseId::Memory, Origin::Boundary(site)) => DeathSite {
            kind: DeathKind::UncaughtObjc,
            file: site,
            line: 0,
        },
    }
}

impl fmt::Display for Raise {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.id)?;
        if let Some(d) = &self.detail {
            write!(f, ": {d}")?;
        }
        Ok(())
    }
}

/// A raise of `id`, with an optional `detail`, returned from the enclosing function:
/// - `raise!(id)` or `raise!(id, detail)` at a site no path reaches without a handler, which
///   returns `Err`, the caller's to catch;
/// - `raise!(on => id)` or `raise!(on => id, detail)` in a function reached both ways, whose
///   caller says by `on` which way this call is ([`OnFault::throw`]): [`OnFault::Die`] dies here,
///   before any `Drop` runs, and [`OnFault::Return`] returns `Err`.
///
/// A site no path reaches under a handler dies there, written out:
/// `Raise::new(id).with_detail(detail).fatal()`.
#[macro_export]
macro_rules! raise {
    ($on:expr => $id:expr) => {
        return $on.throw($crate::core::raise::Raise::new($id))
    };
    ($on:expr => $id:expr, $detail:expr) => {
        return $on.throw($crate::core::raise::Raise::new($id).with_detail($detail))
    };
    ($id:expr) => {
        return Err($crate::core::raise::Raise::new($id))
    };
    ($id:expr, $detail:expr) => {
        return Err($crate::core::raise::Raise::new($id).with_detail($detail))
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Building a raise decides nothing; its detail and id read back
    #[test]
    fn new_is_pure() {
        let r = Raise::new(RaiseId::Test { name: "raise" }).with_detail("no task 7");
        assert_eq!(r.detail(), Some("no task 7"));
        assert_eq!(r.to_string(), "test.raise: no task 7");
        assert!(matches!(r.origin(), Origin::Core(_)));
    }
}
