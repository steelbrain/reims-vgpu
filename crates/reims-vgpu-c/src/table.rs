//! A callback table's `ctx`, which every closure the C layer builds from the table calls the
//! host's function with.

use std::ffi::c_void;

/// One table's `ctx`.
#[derive(Clone, Copy)]
pub(crate) struct Ctx(*mut c_void);

// SAFETY: the header's contract: `ctx` is usable from the threads each callback names.
unsafe impl Send for Ctx {}
// SAFETY: as above.
unsafe impl Sync for Ctx {}

impl Ctx {
    /// The host's `ctx`.
    pub(crate) fn new(ctx: *mut c_void) -> Ctx {
        Ctx(ctx)
    }

    /// The pointer the host gave.
    pub(crate) fn get(self) -> *mut c_void {
        self.0
    }
}
