//! Fake: the `platform/function_table.rs` trait over the fake models (architecture 13.2).
//!
//! A table holds its entries, each the identity of the handle set there or none; a compute
//! pipeline state's `functionHandleWithFunction:` and `newVisibleFunctionTableWithDescriptor:`
//! (`impls/resource.rs`) make them. `setFunctions:withRange:` is logged and scripted, then writes
//! the entries in the range. A range past the table, or of another length than the list, it
//! refuses and sets none of them, as the trait's doc says and the Vulkan platform does. Only the
//! entries set to a handle are kept: a table may hold as many entries as the Vulkan platform takes
//! (`rt_refuses_function_table`), over 500 million, which a fuzzed create asks for, and one kept
//! whole held 16 bytes of the test's memory for each (8.3 GB for one of 517 million in the
//! decoder's message fuzz).

use std::collections::BTreeMap;

use super::super::calllog::Arg;
use super::super::objects::{Fk, ResourceCommon, kind};
use super::super::platform::FakePlatform;
use crate::core::platform::function_table::*;
use crate::core::platform::types::NsRange;
use crate::core::platform::{Handle, ObjId, Platform};
use crate::core::raise::RaiseResult;
use crate::core::testkit::script::Policy;

/// A visible function table's model.
#[derive(Debug, Default)]
pub struct FunctionTableModel {
    /// Common resource state (its `gpuResourceID`).
    pub common: ResourceCommon,
    /// Its entries' count, `functionCount`.
    pub count: u64,
    /// The handle each entry set to one calls, by the entry's index; the rest call none.
    pub set: BTreeMap<u64, ObjId>,
}

impl VisibleFunctionTable<FakePlatform> for Fk<kind::VisibleFunctionTable> {
    fn gpu_resource_id(&self) -> u64 {
        self.gpu_resource_id_value()
    }

    /// Metal's on an Apple M3 Max: 256 bytes and 8 per entry.
    fn allocated_size(&self) -> u64 {
        self.with_model(|m: &FunctionTableModel| m.count.saturating_mul(8).saturating_add(256))
    }

    /// `Shared`, tracked: Metal's 512 on an Apple M3 Max.
    fn resource_options(&self) -> u64 {
        512
    }

    fn set_functions(
        &self,
        functions: &[Option<&<FakePlatform as Platform>::FunctionHandle>],
        range: NsRange,
    ) -> RaiseResult<()> {
        self.act(
            Policy::Caught,
            "setFunctions:withRange:",
            vec![Arg::objs(functions), Arg::val(&range)],
        )?;
        self.with_model_mut(|m: &mut FunctionTableModel| {
            // A range past the table, or of another length than the list: refused, none set.
            let end = (range.location.checked_add(range.length)).filter(|&end| end <= m.count);
            let Some(end) = end else {
                return;
            };
            if u64::try_from(functions.len()).ok() != Some(range.length) {
                return;
            }
            for (function, at) in functions.iter().zip(range.location..end) {
                match function {
                    Some(function) => m.set.insert(at, function.id()),
                    None => m.set.remove(&at),
                };
            }
        });
        Ok(())
    }
}

impl Fk<kind::VisibleFunctionTable> {
    /// The table's entries: the identity of the handle each calls, or none.
    pub fn entries(&self) -> Vec<Option<ObjId>> {
        self.with_model(|m: &FunctionTableModel| {
            (0..m.count).map(|at| m.set.get(&at).copied()).collect()
        })
    }
}
