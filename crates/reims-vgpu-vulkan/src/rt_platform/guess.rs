//! Guesses at the creates that may follow one held for its stage's fill
//! (`core::platform::stage`, "A guess's fill"): a program that makes several kernels of one
//! library makes them one after another, each create waiting for its own compile in the helper
//! (`super::stage`), so the first held one hands the library's others to helpers beside its own.
//!
//! **Which kernels** ([`guesses`]): those of the held create's library, while the library lives,
//! that declare no function constant, where the held one declares none, was given none and links
//! nothing: what constants a later create gives is not known, and its stage is another with each.
//! The guest's creates name every kernel as one made with constant values, none among them too
//! (`rt::FunctionDescriptor::specialized`), so a guess's kernel carries that as the held one does
//! ([`of_library`]). Whether a kernel weighs past rt's stage bound is known only once it is
//! lowered, so its bitcode's length stands for its weight: the held kernel's weight, which rt's
//! refusal says, scaled by the two lengths must come to [`NEAR_BOUND`] of the bound. A library
//! whose functions share one module, and so one length, guesses at any of them.
//!
//! **How many**: [`GUESSES_MOST`], the longest first, once a library's content in a device's life
//! ([`Guessed`]). A library can hold hundreds of functions of which a program makes three; each
//! guess costs the library one lowering (**measured**, 54 to 106 ms for a renderer's kernels), and
//! each fill an entry of rt's store, whose bounds let go of guesses no make has used first.
//!
//! **What a guess does**: rt's make of the state the held create would have made of the other
//! kernel. Refused for its stage, it asks for that stage's fill with nothing waiting for it. It
//! counts, logs and keeps nothing of the state: one that rt makes, of a kernel under the bound,
//! goes at once, its driver's create not made. A guess whose library is gone, or whose device's
//! fills are suspended or closed, does nothing.

use std::collections::HashSet;

use metal2vulkan::library::{Function, FunctionStage};
use metal2vulkan::pipeline::COMPILED_STAGE_WEIGHT;
use metal2vulkan_runtime as rt;

use crate::core::num::ToU64 as _;
use crate::core::platform::Handle as _;
use crate::core::platform::device::Owner;
use crate::core::platform::stage::Guess;
use crate::core::sync::Mutex;

use super::device::RtDevice;
use super::pipeline::Taking;
use super::stage::{StageKey, stage_of};
use super::{RtObj, RtPlatform};

/// The most kernels of one library guessed at (the module's docs).
const GUESSES_MOST: usize = 8;

/// The part of rt's stage bound a kernel's weight must come to by its length, in quarters: three,
/// as a kernel's length is not its weight.
const NEAR_BOUND: u64 = 3;

/// The libraries a device's guesses were handed out for, by content.
#[derive(Debug, Default)]
pub(crate) struct Guessed(Mutex<HashSet<[u8; 32]>>);

/// The guesses at the creates that may follow the one of `descriptor`, which rt refused for
/// `held`, its kernel's stage (the module's docs).
pub(super) fn guesses(
    device: &RtObj<RtDevice>,
    by: Owner<'_, RtPlatform>,
    descriptor: &rt::ComputePipelineDescriptor,
    held: &StageKey,
) -> Vec<Guess> {
    let rt::StageSource::Function(stage) = &descriptor.kernel else {
        return Vec::new();
    };
    let constants = !stage.constants.is_empty() || !stage.function.info().constants.is_empty();
    if constants || !stage.linked.is_empty() {
        return Vec::new();
    }
    let others = others(&stage.function, held.weight());
    if others.is_empty()
        || !(device.guessed().0.lock()).insert(*stage.function.library_content_hash())
    {
        return Vec::new();
    }
    log::info!(
        target: super::TARGET,
        "stage {held:?}: {} other kernels of its library are lowered ahead of their creates",
        others.len()
    );
    (others.into_iter())
        .map(|function| guess(device, by, of_library(descriptor, stage, function)))
        .collect()
}

/// The other kernels of `held`'s library that may weigh past the stage bound, as `held`, which
/// weighs `weight`, does (the module's docs).
fn others(held: &Function, weight: u64) -> Vec<Function> {
    let Some(library) = held.library() else {
        return Vec::new();
    };
    let mut others: Vec<Function> = (0_u32..)
        .zip(library.functions())
        .filter(|(index, info)| {
            *index != held.index()
                && info.stage == FunctionStage::Kernel
                && info.constants.is_empty()
        })
        .filter_map(|(index, _)| library.function_at(index).ok())
        .filter(|other| {
            may_be_past_bound(
                other.bitcode().len().to_u64(),
                held.bitcode().len().to_u64(),
                weight,
            )
        })
        .collect();
    others.sort_by_key(|other| std::cmp::Reverse(other.bitcode().len()));
    others.truncate(GUESSES_MOST);
    others
}

/// Whether a kernel of `length` bytes may weigh past the stage bound, where one of `held` bytes
/// weighs `weight` (the module's docs).
fn may_be_past_bound(length: u64, held: u64, weight: u64) -> bool {
    let of = |a: u64, b: u64| u128::from(a) * u128::from(b);
    of(length, weight) * 4 >= of(held, COMPILED_STAGE_WEIGHT) * u128::from(NEAR_BOUND)
}

/// `descriptor`, whose kernel is `stage`, with `function` of the same library for its kernel, made
/// as `stage` was, and `function` itself.
fn of_library(
    descriptor: &rt::ComputePipelineDescriptor,
    stage: &rt::FunctionDescriptor,
    function: Function,
) -> (rt::ComputePipelineDescriptor, Function) {
    let mut kernel = stage.clone();
    kernel.function = function.clone();
    let mut descriptor = descriptor.clone();
    descriptor.kernel = rt::StageSource::Function(kernel);
    (descriptor, function)
}

/// The guess at a create of `descriptor`, whose kernel is `function`.
fn guess(
    device: &RtObj<RtDevice>,
    by: Owner<'_, RtPlatform>,
    (descriptor, function): (rt::ComputePipelineDescriptor, Function),
) -> Guess {
    let rt = device.rt_for(by).clone();
    let device = device.clone_ref();
    Box::new(move || {
        let fills = device.stage_fills();
        if !fills.open() || function.library().is_none() {
            return;
        }
        let mut taking = Taking::new(&device);
        let made = rt.new_compute_pipeline_state(&descriptor, |samplers| taking.ids(samplers));
        // The state goes before its samplers' indices, as a kept one's would.
        let stage = made.as_ref().err().and_then(stage_of);
        drop(made);
        taking.give_back();
        if let Some(stage) = stage {
            fills.guess(stage, Box::new(move || function.library().is_none()));
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A kernel is guessed at where its length says three quarters of the bound or more, by the
    /// held one's length and weight.
    #[test]
    fn a_kernel_is_guessed_at_by_its_length() {
        let bound = COMPILED_STAGE_WEIGHT;
        assert!(may_be_past_bound(1000, 1000, bound + 1));
        assert!(may_be_past_bound(750, 1000, bound + 1));
        assert!(!may_be_past_bound(740, 1000, bound));
        assert!(may_be_past_bound(380, 1000, bound * 2));
        assert!(!may_be_past_bound(0, 1000, bound * 2));
    }
}
