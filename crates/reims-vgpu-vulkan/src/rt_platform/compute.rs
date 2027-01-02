//! The rt platform's compute encoders ([`RtComputeEncoder`]): rt's, which records each dispatch
//! into its command buffer at once, with the barriers its hazards need.
//!
//! - **Each command is rt's call.** A list (`setBuffers:offsets:withRange:`,
//!   `setTextures:withRange:`, `setSamplerStates:withRange:` and its form with LOD clamps,
//!   `setVisibleFunctionTables:withBufferRange:`, `useResources:count:usage:`,
//!   `useHeaps:count:`) is one call per entry, in its order. A visible function table takes its
//!   buffer index as a buffer would (`super::function_table`), and a nil one unbinds it. The
//!   dispatch type is rt's: serial for `computeCommandEncoder`, the descriptor's for
//!   `computeCommandEncoderWithDescriptor:`.
//! - **A pipeline state the encoder sets is kept by its command buffer** until the command buffer
//!   completes ([`Kept`]), as rt keeps its own: the sampler indices a state numbers
//!   (`super::pipeline`) go back only once no work recorded with it can read them.
//! - **Attribute strides** (`setBufferOffset:attributeStride:atIndex:`,
//!   `setBuffers:offsets:attributeStrides:withRange:`, which the guest's
//!   `setBuffer:offset:attributeStride:atIndex:` and `setBytes:length:attributeStride:atIndex:`
//!   arrive as) are rt's calls with the stride: a `[[stage_in]]` attribute a kernel reads by thread
//!   position through a layout of `MTLBufferLayoutStrideDynamic` is fetched at the stride its
//!   buffer's last bind gave. A bind without one binds rt's stride of 0.
//! - **The stage-in region**: `setStageInRegion:` is rt's, the region the encoder's later
//!   dispatches fetch a kernel's `[[stage_in]]` attributes by.
//!   `setStageInRegionWithIndirectBuffer:indirectBufferOffset:` is rt's call too: the later
//!   dispatches read the region from the buffer's 24 bytes there as they run, what an earlier
//!   dispatch wrote into them included. An offset off a multiple of 4 is Metal's refusal,
//!   counted (`rt-refused-metal`), and one without 24 bytes after it in the buffer rt's own
//!   (`rt-refused-ours`), as Metal's headers name no such rule; the encoder's region then stays
//!   the one set before it, or none.
//! - **Barriers**: `memoryBarrierWithScope:` and `memoryBarrierWithResources:count:` are rt's one
//!   global barrier, whatever the scope or the resources.
//! - **The imageblock size**: `setImageblockWidth:height:` is rt's, the size of the explicit
//!   imageblock each threadgroup of the encoder's later dispatches takes, direct or indirect; an
//!   encoder that sets none dispatches at 1 by 1, as Metal's does (`IMAGEBLOCK_UNSET`, core's
//!   `platform::compute`), and a kernel that reaches no imageblock reads none. rt refuses a width
//!   or a height that is not a power of two, 0 included, or more than 1024 cells
//!   (`Refusal::ImageblockSize`): sizes Metal's validation layer stops at the call (measured on
//!   the M3 Max, rt's `Refusal::ImageblockSize` docs), so the refusal is counted by its basis as
//!   Metal's (`rt-refused-metal`), and the encoder's later dispatches run at the size set before
//!   it. What Metal does with such a size without its validation layer is not measured.
//! - **Each dispatch rt encodes is counted by its form**, with one relaxed add, for the counts
//!   line, where rt counts none: direct (`dispatchThreads:threadsPerThreadgroup:` and
//!   `dispatchThreadgroups:threadsPerThreadgroup:`, [`DISPATCHES_DIRECT_CODE`]) and indirect
//!   (`dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:`,
//!   [`DISPATCHES_INDIRECT_CODE`]), amounts on the line ([`fold_dispatches`]). A dispatch counts
//!   once, however many threads or threadgroups it runs, as rt records it, after any wait for its
//!   stage's fill; one that records nothing (a refusal, a skip, a form rt has not built) counts
//!   none.
//! - **An execution of an indirect command buffer** is rt's, of a range the CPU gives and of one a
//!   buffer holds: it runs the dispatches of the range, which may run at once but where one has a
//!   barrier, and waits for its stage's fill as a dispatch does. Metal's refusals of one: a buffer of
//!   draws, a range past the buffer's commands, and no pipeline state set where the commands
//!   inherit the encoder's. Its dispatches count in neither form.
//! - **No usage**: `useResources:count:usage:` of usage 0 declares nothing, and is no refusal: no
//!   line, no count (a nil resource of a concurrent encoder's is still Metal's refusal, below).
//!   Measured with `useResource:usage:` and the render encoder's `useResource:usage:stages:` on a
//!   Radeon Pro 5300M and a UHD 630 under macOS 26.7.1: Metal's API validation
//!   (`MTL_DEBUG_LAYER=1`) accepts usage 0 with no message and ends the process at usage 8
//!   ("usage (0x8) has an invalid value"), its GPU validation (`MTL_SHADER_VALIDATION=1`) finds
//!   the resources either names not resident, as with no declaration, and without validation both
//!   run as no declaration.
//! - **Metal's refusals**, each encoding nothing, counted (`rt-refused-metal`): a nil indirect
//!   buffer and a nil resource in a concurrent encoder's `useResources:count:usage:`, at each of
//!   which Metal ends the process; a dispatch with no pipeline state set, or with nil set since; a
//!   usage with a bit past sample (4); an index, a length or a size past rt's 32 bits; a list of
//!   another length than its range; and a command after `endEncoding`. A nil entry of a serial
//!   encoder's resources, or of a heap list, is skipped, as Metal skips it.
//! - **A dispatch that encodes commands** into an indirect command buffer its encoder declares none
//!   of is made again once the encoder declared those of its guest's process (`super::icb`'s docs,
//!   "A buffer nothing declares").
//! - **A stage's fill holds a dispatch.** Where rt refuses a dispatch for a stage whose compile is
//!   not in its store, counted (`super::stage`, `UNFILLED_AT_DISPATCH`), the dispatch waits for
//!   that stage's fill ([`held`]) and is made again after the fill filled the store, an execution of
//!   several such kernels once for each. After a fill that failed or breached it is skipped,
//!   encoding nothing, counted under its end's code (`super::stage::skipped`); after a cancelled
//!   fill it is rt's refusal.
//! - **A command refused for a reason that is not Metal's fails its command buffer** with Metal's
//!   `Internal` (1): it is answered as dropped ([`Stop::answer`]), on which its caller fails the
//!   guest's command buffer. A dispatch whose kernel does not compile is one, each time: Metal
//!   compiles any kernel it made a state of, so the guest expects such work done unless its
//!   command buffer says otherwise. It is skipped where its stage's fill breached, refused at once
//!   with no fill asked where rt keeps the breach, or refused by the driver, its pipeline's
//!   compile among the calls it may fail.
//!
//! A command rt refuses encodes nothing, counted under the refusal's kind; in a list, the entries
//! before the refused one are bound. The first line of each kind of rt's refusals of a dispatch,
//! and of an unbuilt one, names the kernel of the pipeline state set
//! (`super::unbuilt::naming_functions`).

use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use metal2vulkan_runtime as rt;

use crate::core::platform::blit::ResourceRef;
use crate::core::platform::compute::{ComputeCmd, ComputeEncoder};
use crate::core::platform::stage::{Refused, StageFills, held};
use crate::core::platform::types::{MtlSize, NsRange};
use crate::core::platform::{Encoded, Handle, ObjId, Platform};
use crate::core::sync::Mutex;
use crate::recorder::recorded;

use super::blit::{NIL, Stop, report};
use super::command::{Kept, OpenMark};
use super::copied::Used;
use super::diag::{FunctionName, Use};
use super::fault::{EncoderKind, EncoderNames, Naming};
use super::stage::{StageKey, skipped, unfilled_at_dispatch};
use super::unbuilt::naming_functions;
use super::{RtObj, RtPlatform};

/// An index, a length or a size past rt's 32 bits.
const WIDE: Stop = Stop::Metal("an index, a length or a size past 32 bits");

/// The code of the direct dispatches rt encoded, `dispatchThreads:threadsPerThreadgroup:` and
/// `dispatchThreadgroups:threadsPerThreadgroup:`, an amount on the counts line
/// ([`fold_dispatches`]).
pub const DISPATCHES_DIRECT_CODE: &str = "rt-dispatches-direct";

/// The code of the indirect dispatches rt encoded,
/// `dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:`, an amount
/// on the counts line ([`fold_dispatches`]).
pub const DISPATCHES_INDIRECT_CODE: &str = "rt-dispatches-indirect";

/// The direct dispatches rt encoded since the last fold ([`fold_dispatches`]).
static DIRECT_DISPATCHES: AtomicU64 = AtomicU64::new(0);

/// The indirect dispatches rt encoded since the last fold ([`fold_dispatches`]).
static INDIRECT_DISPATCHES: AtomicU64 = AtomicU64::new(0);

/// Counts by code (`crate::answer::count_measure_by`) the dispatches rt encoded since the last fold,
/// direct ([`DISPATCHES_DIRECT_CODE`]) and indirect ([`DISPATCHES_INDIRECT_CODE`]), so the counts
/// line carries their totals; `super::device::fold_metrics` folds them.
pub(super) fn fold_dispatches() {
    let direct = DIRECT_DISPATCHES.swap(0, Ordering::Relaxed);
    let indirect = INDIRECT_DISPATCHES.swap(0, Ordering::Relaxed);
    crate::answer::count_measure_by(DISPATCHES_DIRECT_CODE, direct);
    crate::answer::count_measure_by(DISPATCHES_INDIRECT_CODE, indirect);
}

/// A dispatch at `sel` that [`held`] did not make, `refused`: skipped where its stage's fill failed
/// or breached ([`skipped`]), otherwise rt's refusal. [`Stop::answer`] says which fail its command
/// buffer.
fn unmade(sel: &'static str, refused: Refused<rt::Error>) -> Stop {
    if let Some(end) = refused.fill
        && skipped(sel, end)
    {
        return Stop::Skipped;
    }
    Stop::Rt(refused.error)
}

/// `id<MTLComputeCommandEncoder>` on metal2vulkan-runtime.
pub struct RtComputeEncoder {
    /// rt's encoder and what the encoder set.
    open: Mutex<Open>,
    /// Its command buffer's mark of it open, until it ends.
    mark: OpenMark,
    /// What its command buffer keeps until it completes.
    kept: Kept,
    /// Whether its dispatch type is concurrent.
    concurrent: bool,
    /// Its device's stage fills, which its dispatches wait for.
    fills: Arc<StageFills<StageKey>>,
}

/// An encoder's rt encoder, until `endEncoding` ends it, its pipeline state, and what it names.
struct Open {
    /// rt's encoder.
    rt: Option<rt::ComputeCommandEncoder>,
    /// The pipeline state set last, which the command buffer keeps: none before one is set, or
    /// once nil is.
    pipeline: Option<ObjId>,
    /// The name of the kernel of the pipeline state set last, which the first line of each kind
    /// of rt's refusals of a dispatch names (`super::unbuilt::naming_functions`).
    kernel: Option<FunctionName>,
    /// What its commands name, for a lost device's lines (`super::fault`'s docs, "The command
    /// buffers in flight"), which join its command buffer's as it ends or goes.
    naming: Naming,
}

impl RtComputeEncoder {
    /// The encoder over rt's `encoder`, open as `mark` marks it, its pipeline states kept in
    /// `kept`; `concurrent` where its dispatch type is; its dispatches wait for `fills`.
    pub fn new(
        encoder: rt::ComputeCommandEncoder,
        mark: OpenMark,
        kept: Kept,
        concurrent: bool,
        fills: Arc<StageFills<StageKey>>,
    ) -> RtComputeEncoder {
        let names = EncoderNames::new(EncoderKind::Compute);
        RtComputeEncoder {
            open: Mutex::new(Open {
                rt: Some(encoder),
                pipeline: None,
                kernel: None,
                naming: Naming::new(kept.encoded(), names),
            }),
            mark,
            kept,
            concurrent,
            fills,
        }
    }

    /// Encodes `cmd` but `endEncoding`, which the caller ends.
    fn command(&self, open: &mut Open, cmd: &ComputeCmd<'_, RtPlatform>) -> Result<(), Stop> {
        let sel = cmd.selector();
        let Open {
            rt: encoder,
            pipeline,
            kernel,
            ..
        } = open;
        let Some(e) = encoder.as_mut() else {
            return Err(Stop::Metal("a command after endEncoding"));
        };
        match *cmd {
            ComputeCmd::DispatchThreadgroups {
                threadgroups_per_grid,
                threads_per_threadgroup,
            } => {
                set(*pipeline)?;
                let groups = size(threadgroups_per_grid)?;
                let threads = size(threads_per_threadgroup)?;
                let dispatch = || e.dispatch_threadgroups(groups, threads);
                held(&self.fills, dispatch, unfilled_at_dispatch)
                    .map_err(|refused| unmade(sel, refused))?;
                DIRECT_DISPATCHES.fetch_add(1, Ordering::Relaxed);
            }
            ComputeCmd::DispatchThreadgroupsIndirect {
                indirect_buffer,
                indirect_buffer_offset,
                threads_per_threadgroup,
            } => {
                let buffer = indirect_buffer.ok_or(NIL)?;
                set(*pipeline)?;
                let threads = size(threads_per_threadgroup)?;
                let offset = indirect_buffer_offset;
                let dispatch =
                    || e.dispatch_threadgroups_with_indirect_buffer(buffer.rt(), offset, threads);
                held(&self.fills, dispatch, unfilled_at_dispatch)
                    .map_err(|refused| unmade(sel, refused))?;
                INDIRECT_DISPATCHES.fetch_add(1, Ordering::Relaxed);
            }
            ComputeCmd::DispatchThreads {
                threads_per_grid,
                threads_per_threadgroup,
            } => {
                set(*pipeline)?;
                let grid = size(threads_per_grid)?;
                let threads = size(threads_per_threadgroup)?;
                let dispatch = || e.dispatch_threads(grid, threads);
                held(&self.fills, dispatch, unfilled_at_dispatch)
                    .map_err(|refused| unmade(sel, refused))?;
                DIRECT_DISPATCHES.fetch_add(1, Ordering::Relaxed);
            }
            ComputeCmd::EndEncoding => {}
            // rt's, which records nothing: rt runs the encoder's commands after the queue's work
            // encoded before them, all stages after all stages (render.rs's arm says how).
            ComputeCmd::BarrierAfterQueueStages { .. } => e.barrier_after_queue_stages(),
            ComputeCmd::ExecuteCommandsIndirect {
                indirect_commandbuffer,
                indirect_range_buffer,
                indirect_buffer_offset,
            } => {
                if indirect_commandbuffer.inherits_state() {
                    set(*pipeline)?;
                }
                let (commands, ranges) = (indirect_commandbuffer.rt(), indirect_range_buffer.rt());
                let execution = || {
                    e.execute_commands_in_buffer_with_range(
                        commands,
                        ranges,
                        indirect_buffer_offset,
                    )
                };
                held(&self.fills, execution, unfilled_at_dispatch)
                    .map_err(|refused| unmade(sel, refused))?;
            }
            ComputeCmd::ExecuteCommandsInBuffer {
                indirect_command_buffer,
                execution_range,
            } => {
                if indirect_command_buffer.inherits_state() {
                    set(*pipeline)?;
                }
                let range = super::icb::commands(execution_range)?;
                let commands = indirect_command_buffer.rt();
                let execution = || e.execute_commands_in_buffer(commands, range.clone());
                held(&self.fills, execution, unfilled_at_dispatch)
                    .map_err(|refused| unmade(sel, refused))?;
            }
            ComputeCmd::MemoryBarrierWithResources { .. }
            | ComputeCmd::MemoryBarrierWithScope { .. } => e.memory_barrier(),
            ComputeCmd::SetBufferOffset { offset, index } => {
                e.set_buffer_offset(offset, small(index)?)?;
            }
            ComputeCmd::SetBufferOffsetAttributeStride {
                offset,
                stride,
                index,
            } => {
                e.set_buffer_offset_with_attribute_stride(offset, stride, small(index)?)?;
            }
            ComputeCmd::SetBuffersAttributeStrides {
                buffers,
                offsets,
                strides,
                range,
            } => {
                let at = slots(range, &[buffers.len(), offsets.len(), strides.len()])?;
                let binds = buffers.iter().zip(offsets).zip(strides).zip(at);
                for (((buffer, &offset), &stride), index) in binds {
                    let buffer = buffer.map(|b| b.rt());
                    e.set_buffer_with_attribute_stride(buffer, offset, stride, index)?;
                }
            }
            ComputeCmd::SetBuffers {
                buffers,
                offsets,
                range,
            } => {
                let at = slots(range, &[buffers.len(), offsets.len()])?;
                for ((buffer, &offset), index) in buffers.iter().zip(offsets).zip(at) {
                    e.set_buffer(buffer.map(|b| b.rt()), offset, index)?;
                }
            }
            ComputeCmd::SetComputePipelineState { state } => {
                let Some(state) = state else {
                    *pipeline = None;
                    *kernel = None;
                    return Ok(());
                };
                e.set_compute_pipeline_state(state.rt())?;
                let id = state.id();
                if *pipeline != Some(id) {
                    self.kept.keep(id, || Box::new(state.clone_ref()));
                    *pipeline = Some(id);
                    *kernel = state.kernel().cloned();
                }
            }
            ComputeCmd::SetSamplerStatesLodClamps {
                samplers,
                lod_min_clamps,
                lod_max_clamps,
                range,
            } => {
                let lengths = [samplers.len(), lod_min_clamps.len(), lod_max_clamps.len()];
                let at = slots(range, &lengths)?;
                let clamps = lod_min_clamps.iter().zip(lod_max_clamps);
                for ((sampler, (&min, &max)), index) in samplers.iter().zip(clamps).zip(at) {
                    let sampler = sampler.map(|s| s.rt());
                    e.set_sampler_state_with_lod_clamps(sampler, min, max, index)?;
                }
            }
            ComputeCmd::SetSamplerStates { samplers, range } => {
                let at = slots(range, &[samplers.len()])?;
                for (sampler, index) in samplers.iter().zip(at) {
                    e.set_sampler_state(sampler.map(|s| s.rt()), index)?;
                }
            }
            ComputeCmd::SetStageInRegion { region } => {
                let o = region.origin;
                e.set_stage_in_region(rt::Region {
                    origin: [small(o.x)?, small(o.y)?, small(o.z)?],
                    size: size(region.size)?,
                });
            }
            ComputeCmd::SetStageInRegionIndirect {
                indirect_buffer,
                indirect_buffer_offset,
            } => {
                e.set_stage_in_region_with_indirect_buffer(
                    indirect_buffer.rt(),
                    indirect_buffer_offset,
                )?;
            }
            ComputeCmd::SetTexture { texture, index } => {
                e.set_texture(texture.map(|t| t.rt()), small(index)?)?;
                if let Some(texture) = texture {
                    self.kept.used(texture, Use::Slot);
                }
            }
            ComputeCmd::SetTextures { textures, range } => {
                let at = slots(range, &[textures.len()])?;
                for (texture, index) in textures.iter().zip(at) {
                    e.set_texture(texture.map(|t| t.rt()), index)?;
                    if let Some(texture) = texture {
                        self.kept.used(texture, Use::Slot);
                    }
                }
            }
            ComputeCmd::SetImageblockWidth { width, height } => {
                e.set_imageblock_size(small(width)?, small(height)?)?;
            }
            ComputeCmd::SetThreadgroupMemoryLength { length, index } => {
                e.set_threadgroup_memory_length(small(length)?, small(index)?)?;
            }
            ComputeCmd::SetVisibleFunctionTable {
                function_table,
                buffer_index,
            } => {
                let table = function_table.map(|t| t.rt());
                e.set_visible_function_table(table, small(buffer_index)?)?;
            }
            ComputeCmd::SetVisibleFunctionTables {
                function_tables,
                range,
            } => {
                let at = slots(range, &[function_tables.len()])?;
                for (table, index) in function_tables.iter().zip(at) {
                    e.set_visible_function_table(table.map(|t| t.rt()), index)?;
                }
            }
            ComputeCmd::UpdateFence { fence } => e.update_fence(fence)?,
            ComputeCmd::WaitForFence { fence } => e.wait_for_fence(fence)?,
            ComputeCmd::UseHeaps { heaps } => {
                for heap in heaps.iter().flatten() {
                    e.use_heap(heap.block_id())?;
                }
            }
            ComputeCmd::UseResources { resources, usage } => {
                let usage = resource_usage(usage)?;
                if self.concurrent && resources.iter().any(Option::is_none) {
                    return Err(Stop::Metal(
                        "a nil resource in a concurrent encoder, which ends Metal's process",
                    ));
                }
                if let Some(usage) = usage {
                    for resource in resources.iter().flatten() {
                        e.use_resource(declared(&self.kept, resource), usage)?;
                    }
                }
            }
        }
        Ok(())
    }
}

/// Whether `cmd` is a dispatch, which runs the kernel of the pipeline state set.
fn dispatches(cmd: &ComputeCmd<'_, RtPlatform>) -> bool {
    matches!(
        cmd,
        ComputeCmd::DispatchThreadgroups { .. }
            | ComputeCmd::DispatchThreadgroupsIndirect { .. }
            | ComputeCmd::DispatchThreads { .. }
    )
}

/// `Ok` where a pipeline state is set ([`Open::pipeline`]); a dispatch without one is Metal's
/// refusal.
fn set(pipeline: Option<ObjId>) -> Result<(), Stop> {
    match pipeline {
        Some(_) => Ok(()),
        None => Err(Stop::Metal("a dispatch with no pipeline state set")),
    }
}

/// `value` as rt's 32 bits.
pub(super) fn small(value: u64) -> Result<u32, Stop> {
    u32::try_from(value).map_err(|_| WIDE)
}

/// A grid's or a threadgroup's size as rt's.
pub(super) fn size(size: MtlSize) -> Result<[u32; 3], Stop> {
    Ok([small(size.width)?, small(size.height)?, small(size.depth)?])
}

/// The argument table indices of `range`, whose length each of the lists bound with it has
/// (`lengths`); another length, or an index past rt's 32 bits, is Metal's refusal.
pub(super) fn slots(range: NsRange, lengths: &[usize]) -> Result<Range<u32>, Stop> {
    let length = |n: usize| u64::try_from(n).ok();
    if lengths.iter().any(|&n| length(n) != Some(range.length)) {
        return Err(Stop::Metal("a list of another length than its range"));
    }
    let end = range.location.checked_add(range.length).ok_or(WIDE)?;
    Ok(small(range.location)?..small(end)?)
}

/// `MTLResourceUsage` as rt's: a value of read (1), write (2) and sample (4), or none for 0, which
/// declares nothing (the module's docs, "No usage"); a bit past sample is Metal's refusal. The
/// render encoder's `useResources:` takes it too (`super::render`).
pub(super) fn resource_usage(usage: u64) -> Result<Option<rt::ResourceUsage>, Stop> {
    if usage & !7 != 0 {
        return Err(Stop::Metal("a resource usage no Metal value is"));
    }
    let bits = [
        (1, rt::ResourceUsage::READ),
        (2, rt::ResourceUsage::WRITE),
        (4, rt::ResourceUsage::SAMPLE),
    ];
    Ok((bits.into_iter())
        .filter(|&(bit, _)| usage & bit != 0)
        .map(|(_, named)| named)
        .reduce(|a, b| a | b))
}

/// rt's resource of `resource`, which a compute or render encoder's `useResources:` declares to the
/// command buffer that keeps `kept`: a texture's declaration is a use of it where it is tiled
/// (`super::tiled`).
pub(super) fn declared<'r>(
    kept: &Kept,
    resource: &'r ResourceRef<'_, RtPlatform>,
) -> rt::Resource<'r> {
    if let ResourceRef::Texture(t) = resource {
        kept.takes().used(t);
    }
    self::resource(resource)
}

/// rt's resource of `of`.
pub(super) fn resource<'r>(of: &'r ResourceRef<'_, RtPlatform>) -> rt::Resource<'r> {
    match of {
        ResourceRef::Buffer(b) => rt::Resource::Buffer(b.rt()),
        ResourceRef::Texture(t) => rt::Resource::Texture(t.rt()),
        ResourceRef::Icb(icb) => rt::Resource::IndirectCommandBuffer(icb.rt()),
    }
}

/// Notes the copies `cmd` uses in `used` ([`Used`]): those the buffers it sets, the heaps and
/// resources it declares and its indirect buffers lie over, each in a use that can write it but
/// an indirect buffer's and a resource's declared for reading alone. Its textures are
/// noted as they bind ([`Kept::used`]).
fn note_copies(used: &Used, cmd: &ComputeCmd<'_, RtPlatform>) {
    if !super::copied::any() {
        return;
    }
    match cmd {
        ComputeCmd::DispatchThreadgroupsIndirect {
            indirect_buffer: buffer,
            ..
        } => buffer.iter().for_each(|b| used.buffer_read(b)),
        ComputeCmd::ExecuteCommandsIndirect {
            indirect_range_buffer: buffer,
            ..
        }
        | ComputeCmd::SetStageInRegionIndirect {
            indirect_buffer: buffer,
            ..
        } => used.buffer_read(buffer),
        ComputeCmd::SetBuffers { buffers, .. }
        | ComputeCmd::SetBuffersAttributeStrides { buffers, .. } => {
            buffers.iter().flatten().for_each(|b| used.buffer(b));
        }
        ComputeCmd::UseHeaps { heaps } => heaps.iter().flatten().for_each(|h| used.heap(h)),
        ComputeCmd::UseResources { resources, usage } => {
            resources
                .iter()
                .flatten()
                .for_each(|r| used.resource(r, *usage));
        }
        _ => {}
    }
}

/// Notes in `names` what `cmd` names (`super::fault`'s docs, "The command buffers in flight"): the
/// buffers it binds, and the heaps and resources it declares, by their names.
fn note_names(names: &mut EncoderNames, cmd: &ComputeCmd<'_, RtPlatform>) {
    match cmd {
        ComputeCmd::SetBuffers { buffers, .. }
        | ComputeCmd::SetBuffersAttributeStrides { buffers, .. } => {
            for buffer in buffers.iter().flatten() {
                names.bound_buffers.add_named(buffer.named());
            }
        }
        ComputeCmd::UseHeaps { heaps } => {
            for heap in heaps.iter().flatten() {
                names.heaps.add_named(heap.named());
            }
        }
        ComputeCmd::UseResources { resources, .. } => note_declared(names, resources),
        _ => {}
    }
}

/// Notes in `names` the resources a `useResources:` call declares, by their names (an indirect
/// command buffer, which rt builds none of, as none).
pub(super) fn note_declared(
    names: &mut EncoderNames,
    resources: &[Option<ResourceRef<'_, RtPlatform>>],
) {
    for resource in resources.iter().flatten() {
        match resource {
            ResourceRef::Buffer(buffer) => names.declared_buffers.add_named(buffer.named()),
            ResourceRef::Texture(texture) => names.declared_textures.add_named(texture.named()),
            ResourceRef::Icb(_) => {}
        }
    }
}

impl RtObj<RtComputeEncoder> {
    /// `cmd` on rt's encoder (the module's docs); `endEncoding` ends rt's encoder. Whether rt
    /// recorded it: refused where it stopped, at Metal's refusal, an unbuilt piece or rt's own,
    /// each counted ([`report`]), as its stop answers ([`Stop::answer`]).
    fn send(&self, cmd: ComputeCmd<'_, RtPlatform>) -> Encoded {
        let sel = cmd.selector();
        let ending = matches!(cmd, ComputeCmd::EndEncoding);
        let dispatch = dispatches(&cmd);
        note_copies(self.kept.copies(), &cmd);
        let mut open = self.open.lock();
        if let Some(names) = open.naming.names() {
            note_names(names, &cmd);
        }
        let mut stopped = self.command(&mut open, &cmd).err();
        if let Some(stop) = &stopped
            && super::icb::undeclared(stop)
            && let Some(e) = open.rt.as_mut()
        {
            let process = self.kept.process();
            match process.declared(sel, |icb, usage| e.use_resource(icb, usage)) {
                Ok(true) => stopped = self.command(&mut open, &cmd).err(),
                Ok(false) => {}
                Err(stop) => stopped = Some(stop),
            }
        }
        let functions = match (&stopped, &open.kernel) {
            (Some(Stop::Rt(_) | Stop::Unbuilt(_)), Some(kernel)) if dispatch => {
                vec![("kernel", kernel.clone())]
            }
            _ => Vec::new(),
        };
        if ending && let Some(e) = open.rt.take() {
            e.end_encoding();
            self.mark.end();
            open.naming.end();
        }
        drop(open);
        let Some(stop) = stopped else {
            return Encoded::RECORDED;
        };
        self.kept.stopped(&stop);
        let answer = stop.answer();
        naming_functions(functions, || report(sel, stop));
        answer
    }
}

impl ComputeEncoder<RtPlatform> for RtObj<RtComputeEncoder> {
    /// rt's command ([`Self::send`]), answering whether rt recorded it: refused where it stopped,
    /// at Metal's refusal, an unbuilt piece or rt's own, each counted ([`report`]).
    fn encode(&self, cmd: ComputeCmd<'_, RtPlatform>) -> Encoded {
        recorded!(crate::recorder::rec_call!(@cmd self, cmd), || -> Encoded {
            self.send(cmd)
        })
    }

    /// rt's `updateFence:` ([`Self::send`]), answering whether rt recorded it.
    fn update_fence(&self, fence: &<RtPlatform as Platform>::Fence) -> Encoded {
        let cmd = ComputeCmd::UpdateFence { fence };
        recorded!(crate::recorder::rec_call!(@cmd self, cmd), || -> Encoded {
            self.send(cmd)
        })
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::answer::counted;
    use crate::core::num::ToU64 as _;
    use crate::core::platform::command::{CommandBuffer as _, CommandQueue as _, CompletedInfo};
    use crate::core::platform::device::GpuDevice as _;
    use crate::core::platform::resource::{Buffer as _, Heap as _, Library as _};
    use crate::core::platform::types::{CommandBufferStatus, MtlOrigin, MtlRegion};
    use crate::core::platform::values::{
        ComputePassDesc, FullComputePipelineDesc, HeapDesc, OptionSet, SamplerDesc, TextureDesc,
    };
    use crate::rt_platform::unbuilt::RtRefusal;
    use crate::rt_platform::{RtBuffer, RtCommandBuffer, RtComputePipeline, RtDevice, RtQueue};

    const ADD: &[u8] = include_bytes!("../../../../tests/shaders/compute_add.metallib");
    const TGMEM: &[u8] = include_bytes!("../../../../tests/shaders/compute_tgmem.metallib");
    const TEXWRITE: &[u8] = include_bytes!("../../../../tests/shaders/compute_texwrite.metallib");
    const SAMPLE: &[u8] = include_bytes!("../../../../tests/shaders/compute_sample.metallib");
    const STAGEIN: &[u8] = include_bytes!("../../../../tests/shaders/compute_stagein.metallib");
    /// `mutdec_imageblock.metal`'s kernel, of an explicit imageblock, whose thread 0 writes the
    /// imageblock's width and height to buffer 0.
    const IMAGEBLOCK: &[u8] =
        include_bytes!("../../../../tests/shaders/mutdec_imageblock.metallib");
    /// Kernels of 28, 29 and 31 buffers (`compute_wide.metal`).
    const WIDE: &[u8] = include_bytes!("../../../../tests/shaders/compute_wide.metallib");
    const NUMBERED: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/numbered_samplers.metallib"));

    /// A stage's breach that rt keeps drops every dispatch of the stage, which fails its command
    /// buffer: the one whose fill breached, skipped, and one of a later command buffer, which rt
    /// refuses with no fill asked. So do a refusal left after a fill that filled the store and a
    /// compile the driver failed; Metal's own refusal does not.
    #[test]
    fn a_dispatch_whose_kernel_does_not_compile_is_dropped() {
        use crate::core::platform::stage::FillEnd;
        let sel = "dispatchThreads:threadsPerThreadgroup:";
        let breach = || {
            let cause = rt::StageGap::Breach(rt::StageBreach::Memory);
            rt::Error::Unsupported(rt::Gap::StageSize { weight: 1, cause })
        };
        let compile = || rt::Error::Vulkan {
            call: "vkCreateComputePipelines",
            result: ash::vk::Result::ERROR_UNKNOWN,
        };
        let metal = || rt::Error::Refused(rt::Refusal::NoPipeline);
        for (error, fill, answer) in [
            (breach(), Some(FillEnd::Breached), Encoded::DROPPED),
            (breach(), Some(FillEnd::Failed), Encoded::DROPPED),
            (breach(), None, Encoded::DROPPED),
            (breach(), Some(FillEnd::Filled), Encoded::DROPPED),
            (compile(), None, Encoded::DROPPED),
            (metal(), None, Encoded::REFUSED),
        ] {
            let said = format!("{error:?} after {fill:?}");
            let stop = unmade(sel, Refused { error, fill });
            assert_eq!(stop.answer(), answer, "{said}");
        }
    }

    /// The first `n` words of the Shared `buffer`.
    fn words(buffer: &RtObj<RtBuffer>, n: usize) -> Vec<u32> {
        assert!((4 * n).to_u64() <= buffer.length());
        // SAFETY: a Shared buffer's contents are mapped, at least `n` words long.
        unsafe { std::slice::from_raw_parts(buffer.contents().as_ptr::<u32>(), n) }.to_vec()
    }

    /// Encodes `cmds` into one compute encoder of a command buffer of `queue`, of `pass`'s
    /// dispatch type (serial where `None`), ends it, commits the command buffer and waits for
    /// it: its status then.
    fn run(
        queue: &RtObj<RtQueue>,
        pass: Option<&ComputePassDesc>,
        cmds: Vec<ComputeCmd<'_, RtPlatform>>,
    ) -> CommandBufferStatus {
        run_told(queue, pass, cmds).0
    }

    /// As [`run`], and the time the command buffer ran on the GPU, by its own GPU times; zero where
    /// it has none.
    fn run_told(
        queue: &RtObj<RtQueue>,
        pass: Option<&ComputePassDesc>,
        cmds: Vec<ComputeCmd<'_, RtPlatform>>,
    ) -> (CommandBufferStatus, Duration) {
        let made = queue.command_buffer();
        let made = made.expect("a command buffer");
        let (tell, told) = std::sync::mpsc::channel();
        made.add_completed_handler(Box::new(move |info: CompletedInfo| {
            let run = info.gpu_times_ns.map_or(0, |(start, end)| end - start);
            tell.send(Duration::from_nanos(run))
                .expect("a test that waits");
        }));
        let encoder = match pass {
            Some(pass) => made.compute_encoder_for_pass(pass),
            None => made.compute_encoder(),
        };
        let encoder = encoder.expect("a compute encoder");
        for cmd in cmds {
            encoder.encode(cmd).go_on();
        }
        assert_eq!(encoder.encode(ComputeCmd::EndEncoding), Encoded::RECORDED);
        assert_eq!(made.commit(), Ok(()));
        made.wait_until_completed();
        (made.status(), told.recv().expect("its completed handler"))
    }

    /// A one-dimensional grid of `n` threads, in one threadgroup.
    fn threads<'a>(n: u64) -> ComputeCmd<'a, RtPlatform> {
        ComputeCmd::DispatchThreads {
            threads_per_grid: MtlSize::new(n, 1, 1),
            threads_per_threadgroup: MtlSize::new(n, 1, 1),
        }
    }

    /// `buffers` bound from slot 0, each at offset 0.
    fn bind<'a>(buffers: &'a [Option<&'a RtObj<RtBuffer>>]) -> ComputeCmd<'a, RtPlatform> {
        static OFFSETS: [u64; 4] = [0; 4];
        ComputeCmd::SetBuffers {
            buffers,
            offsets: &OFFSETS[..buffers.len()],
            range: NsRange::new(0, buffers.len().to_u64()),
        }
    }

    /// A kernel gives indirect commands their pipeline states by the states' `gpuResourceID`s, which
    /// it reads of an argument buffer, and each command runs the state it was given. Each state made
    /// for indirect command buffers answers a number of its own, one state's always the same, and a
    /// state made without answers 0, as Metal's. Where rt makes no indirect command buffer on the
    /// device, the test prints so and stops.
    #[test]
    fn a_kernel_gives_indirect_dispatches_their_states_on_vulkan() {
        use crate::core::platform::icb::IndirectCommandBuffer as _;
        use crate::core::platform::resource::ComputePipeline as _;
        use crate::core::platform::values::IcbDesc;
        const STATES: &[u8] = include_bytes!("../../../../tests/shaders/icb_states.metallib");

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let library = device.new_library(STATES);
        let library = library.expect("a metallib").expect("a library");
        let state = |name: &str, indirect: bool| -> RtObj<RtComputePipeline> {
            let kernel = library.new_function(name).expect("a kernel of the table");
            let mut desc = FullComputePipelineDesc::new(&kernel);
            desc.fields.support_indirect_command_buffers = indirect;
            let made = device.new_compute_pipeline_state_full(&desc);
            made.expect("a compute state").expect("a compute state")
        };
        let (add, mul) = (state("icb_add", true), state("icb_mul", true));
        let encode = state("icb_set_states", false);
        let ids = [add.gpu_resource_id(), mul.gpu_resource_id()];
        assert!(ids[0] != 0 && ids[1] != 0 && ids[0] != ids[1], "{ids:?}");
        assert_eq!(ids, [add.gpu_resource_id(), mul.gpu_resource_id()]);
        assert_eq!(ids, [add.resource_index(), mul.resource_index()]);
        assert_eq!((encode.gpu_resource_id(), encode.resource_index()), (0, 0));

        let desc = IcbDesc {
            command_types: 1 << 6, // MTLIndirectCommandTypeConcurrentDispatchThreads
            max_kernel_buffer_bind_count: 2,
            ..IcbDesc::default()
        };
        let Some(icb) = device.new_indirect_command_buffer(&desc, 4, 0) else {
            println!("rt makes no indirect command buffer on this device");
            return;
        };
        let holding = |bytes: &[u8]| {
            let made = device.new_buffer_of_length(bytes.len().to_u64(), 0);
            let made = made.expect("a buffer");
            // SAFETY: the Shared buffer's contents are mapped, as long as `bytes`.
            unsafe {
                let at = made.contents().as_ptr::<u8>();
                at.copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
            }
            made
        };
        let held = [icb.gpu_resource_id(), ids[0], ids[1]].map(u64::to_le_bytes);
        let held = holding(held.as_flattened());
        let input = holding([7u32, 8, 9, 10].map(u32::to_le_bytes).as_flattened());
        let out = holding(&[0; 64]);
        let refused = || counted(RtRefusal::Refused.code()) + counted(RtRefusal::Gap.code());
        let before = refused();
        let written = [Some(ResourceRef::Icb(&icb))];
        let bound = [Some(&held), Some(&input), Some(&out)];
        let encoding = vec![
            ComputeCmd::SetComputePipelineState {
                state: Some(&encode),
            },
            bind(&bound),
            ComputeCmd::UseResources {
                resources: &written,
                usage: 2, // MTLResourceUsageWrite
            },
            threads(4),
        ];
        let done = CommandBufferStatus::COMPLETED;
        assert_eq!(run(&queue, None, encoding), done);
        let used = [
            Some(ResourceRef::Buffer(&input)),
            Some(ResourceRef::Buffer(&out)),
        ];
        let executing = vec![
            ComputeCmd::UseResources {
                resources: &used,
                usage: 3, // MTLResourceUsageRead | Write
            },
            ComputeCmd::ExecuteCommandsInBuffer {
                indirect_command_buffer: &icb,
                execution_range: NsRange::new(0, 4),
            },
        ];
        let concurrent = ComputePassDesc {
            dispatch_type: Some(1),
        };
        assert_eq!(run(&queue, Some(&concurrent), executing), done);
        assert_eq!(refused(), before);
        let (sum, product) = ([12, 13, 14, 15], [21, 24, 27, 30]);
        assert_eq!(words(&out, 16), [sum, product, sum, product].concat());
    }

    /// The dispatches a buffer's commands hold run as the CPU encoded them, with the encoder's
    /// pipeline state and buffers or their own, over a range the CPU gives and one a buffer holds:
    /// by threadgroups and by threads, one with a barrier after what those before it wrote. A
    /// command never encoded, one reset by its own call, by the buffer's or by a blit's, and one
    /// whose dispatch was refused run nothing; a blit's copy runs as its source, at its threadgroup
    /// memory's length. The buffer's render command, a compute command of a buffer of draws, an
    /// execution of either kind in the other's encoder, and one with no pipeline state set where
    /// the commands inherit it are Metal's refusals. Draws and dispatches in one buffer make none.
    /// Where rt makes no indirect command buffer on the device, the test prints so and stops.
    #[test]
    fn the_cpu_encodes_indirect_dispatches_on_vulkan() {
        use crate::core::platform::blit::{BlitCmd, BlitEncoder as _};
        use crate::core::platform::icb::{
            IcbComputeCmd as Icb, IndirectCommandBuffer as _, IndirectComputeCommand as _,
        };
        use crate::core::platform::values::IcbDesc;
        use crate::rt_platform::RtIcb;
        /// `MTLIndirectCommandTypeConcurrentDispatch` and `ConcurrentDispatchThreads`.
        const DISPATCHES: u64 = 1 << 5 | 1 << 6;

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let done = CommandBufferStatus::COMPLETED;
        let (metal, gap) = (RtRefusal::Refused.code(), RtRefusal::Gap.code());
        let holding = |values: &[u32]| {
            let made = device.new_buffer_of_length(4 * values.len().to_u64(), 0);
            let made = made.expect("a buffer");
            // SAFETY: the Shared buffer's contents are mapped, `values` long.
            unsafe {
                let at = made.contents().as_ptr::<u32>();
                at.copy_from_nonoverlapping(values.as_ptr(), values.len());
            }
            made
        };
        let state = |bytes: &[u8], name: &str| -> RtObj<RtComputePipeline> {
            let library = device.new_library(bytes);
            let library = library.expect("a metallib").expect("a library");
            let kernel = library.new_function(name).expect("a kernel of the table");
            let mut desc = FullComputePipelineDesc::new(&kernel);
            desc.fields.support_indirect_command_buffers = true;
            let made = device.new_compute_pipeline_state_full(&desc);
            made.expect("a compute state").expect("a compute state")
        };
        let of = |state: bool, buffers: bool, command_types: u64| IcbDesc {
            command_types,
            inherit_pipeline_state: state,
            inherit_buffers: buffers,
            max_vertex_buffer_bind_count: 2,
            max_kernel_buffer_bind_count: 2,
            max_kernel_threadgroup_memory_bind_count: 1,
            ..IcbDesc::default()
        };
        let make = |desc: IcbDesc| device.new_indirect_command_buffer(&desc, 5, 0);
        if make(of(false, false, 1)).is_none() {
            println!("rt makes no indirect command buffer on this device");
            return;
        }
        let before = counted(gap);
        assert!(
            make(of(false, false, 1 | DISPATCHES)).is_none(),
            "draws and dispatches"
        );
        assert_eq!(counted(gap), before + 1);

        let encoded = |icb: &RtObj<RtIcb>, index: u64, cmds: Vec<Icb<'_, RtPlatform>>| {
            let command = icb.compute_command(index).expect("a command");
            cmds.into_iter().for_each(|cmd| command.encode(cmd));
        };
        let groups = |n, size| Icb::ConcurrentDispatchThreadgroups {
            threadgroups_per_grid: MtlSize::new(n, 1, 1),
            threads_per_threadgroup: MtlSize::new(size, 1, 1),
        };
        let grid = |n, size| Icb::ConcurrentDispatchThreads {
            threads_per_grid: MtlSize::new(n, 1, 1),
            threads_per_threadgroup: MtlSize::new(size, 1, 1),
        };
        fn slot<'a>(buffer: &'a RtObj<RtBuffer>, offset: u64, index: u64) -> Icb<'a, RtPlatform> {
            Icb::SetKernelBuffer {
                buffer: Some(buffer),
                offset,
                index,
            }
        }
        fn uses<'a>(all: &'a [Option<ResourceRef<'a, RtPlatform>>]) -> ComputeCmd<'a, RtPlatform> {
            ComputeCmd::UseResources {
                resources: all,
                usage: 3,
            }
        }
        fn over(icb: &RtObj<RtIcb>, (at, length): (u64, u64)) -> ComputeCmd<'_, RtPlatform> {
            ComputeCmd::ExecuteCommandsInBuffer {
                indirect_command_buffer: icb,
                execution_range: NsRange::new(at, length),
            }
        }
        let concurrent = ComputePassDesc {
            dispatch_type: Some(1),
        };
        let add = state(ADD, "add_one");
        // Four words of input at byte 256, a later command's place of four words at each 256.
        let mut words_in = vec![0; 64];
        words_in.extend([7, 8, 9, 10]);
        let input = holding(&words_in);
        let filled = |out: &RtObj<RtBuffer>, n: usize| -> [u32; 4] {
            let all = words(out, 64 * 5);
            std::array::from_fn(|i| all[64 * n + i])
        };

        // Command 0 adds one, by threadgroups; 1 adds one to 0's answer, behind its barrier, by
        // threads in threadgroups they don't fill; 2 is never encoded; 3 is 0 at another place.
        for inherits in [false, true] {
            let before = (counted(metal), counted(gap));
            let icb = make(of(inherits, false, DISPATCHES)).expect("a buffer of dispatches");
            let (out, all) = (holding(&[0; 64 * 5]), icb.gpu_resource_id());
            assert_ne!(all, 0);
            let own = |mut cmds: Vec<_>| {
                if !inherits {
                    cmds.push(Icb::SetComputePipelineState {
                        pipeline_state: Some(&add),
                    });
                }
                cmds
            };
            let at = |n: u64| 256 * n;
            encoded(
                &icb,
                0,
                own(vec![slot(&out, 0, 0), slot(&input, 256, 1), groups(2, 2)]),
            );
            encoded(
                &icb,
                1,
                own(vec![
                    slot(&out, at(1), 0),
                    slot(&out, 0, 1),
                    Icb::SetBarrier,
                    grid(4, 3),
                ]),
            );
            encoded(
                &icb,
                3,
                own(vec![slot(&out, at(3), 0), slot(&input, 256, 1), grid(4, 4)]),
            );
            let used = [
                Some(ResourceRef::Buffer(&out)),
                Some(ResourceRef::Buffer(&input)),
            ];
            let ran = |execution| {
                let mut cmds = vec![uses(&used), execution];
                if inherits {
                    cmds.insert(0, ComputeCmd::SetComputePipelineState { state: Some(&add) });
                }
                assert_eq!(run(&queue, Some(&concurrent), cmds), done);
                let seen: [_; 4] = std::array::from_fn(|n| filled(&out, n));
                // SAFETY: the Shared buffer's contents are mapped, and its writers completed.
                unsafe { out.contents().as_ptr::<u32>().write_bytes(0, 64 * 5) };
                seen
            };
            let (one, two, none) = ([8, 9, 10, 11], [9, 10, 11, 12], [0; 4]);
            assert_eq!(ran(over(&icb, (0, 5))), [one, two, none, one], "{inherits}");
            assert_eq!(ran(over(&icb, (2, 2))), [none, none, none, one]);
            assert_eq!(ran(over(&icb, (2, 0))), [none; 4]);
            let ranges = holding(&[0xeeee_eeee, 0, 2]);
            let ranged = |offset| ComputeCmd::ExecuteCommandsIndirect {
                indirect_commandbuffer: &icb,
                indirect_range_buffer: &ranges,
                indirect_buffer_offset: offset,
            };
            assert_eq!(ran(ranged(4)), [one, two, none, none]);
            assert_eq!((counted(metal), counted(gap)), before);

            // A barrier taken back leaves the commands to run at once, which these two may.
            encoded(&icb, 1, vec![Icb::ClearBarrier, slot(&input, 256, 1)]);
            assert_eq!(ran(over(&icb, (0, 2))), [one, one, none, none]);

            // A dispatch refused for a size past 32 bits runs nothing; the next one runs.
            encoded(&icb, 0, vec![groups(1 << 32, 1)]);
            assert_eq!(ran(over(&icb, (0, 1))), [none; 4]);
            assert_eq!(counted(metal), before.0 + 1);
            encoded(&icb, 0, vec![groups(4, 1)]);
            assert_eq!(ran(over(&icb, (0, 1))), [one, none, none, none]);

            // Reset each way, then encoded again.
            encoded(&icb, 0, vec![Icb::Reset]);
            icb.reset_with_range(1, 1);
            assert_eq!(ran(over(&icb, (0, 5))), [none, none, none, one]);
            let made = queue.command_buffer().expect("a command buffer");
            let blit = made.blit_encoder().expect("a blit encoder");
            for cmd in [
                BlitCmd::CopyIndirectCommandBuffer {
                    source: &icb,
                    source_range: NsRange::new(3, 1),
                    destination: &icb,
                    destination_index: 4,
                },
                BlitCmd::ResetCommandsInBuffer {
                    buffer: &icb,
                    range: NsRange::new(3, 1),
                },
                BlitCmd::EndEncoding,
            ] {
                assert_eq!(blit.encode(cmd), Encoded::RECORDED);
            }
            assert_eq!(made.commit(), Ok(()));
            made.wait_until_completed();
            assert_eq!(ran(over(&icb, (0, 4))), [none; 4]);
            assert_eq!(ran(over(&icb, (4, 1))), [none, none, none, one]);

            // Metal's refusals, each running nothing.
            assert!(icb.render_command(0).is_none());
            assert!(icb.compute_command(5).is_none());
            encoded(&icb, 0, vec![slot(&out, 0, 2)]);
            assert_eq!(counted(metal), before.0 + 4);
            assert_eq!(ran(over(&icb, (4, 2))), [none; 4]);
            assert_eq!(counted(metal), before.0 + 5);
            encoded(
                &icb,
                0,
                vec![Icb::SetComputePipelineState {
                    pipeline_state: inherits.then_some(&add),
                }],
            );
            assert_eq!(counted(metal), before.0 + 6);
            if inherits {
                assert_eq!(run(&queue, None, vec![over(&icb, (4, 1))]), done);
                assert_eq!(counted(metal), before.0 + 7);
            }
            assert_eq!(counted(gap), before.1);
        }

        // Commands of their own states and the encoder's buffers, with threadgroup memory of the
        // length each was given, the copy's its source's: a threadgroup's thread writes what the
        // thread opposite it put there.
        let before = (counted(metal), counted(gap));
        let icb = make(of(false, true, DISPATCHES)).expect("a buffer of dispatches");
        encoded(
            &icb,
            0,
            vec![
                Icb::SetComputePipelineState {
                    pipeline_state: Some(&state(TGMEM, "tg_reverse")),
                },
                Icb::SetThreadgroupMemoryLength {
                    length: 16,
                    index: 0,
                },
                groups(1, 4),
            ],
        );
        let made = queue.command_buffer().expect("a command buffer");
        let blit = made.blit_encoder().expect("a blit encoder");
        for cmd in [
            BlitCmd::CopyIndirectCommandBuffer {
                source: &icb,
                source_range: NsRange::new(0, 1),
                destination: &icb,
                destination_index: 1,
            },
            BlitCmd::EndEncoding,
        ] {
            assert_eq!(blit.encode(cmd), Encoded::RECORDED);
        }
        assert_eq!(made.commit(), Ok(()));
        for command in [0, 1] {
            let out = holding(&[0; 4]);
            let bound = [Some(&out)];
            let cmds = vec![bind(&bound), over(&icb, (command, 1))];
            assert_eq!(run(&queue, None, cmds), done);
            assert_eq!(words(&out, 4), [9, 6, 3, 0], "command {command}");
        }
        assert_eq!((counted(metal), counted(gap)), before);
    }

    /// An execution over commands that hold no dispatch yet is recorded at the commit with what they
    /// hold then. One rt refuses there runs nothing and is counted once; the executions before and
    /// after it run, and so does the command buffer committed next, whose handler runs after. The
    /// command buffer's own handler learns what it would have of a refusal at the call: nothing of
    /// Metal's, a threadgroup of more threads than its kernel takes, and Metal's internal error
    /// where rt lacks what Metal runs, a kernel with a texture. Where rt makes no indirect command
    /// buffer on the device, the test prints so and stops.
    #[test]
    fn a_refused_execution_recorded_at_the_commit_costs_itself_alone_on_vulkan() {
        use crate::core::platform::icb::{
            IcbComputeCmd as Icb, IndirectCommandBuffer as _, IndirectComputeCommand as _,
        };
        use crate::core::platform::values::IcbDesc;
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let desc = IcbDesc {
            command_types: 1 << 5, // MTLIndirectCommandTypeConcurrentDispatch
            max_kernel_buffer_bind_count: 2,
            ..IcbDesc::default()
        };
        let state = |metallib: &[u8], name: &str| {
            let library = device.new_library(metallib).expect("a metallib");
            let kernel = (library.expect("a library").new_function(name)).expect("its kernel");
            let mut of = FullComputePipelineDesc::new(&kernel);
            of.fields.support_indirect_command_buffers = true;
            let state = device.new_compute_pipeline_state_full(&of);
            state.expect("a compute state").expect("a compute state")
        };
        let (add, sample) = (state(ADD, "add_one"), state(SAMPLE, "sample_k"));
        let zeroed = |len: u64| {
            let made = device.new_buffer_of_length(len, 0).expect("a buffer");
            // SAFETY: the Shared buffer's contents are mapped, `len` bytes long.
            unsafe { made.contents().as_ptr::<u8>().write_bytes(0, len as usize) };
            made
        };
        let input = zeroed(256);
        let ended = |status, error: Option<i64>| (status, error);
        // The second execution's kernel and threads, how rt's refusal is counted, and what the
        // command buffer ends with.
        for (second, threads, refusal, ends) in [
            (
                &add,
                1 << 20,
                RtRefusal::Refused,
                ended(CommandBufferStatus::COMPLETED, None),
            ),
            (
                &sample,
                4,
                RtRefusal::Gap,
                ended(CommandBufferStatus::ERROR, Some(1)),
            ),
        ] {
            let Some(icb) = device.new_indirect_command_buffer(&desc, 3, 0) else {
                println!("rt makes no indirect command buffer on this device");
                return;
            };
            let out = zeroed(3 * 256);
            let learnt = Arc::new(Mutex::new(Vec::new()));
            let learns = |made: &RtObj<RtCommandBuffer>, which: &'static str| {
                let learnt = Arc::clone(&learnt);
                made.add_completed_handler(Box::new(move |info| {
                    let error = info.error.map(|error| error.code);
                    learnt.lock().push((which, (info.status, error)));
                }));
            };

            let made = queue.command_buffer().expect("a command buffer");
            learns(&made, "first");
            let encoder = made.compute_encoder().expect("a compute encoder");
            let used = [
                Some(ResourceRef::Buffer(&out)),
                Some(ResourceRef::Buffer(&input)),
            ];
            let uses = ComputeCmd::UseResources {
                resources: &used,
                usage: 3,
            };
            encoder.encode(uses).go_on();
            for at in 0..3 {
                let execution = ComputeCmd::ExecuteCommandsInBuffer {
                    indirect_command_buffer: &icb,
                    execution_range: NsRange::new(at, 1),
                };
                assert_eq!(encoder.encode(execution), Encoded::RECORDED);
            }
            assert_eq!(encoder.encode(ComputeCmd::EndEncoding), Encoded::RECORDED);
            for (at, state, threads) in [(0, &add, 4), (1, second, threads), (2, &add, 4)] {
                let command = icb.compute_command(at).expect("a command");
                command.encode(Icb::SetComputePipelineState {
                    pipeline_state: Some(state),
                });
                for (buffer, offset, index) in [(&out, 256 * at, 0), (&input, 0, 1)] {
                    command.encode(Icb::SetKernelBuffer {
                        buffer: Some(buffer),
                        offset,
                        index,
                    });
                }
                command.encode(Icb::ConcurrentDispatchThreadgroups {
                    threadgroups_per_grid: MtlSize::new(1, 1, 1),
                    threads_per_threadgroup: MtlSize::new(threads, 1, 1),
                });
            }
            let code = refusal.code();
            let before = counted(code);
            assert_eq!(made.commit(), Ok(()));
            let next = queue.command_buffer().expect("a command buffer");
            learns(&next, "next");
            assert_eq!(next.commit(), Ok(()));
            next.wait_until_completed();
            let of_next = ended(CommandBufferStatus::COMPLETED, None);
            assert_eq!(
                *learnt.lock(),
                [("first", ends), ("next", of_next)],
                "{code}"
            );
            assert_eq!(made.status(), ends.0, "{code}");
            let all = words(&out, 3 * 64);
            let first = |n: usize| [all[64 * n], all[64 * n + 3]];
            let ran = [first(0), first(1), first(2)];
            assert_eq!(ran, [[1, 1], [0, 0], [1, 1]], "{code}");
            assert_eq!(counted(code), before + 1);
        }
    }

    /// A save reads what the CPU gave a buffer's dispatches that their bytes don't hold, and a load
    /// gives it to a new buffer's, whose save reads the same: the pipeline state, by the id the
    /// guest holds it under, the buffers' strides, the threadgroup memory lengths, the imageblock's
    /// size, the barrier and the dispatch, by threads where they leave a threadgroup partly filled.
    /// A command given a state and no dispatch keeps the state, and one given nothing isn't kept. A
    /// state the guest let go of refuses the save, and one that wasn't made again the load. Where
    /// rt makes no indirect command buffer on the device, the test prints so and stops.
    #[test]
    fn a_save_keeps_what_indirect_dispatches_were_given_on_vulkan() {
        use crate::core::platform::icb::{
            IcbComputeCmd as Icb, IndirectCommandBuffer as _, IndirectComputeCommand as _,
            KeptCommands, KeptCompute, KeptDispatch, LiveStates,
        };
        use crate::core::platform::values::IcbDesc;
        use crate::rt_platform::icb::NO_STATES;

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let desc = IcbDesc {
            command_types: 1 << 5 | 1 << 6,
            max_kernel_buffer_bind_count: 2,
            max_kernel_threadgroup_memory_bind_count: 2,
            support_dynamic_attribute_stride: true,
            ..IcbDesc::default()
        };
        let make = || device.new_indirect_command_buffer(&desc, 6, 0);
        let Some(icb) = make() else {
            println!("rt makes no indirect command buffer on this device");
            return;
        };
        let library = device.new_library(ADD);
        let library = library.expect("a metallib").expect("a library");
        let kernel = library.new_function("add_one").expect("the kernel");
        let mut of = FullComputePipelineDesc::new(&kernel);
        of.fields.support_indirect_command_buffers = true;
        let state = device.new_compute_pipeline_state_full(&of);
        let state = state.expect("a compute state").expect("a compute state");
        crate::rt_platform::fault::name_compute_pipeline(&state, 7);
        let buffer = device.new_buffer_of_length(64, 0).expect("a buffer");

        let before = [RtRefusal::Refused, RtRefusal::Gap].map(|of| counted(of.code()));
        let groups = |n, size| Icb::ConcurrentDispatchThreadgroups {
            threadgroups_per_grid: MtlSize::new(n, 1, 1),
            threads_per_threadgroup: MtlSize::new(size, 1, 1),
        };
        let threads = |n, size| Icb::ConcurrentDispatchThreads {
            threads_per_grid: MtlSize::new(n, 2, 1),
            threads_per_threadgroup: MtlSize::new(size, 1, 1),
        };
        let states = || Icb::SetComputePipelineState {
            pipeline_state: Some(&state),
        };
        let given: Vec<(u64, Vec<Icb<'_, RtPlatform>>)> = vec![
            (0, vec![states(), groups(3, 2)]),
            (1, vec![states(), groups(3, 2)]),
            (
                2,
                vec![
                    states(),
                    Icb::SetKernelBufferAttributeStride {
                        buffer: Some(&buffer),
                        offset: 0,
                        stride: 12,
                        index: 1,
                    },
                    Icb::SetThreadgroupMemoryLength {
                        length: 48,
                        index: 1,
                    },
                    Icb::SetImageblockWidth {
                        width: 16,
                        height: 8,
                    },
                    Icb::SetBarrier,
                    threads(5, 4),
                ],
            ),
            (4, vec![states()]),
            (5, vec![states(), threads(8, 4)]),
        ];
        for (index, cmds) in given {
            let command = icb.compute_command(index).expect("a command");
            cmds.into_iter().for_each(|cmd| command.encode(cmd));
        }
        let run = |first, count, compute| KeptCommands {
            first,
            count,
            pipeline: 7,
            draw: None,
            strides: Vec::new(),
            barrier: false,
            compute,
        };
        let dispatched = |threads, grid, size| KeptCompute {
            dispatch: Some(KeptDispatch {
                threads,
                grid,
                threadgroup: [size, 1, 1],
            }),
            threadgroup_memory: Vec::new(),
            imageblock: [1; 2],
        };
        let kept = vec![
            run(0, 2, Some(dispatched(false, [3, 1, 1], 2))),
            KeptCommands {
                strides: vec![0, 12],
                barrier: true,
                ..run(
                    2,
                    1,
                    Some(KeptCompute {
                        threadgroup_memory: vec![0, 48],
                        imageblock: [16, 8],
                        ..dispatched(true, [5, 2, 1], 4)
                    }),
                )
            },
            run(4, 1, None),
            run(5, 1, Some(dispatched(false, [2, 2, 1], 4))),
        ];
        let live = LiveStates {
            compute: &|id| (id == 7).then(|| state.clone_ref()),
            ..NO_STATES
        };
        assert_eq!(device.kept_commands(&icb, &live), Ok(kept.clone()));
        let again = make().expect("another such buffer");
        assert_eq!(device.kept_commands(&again, &live), Ok(Vec::new()));
        assert_eq!(device.keep_commands_again(&again, &kept, &live), Ok(()));
        assert_eq!(device.kept_commands(&again, &live), Ok(kept.clone()));
        let refused = device.kept_commands(&icb, &NO_STATES);
        assert!(refused.is_err_and(|why| why.contains("let go of")));
        let refused = device.keep_commands_again(&again, &kept, &NO_STATES);
        assert!(refused.is_err_and(|why| why.contains("missing")));
        let after = [RtRefusal::Refused, RtRefusal::Gap].map(|of| counted(of.code()));
        assert_eq!(after, before, "rt refused nothing");
    }

    /// A pipeline state of OpenCL mode binds a kernel's buffers three past their own indices, past
    /// the 31 of Metal's own table too: a kernel whose last buffer is at index 30, one whose last is
    /// at 31, and one that declares more that it never uses each read all their buffers.
    #[test]
    fn opencl_kernels_bind_buffers_past_metals_table() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let library = device.new_library(WIDE);
        let library = library.expect("a metallib").expect("a library");
        let state = |name: &str, open_cl_mode: bool| {
            let kernel = library.new_function(name).expect("a kernel of the table");
            let mut desc = FullComputePipelineDesc::new(&kernel);
            desc.fields.open_cl_mode = open_cl_mode;
            device.new_compute_pipeline_state_full(&desc)
        };

        assert!(state("sums_29", false).expect("a state").is_some());

        let holding = |values: [u32; 4]| {
            let made = device.new_buffer_of_length(16, 0).expect("a buffer");
            // SAFETY: the Shared buffer's contents are mapped, four words long.
            unsafe { made.contents().as_ptr::<[u32; 4]>().write_unaligned(values) };
            made
        };
        // The hidden buffer, which these kernels never read, and the inputs, each with a bit of its
        // own.
        let hidden = holding([0; 4]);
        let inputs: Vec<_> = (1..31_u32).map(|n| holding([1 << n, n, 1, 0])).collect();
        for (name, buffers, last) in [
            ("sums_28", 28, 27),
            ("sums_29", 29, 28),
            ("sums_28_of_31", 31, 27),
        ] {
            // The sums of the inputs 1 to `last`.
            let sums: [u32; 4] = [(2 << last) - 2, last * (last + 1) / 2, last, 0];
            let made = state(name, true).expect("a state").expect("a state");
            let out = holding([0; 4]);
            let own = [Some(&out)].into_iter().chain(inputs.iter().map(Some));
            let bound: Vec<_> = [Some(&hidden); 3]
                .into_iter()
                .chain(own.take(buffers))
                .collect();
            let offsets = vec![0; bound.len()];
            let binds =
                (bound.chunks(1).zip(0_u64..)).map(|(buffers, index)| ComputeCmd::SetBuffers {
                    buffers,
                    offsets: &offsets[..1],
                    range: NsRange::new(index, 1),
                });
            // One bind a buffer, the last first, then all in one.
            let mut cmds: Vec<_> = binds.collect();
            cmds.reverse();
            cmds.push(ComputeCmd::SetComputePipelineState { state: Some(&made) });
            cmds.push(threads(4));
            assert_eq!(run(&queue, None, cmds), CommandBufferStatus::COMPLETED);
            assert_eq!(words(&out, 4), sums, "{name}, one bind a buffer");

            // SAFETY: as above, and no command buffer runs.
            unsafe { out.contents().as_ptr::<[u32; 4]>().write_unaligned([0; 4]) };
            let cmds = vec![
                ComputeCmd::SetComputePipelineState { state: Some(&made) },
                ComputeCmd::SetBuffers {
                    buffers: &bound,
                    offsets: &offsets,
                    range: NsRange::new(0, bound.len().to_u64()),
                },
                threads(4),
            ];
            assert_eq!(run(&queue, None, cmds), CommandBufferStatus::COMPLETED);
            assert_eq!(words(&out, 4), sums, "{name}, one bind of all");
        }
    }

    /// Compute encoders run rt's dispatches in their order, serial ones with the barriers their
    /// hazards need and concurrent ones at their barriers, over buffers, threadgroup memory,
    /// textures and sampler states; their command buffers keep the pipeline states they set
    /// until they complete. What rt has no form of is counted as its piece, what rt refuses as
    /// its gap by its kind, what Metal's validation stops as Metal's refusal, each such command
    /// answering that it was refused and every other that it was recorded, and the command
    /// buffer still completes.
    #[test]
    fn compute_encoders_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let done = CommandBufferStatus::COMPLETED;
        let metal = RtRefusal::Refused.code();
        let buffer = |length: u64| {
            let made = device.new_buffer_of_length(length, 0);
            made.expect("a buffer")
        };
        let holding = |values: &[u32]| {
            let made = buffer(4 * values.len().to_u64());
            // SAFETY: the Shared buffer's contents are mapped, `values` long.
            unsafe {
                let at = made.contents().as_ptr::<u32>();
                at.copy_from_nonoverlapping(values.as_ptr(), values.len());
            }
            made
        };
        let state = |bytes: &[u8], name: &str| -> RtObj<RtComputePipeline> {
            let library = device.new_library(bytes);
            let library = library.expect("a metallib").expect("a library");
            let function = library.new_function(name);
            let function = function.expect("a function of the table");
            let made = device.new_compute_pipeline_state_for_function(Some(&function));
            made.expect("a compute state").expect("a compute state")
        };
        let add = state(ADD, "add_one");

        // Serial: the second dispatch reads what the first wrote; a heap's use declares nothing.
        let heap = device.new_heap(&HeapDesc {
            size: 0x10000,
            heap_type: 0,
            options: vec![OptionSet::ResourceOptions(0)],
            pinned_gpu_address: None,
            pin_block: None,
        });
        let heap = heap.heap.expect("a heap");
        let (input, once, twice) = (holding(&[7, 8, 9, 10]), buffer(16), buffer(16));
        let status = run(
            &queue,
            None,
            vec![
                ComputeCmd::UseHeaps {
                    heaps: &[Some(&heap), None],
                },
                ComputeCmd::SetComputePipelineState { state: Some(&add) },
                bind(&[Some(&once), Some(&input)]),
                threads(4),
                bind(&[Some(&twice), Some(&once)]),
                ComputeCmd::DispatchThreadgroups {
                    threadgroups_per_grid: MtlSize::new(2, 1, 1),
                    threads_per_threadgroup: MtlSize::new(2, 1, 1),
                },
            ],
        );
        assert_eq!(status, done);
        assert_eq!(words(&once, 4), [8, 9, 10, 11]);
        assert_eq!(words(&twice, 4), [9, 10, 11, 12]);

        // Concurrent, ordered at its barrier.
        let concurrent = ComputePassDesc {
            dispatch_type: Some(1),
        };
        let (first, second) = (buffer(16), buffer(16));
        let status = run(
            &queue,
            Some(&concurrent),
            vec![
                ComputeCmd::SetComputePipelineState { state: Some(&add) },
                bind(&[Some(&first), Some(&input)]),
                threads(4),
                ComputeCmd::MemoryBarrierWithScope { scope: 1 },
                bind(&[Some(&second), Some(&first)]),
                threads(4),
            ],
        );
        assert_eq!(status, done);
        assert_eq!(words(&second, 4), [9, 10, 11, 12]);

        // Threadgroup memory of the encoder's length.
        let reversed = buffer(16);
        let status = run(
            &queue,
            None,
            vec![
                ComputeCmd::SetComputePipelineState {
                    state: Some(&state(TGMEM, "tg_reverse")),
                },
                ComputeCmd::SetThreadgroupMemoryLength {
                    length: 16,
                    index: 0,
                },
                bind(&[Some(&reversed)]),
                threads(4),
            ],
        );
        assert_eq!(status, done);
        assert_eq!(words(&reversed, 4), [9, 6, 3, 0]);

        // A texture written, then sampled left of its edge through a clamping sampler state.
        let made = device.new_texture(&platform.texture_descriptor(&TextureDesc {
            width: 4,
            usage: 3,
            ..TextureDesc::default()
        }));
        let texture = made.expect("a texture");
        let sampler = device.new_sampler_state(&SamplerDesc::default());
        let sampler = sampler.expect("a sampler state");
        let sampled = buffer(16);
        let status = run(
            &queue,
            None,
            vec![
                ComputeCmd::SetComputePipelineState {
                    state: Some(&state(TEXWRITE, "tex_write")),
                },
                ComputeCmd::SetTexture {
                    texture: Some(&texture),
                    index: 0,
                },
                threads(4),
                ComputeCmd::SetComputePipelineState {
                    state: Some(&state(SAMPLE, "sample_k")),
                },
                ComputeCmd::SetTextures {
                    textures: &[Some(&texture)],
                    range: NsRange::new(0, 1),
                },
                ComputeCmd::SetSamplerStates {
                    samplers: &[Some(&sampler)],
                    range: NsRange::new(0, 1),
                },
                bind(&[Some(&sampled)]),
                threads(4),
            ],
        );
        assert_eq!(status, done);
        let mut texels = [0; 16];
        texture.read_pixels(&mut texels, 16);
        assert_eq!(
            texels,
            [
                0, 0, 128, 255, 1, 0, 128, 255, 2, 0, 128, 255, 3, 0, 128, 255
            ]
        );
        assert_eq!(words(&sampled, 4), [0xff80_0000; 4]);

        // A command buffer keeps the state it set, and its sampler index, until it completes.
        let held = device.numbering().held();
        let numbered = state(NUMBERED, "numbered_sample");
        assert_eq!(device.numbering().held(), held + 1);
        let made = queue.command_buffer();
        let made = made.expect("a command buffer");
        let encoder = made.compute_encoder();
        let encoder = encoder.expect("a compute encoder");
        let set = ComputeCmd::SetComputePipelineState {
            state: Some(&numbered),
        };
        assert_eq!(encoder.encode(set), Encoded::RECORDED);
        assert_eq!(encoder.encode(ComputeCmd::EndEncoding), Encoded::RECORDED);
        drop(numbered);
        assert_eq!(device.numbering().held(), held + 1);
        assert_eq!(made.commit(), Ok(()));
        made.wait_until_completed();
        for _ in 0..1000 {
            if device.numbering().held() == held {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(device.numbering().held(), held);

        // What rt has not built, what Metal's validation stops, and what records nothing.
        let before = counted(metal);
        let ours = (RtRefusal::Ours.code(), counted(RtRefusal::Ours.code()));
        let gap = (RtRefusal::Gap.code(), counted(RtRefusal::Gap.code()));
        let made = queue.command_buffer();
        let made = made.expect("a command buffer");
        let encoder = made.compute_encoder();
        let encoder = encoder.expect("a compute encoder");
        let cmds = [
            ComputeCmd::SetStageInRegionIndirect {
                indirect_buffer: &input,
                indirect_buffer_offset: 0,
            },
            threads(4),
            ComputeCmd::SetComputePipelineState { state: Some(&add) },
            ComputeCmd::DispatchThreadgroupsIndirect {
                indirect_buffer: None,
                indirect_buffer_offset: 0,
                threads_per_threadgroup: MtlSize::new(1, 1, 1),
            },
            ComputeCmd::SetComputePipelineState { state: None },
            threads(4),
            ComputeCmd::SetBuffers {
                buffers: &[Some(&input)],
                offsets: &[0, 0],
                range: NsRange::new(0, 1),
            },
            ComputeCmd::UseResources {
                resources: &[Some(ResourceRef::Buffer(&input))],
                usage: 8,
            },
            ComputeCmd::SetTexture {
                texture: None,
                index: u64::MAX,
            },
            ComputeCmd::SetBufferOffset {
                offset: 0,
                index: 5,
            },
            ComputeCmd::UseResources {
                resources: &[None, Some(ResourceRef::Buffer(&input))],
                usage: 1,
            },
            ComputeCmd::SetImageblockWidth {
                width: 16,
                height: 16,
            },
            ComputeCmd::SetVisibleFunctionTable {
                function_table: None,
                buffer_index: 0,
            },
            ComputeCmd::SetStageInRegion {
                region: MtlRegion {
                    origin: MtlOrigin::default(),
                    size: MtlSize::new(4, 1, 1),
                },
            },
        ];
        let answers: Vec<Encoded> = (cmds.into_iter()).map(|cmd| encoder.encode(cmd)).collect();
        // Each command answers whether rt recorded it: refused where it stopped, each stop
        // counted below (the indirect stage-in region past its buffer's end, six of Metal's
        // refusals and rt's own), recorded otherwise.
        let refused = answers.iter().filter(|a| !a.recorded()).count();
        assert_eq!(refused, 1 + 6 + 1, "{answers:?}");
        assert_eq!(
            (answers[0], answers[2], answers[answers.len() - 1]),
            (Encoded::REFUSED, Encoded::RECORDED, Encoded::RECORDED),
            "the indirect stage-in region, a pipeline state, the stage-in region"
        );
        // None leaves out work Metal runs: not Metal's refusals, nor the offset set on an empty
        // slot.
        assert_eq!(answers.iter().filter(|a| a.dropped()).count(), 0);
        assert_eq!(encoder.encode(ComputeCmd::EndEncoding), Encoded::RECORDED);
        let after = ComputeCmd::SetBufferOffset {
            offset: 0,
            index: 0,
        };
        assert_eq!(encoder.encode(after), Encoded::REFUSED);
        assert_eq!(made.commit(), Ok(()));
        made.wait_until_completed();
        assert_eq!(made.status(), done);
        assert_eq!(counted(gap.0), gap.1);
        // A dispatch with none set, a nil indirect buffer, a dispatch with nil set, lengths
        // apart, usage 8, an index past 32 bits, and a command after `endEncoding`; and rt's
        // refusals on rules of its own of a stage-in region past its buffer's end
        // (`Refusal::IndirectArgumentsPastEnd`) and of an empty slot's offset
        // (`Refusal::NoBufferAtIndex`).
        assert_eq!(counted(metal), before + 7);
        assert_eq!(counted(ours.0), ours.1 + 2);

        // A nil resource of a concurrent encoder, and a dispatch type Metal names none of.
        let before = counted(metal);
        let nil = ComputeCmd::UseResources {
            resources: &[None],
            usage: 1,
        };
        assert_eq!(run(&queue, Some(&concurrent), vec![nil]), done);
        let made = queue.command_buffer();
        let made = made.expect("a command buffer");
        let unknown = ComputePassDesc {
            dispatch_type: Some(7),
        };
        assert!(made.compute_encoder_for_pass(&unknown).is_none());
        assert_eq!(counted(metal), before + 2);
        drop(made);
    }

    /// Each dispatch rt encodes moves its form's count on the counts line by one, as
    /// `fold_metrics` folds them: a direct `dispatchThreads` ([`DISPATCHES_DIRECT_CODE`]) and an
    /// indirect `dispatchThreadgroups` ([`DISPATCHES_INDIRECT_CODE`]), each running its grid; a
    /// dispatch with no pipeline state set, Metal's refusal, moves neither.
    #[test]
    fn each_dispatch_rt_encodes_counts_by_its_form_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let done = CommandBufferStatus::COMPLETED;
        let holding = |values: &[u32]| {
            let length = 4 * values.len().to_u64();
            let made = device.new_buffer_of_length(length, 0);
            let made = made.expect("a buffer");
            // SAFETY: the Shared buffer's contents are mapped, `values` long.
            unsafe {
                let at = made.contents().as_ptr::<u32>();
                at.copy_from_nonoverlapping(values.as_ptr(), values.len());
            }
            made
        };
        let library = device.new_library(ADD);
        let library = library.expect("a metallib").expect("a library");
        let kernel = library.new_function("add_one");
        let kernel = kernel.expect("the kernel");
        let made = device.new_compute_pipeline_state_for_function(Some(&kernel));
        let add = made.expect("a compute state").expect("a compute state");
        let counts = || {
            crate::rt_platform::device::fold_metrics();
            [
                counted(DISPATCHES_DIRECT_CODE),
                counted(DISPATCHES_INDIRECT_CODE),
            ]
        };
        let (input, groups) = (holding(&[7, 8, 9, 10]), holding(&[2, 1, 1]));
        let (direct, indirect) = (holding(&[0; 4]), holding(&[0; 4]));
        let [direct_before, indirect_before] = counts();

        let status = run(
            &queue,
            None,
            vec![
                threads(4),
                ComputeCmd::SetComputePipelineState { state: Some(&add) },
                bind(&[Some(&direct), Some(&input)]),
                threads(4),
            ],
        );
        assert_eq!(status, done);
        assert_eq!(words(&direct, 4), [8, 9, 10, 11]);
        assert_eq!(counts(), [direct_before + 1, indirect_before]);

        let status = run(
            &queue,
            None,
            vec![
                ComputeCmd::SetComputePipelineState { state: Some(&add) },
                bind(&[Some(&indirect), Some(&input)]),
                ComputeCmd::DispatchThreadgroupsIndirect {
                    indirect_buffer: Some(&groups),
                    indirect_buffer_offset: 0,
                    threads_per_threadgroup: MtlSize::new(2, 1, 1),
                },
            ],
        );
        assert_eq!(status, done);
        assert_eq!(words(&indirect, 4), [8, 9, 10, 11]);
        assert_eq!(counts(), [direct_before + 1, indirect_before + 1]);
    }

    /// A kernel's explicit imageblock runs at the size `setImageblockWidth:height:` set last on
    /// its encoder, direct or indirect, and at 1 by 1 before the encoder sets one, as Metal's
    /// does: `mutdec_imageblock` writes the extent its imageblock answers. A size rt refuses (not
    /// a power of two, or more than 1024 cells), which Metal's validation layer stops, is counted
    /// as Metal's refusal, and so is a size past 32 bits; the dispatches after them run at the
    /// size set before, and the command buffer completes.
    #[test]
    fn a_kernel_s_imageblock_runs_at_its_encoder_s_size_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let done = CommandBufferStatus::COMPLETED;
        let metal = RtRefusal::Refused.code();
        let holding = |values: &[u32]| {
            let length = 4 * values.len().to_u64();
            let made = device.new_buffer_of_length(length, 0);
            let made = made.expect("a buffer");
            // SAFETY: the Shared buffer's contents are mapped, `values` long.
            unsafe {
                let at = made.contents().as_ptr::<u32>();
                at.copy_from_nonoverlapping(values.as_ptr(), values.len());
            }
            made
        };
        let library = device.new_library(IMAGEBLOCK);
        let library = library.expect("a metallib").expect("a library");
        let kernel = library.new_function("mutdec_imageblock");
        let kernel = kernel.expect("the kernel");
        let made = device.new_compute_pipeline_state_for_function(Some(&kernel));
        let state = made.expect("a compute state").expect("a compute state");
        // Each dispatch's extent, in a buffer of its own that no dispatch wrote before.
        let guard = 0xdead_beef;
        let extents: Vec<_> = (0..4).map(|_| holding(&[guard; 2])).collect();
        let groups = holding(&[1, 1, 1]);
        let size = |width, height| ComputeCmd::SetImageblockWidth { width, height };
        // One threadgroup of `width` by `height` threads, each a cell of the imageblock.
        let one_group = |width, height| ComputeCmd::DispatchThreadgroups {
            threadgroups_per_grid: MtlSize::new(1, 1, 1),
            threads_per_threadgroup: MtlSize::new(width, height, 1),
        };
        let before = counted(metal);
        let status = run(
            &queue,
            None,
            vec![
                ComputeCmd::SetComputePipelineState {
                    state: Some(&state),
                },
                bind(&[Some(&extents[0])]),
                one_group(1, 1),
                size(4, 2),
                bind(&[Some(&extents[1])]),
                one_group(4, 2),
                size(24, 1),
                size(64, 32),
                size(1 << 32, 1),
                bind(&[Some(&extents[2])]),
                one_group(4, 2),
                // 1024 cells, Metal's most, which rt takes.
                size(1024, 1),
                size(4, 4),
                bind(&[Some(&extents[3])]),
                ComputeCmd::DispatchThreadgroupsIndirect {
                    indirect_buffer: Some(&groups),
                    indirect_buffer_offset: 0,
                    threads_per_threadgroup: MtlSize::new(4, 4, 1),
                },
            ],
        );
        assert_eq!(status, done);
        assert_eq!(words(&extents[0], 2), [1, 1]);
        assert_eq!(words(&extents[1], 2), [4, 2]);
        assert_eq!(words(&extents[2], 2), [4, 2]);
        assert_eq!(words(&extents[3], 2), [4, 4]);
        assert_eq!(counted(metal), before + 3);

        // A new encoder runs at 1 by 1 again.
        let fresh = holding(&[guard; 2]);
        let status = run(
            &queue,
            None,
            vec![
                ComputeCmd::SetComputePipelineState {
                    state: Some(&state),
                },
                bind(&[Some(&fresh)]),
                one_group(1, 1),
            ],
        );
        assert_eq!(status, done);
        assert_eq!(words(&fresh, 2), [1, 1]);
    }

    /// A kernel's `[[stage_in]]` attribute of a fixed layout stride that steps by the thread's
    /// position in X is fetched by the encoder's stage-in region (`setStageInRegion:`): thread `x`
    /// reads element `origin + x / rate` (`stage_in_k` writes it plus `0x100`), at a step rate of
    /// 1 and of 2, and through an indexed step element `origin + index[x / rate]`, at a step rate
    /// of 3, every thread inside the region. A stage-in region read from a buffer is rt's gap,
    /// counted by its kind, and the dispatch after it fetches by the region set before it. A
    /// layout of `MTLBufferLayoutStrideDynamic` is fetched at the stride its buffer's bind gives
    /// (`setBuffers:offsets:attributeStrides:withRange:`, `setBufferOffset:attributeStride:atIndex:`).
    #[test]
    fn a_kernel_s_stage_in_is_fetched_by_the_stage_in_region_on_vulkan() {
        use crate::core::platform::values::{
            AttributeDesc, BufferLayoutDesc, ComputeFields, FullComputePipelineDesc, StageInputDesc,
        };
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let done = CommandBufferStatus::COMPLETED;
        let holding = |values: &[u32]| {
            let length = 4 * values.len().to_u64();
            let made = device.new_buffer_of_length(length, 0);
            let made = made.expect("a buffer");
            // SAFETY: the Shared buffer's contents are mapped, `values` long.
            unsafe {
                let at = made.contents().as_ptr::<u32>();
                at.copy_from_nonoverlapping(values.as_ptr(), values.len());
            }
            made
        };
        let library = device.new_library(STAGEIN);
        let library = library.expect("a metallib").expect("a library");
        let kernel = library.new_function("stage_in_k");
        let kernel = kernel.expect("the kernel");
        // Attribute 0, a `UInt` at offset 0 of buffer 1, whose one layout is `layout`.
        let stage_input = |layout: BufferLayoutDesc| StageInputDesc {
            layouts: vec![layout],
            attributes: vec![AttributeDesc {
                attribute_index: 0,
                format: 36,
                offset: 0,
                buffer_index: 1,
            }],
            index_type: 1,
            index_buffer_index: 2,
        };
        // A layout of buffer 1 of `stride` bytes, stepped by `step` (`MTLStepFunction`) at `rate`.
        let layout = |stride: u64, step: u64, rate: u64| BufferLayoutDesc {
            buffer_index: 1,
            stride,
            step_function: step,
            step_rate: rate,
        };
        let make = |layout: BufferLayoutDesc| {
            let desc = FullComputePipelineDesc {
                fields: ComputeFields {
                    stage_input: Some(stage_input(layout)),
                    ..ComputeFields::default()
                },
                ..FullComputePipelineDesc::new(&kernel)
            };
            device.new_compute_pipeline_state_full(&desc)
        };
        let made = |layout: BufferLayoutDesc| {
            let made = make(layout).map_err(|error| error.description);
            let made = made.expect("rt makes a stage input of a fixed stride");
            made.expect("a compute state")
        };
        // Element `e` of buffer 1 holds `0x10 + e`, and of buffer 2, the index buffer of an
        // indexed step (`index_buffer_index` 2, `UInt32`), `20 + 2e`.
        let elements: Vec<u32> = (0..32).map(|e| 0x10 + e).collect();
        let input = holding(&elements);
        let indices: Vec<u32> = (0..8).map(|e| 20 + 2 * e).collect();
        let index = holding(&indices);
        let region = |x: u64, width: u64| MtlRegion {
            origin: MtlOrigin { x, y: 0, z: 0 },
            size: MtlSize::new(width, 1, 1),
        };
        // `MTLStepFunctionThreadPositionInGridX` and `MTLStepFunctionThreadPositionInGridXIndexed`.
        let (by_x, by_x_indexed) = (5, 7);

        // Each thread's element is the region's origin plus its position over the step rate, and
        // through an indexed step the region's origin plus the index at its position over the step
        // rate, as an M3 Max answers (measured: metal2vulkan's recording of its case
        // `stage-in-region-clamps`, rows `x_o2_r4_g8`, `x_rate2_o1_r2_g8` and
        // `xi_rate3_o2_r4_g12`, whose buffers these are). Every thread here is inside the region:
        // Metal leaves a thread past it undefined. By row: the step function and rate, the
        // region's origin and size, and what each thread writes.
        let rows: [(u64, u64, u64, u64, &[u32]); 3] = [
            (by_x, 1, 2, 4, &[0x112, 0x113, 0x114, 0x115]),
            (
                by_x,
                2,
                1,
                8,
                &[0x111, 0x111, 0x112, 0x112, 0x113, 0x113, 0x114, 0x114],
            ),
            (
                by_x_indexed,
                3,
                2,
                4,
                &[
                    0x126, 0x126, 0x126, 0x128, 0x128, 0x128, 0x12a, 0x12a, 0x12a, 0x12c, 0x12c,
                    0x12c,
                ],
            ),
        ];
        for (step, rate, origin, width, expected) in rows {
            let state = made(layout(4, step, rate));
            let out = holding(&vec![0; expected.len()]);
            let status = run(
                &queue,
                None,
                vec![
                    ComputeCmd::SetComputePipelineState {
                        state: Some(&state),
                    },
                    bind(&[Some(&out), Some(&input), Some(&index)]),
                    ComputeCmd::SetStageInRegion {
                        region: region(origin, width),
                    },
                    threads(expected.len().to_u64()),
                ],
            );
            assert_eq!(status, done, "step {step}, rate {rate}");
            let written = words(&out, expected.len());
            assert_eq!(written, expected, "step {step}, rate {rate}");
        }

        // A region read from a buffer (origin 0, size 4) takes the place of the one set before it
        // (origin 2), and one past the buffer's end is refused and takes no place.
        let state = made(layout(4, by_x, 1));
        let (out, indirect) = (holding(&[0; 4]), holding(&[0, 0, 0, 4, 1, 1]));
        let (gap, refused) = (RtRefusal::Gap.code(), RtRefusal::Ours.code());
        let before = (counted(gap), counted(refused));
        let status = run(
            &queue,
            None,
            vec![
                ComputeCmd::SetComputePipelineState {
                    state: Some(&state),
                },
                bind(&[Some(&out), Some(&input)]),
                ComputeCmd::SetStageInRegion {
                    region: region(2, 4),
                },
                ComputeCmd::SetStageInRegionIndirect {
                    indirect_buffer: &indirect,
                    indirect_buffer_offset: 0,
                },
                ComputeCmd::SetStageInRegionIndirect {
                    indirect_buffer: &indirect,
                    indirect_buffer_offset: 4,
                },
                threads(4),
            ],
        );
        assert_eq!(status, done);
        assert_eq!((counted(gap), counted(refused)), (before.0, before.1 + 1));
        assert_eq!(words(&out, 4), [0x110, 0x111, 0x112, 0x113]);

        // A layout of `MTLBufferLayoutStrideDynamic` stepped by X, its stride the bind's: thread
        // `x` reads the word at byte `offset + stride * (origin + x)` of buffer 1, as Metal's docs
        // for the dynamic stride give. Bound at stride 8 from offset 0, then moved to offset 4 at
        // stride 12, each after a plain bind and over a region of origin 1.
        let state = made(layout(u64::MAX, by_x, 1));
        let out = holding(&[0; 4]);
        let bound = [Some(&out), Some(&input)];
        let fetched = |stride_bind: ComputeCmd<'_, RtPlatform>| {
            let cmds = vec![
                ComputeCmd::SetComputePipelineState {
                    state: Some(&state),
                },
                bind(&bound),
                stride_bind,
                ComputeCmd::SetStageInRegion {
                    region: region(1, 4),
                },
                threads(4),
            ];
            assert_eq!(run(&queue, None, cmds), done);
            words(&out, 4)
        };
        let with_strides = ComputeCmd::SetBuffersAttributeStrides {
            buffers: &bound,
            offsets: &[0, 0],
            strides: &[0, 8],
            range: NsRange::new(0, 2),
        };
        assert_eq!(fetched(with_strides), [0x112, 0x114, 0x116, 0x118]);
        let moved = ComputeCmd::SetBufferOffsetAttributeStride {
            offset: 4,
            stride: 12,
            index: 1,
        };
        assert_eq!(fetched(moved), [0x114, 0x117, 0x11a, 0x11d]);
    }

    /// A declaration of no usage (`useResources:count:usage:` of 0) declares nothing and is no
    /// refusal, in a serial and in a concurrent encoder (the module's docs, "No usage"), where a
    /// usage with a bit past sample is Metal's refusal, counted; the dispatch after either runs.
    #[test]
    fn a_declaration_of_no_usage_is_no_refusal_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let done = CommandBufferStatus::COMPLETED;
        let metal = RtRefusal::Refused.code();
        let buffer = || {
            let made = device.new_buffer_of_length(16, 0);
            made.expect("a buffer")
        };
        let library = device.new_library(ADD);
        let library = library.expect("a metallib").expect("a library");
        let function = library.new_function("add_one");
        let function = function.expect("a function of the table");
        let add = device.new_compute_pipeline_state_for_function(Some(&function));
        let add = add.expect("a compute state").expect("a compute state");
        let concurrent = ComputePassDesc {
            dispatch_type: Some(1),
        };
        for (pass, kind) in [(None, "serial"), (Some(&concurrent), "concurrent")] {
            for (usage, refused) in [(0, 0), (8, 1)] {
                let (output, input) = (buffer(), buffer());
                // SAFETY: the Shared buffer's contents are mapped, 4 words long.
                unsafe {
                    let at = input.contents().as_ptr::<u32>();
                    at.copy_from_nonoverlapping([1, 2, 3, 4].as_ptr(), 4);
                }
                let declared = [
                    Some(ResourceRef::Buffer(&input)),
                    Some(ResourceRef::Buffer(&output)),
                ];
                let before = counted(metal);
                let status = run(
                    &queue,
                    pass,
                    vec![
                        ComputeCmd::UseResources {
                            resources: &declared,
                            usage,
                        },
                        ComputeCmd::SetComputePipelineState { state: Some(&add) },
                        bind(&[Some(&output), Some(&input)]),
                        threads(4),
                    ],
                );
                assert_eq!(status, done, "{kind} {usage}");
                assert_eq!(counted(metal), before + refused, "{kind} {usage}");
                assert_eq!(words(&output, 4), [2, 3, 4, 5], "{kind} {usage}");
            }
        }
    }

    /// A placement heap's buffers order a serial encoder's dispatches where their bytes meet: one
    /// that reads a buffer over bytes an earlier one wrote through another buffer waits for it
    /// behind a barrier, and one that reads other bytes of the heap takes none, as two buffers of
    /// no heap take none.
    #[test]
    fn a_heap_s_buffers_wait_where_their_bytes_meet_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let buffer = || {
            let made = device.new_buffer_of_length(16, 0);
            made.expect("a buffer")
        };
        let library = device.new_library(ADD);
        let library = library.expect("a metallib").expect("a library");
        let function = library.new_function("add_one");
        let function = function.expect("a function of the table");
        let add = device.new_compute_pipeline_state_for_function(Some(&function));
        let add = add.expect("a compute state").expect("a compute state");
        // Tracked, so that Metal itself orders the heap's buffers.
        let heap = device.new_heap(&HeapDesc {
            size: 0x10000,
            heap_type: 1,
            options: vec![OptionSet::ResourceOptions(0x200)],
            pinned_gpu_address: None,
            pin_block: None,
        });
        let heap = heap.heap.expect("a placement heap");
        let placed = |offset, length| {
            let made = heap.new_buffer_of_length(length, 0, offset);
            made.expect("a buffer in the heap")
        };
        let input = buffer();
        let barriers = || {
            crate::rt_platform::device::metrics()
                .expect("rt's metrics")
                .barriers
        };
        // The barriers of one encoder that writes `written`, then reads `read` into a buffer of
        // its own.
        let barriers_between = |written: &RtObj<RtBuffer>, read: &RtObj<RtBuffer>| {
            let out = buffer();
            let before = barriers();
            let status = run(
                &queue,
                None,
                vec![
                    ComputeCmd::SetComputePipelineState { state: Some(&add) },
                    bind(&[Some(written), Some(&input)]),
                    threads(4),
                    bind(&[Some(&out), Some(read)]),
                    threads(4),
                ],
            );
            assert_eq!(status, CommandBufferStatus::COMPLETED);
            barriers() - before
        };
        let no_heap = barriers_between(&buffer(), &buffer());
        let apart = barriers_between(&placed(0, 16), &placed(0x100, 16));
        assert_eq!(apart, no_heap, "buffers side by side");
        let over = barriers_between(&placed(0, 0x200), &placed(0x100, 16));
        assert_eq!(over, no_heap + 1, "one over the other's bytes");
    }

    /// A kernel as long as its caller asks, in `tests/shaders/compute_rounds.metal`, and a queue of
    /// its own to measure it on.
    struct Rounds {
        device: RtObj<RtDevice>,
        state: RtObj<RtComputePipeline>,
        measures: RtObj<RtQueue>,
        /// Dropped last, as it waits for its device's end.
        _platform: RtPlatform,
    }

    /// Dispatches of [`Rounds`]' kernel: the buffer they write, how many, the threads of each and
    /// the rounds of a thread.
    type Work<'a> = (&'a RtObj<RtBuffer>, usize, u32, u32);

    impl Rounds {
        /// The work a kernel job is to hold, far below what any driver stops.
        const LONG: Duration = Duration::from_millis(100);

        fn new() -> Rounds {
            const ROUNDS: &[u8] =
                include_bytes!("../../../../tests/shaders/compute_rounds.metallib");
            let platform = RtPlatform::new();
            let device = platform.system_default_device();
            let device = device.expect("an rt device on the GPU it holds");
            let state = Rounds::state(&device, ROUNDS, "rounds");
            let measures = device.new_command_queue().expect("a command queue");
            let made = Rounds {
                device,
                state,
                measures,
                _platform: platform,
            };
            // The state is compiled by its first dispatch, a wait no measure is to hold.
            made.ran(&made.measures, &[(&made.buffer(64), 1, 64, 1)], Vec::new());
            made
        }

        /// The state of kernel `name` of `metallib`.
        fn state(
            device: &RtObj<RtDevice>,
            metallib: &'static [u8],
            name: &str,
        ) -> RtObj<RtComputePipeline> {
            let library = device.new_library(metallib);
            let library = library.expect("a metallib").expect("a library");
            let function = library.new_function(name);
            let function = function.expect("a function of the table");
            let state = device.new_compute_pipeline_state_for_function(Some(&function));
            state.expect("a compute state").expect("a compute state")
        }

        fn queue(&self) -> RtObj<RtQueue> {
            self.device.new_command_queue().expect("a command queue")
        }

        fn buffer(&self, words: u32) -> RtObj<RtBuffer> {
            let made = self.device.new_buffer_of_length(4 * u64::from(words), 0);
            made.expect("a buffer")
        }

        /// `work`, in threadgroups of 64, and then the commands `then` in one command buffer of
        /// `queue`: how long it ran on the GPU, by the GPU times from which rt learns what its
        /// queue's work takes, and how many places it was cut at. Beside other work the host's clock
        /// says more than they do. KosmicKrisp gives a command buffer one GPU time as its start and
        /// its end (measured on an M3 Max), so there it is the host's clock.
        #[allow(clippy::disallowed_methods)] // a measurement of the GPU's work
        fn ran(
            &self,
            queue: &RtObj<RtQueue>,
            work: &[Work<'_>],
            then: Vec<ComputeCmd<'_, RtPlatform>>,
        ) -> (Duration, u64) {
            let cuts = || {
                let metrics = crate::rt_platform::device::metrics().expect("rt's metrics");
                metrics.jobs_within_command_buffers
            };
            let counts: Vec<_> = (work.iter())
                .map(|&(.., rounds)| {
                    let count = self.buffer(1);
                    // SAFETY: the Shared buffer's contents are mapped, a word long, and no command
                    // uses it.
                    unsafe { count.contents().as_ptr::<u32>().write(rounds) };
                    count
                })
                .collect();
            let bound: Vec<_> = (work.iter().zip(&counts))
                .map(|(&(out, ..), count)| [Some(out), Some(count)])
                .collect();
            let mut cmds = vec![ComputeCmd::SetComputePipelineState {
                state: Some(&self.state),
            }];
            for (&(_, dispatches, threads, _), bound) in work.iter().zip(&bound) {
                cmds.push(bind(bound));
                cmds.extend((0..dispatches).map(|_| ComputeCmd::DispatchThreads {
                    threads_per_grid: MtlSize::new(u64::from(threads), 1, 1),
                    threads_per_threadgroup: MtlSize::new(64, 1, 1),
                }));
            }
            cmds.extend(then);
            let (before, since) = (cuts(), std::time::Instant::now());
            let (status, told) = run_told(queue, None, cmds);
            assert_eq!(status, CommandBufferStatus::COMPLETED);
            let took = if told.is_zero() {
                since.elapsed()
            } else {
                told
            };
            (took, cuts() - before)
        }

        /// The rounds of a thread, a power of two, at which `dispatches` of `threads` take 100 ms in
        /// one command buffer: three times in a row, as one time may hold a busy machine's other
        /// work.
        fn long(&self, dispatches: usize, threads: u32) -> u32 {
            let out = self.buffer(threads);
            (4..30)
                .map(|log2| 1u32 << log2)
                .find(|&rounds| {
                    let work = [(&out, dispatches, threads, rounds)];
                    (0..3).all(|_| self.ran(&self.measures, &work, Vec::new()).0 >= Rounds::LONG)
                })
                .expect("work of 100 ms on this GPU")
        }
    }

    /// A command buffer whose dispatches take the GPU longer than a kernel job should goes in
    /// several, as Linux's amdgpu and Windows take the GPU away behind a job of 2 s: two halves that
    /// each ran by themselves, a few short command buffers, then both halves in one, as a program
    /// did whose work ended so. It is one command buffer to the guest, and its words are the
    /// halves'. Its queue's jobs are cut by what the queue's own command buffers took, as in a VM: a
    /// job is to hold 100 ms of work, so halves that told of 100 ms each don't go in one.
    #[test]
    fn a_long_command_buffer_goes_in_several_kernel_jobs_on_vulkan() {
        /// The dispatches of a half, and the threads of each.
        const DISPATCHES: usize = 16;
        const THREADS: u32 = 1 << 16;
        let kernel = Rounds::new();
        let (a, b) = (kernel.buffer(THREADS), kernel.buffer(THREADS));
        let few = THREADS.try_into().expect("a few threads");
        // The halves tell their own queue of their length, at whatever clock the GPU has then: with
        // twice the rounds where one told it of less.
        let first = kernel.long(DISPATCHES, THREADS);
        let (queue, halves) = (0..6)
            .map(|more| {
                let queue = kernel.queue();
                let halves = [&a, &b].map(|half| (half, DISPATCHES, THREADS, first << more));
                let told =
                    [0, 1].map(|half| kernel.ran(&queue, &halves[half..=half], Vec::new()).0);
                println!("{} rounds: {told:?} by themselves", first << more);
                (told.iter().all(|&took| took >= Rounds::LONG)).then_some((queue, halves))
            })
            .find_map(|found| found)
            .expect("two halves of 100 ms each");
        let alone = words(&a, few);
        assert!(alone == words(&b, few), "the halves differ");
        for _ in 0..5 {
            kernel.ran(&queue, &[(&a, 1, THREADS, 1)], Vec::new());
        }
        for made in [&a, &b] {
            // SAFETY: the Shared buffer's contents are mapped, as long, and no command uses it.
            unsafe { made.contents().as_ptr::<u32>().write_bytes(0, few) };
        }
        let (took, cut) = kernel.ran(&queue, &halves, Vec::new());
        println!("both in one: {took:?}, cut at {cut} places");
        assert!(words(&a, few) == alone, "other words in the first half");
        assert!(words(&b, few) == alone, "other words in the second half");
        // KosmicKrisp gives a command buffer one GPU time as its start and its end (measured on an
        // M3 Max), so rt learns no length of its work there, and a job takes 64 dispatches.
        if !cfg!(target_os = "macos") {
            assert!(cut >= 1, "{took:?} in one kernel job");
        }
    }

    /// A long command buffer that its queue ran before goes in several kernel jobs again after half a
    /// second of short work on the same queue, as a program gives that draws and now and then
    /// computes. For now it goes in one: rt keeps one mean for the whole queue,
    /// which the short work brings down, and a dispatch of a known state counts as one of that mean
    /// whatever it took itself. Ignored until rt goes by what the state's own dispatches took.
    #[test]
    #[ignore = "metal2vulkan judges a known state by its queue's mean, and doesn't cut it"]
    fn a_known_long_state_is_cut_behind_short_work_on_vulkan() {
        const DISPATCHES: usize = 40;
        const THREADS: u32 = 1 << 16;
        let kernel = Rounds::new();
        let out = kernel.buffer(THREADS);
        // 40 dispatches of 10 ms and more: 400 ms in one job is far below what a driver stops.
        let long = [(
            &out,
            DISPATCHES,
            THREADS,
            kernel.long(DISPATCHES / 4, THREADS),
        )];
        let queue = kernel.queue();
        let (told, _) = kernel.ran(&queue, &long, Vec::new());
        let mut short = Duration::ZERO;
        for _ in 0..10_000 {
            if short >= Duration::from_millis(500) {
                break;
            }
            short += kernel.ran(&queue, &[(&out, 256, 64, 1)], Vec::new()).0;
        }
        let (took, cut) = kernel.ran(&queue, &long, Vec::new());
        println!("{told:?} first, {took:?} behind {short:?} of short work, cut at {cut} places");
        assert!(cut >= 2, "{took:?} in {} kernel jobs", cut + 1);
    }

    /// 20,000 short dispatches share their kernel jobs behind a few long ones, in a queue whose
    /// command buffers held long ones alone before. Its jobs hold a dispatch each at first, and
    /// twice as many behind every 64 jobs of the command buffer, so they are 530 to 910, whether a
    /// command buffer with the short ones' state completed before or not. A job for each dispatch
    /// would take the host's memory and time, as each is a command buffer of Vulkan's. Each dispatch
    /// counts on from the one before, across the jobs too.
    #[test]
    fn short_dispatches_behind_long_ones_share_their_kernel_jobs_on_vulkan() {
        const INC: &[u8] = include_bytes!("../../../../tests/shaders/compute_inc.metallib");
        const SHORT: u32 = 20_000;
        const LONG: usize = 4;
        const THREADS: u32 = 1 << 16;
        let kernel = Rounds::new();
        let inc = Rounds::state(&kernel.device, INC, "inc_k");
        let rounds = kernel.long(1, THREADS);
        let long = kernel.buffer(THREADS);
        for told in [false, true] {
            let queue = kernel.queue();
            for _ in 0..LONG {
                kernel.ran(&queue, &[(&long, 1, THREADS, rounds)], Vec::new());
            }
            let counter = kernel.buffer(16);
            let bound = [Some(&counter)];
            let mut short = vec![
                ComputeCmd::SetComputePipelineState { state: Some(&inc) },
                bind(&bound),
            ];
            short.extend((0..SHORT).map(|_| threads(1)));
            let (took, cut) = kernel.ran(&queue, &[(&long, LONG, THREADS, rounds)], short);
            println!("told of {told}: {took:?}, cut at {cut} places");
            assert_eq!(words(&counter, 1), [SHORT], "the short dispatches that ran");
            assert!(cut <= 1000, "{SHORT} short dispatches cut at {cut} places");
        }
    }
}
