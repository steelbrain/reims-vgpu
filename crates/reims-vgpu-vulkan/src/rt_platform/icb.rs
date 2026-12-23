//! The rt platform's indirect command buffers ([`RtIcb`]): rt's, of draw commands of one kind or
//! several (plain, indexed, patch and indexed patch draws) that draw with the executing encoder's
//! pipeline state (`inheritPipelineState`) or each with the one the CPU set on it, and bind their
//! own buffers or draw with the encoder's (`inheritBuffers`), which a kernel or a vertex function
//! encodes on the GPU through the buffer's `gpuResourceID`, or the CPU through its commands
//! ([`RtIndirectRenderCommand`]).
//!
//! - **Its make** (`newIndirectCommandBufferWithDescriptor:maxCommandCount:options:`, [`make`]) is
//!   rt's, of the descriptor's command types, `inheritPipelineState`, `inheritBuffers` and vertex,
//!   fragment and kernel buffer bind counts, each count past 32 bits handed to rt as `u32::MAX`,
//!   which rt refuses as past its own bound. The descriptor's other properties have no field of
//!   rt's: the commands draw with the executing encoder's other render states, whatever the
//!   `inherit*` properties say, as rt documents an M4's commands do. The options are not read: rt keeps the
//!   records in Private memory, which a commit writes the CPU's encodes into. Each of rt's refusals
//!   answers nil, counted under its kind (`rt-refused-gap` for `Gap::IndirectCommandBuffers`, its
//!   kind named in the boot diagnostics, `IndirectCommandBuffers-<kind>`, and in the first line of
//!   each kind): `Extension` where rt runs no commands on the device at all, `CommandTypes` for no
//!   type or a type past the four draws' (mesh draws, dispatches), its lines naming the
//!   descriptor's types in hex (`command types 0x80`; `super::diag::TypedCause`),
//!   `TessellationStages` for patch draws alone on a device whose executions do not run the
//!   tessellation stages (a buffer of other draws too is refused at an execution of patches there),
//!   `BindCount` past 31 vertex or fragment buffers, and `Capacity` for no commands or more than the
//!   device runs in one execution. A descriptor of a resource index (`setResourceIndex:`) is unbuilt
//!   ([`Unbuilt::Icb`]): nil, counted.
//! - **Its memory.** Its records lie in a block the host took for them where a VM can be suspended
//!   ([`length`]), so that a later process takes them again at their address, and in rt's own
//!   elsewhere. A command's words name buffers by their addresses, and a slot no encode bound by
//!   the address of the device's zeros, which the host has rt take again too. No record holds a
//!   command's own pipeline state, which rt keeps on the CPU, so a buffer of commands that set
//!   theirs lies in rt's own memory everywhere, which no later process takes again: a VM isn't
//!   suspended while its guest holds one.
//! - **Its answers.** `gpuResourceID` is rt's, the device address of the records' header: the
//!   guest's argument encoder writes it into an argument buffer's `command_buffer` member, and a
//!   shader's encodes reach the records through it. `size` is rt's, the command count asked;
//!   `resourceIndex` is 0 (rt gives the buffer no index); `uniqueIdentifier` is one of the pipeline
//!   states' process-wide count from 1 (`super::pipeline`).
//! - **Its commands** are the GPU's and the CPU's to encode, each a field at a time: what one
//!   leaves unset stays as the other set it. The CPU's encodes (`indirectRenderCommandAtIndex:`,
//!   its commands' setters, draws and `reset`) and its reset of a range (`resetWithRange:`) are
//!   rt's, which the next commit writes into the records ahead of every command buffer committed
//!   after the call. A draw draws the primitive type its call names, but for an indexed strip on a
//!   device that runs the commands as indirect draws over their records, which is rt's gap
//!   (`IndirectCommandBuffers-Primitives`). A function encodes triangles alone, so one that may
//!   write a buffer holding a command of another type is rt's gap too
//!   (`IndirectCommandBuffers-WrittenByFunction`). A draw that is refused leaves its command
//!   drawing nothing, not what it drew before. The rest of what is refused leaves the command as it
//!   was: a buffer index past the descriptor's bind count, a value past 32 bits, a nil pipeline
//!   state and one set on a command that inherits the encoder's are Metal's refusals; a pipeline
//!   state made without `supportIndirectCommandBuffers` is rt's gap
//!   (`IndirectCommandBuffers-UnflaggedState`), and so is another state than the command has while
//!   a command buffer that executes or copies it isn't committed yet
//!   (`IndirectCommandBuffers-StateAfterExecution`), where Metal draws with the state the command
//!   has as the GPU reaches it. `indirectComputeCommandAtIndex:` answers nil, Metal's refusal:
//!   every buffer of rt's holds draws alone.
//! - **Its executions and blits.** A render encoder's executions are rt's, of a range the CPU gives
//!   and of one a buffer holds (`super::render`); a blit's reset, optimize and copy between buffers
//!   are rt's ([`copy`]; a copy only between buffers of the same vertex and fragment bind counts
//!   whose commands both inherit the pipeline state or both set theirs, Metal's refusal of
//!   others), and so is a synchronize of the buffer, which records nothing
//!   (`super::blit`); a `useResource:` of it is rt's, the command buffer keeping its records until
//!   it retires (`super::compute`'s `declared`). Every buffer of rt's holds draws alone, so a
//!   compute encoder's execution of one is Metal's refusal, counted (`rt-refused-metal`).
//! - **Its commands' own pipeline states.** An execution of a buffer made without
//!   `inheritPipelineState` needs no state of the encoder's and leaves it the one it has. rt runs
//!   it as one execution for each run of neighbouring commands of one state, where Metal runs one.
//!   A function that copies render commands (`copy_command`) runs in no draw or dispatch while such
//!   a buffer lives on the device, as rt can't know which command's state it copies: rt's gap
//!   (`IndirectCommandBuffers-CommandCopies`), nothing encoded.
//! - **The commands' slots.** Where the device generates the commands
//!   (`VK_EXT_device_generated_commands`), an execution of a pipeline state carries each buffer
//!   slot its vertex and fragment functions read below the buffer's bind counts as a slot word of
//!   rt's push range, which the two functions share, 256 bytes on every device: a command of more
//!   slots than it holds is rt's refusal (`IndirectCommandBuffers-DrawInput`, `rt-refused-gap`). It
//!   holds 25 of a state whose vertex function reads all but one of them and whose fragment
//!   function reads one, of which a vertex function of 28 slots keeps its first 24 (measured on an
//!   RTX 3090 and a Radeon RX 7900 XTX). Each slot word also takes a token of the device's, and
//!   three more (the sequence, the index buffer and the draw), at most its
//!   `maxIndirectCommandsTokenCount`: 16 on lavapipe, 32 on NVIDIA's driver and 128 on RADV, so the
//!   push range binds first but on lavapipe, which refuses a command of more than 13 slots
//!   (`IndirectCommandBuffers-Tokens`). Metal has no query of either, and the guest is told nothing
//!   of them: a buffer's bind counts are Metal's, at most 31 each. Either refusal is at the
//!   execution: it draws nothing, and the encoder's later commands draw. The first line of each
//!   kind names the buffer's bind counts and the device's tokens ([`ExecutionDetail`]): which slots
//!   the state's functions read is rt's to know. A state made without
//!   `supportIndirectCommandBuffers` is refused there too
//!   (`IndirectCommandBuffers-UnflaggedState`), and so is one that reads what else a command cannot
//!   carry (`IndirectCommandBuffers-DrawInput`). A device without the extension runs the commands
//!   as indirect draws whose functions read the slots from the records, and has neither bound.
//! - **Unbuilt** ([`Unbuilt::Icb`]), each counted: a command's barrier (`setBarrier`), which isn't
//!   passed to rt, so the command draws without it; a vertex buffer's attribute stride other than
//!   Metal's static one (`setVertexBuffer:offset:attributeStride:atIndex:`), which isn't either, so
//!   the slot is bound to nothing; and the getters Metal's private interface gives a command, which
//!   answer 0 or nil, rt reading no command back.

use std::ops::Range;

use metal2vulkan::metal::PrimitiveType;
use metal2vulkan_runtime as rt;

use crate::core::platform::Platform;
use crate::core::platform::icb::{
    DrawArgs, DrawIndexedArgs, DrawIndexedPatchesArgs, DrawPatchesArgs, IcbRenderCmd,
    IndirectCommandBuffer, IndirectRenderCommand, TessellationFactorArgs,
};
use crate::core::platform::made_again::take_place;
use crate::core::platform::types::NsRange;
use crate::core::platform::values::IcbDesc;
use crate::core::raise::RaiseResult;

use super::blit::{NIL, Stop, report};
use super::compute::small;
use super::pipeline::next_identifier;
use super::render::{indices, primitive};
use super::unbuilt::{Unbuilt, refuse, refuse_create, rt_refused_create};
use super::{RtBuffer, RtDevice, RtObj, RtPlatform};

/// The creator's selector.
const MAKE: &str = "newIndirectCommandBufferWithDescriptor:maxCommandCount:options:";

/// `id<MTLIndirectCommandBuffer>` on metal2vulkan-runtime: rt's buffer.
pub struct RtIcb {
    rt: rt::IndirectCommandBuffer,
    unique_identifier: u64,
    /// What a refused execution's first line names of it ([`ExecutionDetail`]).
    detail: ExecutionDetail,
    /// Whether its commands draw with the executing encoder's pipeline state.
    inherits_state: bool,
}

impl RtIcb {
    /// rt's buffer.
    pub fn rt(&self) -> &rt::IndirectCommandBuffer {
        &self.rt
    }

    /// What an execution of it asks of rt, for the process's first line of each kind of rt's
    /// refusals of one.
    pub(super) fn detail(&self) -> &ExecutionDetail {
        &self.detail
    }

    /// Whether its commands draw with the executing encoder's pipeline state
    /// (`inheritPipelineState`), else each with its own.
    pub(super) fn inherits_state(&self) -> bool {
        self.inherits_state
    }
}

/// What an execution asked of rt, for the process's first line of each kind of rt's refusals of
/// it (`super::unbuilt::refusal_detail`): its buffer's vertex and fragment buffer bind counts as
/// rt took them, the most slot words one of its commands takes, and the device's
/// `maxIndirectCommandsTokenCount`. Which slots below the bind counts the state's functions read,
/// the slot words a command takes, and which of them its push range holds are rt's to know, which
/// no call of rt's answers here, so the line says so.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ExecutionDetail {
    /// The buffer's vertex and fragment buffer bind counts.
    pub(super) binds: (u32, u32),
    /// The device's `maxIndirectCommandsTokenCount`, rt's floor's.
    pub(super) tokens: Option<u32>,
}

impl std::fmt::Display for ExecutionDetail {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (vertex, fragment) = self.binds;
        write!(
            f,
            "an execution of a buffer of {vertex} vertex and {fragment} fragment buffer slots a \
             command, at most {} slot words a command (which of them its state's functions read \
             is not known here), ",
            vertex.saturating_add(fragment)
        )?;
        match self.tokens {
            Some(tokens) => write!(
                f,
                "on a device of {tokens} indirect command tokens, {} slot words a command",
                tokens.saturating_sub(3)
            ),
            None => f.write_str("on a device of no indirect command tokens"),
        }
    }
}

/// A count of the guest's as rt takes it: one past 32 bits as `u32::MAX`, which rt refuses as
/// past its own bound.
fn count(value: u64) -> u32 {
    u32::try_from(value).unwrap_or(u32::MAX)
}

/// The commands of `range` as rt's: one past 32 bits is past every buffer's commands, Metal's
/// refusal.
pub(super) fn commands(range: NsRange) -> Result<Range<u32>, Stop> {
    let end = range.location.checked_add(range.length);
    let end = end.and_then(|end| u32::try_from(end).ok());
    match (u32::try_from(range.location), end) {
        (Ok(start), Some(end)) => Ok(start..end),
        _ => Err(Stop::Metal("a range of commands past 32 bits")),
    }
}

/// What records a blit's copy of commands from one indirect command buffer to another
/// (`copyIndirectCommandBuffer:sourceRange:destination:destinationIndex:`): rt's blit encoder, or a
/// test's stand-in.
pub(super) trait CopyCommands {
    /// Its indirect command buffer.
    type Icb;

    /// Copies the commands `source_range` of `source` over `destination`'s from
    /// `destination_index`, in the command buffer's order.
    fn copy_commands(
        &mut self,
        source: &Self::Icb,
        source_range: Range<u32>,
        destination: &Self::Icb,
        destination_index: u32,
    ) -> Result<(), Stop>;
}

/// rt's.
impl CopyCommands for rt::BlitCommandEncoder {
    type Icb = rt::IndirectCommandBuffer;

    fn copy_commands(
        &mut self,
        source: &rt::IndirectCommandBuffer,
        source_range: Range<u32>,
        destination: &rt::IndirectCommandBuffer,
        destination_index: u32,
    ) -> Result<(), Stop> {
        self.copy_indirect_command_buffer(source, source_range, destination, destination_index)?;
        Ok(())
    }
}

/// A blit's copy of the commands `source_range` of `source` over `destination`'s from
/// `destination_index`, recorded in `encoder`. Commands past 32 bits, the source's or the
/// destination's, are past every buffer's: Metal's refusal ([`commands`]), and `encoder` is asked
/// nothing. Commands past either buffer's own are `encoder`'s to refuse.
pub(super) fn copy<E: CopyCommands>(
    encoder: &mut E,
    (source, source_range): (&E::Icb, NsRange),
    (destination, destination_index): (&E::Icb, u64),
) -> Result<(), Stop> {
    let from = commands(source_range)?;
    let into = commands(NsRange::new(destination_index, source_range.length))?;
    encoder.copy_commands(source, from, destination, into.start)
}

/// rt's descriptor of `desc`.
fn described(desc: &IcbDesc) -> rt::IndirectCommandBufferDescriptor {
    let mut d = rt::IndirectCommandBufferDescriptor::new();
    d.command_types = rt::IndirectCommandType::from_bits(desc.command_types);
    d.inherit_pipeline_state = desc.inherit_pipeline_state;
    d.inherit_buffers = desc.inherit_buffers;
    d.max_vertex_buffer_bind_count = count(desc.max_vertex_buffer_bind_count);
    d.max_fragment_buffer_bind_count = count(desc.max_fragment_buffer_bind_count);
    d.max_kernel_buffer_bind_count = count(desc.max_kernel_buffer_bind_count);
    d
}

/// The bytes the records of `max_count` commands of `desc` take in a block of the host's (rt's
/// `indirect_command_buffer_size_and_align`); `None` where rt makes no such buffer, and for one
/// whose commands set their own pipeline states, which the records don't hold: its block's bytes
/// wouldn't make it again.
pub(super) fn length(device: &RtDevice, desc: &IcbDesc, max_count: u64) -> Option<u64> {
    if desc.resource_index.is_some() || !desc.inherit_pipeline_state {
        return None;
    }
    let taken =
        (device.rt()).indirect_command_buffer_size_and_align(&described(desc), count(max_count));
    taken.ok().map(|taken| taken.size)
}

/// `newIndirectCommandBufferWithDescriptor:maxCommandCount:options:` of `desc` and `max_count` on
/// `device` (the module's docs), its records at the first byte of the block the host took for them
/// where it took one ([`take_place`]), else in rt's own; nil where rt refuses it, or of a resource
/// index, counted.
pub(super) fn make(device: &RtDevice, desc: &IcbDesc, max_count: u64) -> Option<RtObj<RtIcb>> {
    if desc.resource_index.is_some() {
        refuse_create(Unbuilt::Icb, MAKE);
        return None;
    }
    let d = described(desc);
    let detail = ExecutionDetail {
        binds: (
            d.max_vertex_buffer_bind_count,
            d.max_fragment_buffer_bind_count,
        ),
        tokens: device.facts().indirect_tokens,
    };
    let (rt, max) = (device.rt(), count(max_count));
    let made = match take_place() {
        Some(at) => {
            let (block, offset) = device.known_blocks().placed(at, MAKE)?;
            rt.new_indirect_command_buffer_in(&d, max, block, offset)
        }
        None => rt.new_indirect_command_buffer(&d, max),
    };
    match made {
        Ok(made) => Some(RtObj::new(RtIcb {
            rt: made,
            unique_identifier: next_identifier(),
            detail,
            inherits_state: d.inherit_pipeline_state,
        })),
        Err(error) => {
            rt_refused_create(MAKE, &error);
            None
        }
    }
}

impl IndirectCommandBuffer<RtPlatform> for RtObj<RtIcb> {
    /// rt's: the records' header's device address.
    fn gpu_resource_id(&self) -> u64 {
        crate::recorder::plain_resource_id(self, || self.rt.gpu_resource_id())
    }

    /// Nil, Metal's refusal, counted: every buffer of rt's holds draws alone.
    fn compute_command(
        &self,
        _command_index: u64,
    ) -> RaiseResult<Option<<RtPlatform as Platform>::IndirectComputeCommand<'_>>> {
        let stopped = Stop::Metal("a compute command of a buffer of draws");
        report("indirectComputeCommandAtIndex:", stopped);
        Ok(None)
    }

    /// rt's command; nil, counted, for an index past the buffer's commands.
    fn render_command(
        &self,
        command_index: u64,
    ) -> RaiseResult<Option<<RtPlatform as Platform>::IndirectRenderCommand<'_>>> {
        let taken = commands(NsRange::new(command_index, 1))
            .and_then(|at| Ok(self.rt.indirect_render_command(at.start)?));
        Ok(match taken {
            Ok(rt) => Some(RtIndirectRenderCommand {
                rt,
                icb: self,
                index: command_index,
            }),
            Err(stopped) => {
                report("indirectRenderCommandAtIndex:", stopped);
                None
            }
        })
    }

    /// rt's; a range past the buffer's commands resets nothing, counted.
    fn reset_with_range(&self, location: u64, length: u64) -> RaiseResult<()> {
        let range = NsRange::new(location, length);
        let recorded_call = crate::recorder::rec_call!("resetWithRange:", self, range);
        let recorded_answer = crate::recorder::run(|| -> RaiseResult<()> {
            let reset = commands(range).and_then(|range| Ok(self.rt.reset(range)?));
            if let Err(stopped) = reset {
                report("resetWithRange:", stopped);
            }
            Ok(())
        });
        crate::recorder::rec_done!(recorded_call, recorded_answer);
        recorded_answer
    }

    /// 0: rt gives the buffer no index.
    fn resource_index(&self) -> u64 {
        0
    }

    /// rt's: the command count asked.
    fn size(&self) -> u64 {
        u64::from(self.rt.size())
    }

    /// One of the pipeline states' process-wide count from 1.
    fn unique_identifier(&self) -> u64 {
        self.unique_identifier
    }
}

/// `id<MTLIndirectRenderCommand>` on metal2vulkan-runtime: rt's command, which the CPU encodes
/// (the module's docs).
pub struct RtIndirectRenderCommand<'a> {
    rt: rt::IndirectRenderCommand,
    /// The buffer it is a command of, and its index there, which its records name
    /// ([`crate::recorder`]).
    icb: &'a RtObj<RtIcb>,
    index: u64,
}

/// `MTLAttributeStrideStatic`: a vertex buffer's stride is its layout's in the vertex descriptor.
const STRIDE_STATIC: u64 = u64::MAX;

/// Whether `cmd` is a draw.
fn draws(cmd: &IcbRenderCmd<'_, RtPlatform>) -> bool {
    matches!(
        cmd,
        IcbRenderCmd::DrawPrimitives { .. }
            | IcbRenderCmd::DrawIndexedPrimitives { .. }
            | IcbRenderCmd::DrawPatches { .. }
            | IcbRenderCmd::DrawIndexedPatches { .. }
    )
}

/// Encodes `cmd` into `command`: the field it sets, or its draw in place of the command's earlier
/// one. What stops it is the caller's to count.
fn encode(
    command: &rt::IndirectRenderCommand,
    cmd: IcbRenderCmd<'_, RtPlatform>,
) -> Result<(), Stop> {
    match cmd {
        // No command of rt's holds a barrier.
        IcbRenderCmd::ClearBarrier => {}
        IcbRenderCmd::SetBarrier => return Err(Stop::Unbuilt(Unbuilt::Icb)),
        IcbRenderCmd::Reset => command.reset(),
        IcbRenderCmd::SetRenderPipelineState { pipeline_state } => {
            command.set_render_pipeline_state(pipeline_state.ok_or(NIL)?.rt())?;
        }
        IcbRenderCmd::SetVertexBuffer {
            buffer,
            offset,
            index,
        } => command.set_vertex_buffer(buffer.map(|b| b.rt()), offset, small(index)?)?,
        IcbRenderCmd::SetVertexBufferAttributeStride {
            buffer,
            offset,
            stride,
            index,
        } => {
            let buffer = buffer.map(|b| b.rt());
            if stride == STRIDE_STATIC || buffer.is_none() {
                command.set_vertex_buffer(buffer, offset, small(index)?)?;
            } else {
                command.set_vertex_buffer(None, 0, small(index)?)?;
                return Err(Stop::Unbuilt(Unbuilt::Icb));
            }
        }
        IcbRenderCmd::SetFragmentBuffer {
            buffer,
            offset,
            index,
        } => command.set_fragment_buffer(buffer.map(|b| b.rt()), offset, small(index)?)?,
        IcbRenderCmd::DrawPrimitives {
            primitive_type,
            vertex_start,
            vertex_count,
            instance_count,
            base_instance,
        } => command.draw_primitives(
            primitive(primitive_type)?,
            small(vertex_start)?,
            small(vertex_count)?,
            small(instance_count)?,
            small(base_instance)?,
        )?,
        IcbRenderCmd::DrawIndexedPrimitives {
            primitive_type,
            index_count,
            index_type,
            index_buffer,
            index_buffer_offset,
            instance_count,
            base_vertex,
            base_instance,
        } => command.draw_indexed_primitives(
            primitive(primitive_type)?,
            small(index_count)?,
            indices(index_buffer.ok_or(NIL)?, index_buffer_offset, index_type)?,
            small(instance_count)?,
            i32::try_from(base_vertex).map_err(|_| Stop::Metal("a base vertex past 32 bits"))?,
            small(base_instance)?,
        )?,
        IcbRenderCmd::DrawPatches {
            number_of_patch_control_points,
            patch_start,
            patch_count,
            patch_index_buffer,
            patch_index_buffer_offset,
            instance_count,
            base_instance,
            buffer,
            offset,
            instance_stride,
        } => command.draw_patches(
            patches(
                number_of_patch_control_points,
                (patch_start, patch_count),
                (instance_count, base_instance),
            )?,
            patch_index_buffer.map(|b| (b.rt(), patch_index_buffer_offset)),
            factors(buffer, offset, instance_stride)?,
        )?,
        IcbRenderCmd::DrawIndexedPatches {
            number_of_patch_control_points,
            patch_start,
            patch_count,
            patch_index_buffer,
            patch_index_buffer_offset,
            control_point_index_buffer,
            control_point_index_buffer_offset,
            instance_count,
            base_instance,
            buffer,
            offset,
            instance_stride,
        } => command.draw_indexed_patches(
            patches(
                number_of_patch_control_points,
                (patch_start, patch_count),
                (instance_count, base_instance),
            )?,
            rt::PatchIndexBuffers {
                patches: patch_index_buffer.map(|b| (b.rt(), patch_index_buffer_offset)),
                control_points: (
                    control_point_index_buffer.ok_or(NIL)?.rt(),
                    control_point_index_buffer_offset,
                ),
            },
            factors(buffer, offset, instance_stride)?,
        )?,
    }
    Ok(())
}

/// The counts of a command's patch draw as rt's: `points` control points a patch, the patches'
/// start and count, and the instances' count and base.
fn patches(
    points: u64,
    (start, count): (u64, u64),
    (instances, base): (u64, u64),
) -> Result<rt::CommandPatches, Stop> {
    Ok(rt::CommandPatches {
        number_of_patch_control_points: small(points)?,
        patch_start: small(start)?,
        patch_count: small(count)?,
        instance_count: small(instances)?,
        base_instance: small(base)?,
    })
}

/// The tessellation factors of a command's patch draw as rt's; a nil buffer is Metal's refusal.
fn factors(
    buffer: Option<&RtObj<RtBuffer>>,
    offset: u64,
    instance_stride: u64,
) -> Result<rt::CommandFactors<'_>, Stop> {
    Ok(rt::CommandFactors {
        buffer: buffer.ok_or(NIL)?.rt(),
        offset,
        instance_stride,
    })
}

impl IndirectRenderCommand<RtPlatform> for RtIndirectRenderCommand<'_> {
    /// rt's encode of the field `cmd` sets; what is refused of it is counted, and the module's
    /// docs say what the command holds then.
    fn encode(&self, cmd: IcbRenderCmd<'_, RtPlatform>) -> RaiseResult<()> {
        let recorded_call = crate::recorder::rec_call!(
            "indirectRenderCommandAtIndex:",
            self.icb,
            self.index,
            crate::recorder::IcbCommands(std::slice::from_ref(&cmd))
        );
        let recorded_answer = crate::recorder::run(|| -> RaiseResult<()> {
            let (sel, draws) = (cmd.selector(), draws(&cmd));
            let Err(stopped) = encode(&self.rt, cmd) else {
                return Ok(());
            };
            report(sel, stopped);
            // A refused draw leaves none of the command's earlier ones: a draw of no vertices,
            // which rt has no refusal of.
            let nothing = || (self.rt).draw_primitives(PrimitiveType::Triangle, 0, 0, 0, 0);
            if draws && let Err(error) = nothing() {
                report(sel, Stop::Rt(error));
            }
            Ok(())
        });
        crate::recorder::rec_done!(recorded_call, recorded_answer);
        recorded_answer
    }

    /// Unbuilt: 0 ([`Unbuilt::Icb`]).
    fn command_type(&self) -> u64 {
        refuse(Unbuilt::Icb, "getCommandType");
        0
    }

    /// Unbuilt: 0 ([`Unbuilt::Icb`]).
    fn fragment_buffer_address(&self, _index: u64) -> RaiseResult<u64> {
        refuse(Unbuilt::Icb, "getFragmentBufferAddressAtIndex:");
        Ok(0)
    }

    /// Unbuilt: 0 ([`Unbuilt::Icb`]).
    fn pipeline_state_unique_identifier(&self) -> u64 {
        refuse(Unbuilt::Icb, "getPipelineStateUniqueIdentifier");
        0
    }

    /// Unbuilt: 0 ([`Unbuilt::Icb`]).
    fn vertex_attribute_stride(&self, _index: u64) -> RaiseResult<u64> {
        refuse(Unbuilt::Icb, "getVertexAttributeStrideAtIndex:");
        Ok(0)
    }

    /// Unbuilt: 0 ([`Unbuilt::Icb`]).
    fn vertex_buffer_address(&self, _index: u64) -> RaiseResult<u64> {
        refuse(Unbuilt::Icb, "getVertexBufferAddressAtIndex:");
        Ok(0)
    }

    /// NO: no command of rt's holds a barrier.
    fn has_barrier(&self) -> bool {
        false
    }

    /// Unbuilt: nil ([`Unbuilt::Icb`]).
    fn draw_args(&self) -> Option<DrawArgs> {
        refuse(Unbuilt::Icb, "drawArguments");
        None
    }

    /// Unbuilt: nil ([`Unbuilt::Icb`]).
    fn draw_indexed_args(&self) -> Option<DrawIndexedArgs> {
        refuse(Unbuilt::Icb, "drawIndexedArguments");
        None
    }

    /// Unbuilt: nil ([`Unbuilt::Icb`]).
    fn draw_patches_args(&self) -> Option<DrawPatchesArgs> {
        refuse(Unbuilt::Icb, "drawPatchesArguments");
        None
    }

    /// Unbuilt: nil ([`Unbuilt::Icb`]).
    fn draw_indexed_patches_args(&self) -> Option<DrawIndexedPatchesArgs> {
        refuse(Unbuilt::Icb, "drawIndexedPatchesArguments");
        None
    }

    /// Unbuilt: nil ([`Unbuilt::Icb`]).
    fn tessellation_factor_args(&self) -> Option<TessellationFactorArgs> {
        refuse(Unbuilt::Icb, "getTessellationFactorArguments");
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A range of commands is rt's as it is; one whose start or end is past 32 bits is Metal's
    /// refusal.
    #[test]
    fn a_range_of_commands_past_32_bits_is_metal_s_refusal() {
        assert!(matches!(commands(NsRange::new(1, 2)), Ok(range) if range == (1..3)));
        let past = [
            NsRange::new(u64::from(u32::MAX), 1),
            NsRange::new(1 << 32, 0),
            NsRange::new(u64::MAX, 2),
        ];
        for range in past {
            assert!(matches!(commands(range), Err(Stop::Metal(_))), "{range:?}");
        }
    }

    /// A stand-in for rt's blit encoder: its buffers are names, and it records each copy asked of
    /// it, or refuses it where `refuses`.
    #[derive(Default)]
    struct Copies {
        refuses: bool,
        asked: Vec<(char, Range<u32>, char, u32)>,
    }

    impl CopyCommands for Copies {
        type Icb = char;

        fn copy_commands(
            &mut self,
            source: &char,
            source_range: Range<u32>,
            destination: &char,
            destination_index: u32,
        ) -> Result<(), Stop> {
            if self.refuses {
                return Err(Stop::Metal("the encoder's own refusal"));
            }
            self.asked
                .push((*source, source_range, *destination, destination_index));
            Ok(())
        }
    }

    /// A copy of commands reaches the encoder as the guest asked it: each range and index as it
    /// is, an empty range, a buffer over itself where the two ranges overlap, and the last
    /// commands 32 bits number.
    #[test]
    fn a_copy_of_commands_is_the_encoder_s_as_asked() {
        let mut encoder = Copies::default();
        let last = u64::from(u32::MAX);
        let asked = [
            (('a', 0, 4), ('b', 0)),
            (('a', 3, 2), ('b', 7)),
            (('a', 4, 0), ('b', 4)),
            (('a', 0, 3), ('a', 1)),
            (('a', 1, 3), ('a', 0)),
            (('a', last - 2, 2), ('b', last - 2)),
        ];
        for ((source, location, length), (destination, index)) in asked {
            let source_range = NsRange::new(location, length);
            let copied = copy(&mut encoder, (&source, source_range), (&destination, index));
            assert!(copied.is_ok(), "{source_range:?} to {index}");
        }
        assert_eq!(
            encoder.asked,
            [
                ('a', 0..4, 'b', 0),
                ('a', 3..5, 'b', 7),
                ('a', 4..4, 'b', 4),
                ('a', 0..3, 'a', 1),
                ('a', 1..4, 'a', 0),
                ('a', u32::MAX - 2..u32::MAX, 'b', u32::MAX - 2),
            ]
        );
    }

    /// A copy whose source or destination commands start or end past 32 bits, or past 64, is
    /// Metal's refusal and never reaches the encoder, wrapped to commands the guest did not name;
    /// the encoder's own refusal is the copy's.
    #[test]
    fn a_copy_of_commands_past_32_bits_never_reaches_the_encoder() {
        let mut encoder = Copies::default();
        let (last, past) = (u64::from(u32::MAX), 1u64 << 32);
        let refused = [
            ((past, 1), 0),
            ((past, 0), 0),
            ((last, 1), 0),
            ((0, past + 1), 0),
            ((u64::MAX, 2), 0),
            ((0, 1), past),
            ((0, 0), past),
            ((0, 2), last - 1),
            ((0, 1), u64::MAX),
        ];
        for ((location, length), index) in refused {
            let source_range = NsRange::new(location, length);
            let copied = copy(&mut encoder, (&'a', source_range), (&'b', index));
            assert!(
                matches!(copied, Err(Stop::Metal(_))),
                "{source_range:?} to {index}"
            );
        }
        assert_eq!(encoder.asked, []);
        encoder.refuses = true;
        let copied = copy(&mut encoder, (&'a', NsRange::new(0, 1)), (&'b', 0));
        assert!(matches!(
            copied,
            Err(Stop::Metal("the encoder's own refusal"))
        ));
    }

    /// A refused execution's detail names its buffer's bind counts, the most slot words a command
    /// takes, and the device's tokens and the slot words they leave a command, or that the
    /// device has none.
    #[test]
    fn a_refused_execution_s_detail_names_the_bind_counts_and_the_device_s_tokens() {
        let detail = ExecutionDetail {
            binds: (29, 1),
            tokens: Some(32),
        };
        assert_eq!(
            detail.to_string(),
            "an execution of a buffer of 29 vertex and 1 fragment buffer slots a command, at most \
             30 slot words a command (which of them its state's functions read is not known \
             here), on a device of 32 indirect command tokens, 29 slot words a command"
        );
        let detail = ExecutionDetail {
            binds: (2, 0),
            tokens: None,
        };
        assert_eq!(
            detail.to_string(),
            "an execution of a buffer of 2 vertex and 0 fragment buffer slots a command, at most 2 \
             slot words a command (which of them its state's functions read is not known here), on \
             a device of no indirect command tokens"
        );
    }
}
