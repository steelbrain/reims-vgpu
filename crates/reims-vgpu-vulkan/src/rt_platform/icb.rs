//! The rt platform's indirect command buffers ([`RtIcb`]): rt's, of draw commands of one kind or
//! several (plain, indexed, patch and indexed patch draws) that draw with the executing encoder's
//! pipeline state (`inheritPipelineState`) or each with the one it was given, and bind their
//! own buffers or draw with the encoder's (`inheritBuffers`), which a kernel or a vertex function
//! encodes on the GPU through the buffer's `gpuResourceID`, or the CPU through its commands
//! ([`RtIndirectRenderCommand`]); or of dispatches, which are encoded the same two ways
//! ([`RtIndirectComputeCommand`]) and run with a compute encoder's pipeline state and buffers or
//! their own.
//!
//! - **Its make** (`newIndirectCommandBufferWithDescriptor:maxCommandCount:options:`, [`make`]) is
//!   rt's, of the descriptor's command types, `inheritPipelineState`, `inheritBuffers`,
//!   `supportDynamicAttributeStride` and vertex, fragment and kernel buffer and kernel threadgroup
//!   memory bind counts, each count past 32 bits handed to rt as `u32::MAX`, which rt refuses as
//!   past its own bound of a buffer count. The descriptor's other properties have no field of
//!   rt's: the commands draw with the executing encoder's other render states, whatever the
//!   `inherit*` properties say, as rt documents an M4's commands do. The options are not read: rt keeps the
//!   records in Private memory, which a commit writes the CPU's encodes into. Each of rt's refusals
//!   answers nil, counted under its kind (`rt-refused-gap` for `Gap::IndirectCommandBuffers`, its
//!   kind named in the boot diagnostics, `IndirectCommandBuffers-<kind>`, and in the first line of
//!   each kind): `Extension` where rt runs no commands on the device at all, `CommandTypes` for no
//!   type, a type past Metal's or dispatches beside draws, its lines naming the descriptor's types
//!   in hex (`command types 0x21`; `super::diag::TypedCause`), `DrawsAndMeshDraws` for mesh draws
//!   beside other draws, `MeshStages` for mesh draws on a device without the mesh stages,
//!   `TessellationStages` for patch draws alone on a device whose executions do not run the
//!   tessellation stages (a buffer of other draws too is refused at an execution of patches there),
//!   `BindCount` past 31 vertex, fragment or kernel buffers, and `Capacity` for more commands than the
//!   device runs in one execution. A buffer of mesh draws alone is made, as every Mac measured makes
//!   one, and stays without a draw: the guest's device makes no mesh pipeline state for one
//!   (docs/accuracy-ledger.md). A buffer of no commands is made, as Metal makes one. A
//!   descriptor of a resource index (`setResourceIndex:`) is unbuilt ([`Unbuilt::Icb`]): nil,
//!   counted.
//! - **Its memory.** Its records lie in a block the host took for them where a VM can be suspended
//!   ([`length`]), so that a later process takes them again at their address, and in rt's own
//!   elsewhere. A command's words name buffers by their addresses, and a slot no encode bound by
//!   the address of the device's zeros, which the host has rt take again too.
//! - **What no record holds** of a command rt keeps on the CPU: its own pipeline state, whose
//!   number alone the record has, its barrier and, beside the record's own word of it, the
//!   primitive type its draw names (with a strip's index type). A save reads them, and its vertex
//!   buffers' strides, with a copy of the records ([`kept`]), each state by the guest's id it is
//!   tagged with (`super::fault`), and a load sets them again ([`keep_again`]) ahead of the
//!   records' bytes, whose copy is of a command buffer committed after those calls and so replaces
//!   what they wrote of the records. A command may hold a state its guest let go of, which nothing
//!   makes again, or the number of one, given by a function: that save is refused. Of a dispatch it
//!   is the pipeline state, the buffers' strides, the threadgroup memory lengths, the imageblock's
//!   size, the barrier and the dispatch itself, of which rt keeps the threadgroup's size and
//!   whether its grid ends in a partial one. A save is refused too where a kernel gave a command a
//!   threadgroup memory length it found as it ran, which rt can't read back
//!   (`IndirectCommandBuffers-EncodedSizes`).
//! - **Its answers.** `gpuResourceID` is rt's, the device address of the records' header: the
//!   guest's argument encoder writes it into an argument buffer's `command_buffer` member, and a
//!   shader's encodes reach the records through it. `size` is rt's, the command count asked;
//!   `resourceIndex` is 0 (rt gives the buffer no index); `uniqueIdentifier` is one of the pipeline
//!   states' process-wide count from 1 (`super::pipeline`).
//! - **Its commands** are the GPU's and the CPU's to encode, each a field at a time: what one
//!   leaves unset stays as the other set it. The CPU's encodes (`indirectRenderCommandAtIndex:`,
//!   its commands' setters, draws and `reset`) and its reset of a range (`resetWithRange:`) are
//!   rt's, which the next commit writes into the records ahead of every command buffer committed
//!   after the call. A draw draws the primitive type its call names, the CPU's as a function's, but
//!   a function's indexed draw of a strip, or of a type it finds as it runs, is the translator's
//!   refusal of the function's state. A draw that is refused leaves its command
//!   drawing nothing, not what it drew before. The rest of what is refused leaves the command as it
//!   was: a buffer index past the descriptor's bind count, a value past 32 bits, a nil pipeline
//!   state and one set on a command that inherits the encoder's are Metal's refusals; a pipeline
//!   state made without `supportIndirectCommandBuffers` is rt's gap
//!   (`IndirectCommandBuffers-UnflaggedState`), and so is another state than the command has while
//!   a command buffer that executes or copies it can't run yet
//!   (`IndirectCommandBuffers-StateAfterExecution`), where Metal draws with the state the command
//!   has as the GPU reaches it. One can't that isn't committed, or that waits, itself or behind
//!   another of its queue, for an event's value nothing that can run sets, or for a command buffer
//!   enqueued and not committed. `indirectRenderCommandAtIndex:` of a buffer of dispatches and
//!   `indirectComputeCommandAtIndex:` of one of draws answer nil, Metal's refusal.
//! - **A dispatch's fields** are rt's too (`indirectComputeCommandAtIndex:`): its pipeline state,
//!   buffers with or without a stride, threadgroup memory lengths, imageblock size, stage-in
//!   region, barrier and grid. What an execution makes a pipeline for (all but the buffers, the
//!   region and the counts) is the execution's as it was encoded: a change of it while a command
//!   buffer that executes or copies the command can't run yet is rt's gap
//!   (`IndirectCommandBuffers-StateAfterExecution`). An execution over a range of which a command
//!   held no dispatch yet is recorded at the commit instead, with what each of its commands holds
//!   then, as Metal runs it. What rt would have refused of a command at the call it refuses there,
//!   as the call would have: none of that execution's commands runs, and the rest of the command
//!   buffer does. It is counted, and the command buffer ends in error where the refusal is not
//!   Metal's (`super::command`'s docs, "What a completed handler learns"). A command never encoded,
//!   or reset, dispatches nothing, and so does one whose dispatch was refused.
//! - **Its executions and blits.** A render encoder's executions of draws and a compute encoder's of
//!   dispatches are rt's, of a range the CPU gives and of one a buffer holds (`super::render`,
//!   `super::compute`), and either's of the other kind is Metal's refusal, counted
//!   (`rt-refused-metal`); a blit's reset, optimize and copy between buffers
//!   are rt's ([`copy`]; a copy only between buffers of the same vertex and fragment bind counts
//!   whose commands both inherit the pipeline state or both set theirs, Metal's refusal of
//!   others), and so is a synchronize of the buffer, which records nothing
//!   (`super::blit`); a `useResource:` of it is rt's, the command buffer keeping its records until
//!   it retires (`super::compute`'s `declared`).
//! - **Barriers and strides.** A command's barrier (`setBarrier`, `clearBarrier`) and the attribute
//!   stride it binds a vertex buffer with (`setVertexBuffer:offset:attributeStride:atIndex:`) are
//!   rt's: a command of a barrier draws after what the commands before it wrote, and a layout of
//!   `MTLBufferLayoutStrideDynamic` fetches at the stride. rt runs the commands from a barrier on as
//!   an execution of their own; a stride lies in the command's record. A stride other than
//!   Metal's static one on a buffer made without `supportDynamicAttributeStride` is Metal's
//!   refusal, the slot as it was. While a command buffer that executes or copies the command can't
//!   run yet, another barrier or primitive type of it is rt's gap
//!   (`IndirectCommandBuffers-StateAfterExecution`), and it draws with what it had.
//! - **What functions encode** of a command that rt must know as it encodes an execution: the
//!   primitive types a function's draws name, and the threadgroup sizes of its dispatches. rt gives
//!   them to every buffer the function's encoder declares written (`useResource:usage:`), and runs
//!   the commands once under each it was given, where Metal runs one execution. A function that
//!   encodes dispatches, or draws of another type than triangles, runs in no encoder that declares
//!   no such buffer (`IndirectCommandBuffers-UndeclaredCommands`), but as the next item says. It is
//!   refused too where it brings a type or a size the buffer was never given while an
//!   execution without it may still run (`IndirectCommandBuffers-StateAfterExecution`), and a
//!   threadgroup size a kernel finds as it runs is refused at the execution, for a kernel that
//!   observes its threadgroups (`IndirectCommandBuffers-EncodedSizes`).
//! - **A buffer nothing declares.** Metal takes a buffer that a residency set of the command buffer
//!   or its queue holds as declared, and the guest tells the host of no such buffer. So where rt
//!   refuses a dispatch or draw as its encoder declares none (`UndeclaredCommands`), the encoder
//!   declares each one the guest's process holds then, for writes ([`ProcessCommands`]), and sends
//!   the command again, once. Each may then hold what the function encodes, as if the app had
//!   declared them all. An encoder that declares one buffer and leaves another to a set isn't
//!   refused: the other isn't told of the sizes and types the function encodes, and a command of
//!   one that is new to it runs nothing, or draws as the type it was given.
//! - **Its commands' own pipeline states.** An execution of a buffer made without
//!   `inheritPipelineState` needs no state of the encoder's and leaves it the one it has. rt runs
//!   it as one execution for each run of neighbouring commands of one state, where Metal runs one.
//! - **The states functions give.** A function gives a command its state by the state's
//!   `gpuResourceID` (`set_render_pipeline_state`, `set_compute_pipeline_state`), whose number the
//!   command's record then holds. rt runs an execution of dispatches so given once under each state
//!   they may have. It draws one of draws once it knows which state each has: it parts the pass
//!   there, waits until the GPU has run what comes before, reads the numbers and records the
//!   execution, with one wait for all executions that no write of their commands parts. Metal draws
//!   on. A command whose number no live state has draws nothing. The execution is refused at its
//!   call in a pass rt doesn't part (`IndirectCommandBuffers-ChosenStates`): where one of its draws
//!   read an attachment through a texture, or an attachment has two planes. What rt refuses of a
//!   state it refuses as it records the execution, all of it: a state of other attachment formats
//!   or another sample count than the pass, whose command alone Metal leaves undefined, or one of
//!   more buffer slots than a command carries ("The commands' slots"). The rest of the command
//!   buffer runs and it completes, as after a draw refused at its call, the execution counted
//!   (`rt-draw-execution-dropped`). A function that gives draws their states runs in no encoder
//!   that declares no buffer of draws written (`IndirectCommandBuffers-UndeclaredCommands`), but as
//!   "A buffer nothing declares" says.
//! - **The commands functions copy** (`copy_command`). rt gives the buffers a function's encoder
//!   declares written what the commands of every buffer it declares hold beside their records:
//!   their barriers and primitive types. A copy draws with the state its record names, as a command
//!   the function gave it. An execution of a copied draw of an indexed strip is rt's gap
//!   (`IndirectCommandBuffers-CommandCopies`), and so is the function's draw or dispatch where its
//!   encoder declares no buffer of draws written while a buffer lives whose commands set their
//!   states or ever held a barrier or a draw of another type than triangles
//!   (`IndirectCommandBuffers-UndeclaredCommands`); nothing is encoded of either.
//! - **The commands' slots.** Where the device generates the commands
//!   (`VK_EXT_device_generated_commands`), an execution of a pipeline state carries each buffer
//!   slot its vertex and fragment functions read below the buffer's bind counts as a slot word of
//!   rt's push range, which the two functions share, 256 bytes on every device. A vertex function
//!   reads the slots the range doesn't hold from its command's record, but a fragment function
//!   doesn't know its command: a state with a fragment slot past the range is rt's refusal
//!   (`IndirectCommandBuffers-DrawInput`, `rt-refused-gap`). Each slot word also takes a token of
//!   the device's, and three more (the sequence, the index buffer and the draw), at most its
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
//! - **Unbuilt** ([`Unbuilt::Icb`]), counted: the getters Metal's private interface gives a command,
//!   which answer 0 or nil, rt reading no command back.

use std::ops::Range;
use std::sync::{Arc, OnceLock, Weak};

use metal2vulkan::metal::PrimitiveType;
use metal2vulkan_runtime as rt;

use crate::core::platform::Platform;
use crate::core::platform::icb::{
    IcbComputeCmd, IcbRenderCmd, IndirectCommandBuffer, IndirectComputeCommand,
    IndirectRenderCommand, KeptCommands, KeptCompute, KeptDispatch, KeptDraw, LiveCommands,
    LiveStates,
};
use crate::core::platform::made_again::take_place;
use crate::core::platform::resource::Buffer as _;
use crate::core::platform::types::NsRange;
use crate::core::platform::values::IcbDesc;
use crate::recorder::recorded;

use super::blit::{NIL, Stop, report};
use super::compute::{size, small};
use super::pipeline::next_identifier;
use super::render::{indices, primitive};
use super::unbuilt::{Unbuilt, refuse, rt_refused};
use super::{RtBuffer, RtDevice, RtObj, RtPlatform};

/// The creator's selector.
const MAKE: &str = "newIndirectCommandBufferWithDescriptor:maxCommandCount:options:";

/// `id<MTLIndirectCommandBuffer>` on metal2vulkan-runtime: rt's buffer.
pub struct RtIcb {
    rt: rt::IndirectCommandBuffer,
    unique_identifier: u64,
    /// What a refused execution's first line names of it ([`ExecutionDetail`]).
    detail: ExecutionDetail,
    /// Whether its commands run with the executing encoder's pipeline state.
    inherits_state: bool,
    /// Whether its commands are dispatches.
    dispatches: bool,
}

/// The code of the commands sent again once their encoder declared the buffers of the guest's
/// process ([`ProcessCommands::declared`]).
pub(super) const DECLARED_CODE: &str = "rt-undeclared-commands-declared";

/// The indirect command buffers of the guest process a queue runs for, as its encoders ask for
/// them (the module's docs, "A buffer nothing declares"): none where the queue is the host's own,
/// and once the process went.
#[derive(Clone, Default)]
pub struct ProcessCommands(Arc<OnceLock<Weak<dyn LiveCommands<RtPlatform>>>>);

/// Whether rt refused a dispatch or draw, `stop`, as its encoder declares no buffer its functions
/// may encode commands into.
pub(super) fn undeclared(stop: &Stop) -> bool {
    matches!(
        stop,
        Stop::Rt(rt::Error::Unsupported(rt::Gap::IndirectCommandBuffers {
            kind: rt::IndirectCommandsKind::UndeclaredCommands,
        }))
    )
}

impl ProcessCommands {
    /// The queue's process is the one that holds `commands`; the first alone is kept.
    pub(super) fn set(&self, commands: Weak<dyn LiveCommands<RtPlatform>>) {
        let _ = self.0.set(commands);
    }

    /// `declare`s, for writes, each buffer the process holds, after rt refused `sel` as
    /// [`undeclared`]: whether there is one, so the command is to be sent again. Err: rt's refusal
    /// of a declaration, which would leave that buffer without what the command encodes into it.
    #[cold]
    pub(super) fn declared(
        &self,
        sel: &'static str,
        mut declare: impl FnMut(rt::Resource<'_>, rt::ResourceUsage) -> Result<(), rt::Error>,
    ) -> Result<bool, Stop> {
        let process = self.0.get().and_then(Weak::upgrade);
        let held = process.map_or_else(Vec::new, |process| process.live_commands());
        for icb in &held {
            let resource = rt::Resource::IndirectCommandBuffer(icb.rt());
            declare(resource, rt::ResourceUsage::WRITE)?;
        }
        if held.is_empty() {
            return Ok(false);
        }
        crate::counted_warn!(
            DECLARED_CODE,
            "{sel}: an app's GPU function encodes commands into an indirect command buffer its \
             encoder does not name, as one a residency set holds: each of the app's {} is taken as \
             named",
            held.len()
        );
        Ok(true)
    }
}

/// Whether a buffer of `types` holds dispatches (`MTLIndirectCommandTypeConcurrentDispatch`,
/// `MTLIndirectCommandTypeConcurrentDispatchThreads`).
pub(super) fn of_dispatches(types: rt::IndirectCommandType) -> bool {
    let of = rt::IndirectCommandType::CONCURRENT_DISPATCH
        | rt::IndirectCommandType::CONCURRENT_DISPATCH_THREADS;
    types.bits() & of.bits() != 0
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
    d.support_dynamic_attribute_stride = desc.support_dynamic_attribute_stride;
    d.max_vertex_buffer_bind_count = count(desc.max_vertex_buffer_bind_count);
    d.max_fragment_buffer_bind_count = count(desc.max_fragment_buffer_bind_count);
    d.max_kernel_buffer_bind_count = count(desc.max_kernel_buffer_bind_count);
    d.max_kernel_threadgroup_memory_bind_count =
        count(desc.max_kernel_threadgroup_memory_bind_count);
    d
}

/// The bytes the records of `max_count` commands of `desc` take in a block of the host's (rt's
/// `indirect_command_buffer_size_and_align`); `None` where rt makes no such buffer.
pub(super) fn length(device: &RtDevice, desc: &IcbDesc, max_count: u64) -> Option<u64> {
    if desc.resource_index.is_some() {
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
        refuse(Unbuilt::Icb, MAKE);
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
            dispatches: of_dispatches(d.command_types),
        })),
        Err(error) => {
            rt_refused(MAKE, &error);
            None
        }
    }
}

/// No live states, for the tests of commands that set none.
#[cfg(test)]
pub(super) const NO_STATES: LiveStates<'static, RtPlatform> = LiveStates {
    render: &|_| None,
    compute: &|_| None,
};

/// The commands whose records one copy of a save's reads ([`kept`]): at most 2.7 MiB of them.
const READ_AT_ONCE: u32 = 4096;

/// What a refusal of rt's in [`kept`] is counted and told as.
fn unread(error: rt::Error) -> String {
    rt_refused("copy_indirect_commands_to_buffer", &error);
    if let rt::Error::Unsupported(rt::Gap::IndirectCommandBuffers {
        kind: rt::IndirectCommandsKind::EncodedSizes,
    }) = error
    {
        return "An app holds compute work whose memory its GPU code sized as it ran, which can't \
                be read back to be saved. Quit the app that does so, such as a game, and suspend \
                the VM again"
            .to_owned();
    }
    format!("an app's recorded GPU commands could not be read: {error}")
}

/// What a refusal of rt's in [`keep_again`] is counted and told as.
fn unkept(error: rt::Error) -> String {
    rt_refused("indirectRenderCommandAtIndex:", &error);
    format!("an app's recorded GPU commands could not be set again: {error}")
}

/// What the CPU set of `icb`'s commands that their records don't hold (the module's docs, "What no
/// record holds"), in runs, for a save: read by copies of the records of [`READ_AT_ONCE`] commands
/// each, waited for. `live` answers the guest's live states. Err: why it can't be saved.
pub(super) fn kept(
    device: &RtObj<RtDevice>,
    icb: &RtObj<RtIcb>,
    live: &LiveStates<'_, RtPlatform>,
) -> Result<Vec<KeptCommands>, String> {
    let size = icb.rt.size();
    // A buffer of no commands has no records, and no buffer is of their zero bytes.
    if size == 0 {
        return Ok(Vec::new());
    }
    let length = icb.rt.records_length(size.min(READ_AT_ONCE));
    let bytes = super::buffer::scratch_of_length(device, "newBufferWithLength:options:", length, 0)
        .ok_or("the host has no memory to read an app's recorded GPU commands in")?;
    let queue = device.rt().new_command_queue(1).map_err(unread)?;
    let mut kept: Vec<KeptCommands> = Vec::new();
    let mut first = 0;
    while first < size {
        let end = first.saturating_add(READ_AT_ONCE).min(size);
        let cb = queue.command_buffer().map_err(unread)?;
        let mut blit = cb.blit_command_encoder().map_err(unread)?;
        let records = blit
            .copy_indirect_commands_to_buffer(&icb.rt, first..end, bytes.rt(), 0)
            .map_err(unread)?;
        blit.end_encoding();
        cb.commit().map_err(unread)?;
        cb.wait_until_completed().map_err(unread)?;
        if cb.status() != rt::CommandBufferStatus::Completed {
            return Err(format!(
                "a read of an app's recorded GPU commands ended with {:?}",
                cb.error()
            ));
        }
        let length = usize::try_from(records.length()).map_err(|e| e.to_string())?;
        // SAFETY: a Shared buffer at least as long, whose one writer completed.
        let read = unsafe { std::slice::from_raw_parts(bytes.contents().as_ptr::<u8>(), length) };
        let read: Vec<KeptCommands> = if icb.dispatches {
            (first..end)
                .zip(records.dispatches(read).map_err(unread)?)
                .map(|(command, record)| kept_of_dispatch(command, &record, live))
                .collect::<Result<_, _>>()?
        } else {
            (first..end)
                .zip(records.commands(read).map_err(unread)?)
                .map(|(command, record)| kept_of(command, &record, live))
                .collect::<Result<_, _>>()?
        };
        for one in read {
            let command = one.first;
            match kept.last_mut() {
                Some(run) if run.first.saturating_add(run.count) == command && alike(run, &one) => {
                    run.count = run.count.saturating_add(1);
                }
                _ if sets_nothing(&one) => {}
                _ => kept.push(one),
            }
        }
        first = end;
    }
    Ok(kept)
}

/// Whether the commands of `run` and `one` are set alike.
fn alike(run: &KeptCommands, one: &KeptCommands) -> bool {
    (run.pipeline, run.draw, run.barrier) == (one.pipeline, one.draw, one.barrier)
        && (&run.strides, &run.compute) == (&one.strides, &one.compute)
}

/// Whether `one` says nothing of its command that a new buffer's doesn't.
fn sets_nothing(one: &KeptCommands) -> bool {
    one.pipeline == 0
        && one.draw.is_none()
        && one.strides.is_empty()
        && !one.barrier
        && one.compute.is_none()
}

/// The id of a command's pipeline state, whose tag is `id` where it has one, 0 where it has none:
/// another state may have had the id before the one the guest holds under it, which `lives` tells.
/// Err: the guest let go of the state.
fn state_id(id: Option<u64>, lives: impl FnOnce(u64) -> bool) -> Result<u64, String> {
    let Some(id) = id else {
        return Ok(0);
    };
    if !lives(id) {
        return Err(let_go());
    }
    Ok(id)
}

/// Why a save is refused that has a command of a pipeline state the guest let go of.
fn let_go() -> String {
    "An app holds recorded GPU commands that run with a pipeline it has let go of, which a \
     resumed VM could not make again. Quit the app that runs them, such as a game, and suspend \
     the VM again"
        .to_owned()
}

/// `values`, or none where each is 0.
fn given(values: &[u32]) -> Vec<u32> {
    match values.iter().any(|&value| value != 0) {
        true => values.to_vec(),
        false => Vec::new(),
    }
}

/// [`kept`]'s of command `command`, which `record` reads.
fn kept_of(
    command: u32,
    record: &rt::CommandRecord,
    live: &LiveStates<'_, RtPlatform>,
) -> Result<KeptCommands, String> {
    let state = record.render_pipeline_state.as_ref();
    // A function gave it the number of a state that is gone. It draws nothing, but in the resumed VM
    // another state could have the number.
    if state.is_none() && record.render_pipeline_state_id != 0 {
        return Err(let_go());
    }
    let id = state_id(state.map(rt::RenderPipelineState::tag), |id| {
        (live.render)(id).is_some_and(|live| state.is_some_and(|state| live.rt().is(state)))
    })?;
    let draw = match record.draw {
        Some(rt::RecordedDraw::Primitives { primitive_type, .. }) => Some((primitive_type, None)),
        Some(rt::RecordedDraw::IndexedPrimitives {
            primitive_type,
            index_type,
            ..
        }) => Some((primitive_type, Some(index_type.as_raw()))),
        _ => None,
    };
    let draw = draw.filter(|&(primitive_type, _)| primitive_type != PrimitiveType::Triangle);
    Ok(KeptCommands {
        first: command,
        count: 1,
        pipeline: id,
        draw: draw.map(|(primitive_type, index_type)| KeptDraw {
            primitive_type: primitive_type.as_raw(),
            index_type,
        }),
        strides: given(&record.vertex_strides),
        barrier: record.barrier,
        compute: None,
    })
}

/// The dispatch `recorded` as a save holds it. Err: one of a kind it has no form of.
fn kept_grid(recorded: rt::RecordedDispatch) -> Result<KeptDispatch, String> {
    let (threads, grid, threadgroup) = match recorded {
        rt::RecordedDispatch::Threadgroups {
            threadgroups_per_grid,
            threads_per_threadgroup,
        } => (false, threadgroups_per_grid, threads_per_threadgroup),
        rt::RecordedDispatch::Threads {
            threads_per_grid,
            threads_per_threadgroup,
        } => (true, threads_per_grid, threads_per_threadgroup),
        other => {
            return Err(format!(
                "an app's recorded GPU command dispatches {other:?}, which a save has no form of"
            ));
        }
    };
    Ok(KeptDispatch {
        threads,
        grid,
        threadgroup,
    })
}

/// [`kept`]'s of command `command` of a buffer of dispatches, which `record` reads.
fn kept_of_dispatch(
    command: u32,
    record: &rt::DispatchRecord,
    live: &LiveStates<'_, RtPlatform>,
) -> Result<KeptCommands, String> {
    let state = record.compute_pipeline_state.as_ref();
    // A kernel gave it the number of a state that is gone. It runs nothing, but in the resumed VM
    // another state could have the number.
    if state.is_none() && record.compute_pipeline_state_id != 0 {
        return Err(let_go());
    }
    let id = state_id(state.map(rt::ComputePipelineState::tag), |id| {
        (live.compute)(id).is_some_and(|live| state.is_some_and(|state| live.rt().is(state)))
    })?;
    let compute = KeptCompute {
        dispatch: record.dispatch.map(kept_grid).transpose()?,
        threadgroup_memory: given(&record.threadgroup_memory_lengths),
        imageblock: record.imageblock_size,
    };
    let nothing = KeptCompute {
        dispatch: None,
        threadgroup_memory: Vec::new(),
        imageblock: [1; 2],
    };
    Ok(KeptCommands {
        first: command,
        count: 1,
        pipeline: id,
        draw: None,
        strides: given(&record.kernel_strides),
        barrier: record.barrier,
        compute: (compute != nothing).then_some(compute),
    })
}

/// Sets `kept` of `icb`'s commands again (the module's docs, "What no record holds"). A primitive
/// type is set by a draw of nothing, which the records' bytes replace; a dispatch is its own, as
/// what rt keeps of it depends on its grid. Err: what is refused.
pub(super) fn keep_again(
    device: &RtObj<RtDevice>,
    icb: &RtObj<RtIcb>,
    kept: &[KeptCommands],
    live: &LiveStates<'_, RtPlatform>,
) -> Result<(), String> {
    if icb.dispatches {
        return kept
            .iter()
            .try_for_each(|run| dispatch_again(icb, run, live));
    }
    let refused = |stopped: Stop| match stopped {
        Stop::Rt(error) => unkept(error),
        Stop::Metal(what) => format!("an app's recorded GPU commands name {what}"),
        Stop::Unbuilt(_) | Stop::Skipped => {
            "an app's recorded GPU commands could not be set again".to_owned()
        }
    };
    let indexed = |run: &KeptCommands| run.draw.is_some_and(|draw| draw.index_type.is_some());
    // The indices of a draw of none of them.
    let none = if kept.iter().any(indexed) {
        let made = super::buffer::scratch_of_length(device, "newBufferWithLength:options:", 4, 0);
        Some(made.ok_or("the host has no memory to set an app's recorded GPU commands again")?)
    } else {
        None
    };
    for run in kept {
        let state = match run.pipeline {
            0 => None,
            id => Some((live.render)(id).ok_or_else(|| missing(id))?),
        };
        let draw = match run.draw {
            None => None,
            Some(draw) => {
                let of = primitive(u64::from(draw.primitive_type)).map_err(refused)?;
                Some((of, draw.index_type.map(u64::from).zip(none.as_ref())))
            }
        };
        for index in run.first..run.first.saturating_add(run.count) {
            let command = icb.rt.indirect_render_command(index).map_err(unkept)?;
            if let Some(state) = &state {
                (command.set_render_pipeline_state(state.rt())).map_err(unkept)?;
            }
            match draw {
                None => {}
                Some((of, None)) => command.draw_primitives(of, 0, 0, 0, 0).map_err(unkept)?,
                Some((of, Some((ty, none)))) => {
                    let none = indices(none, 0, ty).map_err(refused)?;
                    (command.draw_indexed_primitives(of, 0, none, 0, 0, 0)).map_err(unkept)?;
                }
            }
            for (slot, &stride) in (0..).zip(&run.strides) {
                if stride != 0 {
                    let stride = u64::from(stride);
                    (command.set_vertex_buffer_with_attribute_stride(None, 0, stride, slot))
                        .map_err(unkept)?;
                }
            }
            if run.barrier {
                command.set_barrier().map_err(unkept)?;
            }
        }
    }
    Ok(())
}

/// What a load ends with where the pipeline state `id` a command sets was not made again.
fn missing(id: u64) -> String {
    format!("pipeline {id:#x} of an app's recorded GPU commands is missing")
}

/// [`keep_again`]'s of the commands of `run`, of `icb`, a buffer of dispatches.
fn dispatch_again(
    icb: &RtObj<RtIcb>,
    run: &KeptCommands,
    live: &LiveStates<'_, RtPlatform>,
) -> Result<(), String> {
    let state = match run.pipeline {
        0 => None,
        id => Some((live.compute)(id).ok_or_else(|| missing(id))?),
    };
    for index in run.first..run.first.saturating_add(run.count) {
        let command = icb.rt.indirect_compute_command(index).map_err(unkept)?;
        if let Some(state) = &state {
            (command.set_compute_pipeline_state(state.rt())).map_err(unkept)?;
        }
        for (slot, &stride) in (0..).zip(&run.strides) {
            if stride != 0 {
                let stride = u64::from(stride);
                (command.set_kernel_buffer_with_attribute_stride(None, 0, stride, slot))
                    .map_err(unkept)?;
            }
        }
        if let Some(compute) = &run.compute {
            for (slot, &length) in (0..).zip(&compute.threadgroup_memory) {
                if length != 0 {
                    (command.set_threadgroup_memory_length(length, slot)).map_err(unkept)?;
                }
            }
            let [width, height] = compute.imageblock;
            if compute.imageblock != [1; 2] {
                command.set_imageblock_size(width, height).map_err(unkept)?;
            }
            match compute.dispatch {
                None => {}
                Some(KeptDispatch {
                    threads,
                    grid,
                    threadgroup,
                }) => if threads {
                    command.concurrent_dispatch_threads(grid, threadgroup)
                } else {
                    command.concurrent_dispatch_threadgroups(grid, threadgroup)
                }
                .map_err(unkept)?,
            }
        }
        if run.barrier {
            command.set_barrier().map_err(unkept)?;
        }
    }
    Ok(())
}

impl IndirectCommandBuffer<RtPlatform> for RtObj<RtIcb> {
    /// rt's: the records' header's device address.
    fn gpu_resource_id(&self) -> u64 {
        crate::recorder::resource_id(self, || self.rt.gpu_resource_id())
    }

    /// rt's command; nil, counted, for an index past the buffer's commands and of a buffer of
    /// draws.
    fn compute_command(
        &self,
        command_index: u64,
    ) -> Option<<RtPlatform as Platform>::IndirectComputeCommand<'_>> {
        let taken = commands(NsRange::new(command_index, 1))
            .and_then(|at| Ok(self.rt.indirect_compute_command(at.start)?));
        match taken {
            Ok(rt) => Some(RtIndirectComputeCommand {
                rt,
                icb: self,
                index: command_index,
            }),
            Err(stopped) => {
                report(COMPUTE_COMMAND, stopped);
                None
            }
        }
    }

    /// rt's command; nil, counted, for an index past the buffer's commands and of a buffer of
    /// dispatches.
    fn render_command(
        &self,
        command_index: u64,
    ) -> Option<<RtPlatform as Platform>::IndirectRenderCommand<'_>> {
        let taken = commands(NsRange::new(command_index, 1))
            .and_then(|at| Ok(self.rt.indirect_render_command(at.start)?));
        match taken {
            Ok(rt) => Some(RtIndirectRenderCommand {
                rt,
                icb: self,
                index: command_index,
            }),
            Err(stopped) => {
                report("indirectRenderCommandAtIndex:", stopped);
                None
            }
        }
    }

    /// rt's; a range past the buffer's commands resets nothing, counted.
    fn reset_with_range(&self, location: u64, length: u64) {
        let range = NsRange::new(location, length);
        recorded!(("resetWithRange:", self, range), || {
            let reset = commands(range).and_then(|range| Ok(self.rt.reset(range)?));
            if let Err(stopped) = reset {
                report("resetWithRange:", stopped);
            }
        })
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
        IcbRenderCmd::ClearBarrier => command.clear_barrier()?,
        IcbRenderCmd::SetBarrier => command.set_barrier()?,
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
            let (buffer, index) = (buffer.map(|b| b.rt()), small(index)?);
            if stride == STRIDE_STATIC || buffer.is_none() {
                command.set_vertex_buffer(buffer, offset, index)?;
            } else {
                command.set_vertex_buffer_with_attribute_stride(buffer, offset, stride, index)?;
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
    fn encode(&self, cmd: IcbRenderCmd<'_, RtPlatform>) {
        recorded!(
            (
                "indirectRenderCommandAtIndex:",
                self.icb,
                self.index,
                crate::recorder::IcbCommands(std::slice::from_ref(&cmd))
            ),
            || {
                let (sel, draws) = (cmd.selector(), draws(&cmd));
                let Err(stopped) = encode(&self.rt, cmd) else {
                    return;
                };
                report(sel, stopped);
                // A refused draw leaves none of the command's earlier ones: a draw of no vertices,
                // which rt has no refusal of.
                let nothing = || (self.rt).draw_primitives(PrimitiveType::Triangle, 0, 0, 0, 0);
                if draws && let Err(error) = nothing() {
                    report(sel, Stop::Rt(error));
                }
            }
        )
    }
}

/// `indirectComputeCommandAtIndex:`.
const COMPUTE_COMMAND: &str = "indirectComputeCommandAtIndex:";

/// `id<MTLIndirectComputeCommand>` on metal2vulkan-runtime: rt's command, which the CPU encodes
/// (the module's docs).
pub struct RtIndirectComputeCommand<'a> {
    rt: rt::IndirectComputeCommand,
    /// The buffer it is a command of, and its index there, which its records name
    /// ([`crate::recorder`]).
    icb: &'a RtObj<RtIcb>,
    index: u64,
}

/// Whether `cmd` is a dispatch.
fn dispatches(cmd: &IcbComputeCmd<'_, RtPlatform>) -> bool {
    matches!(
        cmd,
        IcbComputeCmd::ConcurrentDispatchThreadgroups { .. }
            | IcbComputeCmd::ConcurrentDispatchThreads { .. }
    )
}

/// Encodes `cmd` into `command`: the field it sets, or its dispatch in place of the command's
/// earlier one. What stops it is the caller's to count.
fn encode_compute(
    command: &rt::IndirectComputeCommand,
    cmd: IcbComputeCmd<'_, RtPlatform>,
) -> Result<(), Stop> {
    match cmd {
        IcbComputeCmd::ClearBarrier => command.clear_barrier()?,
        IcbComputeCmd::SetBarrier => command.set_barrier()?,
        IcbComputeCmd::Reset => command.reset(),
        IcbComputeCmd::SetComputePipelineState { pipeline_state } => {
            command.set_compute_pipeline_state(pipeline_state.ok_or(NIL)?.rt())?;
        }
        IcbComputeCmd::SetKernelBuffer {
            buffer,
            offset,
            index,
        } => command.set_kernel_buffer(buffer.map(|b| b.rt()), offset, small(index)?)?,
        IcbComputeCmd::SetKernelBufferAttributeStride {
            buffer,
            offset,
            stride,
            index,
        } => {
            let (buffer, index) = (buffer.map(|b| b.rt()), small(index)?);
            if stride == STRIDE_STATIC || buffer.is_none() {
                command.set_kernel_buffer(buffer, offset, index)?;
            } else {
                command.set_kernel_buffer_with_attribute_stride(buffer, offset, stride, index)?;
            }
        }
        IcbComputeCmd::SetThreadgroupMemoryLength { length, index } => {
            command.set_threadgroup_memory_length(small(length)?, small(index)?)?;
        }
        IcbComputeCmd::SetImageblockWidth { width, height } => {
            command.set_imageblock_size(small(width)?, small(height)?)?;
        }
        IcbComputeCmd::SetStageInRegion { region } => command.set_stage_in_region(rt::Region {
            origin: [
                small(region.origin.x)?,
                small(region.origin.y)?,
                small(region.origin.z)?,
            ],
            size: size(region.size)?,
        }),
        IcbComputeCmd::ConcurrentDispatchThreadgroups {
            threadgroups_per_grid,
            threads_per_threadgroup,
        } => command.concurrent_dispatch_threadgroups(
            size(threadgroups_per_grid)?,
            size(threads_per_threadgroup)?,
        )?,
        IcbComputeCmd::ConcurrentDispatchThreads {
            threads_per_grid,
            threads_per_threadgroup,
        } => command
            .concurrent_dispatch_threads(size(threads_per_grid)?, size(threads_per_threadgroup)?)?,
    }
    Ok(())
}

impl IndirectComputeCommand<RtPlatform> for RtIndirectComputeCommand<'_> {
    /// rt's encode of the field `cmd` sets; what is refused of it is counted, and the module's
    /// docs say what the command holds then.
    fn encode(&self, cmd: IcbComputeCmd<'_, RtPlatform>) {
        recorded!(
            (
                COMPUTE_COMMAND,
                self.icb,
                self.index,
                crate::recorder::IcbCommands(std::slice::from_ref(&cmd))
            ),
            || {
                let (sel, dispatches) = (cmd.selector(), dispatches(&cmd));
                let Err(stopped) = encode_compute(&self.rt, cmd) else {
                    return;
                };
                report(sel, stopped);
                // A refused dispatch leaves none of the command's earlier ones: one of no
                // threadgroups.
                let nothing = || (self.rt).concurrent_dispatch_threadgroups([0; 3], [1; 3]);
                if dispatches && let Err(error) = nothing() {
                    report(sel, Stop::Rt(error));
                }
            }
        )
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
