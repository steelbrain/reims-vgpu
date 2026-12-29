//! Platform traits for indirect command buffers: `IndirectCommandBuffer`, `IndirectRenderCommand`
//! and `IndirectComputeCommand`.
//!
//! Conventions (architecture 4.2): one method per selector core sends; each doc line is
//! `sel: <selector> [SPI]`. Integer widths
//! follow the runtime's encodings (D41), as `method_getTypeEncoding` reads them on the AGX
//! classes (macOS 26.7), where a declaration in the headers differs. A platform dies at a send Metal
//! raises at. A handle argument core can pass as nil is `Option<&P::X>`; one it never passes as nil
//! is `&P::X`.

use super::types::{MtlRegion, MtlSize};
use super::{Handle, Platform};

/// What the CPU set of `count` neighbouring commands of an indirect command buffer from `first`,
/// each the same, that the bytes of the buffer's block don't hold: a save keeps it beside them
/// ([`GpuDevice::kept_commands`](super::device::GpuDevice::kept_commands)).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeptCommands {
    /// The first command.
    pub first: u32,
    /// The commands.
    pub count: u32,
    /// The guest's id of the pipeline state each sets, a compute one of a buffer of dispatches; 0
    /// where it sets none.
    pub pipeline: u64,
    /// What each one's draw assembles, where that is no list of triangles.
    pub draw: Option<KeptDraw>,
    /// The strides its vertex buffers, or a dispatch's kernel buffers, were bound with, by index;
    /// empty where each is 0.
    pub strides: Vec<u32>,
    /// Whether each has a barrier.
    pub barrier: bool,
    /// What else a command of a buffer of dispatches was given; `None` of one given nothing, and of
    /// a draw.
    pub compute: Option<KeptCompute>,
}

/// What a command of a buffer of dispatches was given that its bytes don't hold
/// ([`KeptCommands::compute`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeptCompute {
    /// Its dispatch; `None` where it has none.
    pub dispatch: Option<KeptDispatch>,
    /// Its threadgroup memory lengths, by index; empty where each is 0.
    pub threadgroup_memory: Vec<u32>,
    /// Its imageblock's width and height.
    pub imageblock: [u32; 2],
}

/// A command's dispatch ([`KeptCompute::dispatch`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeptDispatch {
    /// Whether `grid` counts threads, and not threadgroups.
    pub threads: bool,
    /// The grid.
    pub grid: [u32; 3],
    /// The threads of a threadgroup.
    pub threadgroup: [u32; 3],
}

/// No Metal counterpart: the indirect command buffers a guest process holds, which its command
/// queues are told of ([`CommandQueue::runs_for`](super::command::CommandQueue::runs_for)). A
/// residency set makes one resident with nothing an encoder is sent of it, so the platform asks
/// here which its functions may encode commands into.
pub trait LiveCommands<P: Platform>: Send + Sync {
    /// Each one the process holds now, a reference of its own.
    fn live_commands(&self) -> Vec<P::Icb>;
}

/// The guest's live pipeline states by their ids, which a save finds a command's state among and a
/// load gives it again from.
pub struct LiveStates<'a, P: Platform> {
    /// The render pipeline state of an id.
    pub render: &'a dyn Fn(u64) -> Option<P::RenderPipeline>,
    /// The compute pipeline state of an id.
    pub compute: &'a dyn Fn(u64) -> Option<P::ComputePipeline>,
}

/// What a command's draw assembles ([`KeptCommands::draw`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeptDraw {
    /// The draw's `MTLPrimitiveType`.
    pub primitive_type: u32,
    /// An indexed draw's `MTLIndexType`.
    pub index_type: Option<u32>,
}

/// `MTLIndirectCommandBuffer` (with `MTLIndirectCommandBufferSPI`).
pub trait IndirectCommandBuffer<P: Platform>: Handle {
    /// sel: gpuResourceID
    /// `MTLResourceID._impl` (runtime `{MTLResourceID=Q}`).
    fn gpu_resource_id(&self) -> u64;
    /// sel: indirectComputeCommandAtIndex:
    /// As [`render_command`](Self::render_command), a compute command.
    fn compute_command(&self, command_index: u64) -> Option<P::IndirectComputeCommand<'_>>;
    /// sel: indirectRenderCommandAtIndex:
    /// The command, lent for as long as the buffer is: core takes one for the encodes it sends
    /// it and lets it go, keeping no reference of its own, so the platform need make no object
    /// that outlives them.
    fn render_command(&self, command_index: u64) -> Option<P::IndirectRenderCommand<'_>>;
    /// sel: indirectRenderCommandAtIndex:, then each of `cmds`'s
    /// The command at `command_index`, taken as [`render_command`](Self::render_command) takes
    /// it, and `cmds` sent to it in turn, each as [`IndirectRenderCommand::encode`] sends it and
    /// taken from `cmds` only once the one before it was sent: the fields core has of one command,
    /// which a platform may send in one call. False where the take answers no command, nothing
    /// taken from `cmds`. A death stops it: the sends before it stay made, and the commands after
    /// it are not taken. So a death is the take's where `cmds` has handed out none, and otherwise
    /// the send's of the last it handed out. Inlined always, so that a command the caller makes as
    /// it is taken is built where its send takes it.
    #[inline(always)]
    fn encode_render_command<'c>(
        &self,
        command_index: u64,
        cmds: impl Iterator<Item = IcbRenderCmd<'c, P>>,
    ) -> bool
    where
        P: 'c,
    {
        let Some(c) = self.render_command(command_index) else {
            return false;
        };
        for cmd in cmds {
            c.encode(cmd);
        }
        true
    }
    /// sel: indirectComputeCommandAtIndex:, then each of `cmds`'s
    /// As [`encode_render_command`](Self::encode_render_command), a compute command's.
    #[inline(always)]
    fn encode_compute_command<'c>(
        &self,
        command_index: u64,
        cmds: impl Iterator<Item = IcbComputeCmd<'c, P>>,
    ) -> bool
    where
        P: 'c,
    {
        let Some(c) = self.compute_command(command_index) else {
            return false;
        };
        for cmd in cmds {
            c.encode(cmd);
        }
        true
    }
    /// sel: resetWithRange:
    /// Commands `location..location + length`, inside the size, as a fresh buffer's: one call
    /// for the range, whose cost is the platform's for the commands it clears. Only the graphics
    /// lane sends it, for its guest's `resetWithRange:`.
    fn reset_with_range(&self, location: u64, length: u64);
    /// sel: resourceIndex SPI
    fn resource_index(&self) -> u64;
    /// sel: size
    fn size(&self) -> u64;
    /// sel: uniqueIdentifier SPI
    /// Undeclared in the headers: core sends it to an `id`, which clang binds to a `- (uint64_t)`
    /// declaration of another protocol. The runtime encoding is `Q16@0:8` (measured on the AGX
    /// class, macOS 26.7).
    fn unique_identifier(&self) -> u64;
}

/// One `MTLIndirectRenderCommand` command.
///
/// One variant per selector, whose fields are the selector's arguments in order;
/// [`IndirectRenderCommand::encode`] sends one.
#[derive(Debug)]
#[allow(missing_docs)] // the fields are the selector's arguments
pub enum IcbRenderCmd<'a, P: Platform> {
    /// `clearBarrier`
    ClearBarrier,
    /// `drawIndexedPatches:patchStart:patchCount:patchIndexBuffer:patchIndexBufferOffset:controlPointIndexBuffer:controlPointIndexBufferOffset:instanceCount:baseInstance:tessellationFactorBuffer:tessellationFactorBufferOffset:tessellationFactorBufferInstanceStride:`
    DrawIndexedPatches {
        number_of_patch_control_points: u64,
        patch_start: u64,
        patch_count: u64,
        patch_index_buffer: Option<&'a P::Buffer>,
        patch_index_buffer_offset: u64,
        control_point_index_buffer: Option<&'a P::Buffer>,
        control_point_index_buffer_offset: u64,
        instance_count: u64,
        base_instance: u64,
        buffer: Option<&'a P::Buffer>,
        offset: u64,
        instance_stride: u64,
    },
    /// `drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:instanceCount:baseVertex:baseInstance:`
    /// `baseVertex` is `NSInteger`.
    DrawIndexedPrimitives {
        primitive_type: u64,
        index_count: u64,
        index_type: u64,
        index_buffer: Option<&'a P::Buffer>,
        index_buffer_offset: u64,
        instance_count: u64,
        base_vertex: i64,
        base_instance: u64,
    },
    /// `drawPatches:patchStart:patchCount:patchIndexBuffer:patchIndexBufferOffset:instanceCount:baseInstance:tessellationFactorBuffer:tessellationFactorBufferOffset:tessellationFactorBufferInstanceStride:`
    DrawPatches {
        number_of_patch_control_points: u64,
        patch_start: u64,
        patch_count: u64,
        patch_index_buffer: Option<&'a P::Buffer>,
        patch_index_buffer_offset: u64,
        instance_count: u64,
        base_instance: u64,
        buffer: Option<&'a P::Buffer>,
        offset: u64,
        instance_stride: u64,
    },
    /// `drawPrimitives:vertexStart:vertexCount:instanceCount:baseInstance:`
    DrawPrimitives {
        primitive_type: u64,
        vertex_start: u64,
        vertex_count: u64,
        instance_count: u64,
        base_instance: u64,
    },
    /// `reset`
    Reset,
    /// `setBarrier`
    SetBarrier,
    /// `setFragmentBuffer:offset:atIndex:`
    SetFragmentBuffer {
        buffer: Option<&'a P::Buffer>,
        offset: u64,
        index: u64,
    },
    /// `setRenderPipelineState:`
    SetRenderPipelineState {
        pipeline_state: Option<&'a P::RenderPipeline>,
    },
    /// `setVertexBuffer:offset:atIndex:`
    SetVertexBuffer {
        buffer: Option<&'a P::Buffer>,
        offset: u64,
        index: u64,
    },
    /// `setVertexBuffer:offset:attributeStride:atIndex:`
    SetVertexBufferAttributeStride {
        buffer: Option<&'a P::Buffer>,
        offset: u64,
        stride: u64,
        index: u64,
    },
}

impl<P: Platform> IcbRenderCmd<'_, P> {
    /// The selector this sends.
    pub fn selector(&self) -> &'static str {
        match self {
            Self::ClearBarrier => "clearBarrier",
            Self::DrawIndexedPatches { .. } => {
                "drawIndexedPatches:patchStart:patchCount:patchIndexBuffer:patchIndexBufferOffset:controlPointIndexBuffer:controlPointIndexBufferOffset:instanceCount:baseInstance:tessellationFactorBuffer:tessellationFactorBufferOffset:tessellationFactorBufferInstanceStride:"
            }
            Self::DrawIndexedPrimitives { .. } => {
                "drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:instanceCount:baseVertex:baseInstance:"
            }
            Self::DrawPatches { .. } => {
                "drawPatches:patchStart:patchCount:patchIndexBuffer:patchIndexBufferOffset:instanceCount:baseInstance:tessellationFactorBuffer:tessellationFactorBufferOffset:tessellationFactorBufferInstanceStride:"
            }
            Self::DrawPrimitives { .. } => {
                "drawPrimitives:vertexStart:vertexCount:instanceCount:baseInstance:"
            }
            Self::Reset => "reset",
            Self::SetBarrier => "setBarrier",
            Self::SetFragmentBuffer { .. } => "setFragmentBuffer:offset:atIndex:",
            Self::SetRenderPipelineState { .. } => "setRenderPipelineState:",
            Self::SetVertexBuffer { .. } => "setVertexBuffer:offset:atIndex:",
            Self::SetVertexBufferAttributeStride { .. } => {
                "setVertexBuffer:offset:attributeStride:atIndex:"
            }
        }
    }
}
/// `MTLIndirectRenderCommand` (with `MTLIndirectRenderCommandSPI`).
pub trait IndirectRenderCommand<P: Platform> {
    /// Sends one [`IcbRenderCmd`].
    fn encode(&self, cmd: IcbRenderCmd<'_, P>);
}

/// One `MTLIndirectComputeCommand` command.
///
/// One variant per selector, whose fields are the selector's arguments in order;
/// [`IndirectComputeCommand::encode`] sends one.
#[derive(Debug)]
#[allow(missing_docs)] // the fields are the selector's arguments
pub enum IcbComputeCmd<'a, P: Platform> {
    /// `clearBarrier`
    ClearBarrier,
    /// `concurrentDispatchThreadgroups:threadsPerThreadgroup:`
    ConcurrentDispatchThreadgroups {
        threadgroups_per_grid: MtlSize,
        threads_per_threadgroup: MtlSize,
    },
    /// `concurrentDispatchThreads:threadsPerThreadgroup:`
    ConcurrentDispatchThreads {
        threads_per_grid: MtlSize,
        threads_per_threadgroup: MtlSize,
    },
    /// `reset`
    Reset,
    /// `setBarrier`
    SetBarrier,
    /// `setComputePipelineState:`
    SetComputePipelineState {
        pipeline_state: Option<&'a P::ComputePipeline>,
    },
    /// `setImageblockWidth:height:`
    SetImageblockWidth { width: u64, height: u64 },
    /// `setKernelBuffer:offset:atIndex:`
    SetKernelBuffer {
        buffer: Option<&'a P::Buffer>,
        offset: u64,
        index: u64,
    },
    /// `setKernelBuffer:offset:attributeStride:atIndex:`
    SetKernelBufferAttributeStride {
        buffer: Option<&'a P::Buffer>,
        offset: u64,
        stride: u64,
        index: u64,
    },
    /// `setStageInRegion:`
    SetStageInRegion { region: MtlRegion },
    /// `setThreadgroupMemoryLength:atIndex:`
    SetThreadgroupMemoryLength { length: u64, index: u64 },
}

impl<P: Platform> IcbComputeCmd<'_, P> {
    /// The selector this sends.
    pub fn selector(&self) -> &'static str {
        match self {
            Self::ClearBarrier => "clearBarrier",
            Self::ConcurrentDispatchThreadgroups { .. } => {
                "concurrentDispatchThreadgroups:threadsPerThreadgroup:"
            }
            Self::ConcurrentDispatchThreads { .. } => {
                "concurrentDispatchThreads:threadsPerThreadgroup:"
            }
            Self::Reset => "reset",
            Self::SetBarrier => "setBarrier",
            Self::SetComputePipelineState { .. } => "setComputePipelineState:",
            Self::SetImageblockWidth { .. } => "setImageblockWidth:height:",
            Self::SetKernelBuffer { .. } => "setKernelBuffer:offset:atIndex:",
            Self::SetKernelBufferAttributeStride { .. } => {
                "setKernelBuffer:offset:attributeStride:atIndex:"
            }
            Self::SetStageInRegion { .. } => "setStageInRegion:",
            Self::SetThreadgroupMemoryLength { .. } => "setThreadgroupMemoryLength:atIndex:",
        }
    }
}
/// `MTLIndirectComputeCommand` (with `MTLIndirectComputeCommandSPI`).
pub trait IndirectComputeCommand<P: Platform> {
    /// Sends one [`IcbComputeCmd`].
    fn encode(&self, cmd: IcbComputeCmd<'_, P>);
}
