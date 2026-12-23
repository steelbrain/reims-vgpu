//! Platform traits for indirect command buffers: `IndirectCommandBuffer`, `IndirectRenderCommand`
//! and `IndirectComputeCommand`.
//!
//! Conventions (architecture 4.2): one method per selector core sends; each doc line is
//! `sel: <selector> [SPI]`. Integer widths
//! follow the runtime's encodings (D41), as `method_getTypeEncoding` reads them on the AGX
//! classes (macOS 26.7), where a declaration in the headers differs. Methods with arguments,
//! creators and actions return `RaiseResult<T>`; zero-argument property getters and descriptor
//! property setters do not (a platform dies at their send on a raise). A handle argument core can
//! pass as nil is `Option<&P::X>`; one it never passes as nil is `&P::X`.

use super::types::{MtlRegion, MtlSize};
use super::{Handle, Platform};
use crate::core::raise::RaiseResult;

/// `MTLIndirectCommandBuffer` (with `MTLIndirectCommandBufferSPI`).
pub trait IndirectCommandBuffer<P: Platform>: Handle {
    /// sel: gpuResourceID
    /// `MTLResourceID._impl` (runtime `{MTLResourceID=Q}`).
    fn gpu_resource_id(&self) -> u64;
    /// sel: indirectComputeCommandAtIndex:
    /// As [`render_command`](Self::render_command), a compute command.
    fn compute_command(
        &self,
        command_index: u64,
    ) -> RaiseResult<Option<P::IndirectComputeCommand<'_>>>;
    /// sel: indirectRenderCommandAtIndex:
    /// The command, lent for as long as the buffer is: core takes one for the encodes it sends
    /// it and lets it go, keeping no reference of its own, so the platform need make no object
    /// that outlives them.
    fn render_command(
        &self,
        command_index: u64,
    ) -> RaiseResult<Option<P::IndirectRenderCommand<'_>>>;
    /// sel: indirectRenderCommandAtIndex:, then each of `cmds`'s
    /// The command at `command_index`, taken as [`render_command`](Self::render_command) takes
    /// it, and `cmds` sent to it in turn, each as [`IndirectRenderCommand::encode`] sends it and
    /// taken from `cmds` only once the one before it was sent: the fields core has of one command,
    /// which a platform may send in one call. `Ok(false)` where the take answers no command,
    /// nothing taken from `cmds`. The take's raise, or the first send's that raises, stops it,
    /// answered: the sends before it stay made, and the commands after it are not taken. So a
    /// raise or a death is the take's where `cmds` has handed out none, and otherwise the send's
    /// of the last it handed out. Inlined always, so that a command the caller makes as it is
    /// taken is built where its send takes it.
    #[inline(always)]
    fn encode_render_command<'c>(
        &self,
        command_index: u64,
        cmds: impl Iterator<Item = IcbRenderCmd<'c, P>>,
    ) -> RaiseResult<bool>
    where
        P: 'c,
    {
        let Some(c) = self.render_command(command_index)? else {
            return Ok(false);
        };
        for cmd in cmds {
            c.encode(cmd)?;
        }
        Ok(true)
    }
    /// sel: indirectComputeCommandAtIndex:, then each of `cmds`'s
    /// As [`encode_render_command`](Self::encode_render_command), a compute command's.
    #[inline(always)]
    fn encode_compute_command<'c>(
        &self,
        command_index: u64,
        cmds: impl Iterator<Item = IcbComputeCmd<'c, P>>,
    ) -> RaiseResult<bool>
    where
        P: 'c,
    {
        let Some(c) = self.compute_command(command_index)? else {
            return Ok(false);
        };
        for cmd in cmds {
            c.encode(cmd)?;
        }
        Ok(true)
    }
    /// sel: resetWithRange:
    /// Commands `location..location + length`, inside the size, as a fresh buffer's: one call
    /// for the range, whose cost is the platform's for the commands it clears. Only the graphics
    /// lane sends it, for its guest's `resetWithRange:`.
    fn reset_with_range(&self, location: u64, length: u64) -> RaiseResult<()>;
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
/// `MTLIndirectRenderCommand` (with `MTLIndirectRenderCommandSPI`, the name
/// `PGResourceManager::getRenderCommandBuffers`'s mangling gives).
pub trait IndirectRenderCommand<P: Platform> {
    /// Sends one [`IcbRenderCmd`].
    fn encode(&self, cmd: IcbRenderCmd<'_, P>) -> RaiseResult<()>;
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
/// `MTLIndirectComputeCommand` (with `MTLIndirectComputeCommandSPI`, the name
/// `PGResourceManager::getComputeCommandBuffers`'s mangling gives).
pub trait IndirectComputeCommand<P: Platform> {
    /// Sends one [`IcbComputeCmd`].
    fn encode(&self, cmd: IcbComputeCmd<'_, P>) -> RaiseResult<()>;
}
