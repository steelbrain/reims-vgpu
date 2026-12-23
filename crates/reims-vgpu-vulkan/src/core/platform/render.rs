//! Platform trait `RenderEncoder`: every `MTLRenderCommandEncoder` selector core sends (D4).
//!
//! `RenderCmd::selector` names each command's selector. `RenderPipeline`'s own selectors are in
//! `platform/resource.rs`.
//!
//! Conventions (architecture 4.2): a method with arguments, and every encode, returns
//! `RaiseResult<T>`. An object argument is `Option<&P::X>` unless every caller is shown never to
//! pass nil, and the `nil:` line of such a method says why. A C array passed with a count or a
//! range is a slice whose length is that count or `range.length`; its elements are `Option`
//! because they are filled from lookups that return nil. An SPI selector the encoder does not
//! implement raises (`NSInvalidArgumentException`), so every SPI method returns `RaiseResult`.

// One method per selector and one argument per keyword (D4): the patch draws take nine.
#![allow(clippy::too_many_arguments)]

use super::blit::ResourceRef;
use super::types::{
    MtlRegion, MtlScissorRect, MtlSize, MtlViewport, NsRange, VertexAmplificationViewMapping,
};
use super::{Encoded, Handle, Platform};
use crate::core::raise::{OnFault, RaiseResult};

/// A stage of a render pipeline, whose slots of its own a command binds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RenderStage {
    /// The vertex function's.
    Vertex,
    /// The fragment function's.
    Fragment,
    /// A tile render pipeline's.
    Tile,
    /// A mesh render pipeline's object stage.
    Object,
    /// A mesh render pipeline's mesh stage.
    Mesh,
}

/// The selector of the form `set<Stage>`, then `$rest`, of a [`RenderStage`].
macro_rules! by_stage {
    ($stage:expr, $rest:literal) => {
        match $stage {
            RenderStage::Vertex => concat!("setVertex", $rest),
            RenderStage::Fragment => concat!("setFragment", $rest),
            RenderStage::Tile => concat!("setTile", $rest),
            RenderStage::Object => concat!("setObject", $rest),
            RenderStage::Mesh => concat!("setMesh", $rest),
        }
    };
}

/// One `MTLRenderCommandEncoder` command.
///
/// One variant per selector, whose fields are the selector's arguments in order, but for a run of
/// binds or a buffer's offset, one variant for the five stages' selectors, whose first field is
/// the stage, and a draw that gives its vertices and instances itself, one variant for its six
/// forms; [`RenderEncoder::encode`] sends one.
#[derive(Debug)]
#[allow(missing_docs)] // the fields are the selector's arguments
pub enum RenderCmd<'a, P: Platform> {
    /// `barrierAfterQueueStages:beforeStages:` (`MTLCommandEncoder`): the encoder's later
    /// commands, in `before_stages`, run after the queue's work encoded before it, in
    /// `after_queue_stages`. Raw `MTLStages`.
    BarrierAfterQueueStages {
        after_queue_stages: u64,
        before_stages: u64,
    },
    /// `dispatchThreadsPerTile:`
    DispatchThreadsPerTile { threads_per_tile: MtlSize },
    /// `dispatchThreadsPerTile:inRegion:` (SPI)
    /// Undeclared in every header: types from core's send, checked against the runtime
    /// encodings. The region is in pixels: every tile it touches runs a full tile of threads
    /// (measured on the M3 Max, macOS 26.6).
    DispatchThreadsPerTileInRegion {
        threads_per_tile: MtlSize,
        region: MtlRegion,
    },
    /// `dispatchThreadsPerTile:inRegion:withRenderTargetArrayIndex:` (SPI)
    /// Undeclared in every header: types from core's send, checked against the runtime
    /// encodings. The index is `unsigned int` (runtime `I`), and the command record's field is a
    /// `uint32_t`, sent as it is (D41).
    DispatchThreadsPerTileInRegionIndex {
        threads_per_tile: MtlSize,
        region: MtlRegion,
        render_target_array_index: u32,
    },
    /// A draw whose vertices and instances it gives itself: `drawPrimitives:vertexStart:vertexCount:`
    /// or `drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:`, alone, with
    /// `instanceCount:`, or with `instanceCount:` and the bases ([`Draw::selector`]).
    Draw(Draw<'a, P>),
    /// `drawIndexedPatches:patchIndexBuffer:patchIndexBufferOffset:controlPointIndexBuffer:controlPointIndexBufferOffset:indirectBuffer:indirectBufferOffset:`
    /// nil: `control_point_index_buffer`, `indirect_buffer` — never nil: the decoder raises on a
    /// nil indirect or control-point index buffer first.
    /// nil: `patch_index_buffer` is nil when the command's reference is 0 (no lookup is made).
    DrawIndexedPatchesIndirect {
        number_of_patch_control_points: u64,
        patch_index_buffer: Option<&'a P::Buffer>,
        patch_index_buffer_offset: u64,
        control_point_index_buffer: &'a P::Buffer,
        control_point_index_buffer_offset: u64,
        indirect_buffer: &'a P::Buffer,
        indirect_buffer_offset: u64,
    },
    /// `drawIndexedPatches:patchStart:patchCount:patchIndexBuffer:patchIndexBufferOffset:controlPointIndexBuffer:controlPointIndexBufferOffset:instanceCount:baseInstance:`
    /// nil: `control_point_index_buffer` — never nil: the decoder raises on a nil control-point
    /// index buffer first.
    /// nil: `patch_index_buffer` is nil when the command's reference is 0 (no lookup is made).
    DrawIndexedPatches {
        number_of_patch_control_points: u64,
        patch_start: u64,
        patch_count: u64,
        patch_index_buffer: Option<&'a P::Buffer>,
        patch_index_buffer_offset: u64,
        control_point_index_buffer: &'a P::Buffer,
        control_point_index_buffer_offset: u64,
        instance_count: u64,
        base_instance: u64,
    },
    /// `drawIndexedPrimitives:indexType:indexBuffer:indexBufferOffset:indirectBuffer:indirectBufferOffset:`
    /// nil: `index_buffer`, `indirect_buffer` — never nil: the decoder raises on a nil indirect or
    /// index buffer first.
    DrawIndexedPrimitivesIndirect {
        primitive_type: u64,
        index_type: u64,
        index_buffer: &'a P::Buffer,
        index_buffer_offset: u64,
        indirect_buffer: &'a P::Buffer,
        indirect_buffer_offset: u64,
    },
    /// `drawMeshThreadgroups:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:`
    /// The graphics lane's only.
    DrawMeshThreadgroups {
        threadgroups_per_grid: MtlSize,
        threads_per_object_threadgroup: MtlSize,
        threads_per_mesh_threadgroup: MtlSize,
    },
    /// `drawMeshThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:`
    /// nil: `indirect_buffer` — never nil: the graphics lane's decoder raises on a nil indirect
    /// buffer first.
    DrawMeshThreadgroupsIndirect {
        indirect_buffer: &'a P::Buffer,
        indirect_buffer_offset: u64,
        threads_per_object_threadgroup: MtlSize,
        threads_per_mesh_threadgroup: MtlSize,
    },
    /// `drawMeshThreads:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:`
    /// The graphics lane's only.
    DrawMeshThreads {
        threads_per_grid: MtlSize,
        threads_per_object_threadgroup: MtlSize,
        threads_per_mesh_threadgroup: MtlSize,
    },
    /// `drawPatches:patchIndexBuffer:patchIndexBufferOffset:indirectBuffer:indirectBufferOffset:`
    /// nil: `indirect_buffer` — never nil: the decoder raises on a nil indirect buffer first.
    /// nil: `patch_index_buffer` is nil when the command's reference is 0 (no lookup is made).
    DrawPatchesIndirect {
        number_of_patch_control_points: u64,
        patch_index_buffer: Option<&'a P::Buffer>,
        patch_index_buffer_offset: u64,
        indirect_buffer: &'a P::Buffer,
        indirect_buffer_offset: u64,
    },
    /// `drawPatches:patchStart:patchCount:patchIndexBuffer:patchIndexBufferOffset:instanceCount:baseInstance:`
    /// nil: `patch_index_buffer` is nil when the command's reference is 0 (no lookup is made).
    DrawPatches {
        number_of_patch_control_points: u64,
        patch_start: u64,
        patch_count: u64,
        patch_index_buffer: Option<&'a P::Buffer>,
        patch_index_buffer_offset: u64,
        instance_count: u64,
        base_instance: u64,
    },
    /// `drawPrimitives:indirectBuffer:indirectBufferOffset:`
    /// nil: `indirect_buffer` — never nil: the decoder raises first ("indirect draw without an
    /// indirect buffer").
    DrawPrimitivesIndirect {
        primitive_type: u64,
        indirect_buffer: &'a P::Buffer,
        indirect_buffer_offset: u64,
    },
    /// `endEncoding`
    /// aborts: a memoryless attachment stored with a resolve (AGX framebuffer at the end of the
    /// pass: render_pass_memoryless, render_pass_memoryless_stencil_resolve)
    EndEncoding,
    /// `executeCommandsInBuffer:indirectBuffer:indirectBufferOffset:`
    /// nil: `indirect_commandbuffer`, `indirect_range_buffer` — never nil: the decoder raises on
    /// either nil first.
    ExecuteCommandsIndirect {
        indirect_commandbuffer: &'a P::Icb,
        indirect_range_buffer: &'a P::Buffer,
        indirect_buffer_offset: u64,
    },
    /// `executeCommandsInBuffer:withRange:`
    /// nil: `indirect_command_buffer` — never nil: the decoder raises on nil first ("no indirect
    /// command buffer for reference …").
    ExecuteCommandsInBuffer {
        indirect_command_buffer: &'a P::Icb,
        execution_range: NsRange,
    },
    /// `memoryBarrierWithScope:afterStages:beforeStages:`
    MemoryBarrierWithScope { scope: u64, after: u64, before: u64 },
    /// `setAlphaTestReferenceValue:` (SPI)
    SetAlphaTestReferenceValue { reference_value: f32 },
    /// `setBlendColorRed:green:blue:alpha:`
    SetBlendColorRed {
        red: f32,
        green: f32,
        blue: f32,
        alpha: f32,
    },
    /// `setColorResolveTexture:slice:depthPlane:level:yInvert:atIndex:` (SPI)
    SetColorResolveTexture {
        texture: Option<&'a P::Texture>,
        slice: u64,
        depth_plane: u64,
        level: u64,
        y_invert: bool,
        index: u64,
    },
    /// `setColorStoreAction:atIndex:`
    SetColorStoreAction {
        store_action: u64,
        color_attachment_index: u64,
    },
    /// `setColorStoreActionOptions:atIndex:`
    SetColorStoreActionOptions {
        store_action_options: u64,
        color_attachment_index: u64,
    },
    /// `setCullMode:`
    SetCullMode { cull_mode: u64 },
    /// `setDepthBias:slopeScale:clamp:`
    SetDepthBias {
        depth_bias: f32,
        slope_scale: f32,
        clamp: f32,
    },
    /// `setDepthCleared` (SPI)
    SetDepthCleared,
    /// `setDepthClipModeSPI:` (SPI)
    SetDepthClipModeSpi { mode: u64 },
    /// `setDepthResolveTexture:slice:depthPlane:level:yInvert:` (SPI)
    SetDepthResolveTexture {
        texture: Option<&'a P::Texture>,
        slice: u64,
        depth_plane: u64,
        level: u64,
        y_invert: bool,
    },
    /// `setDepthStencilState:`
    SetDepthStencilState {
        depth_stencil_state: Option<&'a P::DepthStencilState>,
    },
    /// `setDepthStoreAction:`
    SetDepthStoreAction { store_action: u64 },
    /// `setDepthStoreActionOptions:`
    SetDepthStoreActionOptions { store_action_options: u64 },
    /// `setFragmentBuffer:offset:atIndex:`
    SetFragmentBuffer {
        buffer: Option<&'a P::Buffer>,
        offset: u64,
        index: u64,
    },
    /// `set<Stage>BufferOffset:atIndex:`
    SetBufferOffset {
        stage: RenderStage,
        offset: u64,
        index: u64,
    },
    /// `set<Stage>Buffers:offsets:withRange:`
    /// `buffers`: its length is `range.length`.
    /// `offsets`: its length is `range.length`.
    SetBuffers {
        stage: RenderStage,
        buffers: &'a [Option<&'a P::Buffer>],
        offsets: &'a [u64],
        range: NsRange,
    },
    /// `set<Stage>SamplerStates:withRange:`
    /// `samplers`: its length is `range.length`.
    SetSamplerStates {
        stage: RenderStage,
        samplers: &'a [Option<&'a P::SamplerState>],
        range: NsRange,
    },
    /// `set<Stage>SamplerStates:lodMinClamps:lodMaxClamps:withRange:`
    /// `samplers`: its length is `range.length`.
    /// `lod_min_clamps`: its length is `range.length`. `lod_max_clamps`: its length is
    /// `range.length`.
    SetSamplerStatesLodClamps {
        stage: RenderStage,
        samplers: &'a [Option<&'a P::SamplerState>],
        lod_min_clamps: &'a [f32],
        lod_max_clamps: &'a [f32],
        range: NsRange,
    },
    /// `set<Stage>Textures:withRange:`
    /// `textures`: its length is `range.length`.
    SetTextures {
        stage: RenderStage,
        textures: &'a [Option<&'a P::Texture>],
        range: NsRange,
    },
    /// `setFragmentTexture:atIndex:`
    SetFragmentTexture {
        texture: Option<&'a P::Texture>,
        index: u64,
    },
    /// `setFrontFacingWinding:`
    SetFrontFacingWinding { front_facing_winding: u64 },
    /// `setLineWidth:` (SPI)
    SetLineWidth { line_width: f32 },
    /// `setObjectThreadgroupMemoryLength:atIndex:`
    SetObjectThreadgroupMemoryLength { length: u64, index: u64 },
    /// `setPointSize:` (SPI)
    SetPointSize { point_size: f32 },
    /// `setPrimitiveRestartEnabled:index:` (SPI)
    SetPrimitiveRestartEnabled { enabled: bool, index: u64 },
    /// `setProvokingVertexMode:` (SPI)
    SetProvokingVertexMode { mode: u64 },
    /// `setRenderPipelineState:`
    SetRenderPipelineState {
        pipeline_state: Option<&'a P::RenderPipeline>,
    },
    /// `setScissorRect:`
    SetScissorRect { rect: MtlScissorRect },
    /// `setScissorRects:count:`
    SetScissorRects { scissor_rects: &'a [MtlScissorRect] },
    /// `setStencilCleared` (SPI)
    SetStencilCleared,
    /// `setStencilFrontReferenceValue:backReferenceValue:`
    SetStencilFrontReferenceValue {
        front_reference_value: u32,
        back_reference_value: u32,
    },
    /// `setStencilResolveTexture:slice:depthPlane:level:yInvert:` (SPI)
    SetStencilResolveTexture {
        texture: Option<&'a P::Texture>,
        slice: u64,
        depth_plane: u64,
        level: u64,
        y_invert: bool,
    },
    /// `setStencilStoreAction:`
    SetStencilStoreAction { store_action: u64 },
    /// `setStencilStoreActionOptions:`
    SetStencilStoreActionOptions { store_action_options: u64 },
    /// `setTessellationFactorBuffer:offset:instanceStride:`
    SetTessellationFactorBuffer {
        buffer: Option<&'a P::Buffer>,
        offset: u64,
        instance_stride: u64,
    },
    /// `setTessellationFactorScale:`
    SetTessellationFactorScale { scale: f32 },
    /// `setThreadgroupMemoryLength:offset:atIndex:`
    SetThreadgroupMemoryLength {
        length: u64,
        offset: u64,
        index: u64,
    },
    /// `setTriangleFillMode:`
    SetTriangleFillMode { fill_mode: u64 },
    /// `setVertexAmplificationCount:viewMappings:`
    SetVertexAmplificationCount {
        view_mappings: &'a [VertexAmplificationViewMapping],
    },
    /// `setVertexAmplificationMode:value:` (SPI)
    SetVertexAmplificationMode { mode: u64, value: u64 },
    /// `setVertexBuffer:offset:atIndex:`
    SetVertexBuffer {
        buffer: Option<&'a P::Buffer>,
        offset: u64,
        index: u64,
    },
    /// `setVertexBufferOffset:attributeStride:atIndex:`
    SetVertexBufferOffsetAttributeStride {
        offset: u64,
        stride: u64,
        index: u64,
    },
    /// `setVertexBuffers:offsets:attributeStrides:withRange:`
    /// `buffers`: its length is `range.length`.
    /// `offsets`: its length is `range.length`. `strides`: its length is `range.length`.
    SetVertexBuffersAttributeStrides {
        buffers: &'a [Option<&'a P::Buffer>],
        offsets: &'a [u64],
        strides: &'a [u64],
        range: NsRange,
    },
    /// `setViewport:`
    SetViewport { viewport: MtlViewport },
    /// `setViewportTransformEnabled:` (SPI)
    SetViewportTransformEnabled { enabled: bool },
    /// `setViewports:count:`
    SetViewports { viewports: &'a [MtlViewport] },
    /// `setVisibilityResultMode:offset:`
    SetVisibilityResultMode { mode: u64, offset: u64 },
    /// `updateFence:afterStages:`
    /// nil: `fence` — never nil: it comes from `getFenceForReferenceNonNull:`, which
    /// throws on nil.
    UpdateFence { fence: &'a P::Fence, stages: u64 },
    /// `useHeaps:count:`
    UseHeaps { heaps: &'a [Option<&'a P::Heap>] },
    /// `useHeaps:count:stages:`
    UseHeapsStages {
        heaps: &'a [Option<&'a P::Heap>],
        stages: u64,
    },
    /// `useResources:count:usage:`
    UseResources {
        resources: &'a [Option<ResourceRef<'a, P>>],
        usage: u64,
    },
    /// `useResources:count:usage:stages:`
    UseResourcesStages {
        resources: &'a [Option<ResourceRef<'a, P>>],
        usage: u64,
        stages: u64,
    },
    /// `waitForFence:beforeStages:`
    /// nil: `fence` — never nil: it comes from `getFenceForReferenceNonNull:`, which
    /// throws on nil.
    WaitForFence { fence: &'a P::Fence, stages: u64 },
}

// Written out: a derive would require `P: Clone`/`P: Copy`. A command borrows what it names, so a
// platform reads what a refusal of it asks after sending it.
impl<P: Platform> Clone for RenderCmd<'_, P> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<P: Platform> Copy for RenderCmd<'_, P> {}

impl<P: Platform> RenderCmd<'_, P> {
    /// The plain draw of `count` vertices from `start`, `drawPrimitives:vertexStart:vertexCount:`.
    pub fn primitives(primitive_type: u64, start: u64, count: u64) -> Self {
        RenderCmd::Draw(Draw {
            primitive_type,
            vertices: Vertices::Run { start, count },
            instances: Instances::One,
        })
    }

    /// The selector this sends.
    pub fn selector(&self) -> &'static str {
        match self {
            Self::BarrierAfterQueueStages { .. } => "barrierAfterQueueStages:beforeStages:",
            Self::DispatchThreadsPerTile { .. } => "dispatchThreadsPerTile:",
            Self::DispatchThreadsPerTileInRegion { .. } => "dispatchThreadsPerTile:inRegion:",
            Self::DispatchThreadsPerTileInRegionIndex { .. } => {
                "dispatchThreadsPerTile:inRegion:withRenderTargetArrayIndex:"
            }
            Self::Draw(draw) => draw.selector(),
            Self::DrawIndexedPatchesIndirect { .. } => {
                "drawIndexedPatches:patchIndexBuffer:patchIndexBufferOffset:controlPointIndexBuffer:controlPointIndexBufferOffset:indirectBuffer:indirectBufferOffset:"
            }
            Self::DrawIndexedPatches { .. } => {
                "drawIndexedPatches:patchStart:patchCount:patchIndexBuffer:patchIndexBufferOffset:controlPointIndexBuffer:controlPointIndexBufferOffset:instanceCount:baseInstance:"
            }
            Self::DrawIndexedPrimitivesIndirect { .. } => {
                "drawIndexedPrimitives:indexType:indexBuffer:indexBufferOffset:indirectBuffer:indirectBufferOffset:"
            }
            Self::DrawMeshThreadgroups { .. } => {
                "drawMeshThreadgroups:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:"
            }
            Self::DrawMeshThreadgroupsIndirect { .. } => {
                "drawMeshThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:"
            }
            Self::DrawMeshThreads { .. } => {
                "drawMeshThreads:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:"
            }
            Self::DrawPatchesIndirect { .. } => {
                "drawPatches:patchIndexBuffer:patchIndexBufferOffset:indirectBuffer:indirectBufferOffset:"
            }
            Self::DrawPatches { .. } => {
                "drawPatches:patchStart:patchCount:patchIndexBuffer:patchIndexBufferOffset:instanceCount:baseInstance:"
            }
            Self::DrawPrimitivesIndirect { .. } => {
                "drawPrimitives:indirectBuffer:indirectBufferOffset:"
            }
            Self::EndEncoding => "endEncoding",
            Self::ExecuteCommandsIndirect { .. } => {
                "executeCommandsInBuffer:indirectBuffer:indirectBufferOffset:"
            }
            Self::ExecuteCommandsInBuffer { .. } => "executeCommandsInBuffer:withRange:",
            Self::MemoryBarrierWithScope { .. } => {
                "memoryBarrierWithScope:afterStages:beforeStages:"
            }
            Self::SetAlphaTestReferenceValue { .. } => "setAlphaTestReferenceValue:",
            Self::SetBlendColorRed { .. } => "setBlendColorRed:green:blue:alpha:",
            Self::SetColorResolveTexture { .. } => {
                "setColorResolveTexture:slice:depthPlane:level:yInvert:atIndex:"
            }
            Self::SetColorStoreAction { .. } => "setColorStoreAction:atIndex:",
            Self::SetColorStoreActionOptions { .. } => "setColorStoreActionOptions:atIndex:",
            Self::SetCullMode { .. } => "setCullMode:",
            Self::SetDepthBias { .. } => "setDepthBias:slopeScale:clamp:",
            Self::SetDepthCleared => "setDepthCleared",
            Self::SetDepthClipModeSpi { .. } => "setDepthClipModeSPI:",
            Self::SetDepthResolveTexture { .. } => {
                "setDepthResolveTexture:slice:depthPlane:level:yInvert:"
            }
            Self::SetDepthStencilState { .. } => "setDepthStencilState:",
            Self::SetDepthStoreAction { .. } => "setDepthStoreAction:",
            Self::SetDepthStoreActionOptions { .. } => "setDepthStoreActionOptions:",
            Self::SetFragmentBuffer { .. } => "setFragmentBuffer:offset:atIndex:",
            Self::SetBufferOffset { stage, .. } => by_stage!(stage, "BufferOffset:atIndex:"),
            Self::SetBuffers { stage, .. } => by_stage!(stage, "Buffers:offsets:withRange:"),
            Self::SetSamplerStates { stage, .. } => by_stage!(stage, "SamplerStates:withRange:"),
            Self::SetSamplerStatesLodClamps { stage, .. } => {
                by_stage!(stage, "SamplerStates:lodMinClamps:lodMaxClamps:withRange:")
            }
            Self::SetTextures { stage, .. } => by_stage!(stage, "Textures:withRange:"),
            Self::SetFragmentTexture { .. } => "setFragmentTexture:atIndex:",
            Self::SetFrontFacingWinding { .. } => "setFrontFacingWinding:",
            Self::SetLineWidth { .. } => "setLineWidth:",
            Self::SetObjectThreadgroupMemoryLength { .. } => {
                "setObjectThreadgroupMemoryLength:atIndex:"
            }
            Self::SetPointSize { .. } => "setPointSize:",
            Self::SetPrimitiveRestartEnabled { .. } => "setPrimitiveRestartEnabled:index:",
            Self::SetProvokingVertexMode { .. } => "setProvokingVertexMode:",
            Self::SetRenderPipelineState { .. } => "setRenderPipelineState:",
            Self::SetScissorRect { .. } => "setScissorRect:",
            Self::SetScissorRects { .. } => "setScissorRects:count:",
            Self::SetStencilCleared => "setStencilCleared",
            Self::SetStencilFrontReferenceValue { .. } => {
                "setStencilFrontReferenceValue:backReferenceValue:"
            }
            Self::SetStencilResolveTexture { .. } => {
                "setStencilResolveTexture:slice:depthPlane:level:yInvert:"
            }
            Self::SetStencilStoreAction { .. } => "setStencilStoreAction:",
            Self::SetStencilStoreActionOptions { .. } => "setStencilStoreActionOptions:",
            Self::SetTessellationFactorBuffer { .. } => {
                "setTessellationFactorBuffer:offset:instanceStride:"
            }
            Self::SetTessellationFactorScale { .. } => "setTessellationFactorScale:",
            Self::SetThreadgroupMemoryLength { .. } => "setThreadgroupMemoryLength:offset:atIndex:",
            Self::SetTriangleFillMode { .. } => "setTriangleFillMode:",
            Self::SetVertexAmplificationCount { .. } => "setVertexAmplificationCount:viewMappings:",
            Self::SetVertexAmplificationMode { .. } => "setVertexAmplificationMode:value:",
            Self::SetVertexBuffer { .. } => "setVertexBuffer:offset:atIndex:",
            Self::SetVertexBufferOffsetAttributeStride { .. } => {
                "setVertexBufferOffset:attributeStride:atIndex:"
            }
            Self::SetVertexBuffersAttributeStrides { .. } => {
                "setVertexBuffers:offsets:attributeStrides:withRange:"
            }
            Self::SetViewport { .. } => "setViewport:",
            Self::SetViewportTransformEnabled { .. } => "setViewportTransformEnabled:",
            Self::SetViewports { .. } => "setViewports:count:",
            Self::SetVisibilityResultMode { .. } => "setVisibilityResultMode:offset:",
            Self::UpdateFence { .. } => "updateFence:afterStages:",
            Self::UseHeaps { .. } => "useHeaps:count:",
            Self::UseHeapsStages { .. } => "useHeaps:count:stages:",
            Self::UseResources { .. } => "useResources:count:usage:",
            Self::UseResourcesStages { .. } => "useResources:count:usage:stages:",
            Self::WaitForFence { .. } => "waitForFence:beforeStages:",
        }
    }
}

/// One entry of a run of commands ([`RenderEncoder::encode_run`]): a [`RenderCmd`] of those a frame
/// is mostly made of, or a vertex buffer's bind with the draw after it. Its object arguments but a
/// binding's are never nil: a command that has nil there goes alone.
#[derive(Debug)]
#[allow(missing_docs)] // the fields are the commands' arguments
pub enum RunCmd<'a, P: Platform> {
    /// Two commands: [`RenderCmd::SetVertexBuffer`], then the draw.
    VertexDraw(VertexDraw<'a, P>),
    /// A draw alone: [`RenderCmd::Draw`].
    Draw(Draw<'a, P>),
    /// [`RenderCmd::SetRenderPipelineState`].
    Pipeline(&'a P::RenderPipeline),
    /// [`RenderCmd::SetVertexBuffer`].
    VertexBuffer {
        buffer: Option<&'a P::Buffer>,
        offset: u64,
        index: u64,
    },
    /// [`RenderCmd::SetBufferOffset`] of the vertex stage.
    VertexBufferOffset { offset: u64, index: u64 },
    /// [`RenderCmd::SetFragmentBuffer`].
    FragmentBuffer {
        buffer: Option<&'a P::Buffer>,
        offset: u64,
        index: u64,
    },
    /// [`RenderCmd::SetBufferOffset`] of the fragment stage.
    FragmentBufferOffset { offset: u64, index: u64 },
    /// [`RenderCmd::SetFragmentTexture`].
    FragmentTexture {
        texture: Option<&'a P::Texture>,
        index: u64,
    },
    /// [`RenderCmd::SetSamplerStates`] of the fragment stage and one sampler, as the guest sends
    /// `setFragmentSamplerState:atIndex:`.
    FragmentSampler {
        sampler: Option<&'a P::SamplerState>,
        index: u64,
    },
    /// [`RenderCmd::SetViewport`].
    Viewport(MtlViewport),
    /// [`RenderCmd::SetScissorRect`].
    ScissorRect(MtlScissorRect),
}

/// How a [`Draw`] says its instances, by the form of the draw that does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(missing_docs)] // the fields are the draw's arguments
pub enum Instances {
    /// The form with no instance count, which draws one.
    One,
    /// The form with an instance count.
    Count(u64),
    /// The form with bases too. A draw of [`Vertices::Run`] has no base vertex: 0 there.
    Based {
        count: u64,
        base_vertex: i64,
        base_instance: u64,
    },
}

impl<P: Platform> Clone for RunCmd<'_, P> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<P: Platform> Copy for RunCmd<'_, P> {}

impl<P: Platform> RunCmd<'_, P> {
    /// Its last command, or the only one.
    pub fn command(&self) -> RenderCmd<'_, P> {
        match *self {
            RunCmd::VertexDraw(ref draw) => draw.primitives(),
            RunCmd::Draw(draw) => RenderCmd::Draw(draw),
            RunCmd::Pipeline(state) => RenderCmd::SetRenderPipelineState {
                pipeline_state: Some(state),
            },
            RunCmd::VertexBuffer {
                buffer,
                offset,
                index,
            } => RenderCmd::SetVertexBuffer {
                buffer,
                offset,
                index,
            },
            RunCmd::VertexBufferOffset { offset, index } => RenderCmd::SetBufferOffset {
                stage: RenderStage::Vertex,
                offset,
                index,
            },
            RunCmd::FragmentBuffer {
                buffer,
                offset,
                index,
            } => RenderCmd::SetFragmentBuffer {
                buffer,
                offset,
                index,
            },
            RunCmd::FragmentBufferOffset { offset, index } => RenderCmd::SetBufferOffset {
                stage: RenderStage::Fragment,
                offset,
                index,
            },
            RunCmd::FragmentTexture { texture, index } => {
                RenderCmd::SetFragmentTexture { texture, index }
            }
            RunCmd::FragmentSampler { ref sampler, index } => RenderCmd::SetSamplerStates {
                stage: RenderStage::Fragment,
                samplers: std::slice::from_ref(sampler),
                range: NsRange {
                    location: index,
                    length: 1,
                },
            },
            RunCmd::Viewport(viewport) => RenderCmd::SetViewport { viewport },
            RunCmd::ScissorRect(rect) => RenderCmd::SetScissorRect { rect },
        }
    }

    /// The command before [`Self::command`], where it is two.
    pub fn first(&self) -> Option<RenderCmd<'_, P>> {
        match self {
            RunCmd::VertexDraw(draw) => Some(draw.vertex_buffer()),
            _ => None,
        }
    }
}

/// A draw of [`RenderCmd::Draw`]: the arguments of the selector its vertices and instances name.
#[derive(Debug)]
#[allow(missing_docs)] // the fields are the draw's arguments
pub struct Draw<'a, P: Platform> {
    pub primitive_type: u64,
    pub vertices: Vertices<'a, P>,
    pub instances: Instances,
}

impl<P: Platform> Clone for Draw<'_, P> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<P: Platform> Copy for Draw<'_, P> {}

impl<P: Platform> Draw<'_, P> {
    /// The selector this sends: the form that names no more than its vertices and instances do.
    pub fn selector(&self) -> &'static str {
        match (self.vertices, self.instances) {
            (Vertices::Run { .. }, Instances::One) => "drawPrimitives:vertexStart:vertexCount:",
            (Vertices::Run { .. }, Instances::Count(_)) => {
                "drawPrimitives:vertexStart:vertexCount:instanceCount:"
            }
            (Vertices::Run { .. }, Instances::Based { .. }) => {
                "drawPrimitives:vertexStart:vertexCount:instanceCount:baseInstance:"
            }
            (Vertices::Indexed { .. }, Instances::One) => {
                "drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:"
            }
            (Vertices::Indexed { .. }, Instances::Count(_)) => {
                "drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:instanceCount:"
            }
            (Vertices::Indexed { .. }, Instances::Based { .. }) => {
                "drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:instanceCount:baseVertex:baseInstance:"
            }
        }
    }
}

/// A draw and the bind before it ([`RunCmd::VertexDraw`]): [`RenderCmd::SetVertexBuffer`] of
/// `buffer`, `offset` and `index`, then the draw of `primitive_type` that `vertices` says.
#[derive(Debug)]
#[allow(missing_docs)] // the fields are the two commands' arguments
pub struct VertexDraw<'a, P: Platform> {
    pub buffer: Option<&'a P::Buffer>,
    pub offset: u64,
    pub index: u64,
    pub primitive_type: u64,
    pub vertices: Vertices<'a, P>,
}

/// The vertices a [`Draw`] draws, by the form of the draw that names them.
#[allow(missing_docs)] // the fields are the draw's arguments
pub enum Vertices<'a, P: Platform> {
    /// `drawPrimitives:`'s: `count` vertices from `start`.
    Run { start: u64, count: u64 },
    /// `drawIndexedPrimitives:`'s: those `count` indices of `buffer` at `offset` name. The decoder
    /// raises for an indexed draw without an index buffer.
    Indexed {
        count: u64,
        index_type: u64,
        buffer: &'a P::Buffer,
        offset: u64,
    },
}

impl<P: Platform> std::fmt::Debug for Vertices<'_, P> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Vertices::Run { start, count } => f
                .debug_struct("Run")
                .field("start", start)
                .field("count", count)
                .finish(),
            Vertices::Indexed {
                count,
                index_type,
                buffer,
                offset,
            } => f
                .debug_struct("Indexed")
                .field("count", count)
                .field("index_type", index_type)
                .field("buffer", &buffer.id())
                .field("offset", offset)
                .finish(),
        }
    }
}

impl<P: Platform> Clone for Vertices<'_, P> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<P: Platform> Copy for Vertices<'_, P> {}

impl<P: Platform> Clone for VertexDraw<'_, P> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<P: Platform> Copy for VertexDraw<'_, P> {}

impl<'a, P: Platform> VertexDraw<'a, P> {
    /// Its `setVertexBuffer:offset:atIndex:`.
    pub fn vertex_buffer(&self) -> RenderCmd<'a, P> {
        RenderCmd::SetVertexBuffer {
            buffer: self.buffer,
            offset: self.offset,
            index: self.index,
        }
    }

    /// Its `drawPrimitives:vertexStart:vertexCount:`, or its
    /// `drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:`.
    pub fn primitives(&self) -> RenderCmd<'a, P> {
        RenderCmd::Draw(Draw {
            primitive_type: self.primitive_type,
            vertices: self.vertices,
            instances: Instances::One,
        })
    }
}

/// [`RenderEncoder::encode_run`] as the trait's default sends them, and the Vulkan platform's
/// where it does not take them its own way: each entry's commands through
/// [`RenderEncoder::encode`], in order, up to the first that raises. Answers recorded where every
/// command was, and refused where the platform refused any of them, the rest still sent.
pub fn encode_each<P: Platform, E: RenderEncoder<P> + ?Sized>(
    enc: &E,
    on: OnFault,
    run: &[RunCmd<'_, P>],
) -> RaiseResult<Encoded> {
    let mut all = Encoded::RECORDED;
    for entry in run {
        for cmd in entry.first().into_iter().chain([entry.command()]) {
            if !enc.encode(on, cmd)?.recorded() {
                all = Encoded::REFUSED;
            }
        }
    }
    Ok(all)
}

/// The render encoder `-renderCommandEncoderWithDescriptor:` answers (`CommandBuffer`).
pub trait RenderEncoder<P: Platform>: Handle {
    /// Sends one [`RenderCmd`], and answers whether the platform recorded it ([`Encoded`]). `on`
    /// says what a raise in a command reached both under a handler and with none (the display's
    /// frame commands and `EndEncoding`) does; the other commands are reached one way only.
    fn encode(&self, on: OnFault, cmd: RenderCmd<'_, P>) -> RaiseResult<Encoded>;
    /// Sends the commands of `run`, one after another, as [`encode_each`] does: each command does
    /// what it does alone, in its order, and the first that raises ends them. Answers recorded
    /// where the platform recorded every command, and refused where it refused any. A platform may
    /// take them its own way, where that is all it does.
    fn encode_run(&self, on: OnFault, run: &[RunCmd<'_, P>]) -> RaiseResult<Encoded> {
        encode_each(self, on, run)
    }
    /// Runs `run`, a run of [`Self::encode`]s this thread sends the encoder one after another,
    /// with nothing else sent it between them. Each command does what it does alone, in its
    /// order; a platform may hold the encoder for the run, so that each command takes less.
    fn encoding<T>(&self, run: impl FnOnce() -> T) -> T
    where
        Self: Sized,
    {
        run()
    }
}
