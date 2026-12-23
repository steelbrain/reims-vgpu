//! The platform traits (architecture 4): `Platform`, `Handle` and `ObjId`.
//!
//! Core is generic over one `P: Platform` (D3). Its associated types name every Metal object kind
//! core touches, so a handle flows into another Metal call with its kind checked at compile time.
//! Two implementations: `reims_vgpu_vulkan::rt_platform::RtPlatform` and
//! `core::testkit::platform::FakePlatform`.

pub mod blit;
pub mod caps;
pub mod command;
pub mod compute;
pub mod descriptor;
pub mod device;
pub mod encoded;
pub mod event;
pub mod function_table;
pub mod host_range;
pub mod icb;
pub mod made_again;
pub mod os;
pub mod rate_map;
pub mod render;
pub mod resource;
pub mod stage;
pub mod texture_contents;
pub mod types;
pub mod values;

use crate::core::raise::OnFault;
pub use crate::core::raise::Raise;
pub use crate::core::raise::RaiseResult;
pub use encoded::Encoded;
pub use event::EventRef;
pub use host_range::HostRange;

use os::vm::HostVm;
use os::{Clock, Threads};
use types::MtlSize;

/// An object's identity: its pointer, for the fake's call log and for core's pointer-equality
/// checks. Name from architecture 4.1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct ObjId(pub u64);

/// A reference-counted platform object. NOT `Clone`: `.clone_ref()` is the one
/// explicit way to take another counted reference, and `Drop` is the release.
pub trait Handle: Send + Sync + 'static {
    /// One more reference to the same object (`[x retain]`, `CFRetain`).
    fn clone_ref(&self) -> Self
    where
        Self: Sized;
    /// The object's identity.
    fn id(&self) -> ObjId;
}

/// The Metal object families plus the non-handle services (architecture 4.1).
///
/// Associated types without a selector core sends to them (`Event`, `Fence`, `Function`,
/// `FunctionHandle`, `DynamicLibrary`, the two shared handles, the address-range array, the event
/// listener) are bounded by `Handle` alone.
pub trait Platform: Sized + Send + Sync + 'static {
    // Metal objects.
    /// `id<MTLDevice>`.
    type Device: device::GpuDevice<Self>;
    /// `id<MTLCommandQueue>`.
    type CommandQueue: command::CommandQueue<Self>;
    /// `id<MTLCommandBuffer>`.
    type CommandBuffer: command::CommandBuffer<Self>;
    /// `id<MTLBlitCommandEncoder>`.
    type BlitEncoder: blit::BlitEncoder<Self>;
    /// `id<MTLComputeCommandEncoder>`.
    type ComputeEncoder: compute::ComputeEncoder<Self>;
    /// `id<MTLRenderCommandEncoder>`.
    type RenderEncoder: render::RenderEncoder<Self>;
    /// `id<MTLBuffer>`.
    type Buffer: resource::Buffer<Self>;
    /// `id<MTLTexture>`.
    type Texture: resource::Texture<Self>;
    /// `id<MTLHeap>`.
    type Heap: resource::Heap<Self>;
    /// `id<MTLSamplerState>`.
    type SamplerState: resource::SamplerState;
    /// `id<MTLDepthStencilState>`.
    type DepthStencilState: resource::DepthStencilState;
    /// `id<MTLFence>`.
    type Fence: Handle;
    /// `id<MTLEvent>`.
    type Event: Handle;
    /// `id<MTLSharedEvent>`.
    type SharedEvent: event::SharedEvent<Self>;
    /// `MTLSharedEventListener *` (the graphics lane's notifications run on one,
    /// [`event::SharedEvent::notify_listener`]).
    type SharedEventListener: Handle;
    /// `MTLSharedTextureHandle *`.
    type SharedTextureHandle: Handle;
    /// `id<MTLLibrary>`.
    type Library: resource::Library<Self>;
    /// `id<MTLFunction>`.
    type Function: Handle;
    /// `id<MTLComputePipelineState>`.
    type ComputePipeline: resource::ComputePipeline<Self>;
    /// `id<MTLFunctionHandle>`: what a compute pipeline state gives of a function it links.
    type FunctionHandle: Handle;
    /// `id<MTLVisibleFunctionTable>`.
    type VisibleFunctionTable: function_table::VisibleFunctionTable<Self>;
    /// `id<MTLDynamicLibrary>`: what a compute pipeline's kernel links
    /// ([`values::DynamicLibrariesDesc`]).
    type DynamicLibrary: Handle;
    /// `id<MTLRenderPipelineState>`.
    type RenderPipeline: resource::RenderPipeline;
    /// `id<MTLRasterizationRateMap>`.
    type RateMap: rate_map::RateMap<Self>;
    /// `id<MTLIndirectCommandBuffer>`.
    type Icb: icb::IndirectCommandBuffer<Self>;
    /// `id<MTLIndirectRenderCommand>`: lent by its buffer for the encodes core sends it, which
    /// keep no reference of their own to it ([`icb::IndirectCommandBuffer::render_command`]).
    type IndirectRenderCommand<'a>: icb::IndirectRenderCommand<Self>
    where
        Self: 'a;
    /// `id<MTLIndirectComputeCommand>`, lent as a render command is.
    type IndirectComputeCommand<'a>: icb::IndirectComputeCommand<Self>
    where
        Self: 'a;

    // The descriptors core keeps as objects (D5): the others are values (`values`).
    /// `MTLTextureDescriptor *`.
    type TextureDescriptor: descriptor::TextureDescriptor<Self>;
    /// `MTLRenderPassDescriptor *`.
    type RenderPassDescriptor: descriptor::RenderPassDescriptor<Self>;
    /// `MTLRasterizationRateMapDescriptor *`.
    type RateMapDescriptor: rate_map::RateMapDescriptor<Self>;
    /// `MTLRasterizationRateLayerDescriptor *`.
    type RateMapLayerDescriptor: rate_map::RateMapLayerDescriptor;

    // Non-Metal handles.
    /// Time and timed waits (not object safe: its waits are generic).
    type Clock: Clock;
    /// No Metal counterpart: the key of what a compute dispatch runs, as its compute state
    /// answers it ([`resource::ComputePipeline::dispatch_variant`]). Two keys a device's states
    /// answer are equal exactly where their dispatches run one pipeline the device made, whichever
    /// of its states they are of; a key once answered names no other pipeline later, even once
    /// its own is gone, so one memo of keys serves every state of a device.
    type DispatchVariant: Copy + Eq + std::hash::Hash + std::fmt::Debug + Send + Sync + 'static;

    // Class methods, one per class core instantiates.
    /// sel: new — (`[MTLRenderPassDescriptor new]`, +1).
    fn new_render_pass_descriptor(&self) -> Self::RenderPassDescriptor;
    /// sel: new — (`MTLSharedEventListener`: the graphics lane's, which its notifications run
    /// on).
    fn new_shared_event_listener(&self) -> Self::SharedEventListener;
    /// sel: renderPassDescriptor — (`+[MTLRenderPassDescriptor
    /// renderPassDescriptor]`, autoreleased).
    fn render_pass_descriptor(&self) -> Self::RenderPassDescriptor;
    /// sel: texture2DDescriptorWithPixelFormat:width:height:mipmapped:
    /// (autoreleased).
    /// Reached both under a handler and with none: `on` says which this call is.
    fn texture_2d_descriptor(
        &self,
        on: OnFault,
        pixel_format: u64,
        width: u64,
        height: u64,
        mipmapped: bool,
    ) -> RaiseResult<Self::TextureDescriptor>;
    /// sel: initWithSampleCount:
    /// (`[[MTLRasterizationRateLayerDescriptor alloc] initWithSampleCount:]`). The sample storage
    /// is filled in place afterwards, through the layer's own methods. Nil is Metal's answer for
    /// guest-controlled counts it refuses (measured on macOS 26.7: `{0,0,0}` and `{~0,~0,0}` give
    /// nil, `{100000,100000,0}` an object); core checks it at both sites (returns "Failed to create
    /// layer descriptor", throws).
    /// Reached both under a handler and with none: `on` says which this call is.
    fn new_rate_map_layer(
        &self,
        on: OnFault,
        sample_count: MtlSize,
    ) -> RaiseResult<Option<Self::RateMapLayerDescriptor>>;

    // Made descriptors and devices, from values.
    /// A texture descriptor made from `desc`: a new descriptor with the value's setters sent in
    /// [`values::TextureDesc`]'s order (`setPixelFormat:` with the raw value, so a pixel format
    /// Metal refuses aborts here).
    fn texture_descriptor(&self, desc: &values::TextureDesc) -> Self::TextureDescriptor;
    /// A rasterization-rate-map descriptor made from `desc`; its layers are set on it after.
    fn rate_map_descriptor(&self, desc: &values::RateMapDesc) -> Self::RateMapDescriptor;
    /// The device with `registry_id` (+1), or `None`: in one process, the instance the host's own
    /// device is.
    fn open_device(&self, registry_id: u64) -> Option<Self::Device>;

    // Services.
    /// Mach VM.
    fn vm(&self) -> &dyn HostVm;
    /// Time.
    fn clock(&self) -> &Self::Clock;
    /// Every OS thread core creates (D35).
    fn threads(&self) -> &dyn Threads;

    // The process's exit.
    /// No Metal counterpart: stops what the platform runs on its GPU devices, its threads and
    /// their GPU work, for a process about to exit, and answers whether it may then call `exit`.
    /// Every wait is bounded by `bound`, and nothing is freed. Called on the thread that then
    /// exits the process, as the last of the platform's calls but those of that exit. True where
    /// the exit's handlers may run: everything stopped in time, and no GPU device of a runtime
    /// that supports no `exit` with a device live is live. False otherwise, so the process ends
    /// with `_exit`, running no exit handler, the driver's included (on NVIDIA's driver an exit
    /// with a device live can end in `SIGSEGV` in the driver's exit handler). The caller keeps
    /// the first answer, and makes no later call.
    fn quiesce(&self, bound: std::time::Duration) -> bool;
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Obj(u64);

    impl Handle for Obj {
        fn clone_ref(&self) -> Self {
            Obj(self.0)
        }
        fn id(&self) -> ObjId {
            ObjId(self.0)
        }
    }

    /// A handle's clone names the same object
    #[test]
    fn handle_clone_ref_keeps_identity() {
        let o = Obj(9);
        assert_eq!(o.clone_ref().id(), o.id());
        assert_eq!(ObjId::default(), ObjId(0));
    }
}
