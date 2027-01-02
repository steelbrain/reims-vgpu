//! What the checks do their work with ([`Gpu`]): the device a VM's work runs on, a queue of the
//! check's own and its shaders, and the few calls each check is made of. Each refusal is a
//! sentence, which the check's line gives.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

use reims_vgpu_vulkan::RtPlatform;
use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::blit::{BlitCmd, BlitEncoder as _, ResourceRef};
use reims_vgpu_vulkan::core::platform::command::{CommandBuffer as _, CommandQueue as _};
use reims_vgpu_vulkan::core::platform::compute::{ComputeCmd, ComputeEncoder as _};
use reims_vgpu_vulkan::core::platform::device::{GpuDevice as _, Owner};
use reims_vgpu_vulkan::core::platform::render::{RenderCmd, RenderEncoder as _};
use reims_vgpu_vulkan::core::platform::resource::{Buffer as _, Library as _, Texture as _};
use reims_vgpu_vulkan::core::platform::types::{CommandBufferStatus, MtlOrigin, MtlSize, NsRange};
use reims_vgpu_vulkan::core::platform::values::{
    ComputePassDesc, FullRenderPipelineDesc, RenderFields, RenderPassDesc, TextureDesc,
};

use super::super::decode::GraphicsVideo;
use super::NoWords;
use crate::platform::ApiPlatform as _;

pub(super) type Buffer = <RtPlatform as Platform>::Buffer;
pub(super) type Texture = <RtPlatform as Platform>::Texture;
pub(super) type CommandBuffer = <RtPlatform as Platform>::CommandBuffer;
pub(super) type ComputeEncoder = <RtPlatform as Platform>::ComputeEncoder;
pub(super) type RenderEncoder = <RtPlatform as Platform>::RenderEncoder;
pub(super) type RenderPipeline = <RtPlatform as Platform>::RenderPipeline;
type ComputePipeline = <RtPlatform as Platform>::ComputePipeline;

/// `MTLResourceStorageModePrivate`: the GPU's own memory.
pub(super) const PRIVATE: u64 = 0x20;
/// `MTLResourceUsageRead | MTLResourceUsageWrite`.
const READ_WRITE: u64 = 3;

/// The device, its queue and the check's shaders.
pub(super) struct Gpu {
    pub(super) platform: Arc<RtPlatform>,
    pub(super) device: <RtPlatform as Platform>::Device,
    /// The check's own program, as a guest's context has one.
    program: <RtPlatform as Platform>::Program,
    queue: <RtPlatform as Platform>::CommandQueue,
    library: <RtPlatform as Platform>::Library,
    /// The kernels made, by name.
    kernels: RefCell<HashMap<String, ComputePipeline>>,
    /// The host's hardware video on the device, as a VM's device opens it, at the first ask.
    video: std::cell::OnceCell<Option<Arc<dyn GraphicsVideo<RtPlatform>>>>,
    /// The device's recoveries as the check began: a later one is a device lost.
    recoveries: u64,
}

/// What a dispatch binds: buffers and textures at their indices, and the bytes of threadgroup
/// memory 0.
#[derive(Default)]
pub(super) struct Bound<'a> {
    pub(super) buffers: &'a [(u64, &'a Buffer)],
    pub(super) textures: &'a [(u64, &'a Texture)],
    /// Buffers the kernel reaches by their addresses.
    pub(super) reached: &'a [&'a Buffer],
    pub(super) threadgroup_bytes: u64,
}

impl Gpu {
    /// The device the library picks on `platform`, as a VM's device does.
    pub(super) fn open(platform: &Arc<RtPlatform>) -> Result<Gpu, NoWords> {
        let device = (platform.metal_device(None))
            .ok_or("the library has no GPU it can use here (its log below says why)")?;
        let program = device.new_program();
        let queue = device
            .new_command_queue_for(Owner::Program(&program))
            .ok_or("the GPU refused a command queue")?;
        let library = (device.new_library(reims_vgpu_vulkan::gpu::shaders::GPU_CHECK))
            .map_err(|e| format!("the check's shaders were refused: {e}"))?
            .ok_or("the check's shaders were refused")?;
        Ok(Gpu {
            platform: Arc::clone(platform),
            recoveries: device.recoveries(),
            device,
            program,
            queue,
            library,
            kernels: RefCell::default(),
            video: std::cell::OnceCell::new(),
        })
    }

    /// What the check makes is made for its program.
    pub(super) fn by(&self) -> Owner<'_, RtPlatform> {
        Owner::Program(&self.program)
    }

    /// The GPU's name, PCI IDs and driver, for the check's head.
    pub(super) fn names(&self) -> String {
        let facts = self.device.facts();
        format!(
            "{} ({:04x}:{:04x}), driver {}",
            facts.name, facts.vendor_id, facts.device_id, facts.driver
        )
    }

    /// The host's hardware video on the device ([`super::super::video_choice`]).
    pub(super) fn video(&self) -> Option<Arc<dyn GraphicsVideo<RtPlatform>>> {
        let runtime = crate::video::runtime::PlatformRuntime::of(&self.platform);
        let open = || super::super::video_choice::rt_graphics_video(&self.device, runtime);
        self.video.get_or_init(open).clone()
    }

    /// Whether the device was lost since the check began, made again since or not.
    pub(super) fn lost(&self) -> bool {
        self.device.is_lost() || self.device.recoveries() != self.recoveries
    }

    /// A buffer of `bytes` bytes the CPU and the GPU both see.
    pub(super) fn shared(&self, bytes: usize) -> Result<Buffer, NoWords> {
        let length = u64::try_from(bytes).unwrap_or(u64::MAX);
        (self.device.new_buffer_of_length(length, 0))
            .ok_or_else(|| format!("the GPU refused a buffer of {bytes} bytes").into())
    }

    /// A Shared buffer that holds `words`.
    pub(super) fn words(&self, words: &[u32]) -> Result<Buffer, NoWords> {
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        self.bytes(&bytes)
    }

    /// A Shared buffer that holds `bytes`.
    pub(super) fn bytes(&self, bytes: &[u8]) -> Result<Buffer, NoWords> {
        let buffer = self.shared(bytes.len())?;
        // SAFETY: the buffer's own bytes, as many, which no GPU work reaches yet.
        unsafe {
            let to = buffer.contents().as_ptr::<u8>();
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), to, bytes.len());
        }
        Ok(buffer)
    }

    /// The first `bytes` bytes of a Shared `buffer`, no work of the GPU's on it in flight.
    pub(super) fn read_bytes(&self, buffer: &Buffer, bytes: usize) -> Vec<u8> {
        let bytes = bytes.min(usize::try_from(buffer.length()).unwrap_or(0));
        // SAFETY: the buffer's own bytes, which the last command buffer that writes them, waited
        // for, finished writing.
        unsafe { std::slice::from_raw_parts(buffer.contents().as_ptr::<u8>(), bytes) }.to_vec()
    }

    /// The first `count` words of a Shared `buffer`, as [`Self::read_bytes`].
    pub(super) fn read(&self, buffer: &Buffer, count: usize) -> Vec<u32> {
        words_of(&self.read_bytes(buffer, count.saturating_mul(4)))
    }

    /// The texture `desc` describes.
    pub(super) fn texture(&self, desc: &TextureDesc) -> Result<Texture, NoWords> {
        (self
            .device
            .new_texture_for(self.by(), &self.platform.texture_descriptor(desc)))
        .ok_or_else(|| "the GPU makes no such texture".into())
    }

    /// Runs what `encode` puts into a command buffer, and waits for it.
    pub(super) fn run(
        &self,
        encode: impl FnOnce(&CommandBuffer) -> Result<(), NoWords>,
    ) -> Result<(), NoWords> {
        let cb = (self.queue.command_buffer()).ok_or("the GPU refused a command buffer")?;
        encode(&cb)?;
        (cb.commit()).map_err(|raise| format!("the command buffer was refused: {raise:?}"))?;
        cb.wait_until_completed();
        if cb.status() == CommandBufferStatus::COMPLETED {
            return Ok(());
        }
        let error = cb.error().map(|e| e.to_string()).unwrap_or_default();
        Err(NoWords::Failed(format!("the GPU's work failed: {error}")))
    }

    /// The pipeline of the kernel `name`.
    fn kernel(&self, name: &str) -> Result<ComputePipeline, NoWords> {
        use reims_vgpu_vulkan::core::platform::Handle as _;
        if let Some(made) = self.kernels.borrow().get(name) {
            return Ok(made.clone_ref());
        }
        let function = self.function(name)?;
        let made = (self
            .device
            .new_compute_pipeline_state_for_function_for(self.by(), Some(&function)))
        .map_err(|e| format!("the kernel {name} was refused: {e}"))?
        .ok_or_else(|| format!("the kernel {name} was refused"))?;
        (self.kernels.borrow_mut()).insert(name.to_owned(), made.clone_ref());
        Ok(made)
    }

    fn function(&self, name: &str) -> Result<<RtPlatform as Platform>::Function, NoWords> {
        (self.library.new_function(name))
            .ok_or_else(|| format!("the shader {name} was refused").into())
    }

    /// `encode`'s commands in a compute encoder of `cb`, `concurrent` or each dispatch after the
    /// one before it.
    pub(super) fn compute(
        &self,
        cb: &CommandBuffer,
        concurrent: bool,
        encode: impl FnOnce(&ComputeEncoder) -> Result<(), NoWords>,
    ) -> Result<(), NoWords> {
        let pass = ComputePassDesc {
            dispatch_type: Some(u64::from(concurrent)),
        };
        let encoder = (cb.compute_encoder_for_pass(&pass)).ok_or("no compute encoder")?;
        let encoded = encode(&encoder);
        encoder.encode(ComputeCmd::EndEncoding).go_on();
        encoded
    }

    /// A dispatch of `threads` threads of the kernel `name`, `group` to a threadgroup.
    pub(super) fn dispatch(
        &self,
        encoder: &ComputeEncoder,
        name: &str,
        bound: &Bound<'_>,
        (threads, group): (MtlSize, MtlSize),
    ) -> Result<(), NoWords> {
        let pipeline = self.kernel(name)?;
        let mut recorded = true;
        recorded &= encoder
            .encode(ComputeCmd::SetComputePipelineState {
                state: Some(&pipeline),
            })
            .recorded();
        for &(index, buffer) in bound.buffers {
            recorded &= encoder
                .encode(ComputeCmd::SetBuffers {
                    buffers: &[Some(buffer)],
                    offsets: &[0],
                    range: NsRange::new(index, 1),
                })
                .recorded();
        }
        for &(index, texture) in bound.textures {
            recorded &= encoder
                .encode(ComputeCmd::SetTexture {
                    texture: Some(texture),
                    index,
                })
                .recorded();
        }
        if !bound.reached.is_empty() {
            let resources: Vec<Option<ResourceRef<'_, RtPlatform>>> = (bound.reached.iter())
                .map(|&buffer| Some(ResourceRef::Buffer(buffer)))
                .collect();
            recorded &= encoder
                .encode(ComputeCmd::UseResources {
                    resources: &resources,
                    usage: READ_WRITE,
                })
                .recorded();
        }
        if bound.threadgroup_bytes != 0 {
            recorded &= encoder
                .encode(ComputeCmd::SetThreadgroupMemoryLength {
                    length: bound.threadgroup_bytes,
                    index: 0,
                })
                .recorded();
        }
        recorded &= encoder
            .encode(ComputeCmd::DispatchThreads {
                threads_per_grid: threads,
                threads_per_threadgroup: group,
            })
            .recorded();
        if recorded {
            Ok(())
        } else {
            Err(format!("a command of the dispatch of {name} was refused").into())
        }
    }

    /// One dispatch in a command buffer of its own, waited for.
    pub(super) fn run_kernel(
        &self,
        name: &str,
        bound: &Bound<'_>,
        grid: (MtlSize, MtlSize),
    ) -> Result<(), NoWords> {
        self.run(|cb| self.compute(cb, false, |e| self.dispatch(e, name, bound, grid)))
    }

    /// `commands` in a blit encoder of `cb`.
    pub(super) fn blit(
        &self,
        cb: &CommandBuffer,
        commands: Vec<BlitCmd<'_, RtPlatform>>,
    ) -> Result<(), NoWords> {
        let encoder = cb.blit_encoder().ok_or("no blit encoder")?;
        let mut recorded = true;
        for command in commands {
            recorded &= encoder.encode(command).recorded();
        }
        encoder.encode(BlitCmd::EndEncoding).go_on();
        if recorded {
            Ok(())
        } else {
            Err("a copy was refused".into())
        }
    }

    /// The render pipeline of `vertex`, `fragment` and `fields`.
    pub(super) fn render_pipeline(
        &self,
        vertex: &str,
        fragment: &str,
        fields: RenderFields,
    ) -> Result<RenderPipeline, NoWords> {
        let (v, f) = (self.function(vertex)?, self.function(fragment)?);
        let desc = FullRenderPipelineDesc {
            fields,
            ..FullRenderPipelineDesc::new(&v, Some(&f))
        };
        ((self.device).new_render_pipeline_state_full_for(self.by(), &desc))
            .map_err(|e| format!("the pipeline of {fragment} was refused: {e}"))?
            .ok_or_else(|| format!("the pipeline of {fragment} was refused").into())
    }

    /// `commands` in a render encoder of `cb` over `pass`.
    pub(super) fn render(
        &self,
        cb: &CommandBuffer,
        pass: &RenderPassDesc<'_, RtPlatform>,
        commands: &[RenderCmd<'_, RtPlatform>],
    ) -> Result<(), NoWords> {
        let encoder: RenderEncoder = cb.render_encoder(pass).ok_or("the pass was refused")?;
        let mut recorded = true;
        for &command in commands {
            recorded &= encoder.encode(command).recorded();
        }
        encoder.encode(RenderCmd::EndEncoding).go_on();
        if recorded {
            Ok(())
        } else {
            Err("a command of the draw was refused".into())
        }
    }
}

/// `bytes` as little-endian words, a last one filled up with zeros.
pub(super) fn words_of(bytes: &[u8]) -> Vec<u32> {
    (bytes.chunks(4))
        .map(|chunk| (chunk.iter().rev()).fold(0, |word, &byte| word << 8 | u32::from(byte)))
        .collect()
}

/// The copy of `width` by `height` texels of level `level` of `texture`, in blocks of `rows` of
/// them, from its plane or slice `at`, to `buffer` at `offset`, a row `pitch` bytes.
pub(super) fn copy_out<'a>(
    texture: &'a Texture,
    (level, at): (u64, MtlOrigin),
    (width, height): (u64, u64),
    (buffer, offset, pitch, image): (&'a Buffer, u64, u64, u64),
) -> BlitCmd<'a, RtPlatform> {
    BlitCmd::CopyTextureToBuffer {
        source_texture: Some(texture),
        source_slice: 0,
        source_level: level,
        source_origin: at,
        source_size: MtlSize::new(width, height, 1),
        destination_buffer: Some(buffer),
        destination_offset: offset,
        destination_bytes_per_row: pitch,
        destination_bytes_per_image: image,
        options: None,
    }
}

/// The whole of a single-level 2D `texture`'s texels from `buffer`, a row `pitch` bytes.
pub(super) fn copy_in<'a>(
    buffer: &'a Buffer,
    (pitch, image): (u64, u64),
    texture: &'a Texture,
) -> BlitCmd<'a, RtPlatform> {
    BlitCmd::CopyBufferToTexture {
        source_buffer: Some(buffer),
        source_offset: 0,
        source_bytes_per_row: pitch,
        source_bytes_per_image: image,
        source_size: MtlSize::new(texture.width(), texture.height(), 1),
        destination_texture: Some(texture),
        destination_slice: 0,
        destination_level: 0,
        destination_origin: MtlOrigin::new(0, 0, 0),
        options: None,
    }
}
