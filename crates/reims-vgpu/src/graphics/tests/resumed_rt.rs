//! A VM suspended and resumed on the host's GPU, through metal2vulkan-runtime: the guest's memory
//! comes back at its GPU addresses with what the CPU wrote there and what the GPU did. The first
//! device goes before the next is made, as a QEMU ends before the one that resumes its VM starts;
//! the guest's RAM stays, which a host saves itself. Each load runs on half the stack QEMU's has.

use reims_vgpu_graphics::icb::*;
use reims_vgpu_vulkan::RtPlatform;
use reims_vgpu_vulkan::core::platform::blit::{BlitCmd, ResourceRef};
use reims_vgpu_vulkan::core::platform::compute::{ComputeCmd, ComputeEncoder as _};
use reims_vgpu_vulkan::core::platform::icb::IndirectCommandBuffer as _;
use reims_vgpu_vulkan::core::platform::os::vm::HostVm as _;
use reims_vgpu_vulkan::core::platform::render::{RenderCmd, RenderEncoder as _};
use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
use reims_vgpu_vulkan::core::platform::types::{ClearColor, MtlOrigin, MtlSize, NsRange};
use reims_vgpu_vulkan::core::platform::values::{
    AttachmentDesc, ComputePassDesc, RenderPassDesc, ResolveDesc, TextureDesc,
};

use super::records::managed_buffer;
use super::*;
use crate::pool::{BLOCK_LEN, HEADROOM, PoolConfig};
use decode::surface_pages::guest_ram;

/// How long the first device's threads have to let go of it.
const BOUND: Duration = Duration::from_secs(30);

/// The objects: a Private buffer, a Shared one over an app's own pages, a Managed one over that
/// one's bytes, a Private texture, a texture over the Managed buffer and, where a Managed buffer
/// has two copies, another over the same bytes that the GPU never writes; then a Private texture of
/// four samples, and one of one sample that it is resolved into; and a Private heap with a buffer
/// over all of it.
const PRIVATE: u64 = 1 << RGFX_CONTEXT_OBJ_ID_SHIFT | 10;
const SHARED: u64 = PRIVATE + 1;
const MANAGED: u64 = PRIVATE + 2;
const TEXTURE: u64 = PRIVATE + 3;
const UNWRITTEN: u64 = PRIVATE + 4;
const OVER: u64 = PRIVATE + 5;
const MULTISAMPLE: u64 = PRIVATE + 6;
const RESOLVED: u64 = PRIVATE + 7;
const HEAP: u64 = PRIVATE + 8;
const IN_HEAP: u64 = PRIVATE + 9;

/// The length of the Private and the Managed buffer, and of the texture's texels.
const LENGTH: u64 = 0x1000;
const TEXELS: u64 = 64 * 64 * 4;

/// The length of the Private heap: one of Metal's heap pages.
const HEAP_LENGTH: u64 = 0x4000;

/// The rows of the texture over the Managed buffer, 64 texels each: the buffer's whole length.
const OVER_ROWS: u32 = 16;

/// The stack a load runs on: half of a QEMU coroutine's, which `migrate-incoming` loads on.
const LOAD_STACK: usize = 512 << 10;

/// What the multisample texture is cleared to, and a texel of it resolved.
const CLEAR: ClearColor = ClearColor {
    red: 0.2,
    green: 0.4,
    blue: 0.6,
    alpha: 1.0,
};
const CLEARED: [u8; 4] = [0x99, 0x66, 0x33, 0xff];

/// The objects of the tests of indirect commands: the libraries of [`VBUF`] and [`COLOR`], a
/// pipeline that writes every channel and one that writes blue alone, and the indirect command
/// buffer.
const LIBRARIES: [u64; 2] = [PRIVATE + 10, PRIVATE + 11];
const EVERY: u64 = PRIVATE + 12;
const BLUES: u64 = PRIVATE + 13;
const ICB: u64 = PRIVATE + 14;

/// The objects of the test of commands a kernel gives their pipelines: the library of [`STATES`]
/// and the pipelines of its kernels: the one that encodes, the two it gives the commands, and one
/// more of the first's kernel, made after the resume.
const KERNELS: u64 = PRIVATE + 15;
const ENCODE: u64 = PRIVATE + 16;
const ADDS: u64 = PRIVATE + 17;
const MULTIPLIES: u64 = PRIVATE + 18;
const ANOTHER: u64 = PRIVATE + 19;

/// Where of the Private buffer that kernel's argument buffer lies, and the four words each command
/// it encodes writes.
const HELD: u64 = 0x300;
const GIVEN: [u64; 4] = [0x700, 0x710, 0x720, 0x730];

/// `render_vbuf`, which takes each vertex's position from vertex buffer 0 and its colour from
/// buffer 1, and `render_color`, which returns that colour.
const VBUF: &[u8] = include_bytes!("../../../../../tests/shaders/render_vbuf.metallib");
const COLOR: &[u8] = include_bytes!("../../../../../tests/shaders/render_color.metallib");

/// `add_one`, which writes each word of buffer 1 plus one to buffer 0, and `tg_reverse`, whose
/// threads write three times the place of the thread opposite them in their threadgroup to buffer
/// 0, through threadgroup memory 0.
const ADD: &[u8] = include_bytes!("../../../../../tests/shaders/compute_add.metallib");
const TGMEM: &[u8] = include_bytes!("../../../../../tests/shaders/compute_tgmem.metallib");

/// `icb_set_states`, which gives four commands `icb_add` and `icb_mul` by turns: the words of its
/// input plus five, and times three.
const STATES: &[u8] = include_bytes!("../../../../../tests/shaders/icb_states.metallib");

/// `icb_set_sizes`, which gives each of four commands one state, the threads of its threadgroups and
/// its threadgroup memory's length by the words of its input.
const SIZES: &[u8] = include_bytes!("../../../../../tests/shaders/icb_sizes.metallib");

/// `icb_set_draw_states`, which gives the first two of three draws one state and the third another.
const DRAW_STATES: &[u8] = include_bytes!("../../../../../tests/shaders/icb_draw_states.metallib");

/// What the indirect commands read of the Private buffer: a line through the second of a target's
/// four rows of texels, one through its third, a triangle over all of it, and the colours green and
/// blue; and, at [`INDICES`], the 16-bit indices 0 and 1.
const SCENE: [[f32; 4]; 9] = [
    [-1.5, 0.25, 0.0, 1.0],
    [1.5, 0.25, 0.0, 1.0],
    [-1.5, -0.25, 0.0, 1.0],
    [1.5, -0.25, 0.0, 1.0],
    [-1.0, -1.0, 0.0, 1.0],
    [3.0, -1.0, 0.0, 1.0],
    [-1.0, 3.0, 0.0, 1.0],
    [0.0, 1.0, 0.0, 1.0],
    [0.0, 0.0, 1.0, 1.0],
];
/// The places of the colours in [`SCENE`].
const GREEN: usize = 7;
const BLUE: usize = 8;
const INDICES: u64 = 0x200;

/// The bytes of the region the guest wrote its blocks' runs in, by their offset.
const RUNS: (u64, usize) = (SURFACE_BLOCK, SURFACE_BLOCK_SIZE as usize);

/// A `TEXTURE_FROM_BUFFER` of [`OVER`] at resource id `resource_id` over the whole of the buffer
/// [`MANAGED`], of storage mode `storage` as its buffer.
fn texture_over(resource_id: u64, storage: u32) -> Vec<u8> {
    let message = texture_from_buffer(OVER, resource_id, MANAGED);
    let (mut create, _) = RgfxTextureFromBuffer::read_from_prefix(&message).unwrap();
    create.desc.height = OVER_ROWS;
    create.desc.options = storage << 4;
    create.as_bytes().to_vec()
}

/// A `TEXTURE_CREATE` of [`MULTISAMPLE`], Private, at resource id `resource_id`.
fn multisample_texture(resource_id: u64) -> Vec<u8> {
    let message = texture_create(MULTISAMPLE, resource_id);
    let (mut create, _) = RgfxTextureCreate::read_from_prefix(&message).unwrap();
    (create.desc.texture_type, create.desc.sample_count) = (4, 4);
    create.desc.options = 2 << 4;
    create.as_bytes().to_vec()
}

/// The create of [`HEAP`], a Private placement heap of [`HEAP_LENGTH`] bytes at `gpu_address`, and
/// that of [`IN_HEAP`], the buffer over all of it.
fn heap_and_its_buffer(gpu_address: u64) -> [Vec<u8>; 2] {
    let heap = private_heap_at(HEAP, gpu_address, HEAP_LENGTH);
    let (mut heap, _) = RgfxHeapCreate::read_from_prefix(&heap).unwrap();
    heap.heap_type = 1;
    let buffer = RgfxBufferAtOffset {
        header: RgfxMsgHeader::of(RGFX_CMD_BUFFER_AT_OFFSET, 0, 0),
        obj_id: IN_HEAP,
        heap_obj_id: HEAP,
        offset: 0,
        length: HEAP_LENGTH,
        options: 0x20,
        reserved_34: 0,
    };
    [heap.as_bytes().to_vec(), buffer.as_bytes().to_vec()]
}

/// A `COMPUTE_PIPELINE_CREATE` of pipeline `obj_id` of the kernel `name` of `library`.
fn compute_pipeline(obj_id: u64, library: u64, name: &str, flags: u32) -> Vec<u8> {
    let create = RgfxComputePipelineCreate {
        header: RgfxMsgHeader::of(RGFX_CMD_COMPUTE_PIPELINE_CREATE, 0, 0),
        obj_id,
        function_library_obj_id: library,
        name_offset: size_of::<RgfxComputePipelineCreate>() as u32,
        name_len: name.len() as u32,
        flags,
        ..RgfxComputePipelineCreate::default()
    };
    let mut create = [create.as_bytes(), name.as_bytes()].concat();
    create.resize(create.len().next_multiple_of(8), 0);
    create
}

/// Whether `rt` gives an import of the guest's pages back at its GPU address.
#[cfg(target_os = "linux")]
fn takes_imports(rt: &metal2vulkan_runtime::Device) -> bool {
    rt.dma_buf_replay_granule().is_some()
}

/// None off Linux.
#[cfg(not(target_os = "linux"))]
fn takes_imports(_rt: &metal2vulkan_runtime::Device) -> bool {
    false
}

/// A device on the host's GPU with its guest.
struct Vm {
    platform: Arc<RtPlatform>,
    device: GraphicsDevice<RtPlatform>,
    guest: Guest,
    /// The addresses of the pool's pieces the device asked its host for.
    pieces: std::sync::mpsc::Receiver<u64>,
}

impl Vm {
    /// A device over the guest's RAM `ram` with a Shared pool, made to load a snapshot where
    /// `loads`.
    fn made(ram: &guest_ram::Ram, loads: bool) -> Vm {
        let platform = crate::rt_test_end::platform();
        let (asked, pieces) = std::sync::mpsc::channel();
        let config = GraphicsConfig {
            callbacks: GraphicsCallbacks {
                pool_add: Some(Arc::new(move |at, _, _| {
                    let _ = asked.send(at);
                })),
                pool_remove: Some(Arc::new(|_, _| {})),
                ..GraphicsCallbacks::default()
            },
            pool: Some(PoolConfig {
                physical_address: 52 << 30,
                physical_length: 4 << 30,
            }),
            memory_map: Some(ram.map.clone()),
            loads_snapshot: loads,
            ..GraphicsConfig::default()
        };
        let device = GraphicsDevice::with_platform(Arc::clone(&platform), config).unwrap();
        let guest = Guest::new(&device);
        Vm {
            platform,
            device,
            guest,
            pieces,
        }
    }

    /// A device over the guest's RAM `ram` whose driver took what a VM that can be suspended takes
    /// and started it: with the features it took, and whether the device takes an import again at
    /// its address. `None`, saying so, on one that gives no address again, where no VM is
    /// suspended.
    fn begun(ram: &guest_ram::Ram) -> Option<(Vm, u64, bool)> {
        let vm = Vm::made(ram, false);
        let gpu = vm.platform.metal_device(None).unwrap();
        println!("rt's device: {}", gpu.facts().name);
        if !gpu.rt().buffer_device_address_capture_replay() || !cfg!(target_os = "linux") {
            println!("the device gives no address again; unchecked");
            return None;
        }
        let takes_imports = takes_imports(gpu.rt());
        println!("it takes an import again at its address: {takes_imports}");
        drop(gpu);
        let offered = [RGFX_REG_FEATURES_LO, RGFX_REG_FEATURES_HI];
        let offered = offered.map(|register| vm.device.mmio_read(register.into()));
        let wanted = u64::from(RGFX_FEATURE_SURFACE_PAGES | RGFX_FEATURE_SURFACE_CACHE)
            | RGFX_FEATURE_PRIVATE_BLOCKS
            | RGFX_FEATURE_IMPORT_ADDRESSES
            | RGFX_FEATURE_POOL
            | RGFX_FEATURE_POOL_ADDRESSES
            | RGFX_FEATURE_MANAGED_AT_COPY
            | if takes_imports {
                0
            } else {
                u64::from(RGFX_FEATURE_IMPORT_ADDRESSES_LATER)
            }
            | RGFX_FEATURE_PAGES_16K;
        let taken = wanted & (u64::from(offered[1]) << 32 | u64::from(offered[0]));
        (vm.device).mmio_write(RGFX_REG_DRIVER_FEATURES_LO.into(), taken as u32);
        (vm.device).mmio_write(RGFX_REG_DRIVER_FEATURES_HI.into(), (taken >> 32) as u32);
        // The take of `POOL` asks for the headroom's pieces, which the save then holds.
        assert_ne!(taken & RGFX_FEATURE_POOL, 0, "the pool is offered");
        for _ in 0..HEADROOM / BLOCK_LEN {
            let piece = vm.pieces.recv_timeout(Duration::from_secs(10)).unwrap();
            vm.device.pool_added(piece).unwrap();
        }
        (vm.device).mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
        Some((vm, taken, takes_imports))
    }

    fn send(&mut self, message: Vec<u8>) {
        self.guest.send(&self.device, message);
    }

    fn settled(&mut self) {
        carried_out_of(&self.device, &mut self.guest, 1);
    }

    /// Carries out `commands` on the GPU, to their end.
    fn blit(&self, commands: Vec<BlitCmd<'_, RtPlatform>>) {
        let gpu = self.platform.metal_device(None).unwrap();
        let queue = gpu.new_command_queue().unwrap();
        let cb = queue.command_buffer().unwrap();
        let blit = cb.blit_encoder().unwrap();
        for command in commands {
            blit.encode(command).go_on();
        }
        let end = BlitCmd::EndEncoding;
        blit.encode(end).go_on();
        cb.commit().unwrap();
        cb.wait_until_completed();
        assert_eq!(cb.error(), None);
    }

    /// Runs a render pass of the one colour attachment `color`, with no draw, to its end.
    fn pass(&self, color: AttachmentDesc<'_, RtPlatform, ClearColor>) {
        let gpu = self.platform.metal_device(None).unwrap();
        let queue = gpu.new_command_queue().unwrap();
        let cb = queue.command_buffer().unwrap();
        let pass = RenderPassDesc::of_color(color);
        let pass = cb.render_encoder(&pass).unwrap();
        let end = RenderCmd::EndEncoding;
        pass.encode(end).go_on();
        cb.commit().unwrap();
        cb.wait_until_completed();
        assert_eq!(cb.error(), None);
    }

    /// Clears the multisample texture to [`CLEAR`] on the GPU.
    fn clear_samples(&self) {
        self.pass(AttachmentDesc {
            load_action: 2,
            clear: CLEAR,
            ..AttachmentDesc::color(&self.texture(MULTISAMPLE))
        });
    }

    /// The texels the multisample texture resolves to, as the GPU reads them.
    fn resolved(&self) -> Vec<u8> {
        self.pass(AttachmentDesc {
            load_action: 1,
            store_action: 3,
            resolve: Some(ResolveDesc {
                texture: &self.texture(RESOLVED),
                level: 0,
                slice: 0,
                depth_plane: 0,
            }),
            ..AttachmentDesc::color(&self.texture(MULTISAMPLE))
        });
        self.read(RESOLVED, TEXELS)
    }

    /// The live buffer `obj_id`, named as a guest's command names it, which makes a no-copy one
    /// nothing used yet (`crate::graphics::decode::late_pages`).
    fn buffer(&self, obj_id: u64) -> <RtPlatform as Platform>::Buffer {
        let _ = self.device.decoder_gpu_address(obj_id);
        let decoder = self.device.control.decoder();
        decoder.buffer_made_again(obj_id).unwrap()
    }

    /// The live texture `obj_id`.
    fn texture(&self, obj_id: u64) -> <RtPlatform as Platform>::Texture {
        let decoder = self.device.control.decoder();
        decoder.texture_made_again(obj_id).unwrap()
    }

    /// Copies `rows` rows of the Private buffer's texels to those of texture `obj_id` from
    /// `first` on, on the GPU.
    fn copy_rows(&self, obj_id: u64, first: u64, rows: u64) {
        self.blit(vec![BlitCmd::CopyBufferToTexture {
            source_buffer: Some(&self.buffer(PRIVATE)),
            source_offset: 0,
            source_bytes_per_row: 64 * 4,
            source_bytes_per_image: 0,
            source_size: MtlSize::new(64, rows, 1),
            destination_texture: Some(&self.texture(obj_id)),
            destination_slice: 0,
            destination_level: 0,
            destination_origin: MtlOrigin::new(0, first, 0),
            options: None,
        }]);
    }

    /// Fills `range` of buffer `obj_id` with `value` on the GPU.
    fn fill(&self, obj_id: u64, range: std::ops::Range<u64>, value: u8) {
        self.blit(vec![BlitCmd::FillBuffer {
            buffer: &self.buffer(obj_id),
            range: NsRange::new(range.start, range.end - range.start),
            value,
        }]);
    }

    /// The first `length` bytes of buffer `obj_id`, or the texels of a texture's rows of 64, as
    /// the GPU reads them.
    fn read(&self, obj_id: u64, length: u64) -> Vec<u8> {
        let gpu = self.platform.metal_device(None).unwrap();
        let out = gpu.new_buffer_of_length(length, 0);
        let out = out.unwrap();
        let (buffer, texture);
        self.blit(vec![if [TEXTURE, OVER, RESOLVED].contains(&obj_id) {
            texture = self.texture(obj_id);
            BlitCmd::CopyTextureToBuffer {
                source_texture: Some(&texture),
                source_slice: 0,
                source_level: 0,
                source_origin: MtlOrigin::new(0, 0, 0),
                source_size: MtlSize::new(64, length / (64 * 4), 1),
                destination_buffer: Some(&out),
                destination_offset: 0,
                destination_bytes_per_row: 64 * 4,
                destination_bytes_per_image: length,
                options: None,
            }
        } else {
            buffer = self.buffer(obj_id);
            BlitCmd::CopyBufferToBuffer {
                source_buffer: Some(&buffer),
                source_offset: 0,
                destination_buffer: Some(&out),
                destination_offset: 0,
                size: length,
            }
        }]);
        // SAFETY: a Shared buffer of `length` bytes, read after the blit that wrote it completed.
        unsafe { std::slice::from_raw_parts(out.contents().as_ptr::<u8>(), length as usize) }
            .to_vec()
    }

    /// Writes `bytes` to buffer `obj_id` from `offset` on, on the GPU.
    fn write(&self, obj_id: u64, offset: u64, bytes: &[u8]) {
        let gpu = self.platform.metal_device(None).unwrap();
        let from = gpu.new_buffer_of_length(bytes.len() as u64, 0).unwrap();
        // SAFETY: a Shared buffer as long as `bytes`, which nothing reads before the blit below.
        unsafe {
            let at = from.contents().as_ptr::<u8>();
            at.copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
        }
        self.blit(vec![BlitCmd::CopyBufferToBuffer {
            source_buffer: Some(&from),
            source_offset: 0,
            destination_buffer: Some(&self.buffer(obj_id)),
            destination_offset: offset,
            size: bytes.len() as u64,
        }]);
    }

    /// Makes render pipeline `obj_id` of the libraries [`LIBRARIES`], which commands may name and
    /// which writes the channels `write_mask` names of an RGBA8Unorm target.
    fn pipeline(&mut self, obj_id: u64, write_mask: u32) {
        let [vertex, fragment] = LIBRARIES;
        let functions = [(vertex, "render_vbuf"), (fragment, "render_color")];
        self.send(render_pipeline_of(obj_id, functions, |m| {
            m.colors[0].pixel_format = 70;
            m.colors[0].write_mask = write_mask;
            m.max_vertex_amplification_count = 1;
            m.flags = RGFX_RENDER_PIPELINE_RASTERIZATION_ENABLED | RGFX_RENDER_PIPELINE_SUPPORT_ICB;
        }));
        self.numbered(obj_id);
    }

    /// The answer to the create of pipeline `obj_id`, made for indirect command buffers: made, with
    /// the `gpuResourceID` a kernel gives a command its state by, which it answers.
    fn numbered(&mut self, obj_id: u64) -> u64 {
        let answer = next_event(&mut self.guest, RGFX_EVT_PIPELINE_REFLECTION);
        let answer = RgfxPipelineReflection::read_from_bytes(&answer).unwrap();
        assert_eq!((answer.obj_id, answer.status), (obj_id, RGFX_PIPELINE_OK));
        assert_ne!(answer.gpu_resource_id, 0);
        answer.gpu_resource_id
    }

    /// Makes the library [`KERNELS`] and its pipelines, and writes what [`ENCODE`]'s kernel reads
    /// at [`HELD`] of the Private buffer: the indirect command buffer and the two pipelines it
    /// gives the commands, by their numbers.
    fn states_by_number(&mut self) {
        let create = keyed_library_create(KERNELS, STATES, None);
        let status = answered(&self.device, &mut self.guest, create);
        assert_eq!(status, RGFX_STATUS_OK);
        self.send(compute_pipeline(ENCODE, KERNELS, "icb_set_states", 0));
        expect_reflection(&mut self.guest, ENCODE, RGFX_PIPELINE_OK);
        let icb = self.device.control.decoder().live_icb(ICB).unwrap();
        let mut held = [icb.gpu_resource_id(), 0, 0];
        for (at, (pipeline, name)) in [(ADDS, "icb_add"), (MULTIPLIES, "icb_mul")]
            .into_iter()
            .enumerate()
        {
            let flags = RGFX_COMPUTE_PIPELINE_SUPPORT_ICB;
            self.send(compute_pipeline(pipeline, KERNELS, name, flags));
            held[at + 1] = self.numbered(pipeline);
        }
        self.write(PRIVATE, HELD, held.as_bytes());
    }

    /// Makes the library [`KERNELS`] of [`SIZES`] and its pipeline, and writes what it reads: at
    /// [`HELD`] of the Private buffer the indirect command buffer and [`BLUES`] by their numbers,
    /// and at [`INDICES`] the threads of a threadgroup of each command, `threads`.
    fn sizes_by_word(&mut self, threads: [u32; 4]) {
        let create = keyed_library_create(KERNELS, SIZES, None);
        let status = answered(&self.device, &mut self.guest, create);
        assert_eq!(status, RGFX_STATUS_OK);
        self.send(compute_pipeline(ENCODE, KERNELS, "icb_set_sizes", 0));
        expect_reflection(&mut self.guest, ENCODE, RGFX_PIPELINE_OK);
        let decoder = self.device.control.decoder();
        let icb = decoder.live_icb(ICB).unwrap().gpu_resource_id();
        let [_, reverses] = decoder.numbers_of(BLUES);
        drop(decoder);
        self.write(PRIVATE, HELD, [icb, reverses].as_bytes());
        self.write(PRIVATE, INDICES, threads.as_bytes());
    }

    /// Makes the library [`KERNELS`] of [`DRAW_STATES`] and its pipeline, and writes what it reads
    /// at [`HELD`] of the Private buffer: the indirect command buffer, and [`EVERY`] and [`BLUES`]
    /// by their numbers.
    fn draw_states_by_number(&mut self) {
        let create = keyed_library_create(KERNELS, DRAW_STATES, None);
        let status = answered(&self.device, &mut self.guest, create);
        assert_eq!(status, RGFX_STATUS_OK);
        self.send(compute_pipeline(ENCODE, KERNELS, "icb_set_draw_states", 0));
        expect_reflection(&mut self.guest, ENCODE, RGFX_PIPELINE_OK);
        let decoder = self.device.control.decoder();
        let icb = decoder.live_icb(ICB).unwrap().gpu_resource_id();
        let [every, blues] = [EVERY, BLUES].map(|id| decoder.numbers_of(id)[1]);
        drop(decoder);
        self.write(PRIVATE, HELD, [icb, every, blues].as_bytes());
    }

    /// Runs the kernel of [`ENCODE`] once for each of the `commands` commands of [`ICB`], which
    /// gives it a pipeline by the number at [`HELD`]; `icb_set_states` also the words at
    /// [`INDICES`] and four words of the output at [`GIVEN`].
    fn gives_states(&self, commands: u64) {
        let gpu = self.platform.metal_device(None).unwrap();
        let (icb, encode) = {
            let decoder = self.device.control.decoder();
            let encode = decoder.live_compute_pipeline(ENCODE);
            (decoder.live_icb(ICB).unwrap(), encode.unwrap())
        };
        let queue = gpu.new_command_queue().unwrap();
        let cb = queue.command_buffer().unwrap();
        let pass = cb.compute_encoder().unwrap();
        let buffer = self.buffer(PRIVATE);
        for command in [
            ComputeCmd::SetComputePipelineState {
                state: Some(&encode),
            },
            ComputeCmd::SetBuffers {
                buffers: &[Some(&buffer); 3],
                offsets: &[HELD, INDICES, GIVEN[0]],
                range: NsRange::new(0, 3),
            },
            ComputeCmd::UseResources {
                resources: &[Some(ResourceRef::Icb(&icb))],
                usage: 2,
            },
            ComputeCmd::DispatchThreads {
                threads_per_grid: MtlSize::new(commands, 1, 1),
                threads_per_threadgroup: MtlSize::new(commands, 1, 1),
            },
            ComputeCmd::EndEncoding,
        ] {
            pass.encode(command).go_on();
        }
        cb.commit().unwrap();
        cb.wait_until_completed();
        assert_eq!(cb.error(), None);
    }

    /// Makes what the tests' indirect commands draw with: the scene ([`SCENE`]) in the Private
    /// buffer, the libraries, and the pipelines [`EVERY`] and [`BLUES`]; then the indirect command
    /// buffer [`ICB`] of `flags`, of plain and indexed draws. False, saying so, where the GPU makes
    /// none.
    fn draws_indirectly(&mut self, flags: u32) -> bool {
        self.send(resource_id_chunk(1, 0));
        self.send(private_take(1, 0x1_0000));
        let (status, block, _) = private_block(&mut self.guest);
        assert_eq!(status, RGFX_STATUS_OK);
        self.send(private_buffer_at(PRIVATE, block, LENGTH));
        self.settled();
        let floats = SCENE.as_flattened().iter().flat_map(|v| v.to_le_bytes());
        self.write(PRIVATE, 0, &floats.collect::<Vec<u8>>());
        self.write(PRIVATE, INDICES, &[0, 0, 1, 0]);
        for (library, bytes) in LIBRARIES.into_iter().zip([VBUF, COLOR]) {
            let create = keyed_library_create(library, bytes, None);
            let status = answered(&self.device, &mut self.guest, create);
            assert_eq!(status, RGFX_STATUS_OK);
        }
        self.pipeline(EVERY, 0xf);
        self.pipeline(BLUES, 2);
        let create = RgfxIcbCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_ICB_CREATE, 0, 0),
            obj_id: ICB,
            max_command_count: 3,
            command_types: 3,
            flags,
            max_vertex_buffer_bind_count: 2,
            ..RgfxIcbCreate::default()
        };
        self.send(create.as_bytes().to_vec());
        let made = next_event(&mut self.guest, RGFX_EVT_ICB_STATE);
        let made = RgfxIcbState::read_from_bytes(&made).unwrap();
        if made.status != RGFX_STATUS_OK {
            println!("the device makes no indirect command buffer; unchecked");
        }
        made.status == RGFX_STATUS_OK
    }

    /// Encodes command `index` of [`ICB`] by the CPU: with pipeline `pipeline`, where it is not 0,
    /// the positions from [`SCENE`]'s `first` on, the colour at its `color`, and `draw`, a draw's
    /// op and body; behind a barrier where `barrier`.
    fn encodes(
        &mut self,
        index: u32,
        (pipeline, first, color): (u64, usize, usize),
        (op, draw): (u16, &[u8]),
        barrier: bool,
    ) {
        let record = |op, body: &[u8]| icb_record(index, op, body);
        let bound = |index, at: usize| {
            let buffer = RgfxIcbBuffer {
                obj_id: PRIVATE,
                offset: 16 * at as u64,
                index,
                reserved_14: 0,
            };
            record(RGFX_ICB_OP_VERTEX_BUFFER, buffer.as_bytes())
        };
        let mut records = vec![bound(0, first), bound(1, color), record(op, draw)];
        if pipeline != 0 {
            let of = RgfxIcbObject { obj_id: pipeline };
            records.push(record(RGFX_ICB_OP_RENDER_PIPELINE, of.as_bytes()));
        }
        if barrier {
            records.push(record(RGFX_ICB_OP_RENDER_SET_BARRIER, &[]));
        }
        self.icb_write(&records.concat());
    }

    /// Sends `records`, the CPU's encodes into [`ICB`]'s commands.
    fn icb_write(&mut self, records: &[u8]) {
        let write = RgfxIcbWrite {
            header: RgfxMsgHeader::of(RGFX_CMD_ICB_WRITE, 0, 0),
            obj_id: ICB,
        };
        self.send([write.as_bytes(), records].concat());
        self.settled();
    }

    /// Makes what the tests' indirect dispatches run: the words 7 to 10 in the Private buffer at
    /// [`INDICES`], the pipelines [`EVERY`] of `add_one` and [`BLUES`] of `tg_reverse`, and the
    /// indirect command buffer [`ICB`] of four dispatches that set their own. False, saying so,
    /// where the GPU makes none.
    fn dispatches_indirectly(&mut self) -> bool {
        self.send(resource_id_chunk(1, 0));
        self.send(private_take(1, 0x1_0000));
        let (status, block, _) = private_block(&mut self.guest);
        assert_eq!(status, RGFX_STATUS_OK);
        self.send(private_buffer_at(PRIVATE, block, LENGTH));
        self.settled();
        self.write(PRIVATE, INDICES, [7u32, 8, 9, 10].as_bytes());
        let kernels = [(EVERY, ADD, "add_one"), (BLUES, TGMEM, "tg_reverse")];
        for (library, (pipeline, bytes, name)) in LIBRARIES.into_iter().zip(kernels) {
            let create = keyed_library_create(library, bytes, None);
            let status = answered(&self.device, &mut self.guest, create);
            assert_eq!(status, RGFX_STATUS_OK);
            let flags = RGFX_COMPUTE_PIPELINE_SUPPORT_ICB;
            self.send(compute_pipeline(pipeline, library, name, flags));
            self.numbered(pipeline);
        }
        let create = RgfxIcbCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_ICB_CREATE, 0, 0),
            obj_id: ICB,
            max_command_count: 4,
            command_types: 1 << 5 | 1 << 6,
            max_kernel_buffer_bind_count: 2,
            max_kernel_threadgroup_memory_bind_count: 1,
            ..RgfxIcbCreate::default()
        };
        self.send(create.as_bytes().to_vec());
        let made = next_event(&mut self.guest, RGFX_EVT_ICB_STATE);
        let made = RgfxIcbState::read_from_bytes(&made).unwrap();
        if made.status != RGFX_STATUS_OK {
            println!("the device makes no indirect command buffer; unchecked");
        }
        made.status == RGFX_STATUS_OK
    }

    /// Encodes command `index` of [`ICB`] by the CPU, a dispatch of pipeline `pipeline`: its
    /// buffers at the offsets `buffers` of the Private one, the first the output, `more`'s records,
    /// and `dispatch`, a dispatch's op, its grid and its threadgroup's threads in one dimension.
    fn encodes_dispatch(
        &mut self,
        index: u32,
        pipeline: u64,
        buffers: &[u64],
        more: &[(u16, &[u8])],
        (op, grid, threadgroup): (u16, u32, u32),
    ) {
        let record = |op, body: &[u8]| icb_record(index, op, body);
        let of = RgfxIcbObject { obj_id: pipeline };
        let mut records = vec![record(RGFX_ICB_OP_COMPUTE_PIPELINE, of.as_bytes())];
        for (slot, &offset) in (0..).zip(buffers) {
            let buffer = RgfxIcbBuffer {
                obj_id: PRIVATE,
                offset,
                index: slot,
                reserved_14: 0,
            };
            records.push(record(RGFX_ICB_OP_KERNEL_BUFFER, buffer.as_bytes()));
        }
        records.extend(more.iter().map(|&(op, body)| record(op, body)));
        let dispatch = RgfxIcbDispatch {
            grid: [grid, 1, 1],
            threadgroup: [threadgroup, 1, 1],
        };
        records.push(record(op, dispatch.as_bytes()));
        self.icb_write(&records.concat());
    }

    /// The first four words at each of `at` of the Private buffer, all zeros before, once a
    /// compute encoder of concurrent dispatches executed the commands of [`ICB`].
    fn dispatched<const N: usize>(&self, at: [u64; N]) -> [[u32; 4]; N] {
        for at in at {
            self.fill(PRIVATE, at..at + 16, 0);
        }
        let gpu = self.platform.metal_device(None).unwrap();
        let icb = self.device.control.decoder().live_icb(ICB).unwrap();
        let queue = gpu.new_command_queue().unwrap();
        let cb = queue.command_buffer().unwrap();
        let pass = ComputePassDesc {
            dispatch_type: Some(1),
        };
        let pass = cb.compute_encoder_for_pass(&pass).unwrap();
        let buffer = self.buffer(PRIVATE);
        let uses = ComputeCmd::UseResources {
            resources: &[Some(ResourceRef::Buffer(&buffer))],
            usage: 3,
        };
        pass.encode(uses).go_on();
        let execute = ComputeCmd::ExecuteCommandsInBuffer {
            indirect_command_buffer: &icb,
            execution_range: NsRange::new(0, 4),
        };
        pass.encode(execute).go_on();
        pass.encode(ComputeCmd::EndEncoding).go_on();
        cb.commit().unwrap();
        cb.wait_until_completed();
        assert_eq!(cb.error(), None);
        let bytes = self.read(PRIVATE, LENGTH);
        at.map(|at| {
            let words = &bytes[at as usize..][..16];
            <[u32; 4]>::read_from_bytes(words).unwrap()
        })
    }

    /// The rows of a target of 4 by 4 texels, cleared to opaque red, once a render pass executed
    /// the commands of [`ICB`], with pipeline `pipeline` set in it where it is not 0: each row's
    /// one colour.
    fn executed(&self, pipeline: u64) -> [[u8; 4]; 4] {
        let gpu = self.platform.metal_device(None).unwrap();
        let target = gpu.new_texture(&self.platform.texture_descriptor(&TextureDesc {
            width: 4,
            height: 4,
            usage: 5,
            ..TextureDesc::default()
        }));
        let target = target.unwrap();
        let (icb, state) = {
            let decoder = self.device.control.decoder();
            let state = decoder.live_render_pipeline(pipeline);
            (decoder.live_icb(ICB).unwrap(), state)
        };
        assert_eq!(state.is_some(), pipeline != 0);
        let queue = gpu.new_command_queue().unwrap();
        let cb = queue.command_buffer().unwrap();
        let red = ClearColor {
            red: 1.0,
            alpha: 1.0,
            ..ClearColor::default()
        };
        let pass = RenderPassDesc::of_color(AttachmentDesc {
            load_action: 2,
            clear: red,
            ..AttachmentDesc::color(&target)
        });
        let pass = cb.render_encoder(&pass).unwrap();
        if let Some(state) = &state {
            let set = RenderCmd::SetRenderPipelineState {
                pipeline_state: Some(state),
            };
            pass.encode(set).go_on();
        }
        let execute = RenderCmd::ExecuteCommandsInBuffer {
            indirect_command_buffer: &icb,
            execution_range: NsRange::new(0, 3),
        };
        pass.encode(execute).go_on();
        pass.encode(RenderCmd::EndEncoding).go_on();
        cb.commit().unwrap();
        cb.wait_until_completed();
        assert_eq!(cb.error(), None);
        let mut texels = [[[0; 4]; 4]; 4];
        target.read_pixels(texels.as_flattened_mut().as_flattened_mut(), 16);
        texels.map(|row| {
            assert_eq!(row, [row[0]; 4], "{texels:?}");
            row[0]
        })
    }

    /// The GPU addresses of the buffers.
    fn addresses(&self) -> [Option<u64>; 3] {
        [PRIVATE, SHARED, MANAGED].map(|obj_id| self.device.decoder_gpu_address(obj_id))
    }

    /// The VM suspended, its device gone, and resumed on a new one, on a stack of [`LOAD_STACK`].
    fn resumed(self, ram: &guest_ram::Ram) -> Vm {
        let bytes = saved(&self.device).unwrap_or_else(|refused| panic!("{}", refused.why()));
        println!("the save is {} bytes", bytes.len());
        // SAFETY: the bytes lie in the region, mapped while the device lives; nothing writes them.
        let region = [
            (0, RGFX_ALLOCATIONS_OFFSET as usize),
            (RUNS.0 as usize, RUNS.1),
        ]
        .map(|(at, length)| (at, unsafe { self.guest.read(at, length) }));
        let (produced, consumed, seqno) =
            (self.guest.produced, self.guest.consumed, self.guest.seqno);
        let Vm {
            platform, device, ..
        } = self;
        drop(device);
        platform.let_go_of_device(BOUND).unwrap();

        let mut next = Vm::made(ram, true);
        for (at, bytes) in region {
            // SAFETY: the region is as long, mapped while its device lives, and nothing else
            // writes it: the device waits for its load.
            unsafe { next.guest.write(at, &bytes) };
        }
        std::thread::scope(|scope| {
            let load = std::thread::Builder::new().stack_size(LOAD_STACK);
            let load = load.spawn_scoped(scope, || {
                loaded(&next.device, &bytes).unwrap_or_else(|refused| panic!("{}", refused.why()));
            });
            load.unwrap().join().unwrap();
        });
        next.pieces_added();
        next.guest.produced = produced;
        next.guest.consumed = consumed;
        next.guest.seqno = seqno;
        next
    }

    /// Tells the device that its host mapped the pieces it asked for so far.
    fn pieces_added(&self) {
        for at in self.pieces.try_iter() {
            self.device.pool_added(at).unwrap();
        }
    }
}

/// The answer to a take for buffers alone says whether the GPU's blocks hold anything all the same
/// (`RGFX_PRIVATE_MIXES`), as every GPU's do but one whose driver may keep a block's memory
/// compressed under a texture over it and which has other memory for buffers: a heap in the block
/// is made where it says so, and nowhere else.
#[test]
fn on_vulkan_a_take_s_answer_says_whether_its_block_for_buffers_holds_a_heap() {
    let ram = guest_ram::guest_ram(2 * HEADROOM, false);
    let Some((mut vm, ..)) = Vm::begun(&ram) else {
        return;
    };
    let gpu = vm.platform.metal_device(None).unwrap();
    let apart = gpu.facts().buffers_apart;
    println!("its blocks for buffers are kept apart: {apart}");
    drop(gpu);
    vm.send(private_take_for(1, 0x2_0000, RGFX_PRIVATE_HOLDS_BUFFERS));
    let bytes = next_event(&mut vm.guest, RGFX_EVT_PRIVATE_BLOCK);
    let block = RgfxPrivateBlock::read_from_bytes(&bytes).unwrap();
    let said = if apart { 0 } else { RGFX_PRIVATE_MIXES };
    assert_eq!((block.status, block.mixes), (RGFX_STATUS_OK, said));
    vm.send(private_heap_at(PRIVATE, block.gpu_address, 0x1_0000));
    vm.settled();
    let heap = vm.device.decoder_gpu_address(PRIVATE);
    assert_eq!(heap, (!apart).then_some(block.gpu_address));
}

/// On the Vulkan platform, a suspended guest's buffers come back at their GPU addresses in a later
/// device, with the bytes the CPU wrote and those the GPU did, and its Private texture with its
/// texels, and so again after the resumed VM is suspended. So does a Private heap, whose range a
/// load zeroes as it makes the heap again: the saved bytes come after. The Managed buffer has a GPU copy of its
/// own on a GPU with its own memory, whose bytes no CPU ever saw, and is its CPU copy's bytes on
/// one that shares the CPU's; the save comes while the guest's last CPU write, which it named,
/// waits for a commit to carry it over. Of two GPU copies, the one the GPU wrote takes the bytes
/// the resumed guest names and no other, and the one it never wrote takes the CPU's whole, as
/// before the save. What the GPU wrote through the texture over the Managed buffer, which nothing
/// had read, is in both after the load. A Private multisample texture comes back with its samples,
/// where the device saves such a texture. Where the driver gives no import of the guest's pages
/// back at its address, two Shared buffers over them, whose addresses nothing holds, come back at
/// any, with the texture over one.
/// Nothing is checked on a device that gives no address again, where no VM is suspended.
#[test]
fn on_vulkan_a_resumed_guest_s_memory_holds_what_the_cpu_and_the_gpu_wrote() {
    let page = reims_vgpu_vulkan::os::OsVm::new().page_size();
    // As much RAM as the pool's headroom at least, which bounds the pool's range
    // ([`PoolConfig::sized`]); the test uses its first pages alone.
    let ram = guest_ram::guest_ram(2 * HEADROOM, false);
    // SAFETY: the guest's second and third page, mapped while the test runs; nothing else writes
    // them while the test holds the slice, no command of the GPU's in flight.
    let cpu =
        || unsafe { std::slice::from_raw_parts_mut(ram.at.add(page as usize), 2 * page as usize) };
    cpu().fill(0x11);
    let Some((mut vm, taken, takes_imports)) = Vm::begun(&ram) else {
        return;
    };

    vm.send(resource_id_chunk(1, 0));
    vm.send(private_take(1, 0x1_0000));
    let (status, block, _) = private_block(&mut vm.guest);
    assert_eq!(status, RGFX_STATUS_OK);
    vm.send(private_buffer_at(PRIVATE, block, LENGTH));
    for create in heap_and_its_buffer(block + 0x8000) {
        vm.send(create);
    }
    vm.send(block_grant(1, SURFACE_BLOCK, SURFACE_BLOCK_SIZE));
    let first = (guest_ram::RAM - SURFACE_RAM) / page + 1;
    let mut message = surface_pages(&vm.device, page, &[(first, 2)]);
    let cache = RgfxSurfacePagesCache {
        flags: RGFX_SURFACE_PAGES_PRIVATE,
        reserved_04: 0,
    };
    message.extend_from_slice(cache.as_bytes());
    vm.send(message);
    let answer = next_event(&mut vm.guest, RGFX_EVT_COMPLETE);
    let answer = RgfxPagesAnswer::read_from_bytes(&answer).unwrap();
    assert_eq!(answer.status, RGFX_STATUS_OK);
    vm.send(buffer_over_pages(SHARED, 2 * page));
    let at_copy = taken & RGFX_FEATURE_MANAGED_AT_COPY != 0;
    let at = if at_copy {
        answer.gpu_address
    } else {
        block + 0x2000
    };
    // The guest names no address for a Managed buffer that is one copy, which lies at its bytes'.
    // It never asks for it here, so a save is made where the import does not come back there too.
    let elsewhere = at_copy && !takes_imports;
    vm.send(managed_buffer(
        MANAGED,
        SHARED,
        if at_copy { 0 } else { at },
    ));
    vm.send(texture_create(TEXTURE, 1));
    vm.send(texture_over(2, 1));
    vm.send(multisample_texture(3));
    vm.send(texture_create(RESOLVED, 4));
    if !at_copy {
        vm.send(managed_buffer(UNWRITTEN, SHARED, block + 0x4000));
    }
    vm.settled();
    let objects = if at_copy { 9 } else { 10 };
    assert_eq!(vm.device.decoder_object_count(), objects);

    vm.fill(PRIVATE, 0..LENGTH, 0x55);
    assert_eq!(vm.device.decoder_gpu_address(HEAP), Some(block + 0x8000));
    vm.fill(IN_HEAP, 0..HEAP_LENGTH, 0x5a);
    vm.fill(MANAGED, 0x800..LENGTH, 0x33);
    vm.fill(SHARED, page..2 * page, 0x22);
    vm.copy_rows(TEXTURE, 16, 8);
    vm.clear_samples();
    let samples = vm.texture(MULTISAMPLE).contents();
    println!("the multisample texture is saved: {}", samples.is_ok());
    if samples.is_err() {
        vm.send(object_destroy(MULTISAMPLE));
    }
    let one = cpu()[0x800] == 0x33;
    println!(
        "the Managed buffer is {}",
        if one { "one copy" } else { "two copies" }
    );
    assert_eq!(one, at_copy);
    cpu()[0x40..0x50].fill(0x44);
    vm.send(modified_range(MANAGED, 0x40));
    if !one {
        vm.send(modified_range(UNWRITTEN, 0x40));
    }
    vm.settled();
    // The last thing before the save, which nothing reads.
    vm.copy_rows(OVER, 12, 4);

    let mut managed = vec![0x11; LENGTH as usize];
    managed[0x40..0x50].fill(0x44);
    let mut pages = managed.clone();
    managed[0x800..0xc00].fill(0x33);
    managed[0xc00..].fill(0x55);
    if one {
        pages.clone_from(&managed);
    }
    pages.resize(page as usize, 0x11);
    pages.resize(2 * page as usize, 0x22);
    let mut texels = vec![0; TEXELS as usize];
    texels[16 * 256..24 * 256].fill(0x55);
    let kept = |vm: &Vm| {
        let [private, shared, managed] = vm.addresses();
        if elsewhere {
            assert_eq!(shared, managed, "both start the pages' view");
        }
        [
            private,
            shared.filter(|_| takes_imports),
            managed.filter(|_| !elsewhere),
        ]
    };
    let addresses = kept(&vm);
    assert_eq!(addresses[2], (!elsewhere).then_some(at));
    for _ in 0..2 {
        vm = vm.resumed(&ram);
        assert_eq!(kept(&vm), addresses);
        assert_eq!(cpu(), pages);
        assert_eq!(vm.read(OVER, LENGTH), managed);
        assert_eq!(vm.read(MANAGED, LENGTH), managed);
        if !one {
            assert_eq!(vm.read(UNWRITTEN, LENGTH), pages[..LENGTH as usize]);
        }
        assert_eq!(vm.read(SHARED, 2 * page), pages);
        assert_eq!(vm.read(PRIVATE, LENGTH), vec![0x55; LENGTH as usize]);
        assert_eq!(vm.device.decoder_gpu_address(HEAP), Some(block + 0x8000));
        let heap = vm.read(IN_HEAP, HEAP_LENGTH);
        assert!(heap.iter().all(|&byte| byte == 0x5a), "the heap's bytes");
        assert!(vm.read(TEXTURE, TEXELS) == texels, "the texture's texels");
        if samples.is_ok() {
            let cleared = CLEARED.repeat(64 * 64);
            assert!(vm.resolved() == cleared, "the texture's samples");
        }
        vm.settled();
    }
    // The resumed guest's writes reach the GPU as before: a copy the GPU wrote takes the bytes
    // the guest names, and no other; one it never wrote takes all of them.
    cpu()[0x200..0x210].fill(0x77);
    if one {
        managed[0x200..0x210].fill(0x77);
    }
    cpu()[0x40..0x50].fill(0x66);
    vm.send(modified_range(MANAGED, 0x40));
    if !one {
        vm.send(modified_range(UNWRITTEN, 0x40));
    }
    vm.settled();
    managed[0x40..0x50].fill(0x66);
    assert_eq!(vm.read(OVER, LENGTH), managed);
    assert_eq!(vm.read(MANAGED, LENGTH), managed);
    if !one {
        assert_eq!(vm.read(UNWRITTEN, LENGTH), cpu()[..LENGTH as usize]);
    }
}

/// On the Vulkan platform, buffers over blocks of the region that lie side by side, as the guest's
/// processes' copy reserves do, are ranges of one import: their addresses are as far apart as their
/// blocks. What the GPU writes through each is in the guest's bytes of that one alone, and so in a
/// later device, where they lie at their addresses again where the driver gives an import back.
/// Nothing is checked on a device that gives no address again, where no VM is suspended.
#[test]
fn on_vulkan_the_buffers_in_a_stretch_of_the_region_share_its_import_across_a_resume() {
    const AT: [u64; 3] = [0x1_0000, 0x2_3000, 0x5_0000];
    let ram = unused_ram();
    let Some((mut vm, _, takes_imports)) = Vm::begun(&ram) else {
        return;
    };
    let ids = [20, 21, 22].map(|n| PRIVATE + n);
    vm.send(block_grant(1, SURFACE_BLOCK, 0x10_0000));
    for (id, at) in ids.into_iter().zip(AT) {
        vm.send(buffer_over_host_memory(id, SURFACE_BLOCK + at, LENGTH));
    }
    vm.settled();
    let addresses = |vm: &Vm| ids.map(|id| vm.device.decoder_gpu_address(id).unwrap());
    let before = addresses(&vm);
    for value in [0x11, 0x44, 0x77] {
        let now = addresses(&vm);
        assert_eq!(now.map(|at| at - now[0]), AT.map(|at| at - AT[0]));
        if takes_imports {
            assert_eq!(now, before);
        }
        for (n, id) in (0..).zip(ids) {
            vm.fill(id, 0..LENGTH, value + n);
        }
        for (n, (id, at)) in (0..).zip(ids.into_iter().zip(AT)) {
            // SAFETY: the bytes lie in the region, mapped while the device lives, and the fills
            // that wrote them completed.
            let bytes = unsafe {
                vm.guest
                    .read((SURFACE_BLOCK + at) as usize, LENGTH as usize)
            };
            assert_eq!(bytes, vec![value + n; LENGTH as usize]);
            assert_eq!(vm.read(id, LENGTH), bytes);
        }
        vm = vm.resumed(&ram);
    }
}

/// A record of an `ICB_WRITE`: `op`, of body `body`, on command `index`.
fn icb_record(index: u32, op: u16, body: &[u8]) -> Vec<u8> {
    let head = RgfxIcbRecord {
        op,
        size: (size_of::<RgfxIcbRecord>() + body.len()) as u16,
        command_index: index,
    };
    [head.as_bytes(), body].concat()
}

/// The body of a plain draw of `count` vertices as `MTLPrimitiveType` `primitive_type`.
fn plain_draw(primitive_type: u32, count: u32) -> RgfxIcbDraw {
    RgfxIcbDraw {
        primitive_type,
        vertex_count: count,
        instance_count: 1,
        ..RgfxIcbDraw::default()
    }
}

/// The RAM of a test that uses none of it: the pool's headroom, which bounds the pool's range.
fn unused_ram() -> guest_ram::Ram {
    guest_ram::guest_ram(2 * HEADROOM, false)
}

/// On the Vulkan platform, the commands of an indirect command buffer that inherits its pipeline
/// state draw after a VM's resume what they drew before: the lines of a plain and of an indexed
/// draw stay lines, and the barrier of the second is kept, and so again after the resumed VM is
/// suspended. Nothing is checked on a device that gives no address again, or that makes no such
/// buffer.
#[test]
fn on_vulkan_a_resumed_guest_s_indirect_lines_are_lines() {
    let ram = unused_ram();
    let Some((mut vm, ..)) = Vm::begun(&ram) else {
        return;
    };
    if !vm.draws_indirectly(RGFX_ICB_INHERIT_PIPELINE_STATE) {
        return;
    }
    let line = plain_draw(1, 2);
    vm.encodes(0, (0, 0, GREEN), (RGFX_ICB_OP_DRAW, line.as_bytes()), false);
    let indexed = RgfxIcbDrawIndexed {
        primitive_type: 1,
        index_count: 2,
        index_type: 0,
        instance_count: 1,
        index_buffer_obj_id: PRIVATE,
        index_buffer_offset: INDICES,
        ..RgfxIcbDrawIndexed::default()
    };
    let indexed = (RGFX_ICB_OP_DRAW_INDEXED, indexed.as_bytes());
    vm.encodes(1, (0, 2, BLUE), indexed, true);
    let rows = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 0, 0, 255],
    ];
    assert_eq!(vm.executed(EVERY), rows);
    let kept = |vm: &Vm| header_of(&saved(&vm.device).unwrap()).kept_commands;
    let before = kept(&vm);
    let barriers: Vec<_> = (before[0].kept.iter())
        .map(|run| (run.first, run.count, run.barrier))
        .collect();
    assert_eq!(barriers, [(0, 1, false), (1, 1, true)]);
    for _ in 0..2 {
        vm = vm.resumed(&ram);
        assert_eq!(vm.executed(EVERY), rows);
        assert_eq!(kept(&vm), before);
    }
}

/// On the Vulkan platform, the commands of an indirect command buffer that set their own pipeline
/// states draw with them after a VM's resume, a triangle and then a strip of lines over it, in an
/// encoder with none set. A command that holds a state its guest let go of refuses the save, also
/// once the guest gave the state's id to another; with the buffer gone the VM is suspended again.
/// Nothing is checked on a device that gives no address again, or that makes no such buffer.
#[test]
fn on_vulkan_a_resumed_guest_s_indirect_commands_draw_with_their_own_states() {
    let ram = unused_ram();
    let Some((mut vm, ..)) = Vm::begun(&ram) else {
        return;
    };
    if !vm.draws_indirectly(0) {
        return;
    }
    let (triangle, strip) = (plain_draw(3, 3), plain_draw(2, 2));
    let triangle = (RGFX_ICB_OP_DRAW, triangle.as_bytes());
    vm.encodes(0, (EVERY, 4, GREEN), triangle, false);
    let strip = (RGFX_ICB_OP_DRAW, strip.as_bytes());
    vm.encodes(2, (BLUES, 0, BLUE), strip, true);
    let mut rows = [[0, 255, 0, 255]; 4];
    rows[1] = [0, 255, 255, 255];
    assert_eq!(vm.executed(0), rows);
    for _ in 0..2 {
        vm = vm.resumed(&ram);
        assert_eq!(vm.executed(0), rows);
    }

    let refused = |vm: &Vm| {
        let refused = saved(&vm.device).unwrap_err();
        assert!(refused.why().contains("let go of"), "{}", refused.why());
    };
    vm.send(object_destroy(BLUES));
    vm.settled();
    refused(&vm);
    vm.pipeline(BLUES, 2);
    refused(&vm);
    vm.send(object_destroy(ICB));
    vm.settled();
    vm.resumed(&ram);
}

/// On the Vulkan platform, the dispatches of an indirect command buffer run after a VM's resume as
/// before it, and so again after the resumed VM is suspended: one by threadgroups, one by threads
/// that leave its last threadgroup partly filled, behind the barrier that makes it read what the
/// first wrote, and one with threadgroup memory, each with its own pipeline state; the command
/// between them never encoded runs nothing. One that holds a state its guest let go of refuses the
/// save, and with the buffer gone the VM is suspended again. Nothing is checked on a device that
/// gives no address again, or that makes no such buffer.
#[test]
fn on_vulkan_a_resumed_guest_s_indirect_dispatches_run_again() {
    const OUT: [u64; 3] = [0x400, 0x500, 0x600];
    let ram = unused_ram();
    let Some((mut vm, ..)) = Vm::begun(&ram) else {
        return;
    };
    if !vm.dispatches_indirectly() {
        return;
    }
    let groups = (RGFX_ICB_OP_DISPATCH_THREADGROUPS, 2, 2);
    vm.encodes_dispatch(0, EVERY, &[OUT[0], INDICES], &[], groups);
    let threads = (RGFX_ICB_OP_DISPATCH_THREADS, 4, 3);
    let barrier: (u16, &[u8]) = (RGFX_ICB_OP_COMPUTE_SET_BARRIER, &[]);
    vm.encodes_dispatch(1, EVERY, &[OUT[1], OUT[0]], &[barrier], threads);
    let memory = RgfxIcbThreadgroupMemory {
        length: 16,
        index: 0,
    };
    let memory = (RGFX_ICB_OP_THREADGROUP_MEMORY, memory.as_bytes());
    let group = (RGFX_ICB_OP_DISPATCH_THREADGROUPS, 1, 4);
    vm.encodes_dispatch(3, BLUES, &[OUT[2]], &[memory], group);

    let ran = [[8, 9, 10, 11], [9, 10, 11, 12], [9, 6, 3, 0]];
    assert_eq!(vm.dispatched(OUT), ran);
    let kept = |vm: &Vm| header_of(&saved(&vm.device).unwrap()).kept_commands;
    let before = kept(&vm);
    for _ in 0..2 {
        vm = vm.resumed(&ram);
        assert_eq!(vm.dispatched(OUT), ran);
        assert_eq!(kept(&vm), before);
    }

    vm.send(object_destroy(BLUES));
    vm.settled();
    let refused = saved(&vm.device).unwrap_err();
    assert!(refused.why().contains("let go of"), "{}", refused.why());
    vm.send(object_destroy(ICB));
    vm.settled();
    vm.resumed(&ram);
}

/// On the Vulkan platform, an app's kernel gives indirect dispatches their pipelines by the numbers
/// the app wrote into an argument buffer, and a resumed VM's pipelines have the numbers theirs had:
/// the commands run as before, and so do those the kernel gives their pipelines again from the same
/// bytes. A pipeline made after the resume has a number of its own. Commands that name one the guest
/// let go of run nothing, and refuse the save. Nothing is checked on a device that gives no address
/// again, or that makes no such buffer.
#[test]
fn on_vulkan_a_resumed_guest_s_kernel_gives_dispatches_the_same_pipelines() {
    let ram = unused_ram();
    let Some((mut vm, ..)) = Vm::begun(&ram) else {
        return;
    };
    if !vm.dispatches_indirectly() {
        return;
    }
    vm.states_by_number();
    vm.gives_states(4);
    let (sum, product) = ([12, 13, 14, 15], [21, 24, 27, 30]);
    let ran = [sum, product, sum, product];
    assert_eq!(vm.dispatched(GIVEN), ran);
    let numbers = |vm: &Vm| [ADDS, MULTIPLIES].map(|id| vm.device.control.decoder().numbers_of(id));
    let before = numbers(&vm);
    for _ in 0..2 {
        vm = vm.resumed(&ram);
        assert_eq!(numbers(&vm), before);
        assert_eq!(vm.dispatched(GIVEN), ran, "as they were given");
        vm.gives_states(4);
        assert_eq!(vm.dispatched(GIVEN), ran, "given again");
    }

    let flags = RGFX_COMPUTE_PIPELINE_SUPPORT_ICB;
    vm.send(compute_pipeline(ANOTHER, KERNELS, "icb_add", flags));
    let own = vm.numbered(ANOTHER);
    assert!(before.iter().all(|&[_, id]| id != own), "{before:?}, {own}");
    vm.write(PRIVATE, HELD + 8, own.as_bytes());
    vm.gives_states(4);
    assert_eq!(
        vm.dispatched(GIVEN),
        ran,
        "the new one in the first's place"
    );
    vm.send(object_destroy(ANOTHER));
    vm.settled();
    let none = [0; 4];
    assert_eq!(vm.dispatched(GIVEN), [none, product, none, product]);
    let refused = saved(&vm.device).unwrap_err();
    assert!(refused.why().contains("let go of"), "{}", refused.why());
}

/// On the Vulkan platform, an app's kernel sizes the threadgroups and the threadgroup memory of
/// indirect dispatches by words it reads as it runs, so the host knows neither before. The save
/// holds each command's own, a resumed VM's commands run with them as before, and so again after
/// the resumed VM is suspended; and so do those the kernel sizes again. Nothing is checked on a
/// device that gives no address again, or that makes no such buffer.
#[test]
fn on_vulkan_a_resumed_guest_s_dispatches_keep_the_sizes_a_kernel_read() {
    const THREADS: [u32; 4] = [4, 2, 1, 2];
    let ram = unused_ram();
    let Some((mut vm, ..)) = Vm::begun(&ram) else {
        return;
    };
    if !vm.dispatches_indirectly() {
        return;
    }
    vm.sizes_by_word(THREADS);
    vm.gives_states(4);
    // Three times the place of the thread opposite in a threadgroup of four, of two and of one.
    let ran = [[9, 6, 3, 0], [3, 0, 9, 6], [0, 3, 6, 9], [3, 0, 9, 6]];
    assert_eq!(vm.dispatched(GIVEN), ran);
    let kept = |vm: &Vm| header_of(&saved(&vm.device).unwrap()).kept_commands;
    let before = kept(&vm);
    let runs = before.iter().flat_map(|commands| &commands.kept);
    let compute = runs.filter_map(|run| run.compute.as_ref());
    let lengths: Vec<_> = compute.map(|c| c.threadgroup_memory.as_slice()).collect();
    assert_eq!(lengths, THREADS.map(|threads| [16 * threads]), "{before:?}");
    for _ in 0..2 {
        vm = vm.resumed(&ram);
        assert_eq!(kept(&vm), before);
        assert_eq!(vm.dispatched(GIVEN), ran, "as they were sized");
    }
    // Other sizes, in the same commands of the resumed VM.
    vm.write(PRIVATE, INDICES, [2u32, 4, 2, 1].as_bytes());
    vm.gives_states(4);
    let ran = [ran[1], ran[0], ran[1], ran[2]];
    assert_eq!(vm.dispatched(GIVEN), ran, "sized again");
    vm = vm.resumed(&ram);
    assert_eq!(vm.dispatched(GIVEN), ran);
}

/// On the Vulkan platform, an app's kernel gives indirect draws their pipelines by the numbers the
/// app wrote into an argument buffer, over the ones the CPU gave them: a resumed VM's commands draw
/// with those the kernel chose, and so do the ones it gives their pipelines again from the same
/// bytes. A command that names a pipeline the guest let go of draws nothing, and refuses the save;
/// with the buffer gone the VM is suspended again. Nothing is checked on a device that gives no
/// address again, or that makes no such buffer.
#[test]
fn on_vulkan_a_resumed_guest_s_kernel_gives_draws_the_same_pipelines() {
    let ram = unused_ram();
    let Some((mut vm, ..)) = Vm::begun(&ram) else {
        return;
    };
    if !vm.draws_indirectly(0) {
        return;
    }
    let (triangle, strip) = (plain_draw(3, 3), plain_draw(2, 2));
    let triangle = (RGFX_ICB_OP_DRAW, triangle.as_bytes());
    vm.encodes(0, (EVERY, 4, GREEN), triangle, false);
    let strip = (RGFX_ICB_OP_DRAW, strip.as_bytes());
    vm.encodes(2, (EVERY, 0, BLUE), strip, true);
    let rows = |second| [[0, 255, 0, 255], second, [0, 255, 0, 255], [0, 255, 0, 255]];
    assert_eq!(vm.executed(0), rows([0, 0, 255, 255]), "the CPU's");
    vm.draw_states_by_number();
    vm.gives_states(3);
    let given = rows([0, 255, 255, 255]);
    assert_eq!(vm.executed(0), given);
    for _ in 0..2 {
        vm = vm.resumed(&ram);
        assert_eq!(vm.executed(0), given, "as they were given");
        vm.gives_states(3);
        assert_eq!(vm.executed(0), given, "given again");
    }

    vm.pipeline(ANOTHER, 2);
    let another = vm.device.control.decoder().numbers_of(ANOTHER)[1];
    vm.write(PRIVATE, HELD + 16, another.as_bytes());
    vm.gives_states(3);
    assert_eq!(vm.executed(0), given, "the new one in the second's place");
    vm.send(object_destroy(ANOTHER));
    vm.settled();
    assert_eq!(vm.executed(0), rows([0, 255, 0, 255]), "gone");
    let refused = saved(&vm.device).unwrap_err();
    assert!(refused.why().contains("let go of"), "{}", refused.why());
    vm.send(object_destroy(ICB));
    vm.settled();
    vm.resumed(&ram);
}
