//! A VM suspended and resumed on the host's GPU, through metal2vulkan-runtime: the guest's memory
//! comes back at its GPU addresses with what the CPU wrote there and what the GPU did. The first
//! device goes before the next is made, as a QEMU ends before the one that resumes its VM starts;
//! the guest's RAM stays, which a host saves itself. Each load runs on half the stack QEMU's has.

use reims_vgpu_vulkan::RtPlatform;
use reims_vgpu_vulkan::core::platform::blit::BlitCmd;
use reims_vgpu_vulkan::core::platform::os::vm::HostVm as _;
use reims_vgpu_vulkan::core::platform::render::{RenderCmd, RenderEncoder as _};
use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
use reims_vgpu_vulkan::core::platform::types::{ClearColor, MtlOrigin, MtlSize, NsRange};
use reims_vgpu_vulkan::core::platform::values::{AttachmentDesc, RenderPassDesc, ResolveDesc};

use super::records::managed_buffer;
use super::*;
use crate::pool::{BLOCK_LEN, HEADROOM, PoolConfig};
use decode::surface_pages::guest_ram;

/// How long the first device's threads have to let go of it.
const BOUND: Duration = Duration::from_secs(30);

/// The objects: a Private buffer, a Shared one over an app's own pages, a Managed one over that
/// one's bytes, a Private texture, a texture over the Managed buffer and, where a Managed buffer
/// has two copies, another over the same bytes that the GPU never writes; then a Private texture of
/// four samples, and one of one sample that it is resolved into.
const PRIVATE: u64 = 1 << RGFX_CONTEXT_OBJ_ID_SHIFT | 10;
const SHARED: u64 = PRIVATE + 1;
const MANAGED: u64 = PRIVATE + 2;
const TEXTURE: u64 = PRIVATE + 3;
const UNWRITTEN: u64 = PRIVATE + 4;
const OVER: u64 = PRIVATE + 5;
const MULTISAMPLE: u64 = PRIVATE + 6;
const RESOLVED: u64 = PRIVATE + 7;

/// The length of the Private and the Managed buffer, and of the texture's texels.
const LENGTH: u64 = 0x1000;
const TEXELS: u64 = 64 * 64 * 4;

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
        let cb = queue.command_buffer(OnFault::Die).unwrap().unwrap();
        let blit = cb.blit_encoder(OnFault::Die).unwrap().unwrap();
        for command in commands {
            blit.encode(OnFault::Die, command).unwrap().go_on();
        }
        let end = BlitCmd::EndEncoding;
        blit.encode(OnFault::Die, end).unwrap().go_on();
        cb.commit(OnFault::Die).unwrap();
        cb.wait_until_completed(OnFault::Die).unwrap();
        assert_eq!(cb.error(), None);
    }

    /// Runs a render pass of the one colour attachment `color`, with no draw, to its end.
    fn pass(&self, color: AttachmentDesc<'_, RtPlatform, ClearColor>) {
        let gpu = self.platform.metal_device(None).unwrap();
        let queue = gpu.new_command_queue().unwrap();
        let cb = queue.command_buffer(OnFault::Die).unwrap().unwrap();
        let pass = RenderPassDesc::of_color(color);
        let pass = cb.render_encoder(OnFault::Die, &pass).unwrap().unwrap();
        let end = RenderCmd::EndEncoding;
        pass.encode(OnFault::Die, end).unwrap().go_on();
        cb.commit(OnFault::Die).unwrap();
        cb.wait_until_completed(OnFault::Die).unwrap();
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

    /// The live buffer `obj_id`.
    fn buffer(&self, obj_id: u64) -> <RtPlatform as Platform>::Buffer {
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
        let out = gpu.new_buffer_of_length(OnFault::Die, length, 0);
        let out = out.unwrap().unwrap();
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

/// On the Vulkan platform, a suspended guest's buffers come back at their GPU addresses in a later
/// device, with the bytes the CPU wrote and those the GPU did, and its Private texture with its
/// texels, and so again after the resumed VM is suspended. The Managed buffer has a GPU copy of its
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
    let mut vm = Vm::made(&ram, false);
    let gpu = vm.platform.metal_device(None).unwrap();
    println!("rt's device: {}", gpu.facts().name);
    if !gpu.rt().buffer_device_address_capture_replay() || !cfg!(target_os = "linux") {
        println!("the device gives no address again; unchecked");
        return;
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

    vm.send(resource_id_chunk(1, 0));
    vm.send(private_take(1, 0x1_0000));
    let (status, block, _) = private_block(&mut vm.guest);
    assert_eq!(status, RGFX_STATUS_OK);
    vm.send(private_buffer_at(PRIVATE, block, LENGTH));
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
    // The guest places a Managed buffer that is one copy at its bytes' address, which it asks for:
    // no save is made then where the import does not come back there. Another Shared buffer over
    // the pages takes its place.
    let elsewhere = at_copy && !takes_imports;
    if elsewhere {
        vm.send(buffer_over_pages(MANAGED, LENGTH));
    } else {
        vm.send(managed_buffer(MANAGED, SHARED, at));
    }
    vm.send(texture_create(TEXTURE, 1));
    vm.send(texture_over(2, u32::from(!elsewhere)));
    vm.send(multisample_texture(3));
    vm.send(texture_create(RESOLVED, 4));
    if !at_copy {
        vm.send(managed_buffer(UNWRITTEN, SHARED, block + 0x4000));
    }
    vm.settled();
    let objects = if at_copy { 7 } else { 8 };
    assert_eq!(vm.device.decoder_object_count(), objects);

    vm.fill(PRIVATE, 0..LENGTH, 0x55);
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
    if !elsewhere {
        vm.send(modified_range(MANAGED, 0x40));
    }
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
    if !elsewhere {
        vm.send(modified_range(MANAGED, 0x40));
    }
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
