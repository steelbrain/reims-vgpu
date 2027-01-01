//! The guest's GPU objects made again by a load (`decode::record`): each test saves a device whose
//! guest holds some, loads the snapshot into a device on a platform of its own, as another process
//! is, and looks at what the guest finds there.

use std::collections::{BTreeMap, BTreeSet};

use super::*;

/// A session of VideoToolbox's paravirtual path, made again by a load.
mod paravirtual_video;

use crate::pool::{
    BlockCapture, BlockError, BlockId, BlockInfo, BlockSource, MemoryClass, ReplayIdentity,
};
use decode::record::Holds;
use decode::refused::Cause;
use reims_vgpu_graphics::wire::{RGFX_CMD_VIDEO_SESSION_CREATE, RgfxVideoSessionCreate};
use reims_vgpu_vulkan::core::platform::made_again;
use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
use reims_vgpu_vulkan::core::testkit::impls::device::SCRATCH_BUFFER;
use reims_vgpu_vulkan::core::testkit::impls::resource::{
    CONTENTS_PIECE, KEPT_ADDRESSES, MAP_PAGES,
};
use reims_vgpu_vulkan::core::testkit::{GuestRam, HeldCall, Step};

/// Blocks at addresses that go up from [`BASE`], with bytes, each taken again at its address:
/// what metal2vulkan-runtime's device gives.
#[derive(Default)]
struct Blocks {
    /// The addresses of the Shared ones.
    shared: Mutex<BTreeSet<u64>>,
    /// The address of the platform's zeros for indirect command buffers, where it has some.
    zeros: Mutex<Option<u64>>,
    /// Whether it gives no Shared block.
    no_shared: AtomicBool,
    /// Whether it has no memory for a block it is asked for again.
    full: AtomicBool,
    /// The bytes of the blocks given, by their GPU addresses, which are their numbers.
    bytes: Mutex<BTreeMap<u64, Vec<u8>>>,
}

/// The GPU address of the first block.
const BASE: u64 = 1 << 44;

/// How far apart the blocks lie.
const APART: u64 = 1 << 24;

impl Blocks {
    fn give(&self, class: MemoryClass, len: u64, gpu_address: u64) -> BlockInfo {
        let zeroed = vec![0; usize::try_from(len).unwrap()];
        self.bytes.lock().insert(gpu_address, zeroed);
        if matches!(class, MemoryClass::Shared) {
            self.shared.lock().insert(gpu_address);
        }
        BlockInfo {
            id: BlockId(gpu_address),
            class,
            len,
            gpu_address,
            contents: None,
        }
    }
}

impl BlockSource for Blocks {
    fn take_block(&self, class: MemoryClass, len: u64) -> Result<BlockInfo, BlockError> {
        if matches!(class, MemoryClass::Shared) && self.no_shared.load(Ordering::SeqCst) {
            return Err(BlockError::OutOfMemory);
        }
        let last = self.bytes.lock().keys().next_back().copied();
        Ok(self.give(class, len, last.map_or(BASE, |at| at + APART)))
    }

    fn release_block(&self, block: BlockId) -> Result<(), BlockError> {
        self.bytes.lock().remove(&block.0);
        Ok(())
    }

    fn replay_identity(&self) -> Result<ReplayIdentity, String> {
        Ok(ReplayIdentity::default())
    }

    fn capture_block(&self, block: BlockId) -> Option<BlockCapture> {
        let len = self.bytes.lock().get(&block.0)?.len() as u64;
        Some(BlockCapture {
            class: match self.shared.lock().contains(&block.0) {
                true => MemoryClass::Shared,
                false => MemoryClass::Private,
            },
            alloc_len: len,
            offset: 0,
            len,
            gpu_address: block.0,
            opaque_buffer_address: block.0,
            opaque_memory_address: 0,
            imported: false,
            buffers_only: false,
            host_mapped: false,
        })
    }

    fn take_block_replayed(
        &self,
        cap: BlockCapture,
        _identity: &[u8],
    ) -> Result<BlockInfo, BlockError> {
        if self.full.load(Ordering::SeqCst) {
            return Err(BlockError::OutOfMemory);
        }
        Ok(self.give(cap.class, cap.len, cap.gpu_address))
    }

    fn command_zeros(&self) -> Result<Option<BlockCapture>, String> {
        Ok(self.zeros.lock().map(|gpu_address| BlockCapture {
            class: MemoryClass::Private,
            alloc_len: 0x1_0000,
            offset: 0,
            len: 0x1_0000,
            gpu_address,
            opaque_buffer_address: 0,
            opaque_memory_address: 0,
            imported: false,
            buffers_only: false,
            host_mapped: false,
        }))
    }

    fn replay_command_zeros(&self, cap: BlockCapture, _identity: &[u8]) -> Result<(), BlockError> {
        assert!(
            self.bytes.lock().is_empty(),
            "ahead of every object's block"
        );
        *self.zeros.lock() = Some(cap.gpu_address);
        Ok(())
    }

    fn read_private_block(
        &self,
        block: BlockId,
        to: &mut dyn FnMut(&[u8]) -> Result<(), Refused>,
    ) -> Result<(), Refused> {
        to(&self.bytes.lock()[&block.0])
    }

    fn write_private_block(
        &self,
        block: BlockId,
        from: &mut dyn FnMut(&mut [u8]) -> Result<(), Refused>,
    ) -> Result<(), Refused> {
        from(self.bytes.lock().get_mut(&block.0).unwrap())
    }
}

/// The imports of the pages blocks' views, at addresses that go up from [`VIEWS`], or at the one a
/// view made again had: what metal2vulkan-runtime's device makes of them. As a driver, it gives no
/// address twice while its first import lives.
#[derive(Default)]
struct Imports {
    /// The addresses of the live ones.
    live: Mutex<BTreeSet<u64>>,
    /// How many were made.
    made: AtomicU64,
}

/// The GPU address of the first view's import.
const VIEWS: u64 = 1 << 45;

impl Imports {
    /// What a platform imports the views with.
    fn of(self: &Arc<Self>) -> crate::platform::ViewImports<FakePlatform> {
        let imports = Arc::clone(self);
        Arc::new(move |_, _, _, _, then| {
            let n = imports.made.fetch_add(1, Ordering::SeqCst);
            let again = made_again::take_import();
            let at = again.map_or(VIEWS + n * APART, |import| import.gpu_address);
            if !imports.live.lock().insert(at) {
                return None;
            }
            let held = Arc::clone(&imports);
            let forget = Box::new(move || {
                held.live.lock().remove(&at);
                then();
            });
            Some((at, forget, crate::platform::fake_known_switch()))
        })
    }
}

/// A device whose guest can be suspended, with its guest.
struct Machine {
    /// Whether its GPU shares the CPU's memory.
    unified: bool,
    /// Whether its platform gives an import back at its address.
    takes_imports: bool,
    device: GraphicsDevice<FakePlatform>,
    platform: Arc<FakePlatform>,
    blocks: Arc<Blocks>,
    imports: Arc<Imports>,
    guest: Guest,
    /// The guest's RAM, [`RAM_PAGES`] pages from [`SURFACE_RAM`], mapped while the device lives.
    ram: GuestRam,
    /// What makes the host's side of VideoToolbox's paravirtual path, where it has one.
    videos: Option<Videos>,
}

/// What makes a [`Machine`]'s host's side of VideoToolbox's paravirtual path.
type Videos = Arc<dyn Fn() -> paravirt::Host>;

/// How many pages of RAM a [`Machine`]'s guest has.
const RAM_PAGES: u64 = 16;

/// The first page of a run of pages that are not resident ([`Machine::named`]): past the RAM.
const ZEROS: u64 = RAM_PAGES;

impl Machine {
    /// A device on a platform of its own, made to load a snapshot where `loads`, whose platform
    /// gives an import back at its address where `takes_imports`.
    fn made(loads: bool, unified: bool, takes_imports: bool) -> Machine {
        Machine::made_with(loads, unified, takes_imports, None)
    }

    /// [`Self::made`], with the host's side of VideoToolbox's paravirtual path `videos` makes.
    fn made_with(
        loads: bool,
        unified: bool,
        takes_imports: bool,
        videos: Option<Videos>,
    ) -> Machine {
        let platform = Arc::new(FakePlatform::new());
        platform.device().set_unified_memory(unified);
        let blocks = Arc::new(Blocks::default());
        let source = Arc::clone(&blocks);
        crate::platform::fake_block_source(&platform, source);
        let imports = Arc::new(Imports::default());
        crate::platform::fake_view_imports(&platform, imports.of());
        platform.world().give_import_captures(takes_imports);
        platform.world().set_auto_complete(Some(CompleteOn::Thread));
        let page = platform.vm().page_size();
        let ram = GuestRam::with_range(SURFACE_RAM, RAM_PAGES * page).unwrap();
        platform.fake_vm().adopt(&ram);
        let mut map = crate::MemoryMap::new();
        for r in ram.ranges() {
            // SAFETY: the fake RAM stays mapped while the machine, which holds it, lives.
            unsafe {
                map.push(
                    r.physical_address,
                    r.physical().physical_length,
                    r.host().as_ptr(),
                );
            }
        }
        let config = GraphicsConfig {
            loads_snapshot: loads,
            memory_map: Some(map),
            vt: videos.as_ref().map(|make| Arc::new(make())),
            ..GraphicsConfig::default()
        };
        let device = GraphicsDevice::with_platform(Arc::clone(&platform), config).unwrap();
        let guest = Guest::new(&device);
        Machine {
            unified,
            takes_imports,
            device,
            platform,
            blocks,
            imports,
            guest,
            ram,
            videos,
        }
    }

    /// One whose guest's driver is up.
    fn booted() -> Machine {
        Machine::booted_taking(0)
    }

    /// [`Self::booted`], the driver having taken the bits `ext` of `FEATURES_EXT`.
    fn booted_taking(ext: u32) -> Machine {
        Machine::booted_on(true, ext)
    }

    /// [`Self::booted_taking`], on a GPU that shares the CPU's memory where `unified`.
    fn booted_on(unified: bool, ext: u32) -> Machine {
        Machine::made(false, unified, true).up(0, ext)
    }

    /// One whose guest's driver took `IMPORT_ADDRESSES_LATER`, on a platform that gives no import
    /// back at its address.
    fn booted_elsewhere() -> Machine {
        let later = u64::from(RGFX_FEATURE_IMPORT_ADDRESSES_LATER);
        Machine::made(false, true, false).up(later, 0)
    }

    /// This one, its guest's driver up, which took `also` beside the features each takes and the
    /// bits `ext` of `FEATURES_EXT`.
    fn up(self, also: u64, ext: u32) -> Machine {
        let device = &self.device;
        let surfaces =
            RGFX_FEATURE_SURFACE_PAGES | RGFX_FEATURE_SURFACE_CACHE | RGFX_FEATURE_SURFACE_DEFERRED;
        let taken = u64::from(surfaces)
            | RGFX_FEATURE_SURFACE_DEFERRED_CARRY
            | RGFX_FEATURE_PRIVATE_BLOCKS
            | RGFX_FEATURE_IMPORT_ADDRESSES
            | also
            | pages_16k_here();
        // The high half first: a host of 16 KiB pages offers the RAM's features to a driver that
        // took `PAGES_16K` alone.
        device.mmio_write(RGFX_REG_DRIVER_FEATURES_HI.into(), (taken >> 32) as u32);
        device.mmio_write(RGFX_REG_DRIVER_FEATURES_LO.into(), taken as u32);
        device.mmio_write(RGFX_REG_DRIVER_FEATURES_EXT.into(), ext);
        device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
        self
    }

    /// Sends `message`, which has no answer.
    fn send(&mut self, message: Vec<u8>) {
        self.guest.send(&self.device, message);
    }

    /// Sends `message`, whose answer is a `COMPLETE`: its status.
    fn answered(&mut self, message: Vec<u8>) -> u32 {
        answered(&self.device, &mut self.guest, message)
    }

    /// Sends `message`, whose answer is an event of `type`: the event.
    fn asked(&mut self, message: Vec<u8>, r#type: u32) -> Vec<u8> {
        self.send(message);
        next_event(&mut self.guest, r#type)
    }

    /// Waits for `context`'s messages so far to be carried out.
    fn settled(&mut self, context: u32) {
        carried_out_of(&self.device, &mut self.guest, context);
    }

    fn library(&mut self, obj_id: u64) {
        make_library(&self.device, &mut self.guest, obj_id);
    }

    /// Sends `create`, a pipeline's, of `obj_id`.
    fn pipeline(&mut self, obj_id: u64, create: Vec<u8>) {
        self.send(create);
        expect_reflection(&mut self.guest, obj_id, RGFX_PIPELINE_OK);
    }

    fn sampler(&mut self, obj_id: u64) {
        let status = sampler_answered(&self.device, &mut self.guest, obj_id);
        assert_eq!(status, RGFX_STATUS_OK);
    }

    /// The answer to the guest's ask where no-copy buffer `obj_id` lies: its status and the GPU
    /// address.
    fn address_of(&mut self, obj_id: u64) -> (u32, u64) {
        let mut ask = RgfxPagesBufferAddress::default();
        (ask.header.r#type, ask.obj_id) = (RGFX_CMD_PAGES_BUFFER_ADDRESS, obj_id);
        let answer = self.asked(ask.as_bytes().to_vec(), RGFX_EVT_COMPLETE);
        let answer = RgfxPagesAnswer::read_from_bytes(&answer).unwrap();
        (answer.status, answer.gpu_address)
    }

    /// A Private block of `context`'s, its bytes `with`: its GPU address.
    fn block(&mut self, context: u32, with: u8) -> u64 {
        self.send(private_take(context, 0x1_0000));
        let (status, at, length) = private_block(&mut self.guest);
        assert_eq!((status, length), (RGFX_STATUS_OK, 0x1_0000));
        self.blocks.bytes.lock().get_mut(&at).unwrap().fill(with);
        at
    }

    /// The bytes of a page of the guest's RAM.
    fn page(&self) -> u64 {
        self.platform.vm().page_size()
    }

    /// Context `context`'s pages block at region offset `block`, granted here, over `runs` of the
    /// guest's RAM, each a page and how many follow it, its process mapping them as `flags` say:
    /// the GPU address its answer gives it.
    fn pages_block(&mut self, context: u32, block: u64, runs: &[(u64, u64)], flags: u32) -> u64 {
        self.send(block_grant(context, block, SURFACE_BLOCK_SIZE));
        let message = self.named(context, block, runs, RGFX_SURFACE_PAGES_PRIVATE | flags);
        let answer = self.asked(message, RGFX_EVT_COMPLETE);
        let answer = RgfxPagesAnswer::read_from_bytes(&answer).unwrap();
        assert_eq!(answer.status, RGFX_STATUS_OK);
        answer.gpu_address
    }

    /// The IOSurface block at region offset `block` of context 1's, which holds it, named over
    /// `runs` of the guest's RAM, as `flags` say.
    fn surface(&mut self, block: u64, runs: &[(u64, u64)], flags: u32) {
        let message = self.named(1, block, runs, flags);
        assert_eq!(self.answered(message), RGFX_STATUS_OK);
        self.device.control.decoder().flush_surfaces();
        assert!(self.cached(block), "the block has a device cache");
    }

    /// Whether the block at `block` has a device cache.
    fn cached(&self, block: u64) -> bool {
        self.device.control.decoder().caches().has(block)
    }

    /// A `SURFACE_PAGES` of context `context`'s block at region offset `block` over `runs`, with
    /// `flags`, its runs, each a page and how many follow it, or [`ZEROS`] and how many are not
    /// resident, written into the block's second half here.
    fn named(&self, context: u32, block: u64, runs: &[(u64, u64)], flags: u32) -> Vec<u8> {
        let mut message = surface_pages(&self.device, self.page(), runs);
        let mut pages = RgfxSurfacePages::read_from_bytes(&message).unwrap();
        // The runs [`surface_pages`] wrote, read as the message is taken, before the next's.
        for (n, _) in runs.iter().enumerate().filter(|(_, run)| run.0 == ZEROS) {
            let at = pages.runs_offset as usize + n * size_of::<RgfxPageRun>();
            // SAFETY: the run lies in the block, in the region, mapped while the device lives;
            // its address is its first field.
            unsafe {
                let address = self.device.region_base().add(at).cast::<u64>();
                address.write_unaligned(RGFX_PAGE_RUN_ZEROS);
            }
        }
        (pages.context, pages.block_offset) = (context, block);
        let runs_offset = block + SURFACE_BLOCK_SIZE / 2;
        // SAFETY: both blocks lie in the region, mapped while the device lives, and apart where
        // they are not one; nothing of the host's writes them.
        unsafe {
            std::ptr::copy(
                self.device.region_base().add(pages.runs_offset as usize),
                self.device.region_base().add(runs_offset as usize),
                size_of_val(runs),
            );
        }
        pages.runs_offset = runs_offset;
        message = pages.as_bytes().to_vec();
        let cache = RgfxSurfacePagesCache {
            flags,
            reserved_04: 0,
        };
        message.extend_from_slice(cache.as_bytes());
        message
    }

    /// Context `context`'s queue `n`, its rings the `at`th pair of the region's.
    fn queue(&mut self, context: u32, n: u64, at: u64) -> QueueRing {
        let submit = RGFX_CONTEXT_ALLOCATIONS_OFFSET + at * 0x4_0000;
        let rings = (submit, submit + 0x2_0000);
        let (device, guest) = (&self.device, &mut self.guest);
        let made = create_queue(device, guest, context, n, rings, 0x1_0000, 0);
        assert_eq!(made, RGFX_STATUS_OK);
        handle_made(&self.device, submit);
        QueueRing::new(&self.device, rings.0, rings.1, 0x1_0000)
    }

    /// What the guest sees of its objects: each one's id and kind, and the numbers it read of it.
    fn objects(&self) -> Vec<(u64, &'static str, [u64; 2])> {
        let decoder = self.device.control.decoder();
        let mut objects: Vec<_> = (self.device.decoder_objects().into_iter())
            .map(|(obj_id, kind)| (obj_id, kind, decoder.numbers_of(obj_id)))
            .collect();
        objects.sort_unstable();
        objects
    }

    /// The machine suspended and resumed in another process: every object is there as the guest
    /// held it, but for the address of one over an import where the platform gives none back, every
    /// block with its bytes, and a save of the resumed one holds what the first did.
    fn resumed(&self) -> Machine {
        let (next, bytes) = self.loaded_elsewhere();
        let objects = |machine: &Machine| {
            let mut objects = machine.objects();
            if !self.takes_imports {
                objects.iter_mut().for_each(|object| object.2 = [0, 0]);
            }
            objects
        };
        // A `Managed` texture given a copy of its own had no number the guest read, and comes back
        // at the guest's index (`decode::own_copy`).
        let unread: Vec<u64> = (self.objects().iter())
            .filter(|(_, kind, numbers)| *kind == "Texture" && *numbers == [0, 0])
            .map(|(obj_id, ..)| *obj_id)
            .collect();
        let mut again = objects(&next);
        for object in again.iter_mut().filter(|o| unread.contains(&o.0)) {
            object.2 = [0, 0];
        }
        assert_eq!(again, objects(self));
        assert_eq!(*next.blocks.bytes.lock(), *self.blocks.bytes.lock());
        let refused = |machine: &Machine| machine.device.decoder_refused_causes();
        assert_eq!(refused(&next), refused(self));
        let first = header_of(&bytes);
        let mut second = header_of(&saved(&next.device).unwrap());
        for record in (second.live_records.iter_mut()).filter(|r| unread.contains(&r.obj_id)) {
            record.numbers = [0, 0];
        }
        assert_eq!(second.live_records, first.live_records);
        assert_eq!(second.surface_pages, first.surface_pages);
        assert_eq!(second.libraries, first.libraries);
        assert_eq!(second.shares, first.shares);
        assert_eq!(second.object_blocks, first.object_blocks);
        assert_eq!(second.command_zeros, first.command_zeros);
        assert_eq!(second.dropped_commands, first.dropped_commands);
        next
    }

    /// The machine suspended and loaded in another process, and the save it was loaded from.
    fn loaded_elsewhere(&self) -> (Machine, Vec<u8>) {
        let (mut next, bytes) = self.saved_elsewhere();
        loaded(&next.device, &bytes).unwrap_or_else(|refused| panic!("{}", refused.why()));
        next.guest.produced = self.guest.produced;
        next.guest.consumed = self.guest.consumed;
        next.guest.seqno = self.guest.seqno;
        (next, bytes)
    }

    /// A machine made to load this one's save, which holds its memory, and the save.
    fn saved_elsewhere(&self) -> (Machine, Vec<u8>) {
        let videos = self.videos.clone();
        let next = Machine::made_with(true, self.unified, self.takes_imports, videos);
        // What it would pick itself is the other way about: what the guest was told is kept.
        let answer = self.platform.world().in_place_answer();
        next.platform.world().answer_in_place(answer.map(|a| !a));
        let mut bytes = Vec::new();
        let written = self.device.snapshot_save(&mut |saved| {
            // While the device stands still, as a video goes on after the save, and may post to it.
            if bytes.is_empty() {
                self.moves_memory_to(&next);
            }
            bytes.extend_from_slice(saved);
            true
        });
        assert!(written.is_ok());
        (next, bytes)
    }

    /// Copies the guest's RAM and the region, the VM's memory, which its host moves, to `next`'s.
    fn moves_memory_to(&self, next: &Machine) {
        for range in self.ram.ranges() {
            let mut bytes = vec![0; usize::try_from(range.physical().physical_length).unwrap()];
            let at = range.physical_address;
            assert!(self.ram.read(at, &mut bytes) && next.ram.write(at, &bytes));
        }
        for (at, length) in [
            (0, RGFX_ALLOCATIONS_OFFSET as usize),
            (RGFX_CONTEXT_ALLOCATIONS_OFFSET as usize, 0x10_0000),
        ] {
            // SAFETY: both regions are longer, mapped while their devices live, and nothing else
            // writes either: the first stands still and its guest sends nothing, and the second has
            // no guest yet.
            unsafe {
                let from = self.device.region_base().add(at).cast_const();
                let to = next.device.region_base().add(at);
                std::ptr::copy_nonoverlapping(from, to, length);
            }
        }
    }

    /// `ring` of the machine this one was resumed from, as its guest goes on with it here.
    fn ring(&self, ring: &QueueRing) -> QueueRing {
        let mut on = QueueRing::new(&self.device, ring.submit_off, ring.complete_off, ring.data);
        (on.produced, on.consumed) = (ring.produced, ring.consumed);
        on
    }

    /// Saves the device, which nothing refuses.
    fn allowed(&self) {
        let refused = saved(&self.device).err();
        assert_eq!(refused.as_ref().map(Refused::why), None, "a save refused");
    }

    /// The save's refusal.
    fn refused(&self) -> String {
        saved(&self.device).unwrap_err().why().to_owned()
    }
}

/// A `FENCE_CREATE` of `obj_id`.
fn fence_create(obj_id: u64) -> Vec<u8> {
    let mut create = event_create(obj_id);
    create[..4].copy_from_slice(&RGFX_CMD_FENCE_CREATE.to_le_bytes());
    create
}

/// A `DEPTH_STENCIL_CREATE` of `obj_id`.
fn depth_stencil_create(obj_id: u64) -> Vec<u8> {
    let mut create = RgfxDepthStencilCreate::default();
    create.header.r#type = RGFX_CMD_DEPTH_STENCIL_CREATE;
    create.obj_id = obj_id;
    create.as_bytes().to_vec()
}

/// A `DYNAMIC_LIBRARY_CREATE` of `obj_id` from library `library`.
fn dynamic_library_create(obj_id: u64, library: u64) -> Vec<u8> {
    let mut create = RgfxDynamicLibraryCreate::default();
    create.header.r#type = RGFX_CMD_DYNAMIC_LIBRARY_CREATE;
    create.obj_id = obj_id;
    create.library_obj_id = library;
    create.as_bytes().to_vec()
}

/// A `FUNCTION_HANDLE_CREATE` of `obj_id`, of library `library`'s `fp_add1` among the functions
/// `pipeline` links.
fn function_handle_create(obj_id: u64, pipeline: u64, library: u64) -> Vec<u8> {
    let name = b"fp_add1\0";
    let mut create = RgfxFunctionHandleCreate::default();
    create.header.r#type = RGFX_CMD_FUNCTION_HANDLE_CREATE;
    create.obj_id = obj_id;
    create.pipeline_obj_id = pipeline;
    create.function.library_obj_id = library;
    create.function.name_offset = size_of::<RgfxFunctionHandleCreate>() as u32;
    create.function.name_len = 7;
    create.function.list = RGFX_LINKED_FUNCTIONS;
    let mut bytes = create.as_bytes().to_vec();
    bytes.extend_from_slice(name);
    bytes
}

/// A `RATE_MAP_CREATE`, or a `RATE_MAP_RESET` by `type`, of `obj_id`: a screen `width` wide of one
/// layer of one sample each way.
fn rate_map(r#type: u32, obj_id: u64, width: u32) -> Vec<u8> {
    let head = size_of::<RgfxRateMapCreate>();
    let mut create = RgfxRateMapCreate::default();
    create.header.r#type = r#type;
    create.obj_id = obj_id;
    create.screen_width = width.into();
    create.screen_height = 64;
    create.layer_count = 1;
    create.layers_offset = head as u32;
    let layer = RgfxRateMapLayer {
        horizontal_count: 1,
        vertical_count: 1,
        samples_offset: (head + size_of::<RgfxRateMapLayer>()) as u32,
        reserved_0c: 0,
    };
    let mut bytes = create.as_bytes().to_vec();
    bytes.extend_from_slice(layer.as_bytes());
    bytes.extend_from_slice(&[1.0_f32.to_bits(); 2].map(u32::to_le_bytes).concat());
    bytes
}

/// A placement heap `obj_id` of 32 KiB at `gpu_address`.
fn placement_heap_at(obj_id: u64, gpu_address: u64) -> Vec<u8> {
    let bytes = private_heap_at(obj_id, gpu_address, 0x8000);
    let mut create = RgfxHeapCreate::read_from_bytes(&bytes).unwrap();
    create.heap_type = 1;
    create.as_bytes().to_vec()
}

/// A buffer `obj_id` of 4 KiB at `offset` of heap `heap`.
fn buffer_in_heap(obj_id: u64, heap: u64, offset: u64) -> Vec<u8> {
    let mut create = RgfxBufferAtOffset::default();
    create.header.r#type = RGFX_CMD_BUFFER_AT_OFFSET;
    create.obj_id = obj_id;
    create.heap_obj_id = heap;
    create.offset = offset;
    create.length = 0x1000;
    create.options = HEAP_PRIVATE;
    create.as_bytes().to_vec()
}

/// A buffer `obj_id` of a page at `offset` of the pages block at `block`, at the host's address.
fn buffer_over_block(vm: &Machine, obj_id: u64, block: u64, offset: u64) -> Vec<u8> {
    let bytes = buffer_over_pages(obj_id, vm.page());
    let mut create = RgfxBufferOverPages::read_from_bytes(&bytes).unwrap();
    (create.block_offset, create.offset) = (block, offset);
    create.as_bytes().to_vec()
}

/// A placement heap `obj_id` of 32 KiB over the region's bytes at `offset`.
fn region_heap(obj_id: u64, offset: u64) -> Vec<u8> {
    let bytes = heap_over_host_memory(obj_id, offset, 0x8000);
    let mut create = RgfxHeapOverHostMemory::read_from_bytes(&bytes).unwrap();
    create.heap_type = 1;
    create.as_bytes().to_vec()
}

/// A Shared buffer `obj_id` of 4 KiB at `offset` of the Shared heap `heap`.
fn buffer_in_region_heap(obj_id: u64, heap: u64, offset: u64) -> Vec<u8> {
    let mut create =
        RgfxBufferAtOffset::read_from_bytes(&buffer_in_heap(obj_id, heap, offset)).unwrap();
    create.options = 0;
    create.as_bytes().to_vec()
}

/// A Private texture `obj_id` of resource id `resource_id` at the start of heap `heap`.
fn texture_in_heap(obj_id: u64, resource_id: u64, heap: u64) -> Vec<u8> {
    let bytes = texture_create(obj_id, resource_id);
    let mut create = RgfxTextureCreate::read_from_bytes(&bytes).unwrap();
    create.heap_obj_id = heap;
    create.desc.options = HEAP_PRIVATE;
    create.as_bytes().to_vec()
}

/// A view `obj_id`, of resource id `resource_id`, of the whole of texture `parent`.
fn texture_view(obj_id: u64, resource_id: u64, parent: u64) -> Vec<u8> {
    let mut view = RgfxTextureView::default();
    view.header.r#type = RGFX_CMD_TEXTURE_VIEW;
    view.obj_id = obj_id;
    view.parent_obj_id = parent;
    view.resource_id = resource_id;
    view.pixel_format = 80;
    view.as_bytes().to_vec()
}

/// One object of every kind a load makes again comes back under its id, its GPU address and the
/// numbers the guest read of it the same, its memory with its bytes, and its command queue goes on
/// from where its rings stood; and the resumed VM is suspended and resumed again
#[test]
fn every_kind_a_load_makes_again_comes_back_as_the_guest_holds_it() {
    let mut vm = Machine::booted();
    let ring = vm.queue(1, 1, 0);
    vm.send(event_create(obj(1, 10)));
    vm.send(fence_create(obj(1, 11)));
    vm.send(shared_event_create(obj(1, 12), 41));
    vm.send(depth_stencil_create(obj(1, 13)));
    vm.sampler(obj(1, 14));
    vm.library(obj(1, 15));
    let library = obj(1, 15);
    let (render, compute) = (obj(1, 16), obj(1, 17));
    vm.pipeline(render, render_pipeline_create(render, library));
    vm.pipeline(compute, compute_pipeline_create(compute, library));
    let state = vm.asked(
        function_handle_create(obj(1, 18), compute, library),
        RGFX_EVT_FUNCTION_POINTER_STATE,
    );
    let state = RgfxFunctionPointerState::read_from_bytes(&state).unwrap();
    assert_eq!(state.status, RGFX_STATUS_OK);
    let made = vm.answered(dynamic_library_create(obj(1, 19), library));
    assert_eq!(made, RGFX_STATUS_OK);
    let create = rate_map(RGFX_CMD_RATE_MAP_CREATE, obj(1, 20), 64);
    let state = vm.asked(create, RGFX_EVT_RATE_MAP_STATE);
    let state = RgfxRateMapState::read_from_bytes(&state).unwrap();
    assert_eq!(state.status, RGFX_STATUS_OK);
    let block = vm.block(1, 0xa5);
    vm.send(private_buffer_at(obj(1, 21), block + 0x1000, 0x1000));
    vm.send(placement_heap_at(obj(1, 22), block + 0x8000));
    vm.send(buffer_in_heap(obj(1, 23), obj(1, 22), 0x2000));
    vm.settled(1);
    assert_eq!(vm.device.decoder_object_count(), 15);
    let address = |vm: &Machine, n| vm.device.decoder_gpu_address(obj(1, n));
    assert_eq!(address(&vm, 23), Some(block + 0xa000));

    let vm = vm.resumed();
    assert_eq!(address(&vm, 21), Some(block + 0x1000));
    assert_eq!(address(&vm, 23), Some(block + 0xa000));
    let mut ring = vm.ring(&ring);
    ring.send(&vm.device, command_buffer(obj(1, 1), 100));
    let done = (RGFX_EVT_CB_COMPLETE, 100, u64::from(RGFX_CB_OK));
    assert_eq!(ring_events(&vm.platform, &mut ring, 1), [done]);

    let mut vm = vm.resumed();
    // The guest goes on as before: the library is there for another pipeline of it.
    let another = obj(1, 24);
    vm.pipeline(another, compute_pipeline_create(another, library));
}

/// A create or query of ring 0's the platform raises at is answered refused, at its seqno, by the
/// event it is answered by: a sampler's, an indirect command buffer's, a rate map's create and its
/// query, a function handle's and a dynamic library's
#[test]
fn a_ring_0_create_the_platform_raises_at_is_answered_refused() {
    let mut vm = Machine::booted();
    let (library, pipeline, map) = (obj(1, 10), obj(1, 11), obj(1, 12));
    vm.library(library);
    vm.pipeline(pipeline, compute_pipeline_create(pipeline, library));
    let create = |obj_id| rate_map(RGFX_CMD_RATE_MAP_CREATE, obj_id, 64);
    vm.asked(create(map), RGFX_EVT_RATE_MAP_STATE);
    let mut query = RgfxRateMapQuery::default();
    query.header.r#type = RGFX_CMD_RATE_MAP_QUERY;
    query.obj_id = map;
    query.query = RGFX_RATE_MAP_QUERY_PHYSICAL_SIZE;
    let raised = [
        (
            sampler_create(obj(1, 13)),
            RGFX_EVT_SAMPLER_STATE,
            ("MTLDevice", "newSamplerStateWithDescriptor:"),
        ),
        (
            icb_create(obj(1, 13)),
            RGFX_EVT_ICB_STATE,
            (
                "MTLDevice",
                "newIndirectCommandBufferWithDescriptor:maxCommandCount:options:",
            ),
        ),
        (
            create(obj(1, 13)),
            RGFX_EVT_RATE_MAP_STATE,
            ("MTLDevice", "newRasterizationRateMapWithDescriptor:"),
        ),
        (
            query.as_bytes().to_vec(),
            RGFX_EVT_RATE_MAP_ANSWER,
            ("MTLRasterizationRateMap", "physicalSizeForLayer:"),
        ),
        (
            function_handle_create(obj(1, 13), pipeline, library),
            RGFX_EVT_FUNCTION_POINTER_STATE,
            ("MTLComputePipelineState", "functionHandleWithFunction:"),
        ),
        (
            dynamic_library_create(obj(1, 13), library),
            RGFX_EVT_COMPLETE,
            ("MTLDevice", "newDynamicLibrary:error:"),
        ),
    ];
    for (message, event, (class, sel)) in raised {
        let fault = Fault::Raise {
            name: "NSInternalInconsistencyException".to_owned(),
            reason: "the test's".to_owned(),
        };
        vm.platform.faults().at(class, sel, 0, fault);
        let answer = vm.asked(message, event);
        let (header, rest) = RgfxMsgHeader::read_from_prefix(&answer).unwrap();
        assert_eq!(header.seqno, vm.guest.seqno, "{sel}");
        let status = u32::from_le_bytes(rest[..4].try_into().unwrap());
        assert_eq!(status, RGFX_STATUS_REFUSED, "{sel}");
    }
}

/// An indirect command buffer and a visible function table come back in the blocks they were made
/// in, at the ids the guest's argument buffers hold, with the commands the GPU encoded, the entries
/// the guest set, the commands the host drops and the platform's zeros; each block goes back with
/// its object. A table the source gave no block refuses the save, by its kind
#[test]
fn indirect_commands_and_function_tables_come_back_in_their_blocks() {
    let mut vm = Machine::booted();
    let library = obj(1, 10);
    vm.library(library);
    let pipeline = obj(1, 11);
    vm.pipeline(pipeline, compute_pipeline_create(pipeline, library));
    let (icb, table) = (obj(1, 12), obj(1, 13));
    let made = vm.asked(icb_create(icb), RGFX_EVT_ICB_STATE);
    let made = RgfxIcbState::read_from_bytes(&made).unwrap();
    assert_eq!((made.status, made.gpu_resource_id), (RGFX_STATUS_OK, BASE));
    let table_create = |obj_id| {
        let mut create = RgfxFunctionTableCreate::default();
        create.header.r#type = RGFX_CMD_FUNCTION_TABLE_CREATE;
        create.obj_id = obj_id;
        create.pipeline_obj_id = pipeline;
        create.function_count = 3;
        create.as_bytes().to_vec()
    };
    let state = vm.asked(table_create(table), RGFX_EVT_FUNCTION_POINTER_STATE);
    let state = RgfxFunctionPointerState::read_from_bytes(&state).unwrap();
    let at = (state.status, state.gpu_resource_id);
    assert_eq!(at, (RGFX_STATUS_OK, BASE + APART));
    for (at, with) in [(BASE, 0x31), (BASE + APART, 0x42)] {
        (vm.blocks.bytes.lock().get_mut(&at).unwrap()).fill(with);
    }
    *vm.blocks.zeros.lock() = Some(0x7000_0000);
    let decoder = vm.device.control.decoder();
    decoder.drop_command(icb, 2, true);
    decoder.drop_command(icb, 3, false);
    drop(decoder);

    let mut vm = vm.resumed().resumed();
    assert_eq!(*vm.blocks.zeros.lock(), Some(0x7000_0000));
    let snap = header_of(&saved(&vm.device).unwrap());
    assert_eq!(snap.object_blocks.len(), 2);
    let dropped = snap.dropped_commands.iter().map(|d| (d.index, d.memory));
    assert_eq!(dropped.collect::<Vec<_>>(), [(2, true), (3, false)]);

    vm.send(object_destroy(icb));
    vm.send(object_destroy(table));
    vm.settled(1);
    assert!(vm.blocks.bytes.lock().is_empty());
    vm.blocks.no_shared.store(true, Ordering::SeqCst);
    let state = vm.asked(table_create(table), RGFX_EVT_FUNCTION_POINTER_STATE);
    let state = RgfxFunctionPointerState::read_from_bytes(&state).unwrap();
    assert_eq!(state.status, RGFX_STATUS_OK);
    let why = vm.refused();
    assert!(why.contains("1 GPU object(s) (1 function table)"), "{why}");
}

/// A pipeline outlives its library, and a buffer its heap: a load makes the library and the heap
/// for them and lets them go again, and so does the next. One library's bytes are saved once,
/// however many ids and pipelines name it
#[test]
fn what_a_live_object_was_made_of_is_made_again_for_it_and_let_go_of() {
    let mut vm = Machine::booted();
    let (library, same) = (obj(1, 10), obj(1, 11));
    vm.library(library);
    vm.library(same);
    let (first, second) = (obj(1, 12), obj(1, 13));
    vm.pipeline(first, render_pipeline_create(first, library));
    vm.pipeline(second, compute_pipeline_create(second, same));
    let block = vm.block(1, 7);
    vm.send(placement_heap_at(obj(1, 14), block));
    vm.send(buffer_in_heap(obj(1, 15), obj(1, 14), 0x3000));
    vm.send(object_destroy(library));
    vm.send(object_destroy(obj(1, 14)));
    vm.settled(1);
    assert_eq!(vm.device.decoder_object_count(), 4);
    let snap = header_of(&saved(&vm.device).unwrap());
    assert_eq!(snap.libraries.len(), 1);

    let vm = vm.resumed().resumed();
    assert_eq!(library_makes(&vm.platform), 1);
    let kinds = vm.device.decoder_objects();
    assert_eq!(kinds.len(), 4);
    let gone = [library, obj(1, 14)];
    assert!(kinds.iter().all(|(id, _)| !gone.contains(id)));
}

/// An id the guest gave a new object after it destroyed the first names the new one after a load,
/// while the pipeline made of the first library keeps the first
#[test]
fn an_id_used_again_names_its_last_object_after_a_load() {
    let mut vm = Machine::booted();
    let id = obj(1, 10);
    let first = keyed_library_create(id, &[1; 16], None);
    assert_eq!(vm.answered(first), RGFX_STATUS_OK);
    let pipeline = obj(1, 11);
    vm.pipeline(pipeline, compute_pipeline_create(pipeline, id));
    vm.send(object_destroy(id));
    let second = keyed_library_create(id, &[2; 16], None);
    assert_eq!(vm.answered(second), RGFX_STATUS_OK);

    let vm = vm.resumed();
    let snap = header_of(&saved(&vm.device).unwrap());
    let made: Vec<(u64, &snapshot::Replay)> = (snap.live_records.iter())
        .map(|r| (r.obj_id, &r.replay))
        .collect();
    assert_eq!(made.len(), 3, "{made:?}");
    let library = |at| snapshot::Replay::Library { at, key: None };
    assert_eq!((made[0], made[2]), ((id, &library(0)), (id, &library(1))));
    assert_eq!(snap.libraries[1].0, [2; 16]);
}

/// A sampler state keeps the index the guest's argument buffers hold, and a pipeline state its
/// `uniqueIdentifier`, whatever was destroyed before the save; what the guest makes after the load
/// takes none of theirs
#[test]
fn a_sampler_s_index_and_a_pipeline_s_identifier_are_kept_across_a_load() {
    let mut vm = Machine::booted();
    let samplers: Vec<u64> = (10..14).map(|n| obj(1, n)).collect();
    for &id in &samplers {
        vm.sampler(id);
    }
    vm.library(obj(1, 20));
    let pipelines: Vec<u64> = (21..24).map(|n| obj(1, n)).collect();
    for &id in &pipelines {
        vm.pipeline(id, compute_pipeline_create(id, obj(1, 20)));
    }
    // Gaps before and between, which a load that made them in order would close.
    for gone in [samplers[0], samplers[2], pipelines[0]] {
        vm.send(object_destroy(gone));
    }
    vm.settled(1);

    let mut vm = vm.resumed();
    let held = vm.objects();
    vm.sampler(obj(1, 30));
    let after = obj(1, 31);
    vm.pipeline(after, compute_pipeline_create(after, obj(1, 20)));
    let numbers = |id| vm.device.control.decoder().numbers_of(id);
    for (id, kind, held) in held {
        assert_ne!(numbers(obj(1, 30)), held, "{kind} {id:#x}");
        let other = held[0] == 0 || numbers(after)[0] != held[0];
        assert!(other, "{kind} {id:#x}");
    }
    vm.resumed();
}

/// A shared event two processes hold under a name is one event after a load too, at its value, and
/// each hears of the other's values on the queue it named; a third process finds it by the name,
/// and none finds it once the name is let go of
#[test]
fn a_named_shared_event_is_one_event_across_a_load() {
    let mut vm = Machine::booted();
    let listens = vm.queue(1, 1, 0);
    vm.queue(2, 1, 1);
    vm.queue(3, 1, 2);
    let (namer, importer) = (obj(1, 20), obj(2, 21));
    vm.send(shared_event_create(namer, 6));
    let share = |kind, id, queue| shared_event_share(kind, id, 7, queue);
    let name = share(RGFX_CMD_SHARED_EVENT_NAME, namer, obj(1, 1));
    assert_eq!(vm.answered(name), RGFX_STATUS_OK);
    let value = |bytes: Vec<u8>| {
        let value = RgfxSharedEventValue::read_from_bytes(&bytes).unwrap();
        (value.status, value.value)
    };
    let import = share(RGFX_CMD_SHARED_EVENT_IMPORT, importer, obj(2, 1));
    let imported = vm.asked(import, RGFX_EVT_SHARED_EVENT_VALUE);
    assert_eq!(value(imported), (RGFX_STATUS_OK, 6));

    let mut vm = vm.resumed();
    let mut listens = vm.ring(&listens);
    let set = RgfxSharedEventSetValue {
        header: RgfxMsgHeader::of(RGFX_CMD_SHARED_EVENT_SET_VALUE, 0, 0),
        obj_id: importer,
        value: 9,
    };
    vm.send(set.as_bytes().to_vec());
    let told = (RGFX_EVT_EVENT_SIGNALLED, namer, 9);
    assert_eq!(ring_events(&vm.platform, &mut listens, 1), [told]);
    let third = share(RGFX_CMD_SHARED_EVENT_IMPORT, obj(3, 22), obj(3, 1));
    let imported = vm.asked(third, RGFX_EVT_SHARED_EVENT_VALUE);
    assert_eq!(value(imported), (RGFX_STATUS_OK, 9));
    let unname = RgfxSharedEventUnname {
        header: RgfxMsgHeader::of(RGFX_CMD_SHARED_EVENT_UNNAME, 0, 0),
        reserved_10: 0,
        name: 7,
    };
    vm.send(unname.as_bytes().to_vec());
    vm.settled(0);

    let mut vm = vm.resumed();
    let late = share(RGFX_CMD_SHARED_EVENT_IMPORT, obj(3, 23), obj(3, 1));
    let refused = vm.asked(late, RGFX_EVT_SHARED_EVENT_VALUE);
    assert_eq!(value(refused), (RGFX_STATUS_NOT_FOUND, 0));
}

/// An id that stands for a create the host refused stands for it after a load, for the same cause
#[test]
fn a_refused_create_stays_refused_across_a_load() {
    let mut vm = Machine::booted();
    let block = vm.block(1, 0);
    let (heap, buffer) = (obj(1, 10), obj(1, 11));
    for (sel, fault, create) in [
        (
            "newHeapWithDescriptor:",
            Fault::OutOfMemory,
            placement_heap_at(heap, block),
        ),
        (
            "newBufferWithDescriptor:",
            Fault::Nil,
            private_buffer_at(buffer, block, 0x1000),
        ),
    ] {
        vm.platform.faults().at("MTLDevice", sel, 0, fault);
        vm.send(create);
        vm.settled(1);
    }
    let refused = [(heap, Cause::Memory), (buffer, Cause::Other)];
    assert_eq!(vm.device.decoder_refused_causes(), refused);
    vm.resumed();
}

/// A rate map the guest reset comes back as the reset left it
#[test]
fn a_rate_map_comes_back_as_its_last_reset_left_it() {
    let mut vm = Machine::booted();
    for (kind, width) in [
        (RGFX_CMD_RATE_MAP_CREATE, 64),
        (RGFX_CMD_RATE_MAP_RESET, 128),
        (RGFX_CMD_RATE_MAP_RESET, 256),
    ] {
        let state = vm.asked(rate_map(kind, obj(1, 10), width), RGFX_EVT_RATE_MAP_STATE);
        let state = RgfxRateMapState::read_from_bytes(&state).unwrap();
        assert_eq!(state.status, RGFX_STATUS_OK);
    }
    let vm = vm.resumed();
    assert_eq!(vm.platform.call_log().count("resetUsingDescriptor:"), 1);
    let snap = header_of(&saved(&vm.device).unwrap());
    let last = snap.live_records.last().map(|r| &r.replay);
    let Some(snapshot::Replay::Message(reset)) = last else {
        panic!("{last:?}");
    };
    let reset = RgfxRateMapCreate::read_from_prefix(reset).unwrap().0;
    assert_eq!(reset.screen_width, 256);
}

/// Every texture comes back with what it held, piece by piece: one of its own memory, one in a
/// heap and one nothing wrote, which holds nothing after the load either. A view and a texture over
/// a buffer show the bytes of the object they are made of, which are saved once
#[test]
fn a_texture_comes_back_with_its_contents() {
    let mut vm = Machine::booted();
    vm.send(resource_id_chunk(1, 7));
    let resource = |n| n + 7 * RGFX_RESOURCE_ID_SMALL_CHUNK;
    let block = vm.block(1, 3);
    let [own, empty, heap, placed, view, buffer, over] =
        [10, 11, 12, 13, 14, 15, 16].map(|n| obj(1, n));
    vm.send(texture_create(own, resource(1)));
    vm.send(texture_create(empty, resource(2)));
    vm.send(placement_heap_at(heap, block));
    vm.send(texture_in_heap(placed, resource(3), heap));
    vm.send(texture_view(view, resource(4), own));
    vm.send(private_buffer_at(buffer, block + 0x8000, 0x4000));
    vm.send(texture_from_buffer(over, resource(5), buffer));
    vm.settled(1);
    assert_eq!(vm.device.decoder_object_count(), 7);
    let texture = |vm: &Machine, id| {
        let decoder = vm.device.control.decoder();
        decoder.texture_made_again(id).unwrap()
    };
    // More than two pieces, one of them zeros.
    let mut texels: Vec<u8> = (0..2 * CONTENTS_PIECE + 100)
        .map(|at| (at % 251) as u8)
        .collect();
    texels[..CONTENTS_PIECE].fill(0);
    texture(&vm, own).set_texels(texels.clone());
    texture(&vm, placed).set_texels(vec![9; 77]);

    for _ in 0..2 {
        vm = vm.resumed();
        assert_eq!(texture(&vm, own).texels().as_ref(), Some(&texels));
        assert_eq!(texture(&vm, placed).texels(), Some(vec![9; 77]));
        assert_eq!(texture(&vm, empty).texels(), None);
    }
    let snap = header_of(&saved(&vm.device).unwrap());
    let held: Vec<(Holds, bool)> = (snap.texture_contents.iter())
        .map(|(of, info)| (*of, info.is_some()))
        .collect();
    let of = [(own, true), (empty, false), (placed, true)];
    assert_eq!(held, of.map(|(id, held)| (Holds::Texture(id), held)));
}

/// A load gives a multisample texture its contents on the thread it makes the guest's objects on,
/// with a driver's stack: the platform draws the samples, and its driver may compile that draw
#[test]
fn a_multisample_texture_s_contents_come_back_on_a_driver_s_stack() {
    let mut vm = Machine::booted();
    vm.send(resource_id_chunk(1, 7));
    let texture = obj(1, 10);
    let message = texture_create(texture, 1 + 7 * RGFX_RESOURCE_ID_SMALL_CHUNK);
    let (mut create, _) = RgfxTextureCreate::read_from_prefix(&message).unwrap();
    (create.desc.texture_type, create.desc.sample_count) = (4, 4);
    create.desc.options = 2 << 4;
    vm.send(create.as_bytes().to_vec());
    vm.settled(1);
    let of = |vm: &Machine| {
        let decoder = vm.device.control.decoder();
        decoder.texture_made_again(texture).unwrap()
    };
    of(&vm).set_texels(vec![5; 300]);
    let resumed = of(&vm.resumed());
    assert_eq!(resumed.texels(), Some(vec![5; 300]));
    assert_eq!(
        resumed.given_on().as_deref(),
        Some(crate::graphics::LOAD_THREAD)
    );
}

/// A texture processes share is one storage after a load too, with its contents once: the holders'
/// views lie over it, the process that made it gone among them, its name opens it, and it goes
/// with its last holder and name
#[test]
fn a_shared_texture_is_one_storage_across_a_load() {
    let mut vm = Machine::booted();
    for context in 1..4 {
        vm.send(resource_id_chunk(context, 6 + context));
    }
    let resource = |context: u32| 1 + u64::from(6 + context) * RGFX_RESOURCE_ID_SMALL_CHUNK;
    let [maker, importer, later] = [1, 2, 3].map(|context| obj(context, 20));
    let (texture, _) = RgfxTextureCreate::read_from_prefix(&texture_create(0, 0)).unwrap();
    let mut create = RgfxSharedTextureCreate::default();
    create.header.r#type = RGFX_CMD_SHARED_TEXTURE_CREATE;
    (create.obj_id, create.resource_id) = (maker, resource(1));
    create.desc = texture.desc;
    create.desc.options = 2 << 4;
    vm.send(create.as_bytes().to_vec());
    let mut name = RgfxSharedTextureName::default();
    name.header.r#type = RGFX_CMD_SHARED_TEXTURE_NAME;
    (name.obj_id, name.name) = (maker, 7);
    assert_eq!(vm.answered(name.as_bytes().to_vec()), RGFX_STATUS_OK);
    let open = |vm: &mut Machine, context, obj_id| {
        let mut import = RgfxSharedTextureImport::default();
        import.header.r#type = RGFX_CMD_SHARED_TEXTURE_IMPORT;
        (import.obj_id, import.name) = (obj_id, 7);
        import.resource_id = resource(context);
        let opened = vm.asked(import.as_bytes().to_vec(), RGFX_EVT_SHARED_TEXTURE);
        RgfxSharedTexture::read_from_bytes(&opened).unwrap().status
    };
    assert_eq!(open(&mut vm, 2, importer), RGFX_STATUS_OK);
    let storage = |vm: &Machine| vm.device.control.decoder().storage_made_again(0);
    storage(&vm).unwrap().set_texels(vec![4; 300]);
    vm.send(object_destroy(maker));
    vm.settled(1);

    let mut vm = vm.resumed().resumed();
    assert_eq!(storage(&vm).unwrap().texels(), Some(vec![4; 300]));
    let snap = header_of(&saved(&vm.device).unwrap());
    assert_eq!((snap.storages.len(), snap.texture_contents.len()), (1, 1));
    assert_eq!(vm.device.decoder_object_count(), 1);
    assert_eq!(open(&mut vm, 3, later), RGFX_STATUS_OK);
    let mut unname = RgfxSharedTextureUnname::default();
    unname.header.r#type = RGFX_CMD_SHARED_TEXTURE_UNNAME;
    unname.name = 7;
    // The kext's own message, on context 0's lane, which no other context's wait waits for.
    vm.send(unname.as_bytes().to_vec());
    vm.settled(0);
    vm.send(object_destroy(importer));
    vm.settled(2);
    assert!(storage(&vm).is_some());
    vm.send(object_destroy(later));
    vm.settled(3);
    assert!(storage(&vm).is_none());
}

/// A view whose texture the guest destroyed is refused, as its contents are no live object's to
/// save, and so is a view of that view, while the texture's other objects are not named
#[test]
fn a_view_of_a_destroyed_texture_refuses_the_save() {
    let mut vm = Machine::booted();
    vm.send(resource_id_chunk(1, 7));
    let resource = |n| n + 7 * RGFX_RESOURCE_ID_SMALL_CHUNK;
    let [texture, view, of_view, other] = [10, 11, 12, 13].map(|n| obj(1, n));
    vm.send(texture_create(texture, resource(1)));
    vm.send(texture_view(view, resource(2), texture));
    vm.send(texture_view(of_view, resource(3), view));
    vm.send(texture_create(other, resource(4)));
    vm.settled(1);
    vm.resumed();
    vm.send(object_destroy(texture));
    vm.settled(1);
    let why = vm.refused();
    assert!(why.contains("2 GPU object(s) (2 texture)"), "{why}");
}

/// What a suspend is refused by before it stops the guest is no object the guest made, or let go
/// of, as the device looked: a heap is let pass with the buffer and the texture in it, whose block
/// the app took once the blocks were read and before the objects were, and so it is where the app
/// gives all of it back before the second reading. What no load makes again is refused beside it,
/// alone, and one reading of a stopped device is the last word
#[test]
fn an_app_s_block_taken_as_a_suspend_is_asked_refuses_nothing() {
    let (heap, buffer, texture) = (obj(1, 20), obj(1, 21), obj(1, 22));
    let resource = |n| n + 7 * RGFX_RESOURCE_ID_SMALL_CHUNK;
    // The check's answer and how many times it read the blocks, the app at work after the first.
    let asked = |vm: &mut Machine, quiesced: bool, gives_back: bool| {
        let control = Arc::clone(&vm.device.control);
        let (mut reads, mut block) = (0, 0);
        let answer = GraphicsDevice::refuse_held_in(&control, quiesced, || {
            reads += 1;
            if reads == 2 && gives_back {
                for object in [texture, buffer, heap] {
                    vm.send(object_destroy(object));
                }
                let given = vm.answered(private_give(1, block, 0x1_0000));
                assert_eq!(given, RGFX_STATUS_OK);
            }
            let ranges = vm.device.block_ranges(&control);
            if reads == 1 {
                block = vm.block(1, 0xa5);
                vm.send(placement_heap_at(heap, block));
                vm.send(buffer_in_heap(buffer, heap, 0x2000));
                vm.send(texture_in_heap(texture, resource(1), heap));
                vm.settled(1);
            }
            ranges
        });
        (answer.map_err(|refused| refused.why().to_owned()), reads)
    };
    let machine = || {
        let mut vm = Machine::booted();
        vm.send(resource_id_chunk(1, 7));
        vm.settled(1);
        vm
    };

    let mut vm = machine();
    assert_eq!(asked(&mut vm, false, false), (Ok(()), 2));
    assert_eq!(vm.device.decoder_object_count(), 3);
    vm.resumed();
    let mut vm = machine();
    assert_eq!(asked(&mut vm, false, true), (Ok(()), 2));
    assert_eq!(vm.device.decoder_object_count(), 0);

    let (stopped, reads) = asked(&mut machine(), true, false);
    let why = stopped.unwrap_err();
    let lost = "3 GPU object(s) (1 buffer, 1 heap, 1 texture)";
    assert!(why.contains(lost), "{why}");
    assert_eq!(reads, 1);

    let mut vm = machine();
    let (parent, view) = (obj(1, 10), obj(1, 11));
    vm.send(texture_create(parent, resource(2)));
    vm.send(texture_view(view, resource(3), parent));
    vm.send(object_destroy(parent));
    vm.settled(1);
    let why = asked(&mut vm, false, false).0.unwrap_err();
    assert!(why.contains("1 GPU object(s) (1 texture)"), "{why}");
}

/// A `Managed` buffer of 0x1000 bytes over those of the Shared buffer `cpu`, at `gpu_address`.
pub(super) fn managed_buffer(obj_id: u64, cpu: u64, gpu_address: u64) -> Vec<u8> {
    let mut create = RgfxManagedBufferCreate::default();
    create.header.r#type = RGFX_CMD_MANAGED_BUFFER_CREATE;
    create.obj_id = obj_id;
    create.gpu_address = gpu_address;
    create.length = 0x1000;
    create.options = 1 << 4;
    create.cpu_buffer_obj_id = cpu;
    create.as_bytes().to_vec()
}

/// `Managed` objects on a GPU of its own memory come back with their GPU copies: a buffer at its
/// address in a Private block, whose copy the save has the platform bring up to date first, and
/// which is one the GPU wrote after the load where it was before; a texture over the buffer; and a
/// `Managed` texture with its contents
#[test]
fn managed_objects_come_back_with_their_gpu_copies() {
    let mut vm = Machine::booted_on(false, 0);
    vm.send(resource_id_chunk(1, 7));
    let resource = |n| n + 7 * RGFX_RESOURCE_ID_SMALL_CHUNK;
    let [cpu, managed, texture, over] = [10, 11, 12, 13].map(|n| obj(1, n));
    vm.pages_block(1, REGION_BLOCKS[0], &[(1, 2)], 0);
    vm.send(buffer_over_block(&vm, cpu, REGION_BLOCKS[0], 0));
    let block = vm.block(1, 5);
    vm.send(managed_buffer(managed, cpu, block + 0x2000));
    vm.send(managed_texture(texture, resource(1), cpu));
    vm.send(modified_range(managed, 0x40));
    vm.settled(1);
    assert_eq!(vm.device.decoder_object_count(), 3);
    let copy = |vm: &Machine| {
        let decoder = vm.device.control.decoder();
        decoder.texture_made_again(texture).unwrap()
    };
    copy(&vm).set_texels(vec![6; 1024]);
    let settles = |vm: &Machine| vm.platform.call_log().calls_to("settleManagedCopies").len();
    assert_eq!(settles(&vm), 0);
    saved(&vm.device).unwrap();
    assert_eq!(settles(&vm), 1);

    let wrote = |vm: &Machine| {
        let decoder = vm.device.control.decoder();
        decoder.buffer_made_again(managed).unwrap().gpu_wrote()
    };
    for _ in 0..2 {
        vm = vm.resumed();
        let at = vm.device.decoder_gpu_address(managed);
        assert_eq!(at, Some(block + 0x2000));
        assert_eq!(copy(&vm).texels(), Some(vec![6; 1024]));
        assert!(!wrote(&vm));
    }
    let decoder = vm.device.control.decoder();
    decoder.buffer_made_again(managed).unwrap().set_gpu_wrote();
    drop(decoder);
    let (mut create, _) =
        RgfxTextureFromBuffer::read_from_prefix(&texture_from_buffer(over, resource(2), managed))
            .unwrap();
    (create.desc.width, create.desc.height) = (16, 16);
    vm.send(create.as_bytes().to_vec());
    vm.settled(1);
    assert_eq!(vm.device.decoder_refused_causes(), []);
    let vm = vm.resumed().resumed();
    assert!(wrote(&vm));
    assert_eq!(vm.device.decoder_object_count(), 4);
}

/// On a GPU that shares the CPU's memory a `Managed` texture the host keeps in two copies comes
/// back as two, its GPU copy with what the GPU held, which no synchronize had brought to the CPU
/// copy, and a view of it on it; and one over its CPU copy comes back over it, whose bytes are the
/// guest's and are not saved again
#[test]
fn a_managed_texture_of_two_copies_comes_back_with_its_gpu_copy() {
    let mut vm = Machine::booted_taking(RGFX_FEATURE_EXT_MANAGED_PLACE);
    vm.send(resource_id_chunk(1, 7));
    let resource = |n| n + 7 * RGFX_RESOURCE_ID_SMALL_CHUNK;
    let [cpu, two, view, over] = [10, 11, 12, 13].map(|n| obj(1, n));
    vm.pages_block(1, REGION_BLOCKS[0], &[(1, 2)], 0);
    vm.send(buffer_over_block(&vm, cpu, REGION_BLOCKS[0], 0));
    vm.platform.world().answer_in_place(Some(false));
    vm.send(managed_texture(two, resource(1), cpu));
    vm.send(texture_view(view, resource(2), two));
    vm.settled(1);
    vm.platform.world().answer_in_place(Some(true));
    vm.send(managed_texture(over, resource(3), cpu));
    vm.settled(1);
    assert_eq!(vm.device.decoder_refused_causes(), []);
    assert_eq!(vm.device.decoder_object_count(), 4);
    let texture = |vm: &Machine| {
        let decoder = vm.device.control.decoder();
        decoder.texture_made_again(two).unwrap()
    };
    let made_over = |vm: &Machine| {
        let sel = "newTextureWithDescriptor:offset:bytesPerRow:";
        vm.platform.call_log().calls_to(sel).len()
    };
    assert_eq!(made_over(&vm), 1);
    texture(&vm).set_texels(vec![6; 1024]);
    for _ in 0..2 {
        vm = vm.resumed();
        assert_eq!(vm.device.decoder_object_count(), 4);
        assert_eq!(texture(&vm).texels(), Some(vec![6; 1024]));
        assert_eq!(made_over(&vm), 1);
    }
    let snap = header_of(&saved(&vm.device).unwrap());
    let held: Vec<Holds> = snap.texture_contents.iter().map(|(of, _)| *of).collect();
    assert_eq!(held, [Holds::Texture(two)]);
}

/// A `Managed` texture over its CPU copy that a blit drew into, and which was given a texture of the
/// GPU's own since, comes back as two copies, with what the GPU drew, and the guest that asks its
/// place is told so
#[test]
fn a_managed_texture_given_its_own_copy_comes_back_with_it() {
    use reims_vgpu_graphics::ops::blit::{
        RGFX_OP_BLIT_COPY_TEXTURE_REGION, RgfxBlitOpCopyTextureRegion,
    };
    use reims_vgpu_graphics::ops::{RGFX_OP_ENCODER_BEGIN_BLIT, RGFX_OP_ENCODER_END};

    let mut vm =
        Machine::booted_taking(RGFX_FEATURE_EXT_MANAGED_PLACE | RGFX_FEATURE_EXT_MANAGED_OWN_COPY);
    vm.send(resource_id_chunk(1, 7));
    let resource = |n| n + 7 * RGFX_RESOURCE_ID_SMALL_CHUNK;
    let [cpu, target, from] = [10, 11, 12].map(|n| obj(1, n));
    let mut ring = vm.queue(1, 1, 0);
    vm.pages_block(1, REGION_BLOCKS[0], &[(1, 2)], 0);
    vm.send(buffer_over_block(&vm, cpu, REGION_BLOCKS[0], 0));
    vm.platform.world().answer_in_place(Some(true));
    vm.send(managed_texture(target, resource(1), cpu));
    vm.send(texture_create(from, resource(2)));
    vm.settled(1);
    let copy = RgfxBlitOpCopyTextureRegion {
        source_texture_obj_id: from,
        destination_texture_obj_id: target,
        source_size_width: 16,
        source_size_height: 16,
        source_size_depth: 1,
        ..RgfxBlitOpCopyTextureRegion::default()
    };
    let ops = [
        (RGFX_OP_ENCODER_BEGIN_BLIT, [].as_slice()),
        (RGFX_OP_BLIT_COPY_TEXTURE_REGION, copy.as_bytes()),
        (RGFX_OP_ENCODER_END, &[]),
    ];
    for cb in [100, 101] {
        ring.send(&vm.device, command_buffer_of(obj(1, 1), cb, &ops));
        let done = (RGFX_EVT_CB_COMPLETE, cb, u64::from(RGFX_CB_OK));
        assert_eq!(ring_events(&vm.platform, &mut ring, 1), [done]);
    }
    let texture = |vm: &Machine| {
        let decoder = vm.device.control.decoder();
        decoder.texture_made_again(target).unwrap()
    };
    texture(&vm).set_texels(vec![6; 1024]);
    let mut ask = RgfxManagedTexturePlace::default();
    (ask.header.r#type, ask.obj_id) = (RGFX_CMD_MANAGED_TEXTURE_PLACE, target);
    for _ in 0..2 {
        vm = vm.resumed();
        assert_eq!(texture(&vm).texels(), Some(vec![6; 1024]));
        let place = vm.answered(ask.as_bytes().to_vec());
        assert_eq!(place, RGFX_STATUS_NOT_FOUND);
    }
    assert_eq!(vm.device.decoder_refused_causes(), []);
}

/// Where the host picks how a `Managed` texture is kept (`MANAGED_PLACE`), each comes back as it was
/// picked, on a host that would now pick the other way: one of two copies with what its GPU copy
/// held, and one over its CPU copy over it, as the guest that asks again is told. One the guest
/// makes after the load is the new host's pick. A texture whose create the host refused, and an id
/// that names nothing, are answered as two copies
#[test]
fn a_managed_texture_comes_back_as_the_host_picked_it() {
    let mut vm = Machine::booted_taking(RGFX_FEATURE_EXT_MANAGED_PLACE);
    vm.send(resource_id_chunk(1, 7));
    let resource = |n| n + 7 * RGFX_RESOURCE_ID_SMALL_CHUNK;
    let [cpu, two, over, refused, later] = [10, 11, 12, 13, 14].map(|n| obj(1, n));
    vm.pages_block(1, REGION_BLOCKS[0], &[(1, 2)], 0);
    vm.send(buffer_over_block(&vm, cpu, REGION_BLOCKS[0], 0));
    let place = |vm: &mut Machine, obj_id| {
        let mut ask = RgfxManagedTexturePlace::default();
        (ask.header.r#type, ask.obj_id) = (RGFX_CMD_MANAGED_TEXTURE_PLACE, obj_id);
        vm.answered(ask.as_bytes().to_vec())
    };
    vm.platform.world().answer_in_place(Some(false));
    vm.send(managed_texture(two, resource(1), cpu));
    assert_eq!(place(&mut vm, two), RGFX_STATUS_NOT_FOUND);
    vm.platform.world().answer_in_place(Some(true));
    vm.send(managed_texture(over, resource(2), cpu));
    assert_eq!(place(&mut vm, over), RGFX_STATUS_OK);
    let bytes = managed_texture(refused, resource(3), cpu);
    let (mut create, _) = RgfxManagedTextureCreate::read_from_prefix(&bytes).unwrap();
    create.desc.pixel_format = u32::MAX;
    vm.send(create.as_bytes().to_vec());
    assert_eq!(place(&mut vm, refused), RGFX_STATUS_NOT_FOUND);
    assert_eq!(place(&mut vm, obj(1, 99)), RGFX_STATUS_NOT_FOUND);
    vm.send(object_destroy(refused));
    vm.settled(1);

    let texture = |vm: &Machine| {
        let decoder = vm.device.control.decoder();
        decoder.texture_made_again(two).unwrap()
    };
    texture(&vm).set_texels(vec![6; 1024]);
    for _ in 0..2 {
        vm = vm.resumed();
        assert_eq!(place(&mut vm, two), RGFX_STATUS_NOT_FOUND);
        assert_eq!(place(&mut vm, over), RGFX_STATUS_OK);
        assert_eq!(texture(&vm).texels(), Some(vec![6; 1024]));
    }
    vm.platform.world().answer_in_place(Some(false));
    vm.send(managed_texture(later, resource(4), cpu));
    assert_eq!(place(&mut vm, later), RGFX_STATUS_NOT_FOUND);
    assert_eq!(place(&mut vm, over), RGFX_STATUS_OK);
}

/// On a GPU that shares the CPU's memory a `Managed` buffer comes back at its CPU copy's address,
/// and a save copies nothing for it
#[test]
fn a_managed_buffer_of_one_copy_comes_back_at_its_bytes() {
    let mut vm = Machine::booted();
    let [cpu, managed] = [10, 11].map(|n| obj(1, n));
    let at = vm.pages_block(1, REGION_BLOCKS[0], &[(1, 2)], 0);
    vm.send(buffer_over_block(&vm, cpu, REGION_BLOCKS[0], 0));
    vm.send(managed_buffer(managed, cpu, at));
    vm.settled(1);
    let vm = vm.resumed().resumed();
    assert_eq!(vm.device.decoder_gpu_address(managed), Some(at));
    let calls = vm.platform.call_log().calls();
    let used = (calls.iter()).any(|call| call.sel == "useResources:count:usage:");
    assert!(!used);
}

/// The blocks of the region the tests' no-copy objects and pages blocks take.
const REGION_BLOCKS: [u64; 3] = [
    SURFACE_BLOCK,
    SURFACE_BLOCK + 0x1_0000,
    SURFACE_BLOCK + 0x2_0000,
];

/// The buffers and heaps over the guest's own memory come back at the GPU addresses the guest
/// holds, wherever the next process's imports would lie: over a pages block at its view's address,
/// one of them escaped; over the region; and in a heap over the region the guest destroyed
#[test]
fn an_app_s_own_memory_comes_back_at_its_addresses() {
    let mut vm = Machine::booted();
    let [pages, region, heaps] = REGION_BLOCKS;
    vm.send(block_grant(1, region, 0x1_0000));
    vm.send(block_grant(1, heaps, 0x1_0000));
    // Imports before the ones that stay, whose addresses a load that made them in order would give
    // those.
    let gone = SURFACE_BLOCK + 0x3_0000;
    vm.pages_block(1, gone, &[(1, 1)], 0);
    vm.send(buffer_over_host_memory(obj(1, 9), region, 0x2000));
    vm.send(object_destroy(obj(1, 9)));
    let released = vm.answered(block_release(1, gone, SURFACE_BLOCK_SIZE));
    assert_eq!(released, RGFX_STATUS_OK);

    let page = vm.page();
    let at = vm.pages_block(1, pages, &[(7, 2), (3, 1)], 0);
    assert_ne!(at, VIEWS);
    let [over, escaped, buffer, heap, placed, live, held] =
        [10, 11, 12, 13, 14, 15, 16].map(|n| obj(1, n));
    vm.send(buffer_over_block(&vm, over, pages, 0));
    vm.send(buffer_over_block(&vm, escaped, pages, 2 * page));
    let mut note = RgfxBufferEscaped::default();
    note.header.r#type = RGFX_CMD_BUFFER_ESCAPED;
    note.obj_id = escaped;
    vm.send(note.as_bytes().to_vec());
    vm.send(buffer_over_host_memory(buffer, region + 0x1000, 0x1000));
    vm.send(region_heap(heap, heaps));
    vm.send(buffer_in_region_heap(placed, heap, 0x3000));
    vm.send(object_destroy(heap));
    vm.send(region_heap(live, heaps + 0x8000));
    vm.send(buffer_in_region_heap(held, live, 0x1000));
    vm.settled(1);
    let address = |vm: &Machine, id| vm.device.decoder_gpu_address(id);
    assert_eq!(address(&vm, over), Some(at));
    assert_eq!(address(&vm, escaped), Some(at + 2 * page));
    let snap = header_of(&saved(&vm.device).unwrap());
    let imports: Vec<u64> = (snap.live_records.iter())
        .filter_map(|r| r.import.map(|_| r.obj_id))
        .collect();
    assert_eq!(imports, [buffer, heap, live]);
    let last = |snap: &snapshot::VgpuSnapshot| {
        let of = |r: &&snapshot::LogRecord| r.obj_id == escaped;
        snap.live_records.iter().filter(of).count()
    };
    assert_eq!(last(&snap), 2, "its create and its escape");

    let mut vm = vm.resumed().resumed();
    assert_eq!(address(&vm, held), address(&vm, live).map(|at| at + 0x1000));
    // The view's, and that of the region's stretch the buffer over it lies in.
    assert_eq!(vm.imports.made.load(Ordering::SeqCst), 2);
    // The guest goes on: another buffer over the block lies at its address, and one over the
    // region at no live object's.
    let [after, beside] = [20, 21].map(|n| obj(1, n));
    vm.send(buffer_over_block(&vm, after, pages, page));
    vm.send(buffer_over_host_memory(beside, region + 0x3000, 0x1000));
    vm.settled(1);
    assert_eq!(address(&vm, after), Some(at + page));
    let taken = [buffer, placed, live, held].map(|id| address(&vm, id));
    assert!(!taken.contains(&address(&vm, beside)));
}

/// The buffers over the region that lie in one of its stretches, as the processes' copy reserves
/// do, are ranges of one import, which lives while one of them does, and are again after a load; one
/// that no stretch holds whole has an import of its own
#[test]
fn the_buffers_in_a_stretch_of_the_region_share_its_import_across_a_load() {
    const STRETCH: u64 = 4 << 20;
    const LENGTH: u64 = 0x1000;
    let mut vm = Machine::booted();
    let first = RGFX_CONTEXT_ALLOCATIONS_OFFSET.next_multiple_of(STRETCH) + STRETCH;
    let spans = [0, 0x3_1000, 0x20_0000, STRETCH - LENGTH].map(|at| first + at);
    let address = |vm: &Machine, id| vm.device.decoder_gpu_address(id);
    let live = |vm: &Machine| vm.imports.live.lock().len();
    let ids: Vec<u64> = (1..)
        .zip(spans)
        .map(|(context, _)| obj(context, 10))
        .collect();
    for (context, (&id, at)) in (1..).zip(ids.iter().zip(spans)) {
        vm.send(block_grant(context, at, LENGTH));
        vm.send(buffer_over_host_memory(id, at, LENGTH));
        vm.settled(context);
    }
    let across = obj(1, 11);
    vm.send(block_grant(1, first + STRETCH, 2 * STRETCH));
    vm.send(buffer_over_host_memory(
        across,
        first + STRETCH,
        STRETCH + LENGTH,
    ));
    vm.settled(1);
    let import = address(&vm, ids[0]).unwrap();
    let placed = spans.map(|at| Some(import + (at - first)));
    let lie = |vm: &Machine| ids.iter().map(|&id| address(vm, id)).collect::<Vec<_>>();
    assert_eq!(lie(&vm), placed);
    let apart = address(&vm, across);
    assert!(apart.is_some_and(|at| !(import..import + STRETCH).contains(&at)));
    assert_eq!((vm.imports.made.load(Ordering::SeqCst), live(&vm)), (1, 1));

    for _ in 0..2 {
        vm = vm.resumed();
        assert_eq!(lie(&vm), placed);
        assert_eq!(address(&vm, across), apart);
        assert_eq!((vm.imports.made.load(Ordering::SeqCst), live(&vm)), (1, 1));
    }
    // The one whose create made it goes first.
    let (last, others) = ids.split_last().unwrap();
    for (context, &id) in (1..).zip(others) {
        vm.send(object_destroy(id));
        vm.settled(context);
    }
    assert_eq!((address(&vm, *last), live(&vm)), (placed[3], 1));
    vm = vm.resumed();
    assert_eq!((address(&vm, *last), live(&vm)), (placed[3], 1));
    vm.send(object_destroy(*last));
    vm.settled(4);
    assert_eq!(live(&vm), 0);
}

/// Where an import may write bytes of its pages back as it found them (a Windows host's), each block
/// of the kext's is imported once, whole, for as long as someone holds it: every buffer and heap over
/// it, of each process that holds it, is a range of that import, those whose bytes overlap in part
/// among them, and a create after the last of them went finds it still. A shared block's goes at its
/// release, whoever closed before, and any other's with its holder's close; blocks given out anew in
/// memory still imported take no import of their own
#[test]
fn a_block_is_imported_once_while_held_where_imports_write() {
    const SIZE: u64 = 0x1_0000;
    crate::platform::fake_imports_write_pages();
    let mut vm = Machine::booted();
    let shared = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x10_0000;
    let own = shared + 2 * SIZE;
    let made = |vm: &Machine| vm.imports.made.load(Ordering::SeqCst);
    let live = |vm: &Machine| vm.imports.live.lock().len();
    let address = |vm: &Machine, id| vm.device.decoder_gpu_address(id);
    vm.send(block_share(1, shared, SIZE, true));
    vm.send(block_share(2, shared, SIZE, true));
    let [first, overlaps, heap, again] = [obj(1, 10), obj(2, 10), obj(2, 11), obj(2, 12)];
    vm.send(buffer_over_host_memory(first, shared, 0x3000));
    vm.settled(1);
    vm.send(buffer_over_host_memory(overlaps, shared + 0x1000, 0x4000));
    vm.send(region_heap(heap, shared + 0x4000));
    vm.settled(2);
    let import = address(&vm, first).unwrap();
    assert!(vm.address_of(first) == (RGFX_STATUS_OK, import));
    assert_eq!(address(&vm, overlaps), Some(import + 0x1000));
    assert_eq!(address(&vm, heap), Some(import + 0x4000));
    assert_eq!((made(&vm), live(&vm)), (1, 1));

    // The last object goes, and the first process with it: the block is the second's still.
    for (context, id) in [(1, first), (2, overlaps), (2, heap)] {
        vm.send(object_destroy(id));
        vm.settled(context);
    }
    assert_eq!(vm.answered(context_close(1)), RGFX_STATUS_OK);
    assert_eq!((made(&vm), live(&vm)), (1, 1));
    vm.send(buffer_over_host_memory(again, shared, SIZE));
    vm.settled(2);
    assert_eq!((address(&vm, again), made(&vm)), (Some(import), 1));

    // Its holder closes too, and the block's release, by whichever was last, ends the import.
    vm.send(block_grant(3, own, SIZE));
    vm.send(buffer_over_host_memory(obj(3, 10), own, SIZE));
    vm.settled(3);
    assert_eq!((made(&vm), live(&vm)), (2, 2));
    assert_eq!(vm.answered(context_close(2)), RGFX_STATUS_OK);
    assert_eq!(live(&vm), 2);
    assert_eq!(vm.answered(block_release(2, shared, SIZE)), RGFX_STATUS_OK);
    assert_eq!(live(&vm), 1);

    // A part of a block given out anew before the import went lies in it, and keeps it.
    vm.send(object_destroy(obj(3, 10)));
    vm.send(block_grant(4, own, 0x4000));
    vm.send(buffer_over_host_memory(obj(4, 10), own, 0x4000));
    vm.settled(4);
    assert_eq!(vm.answered(context_close(3)), RGFX_STATUS_OK);
    assert_eq!((made(&vm), live(&vm)), (2, 1));
    assert_eq!(vm.answered(context_close(4)), RGFX_STATUS_OK);
    assert!(eventually(|| live(&vm) == 0));
}

/// Pages blocks of two processes over the same pages share one view and its import, and share it
/// again after a load, which makes it once; one its process maps read-only keeps an import apart
#[test]
fn two_blocks_over_the_same_pages_share_their_import_across_a_load() {
    let mut vm = Machine::booted();
    let [first, second, read_only] = REGION_BLOCKS;
    let runs = [(2, 1), (9, 1)];
    // The cache gives the view of a block released to the blocks over its pages after it.
    vm.pages_block(1, first, &runs, 0);
    let released = vm.answered(block_release(1, first, SURFACE_BLOCK_SIZE));
    assert_eq!(released, RGFX_STATUS_OK);
    let at = vm.pages_block(1, first, &runs, 0);
    assert_eq!(vm.pages_block(2, second, &runs, 0), at);
    let apart = vm.pages_block(2, read_only, &runs, RGFX_SURFACE_PAGES_READ_ONLY);
    assert_ne!(apart, at);
    vm.send(buffer_over_block(&vm, obj(1, 10), first, 0));
    vm.send(buffer_over_block(&vm, obj(2, 11), second, 0));
    vm.settled(1);
    vm.settled(2);

    for _ in 0..2 {
        vm = vm.resumed();
        assert_eq!(vm.imports.made.load(Ordering::SeqCst), 2);
        let address = |id| vm.device.decoder_gpu_address(id);
        assert_eq!([obj(1, 10), obj(2, 11)].map(address), [Some(at); 2]);
    }
    let released = vm.answered(block_release(2, read_only, SURFACE_BLOCK_SIZE));
    assert_eq!(released, RGFX_STATUS_OK);
}

/// Of three pages blocks over the same pages, all mapped alike, two that share an import share it
/// after a load, and the third, whose block came while the first's lived, has its own again
#[test]
fn a_block_with_an_import_of_its_own_beside_a_shared_one_comes_back_with_it() {
    let mut vm = Machine::booted();
    let [first, alone, second] = REGION_BLOCKS;
    let runs = [(2, 1), (9, 1)];
    let at = vm.pages_block(1, first, &runs, 0);
    let own = vm.pages_block(2, alone, &runs, 0);
    assert!(own > at, "a load makes the shared one first");
    let released = vm.answered(block_release(1, first, SURFACE_BLOCK_SIZE));
    assert_eq!(released, RGFX_STATUS_OK);
    assert_eq!(vm.pages_block(1, first, &runs, 0), at);
    assert_eq!(vm.pages_block(1, second, &runs, 0), at);
    let blocks = [(1, 10, first), (2, 11, alone), (1, 12, second)];
    for (context, n, block) in blocks {
        vm.send(buffer_over_block(&vm, obj(context, n), block, 0));
        vm.settled(context);
    }

    for _ in 0..2 {
        vm = vm.resumed();
        assert_eq!(vm.imports.made.load(Ordering::SeqCst), 2);
        let address = |(context, n, _)| vm.device.decoder_gpu_address(obj(context, n));
        assert_eq!(blocks.map(address), [Some(at), Some(own), Some(at)]);
    }
}

/// An IOSurface the display shows comes back with its device cache and the objects over it, its
/// bytes its pages', and is shown again by the load, answering no present of the guest's; a view
/// of its texture comes back though the texture and its buffer are gone. It can then be presented
/// and let go of as before
#[test]
fn an_iosurface_comes_back_with_its_device_cache_and_is_shown_again() {
    let mut vm = Machine::booted();
    let page = vm.page();
    vm.send(resource_id_chunk(1, 7));
    let resource = |n| n + 7 * RGFX_RESOURCE_ID_SMALL_CHUNK;
    let [buffer, texture, view] = [10, 11, 12].map(|n| obj(1, n));
    let bytes: Vec<u8> = (0..2 * page).map(|at| (at % 253) as u8).collect();
    assert!(vm.ram.write(SURFACE_RAM + page, &bytes));
    vm.send(block_grant(1, SURFACE_BLOCK, SURFACE_BLOCK_SIZE));
    vm.surface(SURFACE_BLOCK, &[(1, 2)], RGFX_SURFACE_PAGES_CACHED);
    vm.send(buffer_over_surface_pages(buffer, 2 * page));
    let over =
        |id, n| texture_from_iosurface(id, resource(n), buffer, 0x77, 32, RGFX_SURFACE_NO_WRITERS);
    vm.send(over(texture, 1));
    vm.send(texture_view(view, resource(2), texture));
    vm.settled(1);
    assert_eq!(vm.answered(present_surface(0x77)), RGFX_STATUS_OK);

    // What the log says of a present of the guest's made now, the first since the load.
    let first_said = |vm: &Machine| {
        let answers = &vm.device.control.presented[0].answers;
        answers.first_since_load(answers.taken())
    };
    for _ in 0..2 {
        vm = vm.resumed();
        assert!(vm.cached(SURFACE_BLOCK));
        assert!(eventually(|| shown_width(&vm.device) == Some(32)));
        assert!(vm.guest.quiet_for(100));
        assert_eq!(vm.device.device.answers_owed(), 0);
        assert!(first_said(&vm).is_some(), "the load's own show is none");
    }
    vm.send(object_destroy(texture));
    vm.send(object_destroy(buffer));
    vm.settled(1);
    let mut vm = vm.resumed();
    assert_eq!(shown_width(&vm.device), None);
    assert_eq!(vm.device.decoder_object_count(), 1);
    vm.send(object_destroy(view));
    vm.send(buffer_over_surface_pages(buffer, 2 * page));
    vm.send(over(texture, 1));
    vm.settled(1);
    assert_eq!(vm.answered(present_surface(0x77)), RGFX_STATUS_OK);
    assert_eq!(first_said(&vm), None, "the guest's present was it");
    assert_eq!(vm.answered(present_surface(0)), RGFX_STATUS_OK);
    vm.send(object_destroy(texture));
    vm.send(object_destroy(buffer));
    let released = vm.answered(block_release(1, SURFACE_BLOCK, SURFACE_BLOCK_SIZE));
    assert_eq!(released, RGFX_STATUS_OK);
    vm.resumed();
}

/// The four pieces of 16 MiB a device's staged copies keep are all made before its load ends, and so
/// before the guest runs, where the device had any as the VM was saved: the load waits for the last
/// one's make, and then has the pages of each mapped, which a first copy's write would else have the
/// driver do beside the guest. A VM whose surfaces were never copied comes back with none
#[test]
fn a_load_makes_the_copies_pieces_before_the_guest_runs() {
    use reims_vgpu_graphics::ops::blit::{
        RGFX_OP_BLIT_COPY_TEXTURE_REGION, RgfxBlitOpCopyTextureRegion,
    };
    use reims_vgpu_graphics::ops::{RGFX_OP_ENCODER_BEGIN_BLIT, RGFX_OP_ENCODER_END};

    const WITHIN: std::time::Duration = std::time::Duration::from_secs(5);
    let made = |next: &Machine| -> Vec<Option<u64>> {
        let calls = next.platform.call_log().since(0);
        let scratch = calls.iter().filter(|call| call.sel == SCRATCH_BUFFER);
        scratch.map(|call| call.args[0].as_u64()).collect()
    };
    let mut vm = Machine::booted();
    let (next, bytes) = vm.saved_elsewhere();
    assert!(!header_of(&bytes).live_values.copy_pieces);
    assert!(loaded(&next.device, &bytes).is_ok());
    assert_eq!(made(&next), []);

    let page = vm.page();
    vm.send(resource_id_chunk(1, 7));
    let [buffer, texture, own] = [10, 11, 12].map(|n| obj(1, n));
    let mut ring = vm.queue(1, 1, 0);
    assert!(vm.ram.write(SURFACE_RAM + page, &[7; 64]));
    vm.send(block_grant(1, SURFACE_BLOCK, SURFACE_BLOCK_SIZE));
    vm.surface(SURFACE_BLOCK, &[(1, 2)], RGFX_SURFACE_PAGES_CACHED);
    vm.send(buffer_over_surface_pages(buffer, 2 * page));
    let resource = |n| n + 7 * RGFX_RESOURCE_ID_SMALL_CHUNK;
    let flags = RGFX_SURFACE_NO_WRITERS;
    vm.send(texture_from_iosurface(
        texture,
        resource(1),
        buffer,
        0x77,
        32,
        flags,
    ));
    vm.send(texture_create(own, resource(2)));
    vm.settled(1);
    // The GPU reads the surface, whose pages the first piece brings it.
    let copy = RgfxBlitOpCopyTextureRegion {
        source_texture_obj_id: texture,
        destination_texture_obj_id: own,
        source_size_width: 8,
        source_size_height: 8,
        source_size_depth: 1,
        ..RgfxBlitOpCopyTextureRegion::default()
    };
    let ops = [
        (RGFX_OP_ENCODER_BEGIN_BLIT, [].as_slice()),
        (RGFX_OP_BLIT_COPY_TEXTURE_REGION, copy.as_bytes()),
        (RGFX_OP_ENCODER_END, &[]),
    ];
    ring.send(&vm.device, command_buffer_of(obj(1, 1), 100, &ops));
    let done = (RGFX_EVT_CB_COMPLETE, 100, u64::from(RGFX_CB_OK));
    assert_eq!(ring_events(&vm.platform, &mut ring, 1), [done]);

    let (next, bytes) = vm.saved_elsewhere();
    assert!(header_of(&bytes).live_values.copy_pieces);
    let last = HeldCall::new();
    for step in [
        Step::Default,
        Step::Default,
        Step::Default,
        Step::Hold(last.clone()),
    ] {
        next.platform.script().push(SCRATCH_BUFFER, step);
    }
    let opened = AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let reached = last.reached(WITHIN);
            std::thread::sleep(std::time::Duration::from_millis(50));
            opened.store(true, Ordering::SeqCst);
            last.open();
            assert!(reached, "the fourth is made");
        });
        assert!(loaded(&next.device, &bytes).is_ok());
        assert!(opened.load(Ordering::SeqCst), "the load waits for the last");
    });
    assert_eq!(made(&next), [Some(16 << 20); 4]);
    let calls = next.platform.call_log().since(0);
    let of = |sel| calls.iter().filter(move |call| call.sel == sel);
    let pieces: BTreeSet<_> = of(MAP_PAGES).map(|call| call.obj).collect();
    assert_eq!((of(MAP_PAGES).count(), pieces.len()), (4, 4), "each once");
    let last_made = of(SCRATCH_BUFFER).map(|call| call.seq).max();
    let first_mapped = of(MAP_PAGES).map(|call| call.seq).min();
    assert!(first_mapped > last_made, "mapped once nothing is made");
}

/// A display comes back with its colour, and the stage the guest had sent some parts of takes its
/// table once the rest are in
#[test]
fn a_display_s_colour_comes_back_with_what_is_staged() {
    let mut vm = Machine::booted();
    let reds = |vm: &Machine, stage: u32| -> Option<Vec<f32>> {
        let (_, color) = vm.device.control.presented[0].color();
        let table = color.stages[usize::try_from(stage).unwrap()].as_ref()?;
        Some(table.iter().map(|entry| entry[0]).collect())
    };
    vm.send(display_color(RGFX_COLOR_POST_GAMMA, 3, 0, 3));
    assert_eq!(vm.answered(present_surface(0)), RGFX_STATUS_OK);
    vm.send(display_color(RGFX_COLOR_MATRIX, 3, 0, 3));
    vm.send(display_color(RGFX_COLOR_PRE_GAMMA, 4, 0, 2));
    vm.settled(1);

    let mut vm = vm.resumed();
    assert_eq!(reds(&vm, RGFX_COLOR_POST_GAMMA), Some(vec![0.0, 1.0, 2.0]));
    assert_eq!(reds(&vm, RGFX_COLOR_MATRIX), None);
    vm.send(display_color(RGFX_COLOR_PRE_GAMMA, 4, 2, 2));
    assert_eq!(vm.answered(present_surface(0)), RGFX_STATUS_OK);
    assert_eq!(reds(&vm, RGFX_COLOR_MATRIX), Some(vec![0.0, 1.0, 2.0]));
    let ramp = Some(vec![0.0, 1.0, 2.0, 3.0]);
    assert_eq!(reds(&vm, RGFX_COLOR_PRE_GAMMA), ramp);
}

/// A deferred IOSurface block that carries some of its pages comes back with them, still owing
/// its first fill, and takes its own once they are named; it then comes back as any block does
#[test]
fn a_deferred_iosurface_comes_back_with_the_pages_it_carries() {
    let mut vm = Machine::booted();
    vm.send(block_grant(1, SURFACE_BLOCK, SURFACE_BLOCK_SIZE));
    let deferred = RGFX_SURFACE_PAGES_CACHED | RGFX_SURFACE_PAGES_DEFERRED;
    vm.surface(SURFACE_BLOCK, &[(3, 1), (ZEROS, 1)], deferred);
    let unattached = |vm: &Machine| {
        let decoder = vm.device.control.decoder();
        decoder.caches().unattached(SURFACE_BLOCK)
    };
    vm = vm.resumed();
    assert_eq!(unattached(&vm), Some(2 * vm.page()));
    let attach = RGFX_SURFACE_PAGES_CACHED | RGFX_SURFACE_PAGES_ATTACH;
    vm.surface(SURFACE_BLOCK, &[(3, 1), (5, 1)], attach);
    let vm = vm.resumed();
    assert!(vm.cached(SURFACE_BLOCK));
    assert_eq!(unattached(&vm), None);
}

/// The device keeps an IOSurface's block while a texture lies over it, in the process that loaded
/// the VM too, and lets it go once the texture and its buffer are gone
#[test]
fn an_iosurface_a_texture_lies_over_is_kept_across_a_load() {
    let mut vm = Machine::booted();
    let page = vm.page();
    vm.send(resource_id_chunk(1, 7));
    let [buffer, texture] = [10, 11].map(|n| obj(1, n));
    vm.send(block_grant(1, SURFACE_BLOCK, SURFACE_BLOCK_SIZE));
    vm.surface(SURFACE_BLOCK, &[(1, 2)], RGFX_SURFACE_PAGES_CACHED);
    vm.send(buffer_over_surface_pages(buffer, 2 * page));
    let resource = 1 + 7 * RGFX_RESOURCE_ID_SMALL_CHUNK;
    let over = texture_from_iosurface(texture, resource, buffer, 9, 32, RGFX_SURFACE_NO_WRITERS);
    vm.send(over);
    let release = || block_release(1, SURFACE_BLOCK, SURFACE_BLOCK_SIZE);
    assert_eq!(vm.answered(release()), RGFX_STATUS_REFUSED);
    let mut vm = vm.resumed();
    assert_eq!(vm.answered(release()), RGFX_STATUS_REFUSED);
    vm.send(object_destroy(texture));
    vm.send(object_destroy(buffer));
    vm.settled(1);
    assert_eq!(vm.answered(release()), RGFX_STATUS_OK);
    let vm = vm.resumed();
    assert!(!vm.cached(SURFACE_BLOCK));
}

/// A save is refused, saying why, while a texture and its buffer lie over the surface their
/// IOSurface's block had before it was given another, and goes on once the guest let them go
#[test]
fn a_save_is_refused_while_a_texture_lies_over_the_surface_its_block_had_before() {
    let mut vm = Machine::booted();
    let page = vm.page();
    vm.send(resource_id_chunk(1, 7));
    let [buffer, texture] = [10, 11].map(|n| obj(1, n));
    vm.send(block_grant(1, SURFACE_BLOCK, SURFACE_BLOCK_SIZE));
    vm.surface(SURFACE_BLOCK, &[(1, 2)], RGFX_SURFACE_PAGES_CACHED);
    vm.send(buffer_over_surface_pages(buffer, 2 * page));
    let resource = 1 + 7 * RGFX_RESOURCE_ID_SMALL_CHUNK;
    let over = texture_from_iosurface(texture, resource, buffer, 9, 32, RGFX_SURFACE_NO_WRITERS);
    vm.send(over);
    vm.settled(1);
    vm.surface(SURFACE_BLOCK, &[(5, 2)], RGFX_SURFACE_PAGES_CACHED);
    let why = vm.refused();
    assert!(
        why.ends_with(": 2 over an IOSurface's block that was given another surface since"),
        "{why}"
    );
    vm.send(object_destroy(texture));
    vm.send(object_destroy(buffer));
    vm.settled(1);
    vm.resumed();
}

/// A save is refused while the platform gives an import of the guest's own pages back at no
/// address and the guest was told where it lies: a buffer's address, which it asked for, and a
/// block's, though no object lies over its pages
#[test]
fn a_save_is_refused_while_an_app_s_own_memory_would_not_come_back() {
    let mut vm = Machine::booted();
    let [pages, ..] = REGION_BLOCKS;
    vm.pages_block(1, pages, &[(1, 1)], 0);
    vm.send(buffer_over_block(&vm, obj(1, 10), pages, 0));
    let (status, _) = vm.address_of(obj(1, 10));
    assert_eq!(status, RGFX_STATUS_OK);
    vm.platform.world().give_import_captures(false);
    let why = vm.refused();
    assert!(why.contains("1 GPU object(s) (1 "), "{why}");
    assert!(
        why.contains("and 1 block(s) of an app's own memory"),
        "{why}"
    );
    let says = "an app uses graphics memory that a suspend can't save: quit some of your apps";
    assert!(why.starts_with(says), "{why}");
    vm.send(object_destroy(obj(1, 10)));
    vm.settled(1);
    let why = vm.refused();
    assert!(why.contains("0 GPU object(s) and 1 block(s)"), "{why}");
    vm.platform.world().give_import_captures(true);
    vm.resumed();
}

/// Where the platform gives no import back at its address, the buffers over the guest's own memory
/// that nothing holds the address of come back over the same bytes wherever their new imports lie,
/// with the texture over one, and so again after the resumed VM is suspended. The guest then asks
/// for an address and gets the new one, and from there on no save is made
#[test]
fn an_app_s_own_memory_nothing_holds_the_address_of_comes_back_elsewhere() {
    let mut vm = Machine::booted_elsewhere();
    let [pages, region, before] = REGION_BLOCKS;
    vm.send(resource_id_chunk(1, 0));
    vm.send(block_grant(1, region, 0x1_0000));
    // A view before the one that stays, so that a resumed VM's lies elsewhere.
    assert_eq!(vm.pages_block(1, before, &[(1, 1)], 0), 0);
    let gone = obj(1, 9);
    vm.send(buffer_over_block(&vm, gone, before, 0));
    vm.send(object_destroy(gone));
    let released = vm.answered(block_release(1, before, SURFACE_BLOCK_SIZE));
    assert_eq!(released, RGFX_STATUS_OK);

    let page = vm.page();
    let told = vm.pages_block(1, pages, &[(7, 4), (3, 1)], 0);
    assert_eq!(told, 0, "the guest is told no address");
    let [first, second, own, texture] = [10, 11, 12, 13].map(|n| obj(1, n));
    vm.send(buffer_over_block(&vm, first, pages, 0));
    let mut create = RgfxBufferOverPages::read_from_bytes(&buffer_over_pages(second, 0)).unwrap();
    (create.block_offset, create.offset, create.length) = (pages, page, 0x4000.max(page));
    vm.send(create.as_bytes().to_vec());
    vm.send(texture_from_buffer(texture, 1, second));
    vm.send(buffer_over_host_memory(own, region, 0x1000));
    // As the bundle asks its copy reserve's, to learn that the host made it.
    assert_eq!(vm.address_of(own).0, RGFX_STATUS_OK);
    vm.settled(1);
    let address = |vm: &Machine, id| vm.device.decoder_gpu_address(id);
    let at = address(&vm, first).unwrap();
    assert_eq!(address(&vm, second), Some(at + page));

    for _ in 0..2 {
        vm = vm.resumed();
        let now = address(&vm, first).unwrap();
        assert_ne!(now, at, "the view lies elsewhere");
        assert_eq!(address(&vm, second), Some(now + page), "and both over it");
        // The view's, and that of the region's stretch the buffer over it lies in.
        assert_eq!(vm.imports.made.load(Ordering::SeqCst), 2);
    }
    let now = address(&vm, second).unwrap();
    assert_eq!(vm.address_of(second), (RGFX_STATUS_OK, now));
    // The buffer, and the texture over it.
    let why = vm.refused();
    assert!(why.contains("2 GPU object(s) (1 buffer"), "{why}");
    assert!(!why.contains("block(s)"), "{why}");
    vm.send(object_destroy(texture));
    vm.send(object_destroy(second));
    vm.settled(1);
    vm.resumed();
}

/// Where the platform gives no import back at its address, a save is refused while anything holds
/// the address of a buffer over the guest's own memory: the guest noted that it escaped, asked for
/// it, placed the buffer there, or was told its block's
#[test]
fn a_save_is_refused_while_anything_holds_an_address_that_would_not_come_back() {
    let [pages, ..] = REGION_BLOCKS;
    let buffer = obj(1, 10);
    let escaped = {
        let mut note = RgfxBufferEscaped::default();
        (note.header.r#type, note.obj_id) = (RGFX_CMD_BUFFER_ESCAPED, buffer);
        note.as_bytes().to_vec()
    };
    let holds: [&dyn Fn(&mut Machine); 2] = [&|vm| vm.send(escaped.clone()), &|vm| {
        assert_eq!(vm.address_of(buffer).0, RGFX_STATUS_OK);
    }];
    for hold in holds {
        let mut vm = Machine::booted_elsewhere();
        vm.pages_block(1, pages, &[(7, 2)], 0);
        vm.send(buffer_over_block(&vm, buffer, pages, 0));
        vm.settled(1);
        vm.allowed();
        hold(&mut vm);
        vm.settled(1);
        let why = vm.refused();
        assert!(why.contains("1 GPU object(s) (1 "), "{why}");
        vm.send(object_destroy(buffer));
        vm.settled(1);
        vm.resumed();
    }
    // One over the region that the guest placed.
    let mut vm = Machine::booted_elsewhere();
    vm.send(block_grant(1, pages, 0x1_0000));
    let bytes = buffer_over_host_memory(buffer, pages, 0x1000);
    let mut create = RgfxBufferOverHostMemory::read_from_bytes(&bytes).unwrap();
    create.gpu_address = RGFX_CONTEXT_VA_BASE;
    vm.send(create.as_bytes().to_vec());
    vm.settled(1);
    let why = vm.refused();
    assert!(why.contains("1 GPU object(s) (1 "), "{why}");
    // A Shared buffer over the region at the host's own address: a bundle that waits for a block's
    // import asks about it, and holds none by that.
    let mut vm = Machine::booted_elsewhere();
    vm.send(block_grant(1, pages, 0x1_0000));
    vm.send(buffer_over_host_memory(buffer, pages, 0x1000));
    vm.settled(1);
    vm.allowed();
    assert_eq!(vm.address_of(buffer).0, RGFX_STATUS_OK);
    vm.settled(1);
    vm.allowed();
    // A `Managed` one and a heap there refuse the save from their create on, and the ask changes
    // nothing.
    let bytes = buffer_over_host_memory(buffer, pages, 0x1000);
    let mut managed = RgfxBufferOverHostMemory::read_from_bytes(&bytes).unwrap();
    managed.options = 1 << 4;
    for create in [managed.as_bytes().to_vec(), region_heap(buffer, pages)] {
        let mut vm = Machine::booted_elsewhere();
        vm.send(block_grant(1, pages, 0x1_0000));
        vm.send(create);
        vm.settled(1);
        let why = vm.refused();
        assert!(why.contains("1 GPU object(s) (1 "), "{why}");
        assert_eq!(vm.address_of(buffer).0, RGFX_STATUS_OK);
        vm.settled(1);
        assert_eq!(vm.refused(), why);
    }
    // A guest that takes the address in the block's answer holds it as long as the block.
    let mut vm = Machine::made(false, true, false).up(0, 0);
    assert_ne!(vm.pages_block(1, pages, &[(7, 2)], 0), 0);
    let why = vm.refused();
    assert!(why.contains("0 GPU object(s) and 1 block(s)"), "{why}");
}

/// A `Managed` buffer over a no-copy one, made at no address of the guest's, holds no save where the
/// platform gives no import back at its address: it comes back over its copy, with a texture over
/// it, and so again. One the guest asked the address of, or placed at its copy's as a bundle did
/// that asked it at the create, refuses the save, until it is gone
#[test]
fn a_managed_buffer_over_an_app_s_own_memory_holds_a_save_only_where_its_address_was_told() {
    let [pages, ..] = REGION_BLOCKS;
    let [copy, managed, texture] = [10, 11, 12].map(|n| obj(1, n));
    let made = |at_copy: bool| {
        let mut vm = Machine::booted_elsewhere();
        vm.send(resource_id_chunk(1, 0));
        vm.pages_block(1, pages, &[(7, 2)], 0);
        vm.send(buffer_over_block(&vm, copy, pages, 0));
        let at = if at_copy { vm.address_of(copy).1 } else { 0 };
        vm.send(managed_buffer(managed, copy, at));
        let message = texture_from_buffer(texture, 1, managed);
        let (mut create, _) = RgfxTextureFromBuffer::read_from_prefix(&message).unwrap();
        (create.desc.width, create.desc.height) = (16, 16);
        create.desc.options = 1 << 4;
        vm.send(create.as_bytes().to_vec());
        vm.settled(1);
        assert_eq!(vm.device.decoder_object_count(), 3);
        vm
    };
    let gone = |mut vm: Machine| {
        for obj_id in [texture, managed, copy] {
            vm.send(object_destroy(obj_id));
        }
        vm.settled(1);
        vm.resumed()
    };
    let mut vm = made(false);
    for _ in 0..2 {
        vm = vm.resumed();
        assert!(vm.device.decoder_gpu_address(managed).is_some());
        assert_eq!(vm.device.decoder_object_count(), 3);
    }
    let at = vm.device.decoder_gpu_address(managed).unwrap();
    assert_eq!(vm.address_of(managed), (RGFX_STATUS_OK, at));
    // The buffer, and the texture over it: nothing holds the copy's own address.
    let why = vm.refused();
    let told = "no-copy buffer whose address the guest was told";
    assert!(why.contains("2 GPU object(s)"), "{why}");
    assert!(why.contains(&format!("1 {told}")), "{why}");
    gone(vm);
    let vm = made(true);
    let why = vm.refused();
    assert!(why.contains("3 GPU object(s)"), "{why}");
    assert!(why.contains(&format!("2 {told}")), "{why}");
    gone(vm);
}

/// A guest whose platform gives no import back at its address, which drew and dispatched with a
/// buffer over its own memory, or with a `Managed` one over that where `managed`, at slot 2 of its
/// vertex function and of its kernel, the slot bound before the pipeline and after it, where the
/// pipelines answer `kept`: the slots whose buffers' addresses a function may keep. It let go of
/// its pipelines since where `gone`.
fn given_to_shaders(kept: u32, gone: bool, managed: bool) -> Machine {
    use reims_vgpu_graphics::ops::compute::{
        RGFX_OP_COMPUTE_SET_BUFFERS, RGFX_OP_COMPUTE_SET_COMPUTE_PIPELINE_STATE,
    };
    use reims_vgpu_graphics::ops::render::{
        RGFX_OP_RENDER_DRAW_PRIMITIVES, RGFX_OP_RENDER_SET_RENDER_PIPELINE_STATE,
        RGFX_OP_RENDER_SET_VERTEX_BUFFER, RgfxBufferBinding, RgfxOpBindRange, RgfxOpDrawPrimitives,
        RgfxOpSetBuffer, RgfxOpSetPipelineState,
    };
    use reims_vgpu_graphics::ops::{
        RGFX_OP_ENCODER_BEGIN_COMPUTE, RGFX_OP_ENCODER_BEGIN_RENDER, RGFX_OP_ENCODER_END,
        RGFX_PASS_FLAG_DEFAULT_RASTER_SAMPLE_COUNT, RGFX_PASS_FLAG_RT_SIZE, RgfxComputePassDesc,
        RgfxRenderPassDesc,
    };
    let mut vm = Machine::booted_elsewhere();
    let script = vm.platform.script();
    script.always(KEPT_ADDRESSES, Step::value(kept));
    let [pages, ..] = REGION_BLOCKS;
    let [library, draws, dispatches, buffer] = [10, 11, 12, 13].map(|n| obj(1, n));
    let mut ring = vm.queue(1, 1, 0);
    vm.library(library);
    vm.pipeline(draws, render_pipeline_create(draws, library));
    vm.pipeline(dispatches, compute_pipeline_create(dispatches, library));
    vm.pages_block(1, pages, &[(7, 2)], 0);
    if managed {
        let copy = obj(1, 14);
        vm.send(buffer_over_block(&vm, copy, pages, 0));
        vm.send(managed_buffer(buffer, copy, 0));
    } else {
        vm.send(buffer_over_block(&vm, buffer, pages, 0));
    }
    vm.settled(1);
    let pass = RgfxRenderPassDesc {
        flags: RGFX_PASS_FLAG_RT_SIZE | RGFX_PASS_FLAG_DEFAULT_RASTER_SAMPLE_COUNT,
        render_target_width: 64,
        render_target_height: 64,
        default_raster_sample_count: 1,
        ..RgfxRenderPassDesc::default()
    };
    let bind = RgfxOpSetBuffer {
        buffer_obj_id: buffer,
        offset: 0,
        index: 2,
    };
    let draw = RgfxOpDrawPrimitives {
        primitive_type: 3,
        vertex_start: 0,
        vertex_count: 3,
    };
    let state = |pipeline_obj_id| RgfxOpSetPipelineState { pipeline_obj_id };
    let (drawn, dispatched) = (state(draws), state(dispatches));
    let draw_state = (RGFX_OP_RENDER_SET_RENDER_PIPELINE_STATE, drawn.as_bytes());
    let kernel_state = (
        RGFX_OP_COMPUTE_SET_COMPUTE_PIPELINE_STATE,
        dispatched.as_bytes(),
    );
    let vertices = (RGFX_OP_RENDER_SET_VERTEX_BUFFER, bind.as_bytes());
    let range = RgfxOpBindRange {
        location: 2,
        length: 1,
    };
    let binding = RgfxBufferBinding {
        buffer_obj_id: buffer,
        offset: 0,
    };
    let bindings = [range.as_bytes(), binding.as_bytes()].concat();
    let kernel_buffer = (RGFX_OP_COMPUTE_SET_BUFFERS, bindings.as_slice());
    let draw = (RGFX_OP_RENDER_DRAW_PRIMITIVES, draw.as_bytes());
    let end = (RGFX_OP_ENCODER_END, [].as_slice());
    let begin = (RGFX_OP_ENCODER_BEGIN_RENDER, pass.as_bytes());
    let compute = RgfxComputePassDesc::default();
    let begin_compute = (RGFX_OP_ENCODER_BEGIN_COMPUTE, compute.as_bytes());
    // The bind next to its draw goes out with it; the bind ahead of the pipeline does not.
    for (cb, ops) in [
        (100, vec![begin, draw_state, vertices, draw, end]),
        (101, vec![begin, vertices, draw_state, draw, end]),
        (102, vec![begin_compute, kernel_state, kernel_buffer, end]),
        (103, vec![begin_compute, kernel_buffer, kernel_state, end]),
    ] {
        ring.send(&vm.device, command_buffer_of(obj(1, 1), cb, &ops));
    }
    let done = [100, 101, 102, 103].map(|cb| (RGFX_EVT_CB_COMPLETE, cb, u64::from(RGFX_CB_OK)));
    assert_eq!(ring_events(&vm.platform, &mut ring, 4), done);
    if gone {
        vm.send(object_destroy(draws));
        vm.send(object_destroy(dispatches));
        vm.settled(1);
    }
    vm
}

/// A buffer over the guest's own memory whose address its draws and dispatches had, and no
/// function of theirs may have kept, holds no save, whether or not their pipelines live yet: it
/// comes back at another address. The pipelines are asked by the save, and by no bind or draw
#[test]
fn an_address_no_function_may_have_kept_holds_no_save() {
    // Another slot's address is no matter of the buffer's.
    for (kept, gone, managed) in [
        (0, false, false),
        (0, true, false),
        (!(1 << 2), false, false),
        (0, false, true),
    ] {
        let vm = given_to_shaders(kept, gone, managed);
        let asked = || vm.platform.call_log().count(KEPT_ADDRESSES);
        assert_eq!(asked(), 0, "asked before a save");
        vm.resumed();
        assert_eq!(asked(), 2, "each pipeline once");
    }
}

/// One whose address a function may have kept refuses the save, whose line says which slot had it
/// and names the pipeline's functions
#[test]
fn an_address_a_function_may_have_kept_refuses_the_save() {
    for (gone, managed) in [(false, false), (true, false), (false, true)] {
        let vm = given_to_shaders(1 << 2, gone, managed);
        let why = vm.refused();
        assert!(why.contains("1 GPU object(s) (1 "), "{why}");
        assert!(
            why.ends_with(&format!(
                "one is {:#x} bytes long, and its address may be kept from vertex buffer slot 2 by \
                 pipeline {:#x} (its functions: vmain, fmain)",
                if managed { 0x1000 } else { vm.page() },
                obj(1, 11)
            )),
            "{why}"
        );
    }
}

/// The commands of an indirect command buffer may keep the address of a buffer bound to a slot of
/// the encoder that runs them, whatever its own pipelines keep: the save is refused then, for
/// either encoder and either way to run them, with the slot in its line. A buffer bound to the
/// encoder before has not been given to them, and holds no save
#[test]
fn an_address_indirect_commands_may_have_kept_refuses_the_save() {
    use reims_vgpu_graphics::ops::compute::{
        RGFX_OP_COMPUTE_EXECUTE_COMMANDS_IN_BUFFER, RGFX_OP_COMPUTE_EXECUTE_COMMANDS_INDIRECT,
        RGFX_OP_COMPUTE_SET_BUFFERS, RgfxComputeOpExecuteCommandsInBuffer,
        RgfxComputeOpExecuteCommandsIndirect,
    };
    use reims_vgpu_graphics::ops::render::{
        RGFX_OP_RENDER_EXECUTE_COMMANDS_IN_BUFFER, RGFX_OP_RENDER_EXECUTE_COMMANDS_INDIRECT,
        RGFX_OP_RENDER_SET_VERTEX_BUFFER, RgfxBufferBinding, RgfxOpBindRange,
        RgfxOpExecuteCommandsInBuffer, RgfxOpExecuteCommandsIndirect, RgfxOpSetBuffer,
    };
    use reims_vgpu_graphics::ops::{
        RGFX_OP_ENCODER_BEGIN_COMPUTE, RGFX_OP_ENCODER_BEGIN_RENDER, RGFX_OP_ENCODER_END,
        RGFX_PASS_FLAG_DEFAULT_RASTER_SAMPLE_COUNT, RGFX_PASS_FLAG_RT_SIZE, RgfxComputePassDesc,
        RgfxRenderPassDesc,
    };
    let [pages, ..] = REGION_BLOCKS;
    let [icb, buffer] = [12, 13].map(|n| obj(1, n));
    let pass = RgfxRenderPassDesc {
        flags: RGFX_PASS_FLAG_RT_SIZE | RGFX_PASS_FLAG_DEFAULT_RASTER_SAMPLE_COUNT,
        render_target_width: 64,
        render_target_height: 64,
        default_raster_sample_count: 1,
        ..RgfxRenderPassDesc::default()
    };
    let begin = (RGFX_OP_ENCODER_BEGIN_RENDER, pass.as_bytes());
    let compute = RgfxComputePassDesc::default();
    let begin_compute = (RGFX_OP_ENCODER_BEGIN_COMPUTE, compute.as_bytes());
    let end = (RGFX_OP_ENCODER_END, [].as_slice());
    let vertices = RgfxOpSetBuffer {
        buffer_obj_id: buffer,
        offset: 0,
        index: 2,
    };
    let vertices = (RGFX_OP_RENDER_SET_VERTEX_BUFFER, vertices.as_bytes());
    let range = RgfxOpBindRange {
        location: 2,
        length: 1,
    };
    let binding = RgfxBufferBinding {
        buffer_obj_id: buffer,
        offset: 0,
    };
    let bindings = [range.as_bytes(), binding.as_bytes()].concat();
    let kernel_buffer = (RGFX_OP_COMPUTE_SET_BUFFERS, bindings.as_slice());
    let drawn = RgfxOpExecuteCommandsInBuffer {
        indirect_command_buffer_obj_id: icb,
        range_location: 0,
        range_length: 1,
    };
    let drawn_indirect = RgfxOpExecuteCommandsIndirect {
        indirect_command_buffer_obj_id: icb,
        indirect_range_buffer_obj_id: buffer,
        indirect_buffer_offset: 0,
    };
    let dispatched = RgfxComputeOpExecuteCommandsInBuffer {
        indirect_command_buffer_obj_id: icb,
        location: 0,
        length: 1,
    };
    let dispatched_indirect = RgfxComputeOpExecuteCommandsIndirect {
        indirect_commandbuffer_obj_id: icb,
        indirect_range_buffer_obj_id: buffer,
        indirect_buffer_offset: 0,
    };
    for (begin, bind, run) in [
        (
            begin,
            vertices,
            (RGFX_OP_RENDER_EXECUTE_COMMANDS_IN_BUFFER, drawn.as_bytes()),
        ),
        (
            begin,
            vertices,
            (
                RGFX_OP_RENDER_EXECUTE_COMMANDS_INDIRECT,
                drawn_indirect.as_bytes(),
            ),
        ),
        (
            begin_compute,
            kernel_buffer,
            (
                RGFX_OP_COMPUTE_EXECUTE_COMMANDS_IN_BUFFER,
                dispatched.as_bytes(),
            ),
        ),
        (
            begin_compute,
            kernel_buffer,
            (
                RGFX_OP_COMPUTE_EXECUTE_COMMANDS_INDIRECT,
                dispatched_indirect.as_bytes(),
            ),
        ),
    ] {
        let ran = |ops: &[(u16, &[u8])]| {
            let mut vm = Machine::booted_elsewhere();
            vm.platform.script().always(KEPT_ADDRESSES, Step::value(0));
            let mut ring = vm.queue(1, 1, 0);
            vm.asked(icb_create(icb), RGFX_EVT_ICB_STATE);
            vm.pages_block(1, pages, &[(7, 2)], 0);
            vm.send(buffer_over_block(&vm, buffer, pages, 0));
            vm.settled(1);
            ring.send(&vm.device, command_buffer_of(obj(1, 1), 100, ops));
            let done = [(RGFX_EVT_CB_COMPLETE, 100, u64::from(RGFX_CB_OK))];
            assert_eq!(ring_events(&vm.platform, &mut ring, 1), done);
            vm.send(object_destroy(icb));
            vm.settled(1);
            vm
        };
        let why = ran(&[begin, bind, run, end]).refused();
        assert!(why.contains("1 GPU object(s) (1 "), "{:#x}: {why}", run.0);
        assert!(why.contains("slot 2"), "{:#x}: {why}", run.0);
        ran(&[begin, bind, end, begin, run, end]).resumed();
    }
}

/// A save is refused where the id of a heap over the region the guest destroyed, with a buffer
/// still in it, names another object: a load makes the imports ahead of the rest, where both would
/// take the id
#[test]
fn a_save_is_refused_where_an_import_s_id_names_two_objects() {
    let mut vm = Machine::booted();
    let [region, ..] = REGION_BLOCKS;
    vm.send(block_grant(1, region, 0x1_0000));
    let (heap, buffer) = (obj(1, 10), obj(1, 11));
    vm.send(region_heap(heap, region));
    vm.send(buffer_in_region_heap(buffer, heap, 0));
    vm.send(object_destroy(heap));
    vm.send(event_create(heap));
    vm.settled(1);
    let why = vm.refused();
    assert!(
        why.contains("an app still uses memory it let go of"),
        "{why}"
    );
    vm.send(object_destroy(heap));
    vm.settled(1);
    vm.resumed();
}

/// A save is refused while a buffer lies over the pages its block had before the guest named the
/// block again, over other pages or the same: a load gives the block its last pages alone, and
/// would make the buffer over those, at another address. Without the buffer it goes on
#[test]
fn a_save_is_refused_while_a_buffer_lies_over_the_pages_its_block_had_before() {
    let [pages, ..] = REGION_BLOCKS;
    for page in [3, 1] {
        let mut vm = Machine::booted();
        vm.pages_block(1, pages, &[(1, 1)], 0);
        let (before, since) = (obj(1, 10), obj(1, 11));
        let create = buffer_over_block(&vm, before, pages, 0);
        vm.send(create);
        vm.pages_block(1, pages, &[(page, 1)], 0);
        let create = buffer_over_block(&vm, since, pages, 0);
        vm.send(create);
        vm.settled(1);
        let why = vm.refused();
        assert!(
            why.contains("an app still uses memory it let go of")
                || why.contains("1 GPU object(s) (1 "),
            "{why}"
        );
        vm.send(object_destroy(before));
        vm.settled(1);
        vm.resumed();
    }
}

/// A save is refused, naming the kind, while the guest holds one object that would not come back
/// as it is: a texture whose contents the platform does not give, and a buffer in no block of its
/// process's, whose address no load gives back. Without them it goes on
#[test]
fn a_save_is_refused_while_one_object_would_not_come_back() {
    let mut vm = Machine::booted();
    vm.block(1, 0);
    vm.send(event_create(obj(1, 9)));
    vm.send(resource_id_chunk(1, 7));
    let (texture, buffer) = (obj(1, 10), obj(1, 11));
    vm.send(texture_create(
        texture,
        1 + 7 * RGFX_RESOURCE_ID_SMALL_CHUNK,
    ));
    vm.settled(1);
    let made = vm.device.control.decoder().texture_made_again(texture);
    made.unwrap().refuse_contents();
    let why = vm.refused();
    assert!(why.contains("1 GPU object(s) (1 texture)"), "{why}");
    assert!(
        why.ends_with(": 1 whose contents the platform does not give"),
        "{why}"
    );
    vm.send(object_destroy(texture));
    vm.send(private_buffer_at(buffer, BASE - 0x1_0000, 0x1000));
    vm.settled(1);
    let why = vm.refused();
    assert!(why.contains("1 GPU object(s) (1 "), "{why}");
    assert!(why.contains(": 1 whose address something holds"), "{why}");
    vm.send(object_destroy(buffer));
    vm.settled(1);
    vm.resumed();
}

/// The guest is told that its VM came back, once a load, where its driver took `RESUMED`, so that
/// it sets its wall clock; one whose driver did not is told nothing
#[test]
fn a_load_tells_a_guest_that_took_it_that_its_vm_came_back() {
    let mut told = Machine::booted_taking(RGFX_FEATURE_EXT_RESUMED).resumed();
    next_event(&mut told.guest, RGFX_EVT_RESUMED);
    assert!(told.guest.quiet_for(100));
    let mut untold = Machine::booted().resumed();
    assert!(untold.guest.quiet_for(100));
}

/// A guest that starts has Caps Lock off, so the host's, on, needs a press to reach it; the one a
/// load brings back has its own as it was saved, which is taken for the host's
#[test]
fn a_guest_s_caps_lock_is_off_as_it_starts_and_kept_across_a_load() {
    use reims_vgpu_window::keys::CAPS_LOCK;

    CAPS_LOCK.follows(true);
    let vm = Machine::booted();
    assert!(CAPS_LOCK.follows(true));
    let _vm = vm.resumed();
    assert!(!CAPS_LOCK.follows(true));
}

/// A device whose platform takes no block again keeps no record, so its guest pays nothing for a
/// suspend it cannot have
#[test]
fn a_device_that_cannot_be_suspended_keeps_no_record() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, _platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    guest.send(&device, event_create(obj(1, 10)));
    make_library(&device, &mut guest, obj(1, 11));
    let kept = |device: &GraphicsDevice<FakePlatform>| device.control.decoder().records_held();
    assert_eq!(kept(&device), 0);
    let mut vm = Machine::booted();
    vm.send(event_create(obj(1, 10)));
    vm.library(obj(1, 11));
    assert_eq!(kept(&vm.device), 2);
}

/// A load the GPU's memory has no room for, for a block or for an object, says so and what to do,
/// and the same bytes load once there is room
#[test]
fn a_load_with_no_room_says_what_to_do_and_can_be_tried_again() {
    let mut vm = Machine::booted();
    let block = vm.block(1, 6);
    vm.send(placement_heap_at(obj(1, 10), block));
    vm.settled(1);
    let bytes = saved(&vm.device).unwrap();
    let full = |on: fn(&Machine)| {
        let next = Machine::made(true, true, true);
        on(&next);
        loaded(&next.device, &bytes).unwrap_err().why().to_owned()
    };
    let blocks = full(|next| next.blocks.full.store(true, Ordering::SeqCst));
    let heap = full(|next| {
        let faults = next.platform.faults();
        faults.at("MTLDevice", "newHeapWithDescriptor:", 0, Fault::OutOfMemory);
    });
    for why in [blocks, heap] {
        assert!(why.contains("isn't enough free graphics memory"), "{why}");
        assert!(why.ends_with("and start the VM again"), "{why}");
    }
    loaded(&Machine::made(true, true, true).device, &bytes).unwrap();
}

/// A block of the region [`Churn`] lays objects in, each kind of its own.
const CHURNED: [u64; 5] = [
    SURFACE_BLOCK,
    SURFACE_BLOCK + 0x1_0000,
    SURFACE_BLOCK + 0x2_0000,
    SURFACE_BLOCK + 0x3_0000,
    SURFACE_BLOCK + 0x4_0000,
];

/// What a [`Churn`]'s guest believes an id names.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Churned {
    PrivateBuffer,
    SharedBuffer,
    SurfaceBuffer,
    PrivateHeap,
    RegionHeap,
    Texture,
    Library,
    Pipeline,
    Other,
}

/// A guest that makes objects of each other and of blocks, destroys them and gives the blocks
/// back in an order `state` picks, whether or not something still lies in them.
struct Churn {
    vm: Machine,
    state: u64,
    named: BTreeMap<u64, Churned>,
    /// The Private blocks it holds.
    private: Vec<u64>,
    /// Which of [`CHURNED`] it holds.
    region: [bool; CHURNED.len()],
    /// How many texture resource ids it used.
    resources: u64,
}

impl Churn {
    /// A number below `n`.
    fn pick(&mut self, n: u64) -> u64 {
        // SplitMix64.
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (z ^ (z >> 31)) % n
    }

    /// An id that names one of `kinds`.
    fn one_of(&mut self, kinds: &[Churned]) -> Option<u64> {
        let of: Vec<u64> = (self.named.iter())
            .filter(|(_, kind)| kinds.contains(kind))
            .map(|(&id, _)| id)
            .collect();
        (!of.is_empty()).then(|| of[self.pick(of.len() as u64) as usize])
    }

    /// An id for a new object, one it used before as often as not: what it named is destroyed.
    fn free(&mut self, but: &[u64]) -> u64 {
        loop {
            let id = obj(1, 10 + self.pick(16));
            if but.contains(&id) {
                continue;
            }
            if self.named.remove(&id).is_some() {
                self.vm.send(object_destroy(id));
            }
            return id;
        }
    }

    fn make(&mut self, id: u64, kind: Churned, create: Vec<u8>) {
        self.vm.send(create);
        self.named.insert(id, kind);
    }

    fn resource(&mut self) -> u64 {
        self.resources += 1;
        self.resources + 7 * RGFX_RESOURCE_ID_SMALL_CHUNK
    }

    /// Whether it holds the `n`th of [`CHURNED`], granted now as often as not where it does not.
    fn holds(&mut self, n: usize) -> bool {
        if !self.region[n] && self.pick(2) == 0 {
            let at = CHURNED[n];
            match n {
                0 => {
                    self.vm.send(block_grant(1, at, SURFACE_BLOCK_SIZE));
                    let cached = RGFX_SURFACE_PAGES_CACHED;
                    let message = self.vm.named(1, at, &[(1, 2)], cached);
                    self.vm.answered(message);
                    self.vm.device.control.decoder().flush_surfaces();
                }
                1 => {
                    self.vm.pages_block(1, at, &[(4, 2)], 0);
                }
                _ => self.vm.send(block_grant(1, at, 0x1_0000)),
            }
            self.region[n] = true;
        }
        self.region[n]
    }

    /// One thing the guest does.
    fn step(&mut self) {
        use Churned::*;
        match self.pick(20) {
            0..4 => {
                let ids: Vec<u64> = self.named.keys().copied().collect();
                if !ids.is_empty() {
                    let id = ids[self.pick(ids.len() as u64) as usize];
                    self.named.remove(&id);
                    self.vm.send(object_destroy(id));
                }
            }
            4 => {
                if self.private.len() < 3 {
                    let block = self.vm.block(1, 3);
                    self.private.push(block);
                }
            }
            5 => {
                if !self.private.is_empty() {
                    let n = self.pick(self.private.len() as u64) as usize;
                    let give = private_give(1, self.private[n], 0x1_0000);
                    if self.vm.answered(give) == RGFX_STATUS_OK {
                        self.private.remove(n);
                    }
                }
            }
            6 | 7 => {
                // The region's blocks are no longer the process's, whatever the answer. This guest
                // grants one again that the device kept, which macOS's kernel never does.
                let n = self.pick(CHURNED.len() as u64) as usize;
                if std::mem::take(&mut self.region[n]) {
                    let size = if n < 2 { SURFACE_BLOCK_SIZE } else { 0x1_0000 };
                    self.vm.answered(block_release(1, CHURNED[n], size));
                }
            }
            8 | 9 => {
                if !self.private.is_empty() {
                    let n = self.pick(self.private.len() as u64) as usize;
                    let block = self.private[n];
                    let at = block + 0x4000 * self.pick(4);
                    let id = self.free(&[]);
                    if self.pick(2) == 0 {
                        self.make(id, PrivateBuffer, private_buffer_at(id, at, 0x4000));
                    } else {
                        self.make(id, PrivateHeap, placement_heap_at(id, block));
                    }
                }
            }
            10 => {
                if let Some(heap) = self.one_of(&[PrivateHeap]) {
                    let id = self.free(&[heap]);
                    if self.pick(2) == 0 {
                        let at = 0x1000 * self.pick(4);
                        self.make(id, PrivateBuffer, buffer_in_heap(id, heap, at));
                    } else {
                        let resource = self.resource();
                        self.make(id, Texture, texture_in_heap(id, resource, heap));
                    }
                }
            }
            11 => {
                let (id, resource) = (self.free(&[]), self.resource());
                self.make(id, Texture, texture_create(id, resource));
            }
            12 => {
                if let Some(parent) = self.one_of(&[Texture]) {
                    let (id, resource) = (self.free(&[parent]), self.resource());
                    self.make(id, Texture, texture_view(id, resource, parent));
                }
            }
            13 => {
                if let Some(parent) = self.one_of(&[PrivateBuffer]) {
                    let (id, resource) = (self.free(&[parent]), self.resource());
                    self.make(id, Texture, texture_from_buffer(id, resource, parent));
                }
            }
            14 | 15 => {
                let n = 2 + self.pick(3) as usize;
                if self.holds(n) {
                    let id = self.free(&[]);
                    let at = CHURNED[n] + 0x8000 * self.pick(2);
                    if self.pick(2) == 0 {
                        let create = buffer_over_host_memory(id, at, 0x1000);
                        self.make(id, SharedBuffer, create);
                    } else {
                        self.make(id, RegionHeap, region_heap(id, at));
                    }
                }
            }
            16 => {
                if let Some(heap) = self.one_of(&[RegionHeap]) {
                    let id = self.free(&[heap]);
                    let at = 0x1000 * self.pick(4);
                    self.make(id, SharedBuffer, buffer_in_region_heap(id, heap, at));
                }
            }
            17 => {
                if self.holds(1) {
                    let id = self.free(&[]);
                    let create = buffer_over_block(&self.vm, id, CHURNED[1], 0);
                    self.make(id, SharedBuffer, create);
                } else if self.holds(0) {
                    let id = self.free(&[]);
                    let length = 2 * self.vm.page();
                    let create = buffer_over_surface_pages(id, length);
                    self.make(id, SurfaceBuffer, create);
                }
            }
            18 => {
                if let Some(buffer) = self.one_of(&[SurfaceBuffer]) {
                    let (id, resource) = (self.free(&[buffer]), self.resource());
                    let none = RGFX_SURFACE_NO_WRITERS;
                    let over = texture_from_iosurface(id, resource, buffer, 9, 32, none);
                    // A view of it is one of an IOSurface's.
                    self.make(id, Texture, over);
                }
            }
            _ => {
                let library = self.one_of(&[Library]);
                match (library, self.one_of(&[Pipeline])) {
                    (Some(library), Some(pipeline)) if self.pick(2) == 0 => {
                        let id = self.free(&[library, pipeline]);
                        let create = function_handle_create(id, pipeline, library);
                        self.vm.asked(create, RGFX_EVT_FUNCTION_POINTER_STATE);
                        self.named.insert(id, Other);
                    }
                    (Some(library), _) => {
                        let id = self.free(&[library]);
                        self.vm.pipeline(id, compute_pipeline_create(id, library));
                        self.named.insert(id, Pipeline);
                    }
                    _ => {
                        let id = self.free(&[]);
                        self.vm.library(id);
                        self.named.insert(id, Library);
                    }
                }
            }
        }
    }
}

/// Whatever a guest's processes make, and in whatever order they destroy it and give its memory
/// back, a save either is refused, and the guest goes on, or loads: a save that ends well and is
/// no VM any more would lose the guest's session. The guest goes on after a load too, and the next
/// save is held to the same
#[test]
fn every_save_is_refused_or_loads_whatever_order_an_app_lets_go_in() {
    let (mut loads, mut refusals) = (0, BTreeMap::new());
    for seed in 0..48 {
        let mut vm = Machine::booted();
        // Ids for the 36 steps' textures.
        for chunk in 7..10 {
            vm.send(resource_id_chunk(1, chunk));
        }
        let mut guest = Churn {
            vm,
            state: seed,
            named: BTreeMap::new(),
            private: Vec::new(),
            region: [false; CHURNED.len()],
            resources: 0,
        };
        for round in 0..3 {
            for _ in 0..12 {
                guest.step();
            }
            guest.vm.settled(1);
            eprintln!("seed {seed}, round {round}: {:?}", guest.named);
            match saved(&guest.vm.device) {
                Ok(_) => {
                    guest.vm = guest.vm.resumed();
                    loads += 1;
                }
                Err(refused) => {
                    *refusals.entry(refused.why().to_owned()).or_insert(0) += 1;
                }
            }
        }
    }
    println!("{loads} saves loaded; refused: {refusals:#?}");
    assert!(loads >= 24, "{loads} saves loaded; refused: {refusals:#?}");
    assert!(!refusals.is_empty());
}

/// A load onto a computer that no longer decodes a video an app has open is refused, and says that
/// the video driver is what changed: the saved identity is the Vulkan driver's alone, so nothing
/// before this tells. Another object that is not made again is refused in the words for any.
#[test]
fn a_video_the_host_no_longer_decodes_is_named_in_the_refusal() {
    let machine = Machine::made(true, true, true);
    let control = machine.device.ending.upgrade().unwrap();
    let refused = |message: Vec<u8>| {
        let record = snapshot::LogRecord {
            context: 0,
            obj_id: 40,
            replay: snapshot::Replay::Message(message),
            numbers: [0; 2],
            import: None,
            names: Vec::new(),
            pins: Vec::new(),
        };
        let refused = control.replay_record(&record, &[], &[]).unwrap_err();
        refused.why().to_owned()
    };
    // The machine's host has no video at all.
    let session = RgfxVideoSessionCreate {
        header: RgfxMsgHeader::of(
            RGFX_CMD_VIDEO_SESSION_CREATE,
            size_of::<RgfxVideoSessionCreate>(),
            0,
        ),
        obj_id: 40,
        codec: RGFX_VIDEO_CODEC_HEVC,
        direction: RGFX_VIDEO_DECODE,
    };
    let why = refused(session.as_bytes().to_vec());
    assert!(why.contains("video driver"), "{why}");
    let why = refused(buffer_in_heap(41, 40, 0));
    assert!(!why.contains("video driver"), "{why}");
}
