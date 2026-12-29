//! `RtPlatform` as an `ApiPlatform`: the platform over metal2vulkan-runtime
//! (`reims_vgpu_vulkan::rt_platform`), built piece by piece. A piece not built yet is a counted,
//! typed refusal there. A graphics device's start makes the process's rt device and answers the
//! guest's device info from it; the guest's work is refused at each unbuilt piece it reaches.

use std::sync::OnceLock;

use reims_vgpu_vulkan::core::num::ToU64 as _;
use reims_vgpu_vulkan::core::platform::{Handle as _, Platform};
use reims_vgpu_vulkan::os::GuestRamFile;
use reims_vgpu_vulkan::rt_platform::RestoreFence;
use reims_vgpu_vulkan::{RtPlatform, rt_platform};

use super::*;

/// The pool's blocks of host memory on `device` (`pool::HostMemoryBlocks`): memfds of the
/// process's own imported as dma-bufs, each known to `device` from its take until just before it
/// goes back, as rt's blocks are; `Err` with why where its first import, of 64 KiB, which it gives
/// back, is refused (`HostMemoryBlocks::check`).
#[cfg(target_os = "linux")]
fn host_memory_blocks(
    device: &<RtPlatform as Platform>::Device,
) -> Option<Result<Arc<dyn crate::pool::BlockSource>, String>> {
    let known = Box::new(device.known_blocks().clone());
    let blocks = crate::pool::HostMemoryBlocks::new(device.clone_ref(), known);
    let source = blocks.check().map(|()| Arc::new(blocks));
    Some(source.map(|blocks| blocks as Arc<dyn crate::pool::BlockSource>))
}

/// None off Linux: macOS and Windows make no pool blocks of host memory.
#[cfg(not(target_os = "linux"))]
fn host_memory_blocks(
    _device: &<RtPlatform as Platform>::Device,
) -> Option<Result<Arc<dyn crate::pool::BlockSource>, String>> {
    None
}

impl ApiPlatform for RtPlatform {
    /// rt places a shape's image in a Private block of its own, whose bytes the shape's first
    /// fill writes before anything reads them, rather than clearing an image of its own
    /// ([`ApiPlatform::placed_shape_image`]).
    const PLACED_SHAPE_IMAGES: bool = true;

    /// rt places a pinned buffer or heap at its pin only inside a block it knows that the make
    /// names (`reims_vgpu_vulkan::rt_platform::buffer`, "A pinned address"), and counts each other
    /// one (`rt-gpu-address-unpinned`), which the decoder counts again by kind.
    const PINS_IN_BLOCKS: bool = true;

    fn process() -> Arc<RtPlatform> {
        crate::singleton::platform()
    }

    fn display_thread(&self) -> SerialQueue {
        static DISPLAY: OnceLock<SerialQueue> = OnceLock::new();
        (DISPLAY.get_or_init(|| SerialQueue::new(self.threads(), DISPLAY_THREAD_LABEL))).clone()
    }

    /// The process's platform is the one [`crate::singleton::platform`] made: a platform of a
    /// test's own (`rt_test_end::platform`) is another instance. Asking makes none.
    fn is_process(platform: &Arc<RtPlatform>) -> bool {
        crate::singleton::made().is_some_and(|made| Arc::ptr_eq(made, platform))
    }

    fn keep_code_in_memory(&self, device: &<Self as Platform>::Device) {
        reims_vgpu_vulkan::os::keep_code_in_memory(device.driver_function());
    }

    /// The files behind the map's ranges, registered while the device lives
    /// ([`lease_guest_ram`]): on Linux the views of a pages block's guest pages, an
    /// app's no-copy memory, are mapped from them, and where the GPU takes no pointer to those
    /// pages, the device imports a dma-buf of them (`rt_platform::import_known`). The ranges are
    /// named to the compile helpers' room too, which leaves the guest its unresident RAM.
    fn guest_memory(&self, map: &MemoryMap) -> Box<dyn Any + Send + Sync> {
        lease_guest_ram(map)
    }

    /// rt's blocks (`pool::RtBlocks`), each known to `device` from its take until just before it
    /// goes back (`KnownBlocks`): the buffers and heaps the guest pins inside its pool's blocks
    /// and its Private blocks are ranges of them, at the guest's addresses. The source holds the
    /// platform's handle of `device`, which the let-go of the device counts and waits for.
    fn block_source(
        &self,
        device: &<Self as Platform>::Device,
    ) -> Option<Arc<dyn crate::pool::BlockSource>> {
        let known = Box::new(device.known_blocks().clone());
        Some(Arc::new(crate::pool::RtBlocks::new(
            device.clone_ref(),
            known,
        )))
    }

    /// On Linux, memfds of the process's own imported into `device` as dma-bufs
    /// ([`host_memory_blocks`]). None on macOS and Windows, whose hosts never ask for them.
    fn host_memory_block_source(
        &self,
        device: &<Self as Platform>::Device,
    ) -> Option<Result<Arc<dyn crate::pool::BlockSource>, String>> {
        host_memory_blocks(device)
    }

    /// rt's import of a pages block's view ([`import_view`]).
    fn view_imports(&self) -> Option<ViewImports<RtPlatform>> {
        Some(Arc::new(import_view))
    }

    /// rt's zero-remap import of a pages block's host RAM runs directly into a known Shared copy
    /// block ([`import_view_runs`]).
    fn view_run_imports(&self) -> Option<ViewRunImports<RtPlatform>> {
        Some(Arc::new(import_view_runs))
    }

    /// On Windows, where the first byte of each page a driver imports by its pointer is read and
    /// written back, at every import of it (**measured** on an Intel GPU, with Vulkan alone;
    /// `graphics::decode::surface_cache::shapes`, "The hold"). It isn't that driver's doing alone:
    /// Direct3D 12 opening a heap at the pages' address (`OpenExistingHeapFromAddress`) does it too,
    /// on that GPU's driver and on Windows' own software renderer, so no heap of its is a way out.
    /// **Measured** on a UHD 630, 2 s each, stores to the first bytes of 256 pages of a section
    /// lost while the pages were imported again and again, by a WHPX vCPU and by a thread of the
    /// host's: Vulkan 589 in 97 imports and 248 in 46; Direct3D 12 on the GPU 305 in 27 and 126 in
    /// 10, on the software renderer 143 in 46 and 80 in 48. None was lost at a page's bytes 1 and
    /// 64, nor at the first byte with one import kept while the GPU worked in the first page. That
    /// it is Windows' kernel, as it probes the pages for writing, and so the same for every driver,
    /// is still supposed: no AMD or NVIDIA driver was measured, and every Windows host is taken to
    /// do it. So a second import of pages undoes the GPU's writes through the first too. Not on
    /// Linux: with the GPU filling pages through one import while a second of them was made, none
    /// of 18,419 rounds lost a byte on RADV (Radeon 780M) nor of 7,127 on NVIDIA's driver
    /// (RTX 2080), nor did a CPU's write during the import on either (**measured**). Not run on
    /// ANV, nor on macOS.
    fn imports_write_pages(&self) -> bool {
        cfg!(windows)
    }

    /// On Linux, as the driver answers an import of the page: RADV refuses a memfd's pages, the
    /// guest's RAM and the device's region among them. Elsewhere every import is by its pages'
    /// address.
    #[cfg(target_os = "linux")]
    unsafe fn takes_pointer(
        &self,
        device: &<Self as Platform>::Device,
        at: HostPtr,
        then: Box<dyn FnOnce() + Send>,
    ) -> bool {
        // SAFETY: the caller's contract, which is the same.
        unsafe { rt_platform::takes_pointer(device, at, then) }
    }

    /// The process's default device, or the device whose registry ID is `id`
    /// (`Platform::open_device`).
    fn metal_device(&self, registry_id: Option<u64>) -> Option<<Self as Platform>::Device> {
        match registry_id {
            None => self.system_default_device(),
            Some(id) => self.open_device(id),
        }
    }

    /// The limit rt's device is opened with from now on (`RtPlatform::set_host_memory_limit`):
    /// rt refuses a Shared allocation of its pool, or a Private one spilling out of the GPU's
    /// Private memory type (any, where the GPU shares the host's memory), that would take the host memory it holds past it (rt's
    /// `DeviceOptions::host_memory_limit` and `Limit::HostMemory`).
    fn limit_host_memory(&self, bytes: Option<u64>) {
        self.set_host_memory_limit(bytes);
    }

    /// `RtDevice::memory_room`.
    fn memory_room(device: &Self::Device) -> Option<u64> {
        device.memory_room()
    }

    /// The platform's let-go of the process's rt device (`RtPlatform::let_go_of_device`): where
    /// nothing beyond the platform held it, rt tears it down on the calling thread before this
    /// returns, so that no device of rt's is live as the process exits.
    fn let_go_of_devices(&self, bound: std::time::Duration) -> Result<(), String> {
        self.let_go_of_device(bound)
    }

    /// On Linux a shared mapping of a memfd of the library's, registered in its backing table
    /// (`reims_vgpu_vulkan::os::RegionMemory`): RADV takes no pointer to it and imports dma-bufs
    /// of its blocks' pages (`rt_platform::buffer`, "Dma-bufs of the pages"), which spares each of
    /// the device's submissions amdgpu's walk of every page of a userptr import; a device that
    /// takes the pointer imports it by pointer. None on macOS and Windows, whose region is its own
    /// private memory.
    /// The scanouts' tail lies in the same memfd, past BAR 2's bytes: its pages, like those,
    /// take memory only as they are first touched.
    #[cfg(target_os = "linux")]
    fn graphics_region(
        &self,
        len: usize,
        tail: usize,
    ) -> Option<reims_vgpu_graphics::region::Region> {
        let memory = reims_vgpu_vulkan::os::RegionMemory::new(len.checked_add(tail)?.to_u64())?;
        let base = memory.base();
        // SAFETY: the memory's `len + tail` bytes from its page-aligned first byte are fresh zeros
        // of a mapping of its own, read and write, which nothing else reaches and which it unmaps
        // only as it drops, after the region's last use.
        unsafe {
            reims_vgpu_graphics::region::Region::over_with_tail(base, len, tail, Box::new(memory))
        }
    }

    /// The whole texture, through rt's `getBytes:` (`RtTexture::read_pixels`); `dst` is left as
    /// it was where rt refuses it, counted.
    #[cfg(test)]
    fn read_pixels(
        &self,
        texture: &<Self as Platform>::Texture,
        dst: &mut [u8],
        bytes_per_row: usize,
    ) {
        texture.read_pixels(dst, bytes_per_row);
    }

    /// rt's image for views (`RtObj::<RtDevice>::new_texture_for_views`, metal2vulkan-runtime's
    /// `Device::new_texture_for_views`): it takes no index, and the guest's textures over the
    /// shape are its views at their own. Nil where rt refuses it, counted.
    fn shape_image(
        &self,
        device: &<Self as Platform>::Device,
        desc: &TextureDesc,
    ) -> Option<<Self as Platform>::Texture> {
        device.new_texture_for_views(desc)
    }

    /// rt's image for views placed in a Private block of its own
    /// (`RtObj::<RtDevice>::new_placed_texture_for_views`), its bytes the block's as they are.
    /// `None` where rt places none, counted.
    fn placed_shape_image(
        &self,
        device: &<Self as Platform>::Device,
        desc: &TextureDesc,
    ) -> Option<<Self as Platform>::Texture> {
        device.new_placed_texture_for_views(desc)
    }

    /// Where the device's memory is the host's (rt's `has_unified_memory`): rt makes a texture
    /// over host memory's import in place on such a device alone, and refuses it on a discrete or
    /// virtual one with the host-memory cause (`RtObj::<RtBuffer>::new_texture_in_place_for_views`),
    /// so there a surface's shape lies in place over its pages where it may, the import of the
    /// pages kept while one does (`graphics::decode::surface_cache`'s `shapes`, "In place").
    fn shapes_in_place(&self, device: &<Self as Platform>::Device) -> bool {
        device.rt().has_unified_memory()
    }

    /// The kind of memory the platform's imports of the host's pages lie in where it makes them
    /// all by the pages' pointer (`reims_vgpu_vulkan::rt_platform::pages_memory_kind`).
    fn pages_memory_kind(&self, device: &<Self as Platform>::Device) -> Option<&'static str> {
        let _ = device;
        reims_vgpu_vulkan::rt_platform::pages_memory_kind()
    }

    /// rt's texture over the import's buffer in place alone, an image for views
    /// (`RtObj::<RtBuffer>::new_texture_in_place_for_views`): refused with rt's why where rt would
    /// make it any other way, and the kind of memory the refusal holds for where rt's cause comes
    /// from the descriptor and that kind alone, or from the pitch beside them
    /// (`RtObj::<RtBuffer>::kept_memory`, `rt_platform::holds_at_its_pitch`).
    fn shape_image_in_place(
        &self,
        device: &<Self as Platform>::Device,
        over: &<Self as Platform>::Buffer,
        desc: &TextureDesc,
        (offset, bytes_per_row): (u64, u64),
        fence: &mut dyn RestoreFence,
    ) -> Result<<Self as Platform>::Texture, InPlaceRefused> {
        let _ = device;
        (over.new_texture_in_place_for_views(desc, offset, bytes_per_row, fence))
            .map_err(|why| in_place_refused(why, over.kept_memory(why), bytes_per_row))
    }

    /// rt's answer for a buffer over the import it has not made
    /// (`RtObj::<RtDevice>::texture_over_pages_refused`), the make's own; and while the process
    /// records, whose stream holds no make in place, `recording`, as the make itself is refused
    /// (`RtObj::<RtBuffer>::new_texture_in_place_for_views`).
    fn shape_image_refused(
        &self,
        device: &<Self as Platform>::Device,
        length: u64,
        desc: &TextureDesc,
        (offset, bytes_per_row): (u64, u64),
    ) -> Option<InPlaceRefused> {
        if reims_vgpu_vulkan::recorder::on() {
            return Some(InPlaceRefused::of("recording"));
        }
        let refused = device.texture_over_pages_refused(length, desc, offset, bytes_per_row);
        refused.map(|(why, memory)| in_place_refused(why, memory, bytes_per_row))
    }

    /// The first of the host's video arms that takes the device (`graphics::video_choice`): on
    /// Linux, NVDEC's decodes on an NVIDIA GPU, then VA-API's on the GPU's render node; on
    /// Windows, VA-API's on the GPU's DXGI adapter; none on macOS.
    fn graphics_video(
        &self,
        device: &<Self as Platform>::Device,
        runtime: Arc<dyn reims_vgpu_video::core::runtime::Runtime>,
    ) -> Option<Arc<dyn crate::GraphicsVideo<Self>>> {
        crate::graphics::rt_graphics_video(device, runtime)
    }
}

/// rt's import of the `length` bytes of a pages block's view at `first`, as a no-copy buffer's is
/// made and counted, known to `device` from now (`rt_platform::import_known`), a copy of the pages
/// whose GPU writes are dropped where the block's process maps them read-only (`access`), which
/// reads them once where they never change (`PagesAccess::Unchanging`): its GPU address, what
/// forgets it, and what switches it between known and not ([`KnownSwitch`]). A buffer over the
/// view pinned at the address plus its offset is that range of it, at the guest's address. rt
/// runs `then` once it freed the import.
///
/// The switch forgets the block for now by taking its handle out of the device's known blocks
/// (`KnownBlocks::forget`) and keeping it, so a pin at an address in the import finds no block
/// and is made apart, and knows it again by putting that handle back (`KnownBlocks::know`), at the
/// same address: the import holds its range while it lives, which the view's import buffer, held
/// by whoever switches it, keeps it. The forget lets go of the kept handle too.
fn import_view(
    device: &<RtPlatform as Platform>::Device,
    first: HostPtr,
    length: u64,
    access: PagesAccess,
    then: Box<dyn FnOnce() + Send>,
) -> Option<ViewImport> {
    let sel = "newBufferWithBytesNoCopy:length:options:deallocator:";
    let imported = rt_platform::import_known(device, sel, first, length, access, then);
    let (block, _, at) = imported?;
    let (forget, switch) = known_view_controls(device, block, at);
    Some((at, forget, switch))
}

/// rt's zero-remap import of guest RAM runs `runs` (`length` bytes total) directly into a known
/// Shared copy block (`rt_platform::import_known_runs`).
fn import_view_runs(
    device: &<RtPlatform as Platform>::Device,
    runs: &[(HostPtr, u64)],
    length: u64,
    access: PagesAccess,
    then: Box<dyn FnOnce() + Send>,
) -> Option<ViewRunImport> {
    let sel = "newBufferWithBytesNoCopy:length:options:deallocator:";
    // SAFETY: `SurfaceView::new_scattered` holds `Lease` until `then` runs, keeping every run in
    // guest RAM mapped readable (and writable when `!access.read_only()`) for the import's life.
    let imported =
        unsafe { rt_platform::import_known_runs(device, sel, runs, length, access, then) };
    let (block, copy_ptr, at) = imported?;
    let (forget, switch) = known_view_controls(device, block, at);
    Some((at, copy_ptr, forget, switch))
}

/// Builds the `forget` closure and [`KnownSwitch`] for a known view import `block` at `at`.
fn known_view_controls(
    device: &<RtPlatform as Platform>::Device,
    block: rt_platform::RtBlock,
    at: u64,
) -> (Box<dyn FnOnce() + Send>, KnownSwitch) {
    let (known, id) = (device.known_blocks().clone(), block.id);
    drop(block);
    // The block's handle while it is forgotten for now, to know it again by.
    let parked = Arc::new(Mutex::new(None));
    let (blocks, held) = (known.clone(), Arc::clone(&parked));
    let forget: Box<dyn FnOnce() + Send> = Box::new(move || {
        drop(blocks.forget(id));
        drop(held.lock().take());
    });
    let switch: KnownSwitch = Arc::new(move |know| {
        let mut parked = parked.lock();
        match know {
            false => {
                if let Some(block) = known.forget(id) {
                    *parked = Some(block);
                }
                false
            }
            true => match parked.take() {
                Some(block) => known.know(block).is_some(),
                None => known.at(at, 1).is_some_and(|(block, _)| block.id == id),
            },
        }
    });
    (forget, switch)
}

/// rt's refusal of a shape's image in place for `why`, its rows `bytes_per_row` apart: kept for
/// the kind of memory `memory` where given, and at that pitch alone where the why is its
/// (`rt_platform::holds_at_its_pitch`).
fn in_place_refused(
    why: &'static str,
    memory: Option<&'static str>,
    bytes_per_row: u64,
) -> InPlaceRefused {
    InPlaceRefused {
        why,
        memory,
        bytes_per_row: rt_platform::holds_at_its_pitch(why).then_some(bytes_per_row),
    }
}

/// The files behind `map`'s ranges, registered while what this returns lives
/// (`reims_vgpu_vulkan::os::lease_guest_memory`): on Linux the platform makes its views of the
/// guest's pages of them, and the dma-bufs of those pages. A range without a file is not
/// registered, and a view of its pages is refused as a failed remap is. On macOS nothing is
/// registered, since Mach makes a view by remapping addresses. Every range is named to the room
/// the compile helpers run side by side in too (`reims_vgpu_vulkan::os::hold_guest_ram`), which
/// leaves the guest what of its RAM is not resident yet.
fn lease_guest_ram(map: &MemoryMap) -> Box<dyn Any + Send + Sync> {
    let held = reims_vgpu_vulkan::os::hold_guest_ram(
        (map.ranges().iter())
            .map(|range| (range.host_address.addr().to_u64(), range.physical_length)),
    );
    let ranges = map.ranges().iter().zip(map.files());
    let files = ranges.filter_map(|(range, file)| {
        let file = file.as_ref()?;
        Some(GuestRamFile {
            host: range.host_address.addr().to_u64(),
            guest: range.physical_address,
            length: range.physical_length,
            file: Arc::clone(&file.file),
            offset: file.offset,
        })
    });
    Box::new((reims_vgpu_vulkan::os::lease_guest_memory(files), held))
}
