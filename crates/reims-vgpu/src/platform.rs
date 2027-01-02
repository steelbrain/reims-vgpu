//! What the API needs of a platform beyond core's [`Platform`] ([`ApiPlatform`]), the
//! process's display thread among it.
//!
//! **The display thread.** A graphics device queues its host's cursor callbacks onto one core
//! [`SerialQueue`], made at the process's first device whose host takes them (`graphics`'
//! `HostCursor`), so every display callback of the process runs one at a time in the order it
//! was queued. The queue's worker exits after [`reims_vgpu_vulkan::core::work::queue::IDLE_EXIT`] idle and
//! the next job starts another. The library never waits for it, and a queue's drop joins nothing.
//!
//! **By platform.** The rt platform's `ApiPlatform` is `platform/rt.rs`; on Linux the dma-bufs
//! of host memory mapped from files, which a device imports, are `platform/dma_buf.rs`.

use std::any::Any;
use std::sync::Arc;

use reims_vgpu_vulkan::core::host::HostPtr;
use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::device::{GpuDevice as _, Owner};
use reims_vgpu_vulkan::core::platform::values::{PagesAccess, TextureDesc};
use reims_vgpu_vulkan::core::sync::Mutex;
use reims_vgpu_vulkan::core::work::SerialQueue;
use reims_vgpu_vulkan::rt_platform::RestoreFence;

use crate::memory::MemoryMap;

/// A platform's import of a pages block's view as a block it knows
/// ([`ApiPlatform::view_imports`]): given the device, the view's first byte, on a host page, its
/// length, how the block's process maps its pages (read-only: the import then drops the GPU's
/// writes to them, as Metal's GPU does; and unchanging: it may then read them once), and what
/// runs once the platform freed the import (which holds the view's mapping until then), its
/// [`ViewImport`]. `None` where the platform refuses it, counted.
pub type ViewImports<P> = Arc<
    dyn Fn(
            &<P as Platform>::Device,
            HostPtr,
            u64,
            PagesAccess,
            Box<dyn FnOnce() + Send>,
        ) -> Option<ViewImport>
        + Send
        + Sync,
>;

/// A pages block's view imported as a block the platform knows ([`ViewImports`]): the import's
/// GPU address, at the view's first byte, what forgets the block, which runs as the last buffer
/// over the view at that address goes, and its [`KnownSwitch`].
pub type ViewImport = (u64, Box<dyn FnOnce() + Send>, KnownSwitch);

/// A platform's direct zero-remap import of a pages block's host RAM runs (`(ptr, len)` per
/// contiguous run) as a Shared copy block it knows ([`ApiPlatform::view_run_imports`]), avoiding
/// host VM remapping and teardown TLB shootdowns for views that are imported as copies.
pub type ViewRunImports<P> = Arc<
    dyn Fn(
            &<P as Platform>::Device,
            &[(HostPtr, u64)],
            u64,
            PagesAccess,
            Box<dyn FnOnce() + Send>,
        ) -> Option<ViewRunImport>
        + Send
        + Sync,
>;

/// A pages block's scattered host RAM runs imported as a block the platform knows
/// ([`ViewRunImports`]): the import's GPU address, the contiguous Shared copy host address keyed
/// in `KnownBlocks` for pinned `BUFFER_OVER_PAGES` buffers, what forgets the block, and its
/// [`KnownSwitch`].
pub type ViewRunImport = (u64, HostPtr, Box<dyn FnOnce() + Send>, KnownSwitch);

/// What switches a platform's known import of a pages block's view ([`ViewImports`]) between
/// known and not, the import kept either way: `false` forgets the block for now, so no buffer
/// pinned at an address in it is made in it, and `true` knows it again at its address. It answers
/// whether the block is known after. Once the forget that [`ViewImports`] answers ran, it knows
/// nothing again.
pub type KnownSwitch = Arc<dyn Fn(bool) -> bool + Send + Sync>;

/// A [`KnownSwitch`] that keeps no state and answers what it is asked: the tests' fakes, whose
/// imports no pin resolves in.
#[cfg(test)]
pub(crate) fn fake_known_switch() -> KnownSwitch {
    Arc::new(|known| known)
}

/// Why the platform made no shape's image in place over its surface's pages
/// ([`ApiPlatform::shape_image_in_place`]), and where the refusal holds for every buffer of a kind
/// of memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InPlaceRefused {
    /// A short name, lowercase words joined by hyphens, which the caches count the refusal under
    /// (`rt-shape-in-place-refused-<why>`). The rt platform's are rt's own causes of a texture
    /// over host memory that is not in place.
    pub why: &'static str,
    /// The kind of memory the refused buffer's bytes lie in, as
    /// [`ApiPlatform::pages_memory_kind`] names it, where the refusal comes from the descriptor
    /// and that kind alone, so it holds for a texture of the same descriptor over any buffer of
    /// that kind at any place, at the pitch [`Self::bytes_per_row`] names where it names one: the
    /// caches then ask no further import of it (`graphics::decode::surface_cache`'s `shapes`,
    /// "In place"). `None` where it depends on the buffer or its place, or the kind is not known.
    pub memory: Option<&'static str>,
    /// The pitch the refusal holds at, in bytes, where it comes from the texture's rows too, as
    /// one for the rows the device lays an image of the descriptor out in: a texture of the same
    /// descriptor at another pitch may lie in place. `None` where it holds at every pitch, or
    /// [`Self::memory`] is `None`.
    pub bytes_per_row: Option<u64>,
}

impl InPlaceRefused {
    /// The platform makes no image in place: the default.
    pub const UNBUILT: InPlaceRefused = InPlaceRefused::of("unbuilt");

    /// A refusal for `why` that depends on the buffer or its place.
    pub const fn of(why: &'static str) -> InPlaceRefused {
        InPlaceRefused {
            why,
            memory: None,
            bytes_per_row: None,
        }
    }
}

/// The identity and layout of a texture the platform made on memory a host compositor can import
/// ([`ApiPlatform::exported_plane`]).
#[cfg(target_os = "linux")]
pub struct ExportedPlane {
    /// Its key, which no other texture takes while it lives; a later texture may take it again.
    pub key: u64,
    /// Its life: the texture holds the token's one strong reference, so a token of a key is the
    /// texture's alone, and is gone with it.
    pub life: std::sync::Weak<()>,
    /// Its buffer's layout.
    pub layout: reims_vgpu_window::direct::PlaneLayout,
}

/// What the API asks of a platform beyond core's: the process's instance, its GPU device, a
/// texture's pixels, what it holds of the guest's RAM, a graphics device's region and its video.
pub trait ApiPlatform: Platform {
    /// Whether the platform places a shape's image in memory of its own whose bytes are as they
    /// are ([`ApiPlatform::placed_shape_image`]): a graphics device on it asks for one where a new
    /// shape takes its first fill with its make (`graphics::decode::surface_cache`'s `shapes`,
    /// "Placed images"). False by default.
    const PLACED_SHAPE_IMAGES: bool = false;

    /// Whether the platform keeps a pinned buffer's or heap's GPU address only inside a block it
    /// knows that the make names (a Private block of the sender's, `BufferDesc::pin_block`, or the
    /// block whose mapping holds a no-copy buffer's bytes), and places it at an address of its own
    /// elsewhere (metal2vulkan-runtime's): a graphics device on it counts each pin not kept by the
    /// kind of object (`graphics::decode::unkept`). False by default: the platform keeps every
    /// pin.
    const PINS_IN_BLOCKS: bool = false;

    /// The process's platform, made on first use.
    fn process() -> Arc<Self>;

    /// The display thread, made at the first device whose host takes the cursor: another handle to
    /// the process's one queue ([`DISPLAY_THREAD_LABEL`]).
    fn display_thread(&self) -> SerialQueue;

    /// Whether `platform` is the process's own ([`ApiPlatform::process`]) rather than one a test
    /// made: a graphics device on the process's platform has the process's degradation counts
    /// written again as they change (`graphics`'s `start_counts_thread`), and one on a test's
    /// starts no thread for them. It answers
    /// without making the process's platform. False by default, which only the testkit's platform
    /// keeps: `RtPlatform`, the one platform the C API builds on (`DefaultPlatform`), answers.
    fn is_process(platform: &Arc<Self>) -> bool {
        let _ = platform;
        false
    }

    /// Keeps the program's code, and that of `device`'s driver, in memory the host does not drop,
    /// asked for by the first graphics device on the process's platform
    /// (`reims_vgpu_vulkan::os::keep_code_in_memory`). Nothing by default.
    fn keep_code_in_memory(&self, device: &Self::Device) {
        let _ = device;
    }

    /// The Metal device a config names: `None` is the system's default device, `Some(id)` the
    /// device whose registry ID is `id`. `None` when there is no such device.
    fn metal_device(&self, registry_id: Option<u64>) -> Option<Self::Device>;

    /// The most bytes of the host's memory the platform's device may hold for the guest at once,
    /// `bytes` (`None`: no limit), told before the graphics device asks for its device
    /// ([`Self::metal_device`]): the guest's RAM (`graphics::GraphicsDevice::with_platform`), as a
    /// Mac's GPU holds what it keeps outside its own memory in the Mac's RAM. A platform whose
    /// device holds host memory for the guest past its own memory (metal2vulkan-runtime's: the
    /// Shared pool's allocations, and Private memory that spilled out of the GPU's, or all of it
    /// where the GPU shares the host's memory) refuses an allocation that would take it past them,
    /// as one for memory. Nothing by default.
    fn limit_host_memory(&self, bytes: Option<u64>) {
        let _ = bytes;
    }

    /// The bytes of the host's memory `device` may still take for the guest before it refuses an
    /// object for memory ([`Self::limit_host_memory`]); `None` where it has no limit. It waits for
    /// nothing. `None` by default.
    fn memory_room(device: &Self::Device) -> Option<u64> {
        let _ = device;
        None
    }

    /// Copies the whole of `texture` into `dst`: `height` rows of `width * 4` bytes, each
    /// `bytes_per_row` after the last, for the tests. The caller has checked that `dst` holds them.
    #[cfg(test)]
    fn read_pixels(&self, texture: &Self::Texture, dst: &mut [u8], bytes_per_row: usize);

    /// The layout of the dma-buf `texture`'s pixels lie in, every memory plane of it, where the
    /// platform made it on memory a host compositor can import, and its identity: what a window's
    /// plane can show with no draw of the window's own (`graphics::direct`). `None` where it did
    /// not, by default: every texture on the Vulkan platform today.
    #[cfg(target_os = "linux")]
    fn exported_plane(texture: &Self::Texture) -> Option<ExportedPlane> {
        let _ = texture;
        None
    }

    /// A file of the dma-buf [`Self::exported_plane`] names for `texture`; `None` where there is
    /// none.
    #[cfg(target_os = "linux")]
    fn exported_file(texture: &Self::Texture) -> Option<std::os::fd::OwnedFd> {
        let _ = texture;
        None
    }

    /// A texture of `desc` on `device` of the platform's own, for a helper the guest never
    /// reaches (the window's glyph of the guest's cursor, `graphics::sink`'s `cursor`), so that no
    /// address or ID the guest reads depends on it: a plain texture of a descriptor of `desc` by
    /// default. `None` where the platform refuses it.
    fn own_texture(&self, device: &Self::Device, desc: &TextureDesc) -> Option<Self::Texture> {
        let descriptor = self.texture_descriptor(desc);
        device.new_texture_for(Owner::Host, &descriptor)
    }

    /// A shape's image of `desc` on `device` (`graphics::decode::surface_shapes`): the texture that
    /// the guest's textures over one shape of an IOSurface plane are views of, each at its own
    /// resource index, so that no address or ID the guest reads depends on the image. The
    /// platform's own texture by default ([`ApiPlatform::own_texture`]). `None` where the platform
    /// refuses it.
    fn shape_image(&self, device: &Self::Device, desc: &TextureDesc) -> Option<Self::Texture> {
        self.own_texture(device, desc)
    }

    /// A shape's image of `desc` on `device` as [`ApiPlatform::shape_image`] makes one, placed in
    /// memory whose bytes are as they are, which the caller fills before anything reads them
    /// (`decode::surface_cache`'s `shapes`, "Placed images"). `None` where the platform places
    /// none, as by default: the caller then makes the shape's image as before.
    fn placed_shape_image(
        &self,
        device: &Self::Device,
        desc: &TextureDesc,
    ) -> Option<Self::Texture> {
        let _ = (device, desc);
        None
    }

    /// Whether a shape's image may lie in place over its surface's pages on `device`
    /// ([`ApiPlatform::shape_image_in_place`]): where true, a graphics device on `device` asks for
    /// one at each new shape of a surface whose pages it can import
    /// (`graphics::decode::surface_cache`'s `shapes`, "In place"). False where the device makes
    /// no image in place over the host's memory at all, so that no shape imports its surface's
    /// pages only to be refused. False by default.
    fn shapes_in_place(&self, device: &Self::Device) -> bool {
        let _ = device;
        false
    }

    /// The kind of memory every import of a surface's pages the platform makes on `device` lies
    /// in, known before the import, where it makes them all one way: the kind a refusal of a
    /// shape's image in place names ([`InPlaceRefused::memory`]), which the caches keep a
    /// refusal of a descriptor by, so that a later shape of that descriptor imports no pages only
    /// to be refused. `None` where the kind is chosen at each import, as by default: no refusal is
    /// kept.
    fn pages_memory_kind(&self, device: &Self::Device) -> Option<&'static str> {
        let _ = device;
        None
    }

    /// A shape's image of `desc` on `device` in place over its surface's pages
    /// ([`ApiPlatform::shapes_in_place`]): a texture over `over`, a buffer over the host's import
    /// of the pages, whose texels are the pages' bytes from `offset`, rows `bytes_per_row` apart,
    /// read and written there by every use with no copy, the bytes the guest's CPU wrote there
    /// before the make and after its return kept. A make that copies the bytes out and back
    /// around the image's first layout move runs `fence` around that span, in which a write of
    /// them is lost, and is refused with the fence's why where it refuses
    /// (`reims_vgpu_vulkan::rt_platform::RestoreFence`). Refused where the platform would make it
    /// any other way, with its why ([`InPlaceRefused`]): the caller then makes the shape's image
    /// as before. Refused as [`InPlaceRefused::UNBUILT`] by default.
    fn shape_image_in_place(
        &self,
        device: &Self::Device,
        over: &Self::Buffer,
        desc: &TextureDesc,
        (offset, bytes_per_row): (u64, u64),
        fence: &mut dyn RestoreFence,
    ) -> Result<Self::Texture, InPlaceRefused> {
        let _ = (device, over, desc, offset, bytes_per_row, fence);
        Err(InPlaceRefused::UNBUILT)
    }

    /// Why [`Self::shape_image_in_place`] would refuse an image of `desc` over a buffer over the
    /// host's import of a surface's `length` bytes of pages, at the place and pitch given, asked
    /// before any import: the caches then import no pages for it, and make the shape's image as
    /// before. `None` where it would make the image, or cannot tell before the import: the caches
    /// then import the pages and ask it for the image. `None` by default.
    fn shape_image_refused(
        &self,
        device: &Self::Device,
        length: u64,
        desc: &TextureDesc,
        (offset, bytes_per_row): (u64, u64),
    ) -> Option<InPlaceRefused> {
        let _ = (device, length, desc, offset, bytes_per_row);
        None
    }

    /// What the platform holds of the guest's RAM while a graphics device made over `map` lives:
    /// the views of the surfaces' pages made through the map hold it, and so do the deallocators
    /// of the platform's imports of the map's bytes, until the platform has run them. Nothing by
    /// default.
    fn guest_memory(&self, map: &MemoryMap) -> Box<dyn Any + Send + Sync> {
        let _ = map;
        Box::new(())
    }

    /// The source of the blocks of a graphics device on `device`: the guest's Shared pool's
    /// (`crate::pool`) and its contexts' Private blocks (`pool::PrivateBlocks`). `None` by
    /// default, where the pool's blocks are [`Self::host_memory_block_source`]'s and a Private
    /// block is a range of addresses the host picks.
    fn block_source(&self, device: &Self::Device) -> Option<Arc<dyn crate::pool::BlockSource>> {
        let _ = device;
        None
    }

    /// The source of the guest's Shared pool's blocks on `device` where the host's hypervisor
    /// takes no cacheable mapping of the GPU's own memory as guest memory
    /// (`GraphicsConfig::pool_host_memory`): memory of the process's own that the GPU imports,
    /// which the host maps into the guest as it maps the guest's RAM. `Some(Err)`, with why in
    /// words, where the platform makes such blocks but the GPU refuses the first, which the source
    /// imports as it is made. `None` by default, where the platform makes none, and the device
    /// refuses the host's word.
    fn host_memory_block_source(
        &self,
        device: &Self::Device,
    ) -> Option<Result<Arc<dyn crate::pool::BlockSource>, String>> {
        let _ = device;
        None
    }

    /// What imports a pages block's view as a block the platform knows, on a platform that keeps
    /// a pin only inside a block it knows ([`ApiPlatform::PINS_IN_BLOCKS`]): a graphics device on
    /// it answers a pages block's `SURFACE_PAGES` with its view's import's own GPU address
    /// (`graphics::decode::surface_pages`, "Addresses the host gives"). `None` by default, where
    /// the host picks the address and the platform keeps a pin anywhere.
    fn view_imports(&self) -> Option<ViewImports<Self>>
    where
        Self: Sized,
    {
        None
    }

    /// Optional direct zero-remap import path ([`ViewRunImports`]) that copies guest RAM runs
    /// directly into a known Shared copy block without remapping host virtual memory. Used for
    /// read-only and unchanging pages blocks, which the Vulkan platform always imports as copies.
    fn view_run_imports(&self) -> Option<ViewRunImports<Self>>
    where
        Self: Sized,
    {
        None
    }

    /// Whether an import of host memory ([`Self::view_imports`]) may write bytes of its pages back
    /// as it found them while it is made, so that a write of the guest's meanwhile is lost: a
    /// graphics device on such a platform answers a pages block's `SURFACE_PAGES` once its view's
    /// import is made, not before (it offers no `IMPORT_ADDRESSES_LATER`), and a `SET_SCANOUT`
    /// once the scanout's pages are imported (`graphics::sink`, "The import"); it imports each
    /// block of the region once while someone holds it (`graphics::decode::region_stretch`,
    /// "Blocks"); and it waits before a pages block's import for the GPU work that may write the
    /// pages through an earlier one, which the import undoes too
    /// (`graphics::decode::surface_pages`, "An import over pages imported already"). False by
    /// default.
    fn imports_write_pages(&self) -> bool {
        false
    }

    /// Whether `device` takes the page of host memory at `at` by its address, so that a make in
    /// place over an import of it may copy the bytes out and back, where the GPU shares the CPU's
    /// memory. A graphics device asks it of the guest's RAM and of its region, and offers no
    /// `SURFACE_HOLD` where neither is taken so: no make of its copies bytes, and the guest would
    /// wait for each make for nothing. True by default.
    ///
    /// # Safety
    /// The page is mapped, readable and writable, until `then` runs or drops.
    unsafe fn takes_pointer(
        &self,
        device: &Self::Device,
        at: HostPtr,
        then: Box<dyn FnOnce() + Send>,
    ) -> bool {
        let _ = (device, at, then);
        true
    }

    /// Lets go of the GPU devices the platform keeps for the process, once nothing beyond its own
    /// keeps holds one, waiting at most `bound` for that: a device made after it is a new one.
    /// `Err` names what still held one when the wait ended, and nothing is let go then. Nothing
    /// to let go of by default.
    fn let_go_of_devices(&self, bound: std::time::Duration) -> Result<(), String> {
        let _ = bound;
        Ok(())
    }

    /// A graphics device's region of `len` bytes (BAR 2, `reims_vgpu_graphics::region::Region`),
    /// with its scanouts' tail of `tail` bytes past them (BAR 5, `Region::over_with_tail`; 0 for
    /// none), in memory of the platform's own, where its GPUs import that better than the
    /// region's own private anonymous memory; `None` by default, and where the host gives none,
    /// for the region's own ([`crate::GraphicsDevice::with_platform`]).
    fn graphics_region(
        &self,
        len: usize,
        tail: usize,
    ) -> Option<reims_vgpu_graphics::region::Region> {
        let _ = (len, tail);
        None
    }

    /// The host's hardware video for a graphics device on `device`, the guest's video driver's
    /// (`crate::GraphicsVideo`), whose host APIs' threads and waits are `runtime`'s; `None` where
    /// the platform has none, and by default.
    fn graphics_video(
        &self,
        device: &Self::Device,
        runtime: Arc<dyn reims_vgpu_video::core::runtime::Runtime>,
    ) -> Option<Arc<dyn crate::GraphicsVideo<Self>>> {
        let _ = (device, runtime);
        None
    }
}

/// A graphics device's region of `len` bytes for a test on a platform, as the device takes one
/// ([`crate::GraphicsDevice::with_platform`]): the platform's ([`ApiPlatform::graphics_region`]),
/// else the region's own private anonymous mapping.
#[cfg(test)]
pub(crate) fn test_region<P: ApiPlatform>(
    platform: &P,
    len: usize,
) -> reims_vgpu_graphics::region::Region {
    (platform.graphics_region(len, 0))
        .or_else(|| reims_vgpu_graphics::region::Region::new(len))
        .expect("a region")
}

#[cfg(test)]
pub(crate) use reims_vgpu_vulkan::answer::counted;

/// The display thread's label: a diagnostic.
pub const DISPLAY_THREAD_LABEL: &str = "reims-vgpu.display";

#[cfg(target_os = "linux")]
mod dma_buf;
mod rt;
/// A dma-buf of host memory the library mapped from files, for a device to import.
#[cfg(target_os = "linux")]
pub(crate) use dma_buf::host_dma_buf;

#[cfg(any(test, feature = "testkit"))]
mod fake {
    use reims_vgpu_vulkan::core::testkit::FakePlatform;
    use reims_vgpu_vulkan::core::testkit::platform::FAKE_REGISTRY_ID;

    use super::*;

    /// The memory a fake device says it has left for the guest ([`ApiPlatform::memory_room`]):
    /// more than any test makes.
    pub(crate) const FAKE_MEMORY_ROOM: u64 = 7 << 30;

    thread_local! {
        /// Each test thread's process.
        static PLATFORM: Arc<FakePlatform> = Arc::new(FakePlatform::new());
        /// What a fake process on this thread was told of the host memory its device may hold
        /// ([`ApiPlatform::limit_host_memory`]), in order, each with whether a device had been
        /// asked for on the thread before it (`fake_host_memory_limits`, in tests).
        static HOST_MEMORY_LIMITS: std::cell::RefCell<Vec<(Option<u64>, bool)>> =
            const { std::cell::RefCell::new(Vec::new()) };
        /// Whether a fake process was asked for a device on this thread.
        static DEVICE_ASKED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        /// Whether a fake process's imports may write their pages on this thread
        /// (`fake_imports_write_pages`, in tests).
        static IMPORTS_WRITE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        /// What fake processes' devices answer on this thread of the pages they are next asked to
        /// take by their address, in order (`fake_takes_pointers`, in tests), and yes past them.
        static TAKES_POINTERS: std::cell::RefCell<std::collections::VecDeque<bool>> =
            const { std::cell::RefCell::new(std::collections::VecDeque::new()) };
    }

    /// Has fake processes' devices answer `takes`, on this thread, of the pages they are next asked
    /// to take by their address, in order ([`ApiPlatform::takes_pointer`]).
    #[cfg(test)]
    pub(crate) fn fake_takes_pointers(takes: &[bool]) {
        TAKES_POINTERS.with(|held| *held.borrow_mut() = takes.iter().copied().collect());
    }

    /// Has fake processes answer on this thread, from now on, that their imports may write their
    /// pages ([`ApiPlatform::imports_write_pages`]).
    #[cfg(test)]
    pub(crate) fn fake_imports_write_pages() {
        IMPORTS_WRITE.with(|write| write.set(true));
    }

    /// What fake processes on this thread were told of the host memory their device may hold,
    /// in order, each with whether a device had been asked for on the thread before it.
    #[cfg(test)]
    pub(crate) fn fake_host_memory_limits() -> Vec<(Option<u64>, bool)> {
        HOST_MEMORY_LIMITS.with(|told| told.borrow().clone())
    }

    /// The fake processes that import their pages blocks' views as blocks they know, each with
    /// what imports them (`fake_view_imports`, in tests).
    static VIEW_IMPORTS: Mutex<Vec<(std::sync::Weak<FakePlatform>, ViewImports<FakePlatform>)>> =
        parking_lot::const_mutex(Vec::new());

    /// Has `platform` import each pages block's view as a block it knows, through `imports`, as
    /// metal2vulkan-runtime's does ([`ApiPlatform::view_imports`]): a graphics device made on it
    /// from now on offers what goes with them. The entries of processes gone are dropped here.
    #[cfg(test)]
    pub(crate) fn fake_view_imports(
        platform: &Arc<FakePlatform>,
        imports: ViewImports<FakePlatform>,
    ) {
        let mut held = VIEW_IMPORTS.lock();
        held.retain(|(p, _)| p.strong_count() > 0);
        held.push((Arc::downgrade(platform), imports));
    }

    /// The fake processes that give blocks, each with their source (`fake_block_source`, in tests).
    static BLOCK_SOURCES: Mutex<Vec<(std::sync::Weak<FakePlatform>, FakeSource)>> =
        parking_lot::const_mutex(Vec::new());

    /// A fake process's block source.
    type FakeSource = Arc<dyn crate::pool::BlockSource>;

    /// Has `platform` give the blocks of `source`, as metal2vulkan-runtime's gives its own
    /// ([`ApiPlatform::block_source`]), to a graphics device made on it from now on. The entries
    /// of processes gone are dropped here.
    #[cfg(test)]
    pub(crate) fn fake_block_source(
        platform: &Arc<FakePlatform>,
        source: Arc<dyn crate::pool::BlockSource>,
    ) {
        let mut held = BLOCK_SOURCES.lock();
        held.retain(|(p, _)| p.strong_count() > 0);
        held.push((Arc::downgrade(platform), source));
    }

    /// The testkit's platform: a process per test thread, its one device (registry ID
    /// [`FAKE_REGISTRY_ID`]), and pixels that read as zero. A process a test gave view imports
    /// (`fake_view_imports`, in tests) answers them, and one it gave a block source
    /// (`fake_block_source`) gives its blocks; its host memory blocks are [`HostBlocks`]'.
    ///
    /// [`HostBlocks`]: crate::pool::HostBlocks
    impl ApiPlatform for FakePlatform {
        fn process() -> Arc<FakePlatform> {
            PLATFORM.with(Arc::clone)
        }

        /// The fake process's own.
        fn display_thread(&self) -> SerialQueue {
            self.serial_queue(DISPLAY_THREAD_LABEL)
        }

        fn block_source(
            &self,
            _device: &<Self as Platform>::Device,
        ) -> Option<Arc<dyn crate::pool::BlockSource>> {
            let held = BLOCK_SOURCES.lock();
            let mine =
                (held.iter()).find(|(p, _)| p.strong_count() > 0 && std::ptr::eq(p.as_ptr(), self));
            mine.map(|(_, source)| Arc::clone(source))
        }

        fn host_memory_block_source(
            &self,
            _device: &<Self as Platform>::Device,
        ) -> Option<Result<Arc<dyn crate::pool::BlockSource>, String>> {
            Some(Ok(Arc::new(crate::pool::HostBlocks::new())))
        }

        fn view_imports(&self) -> Option<ViewImports<Self>> {
            let held = VIEW_IMPORTS.lock();
            // A process gone may have left its entry, at an address a new one can take.
            let mine =
                (held.iter()).find(|(p, _)| p.strong_count() > 0 && std::ptr::eq(p.as_ptr(), self));
            mine.map(|(_, imports)| Arc::clone(imports))
        }

        /// Whether a test said so on this thread (`fake_imports_write_pages`, in tests).
        fn imports_write_pages(&self) -> bool {
            IMPORTS_WRITE.with(std::cell::Cell::get)
        }

        /// Where a test said so on this thread (`fake_takes_pointers`, in tests).
        unsafe fn takes_pointer(
            &self,
            _device: &<Self as Platform>::Device,
            _at: HostPtr,
            _then: Box<dyn FnOnce() + Send>,
        ) -> bool {
            TAKES_POINTERS.with(|takes| takes.borrow_mut().pop_front().unwrap_or(true))
        }

        fn metal_device(&self, registry_id: Option<u64>) -> Option<<Self as Platform>::Device> {
            DEVICE_ASKED.with(|asked| asked.set(true));
            match registry_id {
                None => Some(self.device()),
                Some(id) => (id == FAKE_REGISTRY_ID).then(|| self.device()),
            }
        }

        /// Recorded, with whether a device was asked for on the thread before it
        /// (`fake_host_memory_limits`, in tests); the fake's device holds no host memory of the
        /// guest's past its own.
        fn limit_host_memory(&self, bytes: Option<u64>) {
            let asked = DEVICE_ASKED.with(std::cell::Cell::get);
            HOST_MEMORY_LIMITS.with(|told| told.borrow_mut().push((bytes, asked)));
        }

        /// [`FAKE_MEMORY_ROOM`].
        fn memory_room(_device: &Self::Device) -> Option<u64> {
            Some(FAKE_MEMORY_ROOM)
        }

        #[cfg(test)]
        fn read_pixels(
            &self,
            _texture: &<Self as Platform>::Texture,
            dst: &mut [u8],
            _bytes_per_row: usize,
        ) {
            dst.fill(0);
        }

        /// The plane a test gave the texture (`fake_exported_plane`, in tests).
        #[cfg(all(test, target_os = "linux"))]
        fn exported_plane(texture: &<Self as Platform>::Texture) -> Option<ExportedPlane> {
            let id = reims_vgpu_vulkan::core::platform::Handle::id(texture);
            (EXPORTED.lock().iter().rev()).find(|(t, _)| *t == id).map(
                |(_, (key, life, layout))| ExportedPlane {
                    key: *key,
                    life: life.clone(),
                    layout: *layout,
                },
            )
        }

        /// `/dev/null`, for a texture a test gave a plane.
        #[cfg(all(test, target_os = "linux"))]
        fn exported_file(texture: &<Self as Platform>::Texture) -> Option<std::os::fd::OwnedFd> {
            Self::exported_plane(texture)?;
            std::fs::File::open("/dev/null").ok().map(Into::into)
        }
    }

    /// A texture's dma-buf plane, as `fake_exported_plane` gave it: its key, life and layout.
    #[cfg(all(test, target_os = "linux"))]
    type Exported = (
        u64,
        std::sync::Weak<()>,
        reims_vgpu_window::direct::PlaneLayout,
    );

    /// The textures a test gave a dma-buf plane, as a platform that made them on exported memory
    /// would, with their keys, lives and layouts (`fake_exported_plane`, in tests).
    #[cfg(all(test, target_os = "linux"))]
    static EXPORTED: Mutex<Vec<(reims_vgpu_vulkan::core::platform::ObjId, Exported)>> =
        parking_lot::const_mutex(Vec::new());

    /// Has the fake platform answer `texture` as lying on an exported dma-buf plane of `layout`,
    /// under `key` ([`ApiPlatform::exported_plane`]): the texture's life token, which the test
    /// holds as the texture would, and drops where the texture goes.
    #[cfg(all(test, target_os = "linux"))]
    pub(crate) fn fake_exported_plane(
        texture: &<FakePlatform as Platform>::Texture,
        key: u64,
        layout: reims_vgpu_window::direct::PlaneLayout,
    ) -> std::sync::Arc<()> {
        let life = std::sync::Arc::new(());
        EXPORTED.lock().push((
            reims_vgpu_vulkan::core::platform::Handle::id(texture),
            (key, std::sync::Arc::downgrade(&life), layout),
        ));
        life
    }
}
#[cfg(all(test, target_os = "linux"))]
pub(crate) use fake::fake_exported_plane;
#[cfg(test)]
pub(crate) use fake::{
    FAKE_MEMORY_ROOM, fake_block_source, fake_host_memory_limits, fake_imports_write_pages,
    fake_takes_pointers, fake_view_imports,
};

#[cfg(test)]
mod tests {
    use std::sync::mpsc;

    use reims_vgpu_vulkan::core::testkit::FakePlatform;

    use super::*;

    /// Every display gets the same thread: jobs through two handles run in one order, on the
    /// queue's worker
    #[test]
    fn one_display_thread() {
        let p = Arc::new(FakePlatform::new());
        let a = p.display_thread();
        let b = p.display_thread();
        let (tx, rx) = mpsc::channel();
        for i in 0..8 {
            let tx = tx.clone();
            let q = if i % 2 == 0 { &a } else { &b };
            q.exec_async(move || tx.send(i).unwrap());
        }
        let got: Vec<i32> = (0..8).map(|_| rx.recv().unwrap()).collect();
        assert_eq!(got, (0..8).collect::<Vec<_>>());
    }

    /// The platform's devices: the default one, the same object again by the registry ID the
    /// platform answers for it, and none for an ID no device has (`UINT64_MAX`)
    #[test]
    fn on_vulkan_the_devices_by_registry_id() {
        use reims_vgpu_vulkan::core::platform::Handle as _;

        let p = crate::rt_test_end::platform();
        let d = p.metal_device(None).expect("an rt device");
        let id = d.facts().registry_id;
        assert_eq!(p.metal_device(Some(id)).map(|o| o.id()), Some(d.id()));
        assert_eq!(p.metal_device(None).map(|o| o.id()), Some(d.id()));
        assert!(p.metal_device(Some(u64::MAX)).is_none());
    }

    /// A test build's shader cache is the tests' own, `reims-vgpu-vulkan-tests` in the user's
    /// cache directory (`~/.cache` on Linux and macOS): this crate's tests turn on the Vulkan
    /// crate's `testkit` feature, which makes them a test build there too, so no test reads or
    /// writes the cache the library's hosts share, nor the device checks kept beside it
    #[test]
    fn a_test_build_s_shader_cache_is_the_tests_own() {
        let dir = reims_vgpu_vulkan::os::cache_directory().expect("a shader cache directory");
        let cache = reims_vgpu_vulkan::os::user_cache_directory().expect("a user cache directory");
        assert_eq!(dir, cache.join("reims-vgpu-vulkan-tests"));
    }

    /// The platform's lease of the guest's RAM lets views be made of the pages the host
    /// names a file behind, showing the file from its offset, while it lives; never of a range
    /// without a file
    #[cfg(target_os = "linux")]
    #[test]
    fn the_lease_lets_views_be_made_of_the_guests_ram() {
        use std::os::fd::{AsRawFd as _, FromRawFd as _, OwnedFd};

        use reims_vgpu_vulkan::RtPlatform;
        use reims_vgpu_vulkan::core::platform::os::vm::{HostAddr, HostVm as _};
        use reims_vgpu_vulkan::os::OsVm;

        use crate::memory::MemoryFile;

        const LEN: u64 = 0x4000;
        let p = RtPlatform::new();
        let vm = OsVm::new();
        // The guest's RAM as QEMU maps it: a shared mapping of a memfd, from an offset into it.
        // SAFETY: a NUL-terminated name; the descriptor is owned from here on.
        let fd = unsafe { libc::memfd_create(c"rvg-ram".as_ptr(), libc::MFD_CLOEXEC) };
        assert!(fd >= 0);
        // SAFETY: a descriptor this test just made, owned once.
        let fd = Arc::new(unsafe { OwnedFd::from_raw_fd(fd) });
        // SAFETY: sizing the file this test owns.
        assert_eq!(
            unsafe { libc::ftruncate(fd.as_raw_fd(), 2 * LEN as libc::off_t) },
            0
        );
        // SAFETY: a new shared mapping of the file's second `LEN` bytes, unmapped below.
        let ram = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                LEN as usize,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd.as_raw_fd(),
                LEN as libc::off_t,
            )
        };
        assert_ne!(ram, libc::MAP_FAILED);
        let ram = HostAddr::from_ptr(ram.cast::<u8>());
        let plain = vm.allocate_anywhere(LEN).unwrap();
        let mut map = MemoryMap::new();
        let file = MemoryFile {
            file: Arc::clone(&fd),
            offset: LEN,
        };
        // SAFETY: both ranges stay mapped while the lease lives, and no device is made over them.
        unsafe {
            map.push_with_file(0, LEN, ram.as_ptr(), Some(file));
            map.push(LEN, LEN, plain.as_ptr());
        }
        // A view of `LEN` bytes from `from`: the byte it shows at 0x10, if one can be made.
        let view = |from: HostAddr| {
            let at = vm.allocate_anywhere(LEN).unwrap();
            let shown = vm.remap_shared_overwrite(at, from, LEN).ok().map(|_| {
                // SAFETY: the view was just mapped readable.
                unsafe { at.as_ptr::<u8>().add(0x10).read_volatile() }
            });
            assert!(vm.deallocate(at, LEN).is_success());
            shown
        };
        // SAFETY: the guest's RAM, mapped writable above.
        unsafe { ram.as_ptr::<u8>().add(0x10).write_volatile(0x5a) };
        assert_eq!(view(ram), None, "no file is known before the lease");
        let lease = p.guest_memory(&map);
        assert_eq!(view(ram), Some(0x5a));
        assert_eq!(view(plain), None, "a range without a file");
        drop(lease);
        assert_eq!(view(ram), None, "the lease's registration went with it");
        drop(map);
        // SAFETY: the mapping made above, which nothing uses any more.
        assert_eq!(unsafe { libc::munmap(ram.as_ptr(), LEN as usize) }, 0);
        assert!(vm.deallocate(plain, LEN).is_success());
    }
}
