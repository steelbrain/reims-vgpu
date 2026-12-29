//! A staging buffer over whole pages of the host's own ([`over_pages`]), which the video's
//! hardware writes by DMA through its own registration of them and the platform's GPU then copies
//! into a picture's device caches: the way a picture takes where the hardware's writes into the
//! caches' own memory read wrong (`graphics::nvidia`'s check at its open), with no copy by the CPU.

use std::alloc::Layout;
use std::ptr::NonNull;
use std::sync::Arc;

use reims_vgpu_video::core::device_memory::{DeviceMemory, HostView, MemoryIdentity, MemoryLife};
use reims_vgpu_video::core::surfaces::SurfaceError;
use reims_vgpu_vulkan::core::host::HostPtr;
use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
use reims_vgpu_vulkan::core::platform::{HostRange, Platform};

use super::STORAGE_SHARED;

/// What the pages start at and end on a multiple of: a whole page of every host's page size.
const PAGE: usize = 64 << 10;

/// Set, no staging buffer is made over pages, so that a test times the CPU's copy instead.
#[cfg(test)]
pub(crate) static REFUSE_PAGES: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Whole pages of zeroed memory, freed as they drop.
struct Pages {
    first: NonNull<u8>,
    layout: Layout,
}

// SAFETY: the memory is this allocation's alone, which any thread may reach: the video's hardware
// and the platform's GPU write and read it one after the other, each waited for.
unsafe impl Send for Pages {}
// SAFETY: as above; nothing here reads or writes the bytes through `&self`.
unsafe impl Sync for Pages {}

impl Pages {
    /// At least `len` bytes; `None` where there is no such memory.
    fn new(len: u64) -> Option<Arc<Self>> {
        let len = usize::try_from(len).ok()?.checked_next_multiple_of(PAGE)?;
        let layout = Layout::from_size_align(len, PAGE).ok()?;
        if len == 0 {
            return None;
        }
        // SAFETY: the layout's size is not zero.
        let first = NonNull::new(unsafe { std::alloc::alloc_zeroed(layout) })?;
        Some(Arc::new(Self { first, layout }))
    }
}

impl Drop for Pages {
    fn drop(&mut self) {
        // SAFETY: allocated by `new` with this layout and freed once; whatever reaches the memory
        // (the platform's import, a registration) holds the pages.
        unsafe { std::alloc::dealloc(self.first.as_ptr(), self.layout) };
    }
}

/// The pages under a staging buffer, as the video's hardware takes them: what it makes of them (a
/// registration) goes as this does.
pub(crate) struct StagePages {
    life: MemoryLife,
    pages: Arc<Pages>,
}

impl DeviceMemory for StagePages {
    fn identity(&self) -> MemoryIdentity {
        self.life.identity()
    }

    fn length(&self) -> usize {
        self.pages.layout.size()
    }

    fn host_view(&self) -> Result<HostView, SurfaceError> {
        Ok(HostView {
            first: self.pages.first,
            size: self.pages.layout.size(),
            offset: 0,
            hold: Box::new(Arc::clone(&self.pages)),
        })
    }

    fn pinnable_view(&self) -> Result<HostView, SurfaceError> {
        self.host_view()
    }
}

/// A Shared buffer of `device`'s over new pages of at least `len` bytes, with the pages; `None`
/// where the platform makes none.
pub(super) fn over_pages<P: Platform>(
    device: &P::Device,
    len: u64,
) -> Option<(P::Buffer, Arc<StagePages>)> {
    #[cfg(test)]
    if REFUSE_PAGES.load(std::sync::atomic::Ordering::SeqCst) {
        return None;
    }
    let pages = Pages::new(len)?;
    let size = u64::try_from(pages.layout.size()).ok()?;
    let held = Arc::clone(&pages);
    // SAFETY: the pages stay mapped until the platform has run the deallocator, which holds them.
    let bytes = unsafe { HostRange::new(HostPtr::from_ptr(pages.first.as_ptr()), size) };
    let let_go = Box::new(move || drop(held));
    let buffer = device.new_buffer_over_host_memory(bytes, STORAGE_SHARED, Some(let_go))?;
    let life = MemoryLife::new();
    Some((buffer, Arc::new(StagePages { life, pages })))
}
