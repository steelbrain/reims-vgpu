//! A guest surface's memory for the arms' tests, this crate's and reims-vgpu's: whole pages of the
//! test's own ([`Pages`], a device's as [`PagesMemory`]), and host bytes ([`HostSurface`]).

// A test's own memory: a failure here fails the test.
#![allow(unsafe_code, clippy::expect_used, clippy::indexing_slicing)]

use std::alloc::Layout;
use std::ptr::NonNull;
use std::sync::Arc;

use super::device_memory::{DeviceMemory, HostView, MemoryIdentity, MemoryLife};
use super::surfaces::SurfaceError;

/// The alignment and size multiple of a test surface's memory: whole pages on every host's page
/// size.
pub const PAGE: usize = 64 << 10;

/// Whole pages of host memory, as the view of a surface the guest lent.
pub struct Pages {
    /// The first byte.
    pub first: NonNull<u8>,
    /// The bytes, a multiple of [`PAGE`] where a surface asks one.
    pub len: usize,
}

// SAFETY: the memory is the test's own allocation, which any thread may reach; the test reads it
// only once a picture's copy into it is done.
unsafe impl Send for Pages {}
// SAFETY: as above.
unsafe impl Sync for Pages {}

impl Pages {
    fn layout(len: usize) -> Layout {
        Layout::from_size_align(len, PAGE).expect("a layout")
    }

    /// `len` bytes of pages, not initialised: [`Self::fill`] first.
    pub fn new(len: usize) -> Arc<Self> {
        // SAFETY: the layout's size is not zero.
        let at = unsafe { std::alloc::alloc(Self::layout(len)) };
        Arc::new(Self {
            first: NonNull::new(at).expect("the test's memory"),
            len,
        })
    }

    /// Sets every byte to `byte`, with no copy into them in flight.
    pub fn fill(&self, byte: u8) {
        // SAFETY: `len` bytes allocated from `first`, which no copy writes meanwhile.
        unsafe { std::ptr::write_bytes(self.first.as_ptr(), byte, self.len) };
    }

    /// Writes `bytes` at `at`, with no copy from or into them in flight.
    pub fn write(&self, at: usize, bytes: &[u8]) {
        assert!(at + bytes.len() <= self.len, "inside the pages");
        // SAFETY: inside the `len` bytes allocated from `first` (checked above), which no copy
        // reads or writes meanwhile.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.first.as_ptr().add(at), bytes.len());
        }
    }

    /// Its bytes, which nothing writes while they are borrowed: a decode's copy is done when it
    /// returns.
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: `len` bytes allocated from `first`, initialised by `fill` first, with no write
        // in flight while borrowed.
        unsafe { std::slice::from_raw_parts(self.first.as_ptr(), self.len) }
    }
}

impl Drop for Pages {
    fn drop(&mut self) {
        // SAFETY: allocated by `new` with this layout, freed once, after the buffer over them went.
        unsafe { std::alloc::dealloc(self.first.as_ptr(), Self::layout(self.len)) };
    }
}

/// The pages as the host's video takes a lent surface's: their identity lives as long as this.
pub struct PagesMemory {
    /// The identity's life.
    pub life: MemoryLife,
    /// The memory.
    pub pages: Arc<Pages>,
}

impl DeviceMemory for PagesMemory {
    fn identity(&self) -> MemoryIdentity {
        self.life.identity()
    }

    fn length(&self) -> usize {
        self.pages.len
    }

    fn host_view(&self) -> Result<HostView, SurfaceError> {
        Ok(HostView {
            first: self.pages.first,
            size: self.pages.len,
            offset: 0,
            hold: Box::new(Arc::clone(&self.pages)),
        })
    }

    fn pinnable_view(&self) -> Result<HostView, SurfaceError> {
        self.host_view()
    }
}

/// A guest surface's memory in host bytes, which a [`HostView`] reaches.
pub struct HostSurface {
    /// The identity's life.
    pub life: MemoryLife,
    /// The memory.
    pub bytes: Box<[u8]>,
}

impl DeviceMemory for HostSurface {
    fn identity(&self) -> MemoryIdentity {
        self.life.identity()
    }

    fn length(&self) -> usize {
        self.bytes.len()
    }

    fn host_view(&self) -> Result<HostView, SurfaceError> {
        Ok(HostView {
            first: NonNull::from(&self.bytes[0]),
            size: self.bytes.len(),
            offset: 0,
            hold: Box::new(()),
        })
    }

    fn pinnable_view(&self) -> Result<HostView, SurfaceError> {
        self.host_view()
    }
}
