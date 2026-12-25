//! The stretches of the device's region imported whole: every buffer over a block of the region
//! (`BUFFER_OVER_HOST_MEMORY`) that lies inside one is a range of its one import.
//!
//! Each of the guest's processes keeps a copy reserve, a buffer of 64 KiB over a block of its own
//! (`guest/bundle/src/RgfxUploads.mm`), and the guest's kext gives the blocks out side by side. An
//! import each is a cost at every command buffer: amdgpu takes each live import in every submission
//! it is asked for, whichever the command buffer uses (**measured** on a Radeon 780M: 0.58 to
//! 0.70 us an import a submission). So the first buffer in a stretch of [`STRETCH`] bytes has the
//! platform import the stretch as a block it knows ([`ViewImports`]), and each buffer over bytes of
//! it, that one too, is made at the import's address plus its offset, which takes no import. The
//! buffers hold the stretch, and the platform frees its import once the last of them went.
//!
//! - **What has none.** A buffer that no one stretch holds, one in the device's own part of the
//!   region (its rings), and every one where an import may write its pages back
//!   ([`crate::platform::ApiPlatform::imports_write_pages`]), as the guest writes the blocks beside
//!   it meanwhile, or where the platform refuses the import: each has an import of its own.
//! - **What it costs.** The import pins the host memory of the whole stretch, 4 MiB at most, while
//!   one buffer over it lives. A shader that reads past its buffer finds the region's bytes there,
//!   as in a slab of the guest's pool.
//! - **A resumed VM.** The stretch's import is saved as that of the first object the guest holds in
//!   it, whose create makes the stretch again at its address ahead of everything else
//!   ([`super::imports`]); the others find it there. A create that a load gives another import is
//!   made with that, in no stretch.

use std::collections::BTreeMap;
use std::sync::{Arc, Weak};

use reims_vgpu_graphics::wire::RGFX_ALLOCATIONS_OFFSET;
use reims_vgpu_vulkan::core::host::HostPtr;
use reims_vgpu_vulkan::core::platform::made_again::{self, ImportCapture};
use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
use reims_vgpu_vulkan::core::platform::values::{NilCause, PagesAccess};
use reims_vgpu_vulkan::core::platform::{HostRange, Platform};

use super::GraphicsDecoder;
use super::surface_pages::known_import;
use super::unkept::Kind;
use crate::platform::ViewImports;

/// The bytes of a stretch, each at a multiple of them in the region, whose last may be shorter.
const STRETCH: u64 = 4 << 20;

/// The stretches live.
pub(super) struct Stretches<P: Platform> {
    /// What imports them; `None` where none is imported.
    imports: Option<ViewImports<P>>,
    /// The buffer over the whole of each, which holds its import, by its offset in the region.
    live: BTreeMap<u64, Weak<P::Buffer>>,
}

impl<P: Platform> Default for Stretches<P> {
    fn default() -> Self {
        let live = BTreeMap::new();
        Stretches {
            imports: None,
            live,
        }
    }
}

/// Where a buffer lies in a stretch, which it holds.
pub(super) struct Placed<P: Platform> {
    /// Its GPU address.
    pub(super) at: u64,
    /// The buffer over the whole stretch.
    _stretch: Arc<P::Buffer>,
}

/// The stretch of a region of `size` bytes that holds the `length` bytes at `at`: its offset and
/// its bytes.
fn stretch_of(size: u64, (at, length): (u64, u64)) -> Option<(u64, u64)> {
    let first = at - at % STRETCH;
    let len = size.checked_sub(first)?.min(STRETCH);
    let holds = (at - first).checked_add(length)? <= len;
    (first >= RGFX_ALLOCATIONS_OFFSET && holds).then_some((first, len))
}

impl<P: Platform> GraphicsDecoder<P> {
    /// The region's stretches are imported through `imports` from now on.
    pub(crate) fn set_region_imports(&self, imports: ViewImports<P>) {
        self.shared.region_stretches.lock().imports = Some(imports);
    }

    /// Where a buffer over the `span` of the region, its offset and length, which the caller
    /// checked lies in a block of the sender's, lies in its stretch, imported on `device` where it
    /// is not; `None` where it is to have an import of its own. Err where a load gives the create
    /// the stretch's import and it is not made there.
    pub(super) fn region_stretch(
        &self,
        device: &P::Device,
        span: (u64, u64),
    ) -> Result<Option<Placed<P>>, NilCause> {
        let Some((first, length)) = stretch_of(self.region.size(), span) else {
            return Ok(None);
        };
        let again = made_again::import_asked();
        if again.is_some_and(|import| import.len != length) {
            return Ok(None);
        }
        let mut stretches = self.shared.region_stretches.lock();
        let Some(imports) = stretches.imports.clone() else {
            return Ok(None);
        };
        let live = stretches.live.get(&first).and_then(Weak::upgrade);
        let stretch = match live {
            Some(stretch) => stretch,
            None => {
                let keep = Arc::clone(&self.region);
                // SAFETY: the stretch lies inside the region, which stays mapped until its last
                // reference goes; the import holds one until the platform frees it, after the
                // buffer.
                let bytes = unsafe {
                    let at = self.region.base().add(first as usize);
                    HostRange::new(HostPtr::from_ptr(at), length)
                };
                let (then, access) = (Box::new(move || drop(keep)), PagesAccess::Writable);
                let made = Kind::Region
                    .making(|| known_import::<P>(&imports, device, bytes, access, then));
                let Some((buffer, _)) = made else {
                    return match again {
                        Some(_) => Err(NilCause::Memory),
                        None => Ok(None),
                    };
                };
                let stretch = Arc::new(buffer);
                stretches.live.retain(|_, held| held.strong_count() > 0);
                stretches.live.insert(first, Arc::downgrade(&stretch));
                stretch
            }
        };
        Ok(Some(Placed {
            at: stretch.gpu_address() + (span.0 - first),
            _stretch: stretch,
        }))
    }

    /// What takes the import of the stretch that holds GPU address `at` at its own again, where one
    /// holds it and the platform gives it back.
    pub(super) fn region_stretch_capture(&self, at: u64) -> Option<ImportCapture> {
        let stretches = self.shared.region_stretches.lock();
        let live: Vec<_> = (stretches.live.values())
            .filter_map(Weak::upgrade)
            .collect();
        drop(stretches);
        (live.iter().filter_map(|stretch| stretch.import_capture())).find(|made| made.holds(at, 1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A buffer lies in the stretch that holds all its bytes, the region's last cut at its end, and
    /// in none where it reaches into a second or lies in the device's own part
    #[test]
    fn a_stretch_holds_a_buffer_whole() {
        let size = 3 * STRETCH + 0x2000;
        assert_eq!(
            stretch_of(size, (STRETCH, STRETCH)),
            Some((STRETCH, STRETCH))
        );
        assert_eq!(
            stretch_of(size, (3 * STRETCH - 1, 1)),
            Some((2 * STRETCH, STRETCH))
        );
        assert_eq!(stretch_of(size, (3 * STRETCH - 1, 2)), None);
        assert_eq!(
            stretch_of(size, (3 * STRETCH, 0x2000)),
            Some((3 * STRETCH, 0x2000))
        );
        assert_eq!(stretch_of(size, (3 * STRETCH, 0x2001)), None);
        assert_eq!(stretch_of(size, (STRETCH - 0x1000, 0x1000)), None);
        assert_eq!(stretch_of(size, (4 * STRETCH, 1)), None);
    }
}
