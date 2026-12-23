//! A host range over guest memory, which its last release unmaps.

use std::sync::Arc;

use crate::core::host::HostPtr;
use crate::core::platform::Platform;

/// A host range over guest memory that a map made. Shared as `Arc<Mapping<P>>`; the last drop
/// unmaps it (`mach_vm_deallocate(virtual_address, length)` through `P`'s `HostVm`), so where the
/// last reference goes decides when the host sees the unmap.
pub struct Mapping<P: Platform> {
    platform: Arc<P>,
    virtual_address: HostPtr,
    length: u64,
    writable: bool,
}

impl<P: Platform> std::fmt::Debug for Mapping<P> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Mapping")
            .field("virtual_address", &self.virtual_address)
            .field("length", &self.length)
            .field("writable", &self.writable)
            .finish_non_exhaustive()
    }
}

impl<P: Platform> Mapping<P> {
    /// A mapping of `length` bytes at `virtual_address`, which `platform`'s `vm()` unmaps.
    pub fn new(
        platform: Arc<P>,
        virtual_address: HostPtr,
        length: u64,
        writable: bool,
    ) -> Arc<Self> {
        Arc::new(Mapping {
            platform,
            virtual_address,
            length,
            writable,
        })
    }

    /// Where the range is mapped.
    pub fn virtual_address(&self) -> HostPtr {
        self.virtual_address
    }

    /// The range's length.
    pub fn length(&self) -> u64 {
        self.length
    }

    /// Whether the range may be written.
    pub fn writable(&self) -> bool {
        self.writable
    }
}

impl<P: Platform> Drop for Mapping<P> {
    fn drop(&mut self) {
        // The result is ignored.
        let _ = (self.platform.vm()).deallocate(self.virtual_address, self.length);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::testkit::calllog::Arg;
    use crate::core::testkit::platform::FakePlatform;

    #[test]
    fn deallocates_at_last_release_only() {
        let p = Arc::new(FakePlatform::new());
        let m = Mapping::new(p.clone(), HostPtr::from_addr(0x8000), 0x4000, false);
        assert_eq!(m.virtual_address(), HostPtr::from_addr(0x8000));
        assert_eq!(m.length(), 0x4000);
        assert!(!m.writable());
        assert!(Mapping::new(p.clone(), HostPtr::from_addr(0x1000), 7, true).writable());
        p.call_log().clear();
        let m2 = m.clone();
        drop(m);
        assert!(p.call_log().is_empty());
        drop(m2);
        let calls = p.call_log().calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].sel, "mach_vm_deallocate");
        assert_eq!(calls[0].args, vec![Arg::Ptr(0x8000), Arg::U64(0x4000)]);
    }
}
