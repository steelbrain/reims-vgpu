//! COM on Windows, as much of it as the crate's bindings need: an object we hold a reference of
//! ([`Com`]), whose methods are called through its vtable, and the system libraries' functions,
//! found at run time ([`system_function`]). The bindings over it are Direct3D 12's and Direct3D
//! 11's (`crate::vaapi`'s `d3d12` and `d3d11`) and Media Foundation's (`crate::mediafoundation`).
//!
//! Each method is named by the index the Windows SDK's headers give it in its interface's vtable.
//! Only methods that return nothing, a scalar or an `HRESULT` are called: one that returns a
//! structure has another calling convention.

use std::ffi::{CStr, c_void};
use std::ptr::{NonNull, null_mut};

/// `HRESULT`: an error where negative.
pub(crate) type Hresult = i32;

/// `GUID`, an interface's or an attribute's name.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Guid {
    data1: u32,
    data2: u16,
    data3: u16,
    data4: [u8; 8],
}

/// The GUID of its four parts, as the Windows SDK's headers write them.
pub(crate) const fn guid(data1: u32, data2: u16, data3: u16, data4: [u8; 8]) -> Guid {
    Guid {
        data1,
        data2,
        data3,
        data4,
    }
}

// The vtable indices of `IUnknown`'s methods.
const QUERY_INTERFACE: usize = 0;
const ADD_REF: usize = 1;
const RELEASE: usize = 2;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryW(name: *const u16) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const std::ffi::c_char) -> *mut c_void;
}

/// The address of `symbol` in the system library `library`, loaded once and never unloaded.
pub(crate) fn system_function(library: &str, symbol: &CStr) -> Result<NonNull<c_void>, String> {
    let wide: Vec<u16> = library.encode_utf16().chain([0]).collect();
    // SAFETY: `wide` is NUL-terminated UTF-16 naming a system library.
    let module = unsafe { LoadLibraryW(wide.as_ptr()) };
    if module.is_null() {
        return Err(format!(
            "cannot load {library}: {}",
            std::io::Error::last_os_error()
        ));
    }
    // SAFETY: `module` is a loaded module, never freed, and `symbol` is NUL-terminated.
    NonNull::new(unsafe { GetProcAddress(module, symbol.as_ptr()) }).ok_or_else(|| {
        format!(
            "{library} has no {}: {}",
            symbol.to_string_lossy(),
            std::io::Error::last_os_error()
        )
    })
}

/// `call`'s `HRESULT` as a result: `Err` naming `what` where it failed.
pub(crate) fn check(what: &str, result: Hresult) -> Result<(), String> {
    if result < 0 {
        // The HRESULT's bits, as Windows writes them.
        Err(format!("{what} failed: {:#010x}", result.cast_unsigned()))
    } else {
        Ok(())
    }
}

/// A COM object we hold one reference of, released when dropped.
#[derive(Debug)]
pub(crate) struct Com(NonNull<c_void>);

// SAFETY: the objects held are Direct3D 12's, Direct3D 11's, DXGI's and Media Foundation's.
// Direct3D 12's and DXGI's, and Direct3D 11's devices, are free-threaded: their methods may be
// called from any thread. A Direct3D 11 device context is not, and `crate::vaapi`'s `d3d11` calls
// one only under the lock of its state, from one thread at a time. Media Foundation's are made and
// used in the process's multithreaded apartment, whose objects any of its threads may call
// (`crate::mediafoundation`).
unsafe impl Send for Com {}
// SAFETY: as above.
unsafe impl Sync for Com {}

impl Com {
    /// The object `out` names, made by a call that returned `result`.
    pub(crate) fn made(what: &str, result: Hresult, out: *mut c_void) -> Result<Com, String> {
        check(what, result)?;
        NonNull::new(out)
            .map(Com)
            .ok_or_else(|| format!("{what} made nothing"))
    }

    pub(crate) fn raw(&self) -> *mut c_void {
        self.0.as_ptr()
    }

    /// Another reference of the object (`AddRef`, every COM object's method 1), released when
    /// dropped.
    pub(crate) fn another(&self) -> Com {
        // SAFETY: `AddRef` is every COM object's method 1; the reference it adds is the new
        // `Com`'s, which releases it once.
        unsafe {
            let add_ref: unsafe extern "system" fn(*mut c_void) -> u32 = self.method(ADD_REF);
            add_ref(self.raw());
        }
        Com(self.0)
    }

    /// The method at `index` of the object's vtable, as `F`.
    ///
    /// # Safety
    ///
    /// `F` must be the method's signature, with the object as its first argument.
    pub(crate) unsafe fn method<F: Copy>(&self, index: usize) -> F {
        // SAFETY: a COM object's first field is its vtable, an array of function pointers, of
        // which the caller names one of the object's interface by its index and signature.
        unsafe {
            let vtable = *self.0.as_ptr().cast::<*const *const c_void>();
            std::mem::transmute_copy::<*const c_void, F>(&*vtable.add(index))
        }
    }

    /// The object's interface of `iid` (`QueryInterface`, every COM object's method 0), named
    /// `what` where it has none.
    pub(crate) fn query(&self, iid: &Guid, what: &str) -> Result<Com, String> {
        let mut out = null_mut();
        // SAFETY: `QueryInterface` is every COM object's method 0, given an IID and where to
        // write the interface.
        let result = unsafe {
            let query: unsafe extern "system" fn(
                *mut c_void,
                *const Guid,
                *mut *mut c_void,
            ) -> Hresult = self.method(QUERY_INTERFACE);
            query(self.raw(), iid, &mut out)
        };
        Com::made(what, result, out)
    }
}

impl Drop for Com {
    fn drop(&mut self) {
        // SAFETY: `Release` is every COM object's method 2, and this reference is ours.
        unsafe {
            let release: unsafe extern "system" fn(*mut c_void) -> u32 = self.method(RELEASE);
            release(self.raw());
        }
    }
}

#[cfg(test)]
impl Com {
    /// The references the object has beside the one this holds: `AddRef`, then `Release`, which
    /// answers the object's count after it, ours among them.
    pub(crate) fn references_beside_ours(&self) -> u32 {
        // SAFETY: `AddRef` and `Release` are every COM object's methods 1 and 2: the reference
        // added is released at once, and the one this holds stays.
        let count = unsafe {
            let add_ref: unsafe extern "system" fn(*mut c_void) -> u32 = self.method(ADD_REF);
            let release: unsafe extern "system" fn(*mut c_void) -> u32 = self.method(RELEASE);
            add_ref(self.raw());
            release(self.raw())
        };
        count - 1
    }
}
