//! Libraries loaded at run time, with `dlopen` and `dlsym`, and on Windows
//! with `LoadLibraryExW` and `GetProcAddress`: libva's and the NVIDIA
//! driver's. A library, once loaded, stays loaded for the life of the
//! process: the drivers start threads and keep state that outlives any one
//! handle.

#[cfg(unix)]
use std::ffi::c_int;
use std::ffi::{CStr, c_char, c_void};
use std::fmt;
use std::ptr::NonNull;

#[cfg(unix)]
#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *mut c_char;
}

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
}

/// `LOAD_LIBRARY_SEARCH_SYSTEM32`: look for the library in the system
/// directory alone, not in the program's directory, the working directory
/// or `PATH`. The Windows SDK's value (`libloaderapi.h`).
#[cfg(windows)]
const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x800;

/// `RTLD_NOW`: resolve every symbol at load, so that a broken library
/// fails here rather than at its first call. glibc's value.
#[cfg(unix)]
const RTLD_NOW: c_int = 2;
/// `RTLD_LOCAL`: keep the library's symbols out of the global scope. glibc's
/// value. libva-drm names libva as a dependency, and libva's driver names
/// what it needs, so neither looks for them globally.
#[cfg(unix)]
const RTLD_LOCAL: c_int = 0;

/// Where Windows looks for a library. The name of a driver's library is looked
/// for in the system directory alone, so that a DLL of that name beside the
/// program or in its working directory is never loaded in the driver's place;
/// libva is installed beside the program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Search {
    /// The system directory (`System32`) alone.
    System,
    /// The DLL search path: the program's directory first.
    Path,
}

/// Why a library or one of its functions could not be loaded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadError {
    /// The library's file name, as it was asked for.
    pub library: &'static str,
    /// The function, when the library loaded and the function did not.
    pub symbol: Option<&'static str>,
    /// The system's text: `dlerror`'s, or on Windows its last error's.
    pub reason: String,
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.symbol {
            Some(symbol) => write!(f, "{} has no {symbol}: {}", self.library, self.reason),
            None => write!(f, "cannot load {}: {}", self.library, self.reason),
        }
    }
}

impl std::error::Error for LoadError {}

/// The text of the last `dlopen` or `dlsym` failure on this thread.
#[cfg(unix)]
fn last_error() -> String {
    // SAFETY: dlerror takes no arguments; it returns NULL or a
    // NUL-terminated string that stays valid until the next dl call on
    // this thread, and it is copied before any.
    let text = unsafe { dlerror() };
    if text.is_null() {
        "no reason given".to_owned()
    } else {
        // SAFETY: non-null and NUL-terminated, as above.
        unsafe { CStr::from_ptr(text) }
            .to_string_lossy()
            .into_owned()
    }
}

/// The text of the last `LoadLibraryExW` or `GetProcAddress` failure on this thread.
#[cfg(windows)]
fn last_error() -> String {
    std::io::Error::last_os_error().to_string()
}

/// A loaded library.
pub(crate) struct Library {
    handle: NonNull<c_void>,
    name: &'static str,
}

// SAFETY: a module handle (`dlopen` or `LoadLibraryExW`) is a process-wide token; symbol lookup
// on it is thread-safe and the handle is never closed.
unsafe impl Send for Library {}
// SAFETY: as above: nothing about the handle is mutated after load.
unsafe impl Sync for Library {}

impl Library {
    /// The library `name` at the handle its load on this thread just gave, or, where that is
    /// null, why there is none, read before anything else can fail on the thread.
    fn opened(name: &'static str, handle: *mut c_void) -> Result<Self, LoadError> {
        match NonNull::new(handle) {
            Some(handle) => Ok(Self { handle, name }),
            None => Err(LoadError {
                library: name,
                symbol: None,
                reason: last_error(),
            }),
        }
    }

    /// The address of the function `symbol`.
    pub(crate) fn symbol(&self, symbol: &'static CStr) -> Result<NonNull<c_void>, LoadError> {
        #[cfg(unix)]
        let look = dlsym;
        #[cfg(windows)]
        let look = GetProcAddress;
        // SAFETY: the handle is a live handle (never closed) and the name is NUL-terminated.
        let address = unsafe { look(self.handle.as_ptr(), symbol.as_ptr()) };
        NonNull::new(address).ok_or_else(|| LoadError {
            library: self.name,
            symbol: Some(symbol.to_str().unwrap_or("?")),
            reason: last_error(),
        })
    }
}

#[cfg(unix)]
impl Library {
    /// Loads the library `name` from the loader's search path, whatever the
    /// `search`, which is Windows' alone.
    pub(crate) fn open(name: &'static CStr, _search: Search) -> Result<Self, LoadError> {
        let library = name.to_str().unwrap_or("?");
        crate::library_pages::loading(|| {
            // SAFETY: `name` is NUL-terminated; dlopen runs the library's
            // initialisers, which for libva's and NVIDIA's libraries register
            // nothing in this process's globals.
            let handle = unsafe { dlopen(name.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            Self::opened(library, handle)
        })
    }
}

#[cfg(windows)]
impl Library {
    /// Loads the library `name`, looked for where `search` says.
    pub(crate) fn open(name: &'static CStr, search: Search) -> Result<Self, LoadError> {
        let library = name.to_str().unwrap_or("?");
        let wide: Vec<u16> = library.encode_utf16().chain([0]).collect();
        let flags = match search {
            Search::System => LOAD_LIBRARY_SEARCH_SYSTEM32,
            Search::Path => 0,
        };
        // SAFETY: `wide` is NUL-terminated UTF-16 and no file handle is
        // passed; libva's and NVIDIA's libraries stay loaded for the process
        // and register nothing in this process's Rust globals.
        let handle = unsafe { LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), flags) };
        Self::opened(library, handle)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missing_library_is_an_error_not_a_crash() {
        let error = Library::open(c"librvgv-no-such-library.so.1", Search::System).err();
        assert_eq!(
            error.as_ref().map(|e| (e.library, e.symbol)),
            Some(("librvgv-no-such-library.so.1", None))
        );
        assert!(error.is_some_and(|e| !e.reason.is_empty()));
    }

    #[test]
    fn a_missing_function_names_itself() {
        // The C library, or kernel32, is in every process here, and has no libva function.
        #[cfg(unix)]
        let (file, name) = (c"libc.so.6", "libc.so.6");
        #[cfg(windows)]
        let (file, name) = (c"kernel32.dll", "kernel32.dll");
        let library = Library::open(file, Search::System);
        let error = library.and_then(|l| l.symbol(c"vaInitialize")).err();
        assert_eq!(
            error.as_ref().map(|e| (e.library, e.symbol)),
            Some((name, Some("vaInitialize")))
        );
    }

    /// A file named as the library beside the program is not loaded: the
    /// search goes to the system directory alone, which has no such
    /// library, so the load ends as not found (`ERROR_MOD_NOT_FOUND`, 126)
    /// rather than reading the file (not a DLL: `ERROR_BAD_EXE_FORMAT`,
    /// 193).
    #[cfg(windows)]
    #[test]
    fn a_library_beside_the_program_is_not_loaded() -> std::io::Result<()> {
        let file = format!("rvgv-beside-{}.dll", std::process::id());
        let beside = std::env::current_exe()?.with_file_name(&file);
        std::fs::write(&beside, b"not a library")?;
        let name: &'static CStr = Box::leak(std::ffi::CString::new(file)?.into_boxed_c_str());
        let error = Library::open(name, Search::System).err();
        std::fs::remove_file(&beside)?;
        let reason = error.map(|e| e.reason).unwrap_or_default();
        assert!(reason.contains("(os error 126)"), "{reason}");
        Ok(())
    }
}
