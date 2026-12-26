//! Shortcuts, `.lnk` files, by the shell's own maker of them, `IShellLinkW`. Windows Script Host's,
//! `WScript.Shell`, which PowerShell reaches, refuses a program whose path has a letter outside the
//! PC's code page ("Value does not fall within the expected range"): on a PC of code page 1252, one
//! in the folder of a person with a Japanese or a Russian name (measured on Windows 11, 2026-12-26).

use std::ffi::{OsString, c_void};
use std::io;
use std::os::windows::ffi::OsStringExt;
use std::path::{Path, PathBuf};
use std::ptr::{NonNull, null, null_mut};
use windows_sys::Win32::Foundation::RPC_E_CHANGED_MODE;
use windows_sys::Win32::System::Com::{
    CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED, COINIT_DISABLE_OLE1DDE, CoCreateInstance,
    CoInitializeEx, CoUninitialize, STGM_READ,
};
use windows_sys::Win32::UI::Shell::{SLGP_RAWPATH, ShellLink};
use windows_sys::core::{GUID, HRESULT};

use super::wide_os as wide;

/// `IID_IShellLinkW` (shobjidl_core.h).
const SHELL_LINK: GUID = GUID::from_u128(0x000214f9_0000_0000_c000_000000000046);
/// `IID_IPersistFile` (objidl.h).
const PERSIST_FILE: GUID = GUID::from_u128(0x0000010b_0000_0000_c000_000000000046);

/// What a method not called here holds in a table: its place alone.
type Unused = *const c_void;

type SetText = unsafe extern "system" fn(*mut c_void, *const u16) -> HRESULT;

/// `IUnknown`'s methods, which begin each table.
#[repr(C)]
struct Unknown {
    query_interface:
        unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: Unused,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

/// `IShellLinkW`'s methods, in the order shobjidl_core.h declares them.
#[repr(C)]
struct LinkMethods {
    unknown: Unknown,
    get_path: unsafe extern "system" fn(*mut c_void, *mut u16, i32, *mut c_void, u32) -> HRESULT,
    get_id_list: Unused,
    set_id_list: Unused,
    get_description: Unused,
    set_description: SetText,
    get_working_directory: Unused,
    set_working_directory: Unused,
    get_arguments: Unused,
    set_arguments: SetText,
    get_hotkey: Unused,
    set_hotkey: Unused,
    get_show_cmd: Unused,
    set_show_cmd: Unused,
    get_icon_location: Unused,
    set_icon_location: Unused,
    set_relative_path: Unused,
    resolve: Unused,
    set_path: SetText,
}

/// `IPersistFile`'s methods, in the order objidl.h declares them.
#[repr(C)]
struct FileMethods {
    unknown: Unknown,
    get_class_id: Unused,
    is_dirty: Unused,
    load: unsafe extern "system" fn(*mut c_void, *const u16, u32) -> HRESULT,
    save: unsafe extern "system" fn(*mut c_void, *const u16, i32) -> HRESULT,
}

/// COM on this thread, for as long as this lives.
struct Com {
    /// Whether its start is matched by an end: not where the thread had COM already, for several
    /// threads (`RPC_E_CHANGED_MODE`).
    ends: bool,
}

impl Com {
    fn start() -> io::Result<Com> {
        let how = (COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE) as u32;
        // SAFETY: COM's start on this thread, matched by `drop` where it is this call's.
        let started = unsafe { CoInitializeEx(null(), how) };
        let ends = started != RPC_E_CHANGED_MODE;
        if ends {
            done(started)?;
        }
        Ok(Com { ends })
    }
}

impl Drop for Com {
    fn drop(&mut self) {
        if self.ends {
            // SAFETY: matches this value's own start, on its thread, as it is not Send.
            unsafe { CoUninitialize() };
        }
    }
}

/// An interface of a COM object whose table of methods is `M`: this holds one reference to it.
struct Object<M>(NonNull<*const M>);

impl<M> Object<M> {
    /// The reference in `raw`, which a call that answered `result` gave.
    ///
    /// # Safety
    ///
    /// Where the call succeeded, `raw` is null or a reference of the caller's to an interface with
    /// the methods `M`, which begin with [`Unknown`]'s.
    unsafe fn given(result: HRESULT, raw: *mut c_void) -> io::Result<Object<M>> {
        done(result)?;
        (NonNull::new(raw.cast()).map(Object))
            .ok_or_else(|| io::Error::other("Windows gave nothing"))
    }

    fn this(&self) -> *mut c_void {
        self.0.as_ptr().cast()
    }

    fn methods(&self) -> &M {
        // SAFETY: a live interface begins with the address of its table, which outlives it.
        unsafe { &**self.0.as_ptr() }
    }
}

impl<M> Drop for Object<M> {
    fn drop(&mut self) {
        let unknown = std::ptr::from_ref(self.methods()).cast::<Unknown>();
        // SAFETY: each table begins with `Unknown`'s methods, and the reference is this value's.
        unsafe { ((*unknown).release)(self.this()) };
    }
}

/// A shortcut as the shell holds it.
struct Link {
    link: Object<LinkMethods>,
    file: Object<FileMethods>,
    /// Ended last, once both interfaces are let go of.
    _com: Com,
}

impl Link {
    /// An empty one.
    fn new() -> io::Result<Link> {
        let com = Com::start()?;
        let mut raw = null_mut();
        // SAFETY: COM is started on this thread; the IDs are the class's and `LinkMethods`', and
        // the pointer is a live out-parameter.
        let link: Object<LinkMethods> = unsafe {
            let how = CLSCTX_INPROC_SERVER;
            let made = CoCreateInstance(&ShellLink, null_mut(), how, &SHELL_LINK, &mut raw);
            Object::given(made, raw)?
        };
        let mut raw = null_mut();
        // SAFETY: the interface just made, asked for the one whose methods are `FileMethods`.
        let file = unsafe {
            let query = link.methods().unknown.query_interface;
            Object::given(query(link.this(), &PERSIST_FILE, &mut raw), raw)?
        };
        Ok(Link {
            link,
            file,
            _com: com,
        })
    }

    /// Takes what the shortcut `file` holds.
    fn load(&self, file: &Path) -> io::Result<()> {
        // SAFETY: a live interface, and a path that ends in NUL and outlives the call.
        done(unsafe {
            (self.file.methods().load)(self.file.this(), wide(file.as_ref()).as_ptr(), STGM_READ)
        })
    }

    /// The program it runs, as its file names it; empty where it runs none.
    fn target(&self) -> io::Result<PathBuf> {
        let mut path = [0_u16; 1024];
        let len = path.len() as i32;
        let get = self.link.methods().get_path;
        // SAFETY: a live interface, and a buffer of the length given; the call takes no file's data.
        done(unsafe {
            get(
                self.link.this(),
                path.as_mut_ptr(),
                len,
                null_mut(),
                SLGP_RAWPATH as u32,
            )
        })?;
        let end = path.iter().position(|c| *c == 0).unwrap_or(path.len());
        Ok(OsString::from_wide(&path[..end]).into())
    }

    /// Calls `set`, one of the link's own methods that take a text, with `text`.
    fn set(&self, set: SetText, text: &[u16]) -> io::Result<()> {
        debug_assert_eq!(text.last(), Some(&0));
        // SAFETY: a live interface, and a text that ends in NUL and outlives the call.
        done(unsafe { set(self.link.this(), text.as_ptr()) })
    }
}

/// The program that the shortcut `file` runs; empty where it runs none.
pub fn shortcut_target(file: &Path) -> io::Result<PathBuf> {
    let link = Link::new()?;
    link.load(file)?;
    link.target()
}

/// Writes the shortcut `file`, which runs `program` with `args` and says `about`. What else a
/// shortcut there holds, such as a key the person gave it, stays.
pub fn write_shortcut(file: &Path, program: &Path, args: &str, about: &str) -> io::Result<()> {
    let link = Link::new()?;
    // A file there that is no shortcut is written over.
    let _ = link.load(file);
    let methods = link.link.methods();
    link.set(methods.set_path, &wide(program.as_ref()))?;
    link.set(methods.set_arguments, &wide(args.as_ref()))?;
    link.set(methods.set_description, &wide(about.as_ref()))?;
    // SAFETY: a live interface, and a path that ends in NUL and outlives the call; the shortcut
    // then takes that file as its own, or not, which nothing reads.
    done(unsafe { (link.file.methods().save)(link.file.this(), wide(file.as_ref()).as_ptr(), 1) })
}

/// The error in `result`, where it is one: Windows' own words where it holds one of Windows' codes.
fn done(result: HRESULT) -> io::Result<()> {
    match result {
        0.. => Ok(()),
        // HRESULT_FROM_WIN32.
        _ if result as u32 >> 16 == 0x8007 => Err(io::Error::from_raw_os_error(result & 0xffff)),
        _ => Err(io::Error::other(format!("Windows' error 0x{result:08X}"))),
    }
}
