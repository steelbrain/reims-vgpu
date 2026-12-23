//! The driver's libraries, loaded at run time (`crate::dl`), so that a QEMU
//! built with this crate starts on a host with no NVIDIA driver and links
//! nothing of NVIDIA's; and what the three bindings share: their function
//! tables ([`functions!`]) and their all-zero structs ([`Zeroed`]).
//!
//! A library, once loaded, stays loaded for the life of the process: the
//! driver's libraries start threads and keep state that outlives any one
//! handle, and nothing here unloads them.
//!
//! No function of ours is handed to the driver: the crate uses neither
//! NVIDIA's parser nor NVENC's events, so nothing of the driver's calls
//! back into Rust, and no panic can unwind into its frames.

use std::ffi::CStr;

use crate::dl::Search;
pub(crate) use crate::dl::{Library, LoadError};

/// Loads the driver's library `name`: on Windows from the system directory
/// alone, where the NVIDIA driver installs `nvcuda.dll`, `nvcuvid.dll` and
/// `nvEncodeAPI64.dll`.
pub(crate) fn open(name: &'static CStr) -> Result<Library, LoadError> {
    let library = Library::open(name, Search::System);
    // The library may have registered exit-time destructors: the host's exit gate runs its
    // handler before them (`Runtime::arm_exit`).
    super::wait::arm_exit();
    library
}

/// Declares a table of a library's functions, each loaded by name with
/// [`Library::symbol`]. Each field is the function's `unsafe extern "C"`
/// pointer, whose signature is the C declaration's (checked against
/// NVIDIA's headers where they are on the host).
macro_rules! functions {
    (
        $(#[$meta:meta])*
        $vis:vis struct $name:ident {
            $(
                $(#[$field_meta:meta])*
                $field:ident: fn($($arg:ty),* $(,)?) -> $ret:ty = $symbol:literal;
            )*
        }
    ) => {
        $(#[$meta])*
        #[allow(non_snake_case, missing_docs)]
        $vis struct $name {
            $(
                $(#[$field_meta])*
                pub(crate) $field: unsafe extern "C" fn($($arg),*) -> $ret,
            )*
        }

        impl $name {
            /// Loads every function from `library`, failing on the first
            /// that is missing.
            pub(crate) fn load(library: &$crate::nvidia::dl::Library) -> Result<Self, $crate::nvidia::dl::LoadError> {
                Ok(Self {
                    $(
                        // SAFETY: the symbol is the C function of that name,
                        // whose signature the field declares; a function
                        // pointer and a data pointer have one size here.
                        $field: unsafe {
                            std::mem::transmute::<
                                *mut std::ffi::c_void,
                                unsafe extern "C" fn($($arg),*) -> $ret,
                            >(library.symbol($symbol)?.as_ptr())
                        },
                    )*
                })
            }
        }

        #[cfg(all(test, target_os = "linux"))]
        impl $name {
            /// Each function's C signature as declared here, for the
            /// check against the driver's headers.
            #[allow(
                dead_code,
                reason = "a table the headers do not declare has nothing to check it against"
            )]
            pub(crate) const SIGNATURES: &'static [$crate::nvidia::dl::Signature] = &[
                $(
                    $crate::nvidia::dl::Signature {
                        symbol: match $symbol.to_str() {
                            Ok(name) => name,
                            Err(_) => "?",
                        },
                        result: stringify!($ret),
                        arguments: &[$(stringify!($arg)),*],
                    },
                )*
            ];
        }
    };
}

pub(crate) use functions;

/// A C struct of the bindings that starts all-zero, as the headers' callers
/// fill them: `memset` to 0, then each input set.
///
/// # Safety
///
/// All-zero bytes are a valid value of the implementing type: it is
/// `repr(C)` and holds only integers, raw pointers, `Option`s of function
/// pointers (`None`), and arrays, structs and unions of those.
pub(crate) unsafe trait Zeroed: Copy {
    /// The all-zero value.
    fn zeroed() -> Self {
        // SAFETY: the trait's contract: all-zero bytes are a valid value.
        unsafe { std::mem::zeroed() }
    }
}

/// A function's signature as Rust declares it, in Rust's spelling: what
/// `crate::nvidia::layout`'s test turns into C and compares with the header's.
#[cfg(all(test, target_os = "linux"))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Signature {
    /// The function's name in the library, or its field's in a table.
    pub(crate) symbol: &'static str,
    /// The return type.
    pub(crate) result: &'static str,
    /// The argument types, in order.
    pub(crate) arguments: &'static [&'static str],
}
