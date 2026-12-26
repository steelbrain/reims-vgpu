//! The library's helper program, `reims-vgpu-compile` (`src/bin/reims-vgpu-compile.rs`), which the
//! library in the VM's process starts beside its own executable.

use std::ffi::OsStr;
use std::process::ExitCode;

/// The program's main: the compile its argument asks for
/// (`reims_vgpu_vulkan::rt_platform::stage::helper_main`), or on Windows a trial of the driver's
/// HEVC encoder (`graphics::vaapi`'s `tried_hevc`).
pub fn helper_main() -> ExitCode {
    reims_vgpu_vulkan::rt_platform::stage::helper_main(work_of)
}

#[cfg(windows)]
fn work_of(arg: &OsStr) -> Option<Result<(), String>> {
    crate::graphics::try_hevc_encode(arg)
}

#[cfg(not(windows))]
fn work_of(_arg: &OsStr) -> Option<Result<(), String>> {
    None
}
