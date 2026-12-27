//! The library's helper program, `reims-vgpu-compile` (`src/bin/reims-vgpu-compile.rs`), which the
//! library in the VM's process starts beside its own executable.

use std::ffi::OsStr;
use std::process::ExitCode;

use reims_vgpu_vulkan::os::HelperProcess;

/// The program's main: the compile its argument asks for
/// (`reims_vgpu_vulkan::rt_platform::stage::helper_main`), or on Windows a trial of the driver's
/// H.264 encoder (`graphics::media_foundation`) or HEVC encoder (`graphics::vaapi`'s `tried_hevc`).
pub fn helper_main() -> ExitCode {
    reims_vgpu_vulkan::rt_platform::stage::helper_main(work_of)
}

#[cfg(windows)]
fn work_of(arg: &OsStr, here: HelperProcess) -> Option<Result<(), String>> {
    crate::graphics::try_h264_encode(arg, &here)
        .or_else(|| crate::graphics::try_hevc_encode(arg, &here))
}

#[cfg(not(windows))]
fn work_of(_arg: &OsStr, _here: HelperProcess) -> Option<Result<(), String>> {
    None
}
