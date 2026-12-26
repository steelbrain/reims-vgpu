//! Which of the host's video arms the reims-graphics device's video runs on
//! ([`rt_graphics_video`]): the first that takes the platform device, in this order. Each that
//! declines says why in one line at info, and costs no more than asking: a GPU that is not
//! NVIDIA's loads no CUDA.
//!
//! 1. NVDEC, where the device is an NVIDIA GPU that CUDA opens (Linux and Windows:
//!    `super::nvidia`).
//! 2. VA-API, on the device's render node, whatever its vendor (Linux: `super::vaapi`), or on
//!    Windows on its DXGI adapter, over Mesa's VA-on-D3D12 driver (`super::vaapi::open_on_rt`),
//!    by the LUID Vulkan answers for the device, each picture drawn into its cache's surface
//!    (`super::drawn`).
//! 3. On macOS, the host's own VideoToolbox (`super::videotoolbox`), for an arm64 guest's
//!    paravirtual decoders alone, each picture landing by the GPU's copy.
//!
//! On Linux, VA-API decodes and encodes: its encoders' inputs are written by the GPU, else
//! uploaded by the CPU (`super::vaapi::open_on_rt`). On Windows it decodes alone: rt imports no
//! shared Direct3D 12 texture, which an encoder's input would be written through; the arm encodes
//! H.264 there on the driver's encoder through Media Foundation (`super::media_foundation`). On both it
//! decodes a reference picture into a surface of its own, not into its output's cache
//! (`super::vaapi`'s module doc). NVENC's input is released to CUDA after each frame's copy
//! (`super::nvidia::encode::fill`).

use std::sync::Arc;

use reims_vgpu_video::core::runtime::Runtime;

use super::decode::GraphicsVideo;

#[cfg(test)]
#[cfg(any(target_os = "linux", windows))]
pub(crate) mod tested_gpu;

/// The rt platform's device.
type RtDevice = reims_vgpu_vulkan::rt_platform::RtObj<reims_vgpu_vulkan::rt_platform::RtDevice>;

/// The hardware video of the rt platform's `device`, from the first arm that takes it (module
/// docs), the host APIs' threads and waits `runtime`'s; `None` where none does.
pub(crate) fn rt_graphics_video(
    device: &RtDevice,
    runtime: Arc<dyn Runtime>,
) -> Option<Arc<dyn GraphicsVideo<reims_vgpu_vulkan::RtPlatform>>> {
    // A Vulkan device's loss asks the Direct3D devices the video holds on its adapter why they
    // were removed, whichever arm takes the device, and says where it holds none.
    #[cfg(windows)]
    super::d3d_removed::set();
    #[cfg(any(target_os = "linux", windows))]
    if let Some(video) = super::nvidia::open::<reims_vgpu_vulkan::RtPlatform>(
        device,
        rt_nvidia_gpu(device),
        &runtime,
    ) {
        return Some(video);
    }
    #[cfg(any(target_os = "linux", windows))]
    if let Some(video) = super::vaapi::open_on_rt(device, Arc::clone(&runtime)) {
        return Some(video);
    }
    #[cfg(target_os = "macos")]
    if let Some(video) =
        super::videotoolbox::open::<reims_vgpu_vulkan::RtPlatform>(device, Arc::clone(&runtime))
    {
        return Some(video);
    }
    let _ = (device, runtime);
    None
}

/// What [`video_landing_check`] found.
#[cfg(any(target_os = "linux", windows))]
#[derive(Clone, Debug)]
pub struct VideoLanding {
    /// Whether no read was wrong.
    pub right: bool,
    /// The check's line.
    pub line: String,
}

/// What `device`, `platform`'s, reads of a decoded picture's bytes as NVIDIA's hardware writes them
/// into the memory it exports, checked now, with a line for a bug report: each way it read them, right
/// or with the first wrong word, what was expected and got there and how many were wrong, and where
/// pictures land for it (`super::nvidia`'s `landing_check`). `Err` says why the check did not run,
/// as on another vendor's GPU.
#[cfg(any(target_os = "linux", windows))]
pub fn video_landing_check(
    platform: &Arc<reims_vgpu_vulkan::RtPlatform>,
    device: &RtDevice,
) -> Result<VideoLanding, String> {
    let runtime = crate::video::runtime::PlatformRuntime::of(platform);
    let gpu = rt_nvidia_gpu(device);
    super::nvidia::check_landing::<reims_vgpu_vulkan::RtPlatform>(device, &gpu, &runtime).map(
        |check| VideoLanding {
            right: !check.reads.any_wrong(),
            line: check.to_string(),
        },
    )
}

/// What the NVIDIA arm reads of the rt platform's `device`'s GPU.
#[cfg(any(target_os = "linux", windows))]
pub(crate) fn rt_nvidia_gpu(device: &RtDevice) -> super::nvidia::NvidiaGpu {
    let facts = device.facts();
    let host_gpu = device.host_gpu();
    super::nvidia::NvidiaGpu {
        registry_id: facts.registry_id,
        vendor_id: facts.vendor_id,
        pci: host_gpu.pci,
        luid: host_gpu.luid,
        driver: facts.driver.clone(),
    }
}
