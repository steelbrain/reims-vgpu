//! Which of the host's video arms the reims-graphics device's video runs on
//! ([`rt_graphics_video`]): the first that takes the platform device, in this order. Each that
//! declines says why in one line at info, and costs no more than asking: a GPU that is not
//! NVIDIA's loads no CUDA.
//!
//! 1. NVDEC, where the device is an NVIDIA GPU that CUDA opens (Linux and Windows:
//!    `super::nvidia`).
//! 2. Vulkan Video's H.264 encoder, where the device's driver lists
//!    `VK_KHR_video_queue` and `VK_KHR_video_encode_h264` (Linux and Windows:
//!    `super::vulkan_video`; the Windows host's arm, where VA-API encodes nothing).
//! 3. VA-API, on the device's render node, whatever its vendor (Linux: `super::vaapi`), or on
//!    Windows on its DXGI adapter, over Mesa's VA-on-D3D12 driver (`super::vaapi::open_on_rt`),
//!    by the LUID Vulkan answers for the device, each picture drawn into its cache's surface
//!    (`super::drawn`).
//! 4. On macOS, the host's own VideoToolbox (`super::videotoolbox`), for an arm64 guest's
//!    paravirtual decoders alone, each picture landing by the GPU's copy.
//!
//! On Linux, VA-API decodes and encodes: its encoders' inputs are written by the GPU, else
//! uploaded by the CPU (`super::vaapi::open_on_rt`). On Windows it decodes alone: rt imports no
//! shared Direct3D 12 texture, which an encoder's input would be written through. On both it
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
    {
        // The encode arm and the decode arm are asked apart, and both kept where both take the
        // device: the encode arm alone (Vulkan Video's encoder, on Windows) would otherwise hide
        // the arm that decodes, and the guest's video driver registers off the caps it is told
        // the host has — a host that decodes nothing registers no driver at all.
        let encode = super::vulkan_video::open_on_rt(device, Arc::clone(&runtime));
        let decode = super::vaapi::open_on_rt(device, Arc::clone(&runtime));
        match (decode, encode) {
            (Some(decode), Some(encode)) => {
                return Some(Arc::new(Both { decode, encode }));
            }
            (Some(decode), None) => return Some(decode),
            (None, Some(encode)) => return Some(encode),
            (None, None) => {}
        }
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
    }
}

/// Two arms of one device kept together: `decode` answers every decode, and `encode` every
/// encode.
///
/// The choice above returns the first arm that takes the device, which on Windows would be the
/// Vulkan Video encoder alone: it encodes and decodes nothing, so the guest was told the host
/// decodes nothing and registered no video driver at all — its hardware decoder lost with the
/// caps, and the encoder invisible. Keeping both answers each direction from the arm that has
/// it.
///
/// The guest's paravirtual arms (`guest_decoder`, `guest_encoders` and their alignments) are an
/// arm64 macOS guest's alone, which these hosts run none of: they are left at the trait's
/// defaults.
#[cfg(any(target_os = "linux", windows))]
struct Both {
    decode: Arc<dyn GraphicsVideo<reims_vgpu_vulkan::RtPlatform>>,
    encode: Arc<dyn GraphicsVideo<reims_vgpu_vulkan::RtPlatform>>,
}

#[cfg(any(target_os = "linux", windows))]
impl GraphicsVideo<reims_vgpu_vulkan::RtPlatform> for Both {
    fn caps(&self) -> Vec<reims_vgpu_graphics::wire::RgfxVideoCodecCaps> {
        let mut caps = self.decode.caps();
        for entry in self.encode.caps() {
            let taken = caps
                .iter()
                .any(|c| c.codec == entry.codec && c.direction == entry.direction);
            if !taken {
                caps.push(entry);
            }
        }
        caps
    }

    fn encode_caps(
        &self,
        codec: &reims_vgpu_graphics::wire::RgfxVideoCodecCaps,
    ) -> reims_vgpu_graphics::wire::RgfxVideoEncodeCaps {
        self.encode.encode_caps(codec)
    }

    fn decode_caps(
        &self,
        codec: &reims_vgpu_graphics::wire::RgfxVideoCodecCaps,
    ) -> reims_vgpu_graphics::wire::RgfxVideoDecodeCaps {
        self.decode.decode_caps(codec)
    }

    fn session(
        &self,
        codec: u32,
        direction: u32,
    ) -> Option<Arc<dyn super::decode::GraphicsVideoSession<reims_vgpu_vulkan::RtPlatform>>> {
        if direction == reims_vgpu_graphics::wire::RGFX_VIDEO_ENCODE {
            return self.encode.session(codec, direction);
        }
        self.decode.session(codec, direction)
    }

    fn imports_device_caches(&self) -> bool {
        self.decode.imports_device_caches()
    }

    fn writes_into_device_caches(&self) -> bool {
        self.decode.writes_into_device_caches()
    }

    #[cfg(windows)]
    fn plane_draws(&self) -> Option<Arc<reims_vgpu_video::vaapi::PlaneDraw>> {
        self.decode.plane_draws()
    }
}
