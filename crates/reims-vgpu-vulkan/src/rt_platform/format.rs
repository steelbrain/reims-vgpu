//! `MTLPixelFormatGetInfoForDevice()` on rt: rt's answer (`Device::pixel_format_info`), mapped
//! field for field.
//!
//! rt's description of a raw pixel format value is Metal's on an Apple M3 Max under macOS 27.0.1,
//! the same on every device and the old runtime's unchanged: a format described there may be one
//! the device makes no texture of, which rt refuses where the texture is made
//! (`Gap::TextureFormat`). It asks Vulkan nothing.

use metal2vulkan_runtime as rt;

use crate::core::platform::types::PixelFormatInfo;

/// `MTLPixelFormatGetInfoForDevice()` of `raw` on `device`: rt's description, field for field.
pub fn description(device: &rt::Device, raw: u64) -> PixelFormatInfo {
    let info = device.pixel_format_info(raw);
    let [block_bytes, block_width, block_height, block_depth] = info.words;
    PixelFormatInfo {
        name: Some(info.name.to_owned()),
        flags: info.flags,
        cast_class: info.cast_class,
        block_bytes,
        block_width,
        block_height,
        block_depth,
    }
}
