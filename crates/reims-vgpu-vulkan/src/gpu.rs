//! What the rt platform takes of Metal's documented facts and of the M3 Max's answers: the stand-ins
//! ([`caps`]) and the identity answers' relations ([`identity`]), the descriptors' resource options
//! and the facts a texture over a surface's plane takes ([`device`]), the formats Metal makes no
//! view in ([`no_texture`]), the copy of the guest's bytes a write takes ([`resource`]), the
//! library's own shaders ([`shaders`]) and the trace's clock ([`timing`]); and Metal's raw pixel
//! formats and swizzles as metal2vulkan's types.

pub mod caps;
pub mod device;
pub mod identity;
pub mod no_texture;
pub mod resource;
pub mod shaders;
pub mod timing;

use crate::core::platform::types::Swizzle;
use metal2vulkan::metal::{PixelFormat, TextureSwizzle, TextureSwizzleChannels};

/// metal2vulkan's format of a raw `MTLPixelFormat`: `None` for a value it has no enumerator of.
pub(crate) fn runtime_pixel_format(raw: u64) -> Option<PixelFormat> {
    u32::try_from(raw)
        .ok()
        .and_then(|raw| PixelFormat::try_from(raw).ok())
}

/// metal2vulkan's swizzle of core's: `None` where a channel is a value it has no enumerator of.
pub(crate) fn runtime_swizzle(s: Swizzle) -> Option<TextureSwizzleChannels> {
    let channel = |raw: u8| TextureSwizzle::try_from(u32::from(raw)).ok();
    Some(TextureSwizzleChannels {
        red: channel(s.red)?,
        green: channel(s.green)?,
        blue: channel(s.blue)?,
        alpha: channel(s.alpha)?,
    })
}

#[cfg(test)]
mod tests {
    use super::runtime_pixel_format;
    use metal2vulkan::metal::TextureSwizzleChannels;
    use metal2vulkan::metal::resource_word::TextureWord;

    /// The guest's bundle writes a format's word itself, above the index in the resource ID a
    /// texture's argument-buffer element takes (`guest/bundle/src/RgfxTexture.mm`,
    /// `gpuResourceID`), for the two 10-bit plane formats, 576 and 578. The words are the ones its
    /// own tests hold (`test_padded_plane_arguments`): where the runtime's change, a shader reads
    /// the planes' codes wrong until the bundle's change with them.
    #[test]
    fn the_guest_s_words_of_the_ten_bit_planes_are_the_runtime_s() {
        for (raw, word) in [(576, 0x0240_1e04), (578, 0x0242_1e24)] {
            let format = runtime_pixel_format(raw).expect("a format of the runtime's");
            let of = TextureWord::of(format, TextureSwizzleChannels::DEFAULT);
            assert_eq!(of, Some(TextureWord(word)), "{raw}");
        }
    }
}
