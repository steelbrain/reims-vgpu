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
    use metal2vulkan::metal::format::{
        ExtendedRange, plane_formats, second_plane, texel_buffer_words,
    };
    use metal2vulkan::metal::resource_word::TextureWord;
    use metal2vulkan::metal::{PixelFormat, TextureSwizzle, TextureSwizzleChannels, TextureUsage};

    use crate::core::platform::values::{SurfaceFacts, SurfaceMatrix};
    use crate::rt_platform::buffer::ycbcr_conversion;

    /// The words the guest's bundle writes above the index in a texture's resource ID are the
    /// runtime's, which its shaders read a texture of an argument buffer by: for every pixel
    /// format, of a texture under three swizzles and of a texture buffer of each width and usage
    /// that changes its word, and for every two-plane YCbCr surface whose texels the platform
    /// converts. `guest/bundle/tests/texture_words.hpp` holds them, and the bundle's own tests
    /// (`test_texture_words`) hold its function (`guest/bundle/src/RgfxTextureWord.hpp`) to that
    /// file. Where the runtime's change, both change with them, or a guest's shader reads wrong
    /// colours. The bundle sends a word where shaders map the format's texels by it, which the file
    /// says for each format: those held as their planes, as UNORM codes of an extended range, as a
    /// 10-bit plane's integers and as 4:2:2 pairs; and of a texture buffer, where the format's
    /// texels may be held as words, or have no alpha, which a read past its end answers as 1.
    #[test]
    fn the_guest_s_texture_words_are_the_runtime_s() {
        use TextureSwizzle as S;
        let swizzles = [
            TextureSwizzleChannels::DEFAULT,
            TextureSwizzleChannels::new(S::Alpha, S::Blue, S::Green, S::Red),
            TextureSwizzleChannels::new(S::One, S::Zero, S::Red, S::Green),
        ];
        let (read, write) = (TextureUsage::SHADER_READ, TextureUsage::SHADER_WRITE);
        let buffers = [
            (1, read),
            (2, read),
            (3, read),
            (4, read),
            (1, write),
            (1, read | write),
            (1, TextureUsage::UNKNOWN),
        ];
        let listed = |words: Vec<Option<TextureWord>>| {
            let words = words.into_iter().map(|word| match word {
                Some(TextureWord(word)) => format!("{word:#010x}"),
                None => "0".to_owned(),
            });
            words.collect::<Vec<_>>().join(", ")
        };
        let mut formats = PixelFormat::ALL.to_vec();
        formats.sort_by_key(|format| format.as_raw());
        let mut rows = Vec::new();
        for &format in &formats {
            let raw = format.as_raw();
            let texture = listed(swizzles.map(|s| TextureWord::of(format, s)).to_vec());
            let buffer = buffers.map(|(w, usage)| TextureWord::of_texture_buffer(format, w, usage));
            let buffer = listed(buffer.to_vec());
            let mapped = plane_formats(format).is_some()
                || second_plane(format).is_some()
                || ExtendedRange::of_codes(format).is_some()
                || ExtendedRange::of(format).is_some_and(ExtendedRange::linear_padded_plane)
                || matches!(format, PixelFormat::GBGR422 | PixelFormat::BGRG422);
            let word = TextureWord::of(format, TextureSwizzleChannels::DEFAULT);
            let no_alpha =
                word.is_some_and(|TextureWord(w)| w & TextureWord::OUT_OF_BOUNDS_ALPHA_ONE != 0);
            let checked = no_alpha || texel_buffer_words(format).is_some();
            let head = format!("\t{{{raw}, {mapped}, {checked}, {{{texture}}},");
            if word.is_none() {
                rows.push(format!("{head} {{{buffer}}}}},"));
            } else {
                rows.push(head);
                rows.push(format!("\t {{{buffer}}}}},"));
            }
        }
        // By the guest's code of each (`RGFX_YCBCR_MATRIX_*`), 0 a surface of none.
        let matrices = [
            None,
            Some(SurfaceMatrix::Itu601),
            Some(SurfaceMatrix::Itu709),
            Some(SurfaceMatrix::Itu2020),
            Some(SurfaceMatrix::Smpte240M1995),
            Some(SurfaceMatrix::DciP3),
            Some(SurfaceMatrix::P3D65),
            Some(SurfaceMatrix::Other),
        ];
        let os_types = [
            "420v", "420f", "444v", "444f", "x420", "xf20", "422v", "422f", "x422", "xf22", "x444",
            "xf44",
        ];
        for &format in &formats {
            for os_type in os_types {
                for (code, ycbcr_matrix) in matrices.into_iter().enumerate() {
                    let characters = os_type.as_bytes().try_into().expect("four characters");
                    let facts = SurfaceFacts {
                        pixel_format: u32::from_be_bytes(characters),
                        plane_count: 2,
                        width: 4,
                        height: 2,
                        chroma_offset: 512,
                        chroma_bytes_per_row: 256,
                        ycbcr_matrix,
                    };
                    let Some((range, matrix)) = ycbcr_conversion(format, &facts) else {
                        continue;
                    };
                    // RGB10A8_2P_XR10 lies over two planes and is converted by neither.
                    let own = TextureSwizzleChannels::DEFAULT;
                    let word = TextureWord::of_ycbcr(format, own, range, matrix);
                    if let Some(TextureWord(word)) = word {
                        let raw = format.as_raw();
                        rows.push(format!("\t{{{raw}, '{os_type}', {code}, {word:#010x}}},"));
                    }
                }
            }
        }
        let file = include_str!("../../../guest/bundle/tests/texture_words.hpp");
        let held: Vec<_> = (file.lines())
            .filter(|line| line.starts_with("\t{") || line.starts_with("\t {"))
            .collect();
        assert!(held == rows, "the rows are not:\n{}", rows.join("\n"));
    }
}
