//! Conversion between wire bytes and Win32 clipboard representations.

use std::io::Cursor;

use image::codecs::bmp::BmpDecoder;
use image::codecs::png::PngDecoder;
use image::{DynamicImage, ImageDecoder, ImageFormat};

use super::LIMIT;

/// A registered DWORD can occupy a larger GlobalAlloc block.
pub(super) fn allows_history(data: Option<&[u8]>) -> bool {
    data.is_some_and(|b| b.starts_with(&1u32.to_le_bytes()))
}

/// Keep the outer RTF group only. Escaped braces and counted binary data
/// (including NULs) do not affect its extent. GlobalSize may include slack.
pub(super) fn rtf(mut data: Vec<u8>) -> Option<Vec<u8>> {
    if !data.starts_with(b"{\\rtf") {
        return None;
    }
    let mut depth = 0usize;
    let mut i = 0;
    while let Some(&b) = data.get(i) {
        i += 1;
        match b {
            b'{' => depth += 1,
            b'}' => {
                depth = depth.checked_sub(1)?;
                if depth == 0 {
                    data.truncate(i);
                    return Some(data);
                }
            }
            b'\\'
                if data[i..].starts_with(b"bin")
                    && data.get(i + 3).is_some_and(u8::is_ascii_digit) =>
            {
                i += 3;
                let mut count = 0usize;
                while let Some(&n @ b'0'..=b'9') = data.get(i) {
                    count = count.checked_mul(10)?.checked_add(usize::from(n - b'0'))?;
                    i += 1;
                }
                i += usize::from(data.get(i) == Some(&b' '));
                i = i.checked_add(count)?;
            }
            b'\\' => i += 1,
            0 => return None,
            _ => {}
        }
    }
    None
}

pub(super) fn utf8(bytes: &[u8]) -> Option<Vec<u8>> {
    let units = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&unit| u16::from_le_bytes(unit))
        .take_while(|&u| u != 0)
        .collect::<Vec<_>>();
    Some(
        String::from_utf16(&units)
            .ok()?
            .replace("\r\n", "\n")
            .into_bytes(),
    )
}

pub(super) fn wide(bytes: &[u8]) -> Option<Vec<u8>> {
    let text = std::str::from_utf8(bytes).ok()?;
    if text.contains('\0') {
        return None;
    }
    Some(
        text.replace("\r\n", "\n")
            .replace('\n', "\r\n")
            .encode_utf16()
            .chain([0])
            .flat_map(u16::to_le_bytes)
            .collect(),
    )
}

/// CF_HTML offsets count bytes from the start of the header, including its CRLFs.
pub(super) fn fragment(bytes: &[u8]) -> Option<Vec<u8>> {
    let offset = |key: &[u8]| {
        bytes.split(|&b| b == b'\n').take(16).find_map(|line| {
            std::str::from_utf8(line.strip_prefix(key)?)
                .ok()?
                .trim()
                .parse::<usize>()
                .ok()
        })
    };
    let start = offset(b"StartFragment:")?;
    let end = offset(b"EndFragment:")?;
    Some(bytes.get(start..end)?.to_vec())
}

pub(super) fn html(bytes: &[u8]) -> Vec<u8> {
    let header = |a, b, c, d| {
        format!(
            "Version:1.0\r\nStartHTML:{a:010}\r\nEndHTML:{d:010}\r\nStartFragment:{b:010}\r\nEndFragment:{c:010}\r\n"
        )
    };
    let before = b"<html><body><!--StartFragment-->";
    let after = b"<!--EndFragment--></body></html>";
    let a = header(0usize, 0usize, 0usize, 0usize).len();
    let b = a + before.len();
    let c = b + bytes.len();
    let d = c + after.len();
    let mut output = header(a, b, c, d).into_bytes();
    output.extend_from_slice(before);
    output.extend_from_slice(bytes);
    output.extend_from_slice(after);
    output.push(0);
    output
}

/// The BMP file header is absent from a clipboard DIB. The image library handles
/// the bitmap's own header, masks, orientation and pixel layout in both directions.
pub(super) fn png(dib: &[u8]) -> Option<Vec<u8>> {
    // image 0.25.10's headerless decoder skips twelve bytes after a V4/V5
    // header with bitfields. Those masks are already in the header. Give the
    // decoder an explicit file offset so the first pixels survive.
    let word = |i| Some(u32::from_le_bytes(dib.get(i..i + 4)?.try_into().ok()?));
    let header = word(0)?;
    let mut framed;
    let decoder = if matches!(header, 108 | 124) && word(16)? == 3 {
        let offset = header.checked_add(word(32)?.checked_mul(4)?)?;
        if offset as usize > dib.len() {
            return None;
        }
        framed = Vec::with_capacity(dib.len() + 14);
        framed.extend_from_slice(b"BM");
        framed.extend_from_slice(&u32::try_from(dib.len() + 14).ok()?.to_le_bytes());
        framed.extend_from_slice(&[0; 4]);
        framed.extend_from_slice(&(offset + 14).to_le_bytes());
        framed.extend_from_slice(dib);
        BmpDecoder::new(Cursor::new(framed.as_slice())).ok()?
    } else {
        BmpDecoder::new_without_file_header(Cursor::new(dib)).ok()?
    };
    convert(decoder, ImageFormat::Png)
}

pub(super) fn dib(png: &[u8]) -> Option<Vec<u8>> {
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(LIMIT as u64);
    let decoder = PngDecoder::with_limits(Cursor::new(png), limits).ok()?;
    let mut bitmap = convert(decoder, ImageFormat::Bmp)?;
    bitmap.drain(..14);
    Some(bitmap)
}

fn convert(decoder: impl ImageDecoder, output: ImageFormat) -> Option<Vec<u8>> {
    if decoder.total_bytes() > LIMIT as u64 {
        return None;
    }
    let image = DynamicImage::from_decoder(decoder).ok()?;
    let mut bytes = Cursor::new(Vec::new());
    image.write_to(&mut bytes, output).ok()?;
    Some(bytes.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn history_dword_and_rtf_allocation_slack() {
        assert!(allows_history(Some(&[1, 0, 0, 0, 9])));
        for denied in [
            None,
            Some(&[1][..]),
            Some(&[0; 4][..]),
            Some(&[2, 0, 0, 0][..]),
        ] {
            assert!(!allows_history(denied));
        }
        let payload = b"{\\rtf1 {\\bin3 \0}{a}\\}}";
        assert_eq!(
            rtf([payload.as_slice(), b"\0garbage"].concat()).as_deref(),
            Some(payload.as_slice())
        );
        assert!(rtf(b"{\\rtf1 \\bin7 x}".to_vec()).is_none());
    }

    #[test]
    fn unicode_and_newlines() {
        let text = "á🍇\ntwo".as_bytes();
        let native = wide(text).unwrap();
        assert!(native.windows(4).any(|w| w == [13, 0, 10, 0]));
        assert_eq!(utf8(&native).unwrap(), text);
        assert!(wide(b"a\0b").is_none());
    }

    #[test]
    fn html_uses_byte_offsets_and_rejects_invalid_ranges() {
        let text = "<b>🍋</b>".as_bytes();
        assert_eq!(fragment(&html(text)).unwrap(), text);
        assert!(fragment(b"StartFragment:9\nEndFragment:8").is_none());
        assert!(fragment(b"StartFragment:3\nEndFragment:99").is_none());
    }

    #[test]
    fn dib_and_png_round_trip() {
        let mut encoded = Cursor::new(Vec::new());
        let original = image::RgbaImage::from_pixel(3, 2, image::Rgba([1, 2, 3, 255]));
        original.write_to(&mut encoded, ImageFormat::Png).unwrap();
        let bitmap = dib(encoded.get_ref()).unwrap();
        let round_trip = png(&bitmap).unwrap();
        assert_eq!(
            image::load_from_memory(&round_trip).unwrap().to_rgba8(),
            original
        );
        assert!(dib(b"bad png").is_none());
        assert!(png(b"bad dib").is_none());
    }
}
