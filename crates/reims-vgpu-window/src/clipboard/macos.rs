//! AppKit's general pasteboard. Prepare every representation in one private item
//! before claiming ownership. A read takes the formats of one copy together.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_app_kit::{
    NSBitmapImageFileType, NSBitmapImageRep, NSPasteboard, NSPasteboardItem, NSPasteboardWriting,
};
use objc2_foundation::{NSArray, NSData, NSDictionary, NSString, ns_string};

use super::{FORMATS, Format, Item, LIMIT, ReadResult};
use reims_vgpu_vulkan::os::msg;

pub(super) fn generation() -> u64 {
    let Ok(board) = msg::catch("generalPasteboard", NSPasteboard::generalPasteboard) else {
        return 0;
    };
    msg::catch("changeCount", || board.changeCount() as u64).unwrap_or_default()
}

fn native(format: Format) -> &'static NSString {
    match format {
        Format::Text => ns_string!("public.utf8-plain-text"),
        Format::Url => ns_string!("public.url"),
        Format::Html => ns_string!("public.html"),
        Format::Rtf => ns_string!("public.rtf"),
        Format::Png => ns_string!("public.png"),
    }
}

fn private(types: &NSArray<NSString>) -> bool {
    msg::catch("containsObject:", || {
        types.containsObject(ns_string!("org.nspasteboard.ConcealedType"))
    })
    .unwrap_or(true)
        || msg::catch("containsObject:", || {
            types.containsObject(ns_string!("org.nspasteboard.TransientType"))
        })
        .unwrap_or(true)
}

// Bound the first TIFF image before AppKit allocates pixels. Width and height
// are single SHORT or LONG fields in the first image file directory.
fn dimensions(bytes: &[u8]) -> Option<(usize, usize)> {
    let little = match bytes.get(..4)? {
        b"II*\0" => true,
        b"MM\0*" => false,
        _ => return None,
    };
    let short = |b: &[u8]| {
        if little {
            u16::from_le_bytes([b[0], b[1]])
        } else {
            u16::from_be_bytes([b[0], b[1]])
        }
    };
    let long = |b: &[u8]| {
        let word = [b[0], b[1], b[2], b[3]];
        if little {
            u32::from_le_bytes(word)
        } else {
            u32::from_be_bytes(word)
        }
    };
    let dir = bytes.get(long(bytes.get(4..8)?) as usize..)?;
    let count = usize::from(short(dir.get(..2)?));
    let mut size = [0usize; 2];
    for field in dir.get(2..2 + count * 12)?.as_chunks::<12>().0 {
        let tag = short(field);
        if !(256..=257).contains(&tag) {
            continue;
        }
        let at = usize::from(tag - 256);
        if long(&field[4..]) != 1 || size[at] != 0 {
            return None;
        }
        size[at] = match short(&field[2..]) {
            3 => usize::from(short(&field[8..])),
            4 => long(&field[8..]) as usize,
            _ => return None,
        };
    }
    let [w, h] = size;
    (w > 0 && h > 0 && w.checked_mul(h)? <= LIMIT / 4).then_some((w, h))
}

fn png(bytes: &[u8]) -> Option<Retained<NSData>> {
    dimensions(bytes)?;
    let tiff = msg::catch("dataWithBytes:length:", || NSData::with_bytes(bytes)).ok()?;
    let image = msg::catch("imageRepWithData:", || {
        NSBitmapImageRep::imageRepWithData(&tiff)
    })
    .ok()??;
    let options = msg::catch("new", NSDictionary::new).ok()?;
    // SAFETY: There are no properties, so no keys or values of an unexpected type.
    msg::catch("representationUsingType:properties:", || unsafe {
        image.representationUsingType_properties(NSBitmapImageFileType::PNG, &options)
    })
    .ok()?
}

pub(super) fn read(expected: u64, done: impl FnOnce(ReadResult) + Send + 'static) {
    if generation() != expected {
        return done(Ok(None));
    }
    let Some((mut item, tiff)) = collect() else {
        return done(Ok(None));
    };
    if generation() != expected {
        return done(Ok(None));
    }
    if let Some(bytes) = tiff {
        super::background(move || {
            objc2::rc::autoreleasepool(|_| {
                if let Some(data) = png(&bytes)
                    && let Some(bytes) = copy(&data, LIMIT - item.size)
                {
                    item.add(Format::Png, bytes);
                }
            });
            super::access(move || {
                done(Ok(
                    (generation() == expected && !item.parts().is_empty()).then_some(item)
                ))
            });
        });
    } else {
        done(Ok(Some(item)));
    }
}

fn copy(data: &NSData, room: usize) -> Option<Vec<u8>> {
    if msg::catch("length", || data.length()).ok()? > room {
        return None;
    }
    msg::catch("bytes", || data.to_vec()).ok()
}

fn collect() -> Option<(Item, Option<Vec<u8>>)> {
    let board = msg::catch("generalPasteboard", NSPasteboard::generalPasteboard).ok()?;
    let items = msg::catch("pasteboardItems", || board.pasteboardItems()).ok()??;
    if msg::catch("count", || items.is_empty()).ok()? {
        return Some((Item::default(), None));
    }
    for i in 0..msg::catch("count", || items.len()).ok()? {
        let item = msg::catch("objectAtIndex:", || items.objectAtIndex(i)).ok()?;
        let types = msg::catch("types", || item.types()).ok()?;
        if private(&types) {
            return None;
        }
    }
    let first = msg::catch("firstObject", || items.firstObject()).ok()??;
    from_native(&first)
}

fn from_native(source: &NSPasteboardItem) -> Option<(Item, Option<Vec<u8>>)> {
    let read = |ty| {
        msg::catch("dataForType:", || source.dataForType(ty))
            .ok()
            .flatten()
    };
    let mut item = Item::default();
    let mut tiff = None;
    for format in FORMATS {
        let mut data = read(native(format));
        if data.is_none() && format == Format::Text {
            data = read(native(Format::Url));
        }
        if let Some(data) = data {
            if let Some(bytes) = copy(&data, LIMIT - item.size) {
                item.add(format, bytes);
            }
        } else if format == Format::Png && item.size < LIMIT {
            tiff = read(ns_string!("public.tiff")).and_then(|d| copy(&d, LIMIT));
        }
    }
    (!item.parts().is_empty() || tiff.is_some()).then_some((item, tiff))
}

fn prepare(item: &Item) -> Option<Retained<NSPasteboardItem>> {
    let output = msg::catch("new", NSPasteboardItem::new).ok()?;
    for (format, bytes) in item.parts() {
        let data = msg::catch("dataWithBytes:length:", || NSData::with_bytes(bytes)).ok()?;
        if !msg::catch("setData:forType:", || {
            output.setData_forType(&data, native(*format))
        })
        .ok()?
        {
            return None;
        }
    }
    Some(output)
}

pub(super) fn write(expected: u64, item: &Item, allowed: impl FnOnce() -> bool) -> Option<u64> {
    let board = msg::catch("generalPasteboard", NSPasteboard::generalPasteboard).ok()?;
    let output = prepare(item)?;
    let writer: &ProtocolObject<dyn NSPasteboardWriting> = ProtocolObject::from_ref(&*output);
    let objects = msg::catch("arrayWithObjects:count:", || NSArray::from_slice(&[writer])).ok()?;
    if msg::catch("changeCount", || board.changeCount()).ok()? as u64 != expected || !allowed() {
        return None;
    }
    // clearContents establishes ownership. Sampling again after writeObjects
    // can attribute another application's copy to us. A failed write still
    // owns the clear and must not echo it back to the guest.
    let claimed = msg::catch("clearContents", || board.clearContents()).ok()? as u64;
    if !item.parts().is_empty() {
        let _ = msg::catch("writeObjects:", || board.writeObjects(&objects));
    }
    Some(claimed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_private_item_keeps_its_representations_together() {
        let mut item = Item::default();
        item.add(Format::Text, "📋\nHello".as_bytes().to_vec());
        item.add(Format::Html, b"<b>Hello</b>".to_vec());
        let output = prepare(&item).unwrap();
        assert!(!private(&output.types()));
        assert!(from_native(&output).unwrap().0.parts() == item.parts());
        for marker in [
            ns_string!("org.nspasteboard.ConcealedType"),
            ns_string!("org.nspasteboard.TransientType"),
        ] {
            let marked = prepare(&item).unwrap();
            assert!(marked.setData_forType(&NSData::with_bytes(&[]), marker));
            assert!(private(&marked.types()));
        }
    }
}
