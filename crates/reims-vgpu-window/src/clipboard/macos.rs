//! AppKit's general pasteboard. Prepare every representation in one private item
//! before claiming ownership. A read takes the formats of one copy together.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_app_kit::{
    NSBitmapImageFileType, NSBitmapImageRep, NSPasteboard, NSPasteboardItem, NSPasteboardWriting,
};
use objc2_foundation::{NSArray, NSData, NSDictionary, NSString, ns_string};

use super::{FORMATS, Format, Item, LIMIT};

pub(super) fn generation() -> u64 {
    NSPasteboard::generalPasteboard().changeCount() as u64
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
    types.containsObject(ns_string!("org.nspasteboard.ConcealedType"))
        || types.containsObject(ns_string!("org.nspasteboard.TransientType"))
}

/// Some applications put only TIFF on the pasteboard. Let AppKit encode it as PNG.
fn png(item: &NSPasteboardItem) -> Option<Retained<NSData>> {
    let tiff = item.dataForType(ns_string!("public.tiff"))?;
    let image = NSBitmapImageRep::imageRepWithData(&tiff)?;
    // SAFETY: There are no properties, so no keys or values of an unexpected type.
    unsafe {
        image.representationUsingType_properties(NSBitmapImageFileType::PNG, &NSDictionary::new())
    }
}

pub(super) fn read() -> Option<Item> {
    let board = NSPasteboard::generalPasteboard();
    let items = board.pasteboardItems()?;
    if items.is_empty() {
        return Some(Item::default());
    }
    if items.iter().any(|item| private(&item.types())) {
        return None;
    }
    let first = items.firstObject()?;
    from_native(&first)
}

fn from_native(source: &NSPasteboardItem) -> Option<Item> {
    let types = source.types();
    let mut item = Item::default();
    for format in FORMATS {
        let data = if types.containsObject(native(format)) {
            source.dataForType(native(format))?
        } else if format == Format::Text && types.containsObject(native(Format::Url)) {
            source.dataForType(native(Format::Url))?
        } else if format == Format::Png && types.containsObject(ns_string!("public.tiff")) {
            let Some(data) = png(source) else {
                continue;
            };
            data
        } else {
            continue;
        };
        if data.length() > LIMIT - item.size {
            log::debug!("clipboard representation exceeds the aggregate limit");
            continue;
        }
        item.add(format, data.to_vec());
    }
    (!item.parts().is_empty()).then_some(item)
}

fn prepare(item: &Item) -> Option<Retained<NSPasteboardItem>> {
    let output = NSPasteboardItem::new();
    for (format, bytes) in item.parts() {
        if !output.setData_forType(&NSData::with_bytes(bytes), native(*format)) {
            return None;
        }
    }
    Some(output)
}

pub(super) fn write(expected: u64, item: Item, allowed: impl FnOnce() -> bool) -> Option<u64> {
    let board = NSPasteboard::generalPasteboard();
    if item.parts().is_empty() {
        if board.changeCount() as u64 != expected || !allowed() {
            return None;
        }
        return Some(board.clearContents() as u64);
    }
    let output = prepare(&item)?;
    let writer: &ProtocolObject<dyn NSPasteboardWriting> = ProtocolObject::from_ref(&*output);
    let objects = NSArray::from_slice(&[writer]);
    if board.changeCount() as u64 != expected || !allowed() {
        return None;
    }
    board.clearContents();
    board
        .writeObjects(&objects)
        .then(|| board.changeCount() as u64)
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
        assert!(from_native(&output).unwrap().parts() == item.parts());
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
