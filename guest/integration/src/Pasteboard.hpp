// All pasteboard access is on the agent's serial queue, including TIFF conversion.
#pragma once

#import <AppKit/AppKit.h>
#import <ImageIO/ImageIO.h>

#include "Clipboard.hpp"

namespace clipboard {

inline NSString *nativeType(uint32_t format)
{
	switch (format) {
	case RGFX_CLIPBOARD_TEXT: return NSPasteboardTypeString;
	case RGFX_CLIPBOARD_URL: return @"public.url";
	case RGFX_CLIPBOARD_HTML: return NSPasteboardTypeHTML;
	case RGFX_CLIPBOARD_RTF: return NSPasteboardTypeRTF;
	case RGFX_CLIPBOARD_PNG: return NSPasteboardTypePNG;
	default: return nil;
	}
}

inline bool valid(uint32_t format, NSData *data)
{
	return format > RGFX_CLIPBOARD_HTML ||
	       [[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding] != nil;
}

// Check dimensions without decoding the pixels of a compressed TIFF.
inline bool fitsImage(NSData *data)
{
	if (!data.length || data.length > RGFX_CLIPBOARD_MAX)
		return false;
	CGImageSourceRef source = CGImageSourceCreateWithData((__bridge CFDataRef)data, nullptr);
	if (!source)
		return false;
	NSDictionary *info = CFBridgingRelease(CGImageSourceCopyPropertiesAtIndex(source, 0, nullptr));
	CFRelease(source);
	uint64_t width = [info[(__bridge NSString *)kCGImagePropertyPixelWidth] unsignedLongLongValue];
	uint64_t height = [info[(__bridge NSString *)kCGImagePropertyPixelHeight] unsignedLongLongValue];
	return width && height && width <= RGFX_CLIPBOARD_MAX / 4 / height;
}

// Return false for unavailable, unsupported and private contents. Only an empty
// array from the pasteboard requests a clear. Keep one item's representations together.
inline bool collect(NSArray<NSPasteboardItem *> *items, Item &item)
{
	if (!items)
		return false;
	if (!items.count)
		return true;
	for (NSPasteboardItem *source in items) {
		if ([source.types containsObject:@"org.nspasteboard.ConcealedType"] ||
		    [source.types containsObject:@"org.nspasteboard.TransientType"])
			return false;
	}
	NSPasteboardItem *source = items.firstObject;
	for (uint32_t format = RGFX_CLIPBOARD_TEXT; format <= RGFX_CLIPBOARD_PNG; ++format) {
		@autoreleasepool {
			NSString *type = nativeType(format);
			NSData *data = [source dataForType:type];
			if (!data && format == RGFX_CLIPBOARD_TEXT)
				data = [source dataForType:nativeType(RGFX_CLIPBOARD_URL)];
			if (!data && format == RGFX_CLIPBOARD_PNG && item.room()) {
				NSData *tiff = [source dataForType:NSPasteboardTypeTIFF];
				if (fitsImage(tiff)) {
					NSBitmapImageRep *image = [NSBitmapImageRep imageRepWithData:tiff];
					data = [image representationUsingType:NSBitmapImageFileTypePNG properties:@{}];
				}
			}
			if (data.length > item.room()) {
				NSLog(@"Reims clipboard representation exceeds the aggregate limit");
				continue;
			}
			if (data && valid(format, data))
				item.add(format, data.bytes, data.length);
		}
	}
	return !item.empty();
}

inline NSPasteboardItem *prepare(const Bytes &bytes)
{
	NSPasteboardItem *item = [NSPasteboardItem new];
	bool ok = decode(bytes, [item](uint32_t format, const uint8_t *part, size_t size) {
		NSData *data = [NSData dataWithBytes:part length:size];
		return valid(format, data) && [item setData:data forType:nativeType(format)];
	});
	return ok ? item : nil;
}

template <class Live> bool publish(const Bytes &bytes, int64_t &generation, Live live)
{
	NSPasteboardItem *item = prepare(bytes);
	if (!item || !live())
		return false;
	NSPasteboard *board = NSPasteboard.generalPasteboard;
	[board clearContents];
	if (item.types.count && ![board writeObjects:@[item]])
		return false;
	generation = board.changeCount;
	return true;
}

} // namespace clipboard
