// No access to the user's general pasteboard.
#include "Pasteboard.hpp"

#include <cassert>

using namespace clipboard;

int main()
{
	@autoreleasepool {
		Item empty;
		assert(!collect(nil, empty));
		assert(collect(@[], empty) && empty.empty());
		assert(prepare(empty.encoded()).types.count == 0);
		NSPasteboardItem *other = [NSPasteboardItem new];
		assert([other setString:@"x" forType:@"org.reims.unsupported"]);
		assert(!collect(@[other], empty));

		NSPasteboardItem *source = [NSPasteboardItem new];
		NSString *url = @"https://example.org/";
		assert([source setString:url forType:@"public.url"]);
		Item link;
		assert(collect(@[source], link));
		NSPasteboardItem *copy = prepare(link.encoded());
		assert([[copy stringForType:NSPasteboardTypeString] isEqualToString:url]);
		assert([[copy stringForType:@"public.url"] isEqualToString:url]);
		NSString *text = @"📋\nété";
		assert([source setString:text forType:NSPasteboardTypeString]);
		assert([source setString:@"<p>Hello</p>" forType:NSPasteboardTypeHTML]);
		NSData *rtf = [@"{\\rtf1 Hello}" dataUsingEncoding:NSUTF8StringEncoding];
		assert([source setData:rtf forType:NSPasteboardTypeRTF]);
		NSBitmapImageRep *image = [[NSBitmapImageRep alloc]
		    initWithBitmapDataPlanes:nullptr pixelsWide:3 pixelsHigh:2 bitsPerSample:8
		    samplesPerPixel:4 hasAlpha:YES isPlanar:NO colorSpaceName:NSDeviceRGBColorSpace
		    bytesPerRow:0 bitsPerPixel:0];
		assert(image && image.bitmapData);
		memset(image.bitmapData, 0xff, image.bytesPerRow * image.pixelsHigh);
		assert([source setData:image.TIFFRepresentation forType:NSPasteboardTypeTIFF]);
		assert(fitsImage(image.TIFFRepresentation));
		assert(!fitsImage([NSData data]));
		Item rich;
		assert(collect(@[source], rich));
		copy = prepare(rich.encoded());
		assert(copy.types.count == 5);
		assert([[copy stringForType:NSPasteboardTypeString] isEqualToString:text]);
		assert([[copy stringForType:@"public.url"] isEqualToString:url]);
		assert([[copy stringForType:NSPasteboardTypeHTML] isEqualToString:@"<p>Hello</p>"]);
		assert([[copy dataForType:NSPasteboardTypeRTF] isEqualToData:rtf]);
		NSData *png = [copy dataForType:NSPasteboardTypePNG];
		assert(png.length > 8 && !memcmp(png.bytes, "\x89PNG\r\n\x1a\n", 8));
		NSBitmapImageRep *decoded = [NSBitmapImageRep imageRepWithData:png];
		assert(decoded.pixelsWide == 3 && decoded.pixelsHigh == 2);
		for (NSString *marker in @[@"org.nspasteboard.ConcealedType", @"org.nspasteboard.TransientType"]) {
			NSPasteboardItem *secret = [NSPasteboardItem new];
			assert([secret setData:[NSData data] forType:marker]);
			assert(!collect(@[source, secret], empty));
		}
		Item bad;
		assert(bad.add(RGFX_CLIPBOARD_TEXT, "\xff", 1));
		assert(!prepare(bad.encoded()));
	}
	return 0;
}
