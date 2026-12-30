/*
 * RgfxFormatTable: see RgfxFormatTable.hpp. Our own Objective-C++.
 */
#import "RgfxFormatTable.hpp"

#include <cstring>

#if defined(__arm64__)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <dlfcn.h>
#include <vector>

#include "RgfxCallerImage.hpp"
#include "RgfxCaps.hpp"
#endif

bool rgfxIsFormatTable(const char *, const char *symbol)
{
	return symbol != nullptr && std::strstr(symbol, "MTLPixelFormatGetInfo") != nullptr;
}

#if defined(__arm64__)

static bool rgfxWritesSRGB(int64_t family) { return family == MTLGPUFamilyApple1 || family == MTLGPUFamilyApple2; }

// Where the table asks for Apple1 and Apple2 from as it looks the 8-bit sRGB formats up.
struct RgfxSRGBPlaces {
	std::vector<const void *> asked; // in order
	int inside = 0;                  // the frames between the device's and the reader's of the table
	bool contain(const void *place) const { return std::binary_search(asked.begin(), asked.end(), place); }
};

// A device that the table is asked about once, to learn those places: of Apple1 and Apple2, and else
// `_device`. `_reader` is the frame of the function that asks the table.
@interface RgfxFormatTableAsks : NSObject {
@public
	__unsafe_unretained id _device;
	const RgfxCaps *_caps;
	const void *_reader;
	RgfxSRGBPlaces _places;
}
@end

@implementation RgfxFormatTableAsks
- (BOOL)supportsFamily:(MTLGPUFamily)family
{
	if (!rgfxWritesSRGB(family))
		return _caps->supportsFamily(static_cast<int64_t>(family));
	const void *frame = __builtin_frame_address(0);
	_places.asked.push_back(rgfxFrameCaller(frame));
	int inside = 0;
	while ((frame = rgfxFrameOutside(frame)) != nullptr && frame != _reader)
		inside++;
	_places.inside = inside;
	return YES;
}
- (id)forwardingTargetForSelector:(SEL)selector
{
	return _device;
}
@end

// None where Metal has no such table.
static __attribute__((noinline)) RgfxSRGBPlaces rgfxSRGBPlaces(id device, const RgfxCaps &caps)
{
	struct Entry {
		uint64_t word[32]; // Metal's is shorter
	};
	using Table = Entry (*)(id, NSUInteger);
	const auto table = reinterpret_cast<Table>(dlsym(RTLD_DEFAULT, "MTLPixelFormatGetInfoForDevice"));
	if (table == nullptr)
		return {};
	RgfxFormatTableAsks *asks = [RgfxFormatTableAsks new];
	asks->_device = device;
	asks->_caps = &caps;
	asks->_reader = __builtin_frame_address(0);
	for (const MTLPixelFormat format : {MTLPixelFormatR8Unorm_sRGB, MTLPixelFormatRG8Unorm_sRGB,
	                                    MTLPixelFormatRGBA8Unorm_sRGB, MTLPixelFormatBGRA8Unorm_sRGB})
		(void)table(asks, format);
	RgfxSRGBPlaces places = asks->_places;
	std::sort(places.asked.begin(), places.asked.end());
	places.asked.erase(std::unique(places.asked.begin(), places.asked.end()), places.asked.end());
	return places;
}

bool rgfxTableWritesSRGB(id device, const RgfxCaps &caps, int64_t family, const void *frame,
                         bool (*reads)(const void *returnAddress))
{
	if (!rgfxWritesSRGB(family) || !caps.valid() || !caps.flag(kRgfxFlagStoresSRGB))
		return false;
	static const RgfxSRGBPlaces &places = // never destroyed
	    *new RgfxSRGBPlaces(rgfxSRGBPlaces(device, caps));
	if (!places.contain(rgfxFrameCaller(frame)))
		return false;
	for (int i = 0; i < places.inside && frame != nullptr; i++)
		frame = rgfxFrameOutside(frame);
	return frame != nullptr && reads(rgfxFrameCaller(frame));
}

#endif
