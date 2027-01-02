/*
 * RgfxTexture: see RgfxTexture.h. Our own ObjC++; no Apple private SPI.
 */

#import "RgfxTexture.h"

#import <IOSurface/IOSurfaceRef.h>

#import "RgfxBuffer.h"
#import "RgfxCommandObjects.h"
#import "RgfxHeap.h"
#import "RgfxInterop.h"
#import "RgfxMetalError.h"
#import "RgfxMetalPrivate.h"
#import "RgfxUnsupported.h"
#import "RgfxUploads.h"

#include <cstring>
#include <memory>

#include "RgfxManagedLayout.hpp"
#include "RgfxMpsCaller.hpp"
#include "RgfxRegion.hpp"
#include "RgfxSerializer.hpp" // RgfxSerializer, RgfxTextureDescriptor (wire)
#include "../../kext/src/RgfxUserClientABI.hpp" // kRgfxKextFeatureSharedTextures
#include "RgfxLog.hpp"
#include "RgfxTextureUploads.hpp"
#include "RgfxTextureWord.hpp"

#import <objc/runtime.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>
#include <vector>

/// Maps an MTLTextureDescriptor into the wire's RgfxTextureDescriptor. Each Metal
/// enum is carried as its raw value (the wire's convention); the four swizzle
/// channels are packed one byte each, red lowest, as RgfxTextureDescriptor.swizzle
/// asks. `allowGPUOptimizedContents` and `compressionType` have no wire field yet
/// (a follow-up); every other descriptor field is carried.
RgfxTextureDescriptor rgfxTextureDescriptorFromMTL(MTLTextureDescriptor *d)
{
	RgfxTextureDescriptor out = {};
	out.pixel_format = static_cast<uint32_t>(d.pixelFormat);
	out.texture_type = static_cast<uint32_t>(d.textureType);
	out.width = static_cast<uint32_t>(d.width);
	out.height = static_cast<uint32_t>(d.height);
	out.depth = static_cast<uint32_t>(d.depth);
	out.mipmap_level_count = static_cast<uint32_t>(d.mipmapLevelCount);
	out.array_length = static_cast<uint32_t>(d.arrayLength);
	out.sample_count = static_cast<uint32_t>(d.sampleCount);
	out.usage = static_cast<uint32_t>(d.usage);
	out.options = static_cast<uint32_t>(d.resourceOptions);
	MTLTextureSwizzleChannels sw = d.swizzle;
	out.swizzle = static_cast<uint32_t>(sw.red) | (static_cast<uint32_t>(sw.green) << 8) |
	              (static_cast<uint32_t>(sw.blue) << 16) | (static_cast<uint32_t>(sw.alpha) << 24);
	return out;
}

namespace {

// A block of a pixel format: its bytes and its width and height in pixels (1 x 1 where the
// format is not block-compressed). 0 bytes for a format this does not size.
struct RgfxBlockShape {
	uint32_t bytes, width, height;
};

RgfxBlockShape rgfxBlockShapeOf(MTLPixelFormat f)
{
	switch (static_cast<uint64_t>(f)) {
	case MTLPixelFormatA8Unorm:
	case MTLPixelFormatR8Unorm:
	case MTLPixelFormatR8Unorm_sRGB:
	case MTLPixelFormatR8Snorm:
	case MTLPixelFormatR8Uint:
	case MTLPixelFormatR8Sint:
	case MTLPixelFormatStencil8:
		return {1, 1, 1};
	case MTLPixelFormatR16Unorm:
	case MTLPixelFormatR16Snorm:
	case MTLPixelFormatR16Uint:
	case MTLPixelFormatR16Sint:
	case MTLPixelFormatR16Float:
	case MTLPixelFormatRG8Unorm:
	case MTLPixelFormatRG8Unorm_sRGB:
	case MTLPixelFormatRG8Snorm:
	case MTLPixelFormatRG8Uint:
	case MTLPixelFormatRG8Sint:
	case MTLPixelFormatB5G6R5Unorm:
	case MTLPixelFormatA1BGR5Unorm:
	case MTLPixelFormatABGR4Unorm:
	case MTLPixelFormatBGR5A1Unorm:
	case MTLPixelFormatDepth16Unorm:
	case kRgfxR10UnormX6:
		return {2, 1, 1};
	case MTLPixelFormatGBGR422:
	case MTLPixelFormatBGRG422:
		return {4, 2, 1};
	case MTLPixelFormatR32Uint:
	case MTLPixelFormatR32Sint:
	case MTLPixelFormatR32Float:
	case MTLPixelFormatRG16Unorm:
	case MTLPixelFormatRG16Snorm:
	case MTLPixelFormatRG16Uint:
	case MTLPixelFormatRG16Sint:
	case MTLPixelFormatRG16Float:
	case MTLPixelFormatRGBA8Unorm:
	case MTLPixelFormatRGBA8Unorm_sRGB:
	case MTLPixelFormatRGBA8Snorm:
	case MTLPixelFormatRGBA8Uint:
	case MTLPixelFormatRGBA8Sint:
	case MTLPixelFormatBGRA8Unorm:
	case MTLPixelFormatBGRA8Unorm_sRGB:
	case MTLPixelFormatRGB10A2Unorm:
	case MTLPixelFormatRGB10A2Uint:
	case MTLPixelFormatRG11B10Float:
	case MTLPixelFormatRGB9E5Float:
	case MTLPixelFormatBGR10A2Unorm:
	case MTLPixelFormatBGR10_XR:
	case MTLPixelFormatBGR10_XR_sRGB:
	case MTLPixelFormatDepth32Float:
	case MTLPixelFormatDepth24Unorm_Stencil8:
	case MTLPixelFormatX24_Stencil8:
	case kRgfxRG10UnormX12:
		return {4, 1, 1};
	case MTLPixelFormatRG32Uint:
	case MTLPixelFormatRG32Sint:
	case MTLPixelFormatRG32Float:
	case MTLPixelFormatRGBA16Unorm:
	case MTLPixelFormatRGBA16Snorm:
	case MTLPixelFormatRGBA16Uint:
	case MTLPixelFormatRGBA16Sint:
	case MTLPixelFormatRGBA16Float:
	case MTLPixelFormatBGRA10_XR:
	case MTLPixelFormatBGRA10_XR_sRGB:
	case MTLPixelFormatDepth32Float_Stencil8:
	case MTLPixelFormatX32_Stencil8:
		return {8, 1, 1};
	case MTLPixelFormatRGBA32Uint:
	case MTLPixelFormatRGBA32Sint:
	case MTLPixelFormatRGBA32Float:
		return {16, 1, 1};
	case MTLPixelFormatBC1_RGBA:
	case MTLPixelFormatBC1_RGBA_sRGB:
	case MTLPixelFormatBC4_RUnorm:
	case MTLPixelFormatBC4_RSnorm:
	case MTLPixelFormatEAC_R11Unorm:
	case MTLPixelFormatEAC_R11Snorm:
	case MTLPixelFormatETC2_RGB8:
	case MTLPixelFormatETC2_RGB8_sRGB:
	case MTLPixelFormatETC2_RGB8A1:
	case MTLPixelFormatETC2_RGB8A1_sRGB:
	case MTLPixelFormatPVRTC_RGB_4BPP:
	case MTLPixelFormatPVRTC_RGB_4BPP_sRGB:
	case MTLPixelFormatPVRTC_RGBA_4BPP:
	case MTLPixelFormatPVRTC_RGBA_4BPP_sRGB:
		return {8, 4, 4};
	case MTLPixelFormatPVRTC_RGB_2BPP:
	case MTLPixelFormatPVRTC_RGB_2BPP_sRGB:
	case MTLPixelFormatPVRTC_RGBA_2BPP:
	case MTLPixelFormatPVRTC_RGBA_2BPP_sRGB:
		return {8, 8, 4};
	case MTLPixelFormatBC2_RGBA:
	case MTLPixelFormatBC2_RGBA_sRGB:
	case MTLPixelFormatBC3_RGBA:
	case MTLPixelFormatBC3_RGBA_sRGB:
	case MTLPixelFormatBC5_RGUnorm:
	case MTLPixelFormatBC5_RGSnorm:
	case MTLPixelFormatBC6H_RGBFloat:
	case MTLPixelFormatBC6H_RGBUfloat:
	case MTLPixelFormatBC7_RGBAUnorm:
	case MTLPixelFormatBC7_RGBAUnorm_sRGB:
	case MTLPixelFormatEAC_RG11Unorm:
	case MTLPixelFormatEAC_RG11Snorm:
	case MTLPixelFormatEAC_RGBA8:
	case MTLPixelFormatEAC_RGBA8_sRGB:
		return {16, 4, 4};
	case MTLPixelFormatASTC_4x4_sRGB:
	case MTLPixelFormatASTC_4x4_LDR:
	case MTLPixelFormatASTC_4x4_HDR:
		return {16, 4, 4};
	case MTLPixelFormatASTC_5x4_sRGB:
	case MTLPixelFormatASTC_5x4_LDR:
	case MTLPixelFormatASTC_5x4_HDR:
		return {16, 5, 4};
	case MTLPixelFormatASTC_5x5_sRGB:
	case MTLPixelFormatASTC_5x5_LDR:
	case MTLPixelFormatASTC_5x5_HDR:
		return {16, 5, 5};
	case MTLPixelFormatASTC_6x5_sRGB:
	case MTLPixelFormatASTC_6x5_LDR:
	case MTLPixelFormatASTC_6x5_HDR:
		return {16, 6, 5};
	case MTLPixelFormatASTC_6x6_sRGB:
	case MTLPixelFormatASTC_6x6_LDR:
	case MTLPixelFormatASTC_6x6_HDR:
		return {16, 6, 6};
	case MTLPixelFormatASTC_8x5_sRGB:
	case MTLPixelFormatASTC_8x5_LDR:
	case MTLPixelFormatASTC_8x5_HDR:
		return {16, 8, 5};
	case MTLPixelFormatASTC_8x6_sRGB:
	case MTLPixelFormatASTC_8x6_LDR:
	case MTLPixelFormatASTC_8x6_HDR:
		return {16, 8, 6};
	case MTLPixelFormatASTC_8x8_sRGB:
	case MTLPixelFormatASTC_8x8_LDR:
	case MTLPixelFormatASTC_8x8_HDR:
		return {16, 8, 8};
	case MTLPixelFormatASTC_10x5_sRGB:
	case MTLPixelFormatASTC_10x5_LDR:
	case MTLPixelFormatASTC_10x5_HDR:
		return {16, 10, 5};
	case MTLPixelFormatASTC_10x6_sRGB:
	case MTLPixelFormatASTC_10x6_LDR:
	case MTLPixelFormatASTC_10x6_HDR:
		return {16, 10, 6};
	case MTLPixelFormatASTC_10x8_sRGB:
	case MTLPixelFormatASTC_10x8_LDR:
	case MTLPixelFormatASTC_10x8_HDR:
		return {16, 10, 8};
	case MTLPixelFormatASTC_10x10_sRGB:
	case MTLPixelFormatASTC_10x10_LDR:
	case MTLPixelFormatASTC_10x10_HDR:
		return {16, 10, 10};
	case MTLPixelFormatASTC_12x10_sRGB:
	case MTLPixelFormatASTC_12x10_LDR:
	case MTLPixelFormatASTC_12x10_HDR:
		return {16, 12, 10};
	case MTLPixelFormatASTC_12x12_sRGB:
	case MTLPixelFormatASTC_12x12_LDR:
	case MTLPixelFormatASTC_12x12_HDR:
		return {16, 12, 12};
	default:
		return {0, 1, 1};
	}
}

// Whether `f`'s texels are stored in blocks of more than one (BC, ETC, EAC, ASTC, PVRTC) or
// share their chroma between two (the 4:2:2 formats).
bool rgfxIsBlockOrSubsampled(MTLPixelFormat f)
{
	const RgfxBlockShape b = rgfxBlockShapeOf(f);
	return b.width > 1 || b.height > 1;
}

// Whether `f` is a PVRTC format, whose blocks the CPU's copies hold in an order of their own
// (rgfxPvrtcPlace).
bool rgfxIsPvrtc(MTLPixelFormat f)
{
	return f >= MTLPixelFormatPVRTC_RGB_2BPP && f <= MTLPixelFormatPVRTC_RGBA_4BPP_sRGB;
}

// The place of block (`x`, `y`) of a PVRTC level of `across` x `down` blocks, powers of two, in
// the bytes replaceRegion: and getBytes: move of it: by the bits of `y` and `x` in turn, the lowest
// of `y` first, and the longer side's bits past the other's on top (an Apple M3 Max and an M4,
// macOS 27.0.1: metal2vulkan's measurement).
uint64_t rgfxPvrtcPlace(uint64_t x, uint64_t y, uint64_t across, uint64_t down)
{
	uint64_t place = 0;
	unsigned at = 0;
	for (uint64_t bit = 1; bit < across || bit < down; bit <<= 1) {
		if (bit < down)
			place |= static_cast<uint64_t>((y & bit) != 0) << at++;
		if (bit < across)
			place |= static_cast<uint64_t>((x & bit) != 0) << at++;
	}
	return place;
}

// A CPU copy's shape: the region's rows of blocks, each row's bytes, and its images (depth).
struct RgfxCopyShape {
	uint64_t rowBytes, rows, images;
};

// The shape of a CPU copy of `region` of a texture in `format`; false where the format is not
// sized here or the region is empty.
bool rgfxCopyShapeOf(MTLPixelFormat format, MTLRegion region, RgfxCopyShape *out)
{
	RgfxBlockShape b = rgfxBlockShapeOf(format);
	if (b.bytes == 0 || region.size.width == 0 || region.size.height == 0 ||
	    region.size.depth == 0) {
		return false;
	}
	out->rowBytes = (region.size.width + b.width - 1) / b.width * b.bytes;
	out->rows = (region.size.height + b.height - 1) / b.height;
	out->images = region.size.depth;
	return true;
}

// Logs, once per kind, a CPU copy the texture does not make.
void rgfxNoteCopyRefused(std::atomic<bool> &logged, NSString *what, RgfxTexture *t)
{
	if (!logged.exchange(true)) {
		rgfxLogLine(@"RGFX: texture 0x%llx (format %lu, storage mode %lu): %@; nothing is copied",
		            (unsigned long long)[t rgfxObjId], (unsigned long)t.pixelFormat,
		            (unsigned long)t.storageMode, what);
	}
}

} // namespace

// The device's queue for the CPU's copies into and out of its textures (RgfxTexture.h). Under a
// lock of the bundle's own, never the device object's: an app may hold @synchronized(device)
// while it waits for a CPU copy another thread makes (AN APP'S LOCKS, tests/queue_tests.mm). A
// plain mutex, as nothing done under it takes it again. The device's newCommandQueue runs under it,
// so one queue is made a device: a queue made outside it and dropped would be a queue made and
// destroyed that the host sees. The device's newCommandQueue takes no lock an app can hold, and
// runs no block, handler or call into the app.
id<MTLCommandQueue> rgfxCopyQueue(id<MTLDevice> device)
{
	static char key;
	// Never destroyed: a copy may be made on any thread while the process exits.
	static std::mutex &lock = *new std::mutex();
	if (device == nil) {
		return nil;
	}
	std::lock_guard<std::mutex> hold(lock);
	id<MTLCommandQueue> queue = objc_getAssociatedObject(device, &key);
	if (queue == nil) {
		queue = [device newCommandQueue];
		if (queue != nil) {
			objc_setAssociatedObject(device, &key, queue, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
		}
	}
	return queue;
}

namespace {

// The process's uploads that no call waits for, where `device` has them (RgfxTextureUploads.hpp).
std::shared_ptr<RgfxTextureUploads> rgfxTextureUploads(id<MTLDevice> device)
{
	if (![(id)device respondsToSelector:@selector(textureUploads)])
		return nullptr;
	return [(id<RgfxTextureUploading>)device textureUploads];
}

} // namespace

// Commits `cb`, a copy on `device`'s copy queue, out of a texture where `reads`, else into one, and
// waits for it: whether the device made it.
bool rgfxMakeCopy(id<MTLDevice> device, id<MTLCommandBuffer> cb, bool reads)
{
	if (std::shared_ptr<RgfxTextureUploads> uploads = rgfxTextureUploads(device)) {
		if (reads)
			[(RgfxCmdBuffer *)cb rgfxNoteCpuRead];
		std::lock_guard<std::mutex> hold(uploads->commits());
		[cb commit];
	} else {
		[cb commit];
	}
	[cb waitUntilCompleted];
	return cb.status == MTLCommandBufferStatusCompleted;
}

namespace {

// Copies the rows of `shape` from `src` to `dst`, each side's rows and images its own bytes apart.
void rgfxCopyRows(const RgfxCopyShape &shape, uint8_t *dst, uint64_t dstRow, uint64_t dstImage,
                  const uint8_t *src, uint64_t srcRow, uint64_t srcImage)
{
	for (uint64_t z = 0; z < shape.images; z++) {
		for (uint64_t r = 0; r < shape.rows; r++) {
			std::memcpy(dst + z * dstImage + r * dstRow, src + z * srcImage + r * srcRow,
			            shape.rowBytes);
		}
	}
}

// --- views ---------------------------------------------------------------------

// MTLTextureSwizzleChannelsDefault, one byte a channel, red lowest.
constexpr uint32_t kRgfxDefaultSwizzle = 0x05040302;

// The usage a view of a swizzle other than the default keeps of its texture's: ShaderRead,
// PixelFormatView and the two bits Metal sets of its own, 0x4000 and 0x10000 (measured on the
// M3 Max under macOS 27.0.1: a texture of usage 0x17 answers a swizzled view of 0x11, and of a
// default swizzle one of 0x17).
constexpr uint64_t kRgfxSwizzledViewUsage =
    MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView | 0x4000 | 0x10000;

// What a texture made with MTLTextureUsageUnknown answers for its usage: ShaderRead, ShaderWrite,
// RenderTarget and PixelFormatView, 0x17, private, shared or over an IOSurface, its views and a
// CAMetalLayer drawable of a layer with framebufferOnly NO too (measured on the M3 Max under
// macOS 27.0.1, and the AMD 5300M and the Intel UHD 630 under 26.7.1). The wire carries the
// usage the descriptor gave, 0 among them, which the host's platform takes as Metal does.
constexpr uint64_t kRgfxUnknownUsageAnswer = MTLTextureUsageShaderRead |
                                             MTLTextureUsageShaderWrite |
                                             MTLTextureUsageRenderTarget |
                                             MTLTextureUsagePixelFormatView;

// The usage bits a texture made with them leaves out of its answer: ShaderAtomic, and 0x8, which
// the SDK names none for; every other bit it was made with it answers (measured on the M3 Max
// under macOS 27.0.1, and the AMD 5300M and the Intel UHD 630 under 26.7.1, oracle_surftex's
// sixth and seventh rounds: R32Uint, R32Sint and RG32Uint textures over an IOSurface of each kind
// and over none, in Managed, Shared and Private storage, and their views, of usage 0x23 answer 0x3,
// 0x20 answers 0, 0x29 answers 0x1, 0x8 answers 0). The wire carries the usage the descriptor
// gave, the atomic bit among them, which the host's texture takes.
constexpr uint64_t kRgfxUnansweredUsage = MTLTextureUsageShaderAtomic | 0x8;

uint64_t rgfxAnsweredUsage(uint64_t usage)
{
	return usage == MTLTextureUsageUnknown ? kRgfxUnknownUsageAnswer
	                                       : usage & ~kRgfxUnansweredUsage;
}

uint32_t rgfxPackSwizzle(MTLTextureSwizzleChannels sw)
{
	return static_cast<uint32_t>(sw.red) | (static_cast<uint32_t>(sw.green) << 8) |
	       (static_cast<uint32_t>(sw.blue) << 16) | (static_cast<uint32_t>(sw.alpha) << 24);
}

// The slices of a texture of `type` with `arrayLength` elements: an array's elements, six
// faces each for a cube; one for any other type.
uint64_t rgfxSlicesOf(MTLTextureType type, uint64_t arrayLength)
{
	switch (type) {
	case MTLTextureType1DArray:
	case MTLTextureType2DArray:
	case MTLTextureType2DMultisampleArray:
		return arrayLength;
	case MTLTextureTypeCube:
		return 6;
	case MTLTextureTypeCubeArray:
		return 6 * arrayLength;
	default:
		return 1;
	}
}

// The array length a view of `type` over `slices` slices answers.
uint64_t rgfxArrayLengthOf(MTLTextureType type, uint64_t slices)
{
	switch (type) {
	case MTLTextureType1DArray:
	case MTLTextureType2DArray:
	case MTLTextureType2DMultisampleArray:
		return slices;
	case MTLTextureTypeCubeArray:
		return slices / 6;
	default:
		return 1;
	}
}

// The family of texture types a view may change among, as Metal's do: the 1D types; the 2D, 2D
// array and cube types; the multisample types; 3D; texture buffers (measured on the M3 Max
// under macOS 27.0.1: a 3D view of a 2D array fails Metal's assertion, a 2D and a 2D array view
// of a cube do not). 0 for a value that is no type.
int rgfxViewFamily(MTLTextureType type)
{
	switch (type) {
	case MTLTextureType1D:
	case MTLTextureType1DArray:
		return 1;
	case MTLTextureType2D:
	case MTLTextureType2DArray:
	case MTLTextureTypeCube:
	case MTLTextureTypeCubeArray:
		return 2;
	case MTLTextureType2DMultisample:
	case MTLTextureType2DMultisampleArray:
		return 3;
	case MTLTextureType3D:
		return 4;
	case MTLTextureTypeTextureBuffer:
		return 5;
	default:
		return 0;
	}
}

// Whether a view of `type` may take `count` slices, as Metal's assertion asks (measured on the
// M3 Max under macOS 27.0.1: a 2D view of two slices and a cube view of five fail it): one for a
// type with no slices of its own, a multiple of six for a cube, at least one for an array.
bool rgfxViewTakesSlices(MTLTextureType type, uint64_t count)
{
	switch (type) {
	case MTLTextureType1DArray:
	case MTLTextureType2DArray:
	case MTLTextureType2DMultisampleArray:
		return count > 0;
	case MTLTextureTypeCube:
	case MTLTextureTypeCubeArray:
		return count > 0 && count % 6 == 0;
	default:
		return count == 1;
	}
}

// Whether Metal may make a view in `to` of a texture in `from`, as far as the formats' blocks
// tell (RgfxManagedLayout.hpp): not where the blocks differ in bytes or in size, or where one
// is block-compressed and the other is not (measured on the M3 Max under macOS 27.0.1:
// RGBA16Float in RGBA8Unorm, BC1 in RG32Uint and ASTC 4x4 in RGBA32Uint fail Metal's
// assertion; RGBA8Unorm in R32Float, RG16Unorm in RGBA8Unorm and RGB10A2Unorm in R32Uint make
// a view). Every other pair, a format with no block there (depth, stencil, PVRTC) or a 4:2:2
// one among them, is the host's to refuse.
bool rgfxViewFormatsMayMatch(MTLPixelFormat from, MTLPixelFormat to)
{
	RgfxFormatBlock a = {}, b = {};
	auto subsampled = [](MTLPixelFormat f) {
		return f == MTLPixelFormatGBGR422 || f == MTLPixelFormatBGRG422;
	};
	if (subsampled(from) || subsampled(to) || !rgfxPixelFormatBlock(from, &a) ||
	    !rgfxPixelFormatBlock(to, &b)) {
		return true;
	}
	return a.bytes == b.bytes && a.width == b.width && a.height == b.height &&
	       a.linear == b.linear;
}

// Why the bundle answers a view nil without asking the host, each logged once.
enum RgfxViewRefusal {
	kMemoryless,
	kNoFormat,
	kFormatClass,
	kLevels,
	kSlices,
	kTypeFamily,
	kSliceCount,
	kViews
};

// Metal's name of each format no multisample texture has, as its validation names it: the
// compressed formats (BC, PVRTC, EAC and ETC2, ASTC), the 4:2:2 ones, and Unspecialized.
struct RgfxNamedFormat {
	uint32_t format;
	const char *name;
};
const RgfxNamedFormat kNoMultisample[] = {
    {130, "MTLPixelFormatBC1_RGBA"},       {131, "MTLPixelFormatBC1_RGBA_sRGB"},
    {132, "MTLPixelFormatBC2_RGBA"},       {133, "MTLPixelFormatBC2_RGBA_sRGB"},
    {134, "MTLPixelFormatBC3_RGBA"},       {135, "MTLPixelFormatBC3_RGBA_sRGB"},
    {140, "MTLPixelFormatBC4_RUnorm"},     {141, "MTLPixelFormatBC4_RSnorm"},
    {142, "MTLPixelFormatBC5_RGUnorm"},    {143, "MTLPixelFormatBC5_RGSnorm"},
    {150, "MTLPixelFormatBC6H_RGBFloat"},  {151, "MTLPixelFormatBC6H_RGBUfloat"},
    {152, "MTLPixelFormatBC7_RGBAUnorm"},  {153, "MTLPixelFormatBC7_RGBAUnorm_sRGB"},
    {160, "MTLPixelFormatPVRTC_RGB_2BPP"}, {161, "MTLPixelFormatPVRTC_RGB_2BPP_sRGB"},
    {162, "MTLPixelFormatPVRTC_RGB_4BPP"}, {163, "MTLPixelFormatPVRTC_RGB_4BPP_sRGB"},
    {164, "MTLPixelFormatPVRTC_RGBA_2BPP"}, {165, "MTLPixelFormatPVRTC_RGBA_2BPP_sRGB"},
    {166, "MTLPixelFormatPVRTC_RGBA_4BPP"}, {167, "MTLPixelFormatPVRTC_RGBA_4BPP_sRGB"},
    {170, "MTLPixelFormatEAC_R11Unorm"},   {172, "MTLPixelFormatEAC_R11Snorm"},
    {174, "MTLPixelFormatEAC_RG11Unorm"},  {176, "MTLPixelFormatEAC_RG11Snorm"},
    {178, "MTLPixelFormatEAC_RGBA8"},      {179, "MTLPixelFormatEAC_RGBA8_sRGB"},
    {180, "MTLPixelFormatETC2_RGB8"},      {181, "MTLPixelFormatETC2_RGB8_sRGB"},
    {182, "MTLPixelFormatETC2_RGB8A1"},    {183, "MTLPixelFormatETC2_RGB8A1_sRGB"},
    {186, "MTLPixelFormatASTC_4x4_sRGB"},  {187, "MTLPixelFormatASTC_5x4_sRGB"},
    {188, "MTLPixelFormatASTC_5x5_sRGB"},  {189, "MTLPixelFormatASTC_6x5_sRGB"},
    {190, "MTLPixelFormatASTC_6x6_sRGB"},  {192, "MTLPixelFormatASTC_8x5_sRGB"},
    {193, "MTLPixelFormatASTC_8x6_sRGB"},  {194, "MTLPixelFormatASTC_8x8_sRGB"},
    {195, "MTLPixelFormatASTC_10x5_sRGB"}, {196, "MTLPixelFormatASTC_10x6_sRGB"},
    {197, "MTLPixelFormatASTC_10x8_sRGB"}, {198, "MTLPixelFormatASTC_10x10_sRGB"},
    {199, "MTLPixelFormatASTC_12x10_sRGB"}, {200, "MTLPixelFormatASTC_12x12_sRGB"},
    {204, "MTLPixelFormatASTC_4x4_LDR"},   {205, "MTLPixelFormatASTC_5x4_LDR"},
    {206, "MTLPixelFormatASTC_5x5_LDR"},   {207, "MTLPixelFormatASTC_6x5_LDR"},
    {208, "MTLPixelFormatASTC_6x6_LDR"},   {210, "MTLPixelFormatASTC_8x5_LDR"},
    {211, "MTLPixelFormatASTC_8x6_LDR"},   {212, "MTLPixelFormatASTC_8x8_LDR"},
    {213, "MTLPixelFormatASTC_10x5_LDR"},  {214, "MTLPixelFormatASTC_10x6_LDR"},
    {215, "MTLPixelFormatASTC_10x8_LDR"},  {216, "MTLPixelFormatASTC_10x10_LDR"},
    {217, "MTLPixelFormatASTC_12x10_LDR"}, {218, "MTLPixelFormatASTC_12x12_LDR"},
    {222, "MTLPixelFormatASTC_4x4_HDR"},   {223, "MTLPixelFormatASTC_5x4_HDR"},
    {224, "MTLPixelFormatASTC_5x5_HDR"},   {225, "MTLPixelFormatASTC_6x5_HDR"},
    {226, "MTLPixelFormatASTC_6x6_HDR"},   {228, "MTLPixelFormatASTC_8x5_HDR"},
    {229, "MTLPixelFormatASTC_8x6_HDR"},   {230, "MTLPixelFormatASTC_8x8_HDR"},
    {231, "MTLPixelFormatASTC_10x5_HDR"},  {232, "MTLPixelFormatASTC_10x6_HDR"},
    {233, "MTLPixelFormatASTC_10x8_HDR"},  {234, "MTLPixelFormatASTC_10x10_HDR"},
    {235, "MTLPixelFormatASTC_12x10_HDR"}, {236, "MTLPixelFormatASTC_12x12_HDR"},
    {240, "MTLPixelFormatGBGR422"},        {241, "MTLPixelFormatBGRG422"},
    {263, "MTLPixelFormatUnspecialized"},
};

} // namespace

namespace {

// The formats the x86 Macs' device lacks, which Metal names MTLPixelFormatInvalid
// (rgfxEndAtUnalignableLinearFormat, RgfxTexture.h).
bool rgfxDeviceLacks(uint64_t f)
{
	auto in = [f](uint64_t lo, uint64_t hi) { return f >= lo && f <= hi; };
	return f == 11 || f == 31 || in(40, 42) || in(45, 48) || in(95, 99) || in(120, 122) ||
	       in(160, 167) || f == 170 || f == 172 || f == 174 || f == 176 || in(178, 183) ||
	       in(186, 190) || in(192, 200) || in(204, 208) || in(210, 218) || in(222, 226) ||
	       in(228, 236) || f == 255 || f == 262 || f == 263 || in(552, 555);
}

// The two-plane formats: the Y'CbCr ones (YCBCR8_420_2P, YCBCR8_422_2P, YCBCR8_444_2P, the 10-bit
// ones, their packed and sRGB twins, and the RGB8 and RGB10 ones of 4:2:0, 4:2:2 and 4:4:4
// chroma), and RGB10A8_2P_XR10 and its sRGB twin.
bool rgfxTwoPlaneFormat(uint64_t f)
{
	auto in = [f](uint64_t lo, uint64_t hi) { return f >= lo && f <= hi; };
	return f == 500 || in(502, 503) || in(505, 510) || f == 520 || in(522, 523) ||
	       in(525, 530) || in(540, 545) || in(550, 551);
}

// The depth, stencil and depth-stencil formats, and the bytes of a texel of each.
uint64_t rgfxDepthStencilBytes(uint64_t f)
{
	switch (f) {
	case MTLPixelFormatStencil8:
		return 1;
	case MTLPixelFormatDepth16Unorm:
		return 2;
	case MTLPixelFormatDepth32Float:
	case MTLPixelFormatDepth24Unorm_Stencil8:
	case MTLPixelFormatX24_Stencil8:
		return 4;
	case MTLPixelFormatDepth32Float_Stencil8:
	case MTLPixelFormatX32_Stencil8:
		return 8;
	default:
		return 0;
	}
}

} // namespace

RgfxLinearAlignmentAnswer rgfxLinearAlignmentAnswer(MTLPixelFormat format, id<MTLDevice> device)
{
	const uint64_t f = format;
	auto in = [f](uint64_t lo, uint64_t hi) { return f >= lo && f <= hi; };
	if (rgfxAppleGPU(device)) {
		// The M3 Max's (oracle_bundle Apple linalign, RgfxTexture.h).
		const bool answered =
		    f == 1 || in(10, 14) || f == 20 || in(22, 26) || in(30, 34) || in(40, 44) ||
		    in(53, 55) || f == 60 || in(62, 66) || in(70, 74) || f == 80 || f == 81 || f == 84 ||
		    f == 85 || in(90, 94) || in(103, 105) || f == 110 || in(112, 116) || in(123, 125) ||
		    f == 263 || in(300, 304) || in(313, 315) || in(323, 325) || in(500, 510) ||
		    in(520, 530) || in(540, 548) || in(550, 556) || f == 560 || in(562, 613) ||
		    in(615, 629);
		if (answered)
			return RgfxLinearAlignmentAnswer::kAnswered;
		if (in(130, 135) || in(140, 143) || in(150, 153) || in(160, 167) || f == 170 ||
		    f == 172 || f == 174 || f == 176 || in(178, 183) || in(185, 200) || in(203, 218) ||
		    in(221, 236) || in(240, 241))
			return RgfxLinearAlignmentAnswer::kCompressed;
		if (f == 250 || f == 252 || f == 253 || f == 260 || f == 261 || f == 651 || f == 652)
			return RgfxLinearAlignmentAnswer::kDepthStencil;
		return RgfxLinearAlignmentAnswer::kInvalid;
	}
	const bool answered =
	    f == 1 || f == 10 || in(12, 14) || f == 20 || in(22, 25) || f == 30 || in(32, 34) ||
	    f == 43 || in(53, 55) || f == 60 || in(62, 65) || in(70, 74) || f == 80 || f == 81 ||
	    f == 84 || f == 85 || in(90, 94) || in(103, 105) || f == 110 || in(112, 115) ||
	    in(123, 125) || in(300, 304) || in(313, 315) || in(323, 325) || f == 556 || f == 586 ||
	    f == 587 || f == 628 || f == 629;
	if (answered)
		return RgfxLinearAlignmentAnswer::kAnswered;
	if (in(130, 135) || in(140, 143) || in(150, 153) || in(240, 241))
		return RgfxLinearAlignmentAnswer::kCompressed;
	if (f == 250 || f == 252 || f == 253 || f == 260 || f == 261)
		return RgfxLinearAlignmentAnswer::kDepthStencil;
	return RgfxLinearAlignmentAnswer::kInvalid;
}

void rgfxEndAtUnalignableLinearFormat(MTLPixelFormat format, id<MTLDevice> device)
{
	const RgfxLinearAlignmentAnswer a = rgfxLinearAlignmentAnswer(format, device);
	if (a == RgfxLinearAlignmentAnswer::kAnswered)
		return;
	RgfxMetalAssertionFailed(
	    "-[_MTLDevice minimumLinearTextureAlignmentForPixelFormat:]",
	    a == RgfxLinearAlignmentAnswer::kCompressed
	        ? @"Linear textures do not support compressed pixel formats"
	    : a == RgfxLinearAlignmentAnswer::kDepthStencil
	        ? @"Linear textures do not support depth/stencil pixel formats"
	        : @"MTLPixelFormatInvalid is not supported on this device.");
}

namespace {

// Metal's names of the formats of one texel a block, as its validation names them.
const RgfxNamedFormat kTexelFormats[] = {
    {1, "MTLPixelFormatA8Unorm"}, {10, "MTLPixelFormatR8Unorm"}, {11, "MTLPixelFormatR8Unorm_sRGB"},
    {12, "MTLPixelFormatR8Snorm"}, {13, "MTLPixelFormatR8Uint"}, {14, "MTLPixelFormatR8Sint"},
    {20, "MTLPixelFormatR16Unorm"}, {22, "MTLPixelFormatR16Snorm"}, {23, "MTLPixelFormatR16Uint"},
    {24, "MTLPixelFormatR16Sint"}, {25, "MTLPixelFormatR16Float"}, {30, "MTLPixelFormatRG8Unorm"},
    {31, "MTLPixelFormatRG8Unorm_sRGB"}, {32, "MTLPixelFormatRG8Snorm"},
    {33, "MTLPixelFormatRG8Uint"}, {34, "MTLPixelFormatRG8Sint"}, {40, "MTLPixelFormatB5G6R5Unorm"},
    {41, "MTLPixelFormatA1BGR5Unorm"}, {42, "MTLPixelFormatABGR4Unorm"},
    {43, "MTLPixelFormatBGR5A1Unorm"}, {53, "MTLPixelFormatR32Uint"}, {54, "MTLPixelFormatR32Sint"},
    {55, "MTLPixelFormatR32Float"}, {60, "MTLPixelFormatRG16Unorm"},
    {62, "MTLPixelFormatRG16Snorm"}, {63, "MTLPixelFormatRG16Uint"}, {64, "MTLPixelFormatRG16Sint"},
    {65, "MTLPixelFormatRG16Float"}, {70, "MTLPixelFormatRGBA8Unorm"},
    {71, "MTLPixelFormatRGBA8Unorm_sRGB"}, {72, "MTLPixelFormatRGBA8Snorm"},
    {73, "MTLPixelFormatRGBA8Uint"}, {74, "MTLPixelFormatRGBA8Sint"},
    {80, "MTLPixelFormatBGRA8Unorm"}, {81, "MTLPixelFormatBGRA8Unorm_sRGB"},
    {90, "MTLPixelFormatRGB10A2Unorm"}, {91, "MTLPixelFormatRGB10A2Uint"},
    {92, "MTLPixelFormatRG11B10Float"}, {93, "MTLPixelFormatRGB9E5Float"},
    {94, "MTLPixelFormatBGR10A2Unorm"}, {103, "MTLPixelFormatRG32Uint"},
    {104, "MTLPixelFormatRG32Sint"}, {105, "MTLPixelFormatRG32Float"},
    {110, "MTLPixelFormatRGBA16Unorm"}, {112, "MTLPixelFormatRGBA16Snorm"},
    {113, "MTLPixelFormatRGBA16Uint"}, {114, "MTLPixelFormatRGBA16Sint"},
    {115, "MTLPixelFormatRGBA16Float"}, {123, "MTLPixelFormatRGBA32Uint"},
    {124, "MTLPixelFormatRGBA32Sint"}, {125, "MTLPixelFormatRGBA32Float"},
    {552, "MTLPixelFormatBGRA10_XR"}, {553, "MTLPixelFormatBGRA10_XR_sRGB"},
    {554, "MTLPixelFormatBGR10_XR"}, {555, "MTLPixelFormatBGR10_XR_sRGB"},
};

// Metal's names of the depth, stencil and depth-stencil formats.
const RgfxNamedFormat kDepthStencilFormats[] = {
    {250, "MTLPixelFormatDepth16Unorm"},          {252, "MTLPixelFormatDepth32Float"},
    {253, "MTLPixelFormatStencil8"},              {255, "MTLPixelFormatDepth24Unorm_Stencil8"},
    {260, "MTLPixelFormatDepth32Float_Stencil8"}, {261, "MTLPixelFormatX32_Stencil8"},
    {262, "MTLPixelFormatX24_Stencil8"},
};

// Metal's name of `format`, as its validation names it, for the formats of one texel a block,
// the depth and stencil ones and those of kNoMultisample.
NSString *rgfxPixelFormatName(MTLPixelFormat format)
{
	if (format == MTLPixelFormatInvalid)
		return @"MTLPixelFormatInvalid";
	// The two-plane 4:2:0 Y'CbCr format, as the texture atomics rule names it (oracle_surftex).
	if (static_cast<uint64_t>(format) == 500)
		return @"MTLPixelFormatYCBCR8_420_2P";
	for (const RgfxNamedFormat &f : kTexelFormats)
		if (f.format == format)
			return @(f.name);
	for (const RgfxNamedFormat &f : kDepthStencilFormats)
		if (f.format == format)
			return @(f.name);
	for (const RgfxNamedFormat &f : kNoMultisample)
		if (f.format == format)
			return @(f.name);
	return [NSString stringWithFormat:@"MTLPixelFormat(%lu)", (unsigned long)format];
}

NSString *rgfxTextureTypeName(MTLTextureType type)
{
	static const char *const kNames[] = {
	    "1D", "1DArray", "2D", "2DArray", "2DMultisample", "Cube", "CubeArray", "3D",
	    "2DMultisampleArray", "TextureBuffer"};
	if (type < sizeof kNames / sizeof kNames[0])
		return [NSString stringWithFormat:@"MTLTextureType%s", kNames[type]];
	return [NSString stringWithFormat:@"MTLTextureType(%lu)", (unsigned long)type];
}

// Whether `range` passes `count`; false for an empty one, which no oracle measured.
bool rgfxPasses(NSRange range, uint64_t count)
{
	return range.length > 0 && (range.location > count || range.length > count - range.location);
}

} // namespace

void rgfxEndAtViewMetalEnds(MTLPixelFormat from, MTLTextureType fromType, uint64_t levelCount,
                            uint64_t sliceCount, MTLPixelFormat format, MTLTextureType type,
                            NSRange levels, NSRange slices, bool subrange, id<MTLDevice> device)
{
	RgfxFormatBlock a = {}, b = {};
	NSString *rule = nil;
	if (format == MTLPixelFormatInvalid && rgfxAppleGPU(device)) {
		// An Apple GPU answers nil (RgfxTexture.h), which the view's creator answers too.
	} else if (format == MTLPixelFormatInvalid) {
		rule = [NSString stringWithFormat:@"texture view pixelFormat (MTLPixelFormatInvalid) not "
		                                  @"castable.\nsource texture pixelFormat (%@) not "
		                                  @"compatible with texture view pixelFormat "
		                                  @"(MTLPixelFormatInvalid).\n",
		                                  rgfxPixelFormatName(from)];
	} else if (rgfxPixelFormatBlock(from, &a) && rgfxPixelFormatBlock(format, &b) && a.linear &&
	           b.linear && a.bytes != b.bytes) {
		rule = [NSString stringWithFormat:@"source texture pixelFormat (%@) not compatible with "
		                                  @"texture view pixelFormat (%@).\n",
		                                  rgfxPixelFormatName(from), rgfxPixelFormatName(format)];
	} else if (subrange && rgfxPasses(levels, levelCount)) {
		rule = [NSString stringWithFormat:@"(newLevelRange.location + newLevelRange.length)(%llu) "
		                                  @"must be <= [texture mipmapLevelCount](%llu).\n",
		                                  (unsigned long long)levels.location + levels.length,
		                                  (unsigned long long)levelCount];
	} else if (subrange && rgfxPasses(slices, sliceCount)) {
		rule = [NSString stringWithFormat:@"(newSliceRange.location + newSliceRange.length)(%llu) "
		                                  @"must be <= (%llu).\n",
		                                  (unsigned long long)slices.location + slices.length,
		                                  (unsigned long long)sliceCount];
	} else if (subrange && rgfxViewFamily(type) != 0 && rgfxViewFamily(fromType) != 0 &&
	           rgfxViewFamily(type) != rgfxViewFamily(fromType)) {
		rule = [NSString stringWithFormat:@"source texture textureType (%@) not compatible with "
		                                  @"texture view textureType (%@).\n",
		                                  rgfxTextureTypeName(fromType), rgfxTextureTypeName(type)];
	} else if (subrange && (type == MTLTextureTypeCube || type == MTLTextureTypeCubeArray) &&
	           slices.length > 0 && slices.length % 6 != 0) {
		rule = [NSString stringWithFormat:@"newSliceRange.length(%lu) must be a multiple of (6).\n",
		                                  (unsigned long)slices.length];
	}
	if (rule != nil)
		RgfxMetalAssertionFailed("_mtlValidateArgumentsForTextureViewOnDevice",
		                         [@"Texture Creation\n" stringByAppendingString:rule]);
}

namespace {

// The bytes of the descriptor's storage mode's name, as Metal's assertions name it.
const char *rgfxStorageModeName(MTLStorageMode mode)
{
	switch (mode) {
	case MTLStorageModeShared:
		return "MTLStorageModeShared";
	case MTLStorageModeManaged:
		return "MTLStorageModeManaged";
	case MTLStorageModePrivate:
		return "MTLStorageModePrivate";
	case MTLStorageModeMemoryless:
		return "MTLStorageModeMemoryless";
	}
	return "MTLStorageMode(unknown)";
}

// The most mipmap levels a texture of `width` x `height` x `depth` takes: one for each halving
// of its largest side down to 1.
uint64_t rgfxMaxLevels(uint64_t width, uint64_t height, uint64_t depth)
{
	uint64_t side = std::max<uint64_t>({width, height, depth, 1});
	uint64_t levels = 1;
	while (side > 1) {
		side >>= 1;
		levels++;
	}
	return levels;
}

} // namespace

namespace {

// The compressed formats an Apple GPU has beyond BC: PVRTC, EAC and ETC2, and ASTC (sRGB, LDR and
// HDR), each of which the M3 Max makes (oracle_texdesc device, fmt.pvrtc, fmt.eac, fmt.etc2 and
// fmt.astc4x4).
bool rgfxAppleCompressedFormat(uint64_t f)
{
	auto in = [f](uint64_t lo, uint64_t hi) { return f >= lo && f <= hi; };
	return in(160, 167) || f == 170 || f == 172 || f == 174 || f == 176 || in(178, 183) ||
	       in(186, 190) || in(192, 200) || in(204, 208) || in(210, 218) || in(222, 226) ||
	       in(228, 236);
}

} // namespace

bool rgfxAppleGPU(id<MTLDevice> device)
{
#if defined(__arm64__)
	if ([device respondsToSelector:@selector(rgfxAppleRules)] &&
	    [(id<RgfxAppleRulesDevice>)device rgfxAppleRules])
		return true;
#endif
	return device != nil && [device respondsToSelector:@selector(supportsFamily:)] &&
	       [device supportsFamily:MTLGPUFamilyApple7];
}

bool rgfxAnswersGpuCoreCount(id<MTLDevice> device)
{
	return rgfxAppleGPU(device);
}

bool rgfxBlockCompressedFormat(uint64_t format, id<MTLDevice> device)
{
	return (format >= 130 && format <= 135) || (format >= 140 && format <= 143) ||
	       (format >= 150 && format <= 153) ||
	       (rgfxAppleGPU(device) && rgfxAppleCompressedFormat(format));
}

bool rgfxDeviceMakesNoTextureOf(MTLTextureDescriptor *descriptor, id<MTLDevice> device,
                                bool overBuffer)
{
	if (descriptor == nil || !rgfxAppleGPU(device))
		return false;
	const uint64_t format = descriptor.pixelFormat;
	const bool xr10 = format == 550 || format == 551; // made but over a buffer (RgfxTexture.h)
	return (rgfxTwoPlaneFormat(format) && (overBuffer || !xr10)) || format == 263;
}

bool rgfxDeviceMakesNoTextureOfFormat(uint64_t format)
{
	return format == 556; // RGBA16Float_XR
}

// Metal's descriptor validation, `-[MTLTextureDescriptorInternal validateWithDevice:]`, which
// every texture creator runs first: one assertion listing every rule the descriptor breaks, a line
// each, in the order the x86 Macs list them. Where `device` is an Apple GPU (rgfxAppleGPU), the
// rules are the M3 Max's under macOS 27.0.1, which lists the rules it shares with the x86 Macs in
// their words and order (oracle_texdesc, 11-09, every case but the 2 GiB and larger ones at the
// device's, a Private heap's and a Shared buffer's creators): it has every format the x86 Macs
// lack but Invalid, Depth24Unorm_Stencil8 and X24_Stencil8 (two-plane formats and Unspecialized
// pass, and the creators answer nil for them but the XR10 ones, rgfxDeviceMakesNoTextureOf); it
// makes multisample BGR5A1Unorm and RGB9E5Float textures, depth, stencil and multisample textures
// in Shared and Managed storage, and Memoryless ones; and its compressed formats, which the type
// and multisample rules take as the BC ones, include PVRTC, EAC, ETC2 and ASTC. Measured on the AMD
// 5300M and the Intel 630 under macOS 26.7.1, alike at the device's, a Private heap's and a Shared
// buffer's creators (oracle_texdesc), over an IOSurface (oracle_surftex, Q20) and in Q12's cases;
// the two differ only in Depth24Unorm_Stencil8 and X24_Stencil8, which the Intel GPU lacks, as the
// lane does.
// Where the x86 Macs and the M3 Max differ (a format the x86 Macs lack, which they name by number
// and the M3 by name), these are the x86 Macs' words. A sample count of a multisample texture is
// checked against `device` where it answers supportsTextureSampleCount:, else against the counts
// the x86 Macs make (2, 4 and 8).
void rgfxEndAtInvalidTextureDescriptor(MTLTextureDescriptor *descriptor, id<MTLDevice> device)
{
	if (descriptor == nil)
		return;
	const uint64_t format = descriptor.pixelFormat;
	const MTLTextureType type = descriptor.textureType;
	const uint64_t width = descriptor.width, height = descriptor.height;
	const uint64_t depth = descriptor.depth, arrayLength = descriptor.arrayLength;
	const uint64_t samples = descriptor.sampleCount, levels = descriptor.mipmapLevelCount;
	const MTLStorageMode storage = descriptor.storageMode;
	const uint64_t usage = descriptor.usage;
	auto ull = [](uint64_t n) { return static_cast<unsigned long long>(n); };
	// A type past MTLTextureTypeTextureBuffer ends the process with no words, at each creator of
	// both x86 Macs (oracle_texdesc type10).
	if (type > MTLTextureTypeTextureBuffer) {
		rgfxLogDeathLine(@"RGFX: texture type %llu ends the process, as Metal's creators do", ull(type));
		abort();
	}
	const bool apple = rgfxAppleGPU(device);
	const bool oneD = type == MTLTextureType1D || type == MTLTextureType1DArray;
	const bool threeD = type == MTLTextureType3D;
	const bool cube = type == MTLTextureTypeCube || type == MTLTextureTypeCubeArray;
	const bool multisample =
	    type == MTLTextureType2DMultisample || type == MTLTextureType2DMultisampleArray;
	const bool arrayed = type == MTLTextureType1DArray || type == MTLTextureType2DArray ||
	                     type == MTLTextureTypeCubeArray ||
	                     type == MTLTextureType2DMultisampleArray;
	// A format the device lacks, which the x86 Macs name MTLPixelFormatInvalid: Invalid itself,
	// the three-channel formats (Q12), and every two-plane format (Q13). An Apple GPU lacks
	// Invalid, Depth24Unorm_Stencil8 and X24_Stencil8 alone of those the x86 Macs lack (the
	// three-channel formats, which the M3 was not asked, are kept).
	const bool threeChannel = (format >= 45 && format <= 48) ||
	                          (format >= 95 && format <= 100) || (format >= 120 && format <= 122);
	const bool lacked =
	    apple ? format == MTLPixelFormatInvalid || format == MTLPixelFormatDepth24Unorm_Stencil8 ||
	                format == MTLPixelFormatX24_Stencil8 || threeChannel
	          : format == MTLPixelFormatInvalid || rgfxDeviceLacks(format) ||
	                rgfxTwoPlaneFormat(format) || threeChannel;
	const bool subsampled = format == MTLPixelFormatGBGR422 || format == MTLPixelFormatBGRG422;
	// The compressed formats the device has (BC1 to BC7, and on an Apple GPU PVRTC, EAC, ETC2 and
	// ASTC), and the 4:2:2 ones, which Metal counts among them.
	const bool compressed =
	    !lacked && ((format >= 130 && format <= 135) || (format >= 140 && format <= 143) ||
	                (format >= 150 && format <= 153) || subsampled ||
	                (apple && rgfxAppleCompressedFormat(format)));
	const bool depthOrStencil = !lacked && rgfxDepthStencilBytes(format) != 0;
	// The largest side each type takes (measured: 16384 wide, 2048 for a 3D texture's sides, and
	// a texture buffer 268435456 (2^28) elements wide, of any format, kRgfxMaxTextureBufferWidth;
	// one row for the 1D types and a texture buffer, one slice for every type but 3D, one element
	// for every type but the arrays, 2048 elements for an array).
	const uint64_t maxWidth = threeD                               ? 2048
	                          : type == MTLTextureTypeTextureBuffer ? kRgfxMaxTextureBufferWidth
	                                                                : 16384;
	const uint64_t maxHeight =
	    (oneD || type == MTLTextureTypeTextureBuffer) ? 1 : threeD ? 2048 : 16384;
	const uint64_t maxDepth = threeD ? 2048 : 1;
	const uint64_t maxArray = arrayed ? 2048 : 1;
	NSMutableString *rules = [NSMutableString string];
	auto side = [&](const char *what, uint64_t n, uint64_t max) {
		if (n == 0)
			[rules appendFormat:@"MTLTextureDescriptor has %s of zero.\n", what];
		else if (n > max)
			[rules appendFormat:@"MTLTextureDescriptor has %s (%llu) greater than the maximum "
			                    @"allowed size of %llu.\n",
			                    what, ull(n), ull(max)];
	};
	side("width", width, maxWidth);
	side("height", height, maxHeight);
	side("depth", depth, maxDepth);
	side("arrayLength", arrayLength, maxArray);
	// The usage bits Metal names none for, but 0x8, which it takes and leaves out of the
	// texture's answer (rgfxAnsweredUsage), and 0x4000, 0x8000 and 0x10000, which it takes and
	// answers: each other bit, every bit from 0x40 to 0x2000 and from 0x20000 up, ends the process,
	// the bits named in one line (measured on the M3 Max under macOS 27.0.1, the AMD 5300M and the
	// Intel UHD 630 under 26.7.1, oracle_surftex's sixth and seventh rounds, over an IOSurface and
	// over none: 0x40, 0x80, 0x100, 0x200 to 0x2000 and 0x20000 to 0x100000 each, 0x1000000,
	// 0x80000000, and 0x1c0 at once), in a line before the atomic bit's.
	constexpr uint64_t kKnownUsage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite |
	                                 MTLTextureUsageRenderTarget | 0x8 |
	                                 MTLTextureUsagePixelFormatView |
	                                 MTLTextureUsageShaderAtomic | 0x4000 | 0x8000 | 0x10000;
	if ((usage & ~kKnownUsage) != 0)
		[rules appendFormat:@"MTLTextureUsage has unknown bits 0x%llx.\n",
		                    ull(usage & ~kKnownUsage)];
	// ShaderAtomic takes R32Uint and R32Sint, and on an Apple GPU RG32Uint; any other format ends
	// the process, the x86 Macs naming RG32Uint in words of its own, after the unknown bits and
	// before a format the device lacks (measured as above: BGRA8Unorm, R32Float, RGBA8Uint,
	// R8Uint, R16Uint, RG32Sint, RGBA32Uint and the two-plane format 500, over an IOSurface and
	// over none).
	const bool atomicFormat = format == MTLPixelFormatR32Uint || format == MTLPixelFormatR32Sint ||
	                          (apple && format == MTLPixelFormatRG32Uint);
	if ((usage & MTLTextureUsageShaderAtomic) != 0 && !atomicFormat) {
		if (format == MTLPixelFormatRG32Uint)
			[rules appendString:@"This device does not support ulong texture atomics, so "
			                    @"MTLPixelFormatRG32Uint cannot be used with texture atomics\n"];
		else
			[rules appendFormat:@"%@ is not a valid format to be used with texture atomics.\n",
			                    rgfxPixelFormatName(static_cast<MTLPixelFormat>(format))];
	}
	if (lacked)
		[rules appendFormat:@"MTLTextureDescriptor has invalid pixelFormat (%llu).\n", ull(format)];
	if (oneD && height != 1)
		[rules appendFormat:@"MTLTextureDescriptor requests a height of %llu but the texture type "
		                    @"%@ requires that height is 1\n",
		                    ull(height), rgfxTextureTypeName(type)];
	if (!threeD && depth != 1)
		[rules appendFormat:@"MTLTextureDescriptor requests a depth of %llu but the texture type "
		                    @"%@ requires that depth is 1\n",
		                    ull(depth), rgfxTextureTypeName(type)];
	if (!arrayed && arrayLength != 1)
		[rules appendFormat:@"MTLTextureDescriptor requests an arrayLength of %llu, but %@ "
		                    @"requires that arrayLength is 1\n",
		                    ull(arrayLength), rgfxTextureTypeName(type)];
	// A cube array's elements are six slices each: 341 of them fill the 2048.
	const uint64_t maxElements = type == MTLTextureTypeCubeArray ? 341 : 2048;
	if (arrayed && (arrayLength == 0 || arrayLength > maxElements))
		[rules appendFormat:@"MTLTextureDescriptor arrayLength (%llu) is set to zero or greater "
		                    @"than the max allowed size (%llu).\n",
		                    ull(arrayLength), ull(maxElements)];
	if (!multisample && oneD && levels != 1)
		[rules appendFormat:@"MTLTextureDescriptor requests a mipmapLevelCount of %llu but the "
		                    @"texture type %@ requires that mipmapLevelCount is 1\n",
		                    ull(levels), rgfxTextureTypeName(type)];
	else if (!multisample && subsampled && levels > 1)
		[rules appendFormat:@"MTLTextureDescriptor requests %llu mipmap levels, but the "
		                    @"MTLPixelFormat422 pixel format does not support mipmaps.\n",
		                    ull(levels)];
	else if (!multisample) {
		const uint64_t most =
		    rgfxMaxLevels(width, oneD ? 1 : height, threeD ? depth : 1);
		if (levels == 0 || levels > most)
			[rules appendFormat:@"MTLTextureDescriptor requests %llu mipmap levels, but the "
			                    @"dimensions (%llu, %llu, %llu) can only support a maxiumum of "
			                    @"%llu levels\n",
			                    ull(levels), ull(width), ull(height), ull(depth), ull(most)];
	}
	if (cube && width != height)
		[rules appendString:@"MTLTextureDescriptor width must equal height for cube textures.\n"];
	// The formats no multisample texture has: a compressed or 4:2:2 one, BGR5A1Unorm and
	// RGB9E5Float (measured), and a format the device lacks, named Invalid.
	const char *noMultisample = nullptr;
	if (lacked)
		noMultisample = "MTLPixelFormatInvalid";
	else if (format == MTLPixelFormatBGR5A1Unorm && !apple)
		noMultisample = "MTLPixelFormatBGR5A1Unorm";
	else if (format == MTLPixelFormatRGB9E5Float && !apple)
		noMultisample = "MTLPixelFormatRGB9E5Float";
	else if (compressed)
		for (const RgfxNamedFormat &f : kNoMultisample)
			if (f.format == format)
				noMultisample = f.name;
	if (multisample && levels != 1)
		[rules appendString:@"MTLTextureDescriptor mipmapLevelCount must equal 1 for multisample "
		                    @"textures.\n"];
	if (multisample && noMultisample != nullptr)
		[rules appendFormat:@"MTLTextureDescriptor pixelFormat (%s) does not support multisample "
		                    @"textures.\n",
		                    noMultisample];
	// The sample count, where a compressed format's line takes the place of a count above 1
	// (Q12).
	if (!multisample && samples != 1)
		[rules appendString:@"MTLTextureDescriptor has sampleCount set but is using a type that "
		                    @"does not allow sampleCount.\n"];
	if (multisample && samples <= 1)
		[rules appendString:@"MTLTextureDescriptor sampleCount must be > 1 for multisample "
		                    @"textures.\n"];
	if (multisample && compressed && samples > 1)
		[rules appendString:@"MTLTextureDescriptor has a compressed pixel format set with a sample "
		                    @"count greater than one.\n"];
	auto countMade = [&] {
		if ([device respondsToSelector:@selector(supportsTextureSampleCount:)])
			return static_cast<bool>([device supportsTextureSampleCount:samples]);
		return samples == 2 || samples == 4 || samples == 8;
	};
	if (multisample && samples > 1 && !countMade())
		[rules appendFormat:@"MTLTextureDescriptor sampleCount (%llu) is not supported by "
		                    @"device.\n",
		                    ull(samples)];
	const bool compressedType = type == MTLTextureType2D || type == MTLTextureType2DArray ||
	                            threeD || cube;
	if (compressed && !compressedType)
		[rules appendString:@"MTLTextureDescriptor: compressed pixel formats require texture type "
		                    @"of MTLTextureType2D[Array], MTLTextureType3D or "
		                    @"MTLTextureTypeCube[Array].\n"];
	if (depthOrStencil && (oneD || threeD || type == MTLTextureTypeTextureBuffer))
		[rules appendString:@"MTLTextureDescriptor: depth/stencil pixel formats require texture "
		                    @"type of MTLTextureType2D[Array] or MTLTextureTypeCube[Array].\n"];
	if (subsampled && type != MTLTextureType2D)
		[rules appendString:@"MTLTextureDescriptor: MTLPixelFormat422 requires MTLTextureType2D.\n"];
	if (subsampled && width % 2 != 0)
		[rules appendString:@"MTLTextureDescriptor: MTLPixelFormat422 requires even width.\n"];
	// The x86 Macs keep depth, stencil and multisample textures Private (oracle_bundle
	// buftex.depth and devtex.*), and have no memoryless storage (Q5); an Apple GPU makes each.
	const bool cpuStorage =
	    !apple && (storage == MTLStorageModeShared || storage == MTLStorageModeManaged);
	if (depthOrStencil && cpuStorage)
		[rules appendString:@"MTLTextureDescriptor: Depth, Stencil, DepthStencil textures cannot be "
		                    @"allocated with MTLStorageModeShared or MTLStorageModeManaged on this "
		                    @"device.\n"];
	if (multisample && cpuStorage)
		[rules appendString:@"MTLTextureDescriptor: Multisample textures cannot be allocated with "
		                    @"MTLStorageModeShared or MTLStorageModeManaged on this device.\n"];
	if (storage == MTLStorageModeMemoryless && !apple)
		[rules appendString:@"MTLTextureDescriptor: MTLResourceStorageModeMemoryless is not a "
		                    @"supported storage mode on this device.\n"];
	// A storage mode Metal has no name for, a line the x86 Macs give twice.
	if (storage > MTLStorageModeMemoryless)
		for (int twice = 0; twice < 2; twice++)
			[rules appendFormat:@"invalid storageMode (%llu). Must be one of MTLStorageModeShared(0) "
			                    @"MTLStorageModeManaged(1) MTLStorageModeMemoryless(3) "
			                    @"MTLStorageModePrivate(2)\n",
			                    ull(storage)];
	if (rules.length > 0) {
		// The descriptor, in the unified log, for the process's death the guest's log keeps.
		// compressionType reached MTLTextureDescriptor in macOS 12.5. Asked by selector, as
		// RgfxTexture's initializer asks: @available would link compiler-rt's version check,
		// which opens a file (bundle_files_check.sh).
		long long compression = -1;
		if ([descriptor respondsToSelector:@selector(compressionType)])
			compression = static_cast<long long>(descriptor.compressionType);
		rgfxLogLine(@"RGFX: texture descriptor of format %llu, type %llu, %llux%llux%llu, %llu slices, "
		            @"%llu levels, %llu samples, usage 0x%llx, storage %llu, CPU cache %llu, hazard "
		            @"tracking %llu, options 0x%llx, GPU-optimized %d, compression %lld, on %s rules",
		            ull(format), ull(type), ull(width), ull(height), ull(depth), ull(arrayLength),
		            ull(levels), ull(samples), ull(usage), ull(storage), ull(descriptor.cpuCacheMode),
		            ull(descriptor.hazardTrackingMode), ull(descriptor.resourceOptions),
		            descriptor.allowGPUOptimizedContents ? 1 : 0, compression,
		            apple ? "an Apple GPU's" : "the x86 Macs'");
		RgfxMetalAssertionFailed("-[MTLTextureDescriptorInternal validateWithDevice:]",
		                         [@"Texture Descriptor Validation\n" stringByAppendingString:rules]);
	}
}

void rgfxEndAtHeapStorageMismatch(MTLTextureDescriptor *descriptor, MTLStorageMode heapMode,
                                  id<MTLDevice> device)
{
	if (descriptor == nil || descriptor.storageMode == heapMode)
		return;
	// An Apple GPU makes a Memoryless texture in a Private heap (the M3 Max under macOS 27.0.1,
	// oracle_texdesc heap memoryless).
	if (descriptor.storageMode == MTLStorageModeMemoryless && rgfxAppleGPU(device))
		return;
	RgfxMetalAssertionFailed(
	    "-[MTLIOAccelHeap newSubResourceWithLength:alignment:options:offset:]",
	    [NSString stringWithFormat:@"The requested storage mode (%s) is not compatible with the "
	                               @"heap's mode (%s)",
	                               rgfxStorageModeName(descriptor.storageMode),
	                               rgfxStorageModeName(heapMode)]);
}

void rgfxEndAtLinearDepthStencil(MTLTextureDescriptor *descriptor, id<MTLDevice> device)
{
	if (descriptor == nil || rgfxDepthStencilBytes(descriptor.pixelFormat) == 0 ||
	    !rgfxAppleGPU(device))
		return;
	RgfxMetalAssertionFailed(
	    "_mtlValidateStrideTextureParameters",
	    [NSString stringWithFormat:@"Texture Descriptor Validation\nLinear texture: cannot create "
	                               @"compressed, depth, or stencil textures, pixelFormat (%@) "
	                               @"disallowed\n",
	                               rgfxPixelFormatName(descriptor.pixelFormat)]);
}

// Metal checks a texture over a surface in three steps, each its own assertion, and lists every
// rule of one step a descriptor breaks, a line each (measured: oracle_surftex, Q20).
void rgfxEndAtInvalidSurfaceTexture(MTLTextureDescriptor *descriptor, IOSurfaceRef surface,
                                    NSUInteger plane, id<MTLDevice> device)
{
	if (descriptor == nil || surface == nullptr)
		return;
	rgfxEndAtInvalidTextureDescriptor(descriptor, device);
	const uint64_t format = descriptor.pixelFormat;
	const MTLTextureType type = descriptor.textureType;
	const uint64_t width = descriptor.width, height = descriptor.height;
	const uint64_t depth = descriptor.depth, arrayLength = descriptor.arrayLength;
	const uint64_t levels = descriptor.mipmapLevelCount;
	auto ull = [](uint64_t n) { return static_cast<unsigned long long>(n); };
	// A surface with planes passes the rest, a plane past its planes answering nil
	// (RgfxIOSurfaceTexture), but for an Apple GPU's cubes over a plane (RgfxTexture.h).
	if (IOSurfaceGetPlaneCount(surface) != 0) {
		if (rgfxAppleGPU(device) && plane < IOSurfaceGetPlaneCount(surface) &&
		    (type == MTLTextureTypeCube || type == MTLTextureTypeCubeArray))
			RgfxMetalAssertionFailed("-[IOGPUMetalTexture initWithDevice:descriptor:iosurface:plane:"
			                         "field:args:argsSize:]",
			                         @"carriesComplexTexture || numFaces == 1");
		return;
	}
	// The texture's rows against the surface's: a format of one texel a block in this step, a
	// compressed or 4:2:2 one, in its blocks, in the last.
	const uint64_t bytesPerRow = IOSurfaceGetBytesPerRow(surface);
	RgfxFormatBlock block = {};
	uint64_t row = 0, blockRow = 0;
	if (!rgfxPixelFormatBlock(static_cast<uint32_t>(format), &block))
		row = width * rgfxDepthStencilBytes(format);
	else if (block.width == 1 && block.height == 1)
		row = width * block.bytes;
	else
		blockRow = (width + block.width - 1) / block.width * block.bytes;
	NSMutableString *stride = [NSMutableString string];
	if (depth != 1)
		[stride appendFormat:@"IOSurface texture: must have depth == 1, depth (%llu) disallowed\n",
		                     ull(depth)];
	if (type != MTLTextureType2D && type != MTLTextureTypeTextureBuffer)
		[stride appendFormat:@"IOSurface texture: must be of type MTLTextureType2D, textureType "
		                     @"(%@) disallowed\n",
		                     rgfxTextureTypeName(type)];
	if (levels > 1)
		[stride appendFormat:@"IOSurface texture: cannot be mipmapped, mipmapLevelCount (%llu) "
		                     @"disallowed\n",
		                     ull(levels)];
	if (row > bytesPerRow)
		[stride appendFormat:@"IOSurface texture: bytesPerRow (%llu) must be greater or equal to "
		                     @"(%llu) bytes\n",
		                     ull(bytesPerRow), ull(row)];
	if (rgfxDepthStencilBytes(format) != 0)
		[stride appendFormat:@"IOSurface texture: cannot create compressed, depth, or stencil "
		                     @"textures, pixelFormat (%@) disallowed\n",
		                     rgfxPixelFormatName(static_cast<MTLPixelFormat>(format))];
	if (stride.length > 0)
		RgfxMetalAssertionFailed(
		    "_mtlValidateStrideTextureParameters",
		    [@"Texture Descriptor Validation\n" stringByAppendingString:stride]);
	// Then the texture's place in the surface.
	const char *init =
	    "-[MTLIOAccelTexture initWithDevice:descriptor:iosurface:plane:field:args:argsSize:]";
	if (plane > 0)
		RgfxMetalAssertionFailed(
		    init, [NSString stringWithFormat:@"IOSurface is non-planar, but plane %lu specified",
		                                     (unsigned long)plane]);
	if (blockRow > bytesPerRow)
		RgfxMetalAssertionFailed(
		    init,
		    [NSString stringWithFormat:@"Descriptor rowBytes (%llu) > IOSurface rowBytes (%llu)",
		                               ull(blockRow), ull(bytesPerRow)]);
	if (height * arrayLength > IOSurfaceGetHeight(surface))
		RgfxMetalAssertionFailed(init, @"Descriptor height*arrayLength > IOSurface height");
}

namespace {

// The two-plane formats of 4:2:0 and 4:2:2 chroma: rgfxTwoPlaneFormat's but the 4:4:4 ones (503,
// 507, 510, 523, 527, 530, 542 and 545) and the XR10 ones.
bool rgfxSubsampledTwoPlaneFormat(uint64_t f)
{
	switch (f) {
	case 500: case 502: case 505: case 506: case 508: case 509: case 520: case 522: case 525:
	case 526: case 528: case 529: case 540: case 541: case 543: case 544:
		return true;
	default:
		return false;
	}
}

} // namespace

bool rgfxSurfaceMakesNoTextureOf(MTLTextureDescriptor *descriptor, id<MTLDevice> device)
{
	if (descriptor == nil || !rgfxAppleGPU(device))
		return false;
	const uint64_t format = descriptor.pixelFormat;
	if (rgfxBlockCompressedFormat(format, device))
		return true;
	const bool odd = (descriptor.width % 2) != 0 || (descriptor.height % 2) != 0;
	const bool written =
	    (descriptor.usage & (MTLTextureUsageRenderTarget | MTLTextureUsageShaderWrite)) != 0;
	return rgfxSubsampledTwoPlaneFormat(format) && odd && written;
}

@interface RgfxTexture () <RgfxMetalTextureInternals>
@end

namespace {
// The bytes a texel of RGB10A8_2P_XR10 or its sRGB twin (550, 551) takes in the texture's memory:
// its colour's 32-bit word in the first plane and its alpha's byte in the second, both planes at
// the texture's size (RgfxTexture.h). rgfxBlockShapeOf leaves the two unsized, as no CPU copy of
// one is made.
constexpr uint32_t kRgfxXR10TwoPlaneTexelBytes = 4 + 1;

// The bytes a texture of shape `d` of memory of its own takes, which its allocatedSize answers
// and its GPU address range holds: every level of every slice and sample, in its format's blocks,
// and for a two-plane XR10 format both planes (0 for a format not sized here).
uint64_t rgfxTextureBytes(const RgfxTextureDescriptor &d)
{
	RgfxBlockShape b = rgfxBlockShapeOf(static_cast<MTLPixelFormat>(d.pixel_format));
	if (d.pixel_format == 550 || d.pixel_format == 551)
		b = {kRgfxXR10TwoPlaneTexelBytes, 1, 1};
	uint64_t slices = d.array_length ? d.array_length : 1;
	if (d.texture_type == MTLTextureTypeCube || d.texture_type == MTLTextureTypeCubeArray) {
		slices *= 6;
	}
	uint64_t samples = d.sample_count ? d.sample_count : 1;
	uint64_t total = 0;
	uint32_t levels = d.mipmap_level_count ? d.mipmap_level_count : 1;
	for (uint32_t level = 0; level < levels; level++) {
		uint64_t w = std::max<uint64_t>(1, d.width >> level);
		uint64_t h = std::max<uint64_t>(1, d.height >> level);
		uint64_t z = std::max<uint64_t>(1, d.depth >> level);
		total += ((w + b.width - 1) / b.width) * ((h + b.height - 1) / b.height) * z * b.bytes;
	}
	return total * slices * samples;
}
} // namespace

bool rgfxTexturePastLength(MTLTextureDescriptor *d, uint64_t maxLength)
{
	return maxLength != 0 && rgfxTextureBytes(rgfxTextureDescriptorFromMTL(d)) > maxLength;
}

namespace {
/// Which copy a Managed texture's CPU reads take.
enum RgfxManagedReads : uint8_t {
	/// Its CPU copy: the host's texture lies over it, or the GPU has memory of its own.
	kRgfxManagedReadsCpuCopy,
	/// The GPU's, on the device: two copies on a GPU that shares the CPU's memory, by the
	/// texture's shape.
	kRgfxManagedReadsGpuCopy,
	/// As the host answers at the first read that needs it, or the first write that waits for the
	/// make (RgfxSerializer::managedTexturePlace).
	kRgfxManagedReadsAsked,
};
} // namespace

@implementation RgfxTexture {
	RgfxTextureDescriptor _desc; // the mapped shape the getters answer from
	uint64_t _gpuAddress;        // the picked GPU address (0 when heap-placed)
	uint64_t _resourceId;        // the picked texture resource id
	// A Managed texture's CPU copy: the Shared buffer over its block, the block's bytes, and
	// their layout. Nil and null for any other texture.
	RgfxBuffer *_managedCpu;
	uint8_t *_managedBytes;
	std::unique_ptr<RgfxManagedLayout> _managedLayout;
	// Which of its two copies a Managed texture's CPU reads take, a RgfxManagedReads
	// (rgfxManagedReadsGpuCopy); read and written with relaxed atomics.
	uint8_t _managedReads;
	// Whether the host may give the texture, a Managed one over its CPU copy, an image of its own
	// at an index of the host's (RGFX_FEATURE_EXT_MANAGED_OWN_COPY); the index its ID answers
	// then, 0 until it is first read; and the object id of the view whose index that is, 0 where
	// it is the texture's (rgfxShaderIndex). The last is written under _shareLock.
	BOOL _mayGetOwnCopy;
	std::atomic<uint64_t> _shaderIndex;
	RgfxObjId _idView;
	// The buffer a texture made over one lies in (kept), its offset and bytes per row, and the
	// guest's creator that made it (an RGFX_TEXTURE_CREATOR_*; 0 for a texture over no buffer).
	id<MTLBuffer> _buffer;
	uint64_t _bufferOffset;
	uint64_t _bufferBytesPerRow;
	uint32_t _creator;
	// What a shader that has only the texture's ID reads of it (gpuResourceID's high half,
	// RgfxTextureWord.hpp), and the swizzle its texels are read through: a view's over its
	// texture's, where `_desc` holds the view's own.
	uint32_t _word;
	uint32_t _readSwizzle;
	// A view's texture (kept), and the level and slice of it the view starts at; nil and 0 for
	// a texture that is no view.
	RgfxTexture *_parent;
	NSUInteger _parentLevel;
	NSUInteger _parentSlice;
	// The descriptor's members the wire's texture descriptor does not carry, answered as made
	// (rgfxTakeDescriptor:): Metal's defaults until then.
	BOOL _allowGPUOptimizedContents;
	MTLTextureCompressionType _compressionType;
	BOOL _framebufferOnly; // the descriptor's private framebufferOnly (RgfxMetalPrivate.h)
	BOOL _isDrawable;      // the descriptor's private isDrawable (RgfxMetalPrivate.h)
	uint64_t _number;      // uniqueIdentifier
	// A shared texture's (sharedTextureWithDescriptor:, textureFromSharedHandle:): the kext's
	// calls, borrowed from the device as the serializer is; its token, made at its first handle,
	// or the handle's for one opened, kept while the texture lives; and whether the kext named the
	// texture by it, under _shareLock once made (a lock of the texture's own, which the first read
	// of a Managed texture's ID takes too: an app may hold the texture's runtime lock,
	// tests/bundle_sync_check.sh). Null and NO for any other texture.
	const RgfxTextureShareLink *_share;
	IOSurfaceRef _shareToken;
	BOOL _shareNamed;
	std::mutex _shareLock;
}

namespace {
// The last uniqueIdentifier a texture took: every texture, a view among them, takes the next as
// it is made.
std::atomic<uint64_t> g_lastTextureNumber{0};
} // namespace

bool rgfxShadersReadBorders(void)
{
	static const bool reads =
	    [NSProcessInfo.processInfo isOperatingSystemAtLeastVersion:NSOperatingSystemVersion{27, 0, 0}];
	return reads;
}

+ (instancetype)managedTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                      region:(RgfxRegion *)region
                                       slabs:(RgfxSlabs *)slabs
                                      device:(id<MTLDevice>)device
                                  serializer:(RgfxSerializer *)serializer
{
	if (descriptor == nil || region == nullptr || serializer == nullptr) {
		return nil;
	}
	RgfxTextureDescriptor desc = rgfxTextureDescriptorFromMTL(descriptor);
	RgfxFormatBlock block = {};
	auto layout = std::make_unique<RgfxManagedLayout>();
	if (!rgfxPixelFormatBlock(desc.pixel_format, &block) || !layout->init(desc, block)) {
		return nil;
	}
	// A new Managed texture reads zero, as Metal's do. Its copy's memory goes back once the host
	// has dropped the copy's buffer, which goes after the texture that holds it (its destroy
	// first).
	RgfxBuffer *cpu = nil;
	uint8_t *bytes = nullptr;
	if (slabs != nullptr) {
		// A Shared buffer of the slabs, zeroed as every new one is.
		cpu = [RgfxBuffer bufferForDeviceWithLength:layout->size()
		                                    options:MTLResourceStorageModeShared
		                                      bytes:nullptr
		                                  maxLength:0
		                                      slabs:slabs
		                                     device:device
		                                 serializer:serializer];
		if (cpu == nil)
			return nil;
		// Read without a message: -contents would park the copy in the caller's autorelease pool
		// (RgfxBufferContents); the texture holds `cpu`.
		bytes = static_cast<uint8_t *>(RgfxBufferContents(cpu));
	} else {
		RgfxRegion::Block copy = region->allocate(layout->size());
		if (!copy.ok) {
			return nil;
		}
		bytes = const_cast<uint8_t *>(copy.ptr);
		std::memset(bytes, 0, layout->size());
		const uint64_t offset = copy.offset;
		cpu = [RgfxBuffer bufferOverHostMemoryWithContents:bytes
		                                      regionOffset:offset
		                                            length:layout->size()
		                                           options:MTLResourceStorageModeShared
		                                       deallocator:^{ region->release(offset); }
		                                            device:device
		                                        serializer:serializer];
		if (cpu == nil) {
			region->release(offset); // no buffer lies over the block
			return nil;
		}
	}
	// Two copies where the host's GPU could not use the copy's rows in place: the host's pick,
	// asked of it at the first CPU read, where it takes the ask (asksManagedPlace), as only it
	// knows what the GPU asks of a linear image.
	const uint32_t flags = block.linear ? RGFX_MANAGED_TEXTURE_LINEAR : 0;
	RgfxCreated created = serializer->createManagedTexture(
	    desc, [cpu rgfxObjId], block.bytes, block.width, block.height, flags,
	    RgfxSerializer::kDefaultAddressAlign, rgfxTextureBytes(desc));
	if (created.resource_id == 0) {
		return nil;
	}
	if (serializer->refused(created))
		return nil; // the device never got it; the copy's buffer goes with `cpu`
	RgfxTexture *t = [[RgfxTexture alloc] initWithObjId:created.obj_id
	                                         gpuAddress:created.gpu_address
	                                         resourceId:created.resource_id
	                                         descriptor:desc
	                                             device:device
	                                         serializer:serializer];
	if (t != nil) {
		t->_managedCpu = cpu;
		t->_managedBytes = bytes;
		t->_managedLayout = std::move(layout);
		const bool shares = [device hasUnifiedMemory];
		const bool mayLieOver = rgfxManagedLiesOverCopy(desc, block);
		t->_managedReads = shares && !mayLieOver                      ? kRgfxManagedReadsGpuCopy
		                   : shares && serializer->asksManagedPlace() ? kRgfxManagedReadsAsked
		                                                              : kRgfxManagedReadsCpuCopy;
		t->_mayGetOwnCopy = t->_managedReads == kRgfxManagedReadsAsked &&
		                    rgfxManagedMayGetOwnCopy(desc);
		[t rgfxTakeDescriptor:descriptor];
	}
	return t;
}

+ (BOOL)rgfxManagedCopyHolds:(MTLTextureDescriptor *)descriptor
{
	if (descriptor == nil)
		return NO;
	RgfxTextureDescriptor desc = rgfxTextureDescriptorFromMTL(descriptor);
	RgfxFormatBlock block = {};
	RgfxManagedLayout layout;
	return rgfxPixelFormatBlock(desc.pixel_format, &block) && layout.init(desc, block);
}

+ (instancetype)textureWithManagedDescriptor:(MTLTextureDescriptor *)descriptor
                                      region:(RgfxRegion *)region
                                       slabs:(RgfxSlabs *)slabs
                                      device:(id<MTLDevice>)device
                                  serializer:(RgfxSerializer *)serializer
                                 copyRefused:(BOOL *)copyRefused
{
	if (copyRefused != nullptr)
		*copyRefused = NO;
	// The format and shape decide, before any memory is asked for: one a CPU copy holds is made
	// with its copy or not at all, as Metal's Managed texture has its copy or is not made.
	if ([RgfxTexture rgfxManagedCopyHolds:descriptor]) {
		RgfxTexture *managed = [RgfxTexture managedTextureWithDescriptor:descriptor
		                                                          region:region
		                                                           slabs:slabs
		                                                          device:device
		                                                      serializer:serializer];
		if (managed == nil && copyRefused != nullptr)
			*copyRefused = YES;
		return managed;
	}
	return [RgfxTexture textureWithDescriptor:descriptor
	                                     heap:RGFX_OBJ_NONE
	                               heapOffset:0
	                                   device:device
	                               serializer:serializer];
}

+ (instancetype)textureWithDescriptor:(MTLTextureDescriptor *)descriptor
                               buffer:(RgfxResource<MTLBuffer> *)buffer
                               offset:(uint64_t)offset
                          bytesPerRow:(uint64_t)bytesPerRow
                               device:(id<MTLDevice>)device
                           serializer:(RgfxSerializer *)serializer
{
	return [self textureWithDescriptor:descriptor
	                            buffer:buffer
	                            offset:offset
	                       bytesPerRow:bytesPerRow
	                           creator:RGFX_TEXTURE_CREATOR_PUBLIC
	                      askedStorage:descriptor.storageMode
	                            device:device
	                        serializer:serializer];
}

+ (instancetype)textureWithDescriptor:(MTLTextureDescriptor *)descriptor
                               buffer:(RgfxResource<MTLBuffer> *)buffer
                               offset:(uint64_t)offset
                          bytesPerRow:(uint64_t)bytesPerRow
                              creator:(uint32_t)creator
                         askedStorage:(MTLStorageMode)askedStorage
                               device:(id<MTLDevice>)device
                           serializer:(RgfxSerializer *)serializer
{
	return [self rgfxTextureWithDescriptor:descriptor
	                                buffer:buffer
	                                offset:offset
	                           bytesPerRow:bytesPerRow
	                                linear:NO
	                         bytesPerImage:0
	                               creator:creator
	                          askedStorage:askedStorage
	                                device:device
	                            serializer:serializer];
}

+ (instancetype)linearTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                     buffer:(RgfxResource<MTLBuffer> *)buffer
                                     offset:(uint64_t)offset
                                bytesPerRow:(uint64_t)bytesPerRow
                              bytesPerImage:(uint64_t)bytesPerImage
                                     device:(id<MTLDevice>)device
                                 serializer:(RgfxSerializer *)serializer
{
	return [self rgfxTextureWithDescriptor:descriptor
	                                buffer:buffer
	                                offset:offset
	                           bytesPerRow:bytesPerRow
	                                linear:YES
	                         bytesPerImage:bytesPerImage
	                               creator:RGFX_TEXTURE_CREATOR_PUBLIC
	                          askedStorage:descriptor.storageMode
	                                device:device
	                            serializer:serializer];
}

// A texture over `buffer`, made by the linear form's message where `linear` says so, which names
// no creator; else by TEXTURE_FROM_BUFFER, which names `creator`, the storage the descriptor
// asked, `askedStorage`, and whether `buffer` is a heap's, where the kext took TEXTURE_CREATOR.
+ (instancetype)rgfxTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                   buffer:(RgfxResource<MTLBuffer> *)buffer
                                   offset:(uint64_t)offset
                              bytesPerRow:(uint64_t)bytesPerRow
                                   linear:(BOOL)linear
                            bytesPerImage:(uint64_t)bytesPerImage
                                  creator:(uint32_t)creator
                             askedStorage:(MTLStorageMode)askedStorage
                                   device:(id<MTLDevice>)device
                               serializer:(RgfxSerializer *)serializer
{
	if (serializer == nullptr || descriptor == nil || buffer == nil) {
		return nil;
	}
	RgfxEndDrawCopies(buffer); // the texture's writes are the buffer's
	RgfxSettleHeap(buffer);    // and the CPU may reach its texels
	RgfxTextureDescriptor desc = rgfxTextureDescriptorFromMTL(descriptor);
	// Over a buffer over the app's own pages, the create returns once the device made the
	// texture, where the kext takes such creates answered: a make over pages may copy their bytes
	// out and back, and the app's writes after the create are its own (RgfxRingWriter::
	// tryPostAnswered). The device answers no create over any other buffer, whose bytes a make may
	// copy the same, the region's memory and a Managed buffer over pages among them: a create over
	// one the CPU writes asks for the texture behind it. A texture buffer's make copies nothing.
	const bool own = [buffer isKindOfClass:[RgfxBuffer class]];
	const bool answered = own && [(RgfxBuffer *)buffer rgfxOverPagesItself];
	const bool asked = own && [(RgfxBuffer *)buffer rgfxAsksOfTextures] &&
	                   descriptor.textureType != MTLTextureTypeTextureBuffer;
	RgfxTextureFromBufferCreator named = {};
	named.creator = creator;
	named.descriptor_storage_mode = static_cast<uint16_t>(askedStorage);
	named.flags = [buffer heap] != nil ? RGFX_TEXTURE_CREATOR_IN_HEAP : 0;
	RgfxCreated created =
	    linear ? serializer->createLinearTextureFromBuffer([buffer rgfxObjId], offset, bytesPerRow,
	                                                       bytesPerImage, desc, answered, asked)
	           : serializer->createTextureFromBuffer([buffer rgfxObjId], offset, bytesPerRow, desc,
	                                                 named, answered, asked);
	if (created.resource_id == 0) {
		return nil; // no id left for it, or asked for and refused by the device
	}
	if (serializer->refused(created))
		return nil; // the device never got it
	// An answered create the device did not carry out (its platform refused the texture): nil,
	// as Metal answers a texture it does not make, logged once. The id's destroy drops what the
	// device keeps of it, and the resource id goes back once that destroy has gone.
	if (answered && created.status == RGFX_STATUS_REFUSED) {
		static std::atomic<bool> logged{false};
		if (!logged.exchange(true)) {
			rgfxLogLine(@"RGFX: a texture over pages buffer 0x%llx (%llu x %llu, format %u, "
			            @"%llu bytes a row) the device refused: answered nil",
			            (unsigned long long)[buffer rgfxObjId], (unsigned long long)desc.width,
			            (unsigned long long)desc.height, (unsigned)desc.pixel_format,
			            (unsigned long long)bytesPerRow);
		}
		const uint64_t resourceId = created.resource_id;
		serializer->destroy(created.obj_id,
		                    [serializer, resourceId] { serializer->releaseResourceId(resourceId); });
		return nil;
	}
	RgfxTexture *t = [[RgfxTexture alloc] initWithObjId:created.obj_id
	                                         gpuAddress:0
	                                         resourceId:created.resource_id
	                                         descriptor:desc
	                                             device:device
	                                         serializer:serializer];
	if (t != nil) {
		t->_buffer = buffer;
		// Its texels are the buffer's bytes: the buffers in flight that name either count for
		// both (RGFX_RESOURCE_SPI's isComplete and waitUntilComplete). Its resource id leaves
		// with the buffer's identity: it owes the buffer's escape note while the buffer does
		// (RgfxEscapes).
		if (RgfxIsResource(buffer)) {
			RgfxResource *under = (RgfxResource *)buffer;
			t->_rgfxInFlightAt = under->_rgfxInFlightAt;
			t->_rgfxEscape = __atomic_load_n(&under->_rgfxEscape, __ATOMIC_RELAXED);
		}
		t->_bufferOffset = offset;
		t->_bufferBytesPerRow = bytesPerRow;
		t->_creator = creator;
		[t rgfxTakeDescriptor:descriptor];
	}
	return t;
}

RGFX_ANSWERS(id<MTLBuffer>, buffer, _parent != nil ? _parent.buffer : _buffer)

// The bytes the texture takes: its buffer's, for one made over a buffer (measured on the M3 Max
// under macOS 27.0.1: a texture of four rows over buffers of 5000, 65536 and 200000 bytes
// answers 5000, 65536 and 212992, each buffer's allocatedSize); none for a Memoryless one made in
// a heap, of either type (measured on the M3 Max under macOS 27.0.1, metal2vulkan's probe
// memoryless_load_heap.m); the size its Automatic heap placed it by, for one made there (measured
// on the M3 Max under macOS 27: a texture's heapTextureSizeAndAlignWithDescriptor: size); else
// every level of every slice and sample, in its format's blocks (0 for a format not sized here).
- (NSUInteger)allocatedSize
{
	if (_parent != nil) {
		return _parent.allocatedSize; // a view takes its texture's memory
	}
	if (_buffer != nil) {
		return _buffer.allocatedSize;
	}
	if (self.storageMode == MTLStorageModeMemoryless && [super heap] != nil) {
		return 0; // it takes none of its heap
	}
	if (self.rgfxHeapRangeSize != 0) {
		return static_cast<NSUInteger>(self.rgfxHeapRangeSize); // its Automatic heap's size of it
	}
	return static_cast<NSUInteger>(rgfxTextureBytes(_desc));
}

RGFX_ANSWERS(NSUInteger, bufferOffset,
             _parent != nil ? _parent.bufferOffset : static_cast<NSUInteger>(_bufferOffset))

- (NSUInteger)bufferBytesPerRow
{
	return _parent != nil ? _parent.bufferBytesPerRow
	                      : static_cast<NSUInteger>(_bufferBytesPerRow);
}

+ (instancetype)textureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                 heap:(RgfxObjId)heap
                           heapOffset:(uint64_t)heapOffset
                               device:(id<MTLDevice>)device
                           serializer:(RgfxSerializer *)serializer
{
	if (serializer == nullptr || descriptor == nil) {
		return nil; // a texture must have a route and a shape
	}
	RgfxTextureDescriptor desc = rgfxTextureDescriptorFromMTL(descriptor);
	RgfxCreated created = serializer->createTexture(desc, heap, heapOffset,
	                                                RgfxSerializer::kDefaultAddressAlign,
	                                                rgfxTextureBytes(desc));
	if (created.resource_id == 0) {
		return nil; // no resource id left, or the host had no memory: Metal's answer to both
	}
	if (serializer->refused(created))
		return nil; // the device never got it
	RgfxTexture *t = [[RgfxTexture alloc] initWithObjId:created.obj_id
	                                        gpuAddress:created.gpu_address
	                                        resourceId:created.resource_id
	                                        descriptor:desc
	                                            device:device
	                                        serializer:serializer];
	[t rgfxTakeDescriptor:descriptor];
	return t;
}

+ (instancetype)sharedTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                     device:(id<MTLDevice>)device
                                 serializer:(RgfxSerializer *)serializer
                                      share:(const RgfxTextureShareLink *)share
{
	if (share == nullptr || serializer == nullptr || descriptor == nil ||
	    descriptor.storageMode != MTLStorageModePrivate)
		return nil;
	RgfxTextureDescriptor desc = rgfxTextureDescriptorFromMTL(descriptor);
	RgfxCreated created = serializer->createSharedTexture(desc, rgfxTextureBytes(desc));
	if (created.resource_id == 0)
		return nil; // no resource id left, or the host had no memory
	if (serializer->refused(created))
		return nil; // the device never got it
	RgfxTexture *t = [[RgfxTexture alloc] initWithObjId:created.obj_id
	                                        gpuAddress:0
	                                        resourceId:created.resource_id
	                                        descriptor:desc
	                                            device:device
	                                        serializer:serializer];
	[t rgfxTakeDescriptor:descriptor];
	if (t != nil)
		t->_share = share;
	return t;
}

+ (instancetype)textureFromSharedHandle:(MTLSharedTextureHandle *)handle
                                 device:(id<MTLDevice>)device
                             serializer:(RgfxSerializer *)serializer
                                  share:(const RgfxTextureShareLink *)share
{
	if (handle == nil || share == nullptr || serializer == nullptr ||
	    ![handle respondsToSelector:@selector(ioSurface)])
		return nil;
	IOSurfaceRef token = [handle ioSurface];
	if (token == nullptr)
		return nil;
	RgfxCreated created = serializer->takeTextureIds();
	if (created.resource_id == 0)
		return nil; // no resource id left
	RgfxTextureDescriptor desc = {};
	const uint32_t status = share->importTexture(share->context, created.obj_id,
	                                             created.resource_id, IOSurfaceGetID(token), &desc);
	if (status != RGFX_STATUS_OK) {
		serializer->refused(created); // nothing was made: the resource id goes back
		return nil;
	}
	RgfxTexture *t = [[RgfxTexture alloc] initWithObjId:created.obj_id
	                                        gpuAddress:0
	                                        resourceId:created.resource_id
	                                        descriptor:desc
	                                            device:device
	                                        serializer:serializer];
	if (t != nil) {
		t->_share = share;
		CFRetain(token);
		t->_shareToken = token;
		t->_shareNamed = YES;
		t.label = handle.label;
	}
	return t;
}

const RgfxTextureShareLink *rgfxOfferedTextureShare(uint64_t kextFeatures,
                                                    const RgfxTextureShareLink *kext)
{
	return (kextFeatures & kRgfxKextFeatureSharedTextures) != 0 ? kext : nullptr;
}

namespace {
// A shared texture's token: an IOSurface of a page that holds no texels, made for `device`. The
// process holds it while the texture or a handle of it lives, and any process the handle reaches
// holds it once NSXPC carries the handle there, which is what lets the kext open the texture for
// it (RgfxSharedTextureNames.hpp in the kext). Its creation properties name the device's
// registryID under kMetalRegistryID: Metal's handle made over a surface (initWithIOSurface:label:)
// answers the device of that ID, there and once NSXPC has carried it to another process, and
// ends the process for a surface that names no device's ID or another's (measured:
// tools/oracle/oracle_shtex.m made, the AMD 5300M under macOS 26.7.1). Null for a device of no
// registryID.
IOSurfaceRef rgfxNewShareToken(id<MTLDevice> device)
{
	const uint64_t registryID = [device respondsToSelector:@selector(registryID)]
	                                ? device.registryID
	                                : 0;
	if (registryID == 0)
		return nullptr;
	NSDictionary *properties = @{
		(id)kIOSurfaceBytesPerElement : @1,
		(id)kIOSurfaceAllocSize : @4096,
		@"kMetalRegistryID" : @(registryID),
	};
	return IOSurfaceCreate((__bridge CFDictionaryRef)properties);
}
} // namespace

// The token the texture's handles carry, named to the kext at the first ask: null where the
// texture is not a shared one, or the token or its name was not made (asked again at the next
// handle).
- (IOSurfaceRef)rgfxShareToken
{
	if (_share == nullptr)
		return nullptr;
	std::lock_guard<std::mutex> hold(_shareLock);
	if (_shareNamed)
		return _shareToken;
	if (_shareToken == nullptr)
		_shareToken = rgfxNewShareToken(self.device);
	if (_shareToken == nullptr)
		return nullptr;
	const uint32_t status =
	    _share->exportTexture(_share->context, self.rgfxObjId, IOSurfaceGetID(_shareToken));
	_shareNamed = status == RGFX_STATUS_OK;
	return _shareNamed ? _shareToken : nullptr;
}

- (instancetype)initWithObjId:(uint64_t)objId
                   gpuAddress:(uint64_t)gpuAddress
                   resourceId:(uint64_t)resourceId
                   descriptor:(const RgfxTextureDescriptor &)desc
                       device:(id<MTLDevice>)device
                   serializer:(RgfxSerializer *)serializer
{
	self = [super initWithObjId:objId device:device serializer:serializer];
	if (self) {
		_desc = desc;
		_gpuAddress = gpuAddress;
		_resourceId = resourceId;
		_readSwizzle = desc.swizzle;
		_word = rgfxTextureWord(desc, desc.swizzle, rgfxShadersReadBorders());
		_allowGPUOptimizedContents = YES;
		_compressionType = MTLTextureCompressionTypeLossless;
		_number = g_lastTextureNumber.fetch_add(1) + 1;
	}
	return self;
}

- (void)rgfxTakeSurfaceFacts:(const RgfxSurfaceFacts &)facts
{
	_word |= rgfxSurfaceWord(_desc.pixel_format, facts);
}

- (void)rgfxTakeDescriptor:(MTLTextureDescriptor *)descriptor
{
	if (descriptor == nil) {
		return;
	}
	_allowGPUOptimizedContents = descriptor.allowGPUOptimizedContents;
	// compressionType reached MTLTextureDescriptor in macOS 12.5; before it, the default lossless
	// (set in init) stands, as the descriptor carries no other value there.
	if ([descriptor respondsToSelector:@selector(compressionType)])
		_compressionType = descriptor.compressionType;
	_framebufferOnly = [descriptor respondsToSelector:@selector(framebufferOnly)] &&
	                   [(id<RgfxMetalTextureDescriptor>)descriptor framebufferOnly];
	_isDrawable = [descriptor respondsToSelector:@selector(isDrawable)] &&
	              [(id<RgfxMetalTextureDescriptor>)descriptor isDrawable];
}

- (void)dealloc
{
	// The host drops the texture as the app lets it go, after any command buffer that names it
	// (each keeps it while it runs), then its id goes back to the process's chunks, once the
	// command buffers committed before are done (RgfxRetireGate), so a texture made with the id
	// later is created on ring 0 after this one's destroy and run by no buffer before it.
	// A texture over a buffer keeps the buffer until then: the host's texture lies in it.
	// A shared texture's token: the handles made of it hold it on their own, and the kext's name
	// of the texture lasts while any process holds it.
	if (_shareToken != nullptr)
		CFRelease(_shareToken);
	RgfxSerializer *serializer = _serializer;
	uint64_t resourceId = _resourceId;
	// The view its ID answers goes first, as a view the app made would.
	if (_idView != 0 && serializer != nullptr) {
		const uint64_t index = _shaderIndex.load(std::memory_order_relaxed);
		serializer->destroy(_idView, [serializer, index] { serializer->releaseResourceId(index); });
	}
	uint64_t address = _gpuAddress; // a device-placed texture's, picked by its create
	// A view keeps its texture until then too, so the host drops the view first.
	id<MTLBuffer> buffer = _buffer;
	RgfxTexture *parent = _parent;
	[self rgfxRetireThen:[serializer, resourceId, address, buffer, parent]() mutable {
		buffer = nil;
		parent = nil;
		if (serializer == nullptr)
			return;
		serializer->releaseResourceId(resourceId);
		serializer->releaseAddress(address);
	}];
}

// --- MTLTexture shape (from the stored descriptor) ---------------------------

RGFX_ANSWERS(MTLTextureType, textureType, static_cast<MTLTextureType>(_desc.texture_type))
// Metal's table of formats has BGRA10_XR, BGR10_XR and their _sRGB twins for Apple families alone,
// which the device does not answer, so MPS ends the process at a texture of one. In an arm64 guest,
// whose apps draw in them, it alone gets another format for them (rgfxFormatForMps), which it can
// use: it reads and writes a texture on the GPU, which converts the values.
- (MTLPixelFormat)pixelFormat
{
	const auto format = static_cast<MTLPixelFormat>(_desc.pixel_format);
#if defined(__arm64__)
	const MTLPixelFormat forMps = rgfxFormatForMps(format);
	if (forMps != format && rgfxCalledByMps(__builtin_return_address(0)))
		return forMps;
#endif
	return format;
}
RGFX_ANSWERS(NSUInteger, width, _desc.width)
RGFX_ANSWERS(NSUInteger, height, _desc.height)
RGFX_ANSWERS(NSUInteger, depth, _desc.depth)

#if defined(__arm64__)
// AppleMetalGLRenderer asks before drawing. Even a mipmapped RGBA8 render target answers NO
// on an Apple GPU (M4 Pro, macOS 27.2.1). An explicit generateMipmapsForTexture: still works.
// Neither x86 Mac's texture answers the selector (tests/protocol_members.txt, %spi-neither).
RGFX_ANSWERS(BOOL, canGenerateMipmapLevels, NO)
#endif

RGFX_ANSWERS(NSUInteger, mipmapLevelCount, _desc.mipmap_level_count)
RGFX_ANSWERS(NSUInteger, arrayLength, _desc.array_length)
RGFX_ANSWERS(NSUInteger, sampleCount, _desc.sample_count)
RGFX_ANSWERS(MTLTextureUsage, usage, static_cast<MTLTextureUsage>(rgfxAnsweredUsage(_desc.usage)))

- (uint32_t)swizzleKey
{
	const MTLTextureSwizzleChannels s = self.swizzle;
	return static_cast<uint32_t>(s.red) | static_cast<uint32_t>(s.green) << 8 |
	       static_cast<uint32_t>(s.blue) << 16 | static_cast<uint32_t>(s.alpha) << 24;
}

- (MTLTextureSwizzleChannels)swizzle
{
	return MTLTextureSwizzleChannelsMake(
	    static_cast<MTLTextureSwizzle>(_desc.swizzle & 0xff),
	    static_cast<MTLTextureSwizzle>((_desc.swizzle >> 8) & 0xff),
	    static_cast<MTLTextureSwizzle>((_desc.swizzle >> 16) & 0xff),
	    static_cast<MTLTextureSwizzle>((_desc.swizzle >> 24) & 0xff));
}

// The index a shader reads the texture at through an argument buffer: the one the host numbered
// the texture by, but for a Managed texture the host may give an image of its own
// (RGFX_FEATURE_EXT_MANAGED_OWN_COPY). That one's image is at an index the bundle is not told, so
// the texture answers the index of a view of it, whole and in its own format, made at the first
// read and kept for the texture's life, as the host keeps the storage under a view where it is.
// The app sees no view: it takes no uniqueIdentifier and answers nothing. With no view made (no
// resource id left, or the ring refused it), the ask of the texture's place keeps it over its CPU
// copy, at its own index. Every read answers the same index.
- (uint64_t)rgfxShaderIndex
{
	if (!_mayGetOwnCopy)
		return _resourceId;
	uint64_t index = _shaderIndex.load(std::memory_order_acquire);
	if (index != 0)
		return index;
	std::lock_guard<std::mutex> hold(_shareLock);
	index = _shaderIndex.load(std::memory_order_relaxed);
	if (index != 0)
		return index;
	RgfxTextureView msg = {};
	msg.parent_obj_id = [self rgfxObjId];
	msg.pixel_format = _desc.pixel_format;
	const RgfxCreated view = _serializer->createTextureView(msg);
	if (view.resource_id != 0 && !_serializer->refused(view)) {
		_idView = view.obj_id;
		index = view.resource_id;
	} else {
		[self rgfxManagedReadsGpuCopy];
		index = _resourceId;
	}
	_shaderIndex.store(index, std::memory_order_release);
	return index;
}

// The index the host knows the texture by (rgfxShaderIndex), and above it what a shader that reads
// the texture through an argument buffer takes of its format and swizzle, 0 where it needs none
// (RgfxTextureWord.hpp).
- (MTLResourceID)gpuResourceID
{
	RgfxEscapes(self, RGFX_BUFFER_ESCAPED_RESOURCE_ID);
	MTLResourceID rid;
	const uint64_t index = [self rgfxShaderIndex];
	rid._impl = index == 0 ? 0 : static_cast<uint64_t>(_word) << 32 | index;
	return rid;
}

// A texture or view over a no-copy buffer the note covers: the buffer's note, which its own
// texture's (a view's) or its buffer's lock serialises; the texture's flag clears, by a release
// store, only once the buffer's note has gone.
- (BOOL)rgfxNoteEscape:(uint32_t)kind
{
	RgfxResource *under = _parent;
	if (under == nil && RgfxIsResource(_buffer))
		under = (RgfxResource *)_buffer;
	if (under != nil && ![under rgfxNoteEscape:kind])
		return NO;
	__atomic_store_n(&_rgfxEscape, 0, __ATOMIC_RELEASE);
	return YES;
}

// --- MTLResource (decoded from the descriptor's resource options) -------------

// The texture's options as Metal answers them (measured on the M3 Max under macOS 27): those its
// descriptor asked, a Default hazard tracking mode resolved to Tracked (0x220 for Private, 0x210
// for Managed); a heap's texture answers the heap's (0x120 in a Private heap), one over a buffer
// the buffer's, whatever its descriptor asked, and a view its texture's.
- (MTLResourceOptions)resourceOptions
{
	if (_parent != nil) {
		return _parent.resourceOptions;
	}
	if (_buffer != nil) {
		return _buffer.resourceOptions;
	}
	id<MTLHeap> heap = [super heap];
	return heap != nil ? heap.resourceOptions
	                   : RgfxResolveHazardTracking(static_cast<MTLResourceOptions>(_desc.options),
	                                               MTLResourceHazardTrackingModeTracked);
}

// The options it was made with: its descriptor's as asked (0x20 for Private, 0x100 for Shared
// Untracked); its heap's for a heap's texture, as resourceOptions; its buffer's for one over a
// buffer, and its texture's for a view.
- (MTLResourceOptions)unfilteredResourceOptions
{
	if (_parent != nil) {
		return [_parent unfilteredResourceOptions];
	}
	if (_buffer != nil) {
		return [(id<RgfxMetalBufferInternals>)_buffer unfilteredResourceOptions];
	}
	id<MTLHeap> heap = [super heap];
	return heap != nil ? heap.resourceOptions : static_cast<MTLResourceOptions>(_desc.options);
}

- (MTLStorageMode)storageMode
{
	return static_cast<MTLStorageMode>((_desc.options & MTLResourceStorageModeMask) >>
	                                   MTLResourceStorageModeShift);
}

- (MTLCPUCacheMode)cpuCacheMode
{
	return static_cast<MTLCPUCacheMode>((_desc.options & MTLResourceCPUCacheModeMask) >>
	                                    MTLResourceCPUCacheModeShift);
}

- (MTLHazardTrackingMode)hazardTrackingMode
{
	return static_cast<MTLHazardTrackingMode>((self.resourceOptions &
	                                           MTLResourceHazardTrackingModeMask) >>
	                                          MTLResourceHazardTrackingModeShift);
}

// --- views ---------------------------------------------------------------------
// A view is a texture of its own id and resource id over its texture's texels
// (RGFX_CMD_TEXTURE_VIEW), which it keeps. It answers its own format, type, levels, slices
// and swizzle, and its texture's memory: the texture's buffer, IOSurface, heap, offset,
// aliasing and size, as Metal's views do (measured on the M3 Max under macOS 27.0.1). Its
// CPU copies are its texture's, at the view's levels and slices of it.
//
// Metal ends the process at a view it does not make (a failed assertion: levels or slices
// outside the texture, a type of another family, a format of another class), and answers nil
// for one in no format, and for any of a Memoryless texture, on the M3 Max. The bundle ends the process where the AMD 5300M and the
// Intel 630 measurably do, and on an Apple GPU where the M3 Max does (rgfxEndAtViewMetalEnds),
// and answers nil, sending nothing, for the
// others it can tell from the texture (rgfxView...); the host refuses any other its platform does
// not make. A view of a range of more than one slice of a 2D array over a buffer (the linear
// form's) ends the process too, as Metal asserts at it on the M3 Max and an M4, plain and
// validated (`sliceRange.length == 1`: read from metal2vulkan's REFUSALS.md at 1366be1718,
// measured there), where neither x86 Mac makes such an array; and so does one of every slice,
// named by its pixel format alone, in its own format or another, as the M3 Max asserts there
// (oracle_aborts array.view.*, dgpu-oracle.md Q52), which the host's platform would end the
// host's process at.

- (nullable id<MTLTexture>)rgfxViewInFormat:(MTLPixelFormat)format
                                       type:(MTLTextureType)type
                                     levels:(NSRange)levels
                                     slices:(NSRange)slices
                                    swizzle:(MTLTextureSwizzleChannels)swizzle
                                      flags:(uint32_t)flags
{
	if (_serializer == nullptr) {
		return nil;
	}
	const bool subrange = (flags & RGFX_TEXTURE_VIEW_SUBRANGE) != 0;
	const bool swizzled = (flags & RGFX_TEXTURE_VIEW_SWIZZLE) != 0;
	const MTLTextureType parentType = self.textureType;
	const uint64_t parentLevels = self.mipmapLevelCount;
	const uint64_t parentSlices = rgfxSlicesOf(parentType, self.arrayLength);
	rgfxEndAtViewMetalEnds(self.pixelFormat, parentType, parentLevels, parentSlices, format, type,
	                       levels, slices, subrange, self.device);
	if ((subrange ? slices.length : parentSlices) > 1 && self.buffer != nil)
		RgfxMetalAssertionFailed("newTextureView", @"sliceRange.length == 1");
	RgfxViewRefusal refusal = kViews;
	if (self.storageMode == MTLStorageModeMemoryless) {
		refusal = kMemoryless;
	} else if (format == MTLPixelFormatInvalid) {
		refusal = kNoFormat;
	} else if (!rgfxViewFormatsMayMatch(self.pixelFormat, format)) {
		refusal = kFormatClass;
	} else if (subrange && (levels.length == 0 || levels.location >= parentLevels ||
	                        levels.length > parentLevels - levels.location)) {
		refusal = kLevels;
	} else if (subrange && (slices.length == 0 || slices.location >= parentSlices ||
	                        slices.length > parentSlices - slices.location)) {
		refusal = kSlices;
	} else if (subrange &&
	           (rgfxViewFamily(type) == 0 || rgfxViewFamily(type) != rgfxViewFamily(parentType))) {
		refusal = kTypeFamily;
	} else if (subrange && !rgfxViewTakesSlices(type, slices.length)) {
		refusal = kSliceCount;
	}
	if (refusal != kViews) {
		static std::atomic<bool> logged[kViews];
		static NSString *const what[kViews] = {
		    @"of its Memoryless texels", @"in no pixel format",
		    @"in a pixel format of another class",
		    @"of levels outside it", @"of slices outside it", @"of a type of another family",
		    @"of a slice count its type does not take"};
		if (!logged[refusal].exchange(true)) {
			rgfxLogLine(@"RGFX: a view of texture 0x%llx (format %lu, type %lu) %@ (format %lu, type "
			            @"%lu): answered nil",
			            (unsigned long long)[self rgfxObjId], (unsigned long)self.pixelFormat,
			            (unsigned long)parentType, what[refusal], (unsigned long)format,
			            (unsigned long)type);
		}
		return nil;
	}

	// The view's shape: its texture's, from the view's first level, of the view's type, levels
	// and slices where it names them, and of its swizzle where it names one.
	const uint64_t base = subrange ? levels.location : 0;
	RgfxTextureDescriptor desc = {};
	desc.pixel_format = static_cast<uint32_t>(format);
	desc.texture_type = static_cast<uint32_t>(subrange ? type : parentType);
	desc.width = static_cast<uint32_t>(std::max<uint64_t>(1, self.width >> base));
	desc.height = static_cast<uint32_t>(std::max<uint64_t>(1, self.height >> base));
	desc.depth = static_cast<uint32_t>(std::max<uint64_t>(1, self.depth >> base));
	desc.mipmap_level_count = static_cast<uint32_t>(subrange ? levels.length : parentLevels);
	desc.array_length =
	    static_cast<uint32_t>(subrange ? rgfxArrayLengthOf(type, slices.length) : self.arrayLength);
	desc.sample_count = static_cast<uint32_t>(self.sampleCount);
	// The texture's usage as its descriptor gave it, 0 included, so the view's wire usage is
	// its texture's; a swizzled view keeps part of what the texture answers.
	uint64_t usage = _desc.usage;
	uint32_t packed = rgfxPackSwizzle(self.swizzle);
	if (swizzled) {
		packed = rgfxPackSwizzle(swizzle);
		if (packed != kRgfxDefaultSwizzle) {
			usage = rgfxAnsweredUsage(usage) & kRgfxSwizzledViewUsage;
		}
	}
	desc.usage = static_cast<uint32_t>(usage);
	desc.options = static_cast<uint32_t>(self.resourceOptions);
	desc.swizzle = packed;

	RgfxTextureView msg = {};
	msg.parent_obj_id = [self rgfxObjId];
	msg.pixel_format = static_cast<uint32_t>(format);
	msg.flags = flags;
	if (subrange) {
		msg.texture_type = static_cast<uint32_t>(type);
		msg.level_start = static_cast<uint32_t>(levels.location);
		msg.level_count = static_cast<uint32_t>(levels.length);
		msg.slice_start = static_cast<uint32_t>(slices.location);
		msg.slice_count = static_cast<uint32_t>(slices.length);
	}
	if (swizzled) {
		msg.swizzle = packed;
	}
	RgfxCreated created = _serializer->createTextureView(msg);
	if (created.resource_id == 0) {
		return nil; // no resource id left, as for any texture
	}
	if (_serializer->refused(created))
		return nil; // the device never got it
	RgfxTexture *view = [[RgfxTexture alloc] initWithObjId:created.obj_id
	                                            gpuAddress:0
	                                            resourceId:created.resource_id
	                                            descriptor:desc
	                                                device:self.device
	                                            serializer:_serializer];
	if (view != nil) {
		view->_parent = self;
		// It reads its texels through its swizzle over its texture's, which a view that names
		// none keeps.
		view->_readSwizzle = swizzled ? rgfxSwizzleOver(packed, _readSwizzle) : _readSwizzle;
		view->_word = rgfxTextureWord(desc, view->_readSwizzle, rgfxShadersReadBorders());
		// Its texels are its texture's: the buffers in flight that name either count for both
		// (RGFX_RESOURCE_SPI's isComplete and waitUntilComplete).
		view->_rgfxInFlightAt = _rgfxInFlightAt;
		// A view of a texture over a buffer owes the buffer's escape note while it does.
		view->_rgfxEscape = __atomic_load_n(&_rgfxEscape, __ATOMIC_RELAXED);
		// A view of a texture over an IOSurface writes and reads the surface's texels.
		view->_rgfxSurfaceRoot = _rgfxSurfaceRoot;
		// A view of a texture passes draw to another in place of (RgfxHiddenSurfaceTexture) is
		// drawn to as the same view of that one; none is made where that view is not.
		if (_rgfxDrawnTo != nil) {
			RgfxTexture *drawn = (RgfxTexture *)_rgfxDrawnTo;
			view->_rgfxDrawnTo = (RgfxResource *)[drawn rgfxViewInFormat:format
			                                                        type:type
			                                                      levels:levels
			                                                      slices:slices
			                                                     swizzle:swizzle
			                                                       flags:flags];
			if (view->_rgfxDrawnTo == nil)
				return nil;
		}
		view->_parentLevel = static_cast<NSUInteger>(base);
		view->_parentSlice = subrange ? slices.location : 0;
		// The view's storage is its texture's, and so are its layout's choices.
		view->_allowGPUOptimizedContents = _allowGPUOptimizedContents;
		view->_compressionType = _compressionType;
		view->_framebufferOnly = _framebufferOnly;
		// A view of a drawable's texture is a drawable's, as Metal's are (isDrawable).
		view->_isDrawable = _isDrawable;
	}
	return view;
}

- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat
{
	return [self rgfxViewInFormat:pixelFormat
	                         type:self.textureType
	                       levels:NSMakeRange(0, 0)
	                       slices:NSMakeRange(0, 0)
	                      swizzle:MTLTextureSwizzleChannelsDefault
	                        flags:0];
}

- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat
                                    textureType:(MTLTextureType)textureType
                                         levels:(NSRange)levelRange
                                         slices:(NSRange)sliceRange
{
	return [self rgfxViewInFormat:pixelFormat
	                         type:textureType
	                       levels:levelRange
	                       slices:sliceRange
	                      swizzle:MTLTextureSwizzleChannelsDefault
	                        flags:RGFX_TEXTURE_VIEW_SUBRANGE];
}

- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat
                                    textureType:(MTLTextureType)textureType
                                         levels:(NSRange)levelRange
                                         slices:(NSRange)sliceRange
                                        swizzle:(MTLTextureSwizzleChannels)swizzle
{
	return [self rgfxViewInFormat:pixelFormat
	                         type:textureType
	                       levels:levelRange
	                       slices:sliceRange
	                      swizzle:swizzle
	                        flags:RGFX_TEXTURE_VIEW_SUBRANGE | RGFX_TEXTURE_VIEW_SWIZZLE];
}

// The descriptor names every field of the longest form, so it is made as that form. The wire
// carries no lowest level of detail, which macOS 27's descriptors add (minLOD): a view of
// another than the default 0 is answered nil, logged once, rather than made without it.
- (id<MTLTexture>)newTextureViewWithDescriptor:(MTLTextureViewDescriptor *)descriptor
{
	if (descriptor == nil) {
		return nil;
	}
	if ([descriptor respondsToSelector:@selector(minLOD)] && descriptor.minLOD != 0.0f) {
		static std::atomic<bool> logged{false};
		if (!logged.exchange(true)) {
			rgfxLogLine(@"RGFX: a view of texture 0x%llx with a lowest level of detail of %f: answered "
			            @"nil (the device carries none)",
			            (unsigned long long)[self rgfxObjId], descriptor.minLOD);
		}
		return nil;
	}
	return [self rgfxViewInFormat:descriptor.pixelFormat
	                         type:descriptor.textureType
	                       levels:descriptor.levelRange
	                       slices:descriptor.sliceRange
	                      swizzle:descriptor.swizzle
	                        flags:RGFX_TEXTURE_VIEW_SUBRANGE | RGFX_TEXTURE_VIEW_SWIZZLE];
}

// Every texture, a view among them, keeps the default lowest level of detail
// (newTextureViewWithDescriptor:).
RGFX_ANSWERS(float, minLOD, 0.0f)
RGFX_ANSWERS(NSUInteger, parentRelativeLevel, _parentLevel)
RGFX_ANSWERS(NSUInteger, parentRelativeSlice, _parentSlice)

// A view's memory is its texture's: the heap it lies in, at its offset, aliased with it. Making
// a view aliasable changes nothing, and its purgeable state stays NonVolatile and leaves its
// texture's as it was (measured on the M3 Max under macOS 27.0.1). A texture over a buffer lies
// in the buffer's memory alike: the buffer's heap at the buffer's offset, aliasable as the buffer
// is, and its purgeable state stays NonVolatile, whatever the buffer's (measured on the M3 Max
// under macOS 27).
- (id<MTLHeap>)heap
{
	if (_parent != nil) {
		return _parent.heap;
	}
	return _buffer != nil ? _buffer.heap : [super heap];
}

- (NSUInteger)heapOffset
{
	if (_parent != nil) {
		return _parent.heapOffset;
	}
	return _buffer != nil ? _buffer.heapOffset : [super heapOffset];
}

- (BOOL)isAliasable
{
	if (_parent != nil) {
		return _parent.isAliasable;
	}
	return _buffer != nil ? _buffer.isAliasable : [super isAliasable];
}

- (void)makeAliasable
{
	if (_parent == nil) {
		[super makeAliasable];
	}
}

- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state
{
	if (_parent != nil || _buffer != nil) {
		return MTLPurgeableStateNonVolatile;
	}
	return [super setPurgeableState:state];
}

// The allocation a view lies in is its texture's, and one over a buffer the buffer's (measured on
// the M3 Max under macOS 27), and so are the bytes it meets another resource over.
- (uint64_t)rgfxAllocationId
{
	if (_parent != nil) {
		return _parent.rgfxAllocationId;
	}
	return _buffer != nil ? static_cast<RgfxResource *>(_buffer).rgfxAllocationId
	                      : [super rgfxAllocationId];
}

- (id<MTLHeap>)rgfxSpanOffset:(uint64_t *)offset size:(uint64_t *)size
{
	if (_parent != nil) {
		return [_parent rgfxSpanOffset:offset size:size];
	}
	return _buffer != nil ? [static_cast<RgfxResource *>(_buffer) rgfxSpanOffset:offset size:size]
	                      : [super rgfxSpanOffset:offset size:size];
}

// Whether `level` and `slice` are the view's, for a CPU copy through it.
- (BOOL)rgfxViewHoldsLevel:(NSUInteger)level slice:(NSUInteger)slice
{
	return level < _desc.mipmap_level_count &&
	       slice < rgfxSlicesOf(static_cast<MTLTextureType>(_desc.texture_type), _desc.array_length);
}

// --- CPU access ----------------------------------------------------------------
//
// Each form dispatches on the texture's storage: a Managed texture with a CPU copy reads and
// writes the copy (rgfxManaged...), with no round trip, but for the reads of one the host keeps
// in two copies on a GPU that shares the CPU's memory; any other is copied on the device
// (rgfxCopyRegion:, below), or refused where the CPU cannot reach it.

/// The bytes of the texels of `region` of `level` and `slice` in the CPU copy, copied to or from
/// `pixels` (each row `bytesPerRow`, each image `bytesPerImage` apart), as `toCopy` says. False
/// for a texture with no CPU copy; a region the layout does not hold copies nothing.
- (BOOL)rgfxManagedCopy:(MTLRegion)region
                  level:(NSUInteger)level
                  slice:(NSUInteger)slice
                 pixels:(uint8_t *)pixels
            bytesPerRow:(NSUInteger)bytesPerRow
          bytesPerImage:(NSUInteger)bytesPerImage
                 toCopy:(BOOL)toCopy
                 offset:(uint64_t *)offset
{
	if (_managedLayout == nullptr) {
		return NO;
	}
	const RgfxManagedLayout &layout = *_managedLayout;
	const uint64_t origin[3] = {region.origin.x, region.origin.y, region.origin.z};
	const uint64_t size[3] = {region.size.width, region.size.height, region.size.depth};
	*offset = UINT64_MAX;
	uint64_t at = 0;
	if (pixels == nullptr || level > UINT32_MAX ||
	    !layout.region(static_cast<uint32_t>(level), slice, origin, size, &at)) {
		return YES;
	}
	const RgfxManagedLevel &lv = layout.level(static_cast<uint32_t>(level));
	const uint64_t rowBytes = layout.rowBytes(size[0]);
	const uint64_t rows = layout.rows(size[1]);
	for (uint64_t z = 0; z < size[2]; z++) {
		for (uint64_t r = 0; r < rows; r++) {
			uint8_t *copy = _managedBytes + at + z * lv.bytesPerImage + r * lv.bytesPerRow;
			uint8_t *app = pixels + z * bytesPerImage + r * bytesPerRow;
			if (toCopy) {
				std::memcpy(copy, app, rowBytes);
			} else {
				std::memcpy(app, copy, rowBytes);
			}
		}
	}
	*offset = at;
	return YES;
}

/// replaceRegion: of a Managed texture: the CPU copy written, and the host told the region. False
/// for a texture with no CPU copy. Where the host may lay the texture over the copy and its make may
/// copy those bytes out and back (RgfxRingWriter::answers), the first write asks the host its place
/// first, which it answers once it made the texture, so that no write falls in between.
- (BOOL)rgfxManagedReplaceRegion:(MTLRegion)region
                           level:(NSUInteger)level
                           slice:(NSUInteger)slice
                           bytes:(const void *)bytes
                     bytesPerRow:(NSUInteger)bytesPerRow
                   bytesPerImage:(NSUInteger)bytesPerImage
{
	uint64_t at = 0;
	if (_managedBytes != nullptr && _serializer != nullptr && _serializer->makesMayCopyBack())
		(void)[self rgfxManagedReadsGpuCopy];
	if (![self rgfxManagedCopy:region
	                     level:level
	                     slice:slice
	                    pixels:static_cast<uint8_t *>(const_cast<void *>(bytes))
	               bytesPerRow:bytesPerRow
	             bytesPerImage:bytesPerImage
	                    toCopy:YES
	                    offset:&at]) {
		return NO;
	}
	if (at != UINT64_MAX && _serializer != nullptr) {
		const uint32_t origin[3] = {static_cast<uint32_t>(region.origin.x),
		                            static_cast<uint32_t>(region.origin.y),
		                            static_cast<uint32_t>(region.origin.z)};
		const uint32_t size[3] = {static_cast<uint32_t>(region.size.width),
		                          static_cast<uint32_t>(region.size.height),
		                          static_cast<uint32_t>(region.size.depth)};
		_serializer->textureReplaceRegion([self rgfxObjId], static_cast<uint32_t>(level),
		                                  static_cast<uint32_t>(slice), origin, size);
	}
	return YES;
}

/// Whether a Managed texture's CPU reads take the GPU's copy, on the device (RgfxManagedReads),
/// asked of the host where it picks and the texture has not asked yet: the first read asks, or the
/// first replaceRegion: where a make may copy the bytes back (rgfxManagedReplaceRegion:), and the
/// answer is the texture's for its life, a guest resumed from its disk included, as the host keeps
/// its pick. A read on another thread meanwhile asks too, and is answered the same. No answer reads
/// the GPU's copy, which holds the texels either way, and the next read asks again.
- (BOOL)rgfxManagedReadsGpuCopy
{
	const uint8_t reads = __atomic_load_n(&_managedReads, __ATOMIC_RELAXED);
	if (reads != kRgfxManagedReadsAsked) {
		return reads == kRgfxManagedReadsGpuCopy;
	}
	bool over = false;
	if (_serializer != nullptr && _serializer->managedTexturePlace([self rgfxObjId], &over)) {
		__atomic_store_n(&_managedReads,
		                 over ? kRgfxManagedReadsCpuCopy : kRgfxManagedReadsGpuCopy,
		                 __ATOMIC_RELAXED);
	}
	return !over;
}

/// getBytes: of a Managed texture: the CPU copy read, as the GPU left it at the last
/// synchronize the process waited for. False for a texture with no CPU copy, and for one the host
/// keeps in two copies on a GPU that shares the CPU's memory (rgfxManagedReadsGpuCopy), whose read
/// goes to the GPU's copy on the device: there Metal's CPU reads of a Managed texture see the
/// GPU's writes with no synchronize (the Intel 630 and the M3, docs/graphics-kext/dgpu-oracle.md
/// Q2), and its replaceRegion: reaches that copy before any later command buffer.
- (BOOL)rgfxManagedGetBytes:(void *)bytes
                bytesPerRow:(NSUInteger)bytesPerRow
              bytesPerImage:(NSUInteger)bytesPerImage
                 fromRegion:(MTLRegion)region
                      level:(NSUInteger)level
                      slice:(NSUInteger)slice
{
	if (_managedBytes == nullptr || [self rgfxManagedReadsGpuCopy]) {
		return NO;
	}
	uint64_t at = 0;
	return [self rgfxManagedCopy:region
	                       level:level
	                       slice:slice
	                      pixels:static_cast<uint8_t *>(bytes)
	                 bytesPerRow:bytesPerRow
	               bytesPerImage:bytesPerImage
	                      toCopy:NO
	                      offset:&at];
}

- (void)replaceRegion:(MTLRegion)region
          mipmapLevel:(NSUInteger)level
                slice:(NSUInteger)slice
            withBytes:(const void *)pixelBytes
          bytesPerRow:(NSUInteger)bytesPerRow
        bytesPerImage:(NSUInteger)bytesPerImage
{
	if (_parent != nil) {
		if (![self rgfxViewHoldsLevel:level slice:slice]) {
			static std::atomic<bool> logged{false};
			rgfxNoteCopyRefused(logged, @"replaceRegion: of a level or slice the view lacks", self);
			return;
		}
		[_parent replaceRegion:region
		           mipmapLevel:level + _parentLevel
		                 slice:slice + _parentSlice
		             withBytes:pixelBytes
		           bytesPerRow:bytesPerRow
		         bytesPerImage:bytesPerImage];
		return;
	}
	if ([self rgfxManagedReplaceRegion:region
	                             level:level
	                             slice:slice
	                             bytes:pixelBytes
	                       bytesPerRow:bytesPerRow
	                     bytesPerImage:bytesPerImage]) {
		// The rows a getBytes: read ahead are older than these (RgfxReadAhead.hpp).
		if (std::shared_ptr<RgfxTextureUploads> uploads = rgfxTextureUploads(self.device))
			uploads->readAhead().wrote();
		return;
	}
	switch (self.storageMode) {
	case MTLStorageModePrivate:
	case MTLStorageModeMemoryless: {
		static std::atomic<bool> logged{false};
		rgfxNoteCopyRefused(logged, @"replaceRegion: of a texture the CPU cannot reach", self);
		return;
	}
	default:
		[self rgfxCopyRegion:region
		         mipmapLevel:level
		               slice:slice
		               bytes:const_cast<void *>(pixelBytes)
		         bytesPerRow:bytesPerRow
		       bytesPerImage:bytesPerImage
		             toBytes:NO];
		return;
	}
}

- (void)replaceRegion:(MTLRegion)region
          mipmapLevel:(NSUInteger)level
            withBytes:(const void *)pixelBytes
          bytesPerRow:(NSUInteger)bytesPerRow
{
	[self replaceRegion:region
	        mipmapLevel:level
	              slice:0
	          withBytes:pixelBytes
	        bytesPerRow:bytesPerRow
	      bytesPerImage:0];
}

- (void)getBytes:(void *)pixelBytes
      bytesPerRow:(NSUInteger)bytesPerRow
    bytesPerImage:(NSUInteger)bytesPerImage
       fromRegion:(MTLRegion)region
      mipmapLevel:(NSUInteger)level
            slice:(NSUInteger)slice
{
	if (_parent != nil) {
		if (![self rgfxViewHoldsLevel:level slice:slice]) {
			static std::atomic<bool> logged{false};
			rgfxNoteCopyRefused(logged, @"getBytes: of a level or slice the view lacks", self);
			return;
		}
		[_parent getBytes:pixelBytes
		      bytesPerRow:bytesPerRow
		    bytesPerImage:bytesPerImage
		       fromRegion:region
		      mipmapLevel:level + _parentLevel
		            slice:slice + _parentSlice];
		return;
	}
	if ([self rgfxManagedGetBytes:pixelBytes
	                  bytesPerRow:bytesPerRow
	                bytesPerImage:bytesPerImage
	                   fromRegion:region
	                        level:level
	                        slice:slice]) {
		return;
	}
	switch (self.storageMode) {
	case MTLStorageModePrivate:
	case MTLStorageModeMemoryless: {
		static std::atomic<bool> logged{false};
		rgfxNoteCopyRefused(logged, @"getBytes: of a texture the CPU cannot reach", self);
		return;
	}
	default:
		[self rgfxCopyRegion:region
		         mipmapLevel:level
		               slice:slice
		               bytes:pixelBytes
		         bytesPerRow:bytesPerRow
		       bytesPerImage:bytesPerImage
		             toBytes:YES];
		return;
	}
}

- (void)getBytes:(void *)pixelBytes
     bytesPerRow:(NSUInteger)bytesPerRow
      fromRegion:(MTLRegion)region
     mipmapLevel:(NSUInteger)level
{
	[self getBytes:pixelBytes
	      bytesPerRow:bytesPerRow
	    bytesPerImage:0
	       fromRegion:region
	      mipmapLevel:level
	            slice:0];
}

RGFX_ANSWERS(id<MTLTexture>, parentTexture, _parent)
RGFX_ANSWERS(IOSurfaceRef, iosurface, _parent != nil ? _parent.iosurface : nullptr)

// A texture over an IOSurface goes from the host at once: a present of the surface shows the newest
// live texture the host names it by, waiting for its destroy. The host names none by a view of one,
// so a view's destroy is held to go with others, as its create is, before its texture's.
RGFX_ANSWERS(BOOL, rgfxDestroysAtOnce, _parent == nil && self.iosurface != nullptr)
RGFX_ANSWERS(NSUInteger, iosurfacePlane, _parent != nil ? _parent.iosurfacePlane : 0)

// A CAMetalLayer's drawable answers the layer's framebufferOnly, which the layer sets on the
// texture's descriptor; any other texture NO.
RGFX_ANSWERS(BOOL, isFramebufferOnly, _framebufferOnly)

// --- the CPU's copies of a texture with no CPU copy of its own ----------------------
// Private and Memoryless textures give the CPU no access. One made over a buffer is copied in
// the buffer's bytes, where its rows lie; any other (a Shared texture, or a Managed one with no
// CPU copy) is copied through a staging buffer of the region's rows, by a blit. A read waits for
// it, so the bytes are the GPU's, and one that goes on where the last ended reads the rows after
// it too, for the calls that ask them next (RgfxReadAhead.hpp); a write's is waited for by the command buffers after it
// (rgfxUploadRegion:), so the GPU's later work sees what was written.
//
// The bytes of a texture over a buffer past the buffer's length are copied so too: the host's
// platform keeps them in a tail of the texture's own, which every GPU path reads and writes
// (metal2vulkan's runtime), and the guest's memory past the buffer is another
// allocation's, or none. Metal's CPU and GPU paths agree on those bytes inside the buffer's
// allocation, the length rounded up to its pages (the Intel 630 and the AMD 5300M under macOS
// 26.7.1, 4 KiB pages) or to the M3 Max's 16 KiB granule, a small buffer's 128 KiB pool, or a
// heap's size (macOS 27.0.1): getBytes: reads what a kernel or a blit wrote there, and a kernel
// reads what replaceRegion: wrote. Past the allocation the x86 Macs' paths part: the CPU's
// reach the next allocation of the process's memory, or fault at a mapping's end, while the
// GPU's reach memory of their own (zero or older words on the AMD, a page every process shares
// on the Intel), and the AMD's blits of a 2D texture there fail (`oracle_pastlen DEVICE paths`,
// docs/graphics-kext/dgpu-oracle.md, Q11). The device keeps the M3's one memory everywhere past
// the length, at the cost of a blit the call waits for, for the bytes past the length alone.
// A no-copy buffer's bytes past its length are the app's own memory, which Metal's CPU paths
// reach in place on all three, each dying of SIGBUS where the app's mapping ends: the bundle
// copies them in place too, so a copy past the mapping's end faults as Metal's does, while the
// GPU's paths there use the host's tail.
//
// Over a Managed buffer, Metal's replaceRegion: reaches the GPU's next read of the texture with
// no didModifyRange: of the app's (measured on the AMD 5300M, whose Managed buffers are two
// copies, under macOS 26.7.1: `oracle_storage AMD lintex managed`), so a write there tells the
// host the rows' span, as the buffer's didModifyRange: would. The AMD uploads the whole buffer
// at a replaceRegion: of a corner, bytes the CPU wrote with no call among them; here the host is
// told the rows' span, as a didModifyRange: tells it its range (docs/graphics-kext/
// dgpu-oracle.md, Q2 and Q3).

// The bytes from one slice of a texture over a buffer to the next in the buffer: its rows'
// bytes, rounded up to 128 bytes. The host's linear form lays out a 2D array's slices so, whatever
// the bytesPerImage asked, as Metal's does (measured on the M3 Max under macOS 27.0.1,
// `oracle_storage Apple linarray spi`: the CPU's replaceRegion: and getBytes: and the GPU's
// reads put slices of 48 bytes of rows 128 bytes apart, and of 768 bytes 768 apart, with a
// bytesPerImage of 0, the rows' bytes or 1024; metal2vulkan's runtime lays them out the same).
// The AMD 5300M and the Intel 630 end the process at such an array (dgpu-oracle.md, Q11). Every
// other texture over a buffer the bundle makes has one slice.
- (uint64_t)rgfxBufferSlicePitch
{
	const RgfxBlockShape b = rgfxBlockShapeOf(self.pixelFormat);
	const uint64_t rows = (std::max<uint64_t>(1, _desc.height) + b.height - 1) / b.height;
	return (_bufferBytesPerRow * rows + 127) / 128 * 128;
}

// rgfxCopyRegionByBlit:'s copy where the Shared pool refused its staging buffer of `staging`
// bytes: through `device`'s reserve (RgfxCopyReserving), held for the whole call, in slices of at
// most its size, one image at a time, each the most whole rows of blocks it holds, or, where one
// row is more than it holds, the most whole blocks of a row; each slice a blit on `queue` the
// call waits for before the next, so one is in flight at a time and the bytes arrive in the
// order the caller's rows give them. No slice takes memory: the reserve was made as the device
// started (RgfxCopyReserve). Slow only there: a commit and a wait a slice. NO where a slice's
// command buffer is not made or the device fails its blit, logged once, as the one blit's are.
- (BOOL)rgfxCopyRegionInSlices:(MTLRegion)region
                   mipmapLevel:(NSUInteger)level
                         slice:(NSUInteger)slice
                         shape:(RgfxCopyShape)shape
                         bytes:(uint8_t *)caller
                   bytesPerRow:(uint64_t)bytesPerRow
                    imageBytes:(uint64_t)imageBytes
                       toBytes:(BOOL)toBytes
                       staging:(uint64_t)staging
                        device:(id<RgfxCopyReserving>)device
                         queue:(id<MTLCommandQueue>)queue
{
	const RgfxBlockShape b = rgfxBlockShapeOf(self.pixelFormat);
	const uint64_t rowBlocks = shape.rowBytes / b.bytes;
	enum Failed { kNone, kNoCommandBuffer, kBlitFailed };
	auto copySlices = [&](id<MTLBuffer> reserve, uint8_t *held, uint64_t size) -> Failed {
		// The blocks of a row a slice takes, and its rows.
		const uint64_t cols = std::min<uint64_t>(rowBlocks, size / b.bytes);
		const uint64_t rows = cols < rowBlocks ? 1 : std::max<uint64_t>(1, size / shape.rowBytes);
		for (uint64_t z = 0; z < shape.images; z++) {
			for (uint64_t r0 = 0; r0 < shape.rows; r0 += rows) {
				for (uint64_t c0 = 0; c0 < rowBlocks; c0 += cols) {
					const uint64_t n = std::min(rows, shape.rows - r0);
					const uint64_t m = std::min(cols, rowBlocks - c0);
					const uint64_t pieceRow = m * b.bytes;
					// Its texels: whole blocks, but at the region's right and bottom edges, whose
					// last blocks the region may cut.
					MTLRegion piece = region;
					piece.origin.x += c0 * b.width;
					piece.origin.y += r0 * b.height;
					piece.origin.z += z;
					piece.size.width =
					    std::min<NSUInteger>(m * b.width, region.size.width - c0 * b.width);
					piece.size.height =
					    std::min<NSUInteger>(n * b.height, region.size.height - r0 * b.height);
					piece.size.depth = 1;
					uint8_t *at = caller + z * imageBytes + r0 * bytesPerRow + c0 * b.bytes;
					if (!toBytes) {
						for (uint64_t r = 0; r < n; r++)
							std::memcpy(held + r * pieceRow, at + r * bytesPerRow, pieceRow);
					}
					id<MTLCommandBuffer> cb = [queue commandBuffer];
					id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
					if (blit == nil)
						return kNoCommandBuffer;
					if (toBytes) {
						[blit copyFromTexture:self
						                 sourceSlice:slice
						                 sourceLevel:level
						                sourceOrigin:piece.origin
						                  sourceSize:piece.size
						                    toBuffer:reserve
						           destinationOffset:0
						      destinationBytesPerRow:pieceRow
						    destinationBytesPerImage:pieceRow * n];
					} else {
						[blit copyFromBuffer:reserve
						           sourceOffset:0
						      sourceBytesPerRow:pieceRow
						    sourceBytesPerImage:pieceRow * n
						             sourceSize:piece.size
						              toTexture:self
						       destinationSlice:slice
						       destinationLevel:level
						      destinationOrigin:piece.origin];
					}
					[blit endEncoding];
					if (!rgfxMakeCopy((id<MTLDevice>)device, cb, toBytes))
						return kBlitFailed;
					if (toBytes) {
						for (uint64_t r = 0; r < n; r++)
							std::memcpy(at + r * bytesPerRow, held + r * pieceRow, pieceRow);
					}
				}
			}
		}
		return kNone;
	};
	__block Failed failed = kNone;
	[device rgfxUseCopyReserveFor:staging
	                         body:^(id<MTLBuffer> reserve, uint8_t *held, uint64_t size) {
		                         failed = copySlices(reserve, held, size);
	                         }];
	if (failed == kNoCommandBuffer) {
		static std::atomic<bool> logged{false};
		rgfxNoteCopyRefused(logged, @"no command buffer for a slice of a CPU copy", self);
	} else if (failed == kBlitFailed) {
		static std::atomic<bool> logged{false};
		rgfxNoteCopyRefused(logged, @"the device failed a slice of a CPU copy's blit", self);
	}
	return failed == kNone;
}

// Writes `region` (of shape `shape`) of `level` and `slice` from the caller's `caller`, by a blit
// on the device's copy queue that the call does not wait for: every later command buffer runs
// after it, and so do getBytes: and the uploads after it (RgfxTextureUploads.hpp). The bytes are
// staged before the call returns, in the blit's own command buffer's chunks, or a larger upload's
// in a buffer it keeps, which go back as it completes. NO, with nothing written, where the call is
// to wait: a texture over a buffer, whose bytes the CPU reads in the buffer; where
// RgfxTextureUploads lets no more go; and where no memory is had. No texture another process reads
// comes here: one over an IOSurface has CPU copies of its own (RgfxIOSurface.mm), and a shared one
// is Private.
- (BOOL)rgfxUploadRegion:(MTLRegion)region
             mipmapLevel:(NSUInteger)level
                   slice:(NSUInteger)slice
                   shape:(RgfxCopyShape)shape
                   bytes:(const uint8_t *)caller
             bytesPerRow:(uint64_t)bytesPerRow
              imageBytes:(uint64_t)imageBytes
{
	id<MTLDevice> device = self.device;
	std::shared_ptr<RgfxTextureUploads> uploads = rgfxTextureUploads(device);
	if (uploads == nullptr || _buffer != nil)
		return NO;
	const uint64_t stageImage = shape.rowBytes * shape.rows;
	const uint64_t bytes = stageImage * shape.images;
	if (!uploads->begin(bytes))
		return NO;
	RgfxCmdBuffer *cb = (RgfxCmdBuffer *)[rgfxCopyQueue(device) commandBuffer];
	id<MTLBuffer> stage = nil;
	uint64_t at = 0;
	uint8_t *staged = nullptr;
	if (bytes <= RgfxUploadArena::kUploadChunkSize) {
		staged = [cb rgfxStageUpload:bytes buffer:&stage offset:&at];
	} else {
		stage = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
		staged = static_cast<uint8_t *>(RgfxBufferContents(stage));
	}
	id<MTLBlitCommandEncoder> blit = staged != nullptr ? [cb blitCommandEncoder] : nil;
	if (blit == nil) {
		uploads->finished(bytes);
		return NO;
	}
	rgfxCopyRows(shape, staged, shape.rowBytes, stageImage, caller, bytesPerRow, imageBytes);
	[blit copyFromBuffer:stage
	           sourceOffset:at
	      sourceBytesPerRow:shape.rowBytes
	    sourceBytesPerImage:stageImage
	             sourceSize:region.size
	              toTexture:self
	       destinationSlice:slice
	       destinationLevel:level
	      destinationOrigin:region.origin];
	[blit endEncoding];
	[cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
		uploads->finished(bytes);
		if (done.status != MTLCommandBufferStatusCompleted) {
			static std::atomic<bool> logged{false};
			rgfxNoteCopyRefused(logged, @"the device failed an upload's blit", self);
		}
	}];
	[cb rgfxCommitUpload:*uploads];
	return YES;
}

// Copies `region` (of shape `shape`) of `level` and `slice` between the texture and the
// caller's `caller`, rows `bytesPerRow` apart and images `imageBytes` apart, through a staging
// buffer of the region's rows, packed, by a blit on the device's copy queue that the call waits
// for: out of the texture when `toBytes`, else into it. Where the Shared pool refuses the staging
// buffer, through the device's reserve in slices (rgfxCopyRegionInSlices:). An upload goes with no
// wait where it can (rgfxUploadRegion:). NO where no command buffer is made or the device fails the
// blit, each logged once, having copied nothing out.
- (BOOL)rgfxCopyRegionByBlit:(MTLRegion)region
                 mipmapLevel:(NSUInteger)level
                       slice:(NSUInteger)slice
                       shape:(RgfxCopyShape)shape
                       bytes:(uint8_t *)caller
                 bytesPerRow:(uint64_t)bytesPerRow
                  imageBytes:(uint64_t)imageBytes
                     toBytes:(BOOL)toBytes
{
	if (!toBytes && [self rgfxUploadRegion:region
	                           mipmapLevel:level
	                                 slice:slice
	                                 shape:shape
	                                 bytes:caller
	                           bytesPerRow:bytesPerRow
	                            imageBytes:imageBytes])
		return YES;
	id<MTLDevice> device = self.device;
	id<MTLCommandQueue> queue = rgfxCopyQueue(device);
	uint64_t stageImage = shape.rowBytes * shape.rows;
	// Held to the end of the call, past its last use (the blit), as the copy out reads its bytes
	// after; read without a message, which would park it in the caller's autorelease pool
	// (RgfxBufferContents).
	NS_VALID_UNTIL_END_OF_SCOPE id<MTLBuffer> stage =
	    [device newBufferWithLength:stageImage * shape.images options:MTLResourceStorageModeShared];
	uint8_t *staged = static_cast<uint8_t *>(RgfxBufferContents(stage));
	// A staging buffer the Shared pool refused: the copy goes through the device's reserve, in
	// slices, and its bytes arrive (rgfxCopyRegionInSlices:).
	if (staged == nullptr && queue != nil &&
	    [(id)device respondsToSelector:@selector(rgfxUseCopyReserveFor:body:)]) {
		return [self rgfxCopyRegionInSlices:region
		                        mipmapLevel:level
		                              slice:slice
		                              shape:shape
		                              bytes:caller
		                        bytesPerRow:bytesPerRow
		                         imageBytes:imageBytes
		                            toBytes:toBytes
		                            staging:stageImage * shape.images
		                             device:(id<RgfxCopyReserving>)device
		                              queue:queue];
	}
	id<MTLCommandBuffer> cb = [queue commandBuffer];
	id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
	if (staged == nullptr || blit == nil) {
		static std::atomic<bool> logged{false};
		rgfxNoteCopyRefused(logged, @"no staging buffer or command buffer for a CPU copy", self);
		[blit endEncoding];
		return NO;
	}
	if (toBytes) {
		[blit copyFromTexture:self
		                 sourceSlice:slice
		                 sourceLevel:level
		                sourceOrigin:region.origin
		                  sourceSize:region.size
		                    toBuffer:stage
		           destinationOffset:0
		      destinationBytesPerRow:shape.rowBytes
		    destinationBytesPerImage:stageImage];
	} else {
		rgfxCopyRows(shape, staged, shape.rowBytes, stageImage, caller, bytesPerRow, imageBytes);
		[blit copyFromBuffer:stage
		           sourceOffset:0
		      sourceBytesPerRow:shape.rowBytes
		    sourceBytesPerImage:stageImage
		             sourceSize:region.size
		              toTexture:self
		       destinationSlice:slice
		       destinationLevel:level
		      destinationOrigin:region.origin];
	}
	[blit endEncoding];
	if (!rgfxMakeCopy(device, cb, toBytes)) {
		static std::atomic<bool> logged{false};
		rgfxNoteCopyRefused(logged, @"the device failed a CPU copy's blit", self);
		return NO;
	}
	if (toBytes) {
		rgfxCopyRows(shape, caller, bytesPerRow, imageBytes, staged, shape.rowBytes, stageImage);
	}
	return YES;
}

// Reads `region` (of shape `shape`) of `level`, `height` rows high, and `slice` into the caller's
// `caller`, rows `bytesPerRow` apart, from the rows an earlier call read ahead, or with those after
// it where it goes on from the last read (RgfxReadAhead.hpp). NO, with nothing copied, where the
// call reads what it was asked alone. Not a texture over a buffer or in a heap: the CPU may write
// their bytes through another resource, with no call that says so. Nor a region of several images,
// nor a format whose blocks are several rows high.
- (BOOL)rgfxTakeRows:(MTLRegion)region
         mipmapLevel:(NSUInteger)level
               slice:(NSUInteger)slice
               shape:(RgfxCopyShape)shape
               bytes:(uint8_t *)caller
         bytesPerRow:(uint64_t)bytesPerRow
              height:(uint64_t)height
{
	if (_buffer != nil || self.heap != nil || shape.images != 1 || shape.rows != region.size.height)
		return NO;
	std::shared_ptr<RgfxTextureUploads> uploads = rgfxTextureUploads(self.device);
	if (uploads == nullptr)
		return NO;
	const RgfxReadAhead::Rows asked = {[self rgfxObjId], level,          slice,
	                                   region.origin.z,  region.origin.x, shape.rowBytes,
	                                   region.origin.y,  shape.rows};
	auto read = [&](const RgfxReadAhead::Rows &more, uint8_t *to) -> bool {
		MTLRegion rows = region;
		rows.origin.y = more.y;
		rows.size.height = more.rows;
		RgfxCopyShape all = shape;
		all.rows = more.rows;
		return [self rgfxCopyRegionByBlit:rows
		                      mipmapLevel:level
		                            slice:slice
		                            shape:all
		                            bytes:to
		                      bytesPerRow:all.rowBytes
		                       imageBytes:all.rowBytes * all.rows
		                          toBytes:YES];
	};
	return uploads->readAhead().take(asked, height, caller, bytesPerRow, read);
}

// Copies `region` of `level` and `slice` between the texture and the caller's `bytes`, rows
// `bytesPerRow` apart and images `bytesPerImage` apart: out of the texture into `bytes` when
// `toBytes`, else into the texture.
- (void)rgfxCopyRegion:(MTLRegion)region
           mipmapLevel:(NSUInteger)level
                 slice:(NSUInteger)slice
                 bytes:(void *)bytes
           bytesPerRow:(NSUInteger)bytesPerRow
         bytesPerImage:(NSUInteger)bytesPerImage
               toBytes:(BOOL)toBytes
{
	RgfxCopyShape shape = {};
	if (bytes == nullptr || !rgfxCopyShapeOf(self.pixelFormat, region, &shape)) {
		static std::atomic<bool> logged{false};
		rgfxNoteCopyRefused(logged, @"a CPU copy of an empty region or an unsized format",
		                    self);
		return;
	}
	uint64_t width = std::max<uint64_t>(1, _desc.width >> level);
	uint64_t height = std::max<uint64_t>(1, _desc.height >> level);
	uint64_t depth = std::max<uint64_t>(1, _desc.depth >> level);
	// A PVRTC level's blocks lie in the caller's bytes in an order that no stride tells
	// (rgfxPvrtcPlace), so Metal's validation takes a stride of 0 and a whole level alone. Without it
	// Metal copies the same at the level's own stride, and at a longer one, or of a part of a level,
	// by no rule known: refused.
	const bool pvrtc = rgfxIsPvrtc(self.pixelFormat);
	if (pvrtc && bytesPerRow == 0)
		bytesPerRow = shape.rowBytes;
	if (pvrtc && (region.size.width != width || region.size.height != height || shape.images != 1 ||
	              bytesPerRow != shape.rowBytes)) {
		static std::atomic<bool> logged{false};
		rgfxNoteCopyRefused(logged, @"a CPU copy of a part of a PVRTC level, or with rows apart",
		                    self);
		return;
	}
	// One row has no next one for its stride to reach: a stride of 0, as apps give a 1D texture's
	// copies, is the row's own bytes, as in a Managed texture's CPU copy (rgfxManagedCopy:).
	if (bytesPerRow == 0 && shape.rows == 1 && shape.images == 1)
		bytesPerRow = shape.rowBytes;
	uint64_t imageBytes = shape.images > 1 ? bytesPerImage : bytesPerRow * shape.rows;
	if (level >= std::max<uint32_t>(1, _desc.mipmap_level_count) ||
	    region.origin.x + region.size.width > width ||
	    region.origin.y + region.size.height > height ||
	    region.origin.z + region.size.depth > depth || bytesPerRow < shape.rowBytes ||
	    (shape.images > 1 && imageBytes < bytesPerRow * shape.rows)) {
		static std::atomic<bool> logged{false};
		rgfxNoteCopyRefused(logged, @"a CPU copy past the texture or with rows too short", self);
		return;
	}
	uint8_t *caller = static_cast<uint8_t *>(bytes);

	if (pvrtc) {
		// The blit's blocks lie row by row.
		const uint64_t block = rgfxBlockShapeOf(self.pixelFormat).bytes;
		const uint64_t across = shape.rowBytes / block;
		std::vector<uint8_t> rows(shape.rowBytes * shape.rows);
		auto each = [&](auto &&move) {
			for (uint64_t y = 0; y < shape.rows; y++)
				for (uint64_t x = 0; x < across; x++)
					move(rows.data() + y * shape.rowBytes + x * block,
					     caller + rgfxPvrtcPlace(x, y, across, shape.rows) * block);
		};
		if (!toBytes)
			each([&](uint8_t *row, const uint8_t *in) { std::memcpy(row, in, block); });
		if ([self rgfxCopyRegionByBlit:region
		                   mipmapLevel:level
		                         slice:slice
		                         shape:shape
		                         bytes:rows.data()
		                   bytesPerRow:shape.rowBytes
		                    imageBytes:rows.size()
		                       toBytes:toBytes] &&
		    toBytes)
			each([&](const uint8_t *row, uint8_t *out) { std::memcpy(out, row, block); });
		return;
	}

	if (_buffer != nil && level == 0) {
		// Its first level lies in the buffer, rows _bufferBytesPerRow apart, and each slice of a
		// 2D array (the linear form's) rgfxBufferSlicePitch after the one before; the CPU reaches
		// a tiled texture's level 0 there too, not in the device's copy. A tiled texture's other
		// levels are the device's copy's, which a blit reaches (below).
		uint8_t *contents = static_cast<uint8_t *>([_buffer contents]);
		RgfxBlockShape b = rgfxBlockShapeOf(self.pixelFormat);
		const uint64_t slices =
		    rgfxSlicesOf(static_cast<MTLTextureType>(_desc.texture_type), _desc.array_length);
		if (contents == nullptr || slice >= slices || shape.images != 1) {
			static std::atomic<bool> logged{false};
			rgfxNoteCopyRefused(logged, @"a CPU copy of a texture over a buffer it cannot reach",
			                    self);
			return;
		}
		// The region's first byte in the buffer, and each row's bytes there that lie inside the
		// buffer's length, which the CPU copies in place, every byte of a no-copy buffer's among
		// them (above). Rows from `past` on run past the length; their bytes past it are the
		// host's tail's, which a blit reaches (above). Every row after the first of those lies
		// wholly past the length, as rows are no closer together than their bytes.
		const uint64_t first = _bufferOffset + slice * [self rgfxBufferSlicePitch] +
		                       region.origin.y / b.height * _bufferBytesPerRow +
		                       region.origin.x / b.width * b.bytes;
		const uint64_t length = [_buffer length];
		const bool overCaller = [_buffer isKindOfClass:[RgfxBuffer class]] &&
		                        [(RgfxBuffer *)_buffer rgfxOverCallerBytes];
		auto inside = [&](uint64_t r) -> uint64_t {
			const uint64_t start = first + r * _bufferBytesPerRow;
			if (overCaller)
				return shape.rowBytes;
			return start >= length ? 0 : std::min<uint64_t>(shape.rowBytes, length - start);
		};
		uint64_t past = 0;
		while (past < shape.rows && inside(past) == shape.rowBytes)
			past++;
		for (uint64_t r = 0; r < shape.rows; r++) {
			const uint64_t n = inside(r);
			if (n == 0)
				break;
			uint8_t *in = contents + first + r * _bufferBytesPerRow;
			if (toBytes)
				std::memcpy(caller + r * bytesPerRow, in, n);
			else
				std::memcpy(in, caller + r * bytesPerRow, n);
		}
		if (!toBytes && first < length) {
			// The rows' span inside the length, from the first row's first byte written to the
			// last row's last, told as the buffer's didModifyRange: tells it: a Managed buffer's
			// GPU copy takes it (BUFFER_DID_MODIFY_RANGE, a no-copy one's block first taking the
			// app's bytes), and a Shared buffer's posts nothing. The host refuses a range past
			// the buffer whole, which would keep the bytes inside the length from the GPU's copy
			// too.
			const uint64_t span = (shape.rows - 1) * _bufferBytesPerRow + shape.rowBytes;
			[_buffer didModifyRange:NSMakeRange(first, std::min(span, length - first))];
		}
		if (past < shape.rows) {
			// The rows from `past` on, by a blit of the texture: in the host's tail past the
			// length, and over the buffer's bytes inside it, which the in-place copy above read
			// or wrote alike.
			MTLRegion rest = region;
			rest.origin.y += past * b.height;
			rest.size.height -= std::min<NSUInteger>(rest.size.height, past * b.height);
			RgfxCopyShape restShape = shape;
			restShape.rows = shape.rows - past;
			uint8_t *restBytes = caller + past * bytesPerRow;
			if (!toBytes) {
				(void)[self rgfxCopyRegionByBlit:rest
				                     mipmapLevel:level
				                           slice:slice
				                           shape:restShape
				                           bytes:restBytes
				                     bytesPerRow:bytesPerRow
				                      imageBytes:imageBytes
				                         toBytes:NO];
			} else {
				// Read into a copy of the rows, of which the bytes past the length alone are
				// taken: those inside it stay as the CPU read them in place, a Managed buffer's
				// CPU copy's.
				std::vector<uint8_t> read(restShape.rows * shape.rowBytes);
				if ([self rgfxCopyRegionByBlit:rest
				                   mipmapLevel:level
				                         slice:slice
				                         shape:restShape
				                         bytes:read.data()
				                   bytesPerRow:shape.rowBytes
				                    imageBytes:read.size()
				                       toBytes:YES]) {
					for (uint64_t r = past; r < shape.rows; r++) {
						const uint64_t n = inside(r);
						std::memcpy(caller + r * bytesPerRow + n,
						            read.data() + (r - past) * shape.rowBytes + n,
						            shape.rowBytes - n);
					}
				}
			}
		}
		// A tiled texture's copy of the bytes takes them again at its next use, as after its
		// didModifyData (didModifyData, below): Metal's getBytes: and replaceRegion: of a tiled
		// texture's level 0 read and write the buffer's bytes, not the copy, and the next GPU
		// use after a replaceRegion: of level 0 reads every level made from the new bytes,
		// where a CPU write of the bytes alone is not taken (measured on the AMD 5300M and the
		// Intel 630 under macOS 26.7.1, docs/graphics-kext/dgpu-oracle.md, Q11). Where the kext
		// took TEXTURE_CREATOR, a tiled texture of one level tells it too
		// (rgfxTellsModifiedData).
		if (!toBytes && [self rgfxTellsModifiedData])
			_serializer->textureDidModifyData([self rgfxObjId],
			                                  {RGFX_TEXTURE_MODIFIED_BY_REPLACE_REGION, _creator});
		return;
	}

	if (toBytes && [self rgfxTakeRows:region
	                      mipmapLevel:level
	                            slice:slice
	                            shape:shape
	                            bytes:caller
	                      bytesPerRow:bytesPerRow
	                           height:height])
		return;
	(void)[self rgfxCopyRegionByBlit:region
	                     mipmapLevel:level
	                           slice:slice
	                           shape:shape
	                           bytes:caller
	                     bytesPerRow:bytesPerRow
	                      imageBytes:imageBytes
	                         toBytes:toBytes];
}

// --- the descriptor's members the wire does not carry -------------------------------

RGFX_ANSWERS(BOOL, allowGPUOptimizedContents, _allowGPUOptimizedContents)
RGFX_ANSWERS(MTLTextureCompressionType, compressionType, _compressionType)

// --- what Metal's texture answers past its protocol (RgfxMetalPrivate.h) ----------------
// Each as Metal's (measured on the M3 Max under macOS 27), for a texture of every kind the
// device makes.

// The GPU address of the texture's memory, nonzero for every kind: its texture's for a view, at
// any level and slice, its buffer's plus its offset for one over a buffer, its heap's plus its
// offset there for one in a heap (RgfxIOSurfaceTexture answers its own). Else it is the address
// its create reserved, a range of the GPU addresses buffers take that holds its allocatedSize,
// page-aligned, which no other resource meets while it lives and which goes back after its
// destroy, as both x86 Macs place a texture (oracle_bundle texaddr: the AMD 5300M and the Intel
// 630 under macOS 26.7.1). The bytes there are Metal's texture's in its GPU's tiled layout, which
// no program relies on (argument buffers name a texture by its gpuResourceID); the host places
// none of the texture's memory there, so a shader that reaches the range through a pointer meets
// no resource: on the Vulkan platform it reads zeros and its writes are dropped (read from
// metal2vulkan's code).
- (uint64_t)gpuAddress
{
	if (_parent != nil) {
		return [_parent gpuAddress];
	}
	if (_buffer != nil) {
		return _buffer.gpuAddress + _bufferOffset;
	}
	id<MTLHeap> heap = [super heap];
	if (heap != nil) {
		return [(id<RgfxMetalHeapInternals>)heap gpuAddress] + self.rgfxHeapPlacement;
	}
	return _gpuAddress;
}

// The size of the allocation the texture lies in: its texture's for a view, its buffer's for one
// over a buffer (the heap's, for a buffer in a heap), its heap's for one in a heap, else its own
// allocatedSize.
- (uint64_t)resourceSize
{
	if (_parent != nil) {
		return [_parent resourceSize];
	}
	if (_buffer != nil) {
		return [(id<RgfxMetalBufferInternals>)_buffer resourceSize];
	}
	id<MTLHeap> heap = [super heap];
	return heap != nil ? heap.size : self.allocatedSize;
}

RGFX_RESOURCE_SPI

// The CPU's address of the texture's memory: its texture's for a view, its buffer's plus its
// offset for one over a buffer (the offset itself, over a Private buffer), its heap's plus its
// offset there for a heap's texture (the offset itself, in a Private heap), else NULL, as Metal's
// answers for a Private or IOSurface texture. Both x86 Macs' Shared and Managed textures in no
// heap answer a CPU address, the memory getBytes: reads, in their GPU's tiled layout
// (oracle_bundle texmem: the AMD 5300M and the Intel 630 under macOS 26.7.1; a CPU write there is
// what getBytes: answers next). So a Managed one answers its CPU copy, laid out as
// RgfxManagedLayout lays it, where getBytes: reads that copy and replaceRegion: writes it; a CPU
// write there reaches the GPU's copy only where the host's texture lies over the copy itself (a
// one-level 2D texture of a linear format on a GPU that shares the CPU's memory, whose rows the
// GPU uses where the copy has them), and elsewhere
// not, as nothing tells the host, the AMD's two copies' rule. One the host keeps in two copies on
// a GPU that shares the CPU's memory reads its GPU copy at getBytes: (rgfxManagedGetBytes:), so a
// write at its CPU copy would not be what getBytes: answers: NULL. A Shared one is NULL: the device
// keeps none of its memory where the CPU reaches it.
- (void *)virtualAddress
{
	if (_parent != nil) {
		return [_parent virtualAddress];
	}
	if (_managedBytes != nullptr) {
		return [self rgfxManagedReadsGpuCopy] ? nullptr : _managedBytes;
	}
	uintptr_t base = 0, offset = 0;
	if (_buffer != nil) {
		base = reinterpret_cast<uintptr_t>([(id<RgfxMetalBufferInternals>)_buffer virtualAddress]);
		offset = static_cast<uintptr_t>(_bufferOffset);
	} else if (id<MTLHeap> heap = [super heap]) {
		if ([heap isKindOfClass:[RgfxHeap class]]) {
			base = reinterpret_cast<uintptr_t>(static_cast<RgfxHeap *>(heap).rgfxContents);
		}
		offset = static_cast<uintptr_t>(self.rgfxHeapPlacement);
	} else {
		return nullptr;
	}
	return reinterpret_cast<void *>(base + offset);
}

// The texture's number in the process: 1, 2, ... in the order textures are made, views among them,
// as Metal's.
RGFX_ANSWERS(uint64_t, uniqueIdentifier, _number)

// --- MTLTextureSPI ------------------------------------------------------------------------
// The members of Metal's texture SPI that the AMD 5300M's and the Intel 630's textures both
// answer (measured with respondsToSelector:, macOS 26.7.1, tools/oracle/oracle_spi_members.m).

// Metal's IOAccel texture answers gpuResourceID with gpuHandle
// (MTLIOAccelTexture, macOS 27.0.1), and both x86 Macs' fresh texture answers one value as its
// handle, its resource index and its identifier (measured: macOS 26.7.1, oracle_spi_members
// answers). The handle carries the full gpuResourceID. The index stays the id the host
// numbered the texture by, without the word above it.
RGFX_ANSWERS(uint64_t, gpuHandle, [self gpuResourceID]._impl)

- (uint64_t)resourceIndex
{
	RgfxEscapes(self, RGFX_BUFFER_ESCAPED_RESOURCE_ID);
	return [self rgfxShaderIndex];
}

// Six faces for a cube texture and a cube array's, one for any other, as Metal's IOAccel texture
// counts them (MTLIOAccelTexture's initializers, macOS 27.0.1; measured: 1 for a
// 2D texture, macOS 26.7.1).
- (NSUInteger)numFaces
{
	const MTLTextureType type = [self textureType];
	return type == MTLTextureTypeCube || type == MTLTextureTypeCubeArray ? 6 : 1;
}

// No colour space conversion and no compression: the base answers 0 for each
// (_MTLResource and MTLIOAccelTexture, macOS 27.0.1), and so do both x86 Macs' textures (measured:
// macOS 26.7.1, oracle_spi_members answers).
RGFX_ANSWERS(uint64_t, colorSpaceConversionMatrix, 0)
RGFX_ANSWERS(NSInteger, compressionFeedback, 0)
RGFX_ANSWERS(NSUInteger, compressionFootprint, 0)

// A texture answers the private isDrawable of the descriptor it was made from
// (rgfxTakeDescriptor:), which a CAMetalLayer sets on its drawables' descriptors: YES for a
// drawable's texture, NO for every texture an app makes (private, shared, IOSurface); and a view,
// which is made from no descriptor, answers its texture's. Metal answers the same for a drawable's
// texture, an app's, and their views (RgfxMetalPrivate.h). CoreImage reads it of the texture it
// renders to, and takes a texture that answers NO as one whose rows run from the picture's bottom.
RGFX_ANSWERS(BOOL, isDrawable, _isDrawable)

// The device's textures are shown unrotated: Metal answers 0 for every texture an app makes
// (private, shared, IOSurface and views).
RGFX_ANSWERS(NSUInteger, rotation, 0)

// The CPU wrote the texture's memory. A mipmapped texture over a buffer (a tiled one, RgfxBuffer.mm)
// is a copy of the buffer's bytes with every level made from them, taken at its first use, and
// Metal's takes the bytes again at its next use after the call (measured on the AMD 5300M and the
// Intel 630 under macOS 26.7.1, docs/graphics-kext/dgpu-oracle.md, Q11), which the host does where
// it carries the message (TEXTURE_DID_MODIFY_DATA). Over a Managed buffer, Metal's uploads the
// whole buffer to the GPU's copy (measured on the AMD 5300M under macOS 26.7.1, whose Managed
// buffers are two copies: `oracle_storage AMD didmodify length` and `nocopy`; the Intel 630's are
// one), as the buffer's didModifyRange: of all of it tells the host (BUFFER_DID_MODIFY_RANGE, a
// no-copy one's block first taking the app's bytes); a view's is its texture's. Any other texture
// has nothing to tell: one over a Shared buffer is the buffer's bytes, which the host reads in
// place, one over an IOSurface takes the surface's bytes at a commit once a CPU has written them
// under a lock (RgfxIOSurface.h), and no other texture's memory is the CPU's to write. Where the
// kext took TEXTURE_CREATOR, a tiled texture of one level tells the host too
// (rgfxTellsModifiedData), which changes nothing for it there and is counted, before its buffer's
// didModifyRange:.
- (void)didModifyData
{
	if (_parent != nil) {
		[_parent didModifyData];
		return;
	}
	id<MTLBuffer> buffer = _buffer;
	if (buffer == nil)
		return;
	if ([self rgfxTellsModifiedData])
		_serializer->textureDidModifyData([self rgfxObjId],
		                                  {RGFX_TEXTURE_MODIFIED_BY_DID_MODIFY_DATA, _creator});
	if (_desc.mipmap_level_count > 1)
		return;
	[buffer didModifyRange:NSMakeRange(0, buffer.length)];
}

// Whether a CPU change of the bytes the texture lies over is told to the host
// (TEXTURE_DID_MODIFY_DATA): a mipmapped texture over a buffer's is, as its copy takes them again
// (didModifyData, above); and where the kext took TEXTURE_CREATOR (RgfxSerializer::
// carriesTextureCreator), so is every tiled texture's, of one level too, which the host counts by
// its creator and cause. NO without a serializer.
- (BOOL)rgfxTellsModifiedData
{
	if (_serializer == nullptr || _buffer == nil)
		return NO;
	return _desc.mipmap_level_count > 1 ||
	       (_creator == RGFX_TEXTURE_CREATOR_TILED && _serializer->carriesTextureCreator());
}

// Whether the GPU keeps the texture's contents losslessly compressed, by the rule Metal's follows
// (measured on the M3 Max under macOS 27): NO for one over a buffer or an IOSurface, a Memoryless
// one, one that does not allow GPU-optimized contents, one of no usage or of any of ShaderWrite,
// PixelFormatView and ShaderAtomic, one under 16 texels wide or high (1D textures and texture
// buffers among them), and one of a block-compressed (BC, ETC, EAC, ASTC, PVRTC) or 4:2:2 format;
// YES for any other, of any storage mode, sample count, level count or type, depth, stencil and
// heap textures among them, and lossy ones. A view answers its texture's.
- (BOOL)isCompressed
{
	if (_parent != nil) {
		return [_parent isCompressed];
	}
	if (_buffer != nil || self.iosurface != nullptr ||
	    self.storageMode == MTLStorageModeMemoryless || !_allowGPUOptimizedContents) {
		return NO;
	}
	// The usage the texture was made with, ShaderAtomic among it, which its answer leaves out.
	const uint64_t usage = _desc.usage;
	const uint64_t uncompressed =
	    MTLTextureUsageShaderWrite | MTLTextureUsagePixelFormatView | MTLTextureUsageShaderAtomic;
	if (usage == MTLTextureUsageUnknown || (usage & uncompressed) != 0) {
		return NO;
	}
	if (_desc.width < 16 || _desc.height < 16) {
		return NO;
	}
	return !rgfxIsBlockOrSubsampled(self.pixelFormat);
}

// --- what a texture that is not sparse, shared or remote answers ----------------------
// The device makes none of those (their members below answer nil), so these are exact.

// The deprecated owner of the texture's storage: its parent texture, else its buffer.
- (id<MTLResource>)rootResource
{
	id<MTLTexture> parent = self.parentTexture;
	return parent != nil ? (id<MTLResource>)parent : (id<MTLResource>)self.buffer;
}

// YES for a shared texture and one opened from its handle; a view of either is not one, as
// Metal's answer (measured: tools/oracle/oracle_shtex.m views, the M3 Max and the AMD 5300M and
// Intel 630).
RGFX_ANSWERS(BOOL, isShareable, _share != nullptr)
RGFX_ANSWERS(MTLTextureSparseTier, sparseTextureTier, MTLTextureSparseTierNone)
RGFX_ANSWERS(BOOL, isSparse, NO)
RGFX_ANSWERS(NSUInteger, firstMipmapInTail, 0)
RGFX_ANSWERS(NSUInteger, tailSizeInBytes, 0)
RGFX_ANSWERS(id<MTLTexture>, remoteStorageTexture, nil)

// --- unsupported --------------------------------------------------------------------

// One device: no other device to view the texture from.
- (id<MTLTexture>)newRemoteTextureViewForDevice:(id<MTLDevice>)device
{
	RGFX_UNSUPPORTED("remote texture views");
	return nil;
}

// A new handle at each ask, each Metal's own over the texture's one token, labelled as the texture
// is, as Metal's handles are (measured: tools/oracle/oracle_shtex.m one, the M3 Max and the AMD
// 5300M and Intel 630); nil for a texture that is not shareable (a view of one among them, as
// Metal's), where the release's handle takes no IOSurface, or where the kext named nothing.
- (MTLSharedTextureHandle *)newSharedTextureHandle
{
	if (_share == nullptr ||
	    ![MTLSharedTextureHandle instancesRespondToSelector:@selector(initWithIOSurface:label:)])
		return nil;
	IOSurfaceRef token = [self rgfxShareToken];
	if (token == nullptr)
		return nil;
	return [[MTLSharedTextureHandle alloc] initWithIOSurface:token label:self.label];
}

// MTLTextureImplementation's own member: the texture as Metal's textures describe theirs, its
// label, shape and modes, then what it is a view of or lies over. The shape's enumerations are
// worded by Metal's own descriptor of the same shape. Metal's validation layer sends it to the
// texture it describes, with no respondsToSelector: first.
- (NSString *)formattedDescription:(NSUInteger)indent
{
	MTLTextureDescriptor *shape = [[MTLTextureDescriptor alloc] init];
	shape.textureType = self.textureType;
	shape.pixelFormat = self.pixelFormat;
	shape.usage = self.usage;
	shape.swizzle = self.swizzle;
	NSMutableDictionary<NSString *, NSString *> *words = [NSMutableDictionary dictionary];
	for (NSString *line in [shape.description componentsSeparatedByString:@"\n"]) {
		const NSRange equals = [line rangeOfString:@" = "];
		if (equals.location == NSNotFound)
			continue;
		NSCharacterSet *space = NSCharacterSet.whitespaceCharacterSet;
		NSString *name = [[line substringToIndex:equals.location] stringByTrimmingCharactersInSet:space];
		words[name] = [[line substringFromIndex:NSMaxRange(equals)] stringByTrimmingCharactersInSet:space];
	}
	auto worded = [words](NSString *name, NSUInteger value) {
		return [NSString stringWithFormat:@"%@ = %@", name, words[name] ?: @(value).stringValue];
	};
	auto count = [](NSString *name, NSUInteger value) {
		return [NSString stringWithFormat:@"%@ = %lu", name, (unsigned long)value];
	};
	NSMutableArray<NSString *> *fields = [NSMutableArray
	    arrayWithObjects:RgfxLabelText(self), worded(@"textureType", self.textureType),
	                     worded(@"pixelFormat", self.pixelFormat), count(@"width", self.width),
	                     count(@"height", self.height), count(@"depth", self.depth),
	                     count(@"arrayLength", self.arrayLength),
	                     count(@"mipmapLevelCount", self.mipmapLevelCount),
	                     count(@"sampleCount", self.sampleCount), nil];
	[fields addObjectsFromArray:RgfxResourceModeTexts(self)];
	[fields addObjectsFromArray:@[
		worded(@"usage", self.usage), count(@"shareable", self.isShareable),
		count(@"framebufferOnly", self.isFramebufferOnly), RgfxPurgeableText(self),
		worded(@"swizzle", self.swizzleKey), count(@"isCompressed", [self isCompressed])
	]];
	id<MTLTexture> parent = self.parentTexture;
	id<MTLBuffer> buffer = self.buffer;
	[fields addObjectsFromArray:@[
		[NSString stringWithFormat:@"parentTexture = %@",
		                           [(RgfxTexture *)parent formattedDescription:indent + 4] ?: @"<null>"],
		count(@"parentRelativeLevel", self.parentRelativeLevel),
		count(@"parentRelativeSlice", self.parentRelativeSlice),
		[NSString stringWithFormat:@"buffer = %@", buffer ?: (id)@"<null>"],
		count(@"bufferOffset", self.bufferOffset), count(@"bufferBytesPerRow", self.bufferBytesPerRow),
		[NSString stringWithFormat:@"iosurface = %p", (void *)self.iosurface],
		count(@"iosurfacePlane", self.iosurfacePlane)
	]];
	return RgfxDescriptionOf(self, fields, indent);
}

RGFX_ANSWERS(NSString *, description, [self formattedDescription:0])

@end
