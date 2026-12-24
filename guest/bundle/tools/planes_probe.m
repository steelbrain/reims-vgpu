// planes_probe: whether a kernel that takes the two 10-bit plane formats from an argument buffer
// reads and writes their codes, on the device a process gets (the guest's, or a Mac's own). The
// formats are R10Unorm_X6 (576) and RG10Unorm_X12 (578): a 10-bit code in the high bits of each
// 16-bit lane, as Photos reads the planes of a 10-bit photo. Each is taken from a Private texture,
// from a view of one, and from its plane of an 'x420' IOSurface, whose rows the CPU writes. For
// each, a kernel runs once with the textures bound at its own indices ("bound", the control) and
// once with them in an argument buffer an MTLArgumentEncoder writes, named by useResource:
// ("argument buffer"):
//   read     each texel by read()
//   nearest  each texel by a nearest sample at its centre
//   linear   a linear sample halfway between each texel and its right neighbour
//   write    a second texture of the format, whose raw 16-bit lanes are then read back: the code
//            in the high ten bits and the low six 0
// The codes run over 0 to 1023, and the low six bits the CPU wrote are not 0 on a surface's plane,
// which no read may show.
//
// Then, for the other formats whose texels a shader maps by the format, whether a kernel reads from
// an argument buffer what it reads of the same texture bound at an index: BGRA10_XR (552), BGR10_XR
// (554) and its sRGB twin (555), and the 4:2:2 GBGR422 (240) and BGRG422 (241), each Private; the
// two-plane RGB10A8_2P_XR10 (550), YCBCR8_420_2P (500), YCBCR8_444_2P (503), YCBCR10_420_2P (505),
// RGB8_420_2P (540), RGB8_444_2P (542) and RGB10_420_2P (543), each over a surface of its layout;
// and R8Unorm (10) and BGRA8Unorm (80), of which nothing is mapped. Each texel is read, sampled
// nearest and sampled linear, and every float must be the same bits, but for the linear samples of
// four formats. YCBCR8_420_2P's, YCBCR8_444_2P's and YCBCR10_420_2P's are converted in floats, which
// the device rounds its own way in each kernel: they may lie 1/65536 apart. BGR10_XR_sRGB's are a filter
// of the decoded texels at an index and the decode of a filter of the codes through an argument
// buffer (metal2vulkan's docs/API.md, metal2vulkan-degrade-srgb-texel-decode): halfway between two
// texels of any codes the two lie at most 0.620 apart, by the sRGB transfer, and here they may lie
// 0.625 apart. No format's texels may all read alike. Each format's line gives the farthest its
// linear samples lie apart.
//
//   planes_probe    runs every case; prints a line a case and FAIL for each check that does not
//                   hold, then PLANES OK or PLANES FAILED with the count, and exits 0 where all hold
//
// For an arm64 guest or an Apple-silicon Mac: no x86 Mac was seen to have the formats.
// Build on a Mac, never on the guest:
//   xcrun clang -arch arm64 -mmacosx-version-min=14.0 -fobjc-arc -O2 -Wall -Wextra -Werror \
//       planes_probe.m -framework Foundation -framework Metal -framework IOSurface -o planes_probe
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurfaceRef.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

enum { kWidth = 64, kHeight = 32, kTexels = kWidth * kHeight };
static int g_failures;

static NSString *const kSource = @"\n\
#include <metal_stdlib>\n\
using namespace metal;\n\
struct Planes {\n\
  texture2d<float, access::sample> from [[id(0)]];\n\
  texture2d<float, access::write> to [[id(1)]];\n\
};\n\
static void probe(texture2d<float, access::sample> from, texture2d<float, access::write> to,\n\
                  device float4 *out, uint2 at) {\n\
  constexpr sampler nearest_s(coord::pixel, filter::nearest, address::clamp_to_edge);\n\
  constexpr sampler linear_s(coord::pixel, filter::linear, address::clamp_to_edge);\n\
  const uint n = from.get_width() * from.get_height();\n\
  const uint i = at.y * from.get_width() + at.x;\n\
  const float2 centre = float2(at) + 0.5;\n\
  const float4 read = from.read(at);\n\
  out[i] = read;\n\
  out[n + i] = from.sample(nearest_s, centre);\n\
  out[2 * n + i] = from.sample(linear_s, centre + float2(0.5, 0));\n\
  to.write(float4(1.0 - read.rg, 0, 1), at);\n\
}\n\
kernel void bound(texture2d<float, access::sample> from [[texture(0)]],\n\
                  texture2d<float, access::write> to [[texture(1)]],\n\
                  device float4 *out [[buffer(0)]], uint2 at [[thread_position_in_grid]]) {\n\
  probe(from, to, out, at);\n\
}\n\
kernel void by_argument(device float4 *out [[buffer(0)]], constant Planes &p [[buffer(1)]],\n\
                        uint2 at [[thread_position_in_grid]]) {\n\
  probe(p.from, p.to, out, at);\n\
}\n\
struct Source { texture2d<float, access::sample> from [[id(0)]]; };\n\
static void reads(texture2d<float, access::sample> from, device float4 *out, uint2 at) {\n\
  constexpr sampler nearest_s(coord::pixel, filter::nearest, address::clamp_to_edge);\n\
  constexpr sampler linear_s(coord::pixel, filter::linear, address::clamp_to_edge);\n\
  const uint n = from.get_width() * from.get_height();\n\
  const uint i = at.y * from.get_width() + at.x;\n\
  const float2 centre = float2(at) + 0.5;\n\
  out[i] = from.read(at);\n\
  out[n + i] = from.sample(nearest_s, centre);\n\
  out[2 * n + i] = from.sample(linear_s, centre + float2(0.5, 0));\n\
}\n\
kernel void reads_bound(texture2d<float, access::sample> from [[texture(0)]],\n\
                        device float4 *out [[buffer(0)]], uint2 at [[thread_position_in_grid]]) {\n\
  reads(from, out, at);\n\
}\n\
kernel void reads_by_argument(device float4 *out [[buffer(0)]], constant Source &p [[buffer(1)]],\n\
                              uint2 at [[thread_position_in_grid]]) {\n\
  reads(p.from, out, at);\n\
}\n";

static bool check(bool ok, const char *what)
{
	if (!ok) {
		printf("FAIL: %s\n", what);
		g_failures++;
	}
	return ok;
}

static uint16_t codeAt(unsigned lane, unsigned x, unsigned y)
{
	return (uint16_t)(((y * kWidth + x) * (lane ? 7 : 1) + lane * 300) % 1024);
}

// The lanes of a texel, with low six bits that no read may show.
static uint16_t laneAt(unsigned lane, unsigned x, unsigned y)
{
	return (uint16_t)(codeAt(lane, x, y) << 6 | ((x + 3 * y + lane) & 63));
}

static bool finish(id<MTLCommandBuffer> cb, const char *what)
{
	[cb commit];
	[cb waitUntilCompleted];
	if (cb.status == MTLCommandBufferStatusCompleted)
		return true;
	printf("FAIL: %s: the command buffer: %s\n", what, cb.error.description.UTF8String);
	g_failures++;
	return false;
}

// An 'x420' surface whose plane 0 or, where `chroma`, plane 1 is kWidth by kHeight.
static IOSurfaceRef makeSurface(bool chroma) CF_RETURNS_RETAINED
{
	const size_t w = chroma ? kWidth * 2 : kWidth, h = chroma ? kHeight * 2 : kHeight;
	const size_t row = IOSurfaceAlignProperty(kIOSurfaceBytesPerRow, w * 2);
	const size_t luma = IOSurfaceAlignProperty(kIOSurfaceAllocSize, row * h);
	const size_t size = IOSurfaceAlignProperty(kIOSurfaceAllocSize, luma + row * (h / 2));
	NSDictionary *properties = @{
		(id)kIOSurfaceWidth : @(w),
		(id)kIOSurfaceHeight : @(h),
		(id)kIOSurfacePixelFormat : @((uint32_t)'x420'),
		(id)kIOSurfaceAllocSize : @(size),
		(id)kIOSurfacePlaneInfo : @[
			@{
				(id)kIOSurfacePlaneWidth : @(w),
				(id)kIOSurfacePlaneHeight : @(h),
				(id)kIOSurfacePlaneBytesPerElement : @2,
				(id)kIOSurfacePlaneBytesPerRow : @(row),
				(id)kIOSurfacePlaneOffset : @0,
				(id)kIOSurfacePlaneSize : @(row * h),
			},
			@{
				(id)kIOSurfacePlaneWidth : @(w / 2),
				(id)kIOSurfacePlaneHeight : @(h / 2),
				(id)kIOSurfacePlaneBytesPerElement : @4,
				(id)kIOSurfacePlaneBytesPerRow : @(row),
				(id)kIOSurfacePlaneOffset : @(luma),
				(id)kIOSurfacePlaneSize : @(row * (h / 2)),
			},
		],
	};
	return IOSurfaceCreate((__bridge CFDictionaryRef)properties);
}

static MTLTextureDescriptor *described(MTLPixelFormat format)
{
	MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
	                                                                             width:kWidth
	                                                                            height:kHeight
	                                                                         mipmapped:NO];
	d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
	return d;
}

// The texels of `t`, tightly packed, by a blit.
static id<MTLBuffer> rowsOf(id<MTLCommandQueue> q, id<MTLTexture> t, unsigned lanes)
{
	const NSUInteger row = kWidth * lanes * 2;
	id<MTLBuffer> b = [q.device newBufferWithLength:row * kHeight options:MTLResourceStorageModeShared];
	id<MTLCommandBuffer> cb = [q commandBuffer];
	id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
	[blit copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
	           sourceSize:MTLSizeMake(kWidth, kHeight, 1) toBuffer:b destinationOffset:0
	    destinationBytesPerRow:row destinationBytesPerImage:row * kHeight];
	[blit endEncoding];
	return finish(cb, "a blit out of a texture") ? b : nil;
}

static id<MTLTexture> newPrivate(id<MTLCommandQueue> q, MTLPixelFormat format, unsigned lanes)
{
	const NSUInteger row = kWidth * lanes * 2;
	id<MTLBuffer> b = [q.device newBufferWithLength:row * kHeight options:MTLResourceStorageModeShared];
	uint16_t *to = b.contents;
	for (unsigned y = 0; y < kHeight; y++)
		for (unsigned x = 0; x < kWidth; x++)
			for (unsigned l = 0; l < lanes; l++)
				to[(y * kWidth + x) * lanes + l] = laneAt(l, x, y);
	MTLTextureDescriptor *d = described(format);
	d.storageMode = MTLStorageModePrivate;
	id<MTLTexture> t = [q.device newTextureWithDescriptor:d];
	if (!check(t != nil, "a Private texture is made"))
		return nil;
	id<MTLCommandBuffer> cb = [q commandBuffer];
	id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
	[blit copyFromBuffer:b sourceOffset:0 sourceBytesPerRow:row sourceBytesPerImage:row * kHeight
	          sourceSize:MTLSizeMake(kWidth, kHeight, 1) toTexture:t destinationSlice:0
	    destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
	[blit endEncoding];
	return finish(cb, "a blit into a texture") ? t : nil;
}

static id<MTLTexture> newOverPlane(id<MTLDevice> device, MTLPixelFormat format, unsigned lanes)
{
	const NSUInteger plane = lanes == 2 ? 1 : 0;
	IOSurfaceRef s = makeSurface(plane == 1);
	if (!check(s != NULL && IOSurfaceLock(s, 0, NULL) == kIOReturnSuccess, "an 'x420' surface is made"))
		return nil;
	uint8_t *base = IOSurfaceGetBaseAddressOfPlane(s, plane);
	const size_t row = IOSurfaceGetBytesPerRowOfPlane(s, plane);
	for (unsigned y = 0; y < kHeight; y++)
		for (unsigned x = 0; x < kWidth; x++)
			for (unsigned l = 0; l < lanes; l++)
				((uint16_t *)(void *)(base + y * row))[x * lanes + l] = laneAt(l, x, y);
	IOSurfaceUnlock(s, 0, NULL);
	id<MTLTexture> t = [device newTextureWithDescriptor:described(format) iosurface:s plane:plane];
	CFRelease(s);
	check(t != nil, "a texture over the surface's plane is made");
	return t;
}

// Texels of `got` further than `slack` codes from `want`, which gives a lane's code at a texel; a
// format without a lane reads 0 there, blue 0 and alpha 1.
static int wrong(const float *got, unsigned lanes, float slack, bool halfway)
{
	int n = 0;
	for (unsigned y = 0; y < kHeight; y++)
		for (unsigned x = 0; x < kWidth; x++) {
			const float *t = got + (y * kWidth + x) * 4;
			bool ok = t[2] == 0 && t[3] == 1 && (lanes == 2 || t[1] == 0);
			for (unsigned l = 0; l < lanes; l++) {
				float want = codeAt(l, x, y);
				if (halfway)
					want = (want + codeAt(l, x + 1 < kWidth ? x + 1 : x, y)) / 2;
				ok = ok && fabsf(t[l] * 1023 - want) <= slack;
			}
			n += !ok;
		}
	return n;
}

static void run(id<MTLCommandQueue> q, id<MTLLibrary> library, NSString *function, const char *from,
                MTLPixelFormat format, id<MTLTexture> source, id<MTLTexture> target)
{
	const unsigned lanes = format == 578 ? 2 : 1;
	char name[128];
	snprintf(name, sizeof name, "%lu %s %s", (unsigned long)format, from, function.UTF8String);
	id<MTLFunction> f = [library newFunctionWithName:function];
	NSError *error = nil;
	id<MTLComputePipelineState> state = [q.device newComputePipelineStateWithFunction:f error:&error];
	if (!check(state != nil && source != nil && target != nil, name))
		return;
	id<MTLBuffer> out = [q.device newBufferWithLength:kTexels * 3 * 16
	                                          options:MTLResourceStorageModeShared];
	memset(out.contents, 0xff, out.length);
	id<MTLCommandBuffer> cb = [q commandBuffer];
	id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
	[enc setComputePipelineState:state];
	[enc setBuffer:out offset:0 atIndex:0];
	if ([function isEqualToString:@"bound"]) {
		[enc setTexture:source atIndex:0];
		[enc setTexture:target atIndex:1];
	} else {
		id<MTLArgumentEncoder> argument = [f newArgumentEncoderWithBufferIndex:1];
		id<MTLBuffer> planes = [q.device newBufferWithLength:argument.encodedLength
		                                             options:MTLResourceStorageModeShared];
		[argument setArgumentBuffer:planes offset:0];
		[argument setTexture:source atIndex:0];
		[argument setTexture:target atIndex:1];
		[enc setBuffer:planes offset:0 atIndex:1];
		[enc useResource:source usage:MTLResourceUsageRead];
		[enc useResource:target usage:MTLResourceUsageWrite];
	}
	[enc dispatchThreads:MTLSizeMake(kWidth, kHeight, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
	[enc endEncoding];
	if (!finish(cb, name))
		return;
	const float *got = out.contents;
	const int read = wrong(got, lanes, 0.01f, false);
	const int nearest = wrong(got + kTexels * 4, lanes, 0.01f, false);
	const int linear = wrong(got + kTexels * 8, lanes, 2, true);
	int code = 0, low = 0;
	id<MTLBuffer> written = rowsOf(q, target, lanes);
	const uint16_t *w = written.contents;
	for (unsigned y = 0; written && y < kHeight; y++)
		for (unsigned x = 0; x < kWidth; x++)
			for (unsigned l = 0; l < lanes; l++) {
				const uint16_t v = w[(y * kWidth + x) * lanes + l];
				code += abs((v >> 6) - (1023 - codeAt(l, x, y))) > 0;
				low += (v & 63) != 0;
			}
	const bool ok = written && !read && !nearest && !linear && !code && !low;
	printf("%s: of %d texels wrong: read %d, nearest %d, linear %d, written %d, with low bits %d; "
	       "texel (5, 3) read %.5f %.5f %.5f %.5f, want %.5f\n",
	       name, kTexels, read, nearest, linear, code, low, (double)got[(3 * kWidth + 5) * 4],
	       (double)got[(3 * kWidth + 5) * 4 + 1], (double)got[(3 * kWidth + 5) * 4 + 2],
	       (double)got[(3 * kWidth + 5) * 4 + 3], codeAt(0, 5, 3) / 1023.0);
	check(ok, name);
}

// A format read alike by index and by argument: its raw value, the bytes of a block of its texels
// and the block's width, or, for one over a surface, the surface's OSType, the bytes of an element
// of its planes, and how many texels a chroma element spans across and down; and how far apart its
// linear samples' floats may lie, 0 for the same bits.
struct Mapped {
	NSUInteger format;
	unsigned bytes, across;
	uint32_t osType;
	unsigned element[2], spans;
	CFStringRef matrix;
	float apart;
};

static uint8_t byteAt(size_t i)
{
	return (uint8_t)(i * 37 + (i >> 8) * 11);
}

static id<MTLTexture> newMapped(id<MTLCommandQueue> q, const struct Mapped *m)
{
	MTLTextureDescriptor *d = described((MTLPixelFormat)m->format);
	d.usage = MTLTextureUsageShaderRead;
	if (m->osType == 0) {
		const NSUInteger row = kWidth / m->across * m->bytes;
		id<MTLBuffer> b = [q.device newBufferWithLength:row * kHeight
		                                        options:MTLResourceStorageModeShared];
		for (NSUInteger i = 0; i < b.length; i++)
			((uint8_t *)b.contents)[i] = byteAt(i);
		d.storageMode = MTLStorageModePrivate;
		id<MTLTexture> t = [q.device newTextureWithDescriptor:d];
		if (t == nil)
			return nil;
		id<MTLCommandBuffer> cb = [q commandBuffer];
		id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
		[blit copyFromBuffer:b sourceOffset:0 sourceBytesPerRow:row sourceBytesPerImage:row * kHeight
		          sourceSize:MTLSizeMake(kWidth, kHeight, 1) toTexture:t destinationSlice:0
		    destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
		[blit endEncoding];
		return finish(cb, "a blit into a texture") ? t : nil;
	}
	NSMutableArray *planes = [NSMutableArray array];
	size_t at = 0;
	for (unsigned p = 0; p < 2; p++) {
		const size_t w = p ? kWidth / m->spans : kWidth, h = p ? kHeight / m->spans : kHeight;
		const size_t row = IOSurfaceAlignProperty(kIOSurfaceBytesPerRow, w * m->element[p]);
		[planes addObject:@{
			(id)kIOSurfacePlaneWidth : @(w),
			(id)kIOSurfacePlaneHeight : @(h),
			(id)kIOSurfacePlaneBytesPerElement : @(m->element[p]),
			(id)kIOSurfacePlaneBytesPerRow : @(row),
			(id)kIOSurfacePlaneOffset : @(at),
			(id)kIOSurfacePlaneSize : @(row * h),
		}];
		at = IOSurfaceAlignProperty(kIOSurfaceAllocSize, at + row * h);
	}
	IOSurfaceRef s = IOSurfaceCreate((__bridge CFDictionaryRef) @{
		(id)kIOSurfaceWidth : @(kWidth),
		(id)kIOSurfaceHeight : @(kHeight),
		(id)kIOSurfacePixelFormat : @(m->osType),
		(id)kIOSurfaceAllocSize : @(at),
		(id)kIOSurfacePlaneInfo : planes,
	});
	if (s == NULL)
		return nil;
	if (m->matrix != NULL)
		IOSurfaceSetValue(s, CFSTR("IOSurfaceYCbCrMatrix"), m->matrix);
	IOSurfaceLock(s, 0, NULL);
	for (size_t i = 0; i < at; i++)
		((uint8_t *)IOSurfaceGetBaseAddress(s))[i] = byteAt(i);
	IOSurfaceUnlock(s, 0, NULL);
	id<MTLTexture> t = [q.device newTextureWithDescriptor:d iosurface:s plane:0];
	CFRelease(s);
	return t;
}

// What the kernel `function` reads of `t`: three float4 a texel.
static id<MTLBuffer> readsOf(id<MTLCommandQueue> q, id<MTLLibrary> library, NSString *function,
                             id<MTLTexture> t, const char *name)
{
	id<MTLFunction> f = [library newFunctionWithName:function];
	id<MTLComputePipelineState> state = [q.device newComputePipelineStateWithFunction:f error:nil];
	if (!check(state != nil, "the reads' pipeline is made"))
		return nil;
	id<MTLBuffer> out = [q.device newBufferWithLength:kTexels * 3 * 16
	                                          options:MTLResourceStorageModeShared];
	memset(out.contents, 0xff, out.length);
	id<MTLCommandBuffer> cb = [q commandBuffer];
	id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
	[enc setComputePipelineState:state];
	[enc setBuffer:out offset:0 atIndex:0];
	if ([function isEqualToString:@"reads_bound"]) {
		[enc setTexture:t atIndex:0];
	} else {
		id<MTLArgumentEncoder> argument = [f newArgumentEncoderWithBufferIndex:1];
		id<MTLBuffer> source = [q.device newBufferWithLength:argument.encodedLength
		                                             options:MTLResourceStorageModeShared];
		[argument setArgumentBuffer:source offset:0];
		[argument setTexture:t atIndex:0];
		[enc setBuffer:source offset:0 atIndex:1];
		[enc useResource:t usage:MTLResourceUsageRead];
	}
	[enc dispatchThreads:MTLSizeMake(kWidth, kHeight, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
	[enc endEncoding];
	return finish(cb, name) ? out : nil;
}

static void runMapped(id<MTLCommandQueue> q, id<MTLLibrary> library)
{
	const float kRounding = 1.0f / 65536;
	const struct Mapped formats[] = {
	    {10, 1, 1, 0, {0, 0}, 1, NULL, 0},
	    {80, 4, 1, 0, {0, 0}, 1, NULL, 0},
	    {240, 4, 2, 0, {0, 0}, 1, NULL, 0},
	    {241, 4, 2, 0, {0, 0}, 1, NULL, 0},
	    {552, 8, 1, 0, {0, 0}, 1, NULL, 0},
	    {554, 4, 1, 0, {0, 0}, 1, NULL, 0},
	    {555, 4, 1, 0, {0, 0}, 1, NULL, 0.625f},
	    {550, 0, 1, 'b3a8', {4, 1}, 1, NULL, 0},
	    {500, 0, 1, '420v', {1, 2}, 2, CFSTR("ITU_R_709_2"), kRounding},
	    {503, 0, 1, '444f', {1, 2}, 1, NULL, kRounding},
	    {505, 0, 1, 'x420', {2, 4}, 2, CFSTR("ITU_R_2020"), kRounding},
	    {540, 0, 1, '420f', {1, 2}, 2, NULL, 0},
	    {542, 0, 1, '444v', {1, 2}, 1, NULL, 0},
	    {543, 0, 1, 'xf20', {2, 4}, 2, NULL, 0},
	};
	for (size_t i = 0; i < sizeof formats / sizeof formats[0]; i++) {
		@autoreleasepool {
			char name[64];
			snprintf(name, sizeof name, "%lu by argument as bound", (unsigned long)formats[i].format);
			id<MTLTexture> t = newMapped(q, &formats[i]);
			if (!check(t != nil, name))
				continue;
			const float *bound = readsOf(q, library, @"reads_bound", t, name).contents;
			const float *argument = readsOf(q, library, @"reads_by_argument", t, name).contents;
			if (!check(bound != NULL && argument != NULL, name))
				continue;
			int unlike[3] = {0, 0, 0}, wrong = 0;
			float farthest = 0;
			bool alike = true;
			for (int k = 0; k < 3 * kTexels; k++) {
				alike = alike && memcmp(bound + 4 * k, bound, 16) == 0;
				if (memcmp(bound + 4 * k, argument + 4 * k, 16) == 0)
					continue;
				unlike[k / kTexels]++;
				bool within = k >= 2 * kTexels && formats[i].apart > 0;
				for (int c = 4 * k; c < 4 * k + 4; c++) {
					const float apart = fabsf(bound[c] - argument[c]);
					farthest = fmaxf(farthest, apart);
					within = within && apart <= formats[i].apart;
				}
				wrong += !within;
			}
			const int at = (3 * kWidth + 5) * 4;
			printf("%s: ID's upper half %#llx; of %d texels unlike: read %d, nearest %d, linear %d, "
			       "at most %.3g apart; texel (5, 3) %.5f %.5f %.5f %.5f, "
			       "by argument %.5f %.5f %.5f %.5f\n",
			       name, t.gpuResourceID._impl >> 32, kTexels, unlike[0], unlike[1], unlike[2],
			       (double)farthest, (double)bound[at], (double)bound[at + 1], (double)bound[at + 2],
			       (double)bound[at + 3], (double)argument[at], (double)argument[at + 1],
			       (double)argument[at + 2], (double)argument[at + 3]);
			check(!alike && wrong == 0, name);
		}
	}
}

int main(void)
{
	@autoreleasepool {
		setvbuf(stdout, NULL, _IOLBF, 0);
		id<MTLDevice> device = MTLCreateSystemDefaultDevice();
		id<MTLCommandQueue> q = [device newCommandQueue];
		NSError *error = nil;
		id<MTLLibrary> library = [device newLibraryWithSource:kSource options:nil error:&error];
		if (!library) {
			printf("PLANES FAILED: the library: %s\n", error.description.UTF8String);
			return 1;
		}
		printf("device %s\n", device.name.UTF8String);
		for (NSUInteger raw = 576; raw <= 578; raw += 2) {
			const MTLPixelFormat format = (MTLPixelFormat)raw;
			const unsigned lanes = raw == 578 ? 2 : 1;
			id<MTLTexture> texture = newPrivate(q, format, lanes);
			id<MTLTexture> view = [texture newTextureViewWithPixelFormat:format];
			id<MTLTexture> plane = newOverPlane(device, format, lanes);
			printf("%lu: gpuResourceID's upper half: Private %#llx, view %#llx, plane %#llx\n",
			       (unsigned long)raw, texture.gpuResourceID._impl >> 32, view.gpuResourceID._impl >> 32,
			       plane.gpuResourceID._impl >> 32);
			for (NSString *function in @[ @"bound", @"by_argument" ]) {
				run(q, library, function, "Private", format, texture, newPrivate(q, format, lanes));
				run(q, library, function, "view", format, view, newPrivate(q, format, lanes));
				run(q, library, function, "plane", format, plane, newOverPlane(device, format, lanes));
			}
		}
		runMapped(q, library);
		if (g_failures)
			printf("PLANES FAILED: %d checks\n", g_failures);
		else
			printf("PLANES OK\n");
		return g_failures ? 1 : 0;
	}
}
