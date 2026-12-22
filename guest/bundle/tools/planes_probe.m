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
		if (g_failures)
			printf("PLANES FAILED: %d checks\n", g_failures);
		else
			printf("PLANES OK\n");
		return g_failures ? 1 : 0;
	}
}
