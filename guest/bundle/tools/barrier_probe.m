// barrier_probe: whether a draw behind a render encoder's memory barrier reads what it should of
// the textures its own pass renders, on the device a process gets (the guest's, or a Mac's own).
//
// Each case is one pass that loads and stores two colour attachments, the probed texture (R8Unorm)
// and an RGBA8Unorm one, over four columns of kColumn texels:
//   before  a pass of its own writes a pattern, another value each texel, over the probed texture
//   paint   the first draw covers column 0: a flat value into both attachments, and from its
//           fragments a value of each texel into a buffer and into another texture
//   barrier the case's: none, a scope, or named resources
//   read    the second draw covers column 2, and samples the probed texture, which it renders
//           itself: column 1, which no draw of the pass touches, or, behind a barrier over render
//           targets, column 0, as painted. It writes the sample inverted into both attachments, and
//           what the first draw left in the buffer and the other texture, where the barrier covers
//           them, into two channels of the second attachment
// Every texel of both attachments is then compared, column 3 with what it held before.
//
// The probed texture is an ordinary Private one, and then the luma plane of a '420v' IOSurface. An
// NVIDIA host whose video imports the guest's surfaces renders that plane, beside an attachment
// that is not such a plane, in an image of its own that it copies back as the pass ends (the
// runtime's stand-in). So a draw reads the plane as it was before the pass, and one behind a
// barrier over render targets, which asks for more, is refused: its column keeps what it held.
// There the case "another texture" tells the two ways a guest can send
// memoryBarrierWithResources: apart. A barrier over the kinds of the resources would cover render
// targets, and its draw would be refused; one that names them does not, and the draw lands. On any
// other device no draw is refused, and both ways read alike.
//
//   barrier_probe           runs every case; prints a line a case with what the first wrong texel
//                           read, then BARRIER_OK, or BARRIER_BAD with the count of wrong cases,
//                           and exits 0 where all hold. The plane's draws behind a barrier over
//                           render targets may be refused, both of them or neither
//   barrier_probe -refuses  they must be refused, or the run is BARRIER_BAD: without a refusal
//                           the cases do not tell which barrier was sent
//
// For an x86-64 process: Apple silicon takes no barrier after the fragment stage in a native one,
// where the cases fail, and all hold in this binary under Rosetta.
// Build on a Mac, never on the guest:
//   xcrun clang -arch x86_64 -mmacosx-version-min=11.0 -fobjc-arc -O2 -Wall -Wextra -Werror \
//       barrier_probe.m -framework Foundation -framework Metal -framework IOSurface -o barrier_probe
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurfaceRef.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { kColumn = 64, kWidth = 4 * kColumn, kHeight = 128 };
static const uint8_t kPainted = 240;

static NSString *const kSource = @"\n\
#include <metal_stdlib>\n\
using namespace metal;\n\
struct Vertex { float4 at [[position]]; };\n\
struct Reads { uint from; uint covered; };\n\
struct Both { float plane [[color(0)]]; float4 beside [[color(1)]]; };\n\
vertex Vertex whole(uint i [[vertex_id]]) {\n\
  return { float4(i == 1 ? 3 : -1, i == 2 ? 3 : -1, 0, 1) };\n\
}\n\
fragment float before(Vertex in [[stage_in]]) {\n\
  const uint2 at = uint2(in.at.xy);\n\
  return float((at.x * 3 + at.y * 5) % 199 + 20) / 255;\n\
}\n\
fragment Both paint(Vertex in [[stage_in]], device uint *left [[buffer(0)]],\n\
                    texture2d<float, access::write> other [[texture(0)]]) {\n\
  const uint2 at = uint2(in.at.xy);\n\
  left[at.y * 64 + at.x] = (at.x * 7 + at.y) % 251;\n\
  other.write(float4(float((at.x + at.y * 11) % 241) / 255), at);\n\
  return { 240.0 / 255, float4(240.0 / 255) };\n\
}\n\
fragment Both read(Vertex in [[stage_in]], device const uint *left [[buffer(0)]],\n\
                   constant Reads &r [[buffer(1)]],\n\
                   texture2d<float, access::sample> plane [[texture(0)]],\n\
                   texture2d<float, access::sample> other [[texture(1)]]) {\n\
  constexpr sampler nearest_s(coord::pixel, filter::nearest, address::clamp_to_edge);\n\
  const uint2 at = uint2(in.at.xy), in_column = uint2(at.x % 64, at.y);\n\
  const float2 from = float2(in_column.x + r.from * 64, at.y) + 0.5;\n\
  const float inverted = 1 - plane.sample(nearest_s, from).r;\n\
  const float g = r.covered & 1 ? float(left[at.y * 64 + in_column.x]) / 255 : 0;\n\
  const float b = r.covered & 2 ? other.read(in_column).r : 0;\n\
  return { inverted, float4(inverted, g, b, 1) };\n\
}\n";

enum Barrier {
	kNone, kScopeBuffers, kBuffer, kOther, kBufferAndOther, kScopeTargets, kItself, kBarriers
};
static const struct {
	const char *name;
	unsigned covered; // the buffer 1, the other texture 2
	bool targets;     // it covers what the pass renders
} kCases[kBarriers] = {
    [kNone] = {"no barrier", 0, false},
    [kScopeBuffers] = {"memoryBarrierWithScope: buffers", 1, false},
    [kBuffer] = {"memoryBarrierWithResources: a buffer", 1, false},
    [kOther] = {"memoryBarrierWithResources: another texture", 2, false},
    [kBufferAndOther] = {"memoryBarrierWithResources: both", 3, false},
    [kScopeTargets] = {"memoryBarrierWithScope: render targets", 0, true},
    [kItself] = {"memoryBarrierWithResources: the texture itself", 0, true},
};

typedef struct {
	id<MTLDevice> device;
	id<MTLCommandQueue> queue;
	id<MTLRenderPipelineState> before, paint, read;
} Gpu;

static int g_failures;

static bool check(bool ok, const char *what)
{
	if (!ok) {
		printf("FAIL: %s\n", what);
		g_failures++;
	}
	return ok;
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

static id<MTLRenderPipelineState> pipeline(id<MTLDevice> device, id<MTLLibrary> library,
                                           NSString *fragment, bool beside)
{
	MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
	d.vertexFunction = [library newFunctionWithName:@"whole"];
	d.fragmentFunction = [library newFunctionWithName:fragment];
	d.colorAttachments[0].pixelFormat = MTLPixelFormatR8Unorm;
	if (beside)
		d.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA8Unorm;
	NSError *error = nil;
	id<MTLRenderPipelineState> state = [device newRenderPipelineStateWithDescriptor:d error:&error];
	if (state == nil)
		printf("%s: %s\n", fragment.UTF8String, error.description.UTF8String);
	return state;
}

static id<MTLTexture> newTexture(id<MTLDevice> device, MTLPixelFormat format, NSUInteger width,
                                 MTLTextureUsage usage, IOSurfaceRef surface)
{
	MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
	                                                                             width:width
	                                                                            height:kHeight
	                                                                         mipmapped:NO];
	d.usage = usage;
	if (surface != NULL)
		return [device newTextureWithDescriptor:d iosurface:surface plane:0];
	d.storageMode = MTLStorageModePrivate;
	return [device newTextureWithDescriptor:d];
}

// A '420v' surface: kWidth by kHeight bytes of luma, and half that each way of chroma pairs.
static IOSurfaceRef makeSurface(void) CF_RETURNS_RETAINED
{
	const size_t row = IOSurfaceAlignProperty(kIOSurfaceBytesPerRow, kWidth);
	const size_t luma = IOSurfaceAlignProperty(kIOSurfaceAllocSize, row * kHeight);
	const size_t size = IOSurfaceAlignProperty(kIOSurfaceAllocSize, luma + row * (kHeight / 2));
	return IOSurfaceCreate((__bridge CFDictionaryRef) @{
		(id)kIOSurfaceWidth : @(kWidth),
		(id)kIOSurfaceHeight : @(kHeight),
		(id)kIOSurfacePixelFormat : @((uint32_t)'420v'),
		(id)kIOSurfaceAllocSize : @(size),
		(id)kIOSurfacePlaneInfo : @[
			@{
				(id)kIOSurfacePlaneWidth : @(kWidth),
				(id)kIOSurfacePlaneHeight : @(kHeight),
				(id)kIOSurfacePlaneBytesPerElement : @1,
				(id)kIOSurfacePlaneBytesPerRow : @(row),
				(id)kIOSurfacePlaneOffset : @0,
				(id)kIOSurfacePlaneSize : @(row * kHeight),
			},
			@{
				(id)kIOSurfacePlaneWidth : @(kWidth / 2),
				(id)kIOSurfacePlaneHeight : @(kHeight / 2),
				(id)kIOSurfacePlaneBytesPerElement : @2,
				(id)kIOSurfacePlaneBytesPerRow : @(row),
				(id)kIOSurfacePlaneOffset : @(luma),
				(id)kIOSurfacePlaneSize : @(row * (kHeight / 2)),
			},
		],
	});
}

static void column(id<MTLRenderCommandEncoder> enc, NSUInteger n)
{
	[enc setScissorRect:(MTLScissorRect){.x = n * kColumn, .y = 0, .width = kColumn, .height = kHeight}];
	[enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
}

static uint8_t patternAt(unsigned x, unsigned y)
{
	return (uint8_t)((x * 3 + y * 5) % 199 + 20);
}

// Whether each texel of the attachments holds what the case should leave, its second draw landed
// or, where `refused`, not: the first that does not is in `why`.
static bool holds(const uint8_t *plane, const uint8_t *beside, enum Barrier c, bool refused,
                  char why[160])
{
	for (unsigned y = 0; y < kHeight; y++)
		for (unsigned x = 0; x < kWidth; x++) {
			const unsigned in = x % kColumn;
			uint8_t p = patternAt(x, y), b[4] = {0, 0, 0, 0};
			if (x < kColumn) {
				p = kPainted;
				memset(b, kPainted, 4);
			} else if (x / kColumn == 2 && !refused) {
				p = 255 - (kCases[c].targets ? kPainted : patternAt(in + kColumn, y));
				b[0] = p;
				b[1] = kCases[c].covered & 1 ? (in * 7 + y) % 251 : 0;
				b[2] = kCases[c].covered & 2 ? (in + y * 11) % 241 : 0;
				b[3] = 255;
			}
			const uint8_t got = plane[y * kWidth + x], *g = beside + (y * kWidth + x) * 4;
			if (got == p && memcmp(g, b, 4) == 0)
				continue;
			snprintf(why, 160, "texel (%u, %u): %u and (%u, %u, %u, %u), want %u and (%u, %u, %u, %u)",
			         x, y, got, g[0], g[1], g[2], g[3], p, b[0], b[1], b[2], b[3]);
			return false;
		}
	return true;
}

// Runs the case `c` over the texture `t`; answers whether its second draw was refused.
static bool run(const Gpu *gpu, id<MTLTexture> t, bool plane, enum Barrier c)
{
	char name[128];
	snprintf(name, sizeof name, "%s, %s", plane ? "a surface's plane" : "a texture", kCases[c].name);
	const MTLTextureUsage target = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
	id<MTLTexture> beside = newTexture(gpu->device, MTLPixelFormatRGBA8Unorm, kWidth, target, NULL);
	id<MTLTexture> other = newTexture(gpu->device, MTLPixelFormatRGBA8Unorm, kColumn,
	                                  MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, NULL);
	id<MTLBuffer> left = [gpu->device newBufferWithLength:kColumn * kHeight * 4
	                                              options:MTLResourceStorageModePrivate];
	id<MTLBuffer> out = [gpu->device newBufferWithLength:kWidth * kHeight * 5
	                                             options:MTLResourceStorageModeShared];
	if (!check(beside != nil && other != nil && left != nil && out != nil, name))
		return false;
	memset(out.contents, 0xa5, out.length);

	// Each part in a command buffer of its own: the pattern, the pass, the texels' way out.
	id<MTLCommandBuffer> cb = [gpu->queue commandBuffer];
	MTLRenderPassDescriptor *p = [MTLRenderPassDescriptor renderPassDescriptor];
	p.colorAttachments[0].texture = t;
	p.colorAttachments[0].loadAction = MTLLoadActionDontCare;
	p.colorAttachments[0].storeAction = MTLStoreActionStore;
	id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:p];
	[enc setRenderPipelineState:gpu->before];
	[enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
	[enc endEncoding];
	if (!finish(cb, name))
		return false;

	cb = [gpu->queue commandBuffer];
	p.colorAttachments[0].loadAction = MTLLoadActionLoad;
	p.colorAttachments[1].texture = beside;
	p.colorAttachments[1].loadAction = MTLLoadActionClear;
	p.colorAttachments[1].clearColor = MTLClearColorMake(0, 0, 0, 0);
	p.colorAttachments[1].storeAction = MTLStoreActionStore;
	enc = [cb renderCommandEncoderWithDescriptor:p];
	[enc setRenderPipelineState:gpu->paint];
	[enc setFragmentBuffer:left offset:0 atIndex:0];
	[enc setFragmentTexture:other atIndex:0];
	column(enc, 0);
	const MTLRenderStages after = MTLRenderStageFragment, until = MTLRenderStageFragment;
	if (c == kScopeBuffers || c == kScopeTargets) {
		[enc memoryBarrierWithScope:c == kScopeBuffers ? MTLBarrierScopeBuffers : MTLBarrierScopeRenderTargets
		                afterStages:after
		               beforeStages:until];
	} else if (c != kNone) {
		id<MTLResource> first = left;
		if (c == kOther || c == kItself)
			first = c == kOther ? other : t;
		const id<MTLResource> named[2] = {first, other};
		[enc memoryBarrierWithResources:named
		                          count:c == kBufferAndOther ? 2 : 1
		                    afterStages:after
		                   beforeStages:until];
	}
	const uint32_t reads[2] = {kCases[c].targets ? 0 : 1, kCases[c].covered};
	[enc setRenderPipelineState:gpu->read];
	[enc setFragmentBytes:reads length:sizeof reads atIndex:1];
	[enc setFragmentTexture:t atIndex:0];
	[enc setFragmentTexture:other atIndex:1];
	column(enc, 2);
	[enc endEncoding];
	if (!finish(cb, name))
		return false;

	cb = [gpu->queue commandBuffer];
	id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
	const id<MTLTexture> from[2] = {t, beside};
	for (unsigned i = 0; i < 2; i++) {
		const NSUInteger row = i ? kWidth * 4 : kWidth;
		[blit copyFromTexture:from[i] sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
		           sourceSize:MTLSizeMake(kWidth, kHeight, 1) toBuffer:out
		    destinationOffset:i * kWidth * kHeight destinationBytesPerRow:row
		    destinationBytesPerImage:row * kHeight];
	}
	[blit endEncoding];
	if (!finish(cb, name))
		return false;

	const uint8_t *texels = out.contents, *second = texels + kWidth * kHeight;
	char why[160] = "";
	if (holds(texels, second, c, false, why)) {
		printf("ok: %s: the draw reads %s\n", name,
		       kCases[c].targets ? "what the pass painted" : "what the texture held before the pass");
		return false;
	}
	char unlike[160];
	if (plane && kCases[c].targets && holds(texels, second, c, true, unlike)) {
		printf("ok: %s: the draw is refused, all else holds\n", name);
		return true;
	}
	printf("FAIL: %s: %s%s\n", name, why,
	       holds(texels, second, c, true, unlike) ? " (the second draw is missing)" : "");
	g_failures++;
	return false;
}

int main(int argc, char **argv)
{
	@autoreleasepool {
		const bool must = argc > 1 && strcmp(argv[1], "-refuses") == 0;
		setvbuf(stdout, NULL, _IOLBF, 0);
		Gpu gpu = {.device = MTLCreateSystemDefaultDevice()};
		if (gpu.device == nil) {
			printf("BARRIER_BAD: no Metal device\n");
			return 1;
		}
		printf("device: %s\n", gpu.device.name.UTF8String);
		gpu.queue = [gpu.device newCommandQueue];
		NSError *error = nil;
		id<MTLLibrary> library = [gpu.device newLibraryWithSource:kSource options:nil error:&error];
		if (library == nil)
			printf("the shaders: %s\n", error.description.UTF8String);
		gpu.before = pipeline(gpu.device, library, @"before", false);
		gpu.paint = pipeline(gpu.device, library, @"paint", true);
		gpu.read = pipeline(gpu.device, library, @"read", true);
		if (gpu.before == nil || gpu.paint == nil || gpu.read == nil) {
			printf("BARRIER_BAD: no pipelines\n");
			return 1;
		}
		unsigned refused = 0;
		for (unsigned plane = 0; plane < 2; plane++) {
			IOSurfaceRef surface = plane ? makeSurface() : NULL;
			id<MTLTexture> t = newTexture(gpu.device, MTLPixelFormatR8Unorm, kWidth,
			                              MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead,
			                              surface);
			if (check(t != nil && (surface != NULL || !plane), "the probed texture is made"))
				for (enum Barrier c = 0; c < kBarriers; c++)
					@autoreleasepool {
						refused += run(&gpu, t, plane, c);
					}
			t = nil;
			if (surface != NULL)
				CFRelease(surface);
		}
		printf("refused behind a barrier over render targets: %u of 2\n", refused);
		check(refused != 1, "both draws are refused, or neither");
		if (must)
			check(refused == 2, "this device refuses both draws");
		if (g_failures == 0)
			printf("BARRIER_OK\n");
		else
			printf("BARRIER_BAD: %d wrong, see each FAIL above\n", g_failures);
		return g_failures != 0;
	}
}
