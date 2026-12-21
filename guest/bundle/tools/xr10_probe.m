// xr10_probe: whether the alpha a render pass stores in a two-plane XR10 surface reaches the
// surface, on the device a process gets (the guest's, or a Mac's own). A 'b3a8' IOSurface holds
// RGB10A8_2P_XR10 (format 550): 4 bytes of colour a texel in plane 0 and a byte of alpha a texel
// in plane 1. For each size and each alpha in turn:
//   write   a texture of the surface (usage ShaderRead and RenderTarget) and a view of it in its
//           own format; a pass clears the view to a colour and the alpha, and both are let go
//   read    a second texture and view of the surface, whose texels a kernel reads into a buffer
//   bytes   plane 1's bytes, under a read-only lock of the surface
// and, once every surface's cases ran, after kWait seconds in which nothing names a surface:
//   again   `read` and `bytes` once more, of the last alpha each surface was given
// The host keeps an image of a surface for 10 s after its last texture went
// (surface_cache/shapes.rs, UNREFERENCED_FOR), so `read`, right after `write`, may be served from
// that image and hold where the surface's bytes do not; `again` waits it out. An alpha of 0 says
// nothing of bytes that were 0 before it, so the last alpha is not 0.
//
//   xr10_probe      runs every case; prints a line a case and FAIL for each check that does not
//                   hold, and exits 0 where all hold
//
// For an arm64 guest or an Apple-silicon Mac: the x86 Macs' Metal ends the process at the format.
// Build on a Mac, never on the guest:
//   xcrun clang -arch arm64 -mmacosx-version-min=14.0 -fobjc-arc -O2 -Wall -Wextra -Werror \
//       xr10_probe.m -framework Foundation -framework Metal -framework IOSurface -o xr10_probe
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurfaceRef.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

static const MTLPixelFormat kXR10TwoPlane = (MTLPixelFormat)550;
static const uint32_t kSurfaceFormat = 'b3a8';
static const unsigned kWait = 12;
static int g_failures;

static bool check(bool ok, const char *what)
{
	if (!ok) {
		printf("FAIL: %s\n", what);
		g_failures++;
	}
	return ok;
}

// A 'b3a8' surface of two whole planes, every byte 0.
static IOSurfaceRef makeSurface(size_t w, size_t h) CF_RETURNS_RETAINED
{
	const size_t colourRow = IOSurfaceAlignProperty(kIOSurfaceBytesPerRow, w * 4);
	const size_t alphaRow = IOSurfaceAlignProperty(kIOSurfaceBytesPerRow, w);
	const size_t colourSize = IOSurfaceAlignProperty(kIOSurfaceAllocSize, colourRow * h);
	const size_t size = IOSurfaceAlignProperty(kIOSurfaceAllocSize, colourSize + alphaRow * h);
	NSDictionary *properties = @{
		(id)kIOSurfaceWidth : @(w),
		(id)kIOSurfaceHeight : @(h),
		(id)kIOSurfacePixelFormat : @(kSurfaceFormat),
		(id)kIOSurfaceAllocSize : @(size),
		(id)kIOSurfacePlaneInfo : @[
			@{
				(id)kIOSurfacePlaneWidth : @(w),
				(id)kIOSurfacePlaneHeight : @(h),
				(id)kIOSurfacePlaneBytesPerElement : @4,
				(id)kIOSurfacePlaneBytesPerRow : @(colourRow),
				(id)kIOSurfacePlaneOffset : @0,
				(id)kIOSurfacePlaneSize : @(colourRow * h),
			},
			@{
				(id)kIOSurfacePlaneWidth : @(w),
				(id)kIOSurfacePlaneHeight : @(h),
				(id)kIOSurfacePlaneBytesPerElement : @1,
				(id)kIOSurfacePlaneBytesPerRow : @(alphaRow),
				(id)kIOSurfacePlaneOffset : @(colourSize),
				(id)kIOSurfacePlaneSize : @(alphaRow * h),
			},
		],
	};
	IOSurfaceRef s = IOSurfaceCreate((__bridge CFDictionaryRef)properties);
	if (s && IOSurfaceLock(s, 0, NULL) == kIOReturnSuccess) {
		memset(IOSurfaceGetBaseAddressOfPlane(s, 0), 0, colourRow * h);
		memset(IOSurfaceGetBaseAddressOfPlane(s, 1), 0, alphaRow * h);
		IOSurfaceUnlock(s, 0, NULL);
	}
	return s;
}

// A view, in its own format, of a new texture over the surface's plane 0. The view holds the
// texture, so letting the view go lets both go.
static id<MTLTexture> newViewOf(id<MTLDevice> device, IOSurfaceRef s)
{
	MTLTextureDescriptor *d =
	    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:kXR10TwoPlane
	                                                       width:IOSurfaceGetWidth(s)
	                                                      height:IOSurfaceGetHeight(s)
	                                                   mipmapped:NO];
	d.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
	id<MTLTexture> texture = [device newTextureWithDescriptor:d iosurface:s plane:0];
	if (!check(texture != nil, "a 550 texture over plane 0 of a 'b3a8' surface is made"))
		return nil;
	id<MTLTexture> view = [texture newTextureViewWithPixelFormat:kXR10TwoPlane];
	check(view != nil, "a view of it in its own format is made");
	return view;
}

static bool finish(id<MTLCommandBuffer> cb)
{
	[cb commit];
	[cb waitUntilCompleted];
	return check(cb.status == MTLCommandBufferStatusCompleted, "the command buffer completes");
}

static bool clearTo(id<MTLCommandQueue> q, IOSurfaceRef s, const float c[4])
{
	id<MTLTexture> view = newViewOf(q.device, s);
	if (!view)
		return false;
	MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
	rp.colorAttachments[0].texture = view;
	rp.colorAttachments[0].loadAction = MTLLoadActionClear;
	rp.colorAttachments[0].storeAction = MTLStoreActionStore;
	rp.colorAttachments[0].clearColor = MTLClearColorMake(c[0], c[1], c[2], c[3]);
	id<MTLCommandBuffer> cb = [q commandBuffer];
	[[cb renderCommandEncoderWithDescriptor:rp] endEncoding];
	return finish(cb);
}

// The texels a kernel reads from the surface through a texture and view of its own whose colour
// and whose alpha are `c`'s, in `colour` and `alpha`.
static bool readBack(id<MTLCommandQueue> q, id<MTLComputePipelineState> kernel, IOSurfaceRef s,
                     const float c[4], size_t *colour, size_t *alpha, float first[4])
{
	const size_t w = IOSurfaceGetWidth(s), h = IOSurfaceGetHeight(s);
	id<MTLTexture> view = newViewOf(q.device, s);
	id<MTLBuffer> out = [q.device newBufferWithLength:w * h * 4 * sizeof(float)
	                                          options:MTLResourceStorageModeShared];
	if (!view || !check(out != nil, "the read-back buffer is made"))
		return false;
	id<MTLCommandBuffer> cb = [q commandBuffer];
	id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
	[e setComputePipelineState:kernel];
	[e setTexture:view atIndex:0];
	[e setBuffer:out offset:0 atIndex:0];
	[e dispatchThreads:MTLSizeMake(w, h, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
	[e endEncoding];
	if (!finish(cb))
		return false;
	const float *t = out.contents;
	memcpy(first, t, 4 * sizeof(float));
	*colour = *alpha = 0;
	for (size_t i = 0; i < w * h; i++, t += 4) {
		// The format's colour steps are 1/510, its alpha's 1/255.
		*colour += fabsf(t[0] - c[0]) < 0.004f && fabsf(t[1] - c[1]) < 0.004f &&
		           fabsf(t[2] - c[2]) < 0.004f;
		*alpha += fabsf(t[3] - c[3]) < 0.003f;
	}
	return true;
}

// The bytes of plane 1 that are `want`, of its texels.
static size_t alphaBytes(IOSurfaceRef s, uint8_t want)
{
	size_t n = 0;
	if (!check(IOSurfaceLock(s, kIOSurfaceLockReadOnly, NULL) == kIOReturnSuccess,
	           "the surface locks"))
		return 0;
	const uint8_t *base = IOSurfaceGetBaseAddressOfPlane(s, 1);
	const size_t row = IOSurfaceGetBytesPerRowOfPlane(s, 1);
	for (size_t y = 0; y < IOSurfaceGetHeight(s); y++)
		for (size_t x = 0; x < IOSurfaceGetWidth(s); x++)
			n += base[y * row + x] == want;
	IOSurfaceUnlock(s, kIOSurfaceLockReadOnly, NULL);
	return n;
}

// `read` and `bytes` of the surface, cleared to `c`, whose alpha is `alpha` of 255. `when` is what
// the case's line says of its time.
static void readCase(id<MTLCommandQueue> q, id<MTLComputePipelineState> kernel, IOSurfaceRef s,
                     const float c[4], uint8_t alpha, const char *when)
{
	const size_t w = IOSurfaceGetWidth(s), h = IOSurfaceGetHeight(s);
	size_t colour = 0, alphas = 0;
	float first[4] = {0};
	@autoreleasepool {
		if (kernel)
			readBack(q, kernel, s, c, &colour, &alphas, first);
	}
	const size_t bytes = alphaBytes(s, alpha);
	printf("xr10_probe: %zux%zu alpha %u%s: of %zu texels, colour read %zu, alpha read %zu, "
	       "alpha bytes %zu; first texel %.4f %.4f %.4f %.4f\n",
	       w, h, alpha, when, w * h, colour, alphas, bytes, first[0], first[1], first[2], first[3]);
	check(colour == w * h, "every texel's colour is read as it was cleared");
	check(alphas == w * h, "every texel's alpha is read as it was cleared");
	check(bytes == w * h, "every byte of the alpha plane is the cleared alpha");
}

int main(void)
{
	setvbuf(stdout, NULL, _IOLBF, 0);
	@autoreleasepool {
		id<MTLDevice> device = MTLCreateSystemDefaultDevice();
		id<MTLCommandQueue> q = [device newCommandQueue];
		if (!check(q != nil, "the device and a queue are made"))
			return 1;
		printf("xr10_probe: device %s\n", device.name.UTF8String);
		NSError *error = nil;
		id<MTLLibrary> library = [device
		    newLibraryWithSource:@"#include <metal_stdlib>\n"
		                          "using namespace metal;\n"
		                          "kernel void texels(texture2d<float, access::read> t\n"
		                          "                       [[texture(0)]],\n"
		                          "                   device float4 *out [[buffer(0)]],\n"
		                          "                   uint2 at [[thread_position_in_grid]])\n"
		                          "{ out[at.y * t.get_width() + at.x] = t.read(at); }\n"
		                 options:nil
		                   error:&error];
		id<MTLFunction> function = [library newFunctionWithName:@"texels"];
		id<MTLComputePipelineState> kernel =
		    function ? [device newComputePipelineStateWithFunction:function error:&error] : nil;
		if (!check(kernel != nil, "the kernel is made")) {
			// The surface's own bytes still say what the pass stored: the cases go on.
			printf("xr10_probe: no kernel, so no texel is read back\n");
		}
		static const size_t sizes[][2] = {{64, 64}, {200, 120}, {1024, 640}};
		static const uint8_t alphas[] = {255, 0, 128, 255};
		enum { kSizes = sizeof sizes / sizeof *sizes, kAlphas = sizeof alphas };
		float c[4] = {0.25f, 0.5f, 0.75f, 0};
		IOSurfaceRef surfaces[kSizes];
		for (size_t i = 0; i < kSizes; i++) {
			surfaces[i] = makeSurface(sizes[i][0], sizes[i][1]);
			if (!check(surfaces[i] != NULL, "the surface is made"))
				continue;
			for (size_t a = 0; a < kAlphas; a++) {
				bool cleared;
				c[3] = alphas[a] / 255.0f;
				@autoreleasepool {
					cleared = clearTo(q, surfaces[i], c);
				}
				if (cleared)
					readCase(q, kernel, surfaces[i], c, alphas[a], "");
			}
		}
		sleep(kWait);
		for (size_t i = 0; i < kSizes; i++) {
			if (!surfaces[i])
				continue;
			readCase(q, kernel, surfaces[i], c, alphas[kAlphas - 1], " again");
			CFRelease(surfaces[i]);
		}
	}
	printf("xr10_probe: %s, %d checks failed\n", g_failures ? "RED" : "OK", g_failures);
	return g_failures != 0;
}
