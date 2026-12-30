/*
 * RgfxMetalDevice (Resources): see RgfxMetalDevice+Resources.h. The device's
 * MTLDevice resource creators, each a thin forwarder to a wrapper factory, routing
 * through `-serializer`. Each nil one answers is logged (noteNil). Our own ObjC++.
 */

#import "RgfxMetalDevice+Resources.h"
#include "RgfxLog.hpp"

#include "RgfxAngleCaller.hpp"
#import "RgfxBlockCall.h"
#import "RgfxBuffer.h"
#import "RgfxHeap.h"
#import "RgfxIOSurface.h"
#import "RgfxIndirectCommandBuffer.h"
#import "RgfxMetalPrivate.h"
#import "RgfxRasterizationRateMap.h"
#import "RgfxResidencySet.h"
#import "RgfxStateCache.h"
#import "RgfxTexture.h"
#import "RgfxUnsupported.h"

#include "RgfxObjectModel.hpp" // RGFX_OBJ_NONE
#include "RgfxRegion.hpp"
#include "RgfxSerializer.hpp"

#import <objc/message.h>
#include "RgfxGLCaller.hpp"

#include <cstdio>
#include <mutex>
#include <set>
#include <string>

namespace {

// A nil the device's creator `creator` answers for `cause`, asked for `asked` (rgfxNoteNil).
void noteNil(const char *creator, const char *cause, const std::string &asked)
{
	rgfxNoteNil(creator, cause, asked.c_str());
}

// What a texture's descriptor asks, its protection options among it where the descriptor has
// them (MTLTextureDescriptorInternal's protectionOptions, on 14.6.1).
std::string textureAsked(MTLTextureDescriptor *d)
{
	if (d == nil)
		return "no descriptor";
	const unsigned long long protection = rgfxProtectionAskedOf(d);
	char line[320];
	snprintf(line, sizeof(line),
	         "a texture of format %lu, type %lu, %lux%lux%lu, array length %lu, %lu levels, "
	         "%lu samples, usage 0x%lx, storage %lu, options 0x%lx, protection 0x%llx",
	         (unsigned long)d.pixelFormat, (unsigned long)d.textureType, (unsigned long)d.width,
	         (unsigned long)d.height, (unsigned long)d.depth, (unsigned long)d.arrayLength,
	         (unsigned long)d.mipmapLevelCount, (unsigned long)d.sampleCount,
	         (unsigned long)d.usage, (unsigned long)d.storageMode,
	         (unsigned long)d.resourceOptions, protection);
	return line;
}

// Why the device's texture creators, newTextureWithDescriptor: and newSharedTextureWithDescriptor:,
// answer nil for `descriptor` past Metal's validation, sending nothing; null where they go on.
// Metal's devices answer both creators alike (measured: oracle_shtex formats, the M3 Max and the
// AMD 5300M and Intel 630).
const char *noTextureCause(MTLTextureDescriptor *descriptor, RgfxMetalDevice *device)
{
	// None of options with bit 18, as the x86 Macs make none (RgfxMakesNoResourceOf).
	if (descriptor != nil && RgfxMakesNoResourceOf(descriptor.resourceOptions))
		return "options with bit 18";
	// None of a two-plane format but the XR10 ones, or Unspecialized, on an Apple GPU
	// (rgfxDeviceMakesNoTextureOf).
	if (rgfxDeviceMakesNoTextureOf(descriptor, device))
		return "a two-plane format or Unspecialized on an Apple GPU";
	// None of RGBA16Float_XR, as the AMD 5300M and the M3 Max make none
	// (rgfxDeviceMakesNoTextureOfFormat).
	if (descriptor != nil && rgfxDeviceMakesNoTextureOfFormat(descriptor.pixelFormat))
		return "RGBA16Float_XR";
	// None of more bytes than maxBufferLength, as the Intel 630 makes none
	// (rgfxTexturePastLength).
	if (descriptor != nil && rgfxTexturePastLength(descriptor, [device maxBufferLength]))
		return "more bytes than maxBufferLength";
	return nullptr;
}

// What a buffer's creator asks.
std::string bufferAsked(NSUInteger length, MTLResourceOptions options)
{
	char line[96];
	snprintf(line, sizeof(line), "a buffer of %lu bytes, options 0x%lx", (unsigned long)length,
	         (unsigned long)options);
	return line;
}

// Why a device buffer's factory answered nil for `length` and `options` (RgfxBuffer's
// bufferForDeviceWithLength:..., which says no more).
const char *bufferCause(NSUInteger length, MTLResourceOptions options, NSUInteger maxLength)
{
	if (length == 0)
		return "no bytes";
	if (maxLength != 0 && length > maxLength)
		return "more bytes than maxBufferLength";
	if (RgfxMakesNoResourceOf(options))
		return "options with bit 18";
	return "no room in the slabs, or the device never got the create";
}

// Lets `buffer` be drawn from a copy in the GPU's memory (RgfxChooseDrawCopies) where the code at
// `caller` is ANGLE's, the buffer is Shared, and the GPU has memory of its own. The process's copies
// take a quarter of what the GPU recommends at most: a driver may take memory past a full card's by
// moving what lies there out over the bus, the frame's own targets among it, where a mesh left in
// place costs its own reads alone.
void letDrawCopy(RgfxMetalDevice *device, id<MTLBuffer> buffer, MTLResourceOptions options,
                 const void *caller)
{
	if (buffer != nil && (options & MTLResourceStorageModeMask) == MTLResourceStorageModeShared &&
	    ![device hasUnifiedMemory] && rgfxCalledByAngle(caller))
		[(RgfxBuffer *)buffer rgfxLetDrawCopy:[device recommendedMaxWorkingSetSize] / 4];
}

// Why the device's no-copy buffer factory answered nil for `length` (RgfxBuffer's
// bufferWithBytesNoCopy:..., which says no more).
const char *noCopyCause(NSUInteger length, NSUInteger maxLength)
{
	if (length == 0)
		return "no bytes";
	if (maxLength != 0 && length > maxLength)
		return "more bytes than maxBufferLength";
	return "the buffer's factory made none";
}

} // namespace

@implementation RgfxMetalDevice (Resources)

// --- buffers -----------------------------------------------------------------

- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options
{
	// A Shared buffer in a slab of the device region, which the host sees in place, a Managed
	// one with its CPU copy there, a Private one the GPU's alone; none where Metal makes none, nor
	// where the region has no room (RgfxBuffer.h).
	// The OpenGL renderer's stream buffers lie in write-combined memory: a frame's data written
	// there takes no room in the CPU's caches from the app's own.
	const BOOL streamed = length >= kRgfxGLStreamBytes && options == 0 &&
	                      rgfxCalledByGLStreams(__builtin_return_address(0));
	id<MTLBuffer> buffer = [RgfxBuffer bufferForDeviceWithLength:length
	                                                     options:options
	                                                       bytes:nullptr
	                                                   maxLength:[self maxBufferLength]
	                                                   writeOnly:streamed
	                                                       slabs:[self slabs]
	                                                      device:self
	                                                  serializer:[self serializer]];
	if (buffer == nil)
		noteNil("newBufferWithLength:options:",
		        bufferCause(length, options, [self maxBufferLength]), bufferAsked(length, options));
	letDrawCopy(self, buffer, options, __builtin_return_address(0));
	return RgfxCounted(self, buffer);
}

- (id<MTLBuffer>)newBufferWithBytes:(const void *)pointer
                             length:(NSUInteger)length
                            options:(MTLResourceOptions)options
{
	// As newBufferWithLength:options:, its range seeded with the bytes; none for a Private one,
	// whose bytes Metal's validation refuses, nor for no bytes at all, which Metal's validation
	// refuses too and its copy faults at (measured on the M3 Max).
	if (pointer == nullptr) {
		noteNil("newBufferWithBytes:length:options:", "no bytes", bufferAsked(length, options));
		return nil;
	}
	id<MTLBuffer> buffer = [RgfxBuffer bufferForDeviceWithLength:length
	                                                     options:options
	                                                       bytes:pointer
	                                                   maxLength:[self maxBufferLength]
	                                                       slabs:[self slabs]
	                                                      device:self
	                                                  serializer:[self serializer]];
	if (buffer == nil)
		noteNil("newBufferWithBytes:length:options:",
		        (options & MTLResourceStorageModeMask) == MTLResourceStorageModePrivate
		            ? "bytes for a Private buffer"
		            : bufferCause(length, options, [self maxBufferLength]),
		        bufferAsked(length, options));
	letDrawCopy(self, buffer, options, __builtin_return_address(0));
	return RgfxCounted(self, buffer);
}

- (id<MTLBuffer>)newBufferWithBytesNoCopy:(void *)pointer
                                   length:(NSUInteger)length
                                  options:(MTLResourceOptions)options
                              deallocator:(void (^)(void *, NSUInteger))deallocator
{
	// Over the caller's bytes in place where they lie in a block of ours or the kext wires their
	// pages, else over a range of a slab synced with them; none past maxBufferLength, as the Intel
	// 630 makes none (RgfxBuffer.h).
	id<MTLBuffer> buffer = [RgfxBuffer bufferWithBytesNoCopy:pointer
	                                                  length:length
	                                                 options:options
	                                             deallocator:deallocator
	                                               maxLength:[self maxBufferLength]
	                                                  region:[self region]
	                                                   slabs:[self slabs]
	                                                  device:self
	                                              serializer:[self serializer]];
	if (buffer == nil)
		noteNil("newBufferWithBytesNoCopy:length:options:deallocator:",
		        noCopyCause(length, [self maxBufferLength]), bufferAsked(length, options));
	return RgfxCounted(self, buffer);
}

// --- textures ----------------------------------------------------------------

- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
{
	rgfxNoteProtectionAsk(descriptor);
	// Where Metal's validation ends the process, so does the bundle, sending nothing; and the
	// creators' nils past it (noTextureCause).
	rgfxEndAtInvalidTextureDescriptor(descriptor, self);
	const char *creator = "newTextureWithDescriptor:";
	if (const char *cause = noTextureCause(descriptor, self)) {
		noteNil(creator, cause, textureAsked(descriptor));
		return nil;
	}
	// A Managed texture's CPU copy is a Shared buffer of the slabs where the host reads a copy
	// wherever its buffer lies (RGFX_FEATURE_MANAGED_TEXTURE_SLABS), so the copies lie in the
	// Shared pool where the device has one, not the region every process shares; else a region block
	// (textureWithManagedDescriptor:, which makes none without its copy where one holds it).
	if (descriptor != nil && descriptor.storageMode == MTLStorageModeManaged &&
	    [self region] != nullptr && [self serializer] != nullptr) {
		const bool inSlabs = ([self caps]->features() & RGFX_FEATURE_MANAGED_TEXTURE_SLABS) != 0;
		BOOL copyRefused = NO;
		RgfxTexture *managed = [RgfxTexture textureWithManagedDescriptor:descriptor
		                                                          region:[self region]
		                                                           slabs:inSlabs ? [self slabs]
		                                                                         : nullptr
		                                                          device:self
		                                                      serializer:[self serializer]
		                                                     copyRefused:&copyRefused];
		if (managed == nil)
			noteNil(creator,
			        copyRefused ? "no memory for its CPU copy, or no resource id left: a Managed "
			                      "texture is never made without its CPU copy"
			                    : "no route, no resource id left, or the device never got the create",
			        textureAsked(descriptor));
		return RgfxCounted(self, managed);
	}
	RgfxTexture *texture = [RgfxTexture textureWithDescriptor:descriptor
	                                                     heap:RGFX_OBJ_NONE
	                                               heapOffset:0
	                                                   device:self
	                                               serializer:[self serializer]];
	if (texture == nil)
		noteNil(creator, "no route, no resource id left, or the device never got the create",
		        textureAsked(descriptor));
	return RgfxCounted(self, texture);
}

// A texture other processes open from its handles (newSharedTextureHandle): what the plain
// creator answers for a Private descriptor, nil for any other storage mode, as Metal's devices
// answer at Shared, Managed and Memoryless before validating anything else (measured:
// oracle_shtex refuse, the M3 Max and the AMD 5300M and Intel 630), and nil where the kext or the
// host carries no shared textures (rgfxTextureShare).
- (id<MTLTexture>)newSharedTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
{
	rgfxNoteProtectionAsk(descriptor);
	const char *creator = "newSharedTextureWithDescriptor:";
	if (descriptor != nil && descriptor.storageMode != MTLStorageModePrivate) {
		noteNil(creator, "a storage mode other than Private", textureAsked(descriptor));
		return nil;
	}
	rgfxEndAtInvalidTextureDescriptor(descriptor, self);
	if (const char *cause = noTextureCause(descriptor, self)) {
		noteNil(creator, cause, textureAsked(descriptor));
		return nil;
	}
	const RgfxTextureShareLink *share = [self rgfxTextureShare];
	if (share == nullptr) {
		noteNil(creator, "no shared textures on this kext or host", textureAsked(descriptor));
		return nil;
	}
	RgfxTexture *texture = [RgfxTexture sharedTextureWithDescriptor:descriptor
	                                                         device:self
	                                                     serializer:[self serializer]
	                                                          share:share];
	if (texture == nil)
		noteNil(creator, "no resource id left, or the device never got the create",
		        textureAsked(descriptor));
	return RgfxCounted(self, texture);
}

// The texture a handle of another process's shared texture (or this process's) names, opened in
// this process: nil for a nil handle, as the AMD 5300M and the M3 Max answer (the Intel 630 ends
// the process, which the device does not), and where the kext opens nothing for it.
- (id<MTLTexture>)newSharedTextureWithHandle:(MTLSharedTextureHandle *)sharedHandle
{
	const char *creator = "newSharedTextureWithHandle:";
	const RgfxTextureShareLink *share = [self rgfxTextureShare];
	if (sharedHandle == nil || share == nullptr) {
		noteNil(creator,
		        sharedHandle == nil ? "a nil handle" : "no shared textures on this kext or host",
		        "a shared texture");
		return nil;
	}
	RgfxTexture *texture = [RgfxTexture textureFromSharedHandle:sharedHandle
	                                                     device:self
	                                                 serializer:[self serializer]
	                                                      share:share];
	if (texture == nil)
		noteNil(creator, "a handle this process holds no token of, or one naming no texture",
		        "a shared texture");
	return RgfxCounted(self, texture);
}

- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                 iosurface:(IOSurfaceRef)iosurface
                                     plane:(NSUInteger)plane
{
	rgfxNoteProtectionAsk(descriptor);
	// Where Metal ends the process, so does the bundle, sending nothing; else over this
	// process's copy of the plane in the device region, synced with the surface's pages
	// (RgfxIOSurface.h).
	rgfxEndAtInvalidSurfaceTexture(descriptor, iosurface, plane, self);
	// None of a compressed format, nor of a subsampled two-plane one of an odd side that is
	// written, on an Apple GPU (rgfxSurfaceMakesNoTextureOf).
	if (rgfxSurfaceMakesNoTextureOf(descriptor, self)) {
		noteNil("newTextureWithDescriptor:iosurface:plane:",
		        "a compressed format, or an odd written two-plane one, on an Apple GPU",
		        textureAsked(descriptor));
		return nil;
	}
	return RgfxCounted(self, [RgfxIOSurfaceTexture textureWithDescriptor:descriptor
	                                                           iosurface:iosurface
	                                                               plane:plane
	                                                              region:[self region]
	                                                              device:self
	                                                          serializer:[self serializer]]);
}

// The same with a slice (measured: _MTLDevice's on macOS 27's x86-64 slice,
// `@48@0:8@16^{__IOSurface=}24Q32Q40`). On the M3 Max, slices 0, 1 and 2 of a one-plane surface
// each answer a texture over the surface's plane that reads what the plane's texture writes, so
// every slice answers the plane's texture.
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                 iosurface:(IOSurfaceRef)iosurface
                                     plane:(NSUInteger)plane
                                     slice:(NSUInteger)slice
{
	return [self newTextureWithDescriptor:descriptor iosurface:iosurface plane:plane];
}

// A tiled texture over the caller's bytes (measured: IOGPUMetalDevice's on macOS 27's x86-64 slice,
// `@64@0:8^v16Q24@?32@40Q48Q56`, and `@56@0:8^v16Q24@32Q40Q48` without the deallocator, which
// calls the first). The base makes a buffer of its own buffer class over the bytes and asks it
// for the texture (newTiledTextureWithDescriptor:offset:bytesPerRow:). Ours is the same over the
// device's no-copy buffer: a Shared one, as a tiled texture needs (RgfxBuffer.mm), with the
// descriptor's other resource options. The deallocator goes to that buffer, which calls it with
// the bytes and their length; one whose own signature takes other arguments is refused. So it is
// nil for bytes past maxBufferLength, as the buffer is, as the Intel 630 under macOS 26.7.1
// answers: made over bytes of its maxBufferLength, nil over a page more (oracle_errors bounds,
// tiled.L and tiled.L+P; the AMD 5300M makes both).
- (id<MTLTexture>)newTiledTextureWithBytesNoCopy:(void *)bytes
                                          length:(NSUInteger)length
                                     deallocator:(id)deallocator
                                      descriptor:(MTLTextureDescriptor *)descriptor
                                          offset:(NSUInteger)offset
                                     bytesPerRow:(NSUInteger)bytesPerRow
{
	rgfxNoteProtectionAsk(descriptor);
	const char *creator = "newTiledTextureWithBytesNoCopy:length:deallocator:descriptor:offset:"
	                      "bytesPerRow:";
	if (deallocator != nil &&
	    ![RgfxBlockArgumentTypes(deallocator) isEqualToArray:@[ @"^v", @"Q" ]]) {
		RGFX_UNSUPPORTED("tiled textures with a deallocator of another type");
		noteNil(creator, "a deallocator of another type", textureAsked(descriptor));
		return nil;
	}
	if (descriptor == nil) {
		noteNil(creator, "no descriptor", textureAsked(descriptor));
		return nil;
	}
	const MTLResourceOptions options =
	    (descriptor.resourceOptions & ~MTLResourceStorageModeMask) | MTLResourceStorageModeShared;
	id<MTLBuffer> buffer = [self newBufferWithBytesNoCopy:bytes
	                                               length:length
	                                              options:options
	                                          deallocator:deallocator];
	if (![(id)buffer isKindOfClass:[RgfxBuffer class]]) {
		noteNil(creator, "no buffer over the bytes", textureAsked(descriptor));
		return nil;
	}
	id<MTLTexture> texture =
	    [(id<RgfxMetalBufferInternals>)buffer newTiledTextureWithDescriptor:descriptor
	                                                                 offset:offset
	                                                            bytesPerRow:bytesPerRow];
	if (texture == nil)
		noteNil(creator, "the buffer's tiled texture creator made none", textureAsked(descriptor));
	return texture;
}

- (id<MTLTexture>)newTiledTextureWithBytesNoCopy:(void *)bytes
                                          length:(NSUInteger)length
                                      descriptor:(MTLTextureDescriptor *)descriptor
                                          offset:(NSUInteger)offset
                                     bytesPerRow:(NSUInteger)bytesPerRow
{
	return [self newTiledTextureWithBytesNoCopy:bytes
	                                     length:length
	                                deallocator:nil
	                                 descriptor:descriptor
	                                     offset:offset
	                                bytesPerRow:bytesPerRow];
}

// --- samplers ----------------------------------------------------------------

// An equal descriptor's sampler where the device holds it, as Metal's (RgfxStateCache.h); none
// where the wire handshake failed.
- (id<MTLSamplerState>)newSamplerStateWithDescriptor:(MTLSamplerDescriptor *)descriptor
{
	id<MTLSamplerState> state = [[self stateCache] samplerWithDescriptor:descriptor];
	if (state == nil)
		noteNil("newSamplerStateWithDescriptor:", "no state made", "a sampler");
	return state;
}

// --- depth/stencil state -----------------------------------------------------

// As newSamplerStateWithDescriptor:.
- (id<MTLDepthStencilState>)newDepthStencilStateWithDescriptor:(MTLDepthStencilDescriptor *)descriptor
{
	id<MTLDepthStencilState> state = [[self stateCache] depthStencilStateWithDescriptor:descriptor];
	if (state == nil)
		noteNil("newDepthStencilStateWithDescriptor:", "no state made", "a depth-stencil state");
	return state;
}

// --- indirect command buffers ------------------------------------------------

// Made on the host, the CPU's encodes as slots: in chunked pages blocks of the process's where the
// host takes them there, else in blocks of the process's region.
- (id<MTLIndirectCommandBuffer>)newIndirectCommandBufferWithDescriptor:
                                    (MTLIndirectCommandBufferDescriptor *)descriptor
                                                       maxCommandCount:(NSUInteger)maxCount
                                                               options:(MTLResourceOptions)options
{
	const char *creator = "newIndirectCommandBufferWithDescriptor:maxCommandCount:options:";
	char asked[96];
	snprintf(asked, sizeof(asked), "an indirect command buffer of %lu commands, options 0x%lx",
	         (unsigned long)maxCount, (unsigned long)options);
	const bool inPages = ([self caps]->features() & RGFX_FEATURE_ICB_SLOTS_IN_PAGES) != 0;
	id<MTLIndirectCommandBuffer> icb =
	    [RgfxIndirectCommandBuffer icbWithDescriptor:descriptor
	                                 maxCommandCount:maxCount
	                                         options:options
	                                          device:self
	                                      serializer:[self serializer]
	                                     slotsRegion:[self region]
	                                    slotsInPages:inPages];
	if (icb == nil)
		noteNil(creator, "the factory made none", asked);
	return RgfxCounted(self, icb);
}

// --- rasterization rate maps -------------------------------------------------

// Made on the host where it makes them (RATE_MAPS, which the kext takes for the bundle); nil
// where it does not, as a device that supports no layer count answers.
- (id<MTLRasterizationRateMap>)newRasterizationRateMapWithDescriptor:
    (MTLRasterizationRateMapDescriptor *)descriptor
{
	const char *creator = "newRasterizationRateMapWithDescriptor:";
	char asked[96];
	snprintf(asked, sizeof(asked), "a map of %lu layers over %lux%lu",
	         (unsigned long)descriptor.layerCount, (unsigned long)descriptor.screenSize.width,
	         (unsigned long)descriptor.screenSize.height);
	if (([self caps]->features() & RGFX_FEATURE_RATE_MAPS) == 0) {
		noteNil(creator, "the host makes none", asked);
		return nil;
	}
	id<MTLRasterizationRateMap> map = [RgfxRasterizationRateMap rateMapWithDescriptor:descriptor
	                                                                          device:self
	                                                                      serializer:[self serializer]];
	if (map == nil)
		noteNil(creator, "the factory made none", asked);
	return map;
}

// The base device's form of a screen size and its layers (`@56@0:8{?=QQQ}16Q40r^@48`), which
// Metal's public descriptor of the same arguments makes.
- (id<MTLRasterizationRateMap>)
    newRasterizationRateMapWithScreenSize:(MTLSize)screenSize
                               layerCount:(NSUInteger)layerCount
                                   layers:(const __unsafe_unretained id *)layers
{
	MTLRasterizationRateMapDescriptor *descriptor = [MTLRasterizationRateMapDescriptor
	    rasterizationRateMapDescriptorWithScreenSize:screenSize
	                                      layerCount:layerCount
	                                          layers:(MTLRasterizationRateLayerDescriptor *const *)layers];
	return [self newRasterizationRateMapWithDescriptor:descriptor];
}

// --- residency sets --------------------------------------------------------------------------

// The arm64 device makes a set, as Apple silicon's Metal does, and sets the error out to nil,
// whatever it held (measured: macOS 27.0.1, the M3 Max, AGXG15XFamilyResidencySet, a nil
// descriptor's among them; RgfxResidencySet.h). The x86 device answers nil and sets the error out
// to nil, as the x86 Macs do (measured: macOS 26.7.1, the AMD Radeon Pro 5300M and the Intel UHD
// 630: an error out holding an error before the call holds nil after it).
- (id<MTLResidencySet>)newResidencySetWithDescriptor:(MTLResidencySetDescriptor *)desc
                                               error:(NSError **)error
{
	if (error != nullptr)
		*error = nil;
#if RgfxMakesResidencySets
	return [[RgfxResidencySet alloc] initWithDevice:self descriptor:desc];
#else
	RGFX_UNSUPPORTED("residency sets on the x86 device, as the x86 Macs make none");
	return nil;
#endif
}

// The object Metal's base device inits a residency set of (`@16@0:8`; initWithDevice:descriptor:,
// as the M3 Max's AGXResidencySet answers it): the arm64 device's set, and nil on the x86 device,
// as its public form above.
- (id)allocResidencySet
{
#if RgfxMakesResidencySets
	return [RgfxResidencySet alloc];
#else
	RGFX_UNSUPPORTED("residency sets on the x86 device, as the x86 Macs make none");
	return nil;
#endif
}

// --- heaps -------------------------------------------------------------------

// A test's (guest/bundle/tools/heap_cases.m), which finds them by their selectors.
- (uint64_t)rgfxSharedHeapsToGpu
{
	return ::rgfxSharedHeapsToGpu();
}

- (uint64_t)rgfxSharedHeapsBack
{
	return ::rgfxSharedHeapsBack();
}

- (id<MTLHeap>)newHeapWithDescriptor:(MTLHeapDescriptor *)descriptor
{
	// A Shared heap lives in a block of the Shared pool where the device has one, else in the
	// device region, so the host sees its sub-resources in place, or is nil; any other storage
	// mode is a device heap (createHeap).
	id<MTLHeap> heap = [RgfxHeap heapForDeviceWithDescriptor:descriptor
	                                               maxLength:[self maxBufferLength]
	                                                  region:[self region]
	                                                    pool:[self rgfxPool]
	                                                  device:self
	                                              serializer:[self serializer]];
	if (heap == nil) {
		char asked[128];
		snprintf(asked, sizeof(asked), "a heap of %lu bytes, type %ld, storage %lu",
		         (unsigned long)descriptor.size, (long)descriptor.type,
		         (unsigned long)descriptor.storageMode);
		noteNil("newHeapWithDescriptor:", "the factory made none", asked);
	}
	return RgfxCounted(self, heap);
}

@end
