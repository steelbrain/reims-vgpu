/*
 * pool_less_tests.mm: the bundle's reads through a pointer into an object leave the object in no
 * autorelease pool (src/RgfxBuffer.h, RgfxBufferContents; tests/bundle_autorelease_check.py checks
 * the built bundle for every such read). Each case runs on a std::thread, which has no autorelease
 * pool of its own, as an app's engine thread runs: an object parked in the thread's pool lives
 * until the thread ends, so each case checks, before its thread ends, that what the bundle read
 * went with its last reference: the host was sent its OBJECT_DESTROY, or a weak reference to it
 * reads nil. A Managed texture's CPU copy, an upload chunk, a CPU copy's staging buffer, a rate
 * map's copy (the app's buffer and the map's scratch), and the plugin data a function is made
 * with; and a loop of 100 Managed 1920 x 1080 textures made and freed, of whose CPU copies at
 * most two live at once.
 *
 * At a full Shared pool (FullPool), no upload is dropped: a Managed texture whose CPU copy has no
 * room is not made, one of a format no copy holds is, and a CPU copy whose staging buffer the
 * pool refuses goes through the device's reserve in slices, a Shared texture's, rows wider than
 * the reserve, a texture over a buffer past its length and a tiled texture's other levels. The
 * reserve is made as the device starts and asked of the host; refused then, it is made once more
 * at need, and the process ends where that is refused too.
 *
 * `shell_tests --pool-less NAME` runs one case alone (managed, chunk, staging, ratemap, data,
 * count, fullmanaged, depthmanaged, fullreplace, fullwide, fullpastlen, fulltiled, reserve,
 * reserveneed); `make test` runs them all among the shell tests, and the reserve's end at need,
 * `--dies copy-reserve-refused`, among the death checks.
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <set>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#import "RgfxBuffer.h"
#import "RgfxFunction.h"
#import "RgfxMetalPrivate.h"
#import "RgfxRasterizationRateMap.h"
#import "RgfxTexture.h"
#import "RgfxUploads.h"

#include "RgfxObjectModel.hpp"
#include "RgfxRegion.hpp"
#include "RgfxRingWriter.hpp"
#include "RgfxSerializer.hpp"
#include "RgfxSlabs.hpp"
#include "reims_graphics_wire.h"
#include "rgfx_test_ring.hpp" // CHECK, g_checks, TestRing

// The macOS 27 SDK deprecates Managed storage, which the x86-64 guests still have.
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

namespace {

struct Fixture {
	TestRing &ring;
	RgfxRingWriter &writer;
	RgfxIdSpace &ids;
	RgfxSerializer &ser;

	Fixture()
	    : ring(*new TestRing(0x10000)),
	      writer(*new RgfxRingWriter(ring.base(), ring.dataSize, RGFX_CONTROL_RING_ID,
	                                 TestRing::doorbell, nullptr)),
	      ids(*new RgfxIdSpace()), ser(*new RgfxSerializer(writer, ids))
	{
		ring.setConsumerIdle(1);
	}
};

// What the ring holds, read off it: each message's type and obj_id, in order.
struct Sent {
	std::vector<std::pair<uint32_t, uint64_t>> messages;

	void read(TestRing &ring)
	{
		RgfxMsgHeader h = {};
		std::vector<uint8_t> bytes;
		while (ring.next(&h, &bytes)) {
			uint64_t obj = 0;
			if (bytes.size() >= sizeof(h) + sizeof(obj))
				std::memcpy(&obj, bytes.data() + sizeof(h), sizeof(obj));
			messages.emplace_back(h.type, obj);
		}
	}
	// The obj_id of the last message of `type`, 0 for none.
	uint64_t last(uint32_t type) const
	{
		for (auto it = messages.rbegin(); it != messages.rend(); ++it)
			if (it->first == type)
				return it->second;
		return 0;
	}
	bool destroyed(uint64_t obj) const
	{
		for (const auto &m : messages)
			if (m.first == RGFX_CMD_OBJECT_DESTROY && m.second == obj)
				return true;
		return false;
	}
};

// Runs `body` on a thread of its own, which has no autorelease pool, and waits for it.
void onThreadWithNoPool(const std::function<void()> &body)
{
	std::thread t(body);
	t.join();
}

// The region's blocks placed as the kext places them: the first gap past the floor that holds one,
// up to `limit`, so a block given back is placed again. (A region with no block source bumps, and
// its release does nothing.)
struct FreeBlocks {
	uint64_t limit = 0;
	std::map<uint64_t, uint64_t> live; // offset -> size

	static bool alloc(void *c, uint64_t size, uint64_t align, uint64_t *offset)
	{
		FreeBlocks *b = static_cast<FreeBlocks *>(c);
		uint64_t at = RGFX_ALLOCATIONS_OFFSET;
		for (const auto &[o, s] : b->live) {
			at = (at + align - 1) & ~(align - 1);
			if (at + size <= o)
				break;
			at = std::max(at, o + s);
		}
		at = (at + align - 1) & ~(align - 1);
		if (at + size > b->limit)
			return false;
		b->live[at] = size;
		*offset = at;
		return true;
	}
	static void release(void *c, uint64_t offset)
	{
		CHECK(static_cast<FreeBlocks *>(c)->live.erase(offset) == 1); // a block placed, once
	}
};

MTLTextureDescriptor *managedDescriptor(MTLPixelFormat format, NSUInteger width, NSUInteger height)
{
	MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
	                                                                             width:width
	                                                                            height:height
	                                                                         mipmapped:NO];
	d.storageMode = MTLStorageModeManaged;
	return d;
}

} // namespace

// A device with the calls a CPU copy's blit and a rate map's copy make: Shared buffers through the
// serializer it is given, a queue whose command buffers complete at once, their blits counted.
@interface PoolLessDevice : NSObject
@property(nonatomic) RgfxSerializer *serializer;
@property(nonatomic) uint64_t lastBuffer; // the objId of the last buffer it made
@property(nonatomic) NSUInteger blits;
- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options;
- (id<MTLCommandQueue>)newCommandQueue;
- (BOOL)hasUnifiedMemory;
@end

@interface PoolLessBlit : NSObject
@property(nonatomic, weak) PoolLessDevice *device;
@end
@implementation PoolLessBlit
- (void)copyFromTexture:(id<MTLTexture>)texture
                 sourceSlice:(NSUInteger)slice
                 sourceLevel:(NSUInteger)level
                sourceOrigin:(MTLOrigin)origin
                  sourceSize:(MTLSize)size
                    toBuffer:(id<MTLBuffer>)buffer
           destinationOffset:(NSUInteger)offset
      destinationBytesPerRow:(NSUInteger)bytesPerRow
    destinationBytesPerImage:(NSUInteger)bytesPerImage
{
	self.device.blits++;
}
- (void)copyFromBuffer:(id<MTLBuffer>)buffer
           sourceOffset:(NSUInteger)offset
      sourceBytesPerRow:(NSUInteger)bytesPerRow
    sourceBytesPerImage:(NSUInteger)bytesPerImage
             sourceSize:(MTLSize)size
              toTexture:(id<MTLTexture>)texture
       destinationSlice:(NSUInteger)slice
       destinationLevel:(NSUInteger)level
      destinationOrigin:(MTLOrigin)origin
{
	self.device.blits++;
}
- (void)endEncoding
{
}
@end

@interface PoolLessCommandBuffer : NSObject
@property(nonatomic, weak) PoolLessDevice *device;
@end
@implementation PoolLessCommandBuffer
- (id<MTLBlitCommandEncoder>)blitCommandEncoder
{
	PoolLessBlit *blit = [PoolLessBlit new];
	blit.device = self.device;
	return (id<MTLBlitCommandEncoder>)blit;
}
- (void)commit
{
}
- (void)waitUntilCompleted
{
}
- (MTLCommandBufferStatus)status
{
	return MTLCommandBufferStatusCompleted;
}
@end

@interface PoolLessQueue : NSObject
@property(nonatomic, weak) PoolLessDevice *device;
@end
@implementation PoolLessQueue
- (id<MTLCommandBuffer>)commandBuffer
{
	PoolLessCommandBuffer *cb = [PoolLessCommandBuffer new];
	cb.device = self.device;
	return (id<MTLCommandBuffer>)cb;
}
@end

@implementation PoolLessDevice
- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options
{
	RgfxBuffer *b = [RgfxBuffer bufferWithLength:length
	                                     options:options
	                                      device:nil
	                                  serializer:self.serializer];
	self.lastBuffer = [b rgfxObjId];
	return b;
}
- (id<MTLCommandQueue>)newCommandQueue
{
	PoolLessQueue *q = [PoolLessQueue new];
	q.device = self;
	return (id<MTLCommandQueue>)q;
}
- (BOOL)hasUnifiedMemory
{
	return NO;
}
@end

// A device whose Shared buffers lie in slabs of a Shared pool a test fills (`slabs`), as a guest's
// device's do, so a CPU copy's staging buffer is nil once the pool is full. Its queue's blits move
// a texture's bytes, of `texelBytes` a texel, to and from a buffer: a texture over a buffer has its
// first level in the buffer's bytes, and past the buffer's length in `tail`; every other level, and
// every other texture, in memory of the device's own (texelsOf:). It answers the reserve a device
// of the bundle's holds for the CPU's copies, `reserve` of `reserveSize` bytes.
@interface FullPoolDevice : NSObject
@property(nonatomic) RgfxSerializer *serializer;
@property(nonatomic) RgfxSlabs *slabs;
@property(nonatomic) NSUInteger texelBytes;
@property(nonatomic) NSUInteger blits;
@property(nonatomic) uint64_t mostBlitBytes;   // the most bytes one blit moved
@property(nonatomic) NSUInteger stagingRefused; // newBufferWithLength:options: answered nil
@property(nonatomic) NSUInteger reserveUses;
@property(nonatomic, strong) NSMutableData *tail;
@property(nonatomic, strong) id<MTLBuffer> reserve;
@property(nonatomic) uint64_t reserveSize;
- (uint8_t *)texelsOf:(id<MTLTexture>)texture level:(NSUInteger)level slice:(NSUInteger)slice;
- (uint8_t *)byteOf:(id<MTLTexture>)texture
              level:(NSUInteger)level
              slice:(NSUInteger)slice
                  x:(NSUInteger)xByte
                  y:(NSUInteger)y;
@end

@interface FullPoolBlit : NSObject
@property(nonatomic, weak) FullPoolDevice *device;
@end
@implementation FullPoolBlit
- (void)move:(id<MTLTexture>)texture
       level:(NSUInteger)level
       slice:(NSUInteger)slice
      origin:(MTLOrigin)origin
        size:(MTLSize)size
      buffer:(id<MTLBuffer>)buffer
      offset:(NSUInteger)offset
 bytesPerRow:(NSUInteger)bytesPerRow
   toTexture:(BOOL)toTexture
{
	FullPoolDevice *d = self.device;
	const NSUInteger tb = d.texelBytes;
	uint8_t *staged = static_cast<uint8_t *>(RgfxBufferContents(buffer)) + offset;
	CHECK(size.depth == 1 && origin.z == 0);
	for (NSUInteger y = 0; y < size.height; y++) {
		for (NSUInteger x = 0; x < size.width * tb; x++) {
			uint8_t *in = [d byteOf:texture level:level slice:slice x:origin.x * tb + x y:origin.y + y];
			uint8_t *at = staged + y * bytesPerRow + x;
			if (toTexture)
				*in = *at;
			else
				*at = *in;
		}
	}
	d.blits++;
	d.mostBlitBytes = std::max<uint64_t>(d.mostBlitBytes, (size.height - 1) * bytesPerRow + size.width * tb);
}
- (void)copyFromTexture:(id<MTLTexture>)texture
                 sourceSlice:(NSUInteger)slice
                 sourceLevel:(NSUInteger)level
                sourceOrigin:(MTLOrigin)origin
                  sourceSize:(MTLSize)size
                    toBuffer:(id<MTLBuffer>)buffer
           destinationOffset:(NSUInteger)offset
      destinationBytesPerRow:(NSUInteger)bytesPerRow
    destinationBytesPerImage:(NSUInteger)bytesPerImage
{
	[self move:texture level:level slice:slice origin:origin size:size buffer:buffer offset:offset
	    bytesPerRow:bytesPerRow toTexture:NO];
}
- (void)copyFromBuffer:(id<MTLBuffer>)buffer
           sourceOffset:(NSUInteger)offset
      sourceBytesPerRow:(NSUInteger)bytesPerRow
    sourceBytesPerImage:(NSUInteger)bytesPerImage
             sourceSize:(MTLSize)size
              toTexture:(id<MTLTexture>)texture
       destinationSlice:(NSUInteger)slice
       destinationLevel:(NSUInteger)level
      destinationOrigin:(MTLOrigin)origin
{
	[self move:texture level:level slice:slice origin:origin size:size buffer:buffer offset:offset
	    bytesPerRow:bytesPerRow toTexture:YES];
}
- (void)endEncoding
{
}
@end

@interface FullPoolCommandBuffer : NSObject
@property(nonatomic, weak) FullPoolDevice *device;
@end
@implementation FullPoolCommandBuffer
- (id<MTLBlitCommandEncoder>)blitCommandEncoder
{
	FullPoolBlit *blit = [FullPoolBlit new];
	blit.device = self.device;
	return (id<MTLBlitCommandEncoder>)blit;
}
- (void)commit
{
}
- (void)waitUntilCompleted
{
}
- (MTLCommandBufferStatus)status
{
	return MTLCommandBufferStatusCompleted;
}
@end

@interface FullPoolQueue : NSObject
@property(nonatomic, weak) FullPoolDevice *device;
@end
@implementation FullPoolQueue
- (id<MTLCommandBuffer>)commandBuffer
{
	FullPoolCommandBuffer *cb = [FullPoolCommandBuffer new];
	cb.device = self.device;
	return (id<MTLCommandBuffer>)cb;
}
@end

@implementation FullPoolDevice {
	std::map<std::tuple<const void *, NSUInteger, NSUInteger>, std::vector<uint8_t>> _texels;
}
- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options
{
	RgfxBuffer *b = [RgfxBuffer bufferForDeviceWithLength:length
	                                              options:options
	                                                bytes:nullptr
	                                            maxLength:0
	                                                slabs:self.slabs
	                                               device:(id<MTLDevice>)self
	                                           serializer:self.serializer];
	if (b == nil)
		self.stagingRefused++;
	return b;
}
- (id<MTLCommandQueue>)newCommandQueue
{
	FullPoolQueue *q = [FullPoolQueue new];
	q.device = self;
	return (id<MTLCommandQueue>)q;
}
- (BOOL)hasUnifiedMemory
{
	return NO;
}
- (NSUInteger)minimumLinearTextureAlignmentForPixelFormat:(MTLPixelFormat)format
{
	return 16;
}
- (void)rgfxUseCopyReserveFor:(uint64_t)staging
                         body:(NS_NOESCAPE void (^)(id<MTLBuffer> buffer, uint8_t *bytes,
                                                     uint64_t size))body
{
	self.reserveUses++;
	body(self.reserve, static_cast<uint8_t *>(RgfxBufferContents(self.reserve)), self.reserveSize);
}
- (uint8_t *)texelsOf:(id<MTLTexture>)texture level:(NSUInteger)level slice:(NSUInteger)slice
{
	std::vector<uint8_t> &t = _texels[{(__bridge const void *)texture, level, slice}];
	if (t.empty()) {
		const NSUInteger w = std::max<NSUInteger>(1, texture.width >> level);
		const NSUInteger h = std::max<NSUInteger>(1, texture.height >> level);
		t.assign(w * h * self.texelBytes, 0);
	}
	return t.data();
}
- (uint8_t *)byteOf:(id<MTLTexture>)texture
              level:(NSUInteger)level
              slice:(NSUInteger)slice
                  x:(NSUInteger)xByte
                  y:(NSUInteger)y
{
	id<MTLBuffer> b = texture.buffer;
	if (b != nil && level == 0) {
		const uint64_t o = texture.bufferOffset + y * texture.bufferBytesPerRow + xByte;
		CHECK(o - b.length < self.tail.length || o < b.length);
		return o < b.length ? static_cast<uint8_t *>(RgfxBufferContents(b)) + o
		                    : static_cast<uint8_t *>(self.tail.mutableBytes) + (o - b.length);
	}
	const NSUInteger w = std::max<NSUInteger>(1, texture.width >> level);
	return [self texelsOf:texture level:level slice:slice] + y * w * self.texelBytes + xByte;
}
@end

namespace {

// The host's answers to a rate map's create and queries: one layer over 256 x 128, a parameter
// buffer of 24624 bytes, and every query answered.
bool rateMapAsk(void *, const void *message, uint32_t, void *reply, uint32_t capacity,
                uint32_t *reply_size)
{
	RgfxMsgHeader h = {};
	std::memcpy(&h, message, sizeof(h));
	if (h.type == RGFX_CMD_RATE_MAP_QUERY) {
		RgfxRateMapAnswer answer = {};
		answer.header = {RGFX_EVT_RATE_MAP_ANSWER, sizeof(answer), 2};
		answer.status = RGFX_STATUS_OK;
		CHECK(capacity >= sizeof(answer));
		std::memcpy(reply, &answer, sizeof(answer));
		*reply_size = sizeof(answer);
		return true;
	}
	RgfxRateMapState answer = {};
	answer.header = {RGFX_EVT_RATE_MAP_STATE, sizeof(answer), 1};
	answer.status = RGFX_STATUS_OK;
	answer.screen_width = 256;
	answer.screen_height = 128;
	answer.granularity_width = answer.granularity_height = 32;
	answer.granularity_depth = 1;
	answer.layer_count = 1;
	answer.mutability = 2;
	answer.parameter_size = 24624;
	answer.parameter_align = 4;
	CHECK(capacity >= sizeof(answer));
	std::memcpy(reply, &answer, sizeof(answer));
	*reply_size = sizeof(answer);
	return true;
}

// A Managed texture's CPU copy, a Shared buffer of the slabs whose memory the texture reads and
// writes, goes as the texture does.
void test_pool_less_managed_texture_copy()
{
	Fixture fx;
	std::vector<uint8_t> mem(RGFX_ALLOCATIONS_OFFSET + 0x400000, 0);
	RgfxRegion region(mem.data(), mem.size());
	RgfxRegionSlabSource source(region, fx.ser);
	RgfxSlabs slabs(source);
	MTLTextureDescriptor *d = managedDescriptor(MTLPixelFormatRGBA8Unorm, 100, 60);
	onThreadWithNoPool([&] {
		Sent sent;
		RgfxTexture *tex = [RgfxTexture managedTextureWithDescriptor:d
		                                                      region:&region
		                                                       slabs:&slabs
		                                                      device:nil
		                                                  serializer:&fx.ser];
		CHECK(tex != nil);
		sent.read(fx.ring);
		const uint64_t copy = sent.last(RGFX_CMD_BUFFER_AT_OFFSET);
		const uint64_t made = sent.last(RGFX_CMD_MANAGED_TEXTURE_CREATE);
		CHECK(copy != 0 && made == [tex rgfxObjId]);
		tex = nil;
		sent.read(fx.ring);
		CHECK(sent.destroyed(made));
		CHECK(sent.destroyed(copy)); // the CPU copy went with the texture, not at the thread's end
	});
}

// A queue's upload chunk, a buffer of the slabs whose memory the queue writes, goes as the chunk
// does.
void test_pool_less_upload_chunk()
{
	Fixture fx;
	std::vector<uint8_t> mem(RGFX_ALLOCATIONS_OFFSET + 0x400000, 0);
	RgfxRegion region(mem.data(), mem.size());
	RgfxRegionSlabSource source(region, fx.ser);
	RgfxSlabs slabs(source);
	onThreadWithNoPool([&] {
		Sent sent;
		RgfxUploadPool uploads(&region, &fx.ser, nil, &slabs, false);
		RgfxUploadChunk chunk = {};
		CHECK(uploads.take(0x100, &chunk) && chunk.bytes != nullptr);
		sent.read(fx.ring);
		const uint64_t buffer = sent.last(RGFX_CMD_BUFFER_AT_OFFSET);
		CHECK(buffer != 0 && buffer == [(RgfxBuffer *)chunk.buffer rgfxObjId]);
		chunk = {};
		sent.read(fx.ring);
		CHECK(sent.destroyed(buffer)); // the chunk's buffer went with the chunk
	});
}

// A CPU copy out of and into a Shared texture with no CPU copy of its own goes through a staging
// buffer of the copy's rows and a blit, and the staging buffer goes as the call returns.
void test_pool_less_staging_buffer()
{
	Fixture fx;
	PoolLessDevice *device = [PoolLessDevice new];
	device.serializer = &fx.ser;
	MTLTextureDescriptor *d =
	    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
	                                                       width:16
	                                                      height:16
	                                                   mipmapped:NO];
	d.storageMode = MTLStorageModeShared;
	RgfxTexture *tex = [RgfxTexture textureWithDescriptor:d
	                                                 heap:RGFX_OBJ_NONE
	                                           heapOffset:0
	                                               device:(id<MTLDevice>)device
	                                           serializer:&fx.ser];
	CHECK(tex != nil);
	Sent ignored;
	ignored.read(fx.ring);
	onThreadWithNoPool([&] {
		uint8_t pixels[4 * 4 * 4] = {};
		for (int out = 0; out < 2; out++) {
			Sent sent;
			const NSUInteger blits = device.blits;
			if (out)
				[tex getBytes:pixels bytesPerRow:16 fromRegion:MTLRegionMake2D(2, 2, 4, 4) mipmapLevel:0];
			else
				[tex replaceRegion:MTLRegionMake2D(2, 2, 4, 4) mipmapLevel:0 withBytes:pixels bytesPerRow:16];
			CHECK(device.blits == blits + 1); // the copy went through its blit
			const uint64_t stage = device.lastBuffer;
			sent.read(fx.ring);
			CHECK(stage != 0 && sent.last(RGFX_CMD_BUFFER_CREATE) == stage);
			CHECK(sent.destroyed(stage)); // the staging buffer went as the call returned
		}
	});
}

// A rate map's copy of its parameter data into a buffer the host does not write in place (a
// Managed one) goes through the map's scratch buffer: the app's buffer goes as the app lets it
// go, and the scratch as the map goes.
void test_pool_less_rate_map_copy()
{
	Fixture fx;
	fx.ser.setAsker(&rateMapAsk, nullptr);
	fx.ser.setCarriesRateMaps(true);
	PoolLessDevice *device = [PoolLessDevice new];
	device.serializer = &fx.ser;
	const float h[] = {1.0f, 0.25f, 1.0f};
	const float v[] = {1.0f, 0.5f};
	MTLRasterizationRateLayerDescriptor *layer =
	    [[MTLRasterizationRateLayerDescriptor alloc] initWithSampleCount:MTLSizeMake(3, 2, 0)
	                                                          horizontal:h
	                                                            vertical:v];
	MTLRasterizationRateMapDescriptor *md =
	    [MTLRasterizationRateMapDescriptor rasterizationRateMapDescriptorWithScreenSize:MTLSizeMake(256, 128, 0)
	                                                                              layer:layer];
	onThreadWithNoPool([&] {
		Sent sent;
		RgfxRasterizationRateMap *map =
		    [RgfxRasterizationRateMap rateMapWithDescriptor:md
		                                             device:(id<MTLDevice>)device
		                                         serializer:&fx.ser];
		CHECK(map != nil);
		RgfxBuffer *buffer = [RgfxBuffer bufferWithLength:0x8000
		                                          options:MTLResourceStorageModeManaged
		                                           device:nil
		                                       serializer:&fx.ser];
		CHECK(buffer != nil);
		const uint64_t app = [buffer rgfxObjId];
		const uint64_t before = device.lastBuffer;
		[map copyParameterDataToBuffer:buffer offset:0];
		const uint64_t scratch = device.lastBuffer;
		CHECK(scratch != 0 && scratch != before); // the copy went through the map's scratch
		buffer = nil;
		sent.read(fx.ring);
		CHECK(sent.destroyed(app)); // the app's buffer went as the app let it go
		const uint64_t made = [map rgfxObjId];
		map = nil;
		sent.read(fx.ring);
		CHECK(sent.destroyed(made));
		CHECK(sent.destroyed(scratch)); // the scratch went with the map
	});
}

// The plugin data a kernel's function is made with: the function reads its bytes and lets it go,
// and it goes as the caller lets it go.
void test_pool_less_plugin_data()
{
	RgfxFunction *fn = [RgfxFunction functionWithLibrary:nil
	                                                name:@"f"
	                                           constants:nullptr
	                                               count:0
	                                              device:nil
	                                          serializer:nullptr];
	CHECK(fn != nil);
	onThreadWithNoPool([&] {
		// 32 bytes, which the function reads (the GL renderer's plugin data is 32 bytes long),
		// of zeros, which are not the renderer's: no function.
		NSMutableData *data = [[NSMutableData alloc] initWithLength:32];
		__weak NSMutableData *weak = data;
		CHECK([fn newFunctionWithPluginData:data bitcodeType:2] == nil);
		data = nil;
		CHECK(weak == nil); // the data went as the caller let it go
	});
}

// 100 Managed 1920 x 1080 RGBA16Float textures made and freed one after another, as an engine's
// loop makes them: their CPU copies, 16 MiB each, go with them, so at most two live at once,
// never all of them, and their blocks are placed again in a region of 96 MiB.
void test_pool_less_managed_texture_loop()
{
	Fixture fx;
	std::vector<uint8_t> mem(RGFX_ALLOCATIONS_OFFSET + (96ull << 20), 0);
	RgfxRegion region(mem.data(), mem.size());
	FreeBlocks blocks;
	blocks.limit = mem.size();
	region.setBlockSource(&FreeBlocks::alloc, &FreeBlocks::release, &blocks);
	RgfxRegionSlabSource source(region, fx.ser);
	RgfxSlabs slabs(source);
	MTLTextureDescriptor *d = managedDescriptor(MTLPixelFormatRGBA16Float, 1920, 1080);
	onThreadWithNoPool([&] {
		std::set<uint64_t> live;
		int made = 0;
		for (int i = 0; i < 100; i++) {
			RgfxTexture *tex = [RgfxTexture managedTextureWithDescriptor:d
			                                                      region:&region
			                                                       slabs:&slabs
			                                                      device:nil
			                                                  serializer:&fx.ser];
			CHECK(tex != nil);
			tex = nil;
			Sent sent;
			sent.read(fx.ring);
			for (const auto &m : sent.messages) {
				if (m.first == RGFX_CMD_BUFFER_AT_OFFSET) {
					live.insert(m.second);
					made++;
				} else if (m.first == RGFX_CMD_OBJECT_DESTROY) {
					live.erase(m.second);
				}
			}
			CHECK(live.size() <= 2); // the CPU copies made so far that live yet
		}
		CHECK(made == 100 && live.empty()); // a copy each, and none left
	});
	CHECK(blocks.live.empty()); // every block given back
}

// --- a full Shared pool -------------------------------------------------------------------------

// The kext's blocks of the Shared pool for a pool source, `limit` bytes of them at most: a take
// past it is refused, as the host refuses one at a full pool, and a give frees its bytes.
struct LimitedPoolKext {
	uint64_t limit = 0;
	uint64_t taken = 0;
	uint64_t next = RgfxPoolSlabSource::kUnit;
	std::map<uint64_t, std::vector<uint8_t>> blocks; // by offset in the pool
	static int take(void *context, uint64_t size, uint8_t **bytes, uint64_t *offset,
	                uint64_t *gpu_address)
	{
		LimitedPoolKext *k = static_cast<LimitedPoolKext *>(context);
		if (k->taken + size > k->limit)
			return KERN_NO_SPACE;
		*offset = k->next;
		k->next += size;
		k->taken += size;
		k->blocks[*offset].assign(size, 0);
		*bytes = k->blocks[*offset].data();
		*gpu_address = 0;
		return KERN_SUCCESS;
	}
	static void give(void *context, uint64_t offset)
	{
		LimitedPoolKext *k = static_cast<LimitedPoolKext *>(context);
		k->taken -= k->blocks[offset].size();
		k->blocks.erase(offset);
	}
	RgfxPoolMemory calls()
	{
		RgfxPoolMemory memory;
		memory.context = this;
		memory.take = &LimitedPoolKext::take;
		memory.give = &LimitedPoolKext::give;
		return memory;
	}
};

// A process's slabs over a Shared pool of `limit` bytes, the slabs' one source, as a guest's
// device has them (RgfxSlabs.hpp, THE SOURCES); fill() makes Shared buffers, 64 KiB and then
// 4 KiB ones, until the pool has room for none, and holds them, so every later take is refused.
struct FullPool {
	Fixture fx;
	std::vector<uint8_t> mem;
	RgfxRegion region;
	LimitedPoolKext kext;
	RgfxPoolSlabSource pool;
	RgfxSlabs slabs;
	NSMutableArray *held;

	explicit FullPool(uint64_t limit)
	    : mem(RGFX_ALLOCATIONS_OFFSET + 0x100000, 0), region(mem.data(), mem.size()),
	      kext(), pool(region, fx.ser, kext.calls(), 1ull << 30), slabs(pool),
	      held([NSMutableArray new])
	{
		kext.limit = limit;
	}
	void drain()
	{
		Sent ignored;
		ignored.read(fx.ring);
	}
	void fill()
	{
		for (const NSUInteger length : {NSUInteger{0x10000}, NSUInteger{0x1000}}) {
			for (;;) {
				RgfxBuffer *b = [RgfxBuffer bufferForDeviceWithLength:length
				                                              options:MTLResourceStorageModeShared
				                                                bytes:nullptr
				                                            maxLength:0
				                                                slabs:&slabs
				                                               device:nil
				                                           serializer:&fx.ser];
				drain();
				if (b == nil)
					break;
				[held addObject:b];
			}
		}
		CHECK(held.count != 0 && kext.taken <= kext.limit);
	}
};

// A device over `pool` for the CPU copies below: `texelBytes` a texel, a reserve of 64 KiB over
// memory of the test's own, and a tail of 4 KiB for a texture over a buffer.
FullPoolDevice *fullPoolDevice(FullPool &pool, std::vector<uint8_t> &reserveMemory,
                               NSUInteger texelBytes)
{
	FullPoolDevice *device = [FullPoolDevice new];
	device.serializer = &pool.fx.ser;
	device.slabs = &pool.slabs;
	device.texelBytes = texelBytes;
	device.tail = [NSMutableData dataWithLength:0x1000];
	reserveMemory.assign(0x10000, 0);
	device.reserve = [RgfxBuffer bufferOverHostMemoryWithContents:reserveMemory.data()
	                                                 regionOffset:0x10000
	                                                       length:reserveMemory.size()
	                                                      options:MTLResourceStorageModeShared
	                                                  deallocator:nil
	                                                       device:(id<MTLDevice>)device
	                                                   serializer:&pool.fx.ser];
	device.reserveSize = reserveMemory.size();
	CHECK(device.reserve != nil);
	pool.drain();
	return device;
}

// The bytes of a pattern: `n` of them from `seed`, none of them alike for 251.
std::vector<uint8_t> pattern(size_t n, uint8_t seed)
{
	std::vector<uint8_t> p(n);
	for (size_t i = 0; i < n; i++)
		p[i] = static_cast<uint8_t>(seed + i % 251);
	return p;
}

// A Managed texture whose CPU copy the full pool has no room for is not made: nil, said as a
// refused copy, and nothing is posted, never a texture without the copy its uploads would need.
void test_full_pool_managed_texture_is_nil()
{
	FullPool p(512 << 10);
	p.fill();
	@autoreleasepool {
		MTLTextureDescriptor *d = managedDescriptor(MTLPixelFormatRGBA8Unorm, 64, 64);
		BOOL copyRefused = NO;
		RgfxTexture *tex = [RgfxTexture textureWithManagedDescriptor:d
		                                                      region:&p.region
		                                                       slabs:&p.slabs
		                                                      device:nil
		                                                  serializer:&p.fx.ser
		                                                 copyRefused:&copyRefused];
		Sent sent;
		sent.read(p.fx.ring);
		CHECK(tex == nil);
		CHECK(copyRefused);
		CHECK(sent.last(RGFX_CMD_TEXTURE_CREATE) == 0);
		CHECK(sent.last(RGFX_CMD_MANAGED_TEXTURE_CREATE) == 0);
	}
}

// A Managed texture of a format no CPU copy holds (depth), which Metal makes on an Apple GPU, is
// still made, with no copy and no take of the pool: the format decides, before any memory is
// asked for.
void test_managed_depth_texture_is_made()
{
	FullPool p(512 << 10);
	@autoreleasepool {
		MTLTextureDescriptor *d = managedDescriptor(MTLPixelFormatDepth32Float, 64, 64);
		BOOL copyRefused = YES;
		RgfxTexture *tex = [RgfxTexture textureWithManagedDescriptor:d
		                                                      region:&p.region
		                                                       slabs:&p.slabs
		                                                      device:nil
		                                                  serializer:&p.fx.ser
		                                                 copyRefused:&copyRefused];
		Sent sent;
		sent.read(p.fx.ring);
		CHECK(tex != nil);
		CHECK(!copyRefused);
		CHECK(sent.last(RGFX_CMD_TEXTURE_CREATE) == [tex rgfxObjId]);
		CHECK(sent.last(RGFX_CMD_MANAGED_TEXTURE_CREATE) == 0);
		CHECK(p.kext.blocks.empty()); // no take of the pool
	}
}

// replaceRegion: of a Shared texture with no CPU copy of its own, whose staging buffer the full
// pool refuses, goes through the device's reserve in slices of at most its 64 KiB, a blit each,
// and its bytes arrive; getBytes: after it reads them back the same way.
void test_full_pool_replace_region_arrives()
{
	FullPool p(512 << 10);
	std::vector<uint8_t> reserve;
	FullPoolDevice *device = fullPoolDevice(p, reserve, 4);
	p.fill();
	@autoreleasepool {
		MTLTextureDescriptor *d =
		    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
		                                                       width:256
		                                                      height:256
		                                                   mipmapped:NO];
		d.storageMode = MTLStorageModeShared;
		RgfxTexture *tex = [RgfxTexture textureWithDescriptor:d
		                                                 heap:RGFX_OBJ_NONE
		                                           heapOffset:0
		                                               device:(id<MTLDevice>)device
		                                           serializer:&p.fx.ser];
		CHECK(tex != nil);
		p.drain();
		// The whole texture, 256 KiB: four slices of 64 rows.
		const std::vector<uint8_t> in = pattern(256 * 1024, 7);
		[tex replaceRegion:MTLRegionMake2D(0, 0, 256, 256) mipmapLevel:0 withBytes:in.data() bytesPerRow:1024];
		CHECK(device.stagingRefused >= 1);
		CHECK(std::memcmp([device texelsOf:tex level:0 slice:0], in.data(), in.size()) == 0);
		CHECK(device.blits == 4 && device.mostBlitBytes <= 0x10000);
		// getBytes: after it reads the bytes back, rows 1088 bytes apart.
		std::vector<uint8_t> out(1088 * 256, 0);
		[tex getBytes:out.data() bytesPerRow:1088 fromRegion:MTLRegionMake2D(0, 0, 256, 256) mipmapLevel:0];
		bool same = true;
		for (size_t y = 0; y < 256; y++)
			same = same && std::memcmp(out.data() + y * 1088, in.data() + y * 1024, 1024) == 0;
		CHECK(same);
		CHECK(device.blits == 8 && device.mostBlitBytes <= 0x10000);
		// A region at an odd place, 250 x 200 from (3, 5), 1000 bytes a row: 65 rows a slice.
		const std::vector<uint8_t> odd = pattern(1000 * 200, 91);
		[tex replaceRegion:MTLRegionMake2D(3, 5, 250, 200) mipmapLevel:0 withBytes:odd.data() bytesPerRow:1000];
		const uint8_t *texels = [device texelsOf:tex level:0 slice:0];
		same = true;
		for (size_t y = 0; y < 200; y++)
			same = same && std::memcmp(texels + (5 + y) * 1024 + 3 * 4, odd.data() + y * 1000, 1000) == 0;
		CHECK(same);
		CHECK(std::memcmp(texels, in.data(), 5 * 1024) == 0); // the rows above it as they were
		CHECK(device.blits == 12 && device.mostBlitBytes <= 0x10000);
		CHECK(p.kext.taken <= p.kext.limit);
	}
}

// getBytes: of rows wider than the reserve, 8190 RGBA32Float texels (131040 bytes) from x 1, at
// a full pool: each row in two slices of columns, and the bytes read back are the texture's.
void test_full_pool_get_bytes_of_wide_rows()
{
	FullPool p(512 << 10);
	std::vector<uint8_t> reserve;
	FullPoolDevice *device = fullPoolDevice(p, reserve, 16);
	p.fill();
	@autoreleasepool {
		MTLTextureDescriptor *d =
		    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
		                                                       width:8192
		                                                      height:4
		                                                   mipmapped:NO];
		d.storageMode = MTLStorageModeShared;
		RgfxTexture *tex = [RgfxTexture textureWithDescriptor:d
		                                                 heap:RGFX_OBJ_NONE
		                                           heapOffset:0
		                                               device:(id<MTLDevice>)device
		                                           serializer:&p.fx.ser];
		CHECK(tex != nil);
		p.drain();
		const std::vector<uint8_t> texels = pattern(8192 * 16 * 4, 33);
		std::memcpy([device texelsOf:tex level:0 slice:0], texels.data(), texels.size());
		const size_t row = 8190 * 16;
		std::vector<uint8_t> out(row * 4, 0);
		[tex getBytes:out.data() bytesPerRow:row fromRegion:MTLRegionMake2D(1, 0, 8190, 4) mipmapLevel:0];
		bool same = true;
		for (size_t y = 0; y < 4; y++)
			same = same && std::memcmp(out.data() + y * row, texels.data() + y * 8192 * 16 + 16, row) == 0;
		CHECK(same);
		CHECK(device.blits == 8 && device.mostBlitBytes <= 0x10000);
	}
}

// A texture over a buffer, its last row past the buffer's length, at a full pool: replaceRegion:
// writes the row inside the length in place and the row past it, the host's tail, through the
// reserve; getBytes: reads both back.
void test_full_pool_past_the_length_arrives()
{
	FullPool p(512 << 10);
	std::vector<uint8_t> reserve;
	FullPoolDevice *device = fullPoolDevice(p, reserve, 4);
	p.fill();
	@autoreleasepool {
		const NSUInteger length = 0x1000;
		std::vector<uint8_t> memory(length, 0);
		RgfxBuffer *buf = [RgfxBuffer bufferOverHostMemoryWithContents:memory.data()
		                                                  regionOffset:0x20000
		                                                        length:length
		                                                       options:MTLResourceStorageModeShared
		                                                   deallocator:nil
		                                                        device:(id<MTLDevice>)device
		                                                    serializer:&p.fx.ser];
		CHECK(buf != nil);
		MTLTextureDescriptor *d =
		    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
		                                                       width:64
		                                                      height:17
		                                                   mipmapped:NO];
		d.storageMode = MTLStorageModeShared;
		d.usage = MTLTextureUsageShaderRead;
		id<MTLTexture> rows = [buf newTextureWithDescriptor:d offset:0 bytesPerRow:256];
		CHECK(rows != nil);
		p.drain();
		const std::vector<uint8_t> in = pattern(512, 0x30);
		[rows replaceRegion:MTLRegionMake2D(0, 15, 64, 2) mipmapLevel:0 withBytes:in.data() bytesPerRow:256];
		CHECK(std::memcmp(memory.data() + 0xf00, in.data(), 256) == 0);
		CHECK(std::memcmp(device.tail.bytes, in.data() + 256, 256) == 0); // the row past the length
		CHECK(device.stagingRefused >= 1 && device.blits == 1);
		std::vector<uint8_t> out(512, 0);
		[rows getBytes:out.data() bytesPerRow:256 fromRegion:MTLRegionMake2D(0, 15, 64, 2) mipmapLevel:0];
		CHECK(out == in);
		CHECK(device.blits == 2);
	}
}

// A tiled texture's levels past the first, which are the device's copy's, at a full pool:
// replaceRegion: of level 1 arrives there through the reserve, and getBytes: reads it back.
void test_full_pool_tiled_level_arrives()
{
	FullPool p(512 << 10);
	std::vector<uint8_t> reserve;
	FullPoolDevice *device = fullPoolDevice(p, reserve, 4);
	p.fill();
	@autoreleasepool {
		std::vector<uint8_t> memory(256 * 32, 0);
		RgfxBuffer *buf = [RgfxBuffer bufferOverHostMemoryWithContents:memory.data()
		                                                  regionOffset:0x20000
		                                                        length:memory.size()
		                                                       options:MTLResourceStorageModeShared
		                                                   deallocator:nil
		                                                        device:(id<MTLDevice>)device
		                                                    serializer:&p.fx.ser];
		CHECK(buf != nil);
		MTLTextureDescriptor *d =
		    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
		                                                       width:64
		                                                      height:32
		                                                   mipmapped:YES];
		d.storageMode = MTLStorageModeManaged;
		d.usage = MTLTextureUsageShaderRead;
		id<MTLTexture> tiled = [(id<RgfxMetalBufferInternals>)buf newTiledTextureWithDescriptor:d
		                                                                                 offset:0
		                                                                            bytesPerRow:256];
		CHECK(tiled != nil && tiled.mipmapLevelCount > 1);
		p.drain();
		const std::vector<uint8_t> in = pattern(32 * 4 * 16, 0x51);
		[tiled replaceRegion:MTLRegionMake2D(0, 0, 32, 16) mipmapLevel:1 withBytes:in.data() bytesPerRow:128];
		CHECK(std::memcmp([device texelsOf:tiled level:1 slice:0], in.data(), in.size()) == 0);
		CHECK(device.stagingRefused >= 1 && device.blits == 1);
		std::vector<uint8_t> out(in.size(), 0);
		[tiled getBytes:out.data() bytesPerRow:128 fromRegion:MTLRegionMake2D(0, 0, 32, 16) mipmapLevel:1];
		CHECK(out == in);
		p.drain();
	}
}

// The host's answers to a PAGES_BUFFER_ADDRESS: OK with an address of the host's own while
// `refuse` is 0, else REFUSED (and `refuse` counted down); every ask counted.
struct ReserveAsks {
	int refuse = 0;
	int asked = 0;
	uint64_t lastObj = 0;
	static bool ask(void *context, const void *message, uint32_t size, void *reply,
	                uint32_t capacity, uint32_t *reply_size)
	{
		ReserveAsks *a = static_cast<ReserveAsks *>(context);
		RgfxPagesBufferAddress m = {};
		CHECK(size >= sizeof(m));
		std::memcpy(&m, message, sizeof(m));
		CHECK(m.header.type == RGFX_CMD_PAGES_BUFFER_ADDRESS);
		a->asked++;
		a->lastObj = m.obj_id;
		RgfxPagesAnswer answer = {};
		answer.header = {RGFX_EVT_COMPLETE, sizeof(answer), m.header.seqno};
		const bool refused = a->refuse > 0;
		if (refused)
			a->refuse--;
		answer.status = refused ? RGFX_STATUS_REFUSED : RGFX_STATUS_OK;
		answer.gpu_address = refused ? 0 : 0xffff800103400000ull;
		CHECK(capacity >= sizeof(answer));
		std::memcpy(reply, &answer, sizeof(answer));
		*reply_size = sizeof(answer);
		return true;
	}
};

// The region buffers posted on the ring since the last read: their messages, in order.
std::vector<RgfxBufferOverHostMemory> regionBuffersPosted(TestRing &ring)
{
	std::vector<RgfxBufferOverHostMemory> made;
	RgfxMsgHeader h = {};
	std::vector<uint8_t> bytes;
	while (ring.next(&h, &bytes)) {
		if (h.type == RGFX_CMD_BUFFER_OVER_HOST_MEMORY && bytes.size() >= sizeof(RgfxBufferOverHostMemory)) {
			RgfxBufferOverHostMemory m = {};
			std::memcpy(&m, bytes.data(), sizeof(m));
			made.push_back(m);
		}
	}
	return made;
}

// A device's copy reserve is made as it starts: one block of 64 KiB of the region, a buffer over
// it at the host's own address (the create names none, so no address of the context's goes to
// it), and the host asked once whether it made it: by the create, where it waits for the block's
// import, else, where the host took IMPORT_ADDRESSES_LATER (`later`), by the reserve. A copy uses it
// with no take of anything and posts nothing.
void test_copy_reserve_is_made_at_the_start(bool later)
{
	Fixture fx;
	fx.ser.setPagesLater(later);
	ReserveAsks asks;
	fx.ser.setAsker(&ReserveAsks::ask, &asks);
	std::vector<uint8_t> mem(RGFX_ALLOCATIONS_OFFSET + 0x100000, 0);
	RgfxRegion region(mem.data(), mem.size());
	FreeBlocks blocks;
	blocks.limit = mem.size();
	region.setBlockSource(&FreeBlocks::alloc, &FreeBlocks::release, &blocks);
	{
		RgfxCopyReserve reserve(&region, &fx.ser, nil);
		const std::vector<RgfxBufferOverHostMemory> made = regionBuffersPosted(fx.ring);
		CHECK(made.size() == 1 && blocks.live.size() == 1);
		CHECK(made[0].gpu_address == 0 && made[0].length == RgfxCopyReserve::kSize);
		CHECK(blocks.live.count(made[0].region_offset) == 1);
		CHECK(blocks.live.begin()->second == RgfxCopyReserve::kSize);
		CHECK(asks.asked == 1 && asks.lastObj == made[0].obj_id && reserve.objId() == made[0].obj_id);
		CHECK(reserve.held());
		int ran = 0;
		reserve.use(0x800000, [&](id<MTLBuffer> buffer, uint8_t *bytes, uint64_t size) {
			ran++;
			CHECK([(RgfxBuffer *)buffer rgfxObjId] == made[0].obj_id);
			CHECK(buffer.gpuAddress == 0);
			CHECK(bytes == mem.data() + made[0].region_offset && size == RgfxCopyReserve::kSize);
		});
		CHECK(ran == 1 && asks.asked == 1 && regionBuffersPosted(fx.ring).empty());
	}
	CHECK(blocks.live.empty()); // the block went with the reserve
	Sent ignored;
	ignored.read(fx.ring);
}

// Where the host refuses the reserve's buffer at the start, the device still starts, and the first
// copy that needs the reserve makes it once more, the same way, asked again, over the same block;
// made then, the copy runs.
void test_copy_reserve_refused_at_the_start_is_made_at_need(bool later)
{
	Fixture fx;
	fx.ser.setPagesLater(later);
	ReserveAsks asks;
	asks.refuse = 1;
	fx.ser.setAsker(&ReserveAsks::ask, &asks);
	std::vector<uint8_t> mem(RGFX_ALLOCATIONS_OFFSET + 0x100000, 0);
	RgfxRegion region(mem.data(), mem.size());
	FreeBlocks blocks;
	blocks.limit = mem.size();
	region.setBlockSource(&FreeBlocks::alloc, &FreeBlocks::release, &blocks);
	{
		RgfxCopyReserve reserve(&region, &fx.ser, nil);
		CHECK(!reserve.held() && asks.asked == 1 && blocks.live.size() == 1);
		Sent sent;
		sent.read(fx.ring);
		CHECK(sent.destroyed(asks.lastObj)); // the refused buffer let go
		int ran = 0;
		reserve.use(0x800000, [&](id<MTLBuffer> buffer, uint8_t *bytes, uint64_t size) {
			ran++;
			CHECK(buffer != nil && bytes != nullptr && size == RgfxCopyReserve::kSize);
		});
		CHECK(ran == 1 && asks.asked == 2 && reserve.held() && blocks.live.size() == 1);
	}
	CHECK(blocks.live.empty());
	Sent ignored;
	ignored.read(fx.ring);
}

} // namespace

// The death `shell_tests --dies copy-reserve-refused` runs (rgfxPoolLessDies): the reserve refused
// at the start, by a region with no room for its block, and again at need, so the copy's use ends
// the process with its line. Answers 0 for a name no such case has.
int rgfxPoolLessDies(const char *name)
{
	if (std::strcmp(name, "copy-reserve-refused") != 0)
		return 0;
	Fixture fx;
	ReserveAsks asks;
	fx.ser.setAsker(&ReserveAsks::ask, &asks);
	std::vector<uint8_t> mem(RGFX_ALLOCATIONS_OFFSET + 0x100000, 0);
	RgfxRegion region(mem.data(), mem.size());
	FreeBlocks blocks;
	blocks.limit = RGFX_ALLOCATIONS_OFFSET; // no room
	region.setBlockSource(&FreeBlocks::alloc, &FreeBlocks::release, &blocks);
	RgfxCopyReserve reserve(&region, &fx.ser, nil);
	reserve.use(0x7e9000, [](id<MTLBuffer>, uint8_t *, uint64_t) {});
	return 0;
}

// One case alone (`shell_tests --pool-less NAME`); 2 for a name no case has.
int rgfxPoolLessCase(const char *name)
{
	const std::pair<const char *, void (*)()> cases[] = {
	    {"managed", test_pool_less_managed_texture_copy},
	    {"chunk", test_pool_less_upload_chunk},
	    {"staging", test_pool_less_staging_buffer},
	    {"ratemap", test_pool_less_rate_map_copy},
	    {"data", test_pool_less_plugin_data},
	    {"count", test_pool_less_managed_texture_loop},
	    {"fullmanaged", test_full_pool_managed_texture_is_nil},
	    {"depthmanaged", test_managed_depth_texture_is_made},
	    {"fullreplace", test_full_pool_replace_region_arrives},
	    {"fullwide", test_full_pool_get_bytes_of_wide_rows},
	    {"fullpastlen", test_full_pool_past_the_length_arrives},
	    {"fulltiled", test_full_pool_tiled_level_arrives},
	    {"reserve", [] { test_copy_reserve_is_made_at_the_start(false); }},
	    {"reservelater", [] { test_copy_reserve_is_made_at_the_start(true); }},
	    {"reserveneed", [] { test_copy_reserve_refused_at_the_start_is_made_at_need(false); }},
	    {"reserveneedlater", [] { test_copy_reserve_refused_at_the_start_is_made_at_need(true); }},
	};
	for (const auto &[n, run] : cases) {
		if (std::strcmp(n, name) == 0) {
			run();
			std::printf("shell_tests --pool-less %s: OK (%d checks)\n", name, g_checks.load());
			return 0;
		}
	}
	std::fprintf(stderr, "shell_tests --pool-less: no case %s\n", name);
	return 2;
}

void rgfxPoolLessTests()
{
	test_pool_less_managed_texture_copy();
	test_pool_less_upload_chunk();
	test_pool_less_staging_buffer();
	test_pool_less_rate_map_copy();
	test_pool_less_plugin_data();
	test_pool_less_managed_texture_loop();
	test_full_pool_managed_texture_is_nil();
	test_managed_depth_texture_is_made();
	test_full_pool_replace_region_arrives();
	test_full_pool_get_bytes_of_wide_rows();
	test_full_pool_past_the_length_arrives();
	test_full_pool_tiled_level_arrives();
	for (bool later : {false, true}) {
		test_copy_reserve_is_made_at_the_start(later);
		test_copy_reserve_refused_at_the_start_is_made_at_need(later);
	}
}
