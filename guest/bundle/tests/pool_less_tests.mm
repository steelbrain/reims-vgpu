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
 * `shell_tests --pool-less NAME` runs one case alone (managed, chunk, staging, ratemap, data,
 * count); `make test` runs them all among the shell tests.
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
#include <utility>
#include <vector>

#import "RgfxBuffer.h"
#import "RgfxFunction.h"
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

} // namespace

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
}
