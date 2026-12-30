/*
 * draw_copy_tests: which command buffers draw one of ANGLE's Shared buffers from its copy in the
 * GPU's memory (RgfxChooseDrawCopies, RgfxBuffer.h), part of the Metal shell's check
 * (shell_tests.mm calls rgfxDrawCopyTests; guest/bundle/Makefile `test`). A buffer drawn by eight
 * command buffers with no question asked of it is drawn from a copy by the next; a question before
 * that starts the count again, one after it puts the buffer back in place for good, and so does
 * anything by which the GPU may write it. A command buffer draws what the bytes hold as it is
 * committed.
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#import "RgfxBuffer.h"
#import "RgfxCommandObjects.h"
#import "RgfxMetalPrivate.h"
#import "RgfxRenderPipelineState.h"
#import "RgfxResource.h"

#include "RgfxAngleCaller.hpp"
#include "RgfxObjectModel.hpp"
#include "RgfxRingWriter.hpp"
#include "RgfxSerializer.hpp"
#include "reims_graphics_wire.h"
#include "rgfx_test_ring.hpp" // CHECK, g_checks, TestRing

void rgfxDrawCopyTests();

// A render pipeline whose vertex function may write the buffer indices of `writes`.
@interface DrawCopyPipeline : RgfxRenderPipelineState
@property(nonatomic) uint32_t writes;
@end

@implementation DrawCopyPipeline
- (RgfxStageArguments)rgfxStageArguments
{
	RgfxStageArguments a = {};
	a.vertexMayWrite = self.writes;
	return a;
}
@end

// A buffer whose device, which the making of its copy reads once the create is posted and with no
// lock held, runs what the test set, once.
@interface DrawCopyHooked : RgfxBuffer
@end

static void (^gDrawCopyMaking)(void);

@implementation DrawCopyHooked
- (id<MTLDevice>)device
{
	void (^making)(void) = gDrawCopyMaking;
	gDrawCopyMaking = nil;
	if (making != nil)
		making();
	return nil;
}
@end

// A texture of no device of its own, for a pass's attachment and a copy's end.
@interface DrawCopyTexture : RgfxResource <MTLTexture>
@end

@implementation DrawCopyTexture
@end

namespace {

// A queue, its rings and its serialiser over plain memory, never freed: objects let go may post
// their destroys after the test.
struct Route {
	TestRing &control = *new TestRing(0x8000);
	RgfxRingWriter &controlWriter = *new RgfxRingWriter(
	    control.base(), control.dataSize, RGFX_CONTROL_RING_ID, TestRing::doorbell, nullptr);
	RgfxIdSpace &ids = *new RgfxIdSpace();
	RgfxSerializer &ser = *new RgfxSerializer(controlWriter, ids);
	TestRing &submit = *new TestRing(0x8000);
	RgfxRingWriter &submitWriter =
	    *new RgfxRingWriter(submit.base(), submit.dataSize, 1, TestRing::doorbell, nullptr);
	RgfxCommandQueue *queue = nil;
	DrawCopyPipeline *reads = nil, *writesOne = nil;
	DrawCopyTexture *target = nil;
	std::vector<RgfxManagedBufferCreate> copies; // the copies made, in order
	std::vector<uint64_t> destroyed;
	uint64_t mostBytes = UINT64_MAX; // what the process's copies may take

	Route()
	{
		control.setConsumerIdle(1);
		submit.setConsumerIdle(1);
		queue = [RgfxCommandQueue queueWithSubmitRing:&submitWriter
		                                 submitOffset:0
		                               completeOffset:0
		                             completeDataSize:0
		                                          ids:&ids
		                                     maxCount:0
		                                       device:nil
		                                   serializer:&ser];
		reads = pipeline(900, 0);
		writesOne = pipeline(901, 1u << 1);
		target = [[DrawCopyTexture alloc] initWithObjId:42 device:nil serializer:nullptr];
	}

	DrawCopyPipeline *pipeline(uint64_t id, uint32_t writes)
	{
		DrawCopyPipeline *p = [[DrawCopyPipeline alloc] initWithObjId:id
		                                                        seqno:0
		                                                        label:nil
		                                                       device:nil
		                                                   serializer:nullptr];
		p.writes = writes;
		return p;
	}

	RgfxBuffer *buffer(bool angles = true)
	{
		uint8_t *bytes = static_cast<uint8_t *>(std::calloc(1, 0x1000)); // never freed
		RgfxBuffer *b = [RgfxBuffer bufferOverHostMemoryWithContents:bytes
		                                                regionOffset:0x1000
		                                                      length:0x1000
		                                                     options:MTLResourceStorageModeShared
		                                                 deallocator:nil
		                                                      device:nil
		                                                  serializer:&ser];
		CHECK(b != nil);
		if (angles)
			[b rgfxLetDrawCopy:mostBytes];
		return b;
	}

	id<MTLRenderCommandEncoder> pass(id<MTLCommandBuffer> cb)
	{
		MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
		rp.colorAttachments[0].texture = target;
		return [cb renderCommandEncoderWithDescriptor:rp];
	}

	// Draws from `vertices` at index 1, by `indices` where there are any, in a pass of `cb`.
	void draw(id<MTLCommandBuffer> cb, id<MTLBuffer> vertices, id<MTLBuffer> indices = nil,
	          DrawCopyPipeline *with = nil)
	{
		id<MTLRenderCommandEncoder> enc = pass(cb);
		[enc setRenderPipelineState:with != nil ? with : reads];
		[enc setVertexBuffer:vertices offset:16 atIndex:1];
		if (indices == nil)
			[enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
		else
			[enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
			                indexCount:3
			                 indexType:MTLIndexTypeUInt16
			               indexBuffer:indices
			         indexBufferOffset:0];
		[enc endEncoding];
	}

	// Reads the control ring's messages.
	void read()
	{
		RgfxMsgHeader h = {};
		std::vector<uint8_t> bytes;
		while (control.next(&h, &bytes)) {
			if (h.type == RGFX_CMD_MANAGED_BUFFER_CREATE) {
				RgfxManagedBufferCreate m = {};
				CHECK(bytes.size() >= sizeof(m));
				std::memcpy(&m, bytes.data(), sizeof(m));
				copies.push_back(m);
			} else if (h.type == RGFX_CMD_OBJECT_DESTROY) {
				RgfxObjectDestroy m = {};
				std::memcpy(&m, bytes.data(), sizeof(m));
				destroyed.push_back(m.obj_id);
			}
		}
	}

	// The next command buffer posted: the ids its vertex binds at index 1 and its indexed draws
	// name, in the stream's order.
	std::vector<uint64_t> named()
	{
		RgfxMsgHeader h = {};
		std::vector<uint8_t> bytes;
		CHECK(submit.next(&h, &bytes) && h.type == RGFX_CMD_COMMAND_BUFFER);
		std::vector<uint64_t> ids;
		for (size_t at = RGFX_COMMAND_BUFFER_OPS_OFFSET; at + sizeof(RgfxOpHeader) <= bytes.size();) {
			RgfxOpHeader op = {};
			std::memcpy(&op, bytes.data() + at, sizeof(op));
			CHECK(op.len >= sizeof(op));
			const uint8_t *body = bytes.data() + at + RGFX_OP_BODY_OFFSET;
			if (op.tag == RGFX_OP_RENDER_SET_VERTEX_BUFFER) {
				RgfxOpSetBuffer b = {};
				std::memcpy(&b, body, sizeof(b));
				if (b.index == 1) {
					CHECK(b.offset == 16);
					ids.push_back(b.buffer_obj_id);
				}
			} else if (op.tag == RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES) {
				RgfxOpDrawIndexedPrimitives d = {};
				std::memcpy(&d, body, sizeof(d));
				CHECK(d.index_count == 3);
				ids.push_back(d.index_buffer_obj_id);
			}
			at += op.len;
		}
		read();
		return ids;
	}

	// One command buffer that draws from `vertices`, by `indices`: the ids it names.
	std::vector<uint64_t> drawn(id<MTLBuffer> vertices, id<MTLBuffer> indices = nil)
	{
		@autoreleasepool {
			id<MTLCommandBuffer> cb = [queue commandBuffer];
			draw(cb, vertices, indices);
			[cb commit];
		}
		return named();
	}

	// Whether a command buffer draws `b` in place, as `n` in turn do.
	bool inPlace(RgfxBuffer *b, uint32_t n = 1)
	{
		bool all = true;
		for (uint32_t i = 0; i < n; i++)
			all = all && drawn(b) == std::vector<uint64_t>{b.rgfxObjId};
		return all;
	}

	// A buffer that command buffers draw from its copy, whose id is in `*copy`.
	RgfxBuffer *copied(uint64_t *copy)
	{
		RgfxBuffer *b = buffer();
		const size_t before = copies.size();
		CHECK(inPlace(b, kRgfxDrawsBeforeCopy) && copies.size() == before);
		const std::vector<uint64_t> ids = drawn(b);
		CHECK(copies.size() == before + 1 && copies.back().cpu_buffer_obj_id == b.rgfxObjId);
		*copy = copies.back().obj_id;
		CHECK(ids == std::vector<uint64_t>{*copy});
		return b;
	}
};

// Eight command buffers draw the buffer in place, and each after them its copy, one Managed buffer
// over the same bytes. The indices of a draw as its vertices; several draws of one command buffer
// count once. A buffer that is not ANGLE's stays in place.
void test_drawn_eight_times_is_drawn_from_its_copy()
{
	Route &r = *new Route();
	RgfxBuffer *vertices = r.buffer(), *indices = r.buffer();
	const std::vector<uint64_t> own = {vertices.rgfxObjId, indices.rgfxObjId};
	for (uint32_t i = 0; i < kRgfxDrawsBeforeCopy; i++) {
		@autoreleasepool {
			id<MTLCommandBuffer> cb = [r.queue commandBuffer];
			for (int k = 0; k < 5; k++)
				r.draw(cb, vertices, indices);
			[cb commit];
		}
		std::vector<uint64_t> want;
		for (int k = 0; k < 5; k++)
			want.insert(want.end(), own.begin(), own.end());
		CHECK(r.named() == want && r.copies.empty());
	}
	const std::vector<uint64_t> ids = r.drawn(vertices, indices);
	CHECK(r.copies.size() == 2);
	for (size_t i = 0; i < 2; i++) {
		const RgfxManagedBufferCreate &c = r.copies[i];
		CHECK(c.cpu_buffer_obj_id == own[i] && c.length == 0x1000 && ids[i] == c.obj_id);
		CHECK((c.options & MTLResourceStorageModeMask) == MTLResourceStorageModeManaged);
	}
	// Every later one, and every naming of it.
	@autoreleasepool {
		id<MTLCommandBuffer> cb = [r.queue commandBuffer];
		r.draw(cb, vertices, indices);
		r.draw(cb, vertices, indices);
		[cb commit];
	}
	CHECK((r.named() == std::vector<uint64_t>{ids[0], ids[1], ids[0], ids[1]}));
	CHECK(r.copies.size() == 2);

	CHECK(r.inPlace(r.buffer(false), 3 * kRgfxDrawsBeforeCopy) && r.copies.size() == 2);
}

// The questions that come with a CPU write, each asked as ANGLE or any other caller may.
std::vector<void (^)(RgfxBuffer *)> questions()
{
	return {
	    ^(RgfxBuffer *b) {
		    static_cast<uint8_t *>([b contents])[0]++;
	    },
	    ^(RgfxBuffer *b) {
		    CHECK([b storageMode] == MTLStorageModeShared); // the true answer
	    },
	    ^(RgfxBuffer *b) {
		    [b didModifyRange:NSMakeRange(0, 4)];
	    },
	    ^(RgfxBuffer *b) {
		    CHECK([(id)b virtualAddress] != nullptr);
	    },
	};
}

// A question before there is a copy starts the count again.
void test_a_write_starts_the_count_again()
{
	Route &r = *new Route();
	for (void (^ask)(RgfxBuffer *) : questions()) {
		RgfxBuffer *b = r.buffer();
		CHECK(r.inPlace(b, kRgfxDrawsBeforeCopy));
		ask(b);
		const size_t before = r.copies.size();
		CHECK(r.inPlace(b, kRgfxDrawsBeforeCopy) && r.copies.size() == before);
		CHECK(!r.inPlace(b) && r.copies.size() == before + 1);
	}
}

// A question once there is a copy: the next draw, and every one after it, is of the buffer itself,
// where the write is. The copy goes.
void test_a_write_after_the_copy_puts_it_back_in_place()
{
	Route &r = *new Route();
	for (void (^ask)(RgfxBuffer *) : questions()) {
		uint64_t copy = 0;
		RgfxBuffer *b = r.copied(&copy);
		const size_t before = r.copies.size();
		CHECK(r.drawn(b) == std::vector<uint64_t>{copy});
		@autoreleasepool {
			ask(b);
		}
		CHECK(r.inPlace(b, 3 * kRgfxDrawsBeforeCopy) && r.copies.size() == before);
		CHECK(std::count(r.destroyed.begin(), r.destroyed.end(), copy) == 1);
	}
}

// A write after a draw is encoded and before its command buffer is committed, which the GPU sees
// of a Shared buffer: the draw is of the buffer itself, with its copy made or about to be. One after
// the commit leaves the committed draw its copy, which lives on until the command buffer goes.
void test_a_write_before_the_commit_is_drawn()
{
	Route &r = *new Route();
	for (const bool made : {false, true}) {
		uint64_t copy = 0;
		RgfxBuffer *b = made ? r.copied(&copy) : r.buffer();
		if (!made)
			CHECK(r.inPlace(b, kRgfxDrawsBeforeCopy));
		const size_t before = r.copies.size();
		@autoreleasepool {
			id<MTLCommandBuffer> cb = [r.queue commandBuffer];
			r.draw(cb, b);
			static_cast<uint8_t *>([b contents])[16] = 7;
			[cb commit];
		}
		CHECK(r.named() == std::vector<uint64_t>{b.rgfxObjId} && r.copies.size() == before);
	}

	uint64_t copy = 0;
	RgfxBuffer *b = r.copied(&copy);
	r.destroyed.clear();
	@autoreleasepool {
		id<MTLCommandBuffer> cb = [r.queue commandBuffer];
		r.draw(cb, b);
		[cb commit];
		CHECK(r.named() == std::vector<uint64_t>{copy});
		static_cast<uint8_t *>([b contents])[16] = 7;
		r.read();
		CHECK(r.destroyed.empty());
	}
	r.read();
	CHECK(r.destroyed == std::vector<uint64_t>{copy});
	CHECK(r.inPlace(b));
}

// A write as the copy is made, once the host has read the bytes, and eight command buffers that draw
// the buffer since: the count alone says it may have a copy again, yet the one made holds the bytes
// of before the write. It is let go and every one of them draws the buffer itself; the next is drawn
// from a copy made after the write.
void test_a_write_as_the_copy_is_made_drops_it()
{
	static Route &r = *new Route();
	RgfxBuffer *b = r.buffer();
	object_setClass(b, [DrawCopyHooked class]);
	uint8_t *bytes = static_cast<uint8_t *>([b contents]);
	CHECK(r.inPlace(b, kRgfxDrawsBeforeCopy) && r.copies.empty());
	__block bool ran = false;
	__weak RgfxBuffer *drawn = b;
	@autoreleasepool {
		id<MTLCommandBuffer> cb = [r.queue commandBuffer];
		r.draw(cb, b);
		gDrawCopyMaking = ^{
			CHECK(r.ser.postHeldCreates());
			r.read();
			CHECK(r.copies.size() == 1 && bytes[0] == 0);
			static_cast<uint8_t *>([drawn contents])[0] = 7;
			for (uint32_t i = 0; i < kRgfxDrawsBeforeCopy; i++) {
				id<MTLCommandBuffer> later = [r.queue commandBuffer];
				r.draw(later, drawn);
				[later commit];
			}
			ran = true;
		};
		[cb commit];
		CHECK(ran);
	}
	for (uint32_t i = 0; i < 1 + kRgfxDrawsBeforeCopy; i++)
		CHECK(r.named() == std::vector<uint64_t>{b.rgfxObjId});
	r.read();
	CHECK(r.copies.size() == 1 && r.destroyed == std::vector<uint64_t>{r.copies[0].obj_id});
	const std::vector<uint64_t> ids = r.drawn(b);
	CHECK(r.copies.size() == 2 && ids == std::vector<uint64_t>{r.copies[1].obj_id});
	CHECK(r.copies[1].cpu_buffer_obj_id == b.rgfxObjId && bytes[0] == 7);
	CHECK(r.drawn(b) == ids);
}

// What may write the buffer on the GPU, or change or reach its bytes with no question: `act`, in a
// command buffer or outside one. No draw committed after it is of a copy, one encoded before it in
// the same command buffer included, and no copy is made after it, while its command buffer may still
// write the buffer or later.
void test_a_buffer_the_gpu_may_write_has_no_copy()
{
	Route &r = *new Route();
	std::vector<void (^)(id<MTLCommandBuffer>, RgfxBuffer *)> acts = {
	    // Transform feedback: the vertex function may write its index. And one no pipeline says.
	    ^(id<MTLCommandBuffer> cb, RgfxBuffer *b) {
		    r.draw(cb, b, nil, r.writesOne);
	    },
	    ^(id<MTLCommandBuffer> cb, RgfxBuffer *b) {
		    id<MTLRenderCommandEncoder> enc = r.pass(cb);
		    [enc setRenderPipelineState:(id<MTLRenderPipelineState>)r.target];
		    [enc setVertexBuffer:b offset:16 atIndex:1];
		    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
		    [enc endEncoding];
	    },
	    // The pipeline that writes set after the bind, and a draw that reads before it.
	    ^(id<MTLCommandBuffer> cb, RgfxBuffer *b) {
		    id<MTLRenderCommandEncoder> enc = r.pass(cb);
		    [enc setVertexBuffer:b offset:16 atIndex:1];
		    [enc setRenderPipelineState:r.reads];
		    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
		    [enc setRenderPipelineState:r.writesOne];
		    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
		    [enc endEncoding];
	    },
	    ^(id<MTLCommandBuffer> cb, RgfxBuffer *b) {
		    id<MTLRenderCommandEncoder> enc = r.pass(cb);
		    [enc setFragmentBuffer:b offset:0 atIndex:0];
		    [enc endEncoding];
	    },
	    ^(id<MTLCommandBuffer> cb, RgfxBuffer *b) {
		    const NSUInteger offset = 0;
		    id<MTLBuffer> one = b;
		    id<MTLRenderCommandEncoder> enc = r.pass(cb);
		    [enc setVertexBuffers:&one offsets:&offset withRange:NSMakeRange(3, 1)];
		    [enc endEncoding];
	    },
	    ^(id<MTLCommandBuffer> cb, RgfxBuffer *b) {
		    id<MTLRenderCommandEncoder> enc = r.pass(cb);
		    [enc useResource:b usage:MTLResourceUsageRead | MTLResourceUsageWrite];
		    [enc endEncoding];
	    },
	    ^(id<MTLCommandBuffer> cb, RgfxBuffer *b) {
		    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
		    [enc setBuffer:b offset:0 atIndex:0];
		    [enc endEncoding];
	    },
	    ^(id<MTLCommandBuffer> cb, RgfxBuffer *b) {
		    id<MTLBlitCommandEncoder> enc = [cb blitCommandEncoder];
		    [enc copyFromBuffer:r.buffer(false) sourceOffset:0 toBuffer:b destinationOffset:0 size:16];
		    [enc endEncoding];
	    },
	    ^(id<MTLCommandBuffer> cb, RgfxBuffer *b) {
		    id<MTLBlitCommandEncoder> enc = [cb blitCommandEncoder];
		    [enc fillBuffer:b range:NSMakeRange(0, 16) value:1];
		    [enc endEncoding];
	    },
	    ^(id<MTLCommandBuffer> cb, RgfxBuffer *b) {
		    CHECK([b gpuAddress] != 0);
	    },
	    ^(id<MTLCommandBuffer> cb, RgfxBuffer *b) {
		    (void)[b setPurgeableState:MTLPurgeableStateVolatile];
	    },
	    ^(id<MTLCommandBuffer> cb, RgfxBuffer *b) {
		    MTLTextureDescriptor *td =
		        [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
		                                                               width:64
		                                                     resourceOptions:MTLResourceStorageModeShared
		                                                               usage:MTLTextureUsageShaderWrite];
		    (void)[b newTextureWithDescriptor:td offset:0 bytesPerRow:256];
	    },
	};
	for (void (^act)(id<MTLCommandBuffer>, RgfxBuffer *) : acts) {
		for (const bool made : {false, true}) {
			uint64_t copy = 0;
			RgfxBuffer *b = made ? r.copied(&copy) : r.buffer();
			const size_t before = r.copies.size();
			@autoreleasepool {
				id<MTLCommandBuffer> cb = [r.queue commandBuffer];
				r.draw(cb, b);
				act(cb, b);
				[cb commit];
			}
			for (uint64_t id : r.named())
				CHECK(id == b.rgfxObjId);
			CHECK(r.inPlace(b, 3 * kRgfxDrawsBeforeCopy) && r.copies.size() == before);
		}
	}
}

// What only reads the buffer leaves it its copy: a copy out of it, a read by a shader made resident,
// a draw whose function writes another index.
void test_reads_keep_the_copy()
{
	Route &r = *new Route();
	uint64_t copy = 0;
	RgfxBuffer *b = r.copied(&copy);
	@autoreleasepool {
		id<MTLCommandBuffer> cb = [r.queue commandBuffer];
		id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
		[blit copyFromBuffer:b sourceOffset:0 toBuffer:r.buffer(false) destinationOffset:0 size:16];
		[blit endEncoding];
		id<MTLRenderCommandEncoder> enc = r.pass(cb);
		[enc useResource:b usage:MTLResourceUsageRead];
		[enc setRenderPipelineState:r.writesOne];
		[enc setVertexBuffer:b offset:16 atIndex:2];
		[enc setVertexBuffer:r.buffer(false) offset:16 atIndex:1];
		[enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
		[enc endEncoding];
		(void)[b setPurgeableState:MTLPurgeableStateKeepCurrent];
		[cb commit];
	}
	(void)r.named();
	CHECK(r.drawn(b) == std::vector<uint64_t>{copy});
}

// A command buffer with unretained references draws from the copy too, which it keeps as any. A
// parallel pass's sub-encoders, whose ops move as they are joined, draw from none.
void test_a_parallel_pass_draws_from_no_copy()
{
	Route &r = *new Route();
	uint64_t copy = 0;
	RgfxBuffer *b = r.copied(&copy);
	@autoreleasepool {
		id<MTLCommandBuffer> cb = [r.queue commandBufferWithUnretainedReferences];
		r.draw(cb, b);
		[cb commit];
	}
	CHECK(r.named() == std::vector<uint64_t>{copy});
	@autoreleasepool {
		id<MTLCommandBuffer> cb = [r.queue commandBuffer];
		MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
		rp.colorAttachments[0].texture = r.target;
		id<MTLParallelRenderCommandEncoder> pe = [cb parallelRenderCommandEncoderWithDescriptor:rp];
		id<MTLRenderCommandEncoder> enc = [pe renderCommandEncoder];
		[enc setRenderPipelineState:r.reads];
		[enc setVertexBuffer:b offset:16 atIndex:1];
		[enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
		[enc endEncoding];
		[pe endEncoding];
		[cb commit];
	}
	CHECK(r.named() == std::vector<uint64_t>{b.rgfxObjId});
	CHECK(r.drawn(b) == std::vector<uint64_t>{copy});
}

// The process's copies take no more than they may together: a buffer past it stays in place, for
// good, and one drawn after a copy went takes its room.
void test_copies_take_a_bounded_part_of_the_memory()
{
	static Route &r = *new Route();
	uint64_t first = 0, last = 0;
	RgfxBuffer *kept = nil, *late = nil;
	@autoreleasepool {
		// What is left of earlier tests' copies counts too: the bound is two copies past it.
		uint64_t held = 0;
		for (r.mostBytes = 0x1000;; r.mostBytes += 0x1000) {
			RgfxBuffer *b = r.buffer();
			const size_t before = r.copies.size();
			CHECK(r.inPlace(b, kRgfxDrawsBeforeCopy));
			(void)r.drawn(b);
			if (r.copies.size() != before)
				break;
			held += 0x1000;
			CHECK(held < 0x1000 * 4096);
		}
		r.mostBytes += 0x1000;
	}
	@autoreleasepool {
		kept = r.copied(&first);
		RgfxBuffer *going = r.copied(&last);
		late = r.buffer();
		const size_t before = r.copies.size();
		CHECK(r.inPlace(late, 3 * kRgfxDrawsBeforeCopy) && r.copies.size() == before);
		(void)[going contents]; // its copy goes, and its room with it
	}
	CHECK(r.drawn(kept) == std::vector<uint64_t>{first});
	CHECK(r.inPlace(late, 2)); // the choice stands
	uint64_t next = 0;
	RgfxBuffer *b = r.copied(&next);
	CHECK(b != nil && next != 0);
}

// Questions on one thread while another commits: each command buffer committed after a question
// that ended the copy draws the buffer itself, and each names one of the two throughout.
void test_a_write_on_one_thread_while_another_commits()
{
	Route &r = *new Route();
	for (int round = 0; round < 40; round++) {
		uint64_t copy = 0;
		RgfxBuffer *b = r.copied(&copy);
		std::atomic<bool> asked{false};
		std::thread writer([&] {
			(void)[b contents];
			asked.store(true, std::memory_order_release);
		});
		for (bool after = false; !after;) {
			after = asked.load(std::memory_order_acquire);
			@autoreleasepool {
				id<MTLCommandBuffer> cb = [r.queue commandBuffer];
				r.draw(cb, b);
				r.draw(cb, b);
				[cb commit];
			}
			const std::vector<uint64_t> ids = r.named();
			CHECK(ids.size() == 2 && ids[0] == ids[1]);
			CHECK(ids[0] == b.rgfxObjId || (!after && ids[0] == copy));
		}
		writer.join();
	}
}

// Whose buffers: WebKit's ANGLE and Chromium's, wherever the app lies, and no other image.
void test_angles_images()
{
	for (bool gpuProcess : {false, true}) {
		CHECK(rgfxIsAngleImage("/System/Library/Frameworks/WebKit.framework/Versions/A/Frameworks/"
		                       "libANGLE-shared.dylib",
		                       gpuProcess));
		CHECK(rgfxIsAngleImage("/Applications/An App.app/Contents/Frameworks/"
		                       "Electron Framework.framework/Versions/A/Libraries/libGLESv2.dylib",
		                       gpuProcess));
		CHECK(!rgfxIsAngleImage("/System/Library/Frameworks/Metal.framework/Versions/A/Metal", gpuProcess));
		CHECK(!rgfxIsAngleImage("/tmp/libGLESv2.dylib/other", gpuProcess));
		CHECK(!rgfxIsAngleImage(nullptr, gpuProcess));
	}
	CHECK(!rgfxCalledByAngle(__builtin_return_address(0)));
}

// ANGLE in Chromium's own framework, as Chrome has it since 152: the framework's file in the GPU
// process, whatever the product and the helper app are named, and no other image there.
void test_angle_in_chromiums_framework()
{
	const std::string frameworks = "/Applications/Google Chrome.app/Contents/Frameworks/";
	const std::string chrome = frameworks + "Google Chrome Framework.framework/Versions/159.0.8154.113/";
	const std::string helper = chrome + "Helpers/Google Chrome Helper (Aperitif).app/Contents/MacOS/"
	                                    "Google Chrome Helper (Aperitif)";
	for (const std::string &framework :
	     {chrome + "Google Chrome Framework",
	      frameworks + "Electron Framework.framework/Versions/A/Electron Framework"}) {
		CHECK(rgfxIsAngleImage(framework.c_str(), true));
		CHECK(!rgfxIsAngleImage(framework.c_str(), false));
	}
	for (const std::string &other :
	     {helper, chrome + "Libraries/libvk_swiftshader.dylib",
	      std::string("/System/Library/Frameworks/MetalPerformanceShaders.framework/Versions/A/"
	                  "MetalPerformanceShaders"),
	      std::string("/Library/GPUBundles/reims-graphics.bundle/Contents/MacOS/reims-graphics")})
		CHECK(!rgfxIsAngleImage(other.c_str(), true));

	const char *const gpu[] = {helper.c_str(), "--type=gpu-process", "--shared-files", nullptr};
	const char *const renderer[] = {helper.c_str(), "--type=renderer", nullptr};
	CHECK(rgfxIsChromiumGpuProcess(gpu));
	CHECK(!rgfxIsChromiumGpuProcess(renderer));
	CHECK(!rgfxIsChromiumGpuProcess(gpu + 3) && !rgfxIsChromiumGpuProcess(nullptr));
}

} // namespace

void rgfxDrawCopyTests()
{
	test_drawn_eight_times_is_drawn_from_its_copy();
	test_a_write_starts_the_count_again();
	test_a_write_after_the_copy_puts_it_back_in_place();
	test_a_write_before_the_commit_is_drawn();
	test_a_write_as_the_copy_is_made_drops_it();
	test_a_buffer_the_gpu_may_write_has_no_copy();
	test_reads_keep_the_copy();
	test_a_parallel_pass_draws_from_no_copy();
	test_copies_take_a_bounded_part_of_the_memory();
	test_a_write_on_one_thread_while_another_commits();
	test_angles_images();
	test_angle_in_chromiums_framework();
}
